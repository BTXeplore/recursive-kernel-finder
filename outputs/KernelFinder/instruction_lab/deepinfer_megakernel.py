"""DeepInfer Megakernel Integration for Recursive Kernel Finder (RKF).

Brings four production patterns extracted from `deepseek-ai/DeepInfer`, `DeepGEMM`,
`DeepGEMM-Ascend`, and `TileKernels` into RKF's automated search & Lean 4 pruning engine:

1. Persistent Mega-MoE L1->L2 Deadlock-Freedom & Tight Ring-Buffer Scheduling
   (exact Lean-certified replacement for `scheduler/mega_moe/inference.cuh` heuristics).
2. Heterogeneous WarpGroup Register Reconfiguration (`warpgroup_reg_alloc/dealloc`)
   and Ascend 950DT `__mix__(1, 2)` L1/L0/UB Memory-Aliasing & Flag Verifier.
3. Lazy Shifted Cross-Sublayer Fusion Graph Rewriter (`HCLazyPostData` + `SymBuffer`
   pointer-contract zero-copy writes + `Engram` intervention barrier safety).
4. Three-Regime Megakernel Candidate Search & Hard-Pruning Ablation
   (`split` vs `kblock_pipelined` [`L2KBlockDependency` + PDL] vs `monolithic_mega`).

Strict epistemic boundary:
- All bounds, deadlock/aliasing checks, and HBM byte-conservation figures are exact
  analytical / formal certificates matching `lean/MegaKernelDeadlock.lean`.
- Estimated latencies/rankings are analytical search priors only — NEVER claimed as
  measured hardware speedups without multi-seed on-device confirmation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, sqrt
import time

from .hardware_feedback_v2 import ceil_align, ceil_div
from .targets import ASCEND_950DT, NVIDIA_SM89, NVIDIA_SM100, TargetSpec, get_target


# ---------------------------------------------------------------------------
# 1. Persistent Mega-MoE L1->L2 Deadlock-Freedom & Tight Ring-Buffer Solver
#    Mirrors `MegaKernelDeadlock.lean` Parts 1 & 2 and `scheduler/mega_moe/inference.cuh`.
# ---------------------------------------------------------------------------

def deepgemm_warmup_waves(
    num_total_m_blocks: int,
    num_clusters: int,
    num_l1_n_clusters: int,
    num_l2_n_clusters: int,
) -> int:
    """Exact Python mirror of DeepGEMM `get_num_l1_warmup_waves`."""
    if num_total_m_blocks <= 0 or num_clusters <= 0 or num_l1_n_clusters <= 0 or num_l2_n_clusters <= 0:
        raise ValueError("schedule dimensions must be positive")
    first_l2_m_blocks = ceil_div(num_clusters, num_l2_n_clusters)
    first_wave = ceil_div(first_l2_m_blocks * num_l1_n_clusters, num_clusters)
    diff = max(0, num_l1_n_clusters - num_l2_n_clusters)
    interleave = ceil_div(num_l1_n_clusters + (num_total_m_blocks - 1) * diff, num_clusters) + 1
    return max(first_wave, interleave)


def tight_warmup_waves(
    num_total_m_blocks: int,
    num_clusters: int,
    num_l1_n_clusters: int,
    num_l2_n_clusters: int,
) -> int:
    """Lean-certified tight L1 warmup wave bound (`MegaKernelDeadlock.tightWarmupWaves`).

    Provably deadlock-free (`persistent_l1_l2_deadlock_free`) and provably `<= deepgemm_warmup_waves`
    (`tightWarmupWaves_le_deepgemm`). Cuts warmup in half on DeepSeek-V4.1-Flash MoE (`I=1536, H=5120`).
    """
    if num_total_m_blocks <= 0 or num_clusters <= 0 or num_l1_n_clusters <= 0 or num_l2_n_clusters <= 0:
        raise ValueError("schedule dimensions must be positive")
    if num_l1_n_clusters <= num_l2_n_clusters:
        return ceil_div(num_l1_n_clusters * (num_clusters + num_l2_n_clusters - 1), num_clusters * num_l2_n_clusters)
    return ceil_div(
        num_clusters + num_l1_n_clusters - 1 + (num_total_m_blocks - 1) * (num_l1_n_clusters - num_l2_n_clusters),
        num_clusters,
    )


def deepgemm_max_live_pool_blocks(
    num_total_m_blocks: int,
    num_clusters: int,
    num_l1_n_clusters: int,
    num_l2_n_clusters: int,
) -> int:
    """Exact mirror of DeepGEMM `get_num_max_live_pool_blocks` (`inference.cuh:50-88`)."""
    l1_clusters = num_total_m_blocks * num_l1_n_clusters
    l1_waves = ceil_div(l1_clusters, num_clusters)
    warmup = min(deepgemm_warmup_waves(num_total_m_blocks, num_clusters, num_l1_n_clusters, num_l2_n_clusters), l1_waves)
    warmup_clusters = min(warmup * num_clusters, l1_clusters)
    live_after_warmup = ceil_div(warmup_clusters, num_l1_n_clusters)
    frontier_growth = (
        ceil_div(num_total_m_blocks * (num_l2_n_clusters - num_l1_n_clusters), num_l2_n_clusters)
        if num_l2_n_clusters > num_l1_n_clusters
        else 0
    )
    wave_margin = ceil_div(num_clusters, min(num_l1_n_clusters, num_l2_n_clusters))
    return min(num_total_m_blocks, live_after_warmup + frontier_growth + wave_margin)


def tight_max_live_pool_blocks(
    num_total_m_blocks: int,
    num_clusters: int,
    num_l1_n_clusters: int,
    num_l2_n_clusters: int,
    warmup_waves: int | None = None,
) -> int:
    """Lean-certified analytical ring-buffer capacity (`MegaKernelDeadlock.tightMaxLivePoolBlocks`)."""
    w = tight_warmup_waves(num_total_m_blocks, num_clusters, num_l1_n_clusters, num_l2_n_clusters) if warmup_waves is None else warmup_waves
    after_warmup = ceil_div((w + 1) * num_clusters, num_l1_n_clusters)
    frontier = (
        ceil_div(num_total_m_blocks * (num_l2_n_clusters - num_l1_n_clusters), num_l2_n_clusters)
        if num_l2_n_clusters > num_l1_n_clusters
        else 0
    )
    return min(num_total_m_blocks, after_warmup + frontier + 2)


def simulate_persistent_l1_l2(
    num_total_m_blocks: int,
    num_clusters: int,
    num_l1_n_clusters: int,
    num_l2_n_clusters: int,
    warmup_waves: int,
    ring_blocks: int,
) -> dict:
    """Discrete wave-by-wave verification of persistent L1->L2 interleaving and ring-parity safety."""
    total_l2_waves = ceil_div(num_total_m_blocks * num_l2_n_clusters, num_clusters)
    deadlock_waves: list[dict] = []
    collision_waves: list[dict] = []
    peak_live = 0

    for t in range(total_l2_waves + 2):
        # Before L2 wave t runs (for t >= 1), check deadlock freedom for every touched M-block.
        if t >= 1:
            l1_issued_before_l2 = min(num_total_m_blocks * num_l1_n_clusters, (warmup_waves + t - 1) * num_clusters)
            max_touched_m = min(num_total_m_blocks, ceil_div(t * num_clusters, num_l2_n_clusters))
            if max_touched_m > 0:
                needed_l1 = max_touched_m * num_l1_n_clusters
                if l1_issued_before_l2 < needed_l1:
                    deadlock_waves.append({
                        "wave": t,
                        "max_touched_m": max_touched_m - 1,
                        "needed_l1_clusters": needed_l1,
                        "issued_l1_clusters": l1_issued_before_l2,
                    })

        # Track live M-block window [l2_retired, l1_started) with 1-wave retirement lag.
        l1_started = min(num_total_m_blocks, ceil_div((warmup_waves + t) * num_clusters, num_l1_n_clusters))
        l2_retired = 0 if t == 0 else min(num_total_m_blocks, ((t - 1) * num_clusters) // num_l2_n_clusters)
        live = max(0, l1_started - l2_retired)
        peak_live = max(peak_live, live)
        if live > ring_blocks:
            collision_waves.append({
                "wave": t,
                "l2_retired": l2_retired,
                "l1_started": l1_started,
                "live_blocks": live,
                "ring_blocks": ring_blocks,
            })

    return {
        "deadlock_free": len(deadlock_waves) == 0,
        "generation_parity_safe": len(collision_waves) == 0,
        "exact_peak_live_blocks": peak_live,
        "ring_blocks": ring_blocks,
        "total_l2_waves": total_l2_waves,
        "deadlock_witnesses": deadlock_waves[:3],
        "collision_witnesses": collision_waves[:3],
    }


def solve_megamoe_ring_schedule(
    num_total_m_blocks: int,
    num_sms: int,
    hidden: int,
    intermediate_hidden: int,
    block_n: int = 128,
    ctas_per_cluster: int = 2,
    block_m: int = 64,
    elem_bytes: int = 1,
) -> dict:
    """Compare DeepGEMM's conservative Mega-MoE schedule against RKF's Lean-certified tight bound."""
    cluster_n = ctas_per_cluster * block_n
    if num_sms % ctas_per_cluster != 0:
        raise ValueError(f"num_sms={num_sms} must be divisible by ctas_per_cluster={ctas_per_cluster}")
    if (intermediate_hidden * 2) % cluster_n != 0 or hidden % cluster_n != 0:
        raise ValueError(
            f"hidden={hidden} and 2*intermediate={intermediate_hidden * 2} must divide {cluster_n}"
        )

    num_clusters = num_sms // ctas_per_cluster
    b1 = (intermediate_hidden * 2) // cluster_n
    b2 = hidden // cluster_n

    dg_w = deepgemm_warmup_waves(num_total_m_blocks, num_clusters, b1, b2)
    rkf_w = tight_warmup_waves(num_total_m_blocks, num_clusters, b1, b2)
    dg_ring = deepgemm_max_live_pool_blocks(num_total_m_blocks, num_clusters, b1, b2)
    rkf_ring_bound = tight_max_live_pool_blocks(num_total_m_blocks, num_clusters, b1, b2, warmup_waves=rkf_w)

    sim_rkf = simulate_persistent_l1_l2(num_total_m_blocks, num_clusters, b1, b2, rkf_w, rkf_ring_bound)
    exact_min_ring = max(1, sim_rkf["exact_peak_live_blocks"])
    sim_exact = simulate_persistent_l1_l2(num_total_m_blocks, num_clusters, b1, b2, rkf_w, exact_min_ring)

    # Ring buffer stores L1 post-SwiGLU activations `[ring_blocks * block_m, intermediate_hidden]`
    bytes_per_ring_block = block_m * intermediate_hidden * elem_bytes
    saved_blocks_closed = max(0, dg_ring - rkf_ring_bound)
    saved_blocks_exact = max(0, dg_ring - exact_min_ring)

    return {
        "geometry": {
            "num_total_m_blocks": num_total_m_blocks,
            "num_clusters": num_clusters,
            "l1_n_clusters": b1,
            "l2_n_clusters": b2,
            "block_m": block_m,
            "block_n": block_n,
        },
        "deepgemm_heuristic": {
            "warmup_waves": dg_w,
            "ring_blocks": dg_ring,
            "ring_bytes": dg_ring * bytes_per_ring_block,
        },
        "rkf_lean_tight": {
            "warmup_waves": rkf_w,
            "warmup_waves_saved": dg_w - rkf_w,
            "closed_form_ring_blocks": rkf_ring_bound,
            "exact_min_ring_blocks": exact_min_ring,
            "ring_blocks_saved_closed_form": saved_blocks_closed,
            "ring_blocks_saved_exact": saved_blocks_exact,
            "ring_bytes_saved_closed_form": saved_blocks_closed * bytes_per_ring_block,
            "ring_bytes_saved_exact": saved_blocks_exact * bytes_per_ring_block,
            "deadlock_free": sim_rkf["deadlock_free"] and sim_exact["deadlock_free"],
            "generation_parity_safe": sim_rkf["generation_parity_safe"] and sim_exact["generation_parity_safe"],
            "lean_certificate": "MegaKernelDeadlock.persistent_l1_l2_deadlock_free + live_pool_blocks_bounded",
        },
    }


# ---------------------------------------------------------------------------
# 2. Heterogeneous WarpGroup Register Reconfiguration & Ascend 950DT Memory Auditor
#    Mirrors `MegaKernelDeadlock.lean` Part 3, `sm100_mega_mhc_inference.cuh`, `mega_mhc.hpp`.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RoleSpec:
    name: str
    warpgroups: int
    min_regs: int
    target_regs: int
    threads_per_wg: int = 128


DEEPINFER_SM100_MEGA_MHC_ROLES: tuple[RoleSpec, ...] = (
    RoleSpec("wg0_control_tma_mma", warpgroups=1, min_regs=24, target_regs=32),
    RoleSpec("wg12_post_mix", warpgroups=2, min_regs=96, target_regs=136),
    RoleSpec("wg3_workspace_epilogue", warpgroups=1, min_regs=32, target_regs=40),
    RoleSpec("wg4_sinkhorn_mix", warpgroups=1, min_regs=32, target_regs=40),
    RoleSpec("wg5_rmsnorm_fp8", warpgroups=1, min_regs=64, target_regs=96),
)


def verify_hetero_register_plan(
    allocations: list[tuple[str, int, int, int]],
    sm_reg_budget: int = 64512,
    entry_regs_per_thread: int = 80,
    max_regs_per_thread: int = 255,
    reg_granularity: int = 8,
) -> dict:
    """Verify heterogeneous warpgroup register reconfiguration (`warpgroup_reg_alloc/dealloc`).

    `allocations` items are `(role_name, warpgroups, regs_per_thread, threads_per_wg)`.
    """
    violations: list[str] = []
    total_regs = 0
    total_threads = 0
    aligned_roles = []
    for name, wgs, regs, tpwg in allocations:
        aligned = ceil_align(regs, reg_granularity)
        if aligned > max_regs_per_thread:
            violations.append(f"role {name} exceeds per-thread cap ({aligned} > {max_regs_per_thread})")
        if regs % reg_granularity != 0:
            violations.append(f"role {name} regs={regs} not aligned to {reg_granularity}")
        role_threads = wgs * tpwg
        role_regs = role_threads * aligned
        total_threads += role_threads
        total_regs += role_regs
        aligned_roles.append({
            "role": name,
            "warpgroups": wgs,
            "threads": role_threads,
            "regs_per_thread": aligned,
            "total_regs": role_regs,
        })

    entry_pool_regs = entry_regs_per_thread * total_threads
    if total_regs > sm_reg_budget:
        violations.append(f"total_regs={total_regs} exceeds SM budget {sm_reg_budget}")
    if total_regs > entry_pool_regs:
        violations.append(f"total_regs={total_regs} exceeds CTA entry pool {entry_pool_regs}")

    max_role_regs = max((r["regs_per_thread"] for r in aligned_roles), default=0)
    uniform_regs_needed = max_role_regs * total_threads
    return {
        "legal": len(violations) == 0,
        "violations": violations,
        "total_threads": total_threads,
        "total_regs": total_regs,
        "sm_reg_budget": sm_reg_budget,
        "entry_pool_regs": entry_pool_regs,
        "headroom_regs": max(0, min(sm_reg_budget, entry_pool_regs) - total_regs),
        "uniform_would_need_regs": uniform_regs_needed,
        "uniform_legal": uniform_regs_needed <= sm_reg_budget and max_role_regs <= max_regs_per_thread,
        "roles": aligned_roles,
    }


def search_hetero_register_allocations(
    roles: tuple[RoleSpec, ...] = DEEPINFER_SM100_MEGA_MHC_ROLES,
    target_name: str = "nvidia_sm100",
    entry_regs_per_thread: int = 80,
) -> dict:
    """Automatically search legal heterogeneous register budgets for any GPU target.

    Replaces SM100's hardcoded `{32, 136, 136, 40, 40, 96}` constants with target-aware search:
    - On SM100 (`64512` budget), recovers full target allocations with zero spills.
    - On SM89 (`65536` regs but no hardware warpgroup reg reconfig), flags `reconfig_supported=False`
      and computes the tightest legal uniform/split fallback so RKF automatically triggers Neck Surgery!
    """
    target = get_target(target_name)
    reconfig_supported = target.arch in ("sm_90", "sm_100")
    sm_reg_budget = 64512 if target.arch == "sm_100" else 65536
    total_threads = sum(r.warpgroups * r.threads_per_wg for r in roles)
    effective_budget = min(sm_reg_budget, entry_regs_per_thread * total_threads)

    # Start from min_regs (aligned to 8), then greedily distribute headroom toward target_regs
    # prioritizing heavy compute roles (largest target_regs - min_regs deficit).
    cur = {r.name: ceil_align(r.min_regs, 8) for r in roles}
    min_check = verify_hetero_register_plan(
        [(r.name, r.warpgroups, cur[r.name], r.threads_per_wg) for r in roles],
        sm_reg_budget=sm_reg_budget,
        entry_regs_per_thread=entry_regs_per_thread,
    )
    if not min_check["legal"]:
        return {
            "target": target.name,
            "reconfig_supported": reconfig_supported,
            "feasible": False,
            "reason": "even minimum per-role register floors exceed SM/entry budget; trigger Neck Surgery split",
            "min_check": min_check,
        }

    while True:
        remaining = effective_budget - sum(r.warpgroups * r.threads_per_wg * cur[r.name] for r in roles)
        candidates = [
            r for r in roles
            if cur[r.name] + 8 <= ceil_align(r.target_regs, 8)
            and r.warpgroups * r.threads_per_wg * 8 <= remaining
        ]
        if not candidates:
            break
        # Prioritize role with largest remaining gap to target_regs (ties broken by higher target_regs)
        pick = max(candidates, key=lambda r: (r.target_regs - cur[r.name], r.target_regs))
        cur[pick.name] += 8

    plan = verify_hetero_register_plan(
        [(r.name, r.warpgroups, cur[r.name], r.threads_per_wg) for r in roles],
        sm_reg_budget=sm_reg_budget,
        entry_regs_per_thread=entry_regs_per_thread,
    )
    return {
        "target": target.name,
        "reconfig_supported": reconfig_supported,
        "feasible": plan["legal"] and reconfig_supported,
        "recommended_action": (
            "emit_hetero_megakernel"
            if (plan["legal"] and reconfig_supported)
            else "split_into_separate_kernels_no_hw_reg_reconfig"
        ),
        "plan": plan,
    }


def verify_ascend950_megakernel_memory(
    l1_post_bytes: int,
    l1_new_residual_bytes: int,
    l1_fn_stage_bytes: int,
    l1_fn_stages: int,
    l0a_bytes: int,
    l0b_bytes: int,
    l0c_bytes: int,
    ub_used_bytes: int,
    intra_block_flags: int,
    buffer_ids: int,
    target: TargetSpec = ASCEND_950DT,
) -> dict:
    """Verify Ascend 950DT `__mix__(1, 2)` L1 dual-bank isolation, L0A/B/C, UB, and flag budgets.

    Mirrors compile-time `static_assert` invariants in `DeepGEMM-Ascend/deep_gemm/include/deep_gemm/mega_mhc.hpp`
    and `mega_moe.hpp` (`L1=512 KiB`, `L0A=64 KiB`, `L0B=64 KiB`, `L0C=256 KiB`, `UB=256 KiB`,
    `<= 16 intra-block flags`, `<= 32 buffer IDs`).
    """
    spaces = dict(target.memory_spaces)
    l1_cap = spaces.get("aic_l1", 512 * 1024)
    l0a_cap = spaces.get("l0a", 64 * 1024)
    l0b_cap = spaces.get("l0b", 64 * 1024)
    l0c_cap = spaces.get("l0c", 256 * 1024)
    ub_cap = spaces.get("ub", 256 * 1024)

    # Separate Post reads and NewResidual writes across L1 halves when Post fits in Bank 0 (`mega_mhc.hpp:80`).
    dual_bank_isolated = l1_post_bytes <= l1_cap // 2
    new_res_offset = (l1_cap // 2) if dual_bank_isolated else l1_post_bytes
    l1_fn_offset = new_res_offset + l1_new_residual_bytes
    l1_total_end = l1_fn_offset + l1_fn_stage_bytes * l1_fn_stages
    max_fn_stages_by_cap = max(0, (l1_cap - l1_fn_offset) // max(1, l1_fn_stage_bytes))

    violations: list[str] = []
    if l1_total_end > l1_cap:
        violations.append(f"AIC L1 overflow: {l1_total_end} > {l1_cap}")
    if l0a_bytes > l0a_cap:
        violations.append(f"AIC L0A overflow: {l0a_bytes} > {l0a_cap}")
    if l0b_bytes > l0b_cap:
        violations.append(f"AIC L0B overflow: {l0b_bytes} > {l0b_cap}")
    if l0c_bytes > l0c_cap:
        violations.append(f"AIC L0C overflow: {l0c_bytes} > {l0c_cap}")
    if ub_used_bytes > ub_cap:
        violations.append(f"AIV UB overflow: {ub_used_bytes} > {ub_cap}")
    if intra_block_flags > 16:
        violations.append(f"intra-block flags {intra_block_flags} > 16")
    if buffer_ids > 32:
        violations.append(f"buffer IDs {buffer_ids} > 32")

    return {
        "target": target.name,
        "legal": len(violations) == 0,
        "violations": violations,
        "dual_bank_isolated": dual_bank_isolated,
        "l1_total_end": l1_total_end,
        "l1_capacity": l1_cap,
        "max_fn_stages_by_capacity": max_fn_stages_by_cap,
        "ub_headroom_bytes": max(0, ub_cap - ub_used_bytes),
    }


# ---------------------------------------------------------------------------
# 3. Lazy Shifted Cross-Sublayer Fusion Graph Rewriter (`HCLazyPostData` + `SymBuffer`)
#    Mirrors `hc.py:165-308` & `MegaKernelDeadlock.lean` Part 5.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SublayerNode:
    layer_idx: int
    kind: str  # "attn" or "ffn"
    has_engram_hook: bool = False
    consumer_has_sym_buffer: bool = False
    fp8_output: bool = True


def rewrite_lazy_shifted_mhc_graph(
    sublayers: list[SublayerNode],
    num_tokens: int,
    hidden_size: int = 5120,
    hc_mult: int = 4,
) -> dict:
    """Rewrite a multi-layer mHC transformer graph using DeepInfer's Lazy Shifted Post+Pre Fusion.

    Rules (mirroring `hc.py:90-92, 188-195` & `MegaKernelDeadlock.engram_hook_blocks_mega_mhc`):
    - Boundary 0 has no prior `hc_post` -> emits `expand_to_mhc + hc_pre + rmsnorm`.
    - Any boundary with `has_engram_hook=True` MUST split (`hc_post -> engram -> hc_pre`),
      formally blocking monolithic `mega_mhc`.
    - Any other boundary with `hc_mult == 4` and `(hc_mult * hidden_size) % 4096 == 0` fuses
      `prev.hc_post + curr.hc_pre + sinkhorn + rmsnorm (+ fp8)` into ONE `mega_mhc` call,
      and when `consumer_has_sym_buffer=True` writes `y_fp8` directly into `sym_buffer` via
      pointer contract (eliminating the extra HBM copy!).
    """
    fn_hidden = hc_mult * hidden_size
    shape_eligible = (hc_mult == 4) and (fn_hidden % (4 * 1024) == 0)

    r_bytes = num_tokens * hc_mult * hidden_size * 2  # BF16 trunk [M, 4, H]
    y_bytes = num_tokens * hidden_size * (1 if True else 2)  # FP8 activation [M, H]

    decisions = []
    total_saved_bytes = 0
    total_unfused_kernels = 0
    total_fused_kernels = 0

    for idx, node in enumerate(sublayers):
        has_lazy_post = idx > 0
        # Unfused launches: post(1) + pre_gemm(1) + split_sinkhorn_apply(3) + norm_quant(1) + optional sym_copy(1)
        unfused_k = (6 if has_lazy_post else 5) + (1 if node.consumer_has_sym_buffer else 0)
        total_unfused_kernels += unfused_k

        if not has_lazy_post:
            mode = "first_layer_expand_then_pre"
            reason = "no_prior_post_lazy_data"
            saved = 0
            fused_k = 3  # expand + mhc_pre_big_fuse + norm_quant
        elif node.has_engram_hook:
            mode = "split_engram_hook_barrier"
            reason = "engram_intervention_blocks_mega_mhc"
            saved = 0
            fused_k = 4  # hc_post + engram + pre_apply_mix/pre + norm
        elif not shape_eligible:
            mode = "split_unaligned_mhc_shape"
            reason = f"hc_mult={hc_mult}_or_fn_hidden={fn_hidden}_unaligned_4096"
            saved = 0
            fused_k = 4
        else:
            mode = "mega_mhc_sym_buffer_direct" if node.consumer_has_sym_buffer else "mega_mhc_fused"
            reason = "lazy_shifted_post_pre_norm_quant_fused"
            # Saves re-reading new_residual (`r_bytes`) + if SymBuffer pointer contract, saves read+write copy (`2*y_bytes`)
            saved = r_bytes + (2 * y_bytes if (node.consumer_has_sym_buffer and node.fp8_output) else 0)
            fused_k = 1

        total_saved_bytes += saved
        total_fused_kernels += fused_k
        decisions.append({
            "step": idx,
            "layer_idx": node.layer_idx,
            "kind": node.kind,
            "mode": mode,
            "reason": reason,
            "has_engram_hook": node.has_engram_hook,
            "pointer_contract_sym_buffer": node.consumer_has_sym_buffer and mode.startswith("mega_mhc"),
            "hbm_bytes_saved": saved,
            "kernels_unfused": unfused_k,
            "kernels_rewritten": fused_k,
        })

    return {
        "num_tokens": num_tokens,
        "hidden_size": hidden_size,
        "hc_mult": hc_mult,
        "shape_eligible": shape_eligible,
        "total_boundaries": len(sublayers),
        "fused_boundaries": sum(1 for d in decisions if d["mode"].startswith("mega_mhc")),
        "hook_blocked_boundaries": sum(1 for d in decisions if d["mode"] == "split_engram_hook_barrier"),
        "total_hbm_bytes_saved": total_saved_bytes,
        "total_hbm_mib_saved": round(total_saved_bytes / (1024 ** 2), 3),
        "kernels_unfused": total_unfused_kernels,
        "kernels_rewritten": total_fused_kernels,
        "kernel_launch_reduction_pct": round(
            (total_unfused_kernels - total_fused_kernels) / max(1, total_unfused_kernels) * 100.0, 2
        ),
        "decisions": decisions,
    }


# ---------------------------------------------------------------------------
# 4. Unified Three-Regime Megakernel Search & Hard-Pruning Engine
#    Enumerates `split` vs `kblock_pipelined` vs `monolithic_mega` and replaces
#    DeepGEMM's hardcoded `get_block_config_for_mega_moe_inference` heuristics.
# ---------------------------------------------------------------------------

def search_megakernel_plans(
    num_tokens: int,
    hidden: int = 5120,
    intermediate_hidden: int = 1536,
    num_experts: int = 256,
    num_ranks: int = 8,
    num_topk: int = 8,
    target_name: str = "nvidia_sm100",
    mma_elem_bytes: int = 1,
    has_engram_hook: bool = False,
) -> dict:
    """Enumerate, Lean-prune, and analytically rank megakernel fusion candidates.

    Outputs exact candidate counts, pruning reasons, and search wall-clock cost
    (analytical prior only — requires multi-seed on-device confirmation before claiming speedup).
    """
    t0 = time.perf_counter()
    target = get_target(target_name)
    core_map = dict(target.core_counts)
    num_sms = core_map.get("sm", core_map.get("aiv", 24))
    smem_cap = target.effective_fast_bytes

    expected_toks_per_expert = (num_tokens * num_ranks * num_topk) / max(1, num_experts)
    covered_toks = expected_toks_per_expert + sqrt(max(0.0, expected_toks_per_expert))
    local_experts = max(1, num_experts // max(1, num_ranks))

    # Candidate space: 3 fusion regimes x block_m x block_n x k_stages x pdl_overlap
    regimes = ("split_kernels", "kblock_pipelined_megamoe", "monolithic_mega_mhc_moe")
    block_ms = (16, 32, 64, 128, 192, 240)
    block_ns = (64, 128)
    stage_choices = (2, 3, 4, 5, 6, 8)
    pdl_choices = (False, True)

    total_candidates = 0
    pruned_reasons: dict[str, int] = {}
    survivors: list[dict] = []

    def _prune(reason: str) -> None:
        pruned_reasons[reason] = pruned_reasons.get(reason, 0) + 1

    ctas_per_cluster = 2 if target.arch == "sm_100" else 1
    pdl_supported = target.arch in ("sm_90", "sm_100")

    for regime in regimes:
        for bm in block_ms:
            for bn in block_ns:
                for ns in stage_choices:
                    for use_pdl in pdl_choices:
                        total_candidates += 1

                        if use_pdl and not pdl_supported:
                            _prune("pdl_unsupported_on_target")
                            continue

                        if regime == "monolithic_mega_mhc_moe" and has_engram_hook:
                            _prune("engram_hook_blocks_monolithic_mega")
                            continue

                        if regime != "split_kernels":
                            if target.arch not in ("sm_100", "ascend950dt"):
                                _prune("persistent_symm_megakernel_requires_sm100_or_950dt")
                                continue
                            cluster_n = ctas_per_cluster * bn
                            if (intermediate_hidden * 2) % cluster_n != 0 or hidden % cluster_n != 0:
                                _prune("shape_not_divisible_by_cluster_n")
                                continue

                        # SMEM/UB tile footprint check (mirrors `get_pipeline_config_for_mega_moe_inference`)
                        block_k = 128 // max(1, mma_elem_bytes)
                        load_bm = max(1, bm // ctas_per_cluster)
                        sf_bm = ceil_align(bm, 128) if mma_elem_bytes == 1 else 0
                        sf_bn = bn if mma_elem_bytes == 1 else 0
                        sf_stage_bytes = (sf_bm + sf_bn) * (block_k // 32) if mma_elem_bytes == 1 else 0
                        stage_bytes = (load_bm * block_k + bn * block_k) * mma_elem_bytes + sf_stage_bytes + 16
                        # Union reuse `max(smem_cd_l1, smem_cd_l2)` (`sm100_fp8_fp4_mega_moe_inference.cuh:204-210`)
                        store_bm = 8 if bm <= 16 else (16 if bm <= 64 else (32 if bm <= 192 else 40))
                        epilogue_wgs = 2
                        cd_bytes = max(
                            epilogue_wgs * store_bm * (bn // 2) * 2 * mma_elem_bytes,
                            epilogue_wgs * store_bm * bn * 2,
                        )
                        dispatch_bytes = 24 * 1024 if regime != "split_kernels" else 4 * 1024
                        fixed_bytes = dispatch_bytes + cd_bytes
                        smem_needed = fixed_bytes + ns * stage_bytes
                        if smem_needed > smem_cap:
                            _prune("fast_memory_capacity_exceeded")
                            continue

                        # Compute analytical work + memory-traffic prior (strictly untrusted until on-device!)
                        m_blocks_per_expert = max(1, ceil(covered_toks / bm))
                        total_m_blocks = local_experts * m_blocks_per_expert
                        # Weight reload factor grows with m_blocks_per_expert; padding waste grows with bm.
                        pad_overhead = (m_blocks_per_expert * bm) / max(1.0, covered_toks)
                        weight_reload_cost = float(m_blocks_per_expert)

                        ring_info = None
                        kblock_hiding_frac = 0.0
                        if regime != "split_kernels":
                            ring_info = solve_megamoe_ring_schedule(
                                num_total_m_blocks=total_m_blocks,
                                num_sms=num_sms,
                                hidden=hidden,
                                intermediate_hidden=intermediate_hidden,
                                block_n=bn,
                                ctas_per_cluster=ctas_per_cluster,
                                block_m=bm,
                                elem_bytes=mma_elem_bytes,
                            )
                            if not (
                                ring_info["rkf_lean_tight"]["deadlock_free"]
                                and ring_info["rkf_lean_tight"]["generation_parity_safe"]
                            ):
                                _prune("persistent_ring_deadlock_or_parity_violation")
                                continue
                            # K-block bitmask hides `(nL1 - ratio) / nL1` of L1 tail (`kblock_bitmask_hides_l1_tail`)
                            n_l1 = (intermediate_hidden * 2) // bn
                            ratio = max(1, block_k // max(1, bn // 2))
                            kblock_hiding_frac = max(0.0, (n_l1 - ratio) / max(1, n_l1))

                        # Analytical proxy score (lower is better): balances weight reloads, padding,
                        # pipeline hiding, launch overhead, and HBM intermediate traffic.
                        launch_penalty = 0.25 if regime == "split_kernels" else (0.04 if regime == "kblock_pipelined_megamoe" else 0.02)
                        hbm_factor = 1.35 if regime == "split_kernels" else (1.0 - 0.18 * kblock_hiding_frac)
                        if regime == "monolithic_mega_mhc_moe":
                            hbm_factor *= 0.90  # Lazy shifted + pointer contract savings
                        pdl_bonus = 0.96 if use_pdl else 1.0
                        stage_bonus = 1.0 - min(0.08, 0.02 * (ns - 2))
                        score = (weight_reload_cost * 0.65 + pad_overhead * 0.35) * hbm_factor * pdl_bonus * stage_bonus + launch_penalty

                        survivors.append({
                            "regime": regime,
                            "block_m": bm,
                            "block_n": bn,
                            "num_stages": ns,
                            "use_pdl": use_pdl,
                            "smem_bytes": smem_needed,
                            "total_m_blocks": total_m_blocks,
                            "kblock_tail_hiding_pct": round(kblock_hiding_frac * 100.0, 1),
                            "ring_schedule": ring_info["rkf_lean_tight"] if ring_info else None,
                            "analytical_score": round(score, 4),
                        })

    survivors.sort(key=lambda c: (c["analytical_score"], c["smem_bytes"]))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "target": target.name,
        "problem": {
            "num_tokens": num_tokens,
            "hidden": hidden,
            "intermediate_hidden": intermediate_hidden,
            "num_experts": num_experts,
            "num_ranks": num_ranks,
            "num_topk": num_topk,
            "expected_tokens_per_expert": round(expected_toks_per_expert, 2),
            "has_engram_hook": has_engram_hook,
        },
        "search_stats": {
            "total_candidates": total_candidates,
            "pruned_candidates": total_candidates - len(survivors),
            "surviving_candidates": len(survivors),
            "prune_ratio_pct": round((total_candidates - len(survivors)) / max(1, total_candidates) * 100.0, 2),
            "pruned_by_reason": pruned_reasons,
            "search_wall_ms": elapsed_ms,
        },
        "epistemic_status": "analytical_prior_pending_multiseed_on_device_confirmation",
        "top_candidates": survivors[:5],
    }
