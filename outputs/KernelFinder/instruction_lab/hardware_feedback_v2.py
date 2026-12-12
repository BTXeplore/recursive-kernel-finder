"""Replay archived RTX 4060 Laptop SASS and timings on CPU.

The instruction graph is a static approximation. Occupancy, cache traffic and
latency are modeled. Archived device timings are used to evaluate the ranking.
"""
import argparse
from dataclasses import dataclass
import json
from math import ceil, exp
from pathlib import Path
import re
from statistics import median

from .evidence import entry_pattern, sass_metrics
from .targets import ASCEND_910B3, TargetSpec


# ---------------------------------------------------------------------------
# 1. Exact SM89 Integer Occupancy & SASS Register Dependency Graph Extractor
# ---------------------------------------------------------------------------

def ceil_div(n: int, d: int) -> int:
    return 0 if d <= 0 else (n + d - 1) // d


def ceil_align(x: int, g: int) -> int:
    return x if g <= 0 else ceil_div(x, g) * g


def sm89_active_warps(
    regs_per_thread: int,
    cta_threads: int = 256,
    smem_bytes: int = 0,
    max_warps_per_part: int = 12,
    num_partitions: int = 4,
    reg_file_per_part: int = 16384,
    max_ctas_per_sm: int = 24,
    warp_size: int = 32,
    reg_granularity: int = 8,
    smem_per_sm: int = 49152,
) -> int:
    """Integer occupancy model for the supplied SM resources, as in HardwareGraphWitness."""
    wpc = ceil_div(cta_threads, warp_size)
    if wpc <= 0:
        return 0
    rpw = ceil_align(regs_per_thread, reg_granularity) * warp_size
    if rpw <= 0:
        reg_warps_part = max_warps_per_part
    else:
        reg_warps_part = min(max_warps_per_part, reg_file_per_part // rpw)
    reg_ctas = (reg_warps_part * num_partitions) // wpc
    smem_ctas = max_ctas_per_sm if smem_bytes <= 0 else smem_per_sm // smem_bytes
    return min(max_ctas_per_sm, min(reg_ctas, smem_ctas)) * wpc


_INSN_RE = re.compile(
    r"^\s*/\*([\da-fA-F]+)\*/\s+(?:(@!?\w+)\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?)\s*;\s*$"
)
_REG_RE = re.compile(r"\b(U?R\d+|P[0-6])\b")


def _expand_reg(base_reg: str, count: int) -> set[str]:
    if base_reg.startswith("UR"):
        n = int(base_reg[2:])
        return {f"UR{n + i}" for i in range(count)}
    if base_reg.startswith("R"):
        n = int(base_reg[1:])
        return {f"R{n + i}" for i in range(count)}
    return {base_reg}


def _op_latency(full_op: str, weights: dict[str, int]) -> int:
    base = full_op.split(".")[0]
    if base in ("LDG", "LD"):
        return weights["LDG"]
    if base == "LDS":
        return weights["LDS"]
    if base == "MUFU":
        return weights["MUFU"]
    if base == "SHFL":
        return weights["SHFL"]
    if base in ("BAR", "WARPSYNC"):
        return weights["BAR"]
    if base in ("STG", "STS", "ST"):
        return weights["STG"]
    return weights["ALU"]


def _parse_operands_def_use(full_op: str, pred: str | None, ops_str: str) -> tuple[set[str], set[str]]:
    """Conservative SASS register def/use parser handling 128-bit quads, 64-bit pairs, predicates & stores."""
    base = full_op.split(".")[0]
    defs: set[str] = set()
    uses: set[str] = set()
    if pred:
        for r in _REG_RE.findall(pred):
            uses.add(r)

    if not ops_str or base in ("BAR", "WARPSYNC", "EXIT", "NOP", "BRA", "RET"):
        return defs, uses

    parts = [p.strip() for p in ops_str.split(",") if p.strip()]
    if not parts:
        return defs, uses

    # Stores: STG/STS [addr], src_reg -> no register def; addr + src_reg(quad/pair) are uses.
    if base in ("STG", "STS", "STL", "ST"):
        for idx, tok in enumerate(parts):
            regs = _REG_RE.findall(tok)
            if idx == 0:
                for r in regs:
                    # 64-bit pointer `[R16.64]` reads pair R16, R17.
                    if ".64" in tok and r.startswith("R"):
                        uses.update(_expand_reg(r, 2))
                    else:
                        uses.add(r)
            else:
                width = 4 if ".128" in full_op else (2 if ".64" in full_op else 1)
                for r in regs:
                    uses.update(_expand_reg(r, width))
        return defs, uses

    # Loads: LDG/LDS/LDL/ULDC dst, [addr]
    if base in ("LDG", "LDS", "LDL", "LD", "ULDC"):
        width = 4 if ".128" in full_op else (2 if ".64" in full_op else 1)
        dst_regs = _REG_RE.findall(parts[0])
        for r in dst_regs:
            defs.update(_expand_reg(r, width))
        for tok in parts[1:]:
            for r in _REG_RE.findall(tok):
                if ".64" in tok and r.startswith("R"):
                    uses.update(_expand_reg(r, 2))
                else:
                    uses.add(r)
        return defs, uses

    # Predicate-producing compares/SHFL/LOP3 with predicate destination(s).
    dst_width = 2 if (".WIDE" in full_op or ".64" in full_op or base == "CS2R") else 1
    if base in ("ISETP", "FSETP", "DSETP"):
        # First two operands are predicate outputs (P0, PT, ...).
        for tok in parts[:2]:
            defs.update(_REG_RE.findall(tok))
        for tok in parts[2:]:
            uses.update(_REG_RE.findall(tok))
        return defs, uses
    if base == "SHFL":
        # SHFL.BFLY PT, dst, src, ...
        if len(parts) >= 2:
            defs.update(_REG_RE.findall(parts[0]))
            defs.update(_REG_RE.findall(parts[1]))
            for tok in parts[2:]:
                uses.update(_REG_RE.findall(tok))
        return defs, uses
    if base == "LOP3" and len(parts) >= 2 and re.match(r"^P[0-6]$", parts[0]):
        defs.update(_REG_RE.findall(parts[0]))
        defs.update(_REG_RE.findall(parts[1]))
        for tok in parts[2:]:
            uses.update(_REG_RE.findall(tok))
        return defs, uses

    # Generic ALU/FMA/MOV/S2R/MUFU: first operand is destination, rest are sources.
    for r in _REG_RE.findall(parts[0]):
        defs.update(_expand_reg(r, dst_width))
    for tok in parts[1:]:
        uses.update(_REG_RE.findall(tok))
    return defs, uses


def extract_sass_dependency_graph(
    sass_text: str,
    cta_threads: int = 256,
    latency_weights: dict[str, int] | None = None,
    *, entry: str | None = None,
) -> dict[str, dict]:
    """Parse `.sass.txt` into per-stage static SASS RAW dependency graphs & occupancy profiles.

    All outputs are strictly static disassembly properties (distinct from dynamic CUPTI counters).
    """
    weights = latency_weights or {
        "LDG": 25,
        "LDS": 20,
        "MUFU": 8,
        "SHFL": 4,
        "BAR": 20,
        "STG": 4,
        "ALU": 4,
    }
    base_metrics = sass_metrics(sass_text,entry=entry)
    pattern = entry_pattern(entry)

    stage_insns: dict[str, list[dict]] = {}
    current_stage = None
    last_label = None

    for line in sass_text.splitlines():
        sym_m = re.match(r"^\s*(" + pattern + r"):\s*$", line)
        if sym_m:
            current_stage = sym_m.group(1)
            stage_insns[current_stage] = []
            last_label = None
            continue
        if re.match(r"^\s*\.section\s+", line):
            current_stage = None
            last_label = None
            continue
        if current_stage is None:
            continue
        m = _INSN_RE.match(line)
        if not m:
            if line.strip().endswith(":"):
                last_label = line.strip()[:-1]
            continue
        pc_hex, pred, full_op, ops_str = m.groups()
        base_op = full_op.split(".")[0]
        if base_op == "NOP":
            continue
        # Only the final unconditional branch to its own label is a
        # padding stub. Predicated EXIT often guards the entire compute body.
        previous = stage_insns[current_stage]
        stub = (base_op == "BRA" and not pred and last_label and
                ops_str.strip().strip("`()") == last_label and previous and
                previous[-1]["base_op"] == "EXIT" and not previous[-1]["pred"])
        last_label = None
        if stub:
            continue
        defs, uses = _parse_operands_def_use(full_op, pred, ops_str)
        stage_insns[current_stage].append({
            "pc": pc_hex,
            "pred": pred,
            "full_op": full_op,
            "base_op": base_op,
            "defs": defs,
            "uses": uses,
            "lat": _op_latency(full_op, weights),
        })

    out: dict[str, dict] = {}
    for stage_name, insns in sorted(stage_insns.items()):
        n = len(insns)
        # Backward liveness over straight-line SASS to capture live R* registers crossing each BAR.
        live_after: list[set[str]] = [set() for _ in range(n + 1)]
        for i in range(n - 1, -1, -1):
            live_after[i] = (live_after[i + 1] - insns[i]["defs"]) | insns[i]["uses"]

        # Forward RAW DAG & barrier-delimited phased critical path.
        last_def_u: dict[str, int] = {}
        last_def_w: dict[str, int] = {}
        raw_cp_u = 0
        raw_cp_w = 0

        phase_offset_w = 0
        phase_max_w = 0
        phase_def_w: dict[str, int] = {}
        live_r_at_bars: list[int] = []
        bar_count = 0
        mufu_count = 0
        ldg_waves = 0
        pending_ldg_regs: set[str] = set()
        inflight_ldg = 0
        max_inflight_ldg = 0

        for i, ins in enumerate(insns):
            base = ins["base_op"]
            if base == "MUFU":
                mufu_count += 1

            # Track independent LDG waves (MLP proxy): a wave breaks when an instruction consumes
            # a register produced by an outstanding LDG or hits a barrier.
            if ins["uses"] & pending_ldg_regs:
                pending_ldg_regs.clear()
                inflight_ldg = 0
            if base == "LDG":
                if inflight_ldg == 0:
                    ldg_waves += 1
                inflight_ldg += 1
                max_inflight_ldg = max(max_inflight_ldg, inflight_ldg)
                pending_ldg_regs.update(ins["defs"])

            if base == "BAR":
                bar_count += 1
                pending_ldg_regs.clear()
                inflight_ldg = 0
                live_r = sum(1 for r in live_after[i + 1] if r.startswith("R"))
                live_r_at_bars.append(live_r)
                # Barrier serializes all prior phase ops before next phase starts.
                phase_offset_w = max(phase_offset_w, phase_max_w) + ins["lat"]
                phase_max_w = phase_offset_w
                phase_def_w.clear()
                # Also lift global RAW critical path across explicit CTA barrier.
                raw_cp_u += 1
                raw_cp_w = max(raw_cp_w, phase_offset_w)
                continue

            u_in = max((last_def_u.get(r, 0) for r in ins["uses"]), default=0)
            w_in = max((last_def_w.get(r, 0) for r in ins["uses"]), default=0)
            u_out = u_in + 1
            w_out = w_in + ins["lat"]
            raw_cp_u = max(raw_cp_u, u_out)
            raw_cp_w = max(raw_cp_w, w_out)
            for r in ins["defs"]:
                last_def_u[r] = u_out
                last_def_w[r] = w_out

            pw_in = max((phase_def_w.get(r, phase_offset_w) for r in ins["uses"]), default=phase_offset_w)
            pw_out = pw_in + ins["lat"]
            phase_max_w = max(phase_max_w, pw_out)
            for r in ins["defs"]:
                phase_def_w[r] = pw_out

        bm = base_metrics.get(stage_name, {})
        regs = bm.get("registers")
        aw = sm89_active_warps(regs, cta_threads=cta_threads) if regs else None
        out[stage_name] = {
            "stage": stage_name,
            "registers": regs,
            "cta_threads": cta_threads,
            "sm89_active_warps": aw,
            "sm89_occupancy_pct": round(100.0 * aw / 48.0, 2) if aw is not None else None,
            "active_instructions": n,
            "total_instructions_raw": int(bm.get("total_instructions", n)),
            "static_ldg_total": int(bm.get("static_ldg_total", 0)),
            "static_stg_total": int(bm.get("static_stg_total", 0)),
            "static_ldg_128": int(bm.get("static_ldg_128", 0)),
            "static_stg_128": int(bm.get("static_stg_128", 0)),
            "static_bar": bar_count,
            "static_shfl": int(bm.get("static_shfl", 0)),
            "static_mufu": mufu_count,
            "static_spill_ops": int(bm.get("static_local_spill_ops", 0)),
            "frame_size_bytes": bm.get("frame_size_bytes"),
            "raw_cp_unweighted": raw_cp_u,
            "raw_cp_weighted": raw_cp_w,
            "phased_cp_weighted": phase_max_w,
            "ldg_waves": ldg_waves,
            "max_inflight_ldg": max_inflight_ldg,
            "live_r_at_bars": live_r_at_bars,
            "max_live_r_at_bar": max(live_r_at_bars, default=0),
        }
    return out


# ---------------------------------------------------------------------------
# 2. Paradox-Safe Two-Tier HardwareGraphWitness (Mirror of HardwareGraphWitness.lean)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeasWitness:
    regs_per_thread: int
    cta_threads: int
    fast_bytes: int
    frame_bytes: int
    spill_ops: int


@dataclass(frozen=True)
class CostWitness:
    work: int
    crit_path: int
    occ_weighted_work: int
    dram_bytes: int
    l2_bytes: int
    peak_stage_working_bytes: int
    peak_stage_2d_writes: int
    bar_in_l2_stages: int = 0
    downstream_bar_cp: int = 0
    err_bound: int = 0


@dataclass(frozen=True)
class HardwareGraphWitness:
    feas: FeasWitness
    cost: CostWitness


def compose_graph_seq(
    a: HardwareGraphWitness,
    b: HardwareGraphWitness,
    handoff_latency: int = 0,
    dram_spill_bytes: int = 0,
    l2_handoff_bytes: int = 0,
) -> HardwareGraphWitness:
    """Exact Python mirror of `HardwareGraphWitness.composeSeq`."""
    return HardwareGraphWitness(
        feas=FeasWitness(
            regs_per_thread=max(a.feas.regs_per_thread, b.feas.regs_per_thread),
            cta_threads=max(a.feas.cta_threads, b.feas.cta_threads),
            fast_bytes=max(a.feas.fast_bytes, b.feas.fast_bytes),
            frame_bytes=a.feas.frame_bytes + b.feas.frame_bytes,
            spill_ops=a.feas.spill_ops + b.feas.spill_ops,
        ),
        cost=CostWitness(
            work=a.cost.work + b.cost.work,
            crit_path=a.cost.crit_path + b.cost.crit_path + handoff_latency,
            occ_weighted_work=a.cost.occ_weighted_work + b.cost.occ_weighted_work,
            dram_bytes=a.cost.dram_bytes + b.cost.dram_bytes + dram_spill_bytes,
            l2_bytes=a.cost.l2_bytes + b.cost.l2_bytes + l2_handoff_bytes,
            peak_stage_working_bytes=max(a.cost.peak_stage_working_bytes, b.cost.peak_stage_working_bytes),
            peak_stage_2d_writes=max(a.cost.peak_stage_2d_writes, b.cost.peak_stage_2d_writes),
            bar_in_l2_stages=a.cost.bar_in_l2_stages + b.cost.bar_in_l2_stages,
            downstream_bar_cp=a.cost.downstream_bar_cp + b.cost.downstream_bar_cp,
            err_bound=a.cost.err_bound + b.cost.err_bound,
        ),
    )


def safe_dominates(a: HardwareGraphWitness, b: HardwareGraphWitness) -> bool:
    """Paradox-safe dominance mirroring `HardwareGraphWitness.SafeDominates`.

    Unlike legacy `HardwareWitness.Dominates`, this NEVER prunes a split plan whose peak
    2D working set, peak 2D write stream count, L2-aware DRAM traffic, L2-stage barrier count,
    downstream barrier-exposed critical path, occupancy-weighted work, or critical path
    strictly beats another plan.
    """
    return (
        a.feas.regs_per_thread <= b.feas.regs_per_thread
        and a.feas.cta_threads <= b.feas.cta_threads
        and a.feas.fast_bytes <= b.feas.fast_bytes
        and a.feas.frame_bytes <= b.feas.frame_bytes
        and a.feas.spill_ops <= b.feas.spill_ops
        and a.cost.work <= b.cost.work
        and a.cost.crit_path <= b.cost.crit_path
        and a.cost.occ_weighted_work <= b.cost.occ_weighted_work
        and a.cost.dram_bytes <= b.cost.dram_bytes
        and a.cost.l2_bytes <= b.cost.l2_bytes
        and a.cost.peak_stage_working_bytes <= b.cost.peak_stage_working_bytes
        and a.cost.peak_stage_2d_writes <= b.cost.peak_stage_2d_writes
        and a.cost.bar_in_l2_stages <= b.cost.bar_in_l2_stages
        and a.cost.downstream_bar_cp <= b.cost.downstream_bar_cp
        and a.cost.err_bound <= b.cost.err_bound
    )


# ---------------------------------------------------------------------------
# 3. 24 MiB L2-Conservation + SASS Dependency & Occupancy Physical Plan Model
# ---------------------------------------------------------------------------

def _rank_list(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman_rank_corr(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    rx = _rank_list(xs)
    ry = _rank_list(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return 0.0 if dx == 0.0 or dy == 0.0 else round(num / (dx * dy), 4)


def _infer_2d_tensors(report: dict, plan_json: dict | None = None) -> set[str]:
    """Identify full 2D `(row, feature)` tensors from `plan.json['analysis']` (exact) or fallback."""
    if plan_json and "analysis" in plan_json:
        an = plan_json["analysis"]
        two_d: set[str] = set()
        for name, axes in an.get("input_axes", {}).items():
            if "row" in axes and "feature" in axes:
                two_d.add(name)
        for step in an.get("steps", []):
            axes = step.get("axes", [])
            if "row" in axes and "feature" in axes:
                two_d.add(step["name"])
        if two_d:
            return two_d

    stages = report.get("stages", {})
    all_bufs: set[str] = set()
    for st in stages.values():
        all_bufs.update(st.get("reads", []))
        all_bufs.update(st.get("writes", []))
    one_d_names = {"s", "s1", "s2", "t", "w1", "w2", "w_gate", "w_up", "w_down", "b1", "b2", "scale", "bias"}
    return {name for name in all_bufs if name not in one_d_names and not (name.startswith("w") and len(name) <= 3)}


def analyze_plan_l2_sass(
    plan_key: str,
    stage_names: list[str],
    stages_meta: dict[str, dict],
    sass_graphs: dict[str, dict],
    tensor_2d_bytes: int,
    two_d_tensors: set[str],
    l2_bytes: int = 24 * 1024 * 1024,
    dram_gb_s: float = 230.0,
    l2_gb_s: float = 1500.0,
    sm_count: int = 24,
    sm_ghz: float = 2.505,
    launch_us: float = 1.2,
    rows: int = 724,
    dual_write_overflow_frac: float = 0.0,
) -> dict:
    """Estimate cost with a working-set model, assumed bandwidths and static SASS features."""
    all_2d_touched: set[str] = set()
    stage_2d_reads: list[set[str]] = []
    stage_2d_writes: list[set[str]] = []
    stage_ws_bytes: list[int] = []

    for st_name in stage_names:
        st = stages_meta[st_name]
        r2 = set(st.get("reads", [])) & two_d_tensors
        w2 = set(st.get("writes", [])) & two_d_tensors
        stage_2d_reads.append(r2)
        stage_2d_writes.append(w2)
        ws = len(r2 | w2) * tensor_2d_bytes
        stage_ws_bytes.append(ws)
        all_2d_touched.update(r2 | w2)

    total_unique_bytes = len(all_2d_touched) * tensor_2d_bytes
    peak_ws_bytes = max(stage_ws_bytes, default=0)
    peak_2d_writes = max((len(w2) for w2 in stage_2d_writes), default=0)

    # First-principles 24 MiB write-back L2 conservation model.
    total_l2_bytes = 0.0
    dram_bytes = 0.0
    l2_dirty_saved_bytes = 0.0
    reread_miss_bytes = 0.0
    dual_write_penalty_bytes = 0.0

    if total_unique_bytes <= l2_bytes:
        # Small-shape regime (e.g., 724x128 = 1.48 MB << 24 MiB): entire working set stays resident in L2.
        dram_bytes = 0.0
        for r2, w2 in zip(stage_2d_reads, stage_2d_writes):
            total_l2_bytes += (len(r2) + len(w2)) * tensor_2d_bytes
    else:
        # Large-shape regime (> 24 MiB L2): baseline unique cold reads + dirty writes.
        dram_bytes = float(total_unique_bytes)
        seen_before: set[str] = set()
        raw_dirty_saved = 0.0
        for idx, (r2, w2) in enumerate(zip(stage_2d_reads, stage_2d_writes)):
            ws = stage_ws_bytes[idx]
            total_l2_bytes += (len(r2) + len(w2)) * tensor_2d_bytes
            # Re-read of a previously touched 2D tensor misses L2 when current stage WS > L2.
            for t in r2:
                if t in seen_before and ws > l2_bytes:
                    miss_frac = min(1.0, (ws - l2_bytes) / max(1.0, float(ws)))
                    reread_miss_bytes += tensor_2d_bytes * miss_frac
            # Single-write output immediately reused by a later stage gets promoted in write-back L2,
            # allowing dirty-writeback coalescing across warmed CUDA Graph replays.
            if len(w2) == 1:
                out_t = next(iter(w2))
                consumer_ws = [
                    stage_ws_bytes[j]
                    for j in range(idx + 1, len(stage_names))
                    if out_t in stage_2d_reads[j]
                ]
                if consumer_ws:
                    c_ws = max(consumer_ws)
                    fit_ratio = min(1.0, l2_bytes / max(1.0, float(c_ws)))
                    overflow_ratio = min(1.0, l2_bytes / max(1.0, float(total_unique_bytes - l2_bytes)))
                    raw_dirty_saved = max(raw_dirty_saved, tensor_2d_bytes * fit_ratio * overflow_ratio)
            elif len(w2) >= 2 and ws > l2_bytes and dual_write_overflow_frac > 0.0:
                dual_write_penalty_bytes += tensor_2d_bytes * dual_write_overflow_frac
            seen_before.update(r2 | w2)

        # Total dirty coalesced retention in 24 MiB streaming L2 cannot exceed one promoted handoff tensor.
        l2_dirty_saved_bytes = min(raw_dirty_saved, float(tensor_2d_bytes))
        dram_bytes = max(
            float(tensor_2d_bytes),
            dram_bytes + reread_miss_bytes + dual_write_penalty_bytes - l2_dirty_saved_bytes,
        )

    # Occupancy-weighted SASS dependency & barrier serialization time.
    # Physical rule: inside DRAM-overflow stages (ws > L2), DRAM latency hides per-thread CP;
    # inside L2-resident stages (ws <= L2), BAR.SYNC walls and phased CP are directly exposed!
    dram_us = (dram_bytes / (dram_gb_s * 1e9)) * 1e6
    l2_us = (total_l2_bytes / (l2_gb_s * 1e9)) * 1e6
    dep_occ_us = 0.0
    total_work = 0
    total_cp = 0
    total_occ_work = 0
    max_regs = 0
    total_bar = 0
    bar_in_l2_bound_stages = 0

    for idx, st_name in enumerate(stage_names):
        g = sass_graphs.get(st_name, {})
        regs = int(g.get("registers", 32))
        aw = max(1, int(g.get("sm89_active_warps", 48)))
        occ = aw / 48.0
        insns = int(g.get("active_instructions", 64))
        cp_w = int(g.get("phased_cp_weighted", 50))
        bar = int(g.get("static_bar", 0))
        mufu = int(g.get("static_mufu", 0))

        max_regs = max(max_regs, regs)
        total_bar += bar
        total_work += insns
        total_cp += cp_w
        total_occ_work += ceil_div(insns * 48, aw)

        active_ctas = max(1, aw // 8)
        waves = ceil(rows / max(1, sm_count * active_ctas))
        t_cp_us = (waves * cp_w) / (sm_ghz * 1e3)
        t_sfu_us = (waves * mufu * 8.0) / (sm_ghz * 1e3)
        stage_l2_bound = stage_ws_bytes[idx] <= l2_bytes
        if stage_l2_bound:
            if bar > 0:
                bar_in_l2_bound_stages += 1
            # Exposed critical path & barrier stall inside L2-resident stage.
            dep_occ_us += 0.35 * (t_cp_us / occ) + (1.2 * waves * bar * 20.0) / (sm_ghz * 1e3)
        else:
            # DRAM-bound stage: only heavy SFU pressure & extreme low-occupancy stall bleed through.
            dep_occ_us += 0.12 * t_sfu_us + max(0.0, (1.0 / occ) - 1.25) * 0.15 * t_cp_us

    pred_us = dram_us + 0.35 * l2_us + dep_occ_us + len(stage_names) * launch_us

    # Construct the Lean-mirroring HardwareGraphWitness for paradox-safe dominance checks.
    plan_witness = None
    for idx, st_name in enumerate(stage_names):
        g = sass_graphs.get(st_name, {})
        regs = int(g.get("registers", 32))
        cta = int(g.get("cta_threads", 256))
        aw = max(1, int(g.get("sm89_active_warps", 48)))
        insns = int(g.get("active_instructions", 64))
        cp_w = int(g.get("phased_cp_weighted", 50))
        bar = int(g.get("static_bar", 0))
        bar_l2 = 1 if (bar > 0 and stage_ws_bytes[idx] <= l2_bytes) else 0
        down_bar_cp = (bar * cp_w) if idx > 0 else 0
        stage_w = HardwareGraphWitness(
            feas=FeasWitness(
                regs_per_thread=regs,
                cta_threads=cta,
                fast_bytes=0,
                frame_bytes=int(g.get("frame_size_bytes", 0)),
                spill_ops=int(g.get("static_spill_ops", 0)),
            ),
            cost=CostWitness(
                work=insns,
                crit_path=cp_w,
                occ_weighted_work=ceil_div(insns * 48, aw),
                dram_bytes=int(round(dram_bytes)) if idx == 0 else 0,
                l2_bytes=(len(stage_2d_reads[idx]) + len(stage_2d_writes[idx])) * tensor_2d_bytes,
                peak_stage_working_bytes=stage_ws_bytes[idx],
                peak_stage_2d_writes=len(stage_2d_writes[idx]),
                bar_in_l2_stages=bar_l2,
                downstream_bar_cp=down_bar_cp,
                err_bound=0,
            ),
        )
        plan_witness = stage_w if plan_witness is None else compose_graph_seq(plan_witness, stage_w)

    return {
        "plan": plan_key,
        "kernels": len(stage_names),
        "pred_us": round(pred_us, 3),
        "est_dram_mb": round(dram_bytes / 1e6, 3),
        "est_l2_saved_mb": round(l2_dirty_saved_bytes / 1e6, 3),
        "peak_stage_ws_mib": round(peak_ws_bytes / (1024 * 1024), 2),
        "peak_stage_2d_writes": peak_2d_writes,
        "max_regs": max_regs,
        "total_work": total_work,
        "total_crit_path": total_cp,
        "total_occ_weighted_work": total_occ_work,
        "total_bar": total_bar,
        "bar_in_l2_bound_stages": bar_in_l2_bound_stages,
        "witness": plan_witness,
    }


def diagnose_refutation_cuts(plan_eval: dict, l2_bytes: int = 24 * 1024 * 1024) -> list[dict]:
    """Suggest cut experiments from modeled costs. The archives contain no cache hit counters."""
    cuts = []
    l2_mib = l2_bytes / (1024 * 1024)
    if plan_eval["peak_stage_2d_writes"] >= 2 and plan_eval["peak_stage_ws_mib"] > l2_mib:
        cuts.append({
            "kind": "l2_dual_output_thrash",
            "severity": "high",
            "detail": (
                f"Across stages, peak 2D writes = {plan_eval['peak_stage_2d_writes']} and "
                f"peak working set = {plan_eval['peak_stage_ws_mib']} MiB vs {l2_mib:.1f} MiB L2. "
                f"Test a cut between output writes."
            ),
            "action": "insert_neck_cut_between_2d_outputs",
        })
    elif plan_eval["peak_stage_ws_mib"] > l2_mib:
        cuts.append({
            "kind": "l2_working_set_overflow",
            "severity": "medium",
            "detail": (
                f"Stage working set {plan_eval['peak_stage_ws_mib']} MiB exceeds {l2_mib:.1f} MiB L2."
            ),
            "action": "prefer_coarser_precision_or_tile_cut",
        })
    if plan_eval["bar_in_l2_bound_stages"] > 0:
        cuts.append({
            "kind": "barrier_in_l2_bound_stage",
            "severity": "medium",
            "detail": (
                f"{plan_eval['bar_in_l2_bound_stages']} L2-resident stage(s) contain BAR.SYNC walls; "
                f"hoist reduction into preceding DRAM-bound stage to leave tail barrier-free."
            ),
            "action": "hoist_reduction_into_dram_bound_stage",
        })
    if plan_eval["max_regs"] > 48:
        cuts.append({
            "kind": "occupancy_cliff",
            "severity": "low",
            "detail": f"Peak registers={plan_eval['max_regs']} drops SM89 active warps below 40/48.",
            "action": "split_high_reg_tail_or_reduce_unroll",
        })
    return cuts


def evaluate_evidence_corpus(
    evidence_dir: Path,
    l2_bytes: int = 24 * 1024 * 1024,
    dual_write_overflow_frac: float = 0.0,
) -> dict:
    """Run offline SASS dependency + 24 MiB L2 reduction over an archived evidence directory."""
    evidence_dir = Path(evidence_dir)
    rep = json.loads((evidence_dir / "report.json").read_text(encoding="utf-8"))
    if (rep.get("architecture"), rep.get("device")) != ("sm_89", "NVIDIA GeForce RTX 4060 Laptop GPU"):
        raise ValueError("this replay is calibrated for RTX 4060 Laptop archives")
    plan_path = evidence_dir / "plan.json"
    plan_json = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else None
    sass_text = (evidence_dir / "kernels.sass.txt").read_text(encoding="utf-8", errors="replace")
    cta = int(rep.get("block", 256))
    shape = rep["shape"]
    rows = int(shape["row"])
    feature = int(shape["feature"])
    tensor_2d_bytes = rows * feature * 4  # FP32 archived corpora

    sass_graphs = extract_sass_dependency_graph(sass_text, cta_threads=cta)
    two_d_tensors = _infer_2d_tensors(rep, plan_json)
    stages_meta = rep["stages"]
    plan_costs = rep.get("plan_costs") or (plan_json.get("plan_costs") if plan_json else None) or {}

    items = []
    for plan_key, cand in rep["candidates"].items():
        stage_names = plan_key.split("/")
        for stage in stage_names:
            if stage not in sass_graphs or not sass_graphs[stage]["active_instructions"] or not sass_graphs[stage]["registers"]:
                raise ValueError(f"{plan_key} lacks decoded SASS or register evidence for {stage}")
        # Measured latency: median across confirmation/screening trials.
        meas_us = float(median(t["median_us"] for t in cand["trials"]))
        ev = analyze_plan_l2_sass(
            plan_key=plan_key,
            stage_names=stage_names,
            stages_meta=stages_meta,
            sass_graphs=sass_graphs,
            tensor_2d_bytes=tensor_2d_bytes,
            two_d_tensors=two_d_tensors,
            l2_bytes=l2_bytes,
            rows=rows,
            dual_write_overflow_frac=dual_write_overflow_frac,
        )
        ev["measured_us"] = meas_us
        if plan_key in plan_costs:
            ev["logical_io_elements"] = int(plan_costs[plan_key]["logical_io_elements"])
        else:
            # Compute logical I/O elements directly from stage metadata for legacy evidence schemas.
            elems = 0
            for st_name in stage_names:
                st = stages_meta[st_name]
                for buf in list(st.get("reads", [])) + list(st.get("writes", [])):
                    elems += (rows * feature) if buf in two_d_tensors else (rows if buf in ("s", "t", "s1", "s2") else feature)
            ev["logical_io_elements"] = elems
        ev["refutation_cuts"] = diagnose_refutation_cuts(ev, l2_bytes=l2_bytes)
        items.append(ev)

    by_meas = sorted(items, key=lambda x: x["measured_us"])
    by_pred = sorted(items, key=lambda x: (x["pred_us"], x["plan"]))
    by_logio = sorted(items, key=lambda x: (x["logical_io_elements"], x["plan"]))

    # Check whether `safe_dominates` ever prunes the true #1 winner!
    true_winner = by_meas[0]
    winner_pruned_by = [
        other["plan"]
        for other in items
        if other["plan"] != true_winner["plan"]
        and safe_dominates(other["witness"], true_winner["witness"])
    ]

    meas_vals = [x["measured_us"] for x in items]
    pred_vals = [x["pred_us"] for x in items]
    logio_vals = [float(x["logical_io_elements"]) for x in items]

    top3_true = {x["plan"] for x in by_meas[:3]}
    top3_pred = {x["plan"] for x in by_pred[:3]}

    return {
        "evidence_dir": str(evidence_dir),
        "shape": shape,
        "plans_evaluated": len(items),
        "true_top1": true_winner["plan"],
        "pred_top1": by_pred[0]["plan"],
        "logio_top1": by_logio[0]["plan"],
        "top1_match": by_pred[0]["plan"] == true_winner["plan"],
        "top3_overlap": len(top3_true & top3_pred),
        "spearman_l2_sass": spearman_rank_corr(meas_vals, pred_vals),
        "spearman_logical_io": spearman_rank_corr(meas_vals, logio_vals),
        "winner_falsely_pruned_by_safe_dominates": winner_pruned_by,
        "ranked_plans": [
            {k: v for k, v in x.items() if k != "witness"}
            for x in by_meas
        ],
    }


# ---------------------------------------------------------------------------
# 4. TpuGraphs-Style Pairwise Hardware Ranking Feedback (Untrusted Proposer)
# ---------------------------------------------------------------------------

def plan_feature_vector(plan_eval: dict) -> list[float]:
    """Scale-normalized hardware dependency + L2 feature vector for pairwise ranking."""
    return [
        plan_eval["est_dram_mb"] / 50.0,
        plan_eval["peak_stage_ws_mib"] / 32.0,
        float(plan_eval["peak_stage_2d_writes"]) / 2.0,
        float(plan_eval["kernels"]) / 5.0,
        float(plan_eval["total_occ_weighted_work"]) / 500.0,
        float(plan_eval["total_crit_path"]) / 500.0,
        float(plan_eval["bar_in_l2_bound_stages"]),
    ]


class PairwiseHardwareRanker:
    """Lightweight TpuGraphs-style logistic pairwise ranker (pure Python, zero external deps).

    Role in RKF architecture:
    - Strictly an UNTRUSTED PROPOSER / search-ordering prior trained on `(features, measured_us)` pairs.
    - NEVER decides hard legality (Lean 4 `FeasWitness`) and NEVER declares a winner without
      independent multi-seed confirmation (`plan_selection.py`).
    """

    def __init__(self, dim: int = 7, l2_reg: float = 1e-2):
        self.dim = dim
        self.l2_reg = l2_reg
        # Physically signed initial prior (higher DRAM/WS/dual-writes/barriers -> slower).
        self.weights = [1.0, 0.25, 0.35, 0.15, 0.1, 0.05, 0.2][:dim]
        if len(self.weights) < dim:
            self.weights.extend([0.0] * (dim - len(self.weights)))
        self.pairs_seen = 0

    def score(self, feats: list[float]) -> float:
        return sum(w * x for w, x in zip(self.weights, feats))

    def fit(
        self,
        samples: list[tuple[list[float], float]],
        epochs: int = 120,
        lr: float = 0.2,
        min_rel_margin: float = 0.01,
    ) -> dict:
        """Train via Bradley-Terry / RankNet pairwise logistic loss on `(features, measured_us)`."""
        pairs = []
        n = len(samples)
        for i in range(n):
            fi, ti = samples[i]
            for j in range(i + 1, n):
                fj, tj = samples[j]
                denom = max(1e-9, min(ti, tj))
                if abs(ti - tj) / denom < min_rel_margin:
                    continue
                if ti < tj:
                    # i is faster -> want score(fj) > score(fi) => w . (fj - fi) > 0
                    diff = [b - a for a, b in zip(fi, fj)]
                else:
                    diff = [a - b for a, b in zip(fi, fj)]
                pairs.append(diff)

        if not pairs:
            return {"pairs": 0, "train_pairwise_acc": None, "weights": list(self.weights)}

        for _ in range(epochs):
            grad = [self.l2_reg * w for w in self.weights]
            for diff in pairs:
                margin = sum(w * d for w, d in zip(self.weights, diff))
                margin_clamped = max(-30.0, min(30.0, margin))
                # d/dw log(1 + exp(-margin)) = -sigmoid(-margin) * diff
                prob_wrong = 1.0 / (1.0 + exp(margin_clamped))
                for k in range(self.dim):
                    grad[k] -= prob_wrong * diff[k] / len(pairs)
            for k in range(self.dim):
                self.weights[k] -= lr * grad[k]

        self.pairs_seen += len(pairs)
        acc = self.pairwise_accuracy(samples, min_rel_margin=min_rel_margin)
        return {
            "pairs": len(pairs),
            "train_pairwise_acc": round(acc, 4),
            "weights": [round(w, 4) for w in self.weights],
        }

    def pairwise_accuracy(
        self,
        samples: list[tuple[list[float], float]],
        min_rel_margin: float = 0.01,
    ) -> float | None:
        correct = 0
        total = 0
        n = len(samples)
        for i in range(n):
            fi, ti = samples[i]
            si = self.score(fi)
            for j in range(i + 1, n):
                fj, tj = samples[j]
                denom = max(1e-9, min(ti, tj))
                if abs(ti - tj) / denom < min_rel_margin:
                    continue
                sj = self.score(fj)
                total += 1
                if (ti < tj and si < sj) or (tj < ti and sj < si):
                    correct += 1
        return correct / total if total else None


def audit_g42_stage2_for_910b3(
    block_m: int,
    block_k: int,
    outputs: int = 24,
    output_pad: int | None = None,
    mode: str = "aiv_fp32",
    bufs: int = 1,
    pretransposed_w: bool = True,
    rows: int = 64,
    has_mask_n: bool = True,
    nd_format_guard: bool = True,
    target: TargetSpec = ASCEND_910B3,
) -> dict:
    """Static hardware refutation gate catching all 6 Ascend 910B3 G42 Stage-2 hazards pre-NPU.

    Modes:
    - `aiv_fp32`: Pure AIV Vector IEEE FP32 outer/dot reduction (zero Cube FP32 degradation, zero CV sync).
    - `cube_dual_bf16`: Ozaki dual-BF16 Cube `tl.dot` (`W = W_hi + W_lo`) preserving `< 2e-5` FP32 accuracy.
    - `cube_fp32_dot`: Legacy FP32 `tl.dot` (REJECTED on 910B3 because DaVinci A2 Cube lacks native FP32).
    """
    eff_pad = outputs if output_pad is None else output_pad
    is_pow2 = lambda v: v > 0 and (v & (v - 1)) == 0
    refutations = []

    # Hazard 1: Non-power-of-2 tl.arange / missing column mask.
    if not is_pow2(eff_pad):
        refutations.append({
            "kind": "non_pow2_arange",
            "fatal": True,
            "detail": f"OUTPUT_PAD={eff_pad} is not a power of 2; Triton-Ascend/BiShengIR rejects tl.arange(0, {eff_pad}).",
        })
    if eff_pad > outputs and not has_mask_n:
        refutations.append({
            "kind": "missing_col_mask",
            "fatal": True,
            "detail": f"Padded OUTPUT_PAD={eff_pad} > OUTPUTS={outputs} without mask_n causes HBM out-of-bounds read/write.",
        })

    # Hazard 2: DaVinci A2 Cube has NO native IEEE FP32xFP32 (HF32/BF16 degrades > 2e-5 Sinkhorn contract).
    if mode == "cube_fp32_dot" and "fp32" not in target.mat_native_dtypes:
        refutations.append({
            "kind": "cube_fp32_unsupported",
            "fatal": True,
            "detail": (
                f"{target.name} matrix engine native dtypes={list(target.mat_native_dtypes)} exclude FP32; "
                f"FP32 tl.dot degrades precision beyond 2e-5 Sinkhorn contract. Use `aiv_fp32` or `cube_dual_bf16`."
            ),
        })

    # Hazard 3: Realistic peak live UB footprint (accounting for BF16->FP32 widen, x*x temp, padded W, masks).
    x_bf16_bytes = block_m * block_k * 2
    x_fp32_bytes = block_m * block_k * 4
    x_sq_tmp_bytes = block_m * block_k * 4
    if mode == "cube_dual_bf16":
        # 3-slice Ozaki BF16 weights streamed one slice at a time in [BLOCK_K, OUTPUT_PAD] -> 1 slice live in UB.
        w_bytes = block_k * eff_pad * 2
        trans_bytes = 0 if pretransposed_w else block_k * eff_pad * 2
    else:
        w_bytes = block_k * eff_pad * 4
        trans_bytes = 0 if pretransposed_w else block_k * eff_pad * 4
    acc_bytes = block_m * eff_pad * 4 + block_m * 4
    mask_bytes = (block_m + block_k + eff_pad) * 4 + 4096  # scalar/predicate/compiler scratch overhead

    stream_bytes = x_bf16_bytes + w_bytes
    compute_live_bytes = x_fp32_bytes + x_sq_tmp_bytes + trans_bytes + acc_bytes + mask_bytes
    peak_ub_bytes = bufs * stream_bytes + compute_live_bytes
    usable_ub = target.effective_fast_bytes
    if peak_ub_bytes > usable_ub:
        refutations.append({
            "kind": "ub_capacity_overflow",
            "fatal": True,
            "detail": (
                f"Estimated peak UB={peak_ub_bytes} B ({peak_ub_bytes/1024:.1f} KiB) exceeds "
                f"{target.name} usable UB={usable_ub} B ({usable_ub/1024:.1f} KiB; physical={target.onchip_fast_bytes/1024:.0f} KiB)."
            ),
        })

    # Hazard 4: Core under-occupancy on 910B3 (40 AIV / 20 AIC).
    aiv_cores = dict(target.core_counts).get("aiv", 40)
    programs = ceil_div(rows, block_m)
    if rows >= 16 and programs < min(aiv_cores // 2, rows):
        refutations.append({
            "kind": "core_under_occupancy",
            "fatal": False,
            "detail": f"rows={rows} with BLOCK_M={block_m} launches only {programs} program(s) across {aiv_cores} AIV cores.",
        })

    # Hazard 5: Repeated inner-loop transpose of static weight matrix W.
    if not pretransposed_w:
        refutations.append({
            "kind": "redundant_inner_transpose",
            "fatal": False,
            "detail": "Weight W is static at inference; pre-transpose & pad to [FEATURES, OUTPUT_PAD] once offline.",
        })

    # Hazard 6: Missing ND_FORMAT=2 guard against upstream FRACTAL_NZ tensors.
    if not nd_format_guard:
        refutations.append({
            "kind": "missing_nd_format_guard",
            "fatal": False,
            "detail": "Guard torch_npu.get_npu_format(x) == 2 (ND) before Triton-Ascend launch.",
        })

    fatal = [r for r in refutations if r["fatal"]]
    return {
        "target": target.name,
        "mode": mode,
        "block_m": block_m,
        "block_k": block_k,
        "output_pad": eff_pad,
        "bufs": bufs,
        "peak_ub_bytes": peak_ub_bytes,
        "peak_ub_kib": round(peak_ub_bytes / 1024.0, 2),
        "usable_ub_kib": round(usable_ub / 1024.0, 2),
        "programs_launched": programs,
        "legal": len(fatal) == 0,
        "fatal_count": len(fatal),
        "warning_count": len(refutations) - len(fatal),
        "refutations": refutations,
    }


def main():
    archives = {"gemma": "evidence-3840-gemma", "moe-gate": "evidence-3840-moe-gate", "small": "evidence-4060"}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", choices=archives, help="packaged FP32 archive from the RTX 4060 Laptop")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent / archives[args.archive]
    result = evaluate_evidence_corpus(directory)
    print(json.dumps({
        "archive": archives[args.archive],
        "evidence": "CPU model ranking compared with archived device timings",
        "shape": result["shape"],
        "plans": result["plans_evaluated"],
        "predicted_fastest": result["pred_top1"],
        "measured_fastest": result["true_top1"],
        "top3_overlap": result["top3_overlap"],
        "spearman": result["spearman_l2_sass"],
    }, indent=2))


if __name__ == "__main__":
    main()
