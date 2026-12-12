"""Joint quantization + operator fusion Bellman-DP planner ("brainless" Pareto & Lagrangian co-search).

Unifies:
- `PrecisionLattice.lean`: discrete precision lattice, on-chip capacity phase transitions,
  additive Hessian error envelopes, and 2D `(hw_cost, err)` Pareto prefix pruning.
- `HardwareWitness.lean` / `witness_feedback.py`: permanent spill/overflow pruning certificates
  and loop-calibrated static disassembly penalties.
- Multi-chip hardware targets: NVIDIA SM89 (48 KiB SMEM), Huawei Ascend 910C (256 KiB UB),
  and Tenstorrent Blackhole (1.5 MiB L1 SRAM).
"""
import ast
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from random import Random

from cut_contract import verify_interfaces
from formula import derive

from .planner import buffer_shapes, element_count, stage_catalog
from .targets import get_target


@dataclass(frozen=True)
class DTypeSpec:
    name: str
    lean_ctor: str
    bits: int
    err_unit: int
    scale_group: int = 0


DTYPES = {
    "fp32": DTypeSpec("fp32", ".fp32", 32, 0, 0),
    "bf16": DTypeSpec("bf16", ".bf16", 16, 2, 0),
    "fp8_e4m3": DTypeSpec("fp8_e4m3", ".fp8_e4m3", 8, 12, 0),
    "bfp8": DTypeSpec("bfp8", ".bfp8", 8, 16, 16),       # Tenstorrent bfloat8_b: +1 exponent B / 16 elems -> 1088 B/tile
    "fp4_e2m1": DTypeSpec("fp4_e2m1", ".fp4_e2m1", 4, 96, 32),  # OCP MXFP4: +1 E8M0 scale B / 32 elems -> 544 B/1024
    "bfp4": DTypeSpec("bfp4", ".bfp4", 4, 112, 16),      # Tenstorrent bfloat4_b: +1 exponent B / 16 elems -> 576 B/tile
}

ARCH_LEAN_CTOR = {
    "nvidia_sm89": ".nvidiaSM89",
    "ascend_910c": ".ascend910C",
    "tenstorrent_blackhole": ".tenstorrentBlackhole",
}

DECODE_OPS = {
    "nvidia_sm89": {"fp32": 0, "bf16": 1, "fp8_e4m3": 2, "bfp8": 3, "fp4_e2m1": 3, "bfp4": 4},
    "ascend_910c": {"fp32": 0, "bf16": 0, "fp8_e4m3": 2, "bfp8": 3, "fp4_e2m1": 4, "bfp4": 4},
    "tenstorrent_blackhole": {"fp32": 0, "bf16": 0, "fp8_e4m3": 1, "bfp8": 0, "fp4_e2m1": 2, "bfp4": 0},
}

DEFAULT_DTYPES_BY_TARGET = {
    "nvidia_sm89": ("fp32", "bf16", "fp8_e4m3", "fp4_e2m1"),
    "ascend_910c": ("fp32", "bf16", "fp8_e4m3", "fp4_e2m1"),
    "tenstorrent_blackhole": ("fp32", "bf16", "bfp8", "bfp4"),
}


def packed_bytes(elems: int, dtype_name: str) -> int:
    """Exact Python mirror of calibrated `PrecisionLattice.packedBytes`."""
    spec = DTYPES[dtype_name]
    payload = (elems * spec.bits + 7) // 8
    scales = 0 if spec.scale_group == 0 else (elems + spec.scale_group - 1) // spec.scale_group
    return payload + scales


def pad_up(x: int, align: int) -> int:
    """Exact Python mirror of `ContractionTiling.padUp`."""
    if align <= 1:
        return x
    return ((x + align - 1) // align) * align


def pareto_dominates_2d(a_cost: int, a_err: int, b_cost: int, b_err: int) -> bool:
    """Exact Python mirror of `PrecisionLattice.ParetoDom`."""
    return a_cost <= b_cost and a_err <= b_err


def _eval_formula_numpy(recipe, report, env_inputs, perturb_name=None, perturb_tensor=None):
    """Evaluate derived DAG equations in FP64 NumPy, optionally injecting a perturbation on one node."""
    import numpy as np

    trees = {name: ast.parse(expr, mode="eval").body for name, expr in recipe["equations"]}
    env = {k: np.array(v, dtype=np.float64, copy=True) for k, v in env_inputs.items()}
    if perturb_name is not None and perturb_name in env:
        env[perturb_name] = env[perturb_name] + perturb_tensor

    def eval_node(node):
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            val = eval_node(node.operand)
            return -val if isinstance(node.op, ast.USub) else val
        if isinstance(node, ast.BinOp):
            l = eval_node(node.left)
            r = eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                return l / r
            raise ValueError(f"unsupported BinOp {type(node.op)}")
        if isinstance(node, ast.Call):
            fn = node.func.id
            arg = eval_node(node.args[0])
            if fn == "mean":
                return np.mean(arg, axis=-1, keepdims=True)
            if fn == "sum":
                return np.sum(arg, axis=-1, keepdims=True)
            if fn == "rsqrt":
                return 1.0 / np.sqrt(np.maximum(arg, 1e-30))
            if fn == "sqrt":
                return np.sqrt(np.maximum(arg, 0.0))
            if fn == "exp":
                return np.exp(np.clip(arg, -40.0, 40.0))
            if fn == "tanh":
                return np.tanh(arg)
            if fn == "sigmoid":
                return 1.0 / (1.0 + np.exp(-np.clip(arg, -40.0, 40.0)))
            raise ValueError(f"unsupported call {fn}")
        raise ValueError(f"unsupported AST node {type(node)}")

    for step in report["steps"]:
        name = step["name"]
        val = eval_node(trees[name])
        if perturb_name == name:
            val = val + perturb_tensor
        env[name] = val
    return env


def estimate_hessian_sensitivity(recipe, sizes, num_samples: int = 6, seed: int = 1009,
                                 probe_rows: int = 8, probe_feature: int = 64) -> dict[str, int]:
    """Automatic second-order (Gauss-Newton / Hessian trace proxy) sensitivity per tensor buffer.

    Zero manual heuristics: injects tiny relative perturbations into every tensor node of the
    derived DAG and measures output squared sensitivity `||dY||^2 / ||dV||^2`, normalized to
    positive integers ready for additive Lean-checked `weightedErr`.
    """
    import numpy as np

    probe_sizes = dict(sizes)
    if "row" in probe_sizes:
        probe_sizes["row"] = min(int(probe_sizes["row"]), probe_rows)
    if "feature" in probe_sizes:
        probe_sizes["feature"] = min(int(probe_sizes["feature"]), probe_feature)

    report = derive(recipe, probe_sizes)
    shapes = buffer_shapes(recipe, report)
    dims = report["axis_sizes"]
    rng = np.random.default_rng(seed)

    accum = {name: 0.0 for name in shapes}
    eps = 1e-3
    for _ in range(max(1, num_samples)):
        inputs = {}
        for name, axes in recipe["inputs"].items():
            shape = tuple(dims[a] for a in axes)
            inputs[name] = rng.standard_normal(shape) * 0.5 + 0.1
        base_env = _eval_formula_numpy(recipe, report, inputs)
        base_outs = [base_env[o] for o in recipe["outputs"]]
        out_norm_sq = sum(float(np.mean(y * y)) for y in base_outs) + 1e-12

        for name in shapes:
            val = base_env[name]
            rms = float(np.sqrt(np.mean(val * val))) + 1e-6
            delta = rng.standard_normal(val.shape) * (eps * rms)
            pert_env = _eval_formula_numpy(recipe, report, inputs, perturb_name=name, perturb_tensor=delta)
            drift_sq = sum(
                float(np.mean((pert_env[o] - base_env[o]) ** 2)) for o in recipe["outputs"]
            )
            # Relative output squared error per unit relative input noise variance (eps^2).
            accum[name] += (drift_sq / out_norm_sq) / (eps * eps)

    # Normalize so minimum sensitivity is >= 1 and sensitive reduction/scale nodes stand out sharply.
    avg = {k: v / max(1, num_samples) for k, v in accum.items()}
    min_pos = min((v for v in avg.values() if v > 1e-9), default=1.0)
    hessian_int = {}
    for name, val in avg.items():
        scaled = int(round(10.0 * (val / min_pos)))
        hessian_int[name] = max(1, min(10000, scaled))
    return hessian_int


def _prune_2d_entries(entries, *, record_pruned=True):
    """Exact 2D Pareto frontier filter over entries `(hw_cost, err, plan_tuple)`."""
    # Sort lexicographically by (hw_cost, err); in a sorted pass, a point survives iff its `err`
    # is strictly smaller than the minimum `err` seen so far! O(M log M).
    ordered = sorted(entries, key=lambda e: (e[0], e[1], e[2]))
    survivors = []
    pruned_pairs = []  # (dominator_entry, dominated_entry)
    best_err = None
    best_entry = None
    for entry in ordered:
        cost, err, _ = entry
        if best_err is None or err < best_err:
            survivors.append(entry)
            best_err = err
            best_entry = entry
        elif record_pruned:
            pruned_pairs.append((best_entry, entry))
    return survivors, pruned_pairs


def joint_pareto_dp(
    recipe,
    sizes,
    target_name: str = "nvidia_sm89",
    allowed_dtypes: tuple | None = None,
    hessian_map: dict | None = None,
    witness_store=None,
    tile_rows: int = 1,
    launch_penalty_bytes: int = 8192,
    decode_byte_equiv: int = 2,
    max_kernels: int | None = None,
):
    """Exact 2D `(hw_cost, hessian_error)` Bellman-DP over joint `(cut, dtype)` assignments.

    Captures the on-chip capacity phase transition: lowering precision shrinks on-chip live
    working-set bytes, unlocking fused stages that overflow SRAM/UB/L1 in FP32/BF16.
    """
    target = get_target(target_name)
    dtypes = tuple(allowed_dtypes or DEFAULT_DTYPES_BY_TARGET[target_name])
    for d in dtypes:
        if d not in DTYPES:
            raise ValueError(f"unknown dtype {d!r}")

    report = derive(recipe, sizes)
    steps = report["steps"]
    n = len(steps)
    dims = report["axis_sizes"]
    if witness_store is not None and not witness_store.matches(recipe, dims, target_name):
        witness_store = None
    shapes = buffer_shapes(recipe, report)
    stages, metrics = stage_catalog(recipe, report)
    limit = n if max_kernels is None else min(n, max_kernels)

    if hessian_map is None:
        hessian_map = estimate_hessian_sensitivity(recipe, sizes)

    width = dims.get("feature", 1)
    decode_table = DECODE_OPS[target_name]

    # Precompute stage feasibility and exact 2D (hw_cost, err) per (interval, dtype).
    stage_options = {}
    capacity_rejected = []
    witness_pruned = []
    phase_unlocks = []

    for (first, stop), stage in sorted(stages.items()):
        info = metrics[first, stop]
        peak_live = max(1, info["peak_live_features"])
        feasible_for_stage = []
        fp32_blocked = False
        for dname in dtypes:
            dspec = DTYPES[dname]
            onchip_bytes = peak_live * packed_bytes(
                pad_up(tile_rows, target.tile_align) * pad_up(width, target.tile_align), dname
            )
            if onchip_bytes > target.onchip_fast_bytes:
                capacity_rejected.append({
                    "stage": stage.name,
                    "dtype": dname,
                    "onchip_bytes": onchip_bytes,
                    "cap_bytes": target.onchip_fast_bytes,
                })
                if dname == "fp32":
                    fp32_blocked = True
                continue
            if witness_store is not None and witness_store.rejects_stage(stage.name, dtype_bits=dspec.bits):
                witness_pruned.append({"stage": stage.name, "dtype": dname, "bits": dspec.bits})
                continue

            # Boundary traffic: feature-axis tensors packed at `dname`; scalar/row-only stats kept exact FP32.
            io_bytes = 0
            feature_elems_io = 0
            stage_err = 0
            for buf in (*stage.reads, *stage.writes):
                axes = shapes[buf]
                if "feature" in axes:
                    row_dim = dims["row"] if "row" in axes else 1
                    padded_elems = pad_up(row_dim, target.tile_align) * pad_up(dims["feature"], target.tile_align)
                    io_bytes += packed_bytes(padded_elems, dname)
                    feature_elems_io += element_count(axes, dims)
                else:
                    io_bytes += packed_bytes(element_count(axes, dims), "fp32")

            # Additive Hessian error over tensors written or compressed inside this stage.
            for eq_name in stage.equations:
                if "feature" in shapes[eq_name]:
                    stage_err += int(hessian_map.get(eq_name, 1)) * dspec.err_unit

            # Hardware-native decode cost (e.g., SM89 prmt.b32 vs Tenstorrent zero-cost BFP4).
            decode_cost = (feature_elems_io // 8) * decode_table[dname] * decode_byte_equiv
            witness_pen = (
                witness_store.stage_feedback_penalty(stage.name, dtype_bits=dspec.bits) * 4
                if witness_store is not None else 0
            )
            hw_cost = io_bytes + decode_cost + witness_pen
            feasible_for_stage.append({
                "dtype": dname,
                "bits": dspec.bits,
                "hw_cost": hw_cost,
                "io_bytes": io_bytes,
                "decode_cost": decode_cost,
                "onchip_bytes": onchip_bytes,
                "err": stage_err,
            })
            if fp32_blocked and dname != "fp32":
                phase_unlocks.append({
                    "stage": stage.name,
                    "unlocked_by": dname,
                    "onchip_bytes": onchip_bytes,
                    "cap_bytes": target.onchip_fast_bytes,
                })
        stage_options[first, stop] = feasible_for_stage

    # dp[pos][k] = Pareto-pruned list of (hw_cost, err, ((first, stop, dtype_name), ...))
    dp = [{} for _ in range(n + 1)]
    dp[0][0] = [(0, 0, ())]
    total_pareto_pruned = 0
    sample_dominated_pairs = []

    for stop in range(1, n + 1):
        buckets = {}
        for first in range(stop):
            opts = stage_options[first, stop]
            if not opts:
                continue
            for prev_k, prev_entries in dp[first].items():
                next_k = prev_k + 1
                if next_k > limit:
                    continue
                launch_pen = launch_penalty_bytes if prev_k > 0 else 0
                bucket = buckets.setdefault(next_k, [])
                for prev_cost, prev_err, prev_chain in prev_entries:
                    for opt in opts:
                        bucket.append((
                            prev_cost + opt["hw_cost"] + launch_pen,
                            prev_err + opt["err"],
                            (*prev_chain, (first, stop, opt["dtype"])),
                        ))
        for k, raw_entries in buckets.items():
            survivors, pruned = _prune_2d_entries(raw_entries)
            dp[stop][k] = survivors
            total_pareto_pruned += len(pruned)
            if len(sample_dominated_pairs) < 8 and pruned:
                sample_dominated_pairs.extend(pruned[: 8 - len(sample_dominated_pairs)])

    # Global 2D Pareto frontier across all kernel counts k = 1..limit.
    all_final = [entry for k in sorted(dp[n]) for entry in dp[n][k]]
    if not all_final:
        raise ValueError(f"no legal (cut, dtype) plan fits target {target_name!r} at tile_rows={tile_rows}")
    frontier_raw, final_pruned = _prune_2d_entries(all_final)
    total_pareto_pruned += len(final_pruned)
    if len(sample_dominated_pairs) < 8 and final_pruned:
        sample_dominated_pairs.extend(final_pruned[: 8 - len(sample_dominated_pairs)])

    frontier = []
    for hw_cost, err, chain_spec in frontier_raw:
        chain = tuple(stages[first, stop] for first, stop, _ in chain_spec)
        verify_interfaces(
            steps,
            recipe["inputs"],
            recipe["outputs"],
            ((s.equations, s.reads, s.writes) for s in chain),
        )
        stage_details = []
        for first, stop, dname in chain_spec:
            opt = next(o for o in stage_options[first, stop] if o["dtype"] == dname)
            stage_details.append({
                "stage": stages[first, stop].name,
                "range": [first, stop],
                "dtype": dname,
                "bits": opt["bits"],
                "onchip_bytes": opt["onchip_bytes"],
                "io_bytes": opt["io_bytes"],
                "decode_cost": opt["decode_cost"],
                "err": opt["err"],
            })
        frontier.append({
            "plan_id": "/".join(f"{s['stage']}:{s['dtype']}" for s in stage_details),
            "kernels": len(stage_details),
            "hw_cost": hw_cost,
            "err": err,
            "stages": stage_details,
        })

    return {
        "target": target.to_dict(),
        "tile_rows": tile_rows,
        "allowed_dtypes": list(dtypes),
        "hessian_sensitivity": hessian_map,
        "stats": {
            "pareto_frontier_size": len(frontier),
            "pareto_pruned_states": total_pareto_pruned,
            "capacity_rejected_stage_dtypes": len(capacity_rejected),
            "witness_hard_pruned": len(witness_pruned),
            "phase_transition_unlocks": len(phase_unlocks),
        },
        "phase_unlocks": phase_unlocks,
        "capacity_rejected": capacity_rejected,
        "frontier": frontier,
        "sample_dominated_pairs": [
            {
                "dominator": {"hw_cost": d[0], "err": d[1]},
                "dominated": {"hw_cost": b[0], "err": b[1]},
            }
            for d, b in sample_dominated_pairs
        ],
    }


def joint_lagrangian_sweep(joint_report: dict, lambdas=(0, 1, 8, 64, 512, 4096, 32768)) -> list[dict]:
    """Select the exact Lagrangian optimum `min(hw_cost + lam * err)` for each multiplier `lam`.

    Guaranteed by `PrecisionLattice.lagrangian_respects_paretoDom` to live on the 2D Pareto frontier.
    """
    frontier = joint_report["frontier"]
    picks = []
    for lam in lambdas:
        best = min(frontier, key=lambda p: (p["hw_cost"] + lam * p["err"], p["hw_cost"], p["err"], p["plan_id"]))
        picks.append({
            "lambda": lam,
            "objective": best["hw_cost"] + lam * best["err"],
            "plan_id": best["plan_id"],
            "kernels": best["kernels"],
            "hw_cost": best["hw_cost"],
            "err": best["err"],
        })
    return picks


def emit_joint_lean_certificates(joint_report: dict, out_path: Path, namespace: str = "JointFrontierCerts") -> Path:
    """Emit a Lean 4 certificate module machine-checking the joint Pareto frontier & phase unlocks."""
    cap = joint_report["target"]["onchip_fast_bytes"]
    lines = [
        "/- Auto-generated Lean 4 certificate for Joint Quantization + Fusion Co-Search.",
        "   Machine-checked against `PrecisionLattice.lean` with zero `sorry`. -/",
        "import PrecisionLattice",
        "",
        f"namespace {namespace}",
        "open PrecisionLattice",
        "",
    ]
    frontier = joint_report["frontier"]
    for idx, pt in enumerate(frontier):
        lines.append(f"-- Frontier #{idx}: {pt['plan_id']} (kernels={pt['kernels']})")
        lines.append(f"def f_{idx} : JointScore := {{ hwCost := {pt['hw_cost']}, err := {pt['err']} }}")
        for s_idx, st in enumerate(pt["stages"]):
            lines.append(
                f"theorem f_{idx}_s{s_idx}_fits_onchip : {st['onchip_bytes']} ≤ {cap} := by decide"
            )
        lines.append("")

    # Prove frontier points are strictly ordered in (hwCost ascending, err descending) => pairwise non-dominated.
    for idx in range(len(frontier) - 1):
        lines.append(
            f"theorem frontier_tradeoff_{idx} : "
            f"f_{idx}.hwCost ≤ f_{idx + 1}.hwCost ∧ f_{idx + 1}.err < f_{idx}.err := by decide"
        )
    if frontier:
        lines.append("")

    # Prove sampled dominated DP states were soundly pruned for EVERY suffix and EVERY lambda.
    for idx, pair in enumerate(joint_report.get("sample_dominated_pairs", [])[:6]):
        dom = pair["dominator"]
        bad = pair["dominated"]
        lines.append(f"def dom_{idx} : JointScore := {{ hwCost := {dom['hw_cost']}, err := {dom['err']} }}")
        lines.append(f"def bad_{idx} : JointScore := {{ hwCost := {bad['hw_cost']}, err := {bad['err']} }}")
        lines.append(
            f"theorem pruned_{idx}_sound : ParetoDom dom_{idx} bad_{idx} := "
            f"(paretoDomBool_iff dom_{idx} bad_{idx}).mp (by decide)"
        )
        lines.append(
            f"theorem pruned_{idx}_suffix (suf : JointScore) : "
            f"ParetoDom (dom_{idx}.add suf) (bad_{idx}.add suf) := "
            f"paretoDom_add_right suf pruned_{idx}_sound"
        )
        lines.append(
            f"theorem pruned_{idx}_lagrangian (lam : Nat) : "
            f"lagrangian lam dom_{idx} ≤ lagrangian lam bad_{idx} := "
            f"lagrangian_respects_paretoDom lam pruned_{idx}_sound"
        )
        lines.append("")

    lines.append(f"end {namespace}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
