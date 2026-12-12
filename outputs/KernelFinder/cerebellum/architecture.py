"""Strict Core vs Lab architectural boundary and ablation promotion gate for RKF.

Design law:
- `CORE_MODULES` indicate the intended architecture. Verification and hardware results
  require separate evidence for each applicable input and protocol.
- `LAB_MODULES` hold exploratory mathematical & algorithmic research (higher-order
  decompositions, Benders, spatial routers, experimental frameworks).
- Promotion from Lab -> Core requires passing `check_lab_promotion_gate()` on real
  hardware A/B ablation: proving either >=10% wasted-compile pruning OR >=2% confirmed
  runtime gain without breaking soundness or completeness contracts.
"""
from __future__ import annotations

from math import isfinite
from pathlib import Path
from typing import Any, Dict, List

KERNEL_FINDER_ROOT = Path(__file__).resolve().parent.parent

CORE_MODULES: Dict[str, Dict[str, str]] = {
    "cut_contract.py": {
        "role": "SSA live-value & residual-consumer dependency verifier",
        "math_basis": "Pure SSA dataflow liveness & interval disjointness",
    },
    "plan_selection.py": {
        "role": "Independent screening vs confirmation seed promotion gate",
        "math_basis": "Paired non-parametric order statistics (median gain >=5%, >=80% wins)",
    },
    "instruction_lab/tensor_factors.py": {
        "role": "Replay bilinear factorizations and count operations in a specified domain",
        "math_basis": "Coefficient identities over Z or F2, weighted sums of products and additions",
    },
    "instruction_lab/egraph_rewriter.py": {
        "role": "Semantics-preserving operator decomposition & algebraic rewrite enumeration",
        "math_basis": "Bounded algebraic rewrite traces with explicit replay",
    },
    "instruction_lab/maxplus_scheduler.py": {
        "role": "Multi-stream / double-buffer overlap critical-path estimator",
        "math_basis": "Max-Plus tropical algebra",
    },
    "instruction_lab/witness_feedback.py": {
        "role": "Static disassembly witnesses, resource checks and scoped dominance cache",
        "math_basis": "Capacity inequalities and Pareto comparisons under the stated cost model",
    },
    "instruction_lab/targets.py": {
        "role": "Hardware target capability & topology specification registry",
        "math_basis": "Explicit hardware envelope parameters (must pass calibrate_hw)",
    },
    "cerebellum/primitives.py": {
        "role": "Contract, calibration, selection and end-to-end audits",
        "math_basis": "Fail-closed contract verification, self-noise envelope & speculative de-confounding",
    },
    "cerebellum/witness_db.py": {
        "role": "Persistent cross-chip physical-cliff & compiler-quirk memory",
        "math_basis": "Empirical hardware witness index (never asserted as formal axioms)",
    },
}

LAB_MODULES: Dict[str, Dict[str, str]] = {
    "instruction_lab/seven_axis.py": {
        "role": "7-axis joint precision/layout/fusion research prototype",
        "promotion_blocker": "Requires real-silicon ablation proving pruning/speedup over Core",
    },
    "instruction_lab/whole_model_benders.py": {
        "role": "Whole-model Benders / treewidth decomposition prototype",
        "promotion_blocker": "Needs end-to-end multi-layer HBM-budget ablation on real cluster",
    },
    "instruction_lab/spatial_noc_router.py": {
        "role": "Spatial NoC routing model (Tenstorrent Galaxy / chiplet grids)",
        "promotion_blocker": "Must fix Blackhole 14x10 (empty x={8,9}) geometry & validate via ttsim/silicon",
    },
    "instruction_lab/combinatorial_solver.py": {
        "role": "General combinatorial atlas / experimental math heuristics",
        "promotion_blocker": "Must pass Lab-to-Core pruning ablation on real hardware compile loop",
    },
    "instruction_lab/deepinfer_megakernel.py": {
        "role": "DeepInfer megakernel fusion exploratory model",
        "promotion_blocker": "Pending real-silicon validation vs Core dispatch",
    },
    "instruction_lab/carrier_catapult.py": {
        "role": "Asynchronous CPU-search + idle-NPU scout orchestration prototype",
        "promotion_blocker": "Needs multi-node integration & fault-recovery soak test",
    },
    "instruction_lab/looped_gemma_tala.py": {
        "role": "Looped Gemma + TALA KV compression architecture research",
        "promotion_blocker": "Model-specific research track outside general Cerebellum Core",
    },
}


def verify_registry_files(root: Path = KERNEL_FINDER_ROOT) -> Dict[str, Any]:
    """Verify every registered Core and Lab file exists under KernelFinder root."""
    missing_core = [rel for rel in CORE_MODULES if not (root / rel).is_file()]
    missing_lab = [rel for rel in LAB_MODULES if not (root / rel).is_file()]
    return {
        "ok": not missing_core and not missing_lab,
        "core_count": len(CORE_MODULES),
        "lab_count": len(LAB_MODULES),
        "missing_core": missing_core,
        "missing_lab": missing_lab,
    }


def check_lab_promotion_gate(ablation: Dict[str, Any]) -> Dict[str, Any]:
    """Enforce the Ablation Iron Law before promoting any Lab math module to Core.

    Expected fields in `ablation`:
      - module: str (module name)
      - hardware: str (real target silicon name, non-empty, not 'mock'/'synthetic')
      - soundness_preserved: bool (must be True)
      - completeness_mode: str in {'exact', 'order_only', 'pac_certified', 'heuristic_lossy'}
        Probabilistic and heuristic modes are reported but remain in Lab.
      - independent_seeds: int (>= 2)
      - compile_pruned_pct: float (fraction of doomed/slower builds avoided, 0..100)
      - confirmed_speedup_gain_pct: float (extra confirmed speedup vs Core-only baseline)
    """
    reasons: List[str] = []
    def label(key: str) -> str:
        value = ablation.get(key)
        return value.strip() if isinstance(value, str) else ""

    def percent(key: str) -> float:
        value = ablation.get(key, 0.0)
        if type(value) in (int, float):
            try:
                if isfinite(value):
                    return float(value)
            except OverflowError:
                pass
        reasons.append(f"{key} must be a finite number")
        return 0.0

    module = label("module")
    hardware = label("hardware")
    soundness = ablation.get("soundness_preserved") is True
    comp_mode = label("completeness_mode")
    seeds = ablation.get("independent_seeds", 0)
    pruned_pct = percent("compile_pruned_pct")
    gain_pct = percent("confirmed_speedup_gain_pct")
    if not 0 <= pruned_pct <= 100:
        reasons.append("compile_pruned_pct must be in [0, 100]")

    if not module:
        reasons.append("module name is required")
    if not hardware or hardware.lower() in {"mock", "cpu_only", "synthetic", "none"}:
        reasons.append("real target hardware measurement is required (not mock/synthetic)")
    if not soundness:
        reasons.append("soundness_preserved must be True (fail-closed)")
    if comp_mode not in {"exact", "order_only"}:
        reasons.append(
            f"completeness_mode={comp_mode!r} violates Core completeness law; "
            "only exact and order_only are eligible until a search-level certificate is verified"
        )
    if type(seeds) is not int or seeds < 2:
        reasons.append("independent_seeds must be an integer >= 2")
    if pruned_pct < 10.0 and gain_pct < 2.0:
        reasons.append(
            f"insufficient real-silicon ablation benefit: compile_pruned_pct={pruned_pct:.1f}% (<10%) "
            f"and confirmed_speedup_gain_pct={gain_pct:.2f}% (<2%)"
        )

    return {
        "module": module,
        "promoted": len(reasons) == 0,
        "verdict": "PROMOTE_TO_CORE" if not reasons else "KEEP_IN_LAB",
        "completeness_mode": comp_mode,
        "reasons": reasons,
    }


def architecture_summary() -> Dict[str, Any]:
    from .guide import guide
    check = verify_registry_files()
    return {
        "capabilities": guide()["matches"],
        "core_modules": CORE_MODULES,
        "lab_modules": LAB_MODULES,
        "registry_integrity": check,
        "promotion_law": (
            "Lab -> Core requires real-hardware A/B ablation across >=2 independent seeds, "
            "soundness_preserved=True, completeness_mode in {exact, order_only}, "
            "and either >=10% wasted-compile pruning OR >=2% confirmed speedup gain."
        ),
    }
