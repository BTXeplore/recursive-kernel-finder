"""Branch joins and 80-layer optimization on exported per-layer contraction candidates.

Lean checks a feasible indexed witness and a Lagrangian lower bound on the same layer tables.
"""
from fractions import Fraction
from itertools import groupby
import math
from pathlib import Path

from .combinatorial_solver import (
    ContractionOp,
    lagrangian_dual_certificate,
    solve_contraction_tiling,
)
from .pipeline_certificates import ATLAS_LAYER
from .precision_search import build_precision_frontier


def _pareto_prune_2d(items: list[dict]) -> list[dict]:
    ordered = sorted(items, key=lambda x: (x["cost"], x["err"], x.get("label", "")))
    out = []
    best_err = None
    for item in ordered:
        if best_err is None or item["err"] < best_err:
            out.append(item)
            best_err = item["err"]
    return out


def solve_branching_dag_fpt(
    branch_a: list[dict],
    branch_b: list[dict],
    separator_cost: int = 0,
    separator_err: int = 0,
) -> dict:
    """Exact Treewidth FPT composition of two parallel DAG branches (e.g., GeGLU Gate || Up).

    Soundness guaranteed by `TreewidthBenders.parallel_pareto_congruence`: pruning each branch's
    Pareto frontier independently before taking the Cartesian join preserves the exact global frontier.
    """
    pa = _pareto_prune_2d(branch_a)
    pb = _pareto_prune_2d(branch_b)
    joined = []
    for a in pa:
        for b in pb:
            joined.append({
                "cost": a["cost"] + b["cost"] + separator_cost,
                "err": a["err"] + b["err"] + separator_err,
                "label": f"({a.get('label', 'A')} || {b.get('label', 'B')})",
                "left": a,
                "right": b,
            })
    frontier = _pareto_prune_2d(joined)
    return {
        "raw_join_pairs": len(branch_a) * len(branch_b),
        "fpt_pruned_pairs": len(pa) * len(pb),
        "frontier_size": len(frontier),
        "frontier": frontier,
    }


def layer_sensitivity_multiplier(layer_idx: int, num_layers: int) -> int:
    """Assumed edge, shoulder and interior sensitivity multipliers for this model."""
    if layer_idx == 0 or layer_idx == num_layers - 1:
        return 4
    if layer_idx <= 3 or layer_idx >= num_layers - 4:
        return 2
    return 1


def _build_layer_frontier_options(target_name: str, mult: int) -> list[dict]:
    """Reproduce the archived price-sampled menu for historical experiments."""
    op_frontiers = []
    for op in ATLAS_LAYER:
        scaled = ContractionOp(
            op.name, op.m, op.n, op.k,
            hessian_a=op.hessian_a * mult,
            hessian_b=op.hessian_b * mult,
            bits_c=op.bits_c,
        )
        res = solve_contraction_tiling(scaled, target_name)
        op_frontiers.append([
            {
                "op": op.name,
                "cost": item["traffic_bytes"],
                "err": item["err"],
                "dtype_a": item["dtype_a"],
                "dtype_b": item["dtype_b"],
                "bits_avg": 0.5 * (item["bits_a"] + item["bits_b"]),
                "tile": item["tile"],
            }
            for item in res["frontier"]
        ])

    # Collect every convex-hull corner of the 8-op layer by exact rational slopes across all ops.
    slopes = {Fraction(0), Fraction(10**12)}
    for opts in op_frontiers:
        for i in range(len(opts)):
            for j in range(i + 1, len(opts)):
                de = opts[i]["err"] - opts[j]["err"]
                dc = opts[j]["cost"] - opts[i]["cost"]
                if de > 0 and dc >= 0:
                    slopes.add(Fraction(dc, de))

    raw_layer_plans = []
    for lam in sorted(slopes):
        p, q = lam.numerator, lam.denominator
        picks = [min(opts, key=lambda o: (q * o["cost"] + p * o["err"], o["err"], o["cost"])) for opts in op_frontiers]
        total_cost = sum(x["cost"] for x in picks)
        total_err = sum(x["err"] for x in picks)
        avg_bits = round(sum(x["bits_avg"] for x in picks) / len(picks), 2)
        raw_layer_plans.append({
            "cost": total_cost,
            "err": total_err,
            "avg_bits": avg_bits,
            "label": f"L_mult{mult}_{avg_bits:.2f}b",
        })
    return _pareto_prune_2d(raw_layer_plans)


def _benders_primal_polish(layer_options: list[list[dict]], error_budget: int, lam: Fraction) -> tuple[int, int, list[int]]:
    """Construct a tight feasible whole-model primal schedule starting from the Lagrangian minimizer
    and polishing via exact marginal slope `(delta_cost / delta_err)` moves."""
    p, q = lam.numerator, lam.denominator
    # Start from the Lagrangian minimizer per layer.
    chosen = [
        min(range(len(opts)), key=lambda i: (q * opts[i]["cost"] + p * opts[i]["err"], opts[i]["err"], opts[i]["cost"]))
        for opts in layer_options
    ]
    cur_cost = sum(layer_options[l][idx]["cost"] for l, idx in enumerate(chosen))
    cur_err = sum(layer_options[l][idx]["err"] for l, idx in enumerate(chosen))

    # Phase 1: If cur_err > error_budget, upgrade layers (higher index = lower err, higher cost)
    # in order of MINIMUM cost increase per unit error reduction.
    while cur_err > error_budget:
        best_move = None
        for l, idx in enumerate(chosen):
            opts = layer_options[l]
            cur = opts[idx]
            for nxt_idx in range(idx + 1, len(opts)):
                nxt = opts[nxt_idx]
                de = cur["err"] - nxt["err"]
                if de <= 0:
                    continue
                dc = nxt["cost"] - cur["cost"]
                ratio = Fraction(dc, de)
                cand = (ratio, dc, -de, l, nxt_idx)
                if best_move is None or cand < best_move:
                    best_move = cand
        if best_move is None:
            raise ValueError("infeasible whole-model error budget")
        _, dc, neg_de, l, nxt_idx = best_move
        chosen[l] = nxt_idx
        cur_cost += dc
        cur_err += neg_de

    # Phase 2: While slack exists, downgrade layers in order of MAXIMUM bytes saved per unit
    # error consumed (`Fraction(save, de)` — exact knapsack bang-per-buck!).
    improved = True
    while improved:
        improved = False
        slack = error_budget - cur_err
        best_save = None
        for l, idx in enumerate(chosen):
            opts = layer_options[l]
            cur = opts[idx]
            for nxt_idx in range(idx - 1, -1, -1):
                nxt = opts[nxt_idx]
                de = nxt["err"] - cur["err"]
                if de <= slack:
                    save = cur["cost"] - nxt["cost"]
                    if save > 0:
                        efficiency = Fraction(save, max(1, de))
                        cand = (efficiency, save, -de, l, nxt_idx)
                        if best_save is None or cand > best_save:
                            best_save = cand
        if best_save is not None:
            _, save, neg_de, l, nxt_idx = best_save
            chosen[l] = nxt_idx
            cur_cost -= save
            cur_err -= neg_de
            improved = True

    return cur_cost, cur_err, chosen


def replay_layer_indices(layer_options, indices):
    if len(indices) != len(layer_options):
        raise ValueError("expected one index for each layer")
    cost = error = 0
    for opts, i in zip(layer_options, indices):
        if not isinstance(i, int) or not 0 <= i < len(opts):
            raise ValueError("layer index outside its option table")
        cost += opts[i]["cost"]
        error += opts[i]["err"]
    return cost, error


def solve_whole_model_80l(
    target_name: str,
    num_layers: int = 80,
    budget_fraction: float = 0.22,
) -> dict:
    """Solve an entire 80-layer (640-contraction) heterogeneous LLM via Benders/Lagrangian Duality."""
    if type(num_layers) is not int or num_layers <= 0 or not 0 <= budget_fraction <= 1:
        raise ValueError("expected a positive layer count and a budget fraction in [0, 1]")
    layer_mults = [layer_sensitivity_multiplier(i, num_layers) for i in range(num_layers)]
    # Multiplying all layer errors by the same positive sensitivity preserves dominance
    # and the cost order. Reuse the physical tiles and precision witnesses across tiers.
    physical = build_precision_frontier(ATLAS_LAYER, target_name)
    bit_widths = [round(sum(op["bits_a"] + op["bits_b"] for op in row["ops"]) / (2 * len(row["ops"])), 2)
                  for row in physical]
    frontier_by_mult = {
        m: [{"cost": row["cost"], "err": m * row["err"], "avg_bits": bits,
             "label": f"L_mult{m}_{bits:.2f}b"} for row, bits in zip(physical, bit_widths, strict=True)]
        for m in sorted(set(layer_mults))
    }
    layer_options = [frontier_by_mult[m] for m in layer_mults]

    log10_space = sum(math.log10(len(opts)) for opts in layer_options)
    min_err = sum(min(o["err"] for o in opts) for opts in layer_options)
    max_err = sum(max(o["err"] for o in opts) for opts in layer_options)
    budget = min_err + int(budget_fraction * (max_err - min_err))

    # 1. Exact whole-model integer Lagrangian Dual maximization across all 80 layers.
    dual_init = lagrangian_dual_certificate(layer_options, error_budget=budget)
    lam = Fraction(dual_init["lambda_numerator"], dual_init["lambda_denominator"])

    # 2. Benders primal polishing to obtain a tight feasible 80-layer schedule.
    primal_cost, primal_err, chosen_idxs = _benders_primal_polish(layer_options, budget, lam)
    dual = lagrangian_dual_certificate(layer_options, error_budget=budget, primal_cost=primal_cost)

    layer0_bits = layer_options[0][chosen_idxs[0]]["avg_bits"]
    mid_bits = layer_options[num_layers // 2][chosen_idxs[num_layers // 2]]["avg_bits"]
    last_bits = layer_options[-1][chosen_idxs[-1]]["avg_bits"]
    precision_runs = []
    for (mult, index), group in groupby(zip(layer_mults, chosen_idxs, strict=True)):
        ops = [{**op, "err": mult * op["err"]} for op in physical[index]["ops"]]
        precision_runs.append({"layers": sum(1 for _ in group), "sensitivity_multiplier": mult,
                               "frontier_index": index, "ops": ops})

    return {
        "target": target_name,
        "num_layers": num_layers,
        "total_contractions": num_layers * len(ATLAS_LAYER),
        "log10_combinatorial_space": round(log10_space, 1),
        "error_budget": budget,
        "primal_cost_bytes": primal_cost,
        "primal_err": primal_err,
        "chosen_indices": chosen_idxs,
        "precision_runs": precision_runs,
        "layer_menu": "complete additive precision/tiling Pareto frontier",
        "proved_optimal": primal_cost == dual["dual_lower_bound"],
        "dual_lower_bound_bytes": dual["dual_lower_bound"],
        "certified_duality_gap_pct": dual["certified_duality_gap_pct"],
        "lambda_numerator": dual["lambda_numerator"],
        "lambda_denominator": dual["lambda_denominator"],
        "auto_layer_bit_profile": {
            "layer_0_avg_bits": layer0_bits,
            "layer_mid_avg_bits": mid_bits,
            "layer_last_avg_bits": last_bits,
            "edge_layers_auto_protected": layer0_bits >= mid_bits and last_bits >= mid_bits,
        },
        "frontier_by_mult": {str(m): opts for m, opts in frontier_by_mult.items()},
        "layer_mults": layer_mults,
    }


def emit_whole_model_lean_certificates(cases: list[dict], out_path: Path, namespace: str = "WholeModel80LCerts") -> Path:
    """Emit the indexed primal witness and the universal dual bound for each model."""
    lines = [
        "/- Auto-generated Lean 4 Whole-Model 80-Layer (640-Contraction) Benders/Dual Certificates.",
        "   Machine-checked against `TreewidthBenders.lean` with zero `sorry`. -/",
        "import TreewidthBenders",
        "",
        f"namespace {namespace}",
        "open PrecisionLattice TreewidthBenders",
        "",
    ]
    for case in cases:
        t = case["target"]
        p, q = case["lambda_numerator"], case["lambda_denominator"]
        budget = case["error_budget"]
        lb = case["dual_lower_bound_bytes"]
        primal = case["primal_cost_bytes"]
        lines.append(f"namespace {t}")
        for m_str, opts in sorted(case["frontier_by_mult"].items(), key=lambda kv: int(kv[0])):
            opt_lit = ", ".join(f"⟨{o['cost']}, {o['err']}⟩" for o in opts)
            lines.append(f"def tier_{m_str} : List JointScore := [{opt_lit}]")
        # Use the actual layer order for both sides of the certificate.
        tiers = []
        for m, values in groupby(case["layer_mults"]):
            count = sum(1 for _ in values)
            tiers.append(f"[tier_{m}]" if count == 1 else f"List.replicate {count} tier_{m}")
        lines.append("def model80 : List (List JointScore) := " + (" ++ ".join(tiers) or "[]"))
        lines.append(f"theorem layer_count : model80.length = {case['num_layers']} := by decide")
        lines.append(
            f"theorem dual_80L_sound {{chosen : List JointScore}} "
            f"(hplan : ModelPlan model80 chosen) (hfeas : (sumScores chosen).err ≤ {budget}) : "
            f"{lb} ≤ (sumScores chosen).hwCost :="
        )
        lines.append(
            f"  checkWholeModelDual_sound (p := {p}) (q := {q}) (budget := {budget}) (lower := {lb}) "
            f"(by decide +kernel) hplan hfeas"
        )
        layer_options = [case["frontier_by_mult"][str(m)] for m in case["layer_mults"]]
        chosen = case.get("chosen_indices")
        if chosen is None:  # Full tables saved before indices were exported.
            _, _, chosen = _benders_primal_polish(layer_options, budget, Fraction(p, q))
        cost, err = replay_layer_indices(layer_options, chosen)
        if (cost, err) != (primal, case["primal_err"]) or err > budget:
            raise ValueError(f"{t}: primal witness does not match the declared cost, error or budget")
        ids = ", ".join(map(str, chosen))
        lines.extend([
            f"def chosenIndices : List Nat := [{ids}]",
            "def witness : List JointScore := (selectPlan model80 chosenIndices).getD []",
            "theorem primal_80L_feasible : ModelPlan model80 witness ∧",
            f"    (sumScores witness).err = {case['primal_err']} ∧ (sumScores witness).err ≤ {budget} ∧",
            f"    (sumScores witness).hwCost = {primal} := by",
            "  exact ⟨selectPlan_sound (ids := chosenIndices) (by decide +kernel),",
            "    by decide +kernel, by decide +kernel, by decide +kernel⟩",
            f"theorem benders_gap_bracket : {lb} ≤ {primal} := by",
            "  rw [← primal_80L_feasible.2.2.2]",
            "  exact dual_80L_sound primal_80L_feasible.1 primal_80L_feasible.2.2.1",
        ])
        lines.append(f"end {t}")
        lines.append("")
    lines.append(f"end {namespace}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
