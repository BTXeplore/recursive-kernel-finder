"""Export the real double-quantizer graph, its interface edges and per-interface exact frontiers."""

import argparse
from pathlib import Path

from .budget_search import Model, ScheduleDAG
from .budget_study import LIMIT, prepare
from .fixtures import residual
from .records import DATA, read


def source():
    g = residual(2, 2, (1, 5, 17), shape=(5, 17))
    regions, admitted, req = prepare(g, read(DATA / "profiles.json"))
    dag = ScheduleDAG(Model(g, regions, admitted, "persistent"), LIMIT)
    return render(dag, req)


def render(dag, req):
    tables, _ = dag.frontiers()
    keys = list(reversed(dag.outgoing))
    ids = {state: k for k, state in enumerate(keys)}
    lines = [
        "import RecursiveFuser.FusionBudget",
        "open RecursiveFuser.FusionBudget",
        "namespace MultiAddBudgetEvidence",
        "set_option maxRecDepth 16000",
        "set_option maxHeartbeats 3000000",
        "-- CANN admission request " + req,
        f"abbrev I := Fin {len(keys)}",
        "",
    ]
    for mode in ("graph", "points"):
        out = "List (Edge I)" if mode == "graph" else "List Score"
        lines.extend([f"def {mode} (s : I) : {out} :=", "  match s.val with"])
        for k, state in enumerate(keys):
            if mode == "graph":
                entries = []
                for i in dag.outgoing[state]:
                    m = dag.moves[i]
                    entries.append(f"⟨{ids[m.target]}, ⟨{m.traffic},{m.peak}⟩⟩")
                lines.append(f"  -- cut {state[0]}, resident {state[1]}")
            else:
                entries = [f"⟨{c},{p}⟩" for c, p, _ in tables[state].points]
            lines.append(f"  | {k} => [" + ", ".join(entries) + "]")
        lines.extend(["  | _ => []", ""])
    lines.extend(
        [
            "theorem cover (s : I) : Exact graph 0 s (points s) := by",
            "  apply certify (fun i : I => i.val)",
            "  · decide +kernel",
            "  · decide +kernel",
            "",
            f"abbrev root : I := {ids[dag.start]}",
        ]
    )
    for cap in (352, 734):
        cost = tables[dag.start].best(cap)[0]
        lines.extend(
            [
                f"theorem optimum{cap} : (∃ v, Runs graph 0 root v ∧ v.peak ≤ {cap} ∧ v.traffic ≤ {cost}) ∧",
                f"    ¬ (∃ v, Runs graph 0 root v ∧ v.peak ≤ {cap} ∧ v.traffic ≤ {cost - 1}) := by",
                f"  rw [← checked_query (cover root) {cap} {cost}, ← checked_query (cover root) {cap} {cost - 1}]",
                "  decide +kernel",
            ]
        )
    lines.extend(
        [
            "theorem affine_capacity (t : Nat) :",
            "    ((points root).any (fun x => decide (x.peak ≤ 351+t)) = true ↔ 1 ≤ t) ∧",
            "    (within (points root) (351+t) 2012 = true ↔ 1 ≤ t) ∧",
            "    (within (points root) (351+t) 2011 = true ↔ 193 ≤ t) := by",
            "  have tab : points root = [⟨2012,352⟩, ⟨1842,544⟩, ⟨1672,608⟩, ⟨1332,734⟩] := by decide +kernel",
            "  rw [tab]",
            "  simp only [within, List.any_cons, List.any_nil, Bool.or_eq_true, decide_eq_true_eq]",
            "  grind",
        ]
    )
    lines.extend(
        [
            "#print axioms " + x
            for x in (
                "cover",
                "optimum352",
                "optimum734",
                "affine_capacity",
                "fold_exact",
                "query_iff",
                "pitch32_covers",
                "pitch32_least",
                "pitch_injective",
                "row_program",
            )
        ]
    )
    lines.extend(["end MultiAddBudgetEvidence", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="check the existing source against this exact graph"
    )
    args = parser.parse_args()
    result = source()
    if args.check:
        if args.output.read_text(encoding="utf-8") != result:
            raise SystemExit("CANN interface/transition/evidence drift")
    else:
        args.output.write_text(result, encoding="utf-8", newline="\n")
