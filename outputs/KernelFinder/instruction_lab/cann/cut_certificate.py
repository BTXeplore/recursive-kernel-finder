"""Export the shared eviction choices, direct stages and returned frontiers for the Lean cut proof."""
import argparse
from pathlib import Path

from .budget_search import FactoredScheduleDAG, Model, ScheduleDAG
from .budget_study import LIMIT, prepare
from .fixtures import residual
from .records import DATA, read


def source():
    graph = residual(2, 2, (1, 5, 17), shape=(5, 17))
    regions, admitted, request = prepare(graph, read(DATA / "profiles.json"))
    model = Model(graph, regions, admitted, "persistent")
    raw = ScheduleDAG(model, LIMIT)
    split = FactoredScheduleDAG(model, LIMIT)
    tables, _ = split.frontiers()
    # Original state identifiers come from the unchanged MultiAddBudgetEvidence export.
    states = list(reversed(raw.outgoing))
    state_id = {s: i for i, s in enumerate(states)}
    shared = list(split.outgoing)
    shared_id = {k: i for i, k in enumerate(shared)}

    lines = [
        "import RecursiveFuser.CutObservations",
        "import RecursiveFuser.MultiAddBudgetEvidence",
        "open RecursiveFuser.FusionBudget MultiAddBudgetEvidence",
        "namespace MultiAddCutTables",
        "-- CANN admission request " + request,
        f"abbrev K := Fin {len(shared)}",
        "",
    ]

    def add_table(name, arg_type, result_type, keys, entries, fallback):
        lines.extend([f"def {name} (s : {arg_type}) : {result_type} :=", "  match s.val with"])
        for i, key in enumerate(keys):
            lines.append(f"  | {i} => {entries(key)}")
        lines.extend([f"  | _ => {fallback}", ""])

    def lean_list(items):
        return "[" + ", ".join(items) + "]"

    def keep_choices(state):
        return lean_list(f"⟨{shared_id[kept]},{spill}⟩" for kept, spill in split.choices[state])

    def edges(key):
        moves = (split.moves[i] for i in split.outgoing[key])
        return lean_list(f"⟨{state_id[m.target]},⟨{m.traffic},{m.peak}⟩⟩" for m in moves)

    def scores(state):
        return lean_list(f"⟨{cost},{peak}⟩" for cost, peak, _ in tables[state].points)

    add_table("cut", "I", "Nat", states, lambda s: s[0], "0")
    add_table("choices", "I", "List (KeepChoice K)", states, keep_choices, "[]")
    add_table("direct", "K", "List (Edge I)", shared, edges, "[]")
    add_table("returned", "I", "List Score", states, scores, "[]")
    for layout in ("dense", "rows32"):
        lines.append(f"abbrev {layout}AfterFirstAdd : I := {state_id[1, (('n1.0', layout),)]}")
    return "\n".join([*lines, "end MultiAddCutTables", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = source()
    if args.check:
        if args.output.read_text(encoding="utf-8") != result:
            raise SystemExit("MultiAdd cut-certificate tables differ from the current search")
    else:
        args.output.write_text(result, encoding="utf-8", newline="\n")
