"""Verify production budget claims against the exact 5×17 two-Add, two-quantizer Lean graph."""

import argparse
import json
import subprocess

from .admission import FORMAL
from .budget_certificate import render
from .budget_replay import Ledger, require
from .budget_search import Model, ScheduleDAG, budget_sweep
from .budget_study import LIMIT, prepare
from .fixtures import residual
from .records import DATA, digest, encoded, read


def edge_index(dag, request):
    # Two layouts can have identical weights and destinations. Bind their physical identities
    # and local order to the wire format as well as checking the exported Lean score graph.
    records, index = [], {}
    for state in reversed(dag.outgoing):
        local, physical = {}, []
        for position, i in enumerate(dag.outgoing[state]):
            move = dag.moves[i]
            step = dag.plan((move.traffic, move.peak, (i,)), state)["stages"][0]
            key = encoded(step)
            require(key not in local, "ambiguous stage in the physical graph")
            local[key] = position, move.target
            physical.append([step, move.target])
        index[state] = local
        records.append([state, physical])
    return digest(encoded([request, records])), index


def claim_for(start, index, ledger, row):
    cap = row["capacity_bytes"]
    if row["status"] == "infeasible":
        return [cap, None]
    require(row["status"] == "optimal", "an incomplete search cannot issue a policy claim")
    ledger.path(row, cap)
    state, path = start, []
    for step in row["stages"]:
        match = index[state].get(encoded(step))
        require(match is not None, "stage missing from the frozen physical graph")
        position, state = match
        path.append(position)
    return [cap, [row["traffic_bytes"], row["peak_bytes"], path]]


def rejected_controls(claims):
    by_capacity = dict(claims)
    traffic, peak, path = by_capacity[544]
    return [
        [544, None],                                      # false infeasibility
        [733, by_capacity[734]],                          # one byte over capacity
        [544, by_capacity[352]],                          # feasible but suboptimal
        [544, [traffic + 1, peak, path]],                 # claimed cost differs
        [544, [traffic, peak, by_capacity[352][2]]],      # optimal score on a different path
        [544, [traffic, peak, path[:-1]]],                # stops early
        [544, [traffic, peak, [*path, 0]]],               # continues after terminal
        [544, [traffic, peak, [10**6, *path[1:]]]],       # missing edge
    ]


def verify(capacities, *, audit=False):
    g = residual(2, 2, (1, 5, 17), shape=(5, 17))
    regions, admitted, request = prepare(g, read(DATA / "profiles.json"))
    dag = ScheduleDAG(Model(g, regions, admitted, "persistent"), LIMIT)
    frozen = FORMAL / "RecursiveFuser" / "MultiAddBudgetEvidence.lean"
    require(render(dag, request) == frozen.read_text(encoding="utf-8"), "Lean interface graph drift")
    ledger = Ledger(g, admitted)
    graph_id, index = edge_index(dag, request)
    result = budget_sweep(g, regions, admitted, capacities, complete=True, mode="persistent")
    require(result["status"] == "complete", "no certificate for an unfinished search")
    rows = result["results"]
    require([r["capacity_bytes"] for r in rows] == capacities, "capacity query order changed")
    claims = [claim_for(dag.start, index, ledger, row) for row in rows]
    controls = rejected_controls(claims) if audit else []
    if audit:
        # The old forward tie break uses a different final quantizer layout at 544.
        tied, _ = dag.forward_reference(544)
        alternate = claim_for(dag.start, index, ledger, {"capacity_bytes": 544, **tied})
        winner = dict(claims)[544]
        require(alternate[1][:2] == winner[:2] and alternate[1][2] != winner[2],
                "expected a distinct realizable path with the same optimal score")
        controls.append(alternate)
    # Build the exact imported modules for this checkout before invoking the Lean verifier.
    subprocess.run(["lake", "build", "RecursiveFuser.MultiAddPolicyEvidence"],
                   cwd=FORMAL, check=True, stdout=subprocess.PIPE)
    run = subprocess.run(["lake", "env", "lean", "--run", "MultiAddPolicyCheck.lean"],
                         cwd=FORMAL, input=json.dumps([graph_id, claims + controls]), text=True, capture_output=True)
    if run.returncode:
        raise RuntimeError(run.stderr or run.stdout)
    flags = json.loads(run.stdout)
    expected = [True] * len(rows) + [False] * len(controls)
    require(isinstance(flags, list) and len(flags) == len(expected)
            and all(a is b for a, b in zip(flags, expected)), "unexpected Lean policy verdict")
    return {"verified_queries": len(rows), "rejected_controls": len(controls)} if audit else rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capacities", nargs="*", type=int, help="hard capacities in bytes")
    args = parser.parse_args()
    # Cover every byte through the last breakpoint, its successor, and a capacity wider than uint64.
    caps = args.capacities or [*range(736), 2**64 + 1]
    print(json.dumps(verify(caps, audit=not args.capacities), indent=2))
