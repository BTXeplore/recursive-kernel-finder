"""Reproduce the RKF table, cost-box and service-transfer diagnostics."""
import argparse
from dataclasses import asdict
from fractions import Fraction as Q
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TOKENS = 48 * 1024
sys.path.insert(0, str(HERE / "search"))
sys.path.insert(0, str(HERE / "protocol"))

from compat_0731 import rows, ticks, WEIGHTS, replay, crosscheck, require
from transfer import diagnose
from replay import replay as verify
from verify import boot


def stability(screen, mode, solve):
    table = replay(screen, mode)
    result = crosscheck(table, solve)
    # Model one shared price per (shape, binary), not 85 independent draws.
    edges = {r["side"]: r for r in rows(screen / "edge3" / "edge.jsonl") if r["m"] == 96}
    for consumer in table["request"]["consumers"]:
        side = consumer["id"]
        for row in consumer["rows"]:
            samples = [ticks(v)*WEIGHTS[side] for v in edges[side][mode][row["id"]]]
            row["interval"] = [min(samples), max(samples)]
    robust = solve(**table["request"])
    require(robust["cost"] == result["cost"], "center mismatch")
    box = robust["stability"]
    options = {s["id"]: s["rows"] for s in table["request"]["consumers"]}
    def cost(j):
        return sum(r["interval"][int(r["id"] == robust["choices"][s])]
                   for s in options for r in options[s] if r["id"] == j)
    optimum = min(map(cost, table["totals"]))
    require(box["rival_cost"] == optimum and box["worst_regret"] ==
            cost(robust["bindings"]["module"])-optimum, "box mismatch")
    return dict(winner=robust["bindings"]["module"], unit="0.1 ns", gap=robust["gap"],
                local=table["local_winners"], box=box)


def transfer(base, deltas, model):
    # Illustrative scenarios. One proxy invocation per scheduler step at
    # fixed delivery is an explicit assumption. No device wall bound follows.
    pp = {"saving_us": [min(deltas), max(deltas)],
          "length_ratio": [1, 1], "residual_ratio": [1, 1]}
    scenario = model.forecast_e2e(asdict(base), [pp])
    gate = max(model.HISTORY, base.rate)
    need = base.wall-1_000_000*base.delivery/gate
    return dict(rate=float(base.rate), mean_length=float(base.length),
                us_per_step=float(base.wall), steps=base.steps,
                conditional_rate_tok_s=list(map(lambda r: float(Q(r)), scenario["tok_s"])),
                need_saving_us_strict=float(need), at_max_delta_required_delivery_ratio_strict=float(
                    (base.wall-max(deltas))*gate/(1_000_000*base.delivery)),
                decision=scenario["decision"], no_assumptions=model.forecast_e2e(asdict(base))["decision"])


def pair(base, cand, model):
    e = model.explain(base, cand)
    # Positive terms save seconds. Average the two exact orders of change.
    benefit_step = (base.wall-cand.wall)*(base.steps+cand.steps)/2
    benefit_count = (base.steps-cand.steps)*(base.wall+cand.wall)/2
    require(benefit_step+benefit_count == base.elapsed_us-cand.elapsed_us, "time identity")
    return dict(rate_g=float(base.rate), rate_t=float(cand.rate),
                factor_pct={k: float(100*(Q(v)-1)) for k, v in e.items() if k.endswith("_ratio")},
                step_seconds_saved=float(benefit_step/10**6),
                count_seconds_saved=float(benefit_count/10**6),
                step_us_saved=float(base.wall-cand.wall),
                minus_steps=base.steps-cand.steps,
                faster_step_slower_run=e["faster_step_slower_run"])


def main(kf, full):
    sys.path.insert(0, str(kf))
    from service_model.compatibility import solve
    from ascend.p03.forecast import model
    verify(inputs_only=not full)
    screen = HERE / "screen"
    table = {mode: stability(screen, mode, solve) for mode in ("cold", "hot")}
    diagnostics = diagnose(screen)
    deltas = [Q(-p["paired_median_minus_gold"]["row2"], 10000) for p in diagnostics["proxy"]]
    result = dict(cost_tables=table, paired_graph_savings_us=list(map(float, deltas)),
                  baseline_scenarios={}, can_dispatch=False, authorizes_speed_claim=False)
    if full:
        result["actual"] = {}
    arms = {"g": [], "t": []}
    for i in ("1", "2") if full else ("1",):
        def records(k):
            tag = k + i
            return boot(HERE/"evidence"/tag, tag, "gold" if k == "g" else "row2")["rows"]
        g = records("g")
        result["baseline_scenarios"]["g"+i] = [
            transfer(model.pool([r], TOKENS), deltas, model) for r in g]
        if full:
            t = records("t")
            arms["g"].extend(g)
            arms["t"].extend(t)
            for a, b in zip(g, t, strict=True):
                result["actual"][i+"/"+a["run"]] = pair(model.pool([a], TOKENS),
                                                       model.pool([b], TOKENS), model)
    if full:
        result["actual"]["total"] = pair(model.pool(arms["g"], TOKENS),
                                         model.pool(arms["t"], TOKENS), model)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kf", type=Path, default=HERE.parents[2]/"outputs"/"KernelFinder")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    print(json.dumps(main(args.kf, args.full), indent=2, allow_nan=False))
