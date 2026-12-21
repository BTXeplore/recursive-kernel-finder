"""Replay the reduced service evidence from the four-boot graph rematch.

The complete raw-counter audit is docs/math/graph-rematch/study.py. The
read-only agent entry checks the archived grade and recomputes the steps,
rate ratios and forecasts without importing scripts from the archive.
"""
import json
from hashlib import sha256
from pathlib import Path

from ..delivery.model import step_budget
from ..forecast.graph import check
from ..forecast.lattice import assess
from ..forecast.model import LIMITS, Work
from ..forecast.reversal import forecast_reversal, global_history

ROOT = Path(__file__).resolve().parents[5] / "docs" / "math" / "graph-rematch"
PIN = "569ab2a6c35f9d304dbca0d0f3219af4a2cb4d91f036158362c7c5aa056f33d8"


def _score(row, history):
    baseline, candidate = row["baseline"], row["candidate"]
    result = forecast_reversal(baseline, history=history, candidate=candidate,
                               frozen_sha256=row["forecast"]["frozen_sha256"])
    actual = result.pop("observed")
    grid = assess(baseline, history)
    check(actual == row["observed"] and row["forecast"] == result and grid == row["grid"], "forecast")
    budget = step_budget(Work(**baseline), Work(**candidate).wall)
    check(budget == row["post_run_budget"], "step budget")
    return dict(rate_hull=result["tok_s"], in_rate_hull=actual["in_rate_hull"],
                rate_hit=row["rate_hit"], joint_hit=row["joint_hit"], reversal=actual["reversal"],
                step_effect_us=actual["step_component_us"], count_effect_us=actual["count_component_us"],
                measured_steps=candidate["steps"], max_steps_at_observed_wall=budget["max_steps_both"])


def replay():
    raw = (ROOT / "grade.json").read_bytes()
    check(sha256(raw).hexdigest() == PIN, "graph rematch grade")
    grade = json.loads(raw)
    history = global_history()
    records = {}
    for pair in grade["pairs"]:
        name = pair["pair"]
        blind, matched = (grade[k][name] for k in ("blinded_g1", "matched_g1_g2"))
        check(blind["candidate"] == matched["candidate"], "outcome drift")
        check(blind["baseline"] == grade["blinded_g1"]["1"+name[1:]]["baseline"], "forecast baseline")
        records[name] = dict(**pair, blind_g1=_score(blind, history), matched=_score(matched, history),
                             matched_uses_later_control=name.startswith("2/"))
    keys = ("candidate", "gain_pct", "totals", "both_count", "stable_throughput", "acceptance_ok", "kv_ok",
            "no_preemption", "reversal_count", "elapsed_saved_us", "proxy_confirmed", "quality_equivalence")
    return dict(source="hot32_graph_rematch", rounds=records, independent_boot_pairs=2,
                quality_probes={name: r["probes"] for name, r in grade["boots"].items()},
                unverified=grade["unverified"], **{k: grade[k] for k in keys}, **LIMITS)
