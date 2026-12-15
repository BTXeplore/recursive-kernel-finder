"""Replay matched interventions without mixing single calls and repeated graphs."""
from fractions import Fraction
import json
from pathlib import Path

from ascend.p03.forecast.model import LIMITS
from .exposure import explain, project
from .graph import check, natural
from .rematch import replay as rematch
from .transcript import audit, compare_traces, identity_digest, predict_total, score


def _read(path):
    return json.loads(Path(__file__).with_name(path).read_bytes())


def _block(rows, labels):
    check(type(rows) is list and len(rows) == len(labels), "incomplete intervention")
    totals = [[0, 0] for _ in range(5)]
    for row, label in zip(rows, labels, strict=True):
        check(type(row) is list and len(row) == 6 and natural(row[0]) == label, "unmatched input")
        for cell, acc in zip(row[1:], totals, strict=True):
            check(type(cell) is list and len(cell) == 2, "expected A and B")
            for i, value in enumerate(cell):
                acc[i] += natural(value, 1)
    repeated, *single = totals
    attribution = explain(single)
    bulk = Fraction(repeated[0]-repeated[1], 12)
    single_change = attribution["isolated_saved_ns"]-bulk
    return dict(summed_medians_ns=totals, ratios=[str(Fraction(a, b)) for a, b in totals],
                bulk_saved_per_pass_ns=str(bulk), single_call_change_ns=str(single_change),
                attribution=attribution, bulk_wins_outer_loses=bulk > 0 > attribution["outer_saved_ns"])


def _transfer(calibration, target, old_radius):
    # Only the calibration set supplies a residual estimate. The last B column
    # of the target is reserved for scoring. Neither radius is a theorem.
    x, y = target["summed_medians_ns"][1]
    c, observed = target["summed_medians_ns"][4]
    center = calibration["attribution"]["residual_ns"]
    pred = project([[1, x, y, c]], [center-old_radius, center+old_radius])
    raw = pred["projected_ns"]
    return dict(center_from_proxy_ns=center, scenario=pred, observed_ns=observed,
                raw_abs_error_ns=abs(observed-raw), calibrated_abs_error_ns=abs(observed-raw-center),
                inside_scenario=abs(observed-raw-center) <= old_radius,
                certified_error_bound=False)


def _frequency(previous):
    d = _read("frequency1214.json")
    timing = d["sweep"]
    check(all(timing["runtime"]["programs"][k] == previous["programs"][k]
              for k in ("plain", "guided")), "frequency program mismatch")
    check(timing["layers"] == 40 and timing["rounds"] == 21, "incomplete sweep")
    expected = {("graph", n, False) for n in (1, 2, 4, 8, 12, 24)}
    expected.update({("graph", 1, True), ("eager", 1, False), ("eager", 1, True)})
    cases = []
    for mode, n, readers, a, b, x, y in timing["summed_medians_ns"]:
        check(type(readers) is bool and (mode, natural(n, 1), readers) in expected, "unexpected timing")
        expected.remove((mode, n, readers))
        for v in (a, b, x, y):
            natural(v, 1)
        cases.append(dict(mode=mode, readers=readers, calls=n, event_ratio=str(Fraction(a, b)),
                          wall_ratio=str(Fraction(x, y)), event_saving_per_pass_ns=str(Fraction(a-b, n)),
                          wall_saving_per_pass_ns=str(Fraction(x-y, n))))
    check(not expected, "missing frequency")
    # The earlier variant fixes numeric rounding but can still lose the sign of zero.
    keys = {(x, y) for x in ("random", "bf16_buckets", "ties") for y in ("fp4", "fp8")}
    changes = []
    for case, dtype, n, approx, numeric, bits, signed in d["quantization"]:
        check((case, dtype) in keys, "numeric case")
        keys.remove((case, dtype))
        for value in (approx, numeric, bits, signed):
            natural(value, 0, natural(n, 1))
        check(bits >= numeric, "bit mismatch count")
        changes.append(dict(case=case, dtype=dtype, elements=n, approximate_mismatches=approx,
                            exact_scale_mismatches=numeric, exact_scale_bit_mismatches=bits,
                            signed_fix_bit_mismatches=signed))
    check(not keys, "missing quantization control")
    return dict(timing=cases, quantization=changes, power=d["power"], source_sha256=timing["sha256"],
                interpretation="separate event and synchronized host wall timers; fixed inputs")


def _delivery(bos, previous, frequency):
    events = _read("requests1214.json")
    traces = _read("traces1214.json")
    manifest = _read("decode_programs.json")
    check(set(events) == {"base", "signed"}, "two separate runs required")
    decoders = manifest.pop("decoders")
    forecast_hash = manifest.pop("forecast")
    check(decoders == {"base": frequency["quant_witness"]["runtime"]["decoder"],
                       "signed": frequency["sign_witness"]["runtime"]["decoder"]},
          "unexpected decoder revision")
    manifest.update({k: previous["programs"][k] for k in ("plain", "guided")})
    repeated, *_, both = bos["summed_medians_ns"]
    radius = max(abs(x["control_vs_assisted"]["residual_ns"]) for x in previous["consumer_runs"])
    results = {}
    for name in ("base", "signed"):
        row = score(events[name], dict(manifest, decode=decoders[name]))
        trace = traces.get(row["signature"])
        check(identity_digest(trace) == row["signature"] and trace["tokens"] == row["tokens"]
              and trace["logits"] == row["logits"], "layer receipt mismatch")
        a, b = row["wall_ns"]
        n = 12*len(row["tokens"])
        predicted = predict_total(a, n, repeated, both, radius)
        results[name] = dict(row, forecast=predicted, forecast_test=audit(predicted, b))
    same = results["base"]["signature"] == results["signed"]["signature"]
    cross = compare_traces(traces["cpu"], traces[results["signed"]["signature"]])
    return dict(runs=results, cpu_vs_signed=cross, forecast_sha256=forecast_hash, identical_across_runs=same,
                stable_in_both=same and all(v["result"]["entire_request"]["stable_in_sample"]
                                            for v in results.values()),
                scope="BOS greedy 40-layer short requests, batch 1, four serial device partitions",
                measured_service=False, **LIMITS)


def replay():
    data = _read("readers1214.json")
    check(data["scopes"] == ["x12", "base", "mix", "route", "both"]
          and data["samples_per_cell"] == 21, "timing layout")
    previous = rematch()
    runtime = data["runtime"]
    check(all(runtime["programs"][k] == previous["programs"][k] for k in ("plain", "guided")),
          "candidate changed")
    samples = data["median_ns"]
    proxy = _block(samples["proxy"], range(40))
    bos = _block(samples["bos"], range(40))
    sizes = (1, 3, 12, 31, 64, 129, 384, 513)
    check(len(samples["heldout"]) == len(sizes), "shape set")
    shapes = {str(n): _block([row], [n]) for row, n in zip(samples["heldout"], sizes, strict=True)}
    radius = previous["prior_absolute_residual_ns"]
    return dict(scopes=data["scopes"], runtime=runtime, source_sha256=data["source_sha256"],
                proxy=proxy, bos=bos, heldout=shapes, frequency=_frequency(previous), proxy_to_bos=_transfer(proxy, bos, radius),
                delivery=_delivery(bos, previous, _read("frequency1214.json")),
                historical_budget_failures=[
                    run["control_vs_assisted"]["exceeds_previous_absolute_residual"]
                    for run in previous["consumer_runs"]
                ],
                scope="single BOS and shape interventions, summed medians; no service claims",
                measured_service=False, universal_equivalence=False, **LIMITS)
