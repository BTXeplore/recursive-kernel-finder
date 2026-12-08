"""Replay RTX 4060 samples independently and dispatch only under measured shape/layout contracts."""

import json
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from math import comb
from pathlib import Path
from statistics import median

from .gemm_candidates import TILES, plans, select
from .gemm_cuda import kernel_source

HERE = Path(__file__).resolve().parent
FIRST = HERE / "alphatensor-4060.json"
CONFIRM = HERE / "alphatensor-4060-confirm.json"


def read_pair():
    return json.loads(FIRST.read_bytes()), json.loads(CONFIRM.read_bytes())


def _need(ok, what):
    if not ok:
        raise ValueError(what)


def _sha_reference(mnk, seed, full=False):
    """Regenerate references without a GPU, with arbitrary-precision scalar products for overflow."""
    import numpy as np

    m, n, k = mnk
    gen = np.random.default_rng(seed)
    a0 = gen.integers(-7, 8, (m, k), dtype=np.int64)
    b0 = gen.integers(-7, 8, (k, n), dtype=np.int64)
    results = {}
    for w in (32, 64):
        dtype = np.dtype(f"uint{w}")
        if full:
            a = np.frombuffer(gen.bytes(m * k * dtype.itemsize), dtype=dtype).reshape(m, k)
            b = np.frombuffer(gen.bytes(k * n * dtype.itemsize), dtype=dtype).reshape(k, n)
            expected = [
                [sum(int(a[i, t]) * int(b[t, j]) for t in range(k)) % (1 << w) for j in range(n)]
                for i in range(m)
            ]
        else:
            # Elementwise multiply and sum, independent of the benchmark's integer matmul call.
            expected = [(a0[i, :, None] * b0).sum(axis=0) for i in range(m)]
        results[str(w)] = sha256(np.asarray(expected, dtype=dtype).tobytes()).hexdigest()
    return results


def _key(mnk, cell):
    return tuple(mnk), cell["bits"], cell["layout"], cell["tile"]


def _cells(session):
    return {_key(shape["mnk"], cell): cell for shape in session["shapes"] for cell in shape["holdout"]}


def verify(base, repeat, first_bytes, *, check_inputs=True):
    """Re-enumerate all 384 plans, winners, sign-test tails and source groups from the submitted records."""
    candidates = plans()
    plan_map = {p.name: p for p in candidates}
    expected_groups = {}
    for p in candidates:
        expected_groups.setdefault(f"{p.bits}-{p.tile}-{p.comm}", []).append(kernel_source(p))
    expected_sources = {g: sha256("".join(src).encode()).hexdigest() for g, src in expected_groups.items()}
    primary = _cells(base)
    shapes = {(96, 96, 96), (129, 257, 193), (256, 256, 256), (384, 384, 384)}
    contracts = {
        (s, w, l, t) for s in shapes for w in (32, 64) for l in ("row", "bt") for t in (*TILES, "any")
    }
    _need(repeat.get("confirmation_of") == sha256(first_bytes).hexdigest(), "confirmation file identity")
    _need(
        base["seed"] != repeat["seed"]
        and [r["mnk"] for r in base["shapes"]] == [r["mnk"] for r in reversed(repeat["shapes"])],
        "independent seeds and reversed run",
    )
    _need(
        (base["gpu"], base["arch"]) == (repeat["gpu"], repeat["arch"])
        and base["arch"] == "sm_89"
        and "4060" in base["gpu"],
        "device identity",
    )
    _need(
        base["resources"] == repeat["resources"] and base["modules"] == repeat["modules"],
        "compiled kernel identity",
    )
    for run in (base, repeat):
        _need(
            len(run["shapes"]) == len(shapes)
            and set(_cells(run)) == contracts
            and run["tests"] == len(contracts),
            "complete shape and tile domain",
        )
        _need(set(run["resources"]) == set(plan_map), "resource inventory")
        _need(
            len(run["modules"]) == len(expected_sources)
            and {m["group"]: m["source"] for m in run["modules"]} == expected_sources
            and all(len(m["cubin"]) == 64 for m in run["modules"]),
            "kernel source digests",
        )
        check = run["full_width_check"]
        _need(
            check["mnk"] == [13, 17, 9]
            and check["kernels"] == len(candidates)
            and check["seed"] == run["seed"],
            "full-width validation inventory",
        )
        if check_inputs:
            _need(check["sha256"] == _sha_reference(check["mnk"], check["seed"], True), "full-width oracle")
        for name, p in plan_map.items():
            res = run["resources"][name]
            _need(
                0 < res["regs"] <= 255 and res["active_blocks"] >= 1 and res["local_bytes"] >= 0,
                "compiled resources",
            )
            lr, lc, mr, mc, kp = TILES[p.tile]
            shared = 4 * kp * (lr * mr + lc * mc) * (p.bits // 8) if p.comm == "shared" else 0
            _need(res["shared_bytes"] == shared, "static shared footprint")
        for idx, shape in enumerate(run["shapes"], 1):
            mnk, raw = shape["mnk"], shape["calibration_ns"]
            _need(
                len(shape["holdout"]) == 20
                and set(raw) == set(plan_map)
                and all(
                    len(xs) == run["tune_rounds"] == 5 and all(type(x) is int and x > 0 for x in xs)
                    for xs in raw.values()
                ),
                "complete calibration samples",
            )
            _need(shape["seed"] == run["seed"] + 2 * idx, "input seed sequence")
            if check_inputs:
                _need(
                    shape["reference"] == _sha_reference(mnk, shape["seed"])
                    and shape["holdout_reference"] == _sha_reference(mnk, shape["seed"] + 1),
                    "independent matrix oracle",
                )
            finalists = set()
            for cell in shape["holdout"]:
                key = _key(mnk, cell)
                for family in ("ordinary", "seven"):
                    if run is base:
                        pool = [
                            p.name
                            for p in candidates
                            if (p.bits, p.layout) == key[1:3]
                            and key[3] in (p.tile, "any")
                            and (p.formula == "ordinary") == (family == "ordinary")
                        ]
                        chosen = min(pool, key=lambda n: (sorted(raw[n])[2], n))
                    else:
                        chosen = primary[key][family]
                    _need(chosen == cell[family], "held-out pair matches frozen finalists")
                    finalists.add(chosen)
                pairs, order = cell["samples_ns"], cell["seven_first"]
                _need(
                    len(pairs) == len(order) == run["pairs"] == 25
                    and set(order) == {"0", "1"}
                    and abs(order.count("1") - order.count("0")) == 1,
                    "balanced trial count",
                )
                _need(
                    all(len(pair) == 2 and all(type(x) is int and x > 0 for x in pair) for pair in pairs),
                    "timing data",
                )
                ratios = sorted(Fraction(a, b) for a, b in pairs)
                failures = sum(r <= Fraction(21, 20) for r in ratios)
                tail = sum(comb(25, j) for j in range(failures + 1))
                _need(
                    cell["median_ratio"] == round(float(ratios[12]), 6)
                    and cell["above_margin"] == 25 - failures
                    and cell["tail_numerator"] == tail
                    and cell["switch"] == (Fraction(tail, 2**25) <= Fraction(1, 20 * len(contracts))),
                    "holdout decision",
                )
            _need(sorted(finalists) == shape["holdout_kernels"], "held-out correctness inventory")
    confirmed = _cells(repeat)
    return [k for k, b in primary.items() if b["switch"] and confirmed[k]["switch"]]


def dispatch(
    base, repeat, mnk, bits, layout, tile=None, *, max_slots=None, max_registers=None, min_blocks=1
):
    """Use a replicated switch only for its exact contestants; recompute feasible alternatives under caps."""
    if bits not in (32, 64) or layout not in ("row", "bt") or tile not in (*TILES, None):
        raise ValueError("unsupported precision, layout or tile")
    if any(n is not None and n < 0 for n in (max_slots, max_registers, min_blocks)):
        raise ValueError("resource limits must be nonnegative")
    shape = next((r for r in base["shapes"] if tuple(r["mnk"]) == tuple(mnk)), None)
    if shape is None:
        return {"kernel": None, "reason": "unmeasured_shape"}
    key = (tuple(mnk), bits, layout, tile or "any")
    fst, snd = (_cells(s)[key] for s in (base, repeat))
    limits = {
        "bits": bits,
        "layout": layout,
        "tile": tile,
        "max_slots": max_slots,
        "max_registers": max_registers,
        "min_blocks": min_blocks,
    }

    def best(family):
        return select(shape["calibration_ns"], base["resources"], family=family, **limits)

    ordinary, seven = best("ordinary"), best("seven")
    candidates = [name for name in (ordinary, seven) if name]
    measured = min(((median(shape["calibration_ns"][name]), name) for name in candidates), default=None)
    optimum = {"kernel": measured[1], "ns": measured[0]} if measured else None
    if ordinary is None:
        return {
            "kernel": seven,
            "reason": "only_seven_feasible" if seven else "infeasible",
            "calibration_minimum": optimum,
            "resources": base["resources"][seven] if seven else None,
        }
    speed = fst["switch"] and snd["switch"]
    matched = (ordinary, seven) == (fst["ordinary"], fst["seven"]) == (snd["ordinary"], snd["seven"])
    use_seven = speed and matched
    name = seven if use_seven else ordinary
    return {
        "kernel": name,
        "reason": "replicated_switch" if use_seven else "ordinary_default",
        "calibration_minimum": optimum,
        "frozen_pair_matches": matched,
        "holdout_ratios_for_frozen_pair": [fst["median_ratio"], snd["median_ratio"]],
        "resources": base["resources"][name],
    }


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--mnk", type=int, nargs=3, metavar=("M", "N", "K"))
    ap.add_argument("--bits", type=int, choices=(32, 64), default=32)
    ap.add_argument("--layout", choices=("row", "bt"), default="row")
    ap.add_argument("--tile", choices=TILES)
    ap.add_argument("--max-slots", type=int)
    ap.add_argument("--max-registers", type=int)
    ap.add_argument("--min-blocks", type=int, default=1)
    a = ap.parse_args()
    base, repeat = read_pair()
    winners = verify(base, repeat, FIRST.read_bytes(), check_inputs=a.mnk is None)
    if a.mnk is None:
        print(
            f"{len(base['resources'])} kernels, {base['tests']} pairs per session, {len(winners)} replicated switches."
        )
        for w in winners:
            print(*w)
    else:
        print(
            json.dumps(
                dispatch(
                    base,
                    repeat,
                    a.mnk,
                    a.bits,
                    a.layout,
                    a.tile,
                    max_slots=a.max_slots,
                    max_registers=a.max_registers,
                    min_blocks=a.min_blocks,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
