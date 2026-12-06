"""Free-tile CUDA trials on three input domains, with accuracy eligibility fixed before timing."""

import argparse
import json
import random
from contextlib import ExitStack
from datetime import UTC, datetime
from fractions import Fraction
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .driver import GPU, Int
from .fp32_error import BUDGETS, DOMAINS, bound_for, check_inputs
from .gemm_benchmark import _attributes, paired_decision, telemetry
from .gemm_candidates import plans
from .gemm_cuda import FLOAT_FLAGS, Nvrtc, module_images

SHAPES = ((96, 96, 96), (256, 256, 256), (129, 257, 193), (384, 384, 384), (64, 512, 32), (64, 256, 768))
LAYOUTS = ("row", "bt")
TUNE, PAIRS, REPLAYS = 5, 25, 4
TESTS = len(SHAPES) * len(DOMAINS) * len(BUDGETS) * len(LAYOUTS)
SEEDS = (40603219, 40607291)
HERE = Path(__file__).resolve().parent
FILES = (HERE / "fp32-4060-first.json", HERE / "fp32-4060-confirm.json")


def sample(mnk, profile, seed):
    import numpy as np

    m, n, k = mnk
    gen = np.random.default_rng(seed)
    scale, cap = {"grid": (4, 16), "unit": (18, 1 << 18), "wide": (14, 1 << 18)}[profile]
    a = gen.integers(-cap, cap + 1, (m, k), dtype=np.int64)
    b = gen.integers(-cap, cap + 1, (k, n), dtype=np.int64)
    assert k * cap**2 < 1 << 52

    def convert(x):
        return np.ldexp(x.astype(np.float32), -scale)

    return convert(a), convert(b), a @ b, 2 * scale


def exact_error(out, ref, scale):
    import numpy as np

    y = np.ldexp(np.asarray(out, dtype=np.float64).reshape(ref.shape), scale)
    if not np.all(np.isfinite(y)) or np.max(np.abs(y)) >= 2**62 or not np.array_equal(y, np.trunc(y)):
        raise ValueError("unexpected nonfinite, out-of-range, or off-grid GEMM output")
    return int(np.abs(y.astype(np.int64) - ref).max())


def finalists(raw, candidates, k, domain, layout, budget, resources=None, reg_cap=None):
    choices = {"ordinary": [], "seven": []}
    for p in candidates:
        if p.layout != layout or (reg_cap is not None and resources[p.name]["regs"] > reg_cap):
            continue
        err = bound_for(p, k, domain)
        if err is not None and err <= budget:
            choices["ordinary" if p.formula == "ordinary" else "seven"].append(
                (median(raw[p.name]), p.name)
            )
    return [min(names)[1] if names else None for names in choices.values()]


def _measure(gpu, kernels, catalog, mnk, profile, seed, rng, frozen):
    m, n, k = mnk
    a, b, c = [gpu.allocate(x * 4) for x in (m * k, n * k, m * n)]
    bt = gpu.allocate(k * n * 4)
    domain = DOMAINS[profile]

    def upload(data_seed):
        x, y, ref, s = sample(mnk, profile, data_seed)
        if not (
            check_inputs(x, domain.a_cap, domain.a_scale) and check_inputs(y, domain.b_cap, domain.b_scale)
        ):
            raise AssertionError("corpus violates the declared domain")
        gpu.upload(a, x.ravel())
        gpu.upload(b, y.ravel())
        gpu.upload(bt, y.T.copy().ravel())
        return ref, s, sha256(ref.tobytes()).hexdigest()

    def launch(p):
        gpu.launch(
            kernels[p.name],
            p.grid(m, n),
            [a, b if p.layout == "row" else bt, c, Int(m), Int(n), Int(k)],
            p.block,
        )

    def checked_errors(names, ref, scale):
        maxima = {}
        for name in names:
            p = catalog[name]
            gpu.poison(c, m * n)
            launch(p)
            maxima[name] = exact_error(gpu.download(c, m * n, "f"), ref, scale)
            bound = bound_for(p, k, domain)
            if bound is None or Fraction(maxima[name], 1 << scale) > bound:
                raise AssertionError(f"certified bound violated: {mnk}, {profile}, {name}")
        return maxima

    ref, scale, digest = upload(seed)
    names = list(catalog)
    errors = checked_errors(names, ref, scale)

    def group(p):
        for _ in range(REPLAYS):
            launch(p)

    graphs = {p.name: gpu.capture(partial(group, p)) for p in catalog.values()}

    def timed(name):
        return max(1, round(gpu.time_microseconds(graphs[name]) * 1000 / REPLAYS))

    raw = {name: [] for name in names}
    for _ in range(TUNE):
        rng.shuffle(names)
        for name in names:
            raw[name].append(timed(name))
    cells = []
    for layout in LAYOUTS:
        for budget in BUDGETS:
            key = layout, str(budget)
            pair = (
                frozen[key]
                if frozen is not None
                else finalists(raw, catalog.values(), k, domain, layout, budget)
            )
            cells.append({"layout": layout, "budget": str(budget), "ordinary": pair[0], "seven": pair[1]})
    ref, s2, d2 = upload(seed + 1)
    finalists_names = sorted({c[f] for c in cells for f in ("ordinary", "seven") if c[f]})
    errors2 = checked_errors(finalists_names, ref, s2)
    pair_ids = sorted({(x["ordinary"], x["seven"]) for x in cells if x["ordinary"] and x["seven"]})
    pairs = []
    for first, second in pair_ids:
        order = [0, 1] * (PAIRS // 2) + [rng.randrange(2)]
        rng.shuffle(order)
        pairs.append(
            {"ordinary": first, "seven": second, "seven_first": "".join(map(str, order)), "ns": []}
        )
    for i in range(PAIRS):
        sequence = list(pairs)
        rng.shuffle(sequence)
        for rec in sequence:
            left, right = rec["ordinary"], rec["seven"]
            if rec["seven_first"][i] == "1":
                t1, t0 = timed(right), timed(left)
            else:
                t0, t1 = timed(left), timed(right)
            rec["ns"].append([t0, t1])
    for rec in pairs:
        rec.update(paired_decision(rec["ns"], TESTS))
    return {
        "mnk": mnk,
        "profile": profile,
        "seed": seed,
        "scale": scale,
        "reference": digest,
        "error_num": errors,
        "tune_ns": raw,
        "holdout_reference": d2,
        "holdout_error_num": errors2,
        "cells": cells,
        "pairs": pairs,
    }


def measure(cache, seed, base_path=None):
    candidates = plans()
    catalog = {p.name: p for p in candidates}
    rng = random.Random(seed)
    fixed = {}
    data = {
        "schema": 1,
        "utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "tune": TUNE,
        "pairs": PAIRS,
        "launches_per_graph": REPLAYS,
        "family_tests": TESTS,
        "flags": FLOAT_FLAGS,
        "telemetry_start": telemetry(),
        "modules": [],
        "cases": [],
    }
    if base_path:
        blob = base_path.read_bytes()
        old = json.loads(blob)
        if old["seed"] == seed:
            raise ValueError("use a fresh seed")
        data["confirmation_of"] = sha256(blob).hexdigest()
        fixed = {
            (tuple(r["mnk"]), r["profile"]): {
                (c["layout"], c["budget"]): [c["ordinary"], c["seven"]] for c in r["cells"]
            }
            for r in old["cases"]
        }
        contracts = {(layout, str(budget)) for layout in LAYOUTS for budget in BUDGETS}
        if set(fixed) != {(shape, d) for shape in SHAPES for d in DOMAINS} or any(
            set(cells) != contracts for cells in fixed.values()
        ):
            raise ValueError("confirmation requires a first run covering every contract")
    with ExitStack() as stack:
        gpu = GPU(stack, 0)
        compiler = Nvrtc()
        data.update(device=gpu.name, arch=gpu.arch, driver_api=gpu.driver_version, nvrtc=compiler.version)
        kernels = {}
        for group, path, info in module_images(candidates, cache, compiler, gpu.arch, floating=True):
            kernels.update(gpu.load(path, [p.name for p in group]))
            data["modules"].append(info)
        data["resources"] = {p.name: _attributes(gpu, kernels[p.name], p.block) for p in candidates}
        if base_path and any(
            old[key] != data[key]
            for key in ("device", "arch", "driver_api", "nvrtc", "modules", "resources")
        ):
            raise ValueError("device, toolchain or candidates changed since calibration")
        order = [(shape, d) for shape in SHAPES for d in DOMAINS]
        if base_path:
            order.reverse()
        for i, (shape, profile) in enumerate(order):
            print(shape, profile, flush=True)
            with ExitStack() as scope:
                gpu.resources = scope
                row = _measure(
                    gpu,
                    kernels,
                    catalog,
                    shape,
                    profile,
                    seed + 2 * i,
                    rng,
                    fixed[(shape, profile)] if base_path else None,
                )
                data["cases"].append(row)
            gpu.resources = stack
        data["telemetry_end"] = telemetry()
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--confirm", type=Path)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    if args.confirm and args.confirm.resolve() == args.out.resolve():
        ap.error("the confirmation output must differ from the first record")
    with TemporaryDirectory() as tmp:
        cache = args.cache or Path(tmp)
        cache.mkdir(parents=True, exist_ok=True)
        data = measure(
            cache, args.seed if args.seed is not None else SEEDS[int(bool(args.confirm))], args.confirm
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as scratch:
        output = Path(scratch) / "record.json"
        output.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
        output.replace(args.out)


if __name__ == "__main__":
    main()
