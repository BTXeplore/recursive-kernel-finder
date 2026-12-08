"""Replay exact references, feasibility and held-out timings for the FP32 seven-axis experiment."""

import argparse
import json
import re
import subprocess
from collections import Counter
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import product
from math import comb
from pathlib import Path
from statistics import median

from .fp32_benchmark import (
    FILES,
    LAYOUTS,
    PAIRS,
    REPLAYS,
    SHAPES,
    TESTS,
    TUNE,
    finalists,
)
from .fp32_error import BUDGETS, DOMAINS, bound_for
from .gemm_candidates import FORMULAS, SCHEDULES, TILES, plans
from .gemm_cuda import FLOAT_FLAGS, Nvrtc, kernel_source, module_images


def _bound_key(p, k, d):
    schemes = list(product(FORMULAS, SCHEDULES))
    kp = TILES[p.tile][-1]
    n = (k + 2 * kp - 1) // (2 * kp) * kp
    return (
        schemes.index((p.formula, p.schedule)),
        int(p.fusion == "late"),
        int(p.bits == 64),
        n,
        d.a_cap,
        d.a_scale,
        d.b_cap,
        d.b_scale,
    )


def certificate_lines():
    """Rows for independent execution of the Lean specification, including padding for each tile."""
    rows = set()
    for (_, _, k), d, p in product(SHAPES, DOMAINS.values(), plans()):
        cap = bound_for(p, k, d)
        result = "overflow"
        if cap is not None:
            scaled = cap * (1 << (d.a_scale + d.b_scale))
            if scaled.denominator != 1:
                raise ValueError("bound is off the declared product grid")
            result = str(scaled.numerator)
        rows.add((*_bound_key(p, k, d), result))
    return [" ".join(map(str, row)) for row in sorted(rows)]


def policy_lines(base, bounds):
    """Bind every calibrated time/name/physical-register count to its independently replayed bound."""
    indices = {tuple(map(int, row.split()[:-1])): i for i, row in enumerate(bounds)}
    candidates = sorted(plans(), key=lambda p: p.name)
    rank = {p.name: i for i, p in enumerate(candidates)}
    radix = len(candidates)
    resources = base["resources"]
    registers = max(r["regs"] for r in resources.values())
    rows = []
    for case in base["cases"]:
        d = DOMAINS[case["profile"]]
        units = 1 << (d.a_scale + d.b_scale)
        ticks = {n: int(median(raw)) for n, raw in case["tune_ns"].items()}
        for cell in case["cells"]:
            for family in ("ordinary", "seven"):
                chosen = cell[family]
                score = "none" if chosen is None else str(radix * ticks[chosen] + rank[chosen])
                budget = int(Fraction(cell["budget"]) * units)
                header = f"{budget} {registers} {radix} {score}"
                entries = []
                for p in candidates:
                    if p.layout == cell["layout"] and ((p.formula == "ordinary") == (family == "ordinary")):
                        index = indices[_bound_key(p, case["mnk"][2], d)]
                        entries.append(
                            f"{index},{resources[p.name]['regs']},{ticks[p.name]},{rank[p.name]}"
                        )
                rows.append(" ".join([header, *entries]))
    return rows


def _require(condition, label):
    if not condition:
        raise ValueError(label)


def _reference(shape, profile, seed):
    """Evaluate each output row with elementwise integer multiplication and reduction."""
    import numpy as np

    m, n, k = shape
    cap = 16 if profile == "grid" else 2**18
    _require(k * cap**2 < 2**52, "reference range")
    gen = np.random.default_rng(seed)
    a = gen.integers(-cap, cap + 1, (m, k), dtype=np.int64)
    b = gen.integers(-cap, cap + 1, (k, n), dtype=np.int64)
    digest = sha256()
    for row in a:
        digest.update((row[:, None] * b).sum(axis=0).astype("<i8", copy=False).tobytes())
    return digest.hexdigest()


def _cases(session):
    return {(tuple(r["mnk"]), r["profile"]): r for r in session["cases"]}


def _pair_map(case):
    return {(r["ordinary"], r["seven"]): r for r in case["pairs"]}


def _validate_case(case, frozen, catalog, check_references):
    shape, profile = tuple(case["mnk"]), case["profile"]
    k = shape[2]
    tune = case["tune_ns"]
    _require(set(catalog) == set(tune) == set(case["error_num"]), "calibration coverage")
    _require(
        all(len(t) == TUNE and all(type(ns) is int and ns > 0 for ns in t) for t in tune.values()),
        "invalid calibration timing",
    )
    den = 1 << {"grid": 8, "unit": 36, "wide": 28}[profile]
    _require(1 << case["scale"] == den, "reference units")
    if check_references:
        for offset, field in enumerate(("reference", "holdout_reference")):
            _require(_reference(shape, profile, case["seed"] + offset) == case[field], "reference digest")
    caps = {name: bound_for(p, k, DOMAINS[profile]) for name, p in catalog.items()}
    for field in ("error_num", "holdout_error_num"):
        for name, num in case[field].items():
            _require(
                name in caps
                and caps[name] is not None
                and type(num) is int
                and 0 <= Fraction(num, den) <= caps[name],
                "hardware error exceeds certificate",
            )
    cells = {(c["layout"], c["budget"]): (c["ordinary"], c["seven"]) for c in case["cells"]}
    contracts = set(product(LAYOUTS, map(str, BUDGETS)))
    _require(len(case["cells"]) == len(cells) and cells.keys() == contracts, "contract coverage")
    if frozen is not None:
        _require(cells == frozen, "confirmation contestants differ")
    else:
        # Use a global sorted traversal, independently of the benchmark's family-wise reduction.
        ranked = sorted(tune, key=lambda name: (median(tune[name]), name))
        for (layout, budget), got in cells.items():
            eligible = [
                n
                for n in ranked
                if catalog[n].layout == layout and caps[n] is not None and caps[n] <= Fraction(budget)
            ]
            expected = tuple(
                next((n for n in eligible if (catalog[n].formula == "ordinary") == is_ord), None)
                for is_ord in (True, False)
            )
            _require(got == expected, "calibration winner differs")
    _require(
        set(case["holdout_error_num"]) == {n for pair in cells.values() for n in pair if n},
        "held-out output coverage",
    )
    measured = _pair_map(case)
    _require(
        len(case["pairs"]) == len(measured) and set(measured) == {p for p in cells.values() if all(p)},
        "paired timing coverage",
    )
    for rec in measured.values():
        samples, order = rec["ns"], rec["seven_first"]
        _require(
            len(order) == len(samples) == PAIRS
            and set(order) == {"0", "1"}
            and abs(order.count("0") - order.count("1")) == 1,
            "unbalanced paired trial",
        )
        _require(
            all(len(t) == 2 and all(type(v) is int and v > 0 for v in t) for t in samples),
            "invalid paired timing",
        )
        ratios = sorted(Fraction(a, b) for a, b in samples)
        wins = sum(r > Fraction(21, 20) for r in ratios)
        numerator = sum(comb(PAIRS, i) for i in range(wins, PAIRS + 1))
        passed = Fraction(numerator, 2**PAIRS) <= Fraction(1, 20 * TESTS)
        _require(
            (wins, numerator, passed, round(float(ratios[PAIRS // 2]), 6))
            == (rec["above_margin"], rec["tail_numerator"], rec["switch"], rec["median_ratio"]),
            "paired decision differs",
        )
    return cells


def verify(base, repeat, first_bytes, *, check_references=True):
    _require(
        json.loads(first_bytes) == base
        and repeat.get("confirmation_of") == sha256(first_bytes).hexdigest(),
        "confirmation file identity",
    )
    catalog = {p.name: p for p in plans()}
    groups = {}
    for p in catalog.values():
        groups.setdefault(f"{p.bits}-{p.tile}-{p.comm}", []).append(kernel_source(p, floating=True))
    sources = {g: sha256("".join(text).encode()).hexdigest() for g, text in groups.items()}
    expected = list(product(SHAPES, DOMAINS))
    frozen = {}
    seeds = set()
    counts = Counter()
    _require(
        base["resources"] == repeat["resources"] and base["modules"] == repeat["modules"],
        "compiled resources or binaries changed",
    )
    for ix, session in enumerate((base, repeat)):
        _require(
            (session["device"], session["arch"]) == ("NVIDIA GeForce RTX 4060 Laptop GPU", "sm_89")
            and session["nvrtc"] == base["nvrtc"]
            and session["driver_api"] == base["driver_api"],
            "device or toolchain",
        )
        _require(
            (
                session["schema"],
                session["tune"],
                session["pairs"],
                session["launches_per_graph"],
                session["family_tests"],
                tuple(session["flags"]),
            )
            == (1, TUNE, PAIRS, REPLAYS, TESTS, FLOAT_FLAGS),
            "protocol",
        )
        modules = session["modules"]
        _require(
            len(modules) == len(sources)
            and {m["group"]: m["source"] for m in modules} == sources
            and all(len(bytes.fromhex(m["cubin"])) == 32 for m in modules),
            "source or image identity",
        )
        resources = session["resources"]
        _require(
            resources.keys() == catalog.keys()
            and all(
                r["regs"] > 0 and r["active_blocks"] >= 1 and min(r["local_bytes"], r["shared_bytes"]) >= 0
                for r in resources.values()
            ),
            "resource coverage",
        )
        order = expected if ix == 0 else expected[::-1]
        _require([(tuple(c["mnk"]), c["profile"]) for c in session["cases"]] == order, "shape run order")
        for j, (key, case) in enumerate(zip(order, session["cases"])):
            s = case["seed"]
            _require(
                s == session["seed"] + 2 * j and s not in seeds and s + 1 not in seeds, "reused input seed"
            )
            seeds.update((s, s + 1))
            cells = _validate_case(case, frozen.get(key), catalog, check_references)
            if ix == 0:
                frozen[key] = cells
            else:
                primary_pairs = _pair_map(_cases(base)[key])
                paired = _pair_map(case)
                for pair in cells.values():
                    if all(pair):
                        counts["both"] += 1
                        counts["switch"] += int(primary_pairs[pair]["switch"] and paired[pair]["switch"])
                    else:
                        counts["ordinary_only" if pair[0] else "seven_only" if pair[1] else "neither"] += 1
    return {key: counts[key] for key in ("both", "ordinary_only", "seven_only", "neither", "switch")}


@cache
def measured():
    first = FILES[0].read_bytes()
    base, repeat = json.loads(first), json.loads(FILES[1].read_bytes())
    verify(base, repeat, first, check_references=False)
    return base, repeat


def dispatch(base, repeat, mnk, profile, layout, budget, *, max_registers=None):
    """Minimize each family's calibration median among geometrically and numerically legal plans."""
    budget = Fraction(budget)
    if (
        budget < 0
        or profile not in DOMAINS
        or layout not in LAYOUTS
        or (max_registers is not None and max_registers < 0)
    ):
        raise ValueError("invalid FP32 contract")
    key = tuple(mnk), profile
    if key not in _cases(base):
        return {"kernel": None, "reason": "unmeasured_shape"}
    case, other = _cases(base)[key], _cases(repeat)[key]
    candidates = plans()
    pair = tuple(
        finalists(
            case["tune_ns"],
            candidates,
            key[0][2],
            DOMAINS[profile],
            layout,
            budget,
            base["resources"],
            max_registers,
        )
    )
    ordinary, seven = pair
    chosen = ordinary or seven
    reason = "ordinary_only" if ordinary else "seven_only" if seven else "uncertified"
    if ordinary and seven:
        checked = [_pair_map(r).get(pair) for r in (case, other)]
        if all(r and r["switch"] for r in checked):
            chosen, reason = seven, "replicated_gain"
        else:
            reason = "ordinary_retained" if all(checked) else "unmeasured_pair"
    answer = {
        "kernel": chosen,
        "reason": reason,
        "ordinary": ordinary,
        "seven": seven,
        "budget": str(budget),
    }
    if chosen:
        p = next(p for p in candidates if p.name == chosen)
        answer.update(
            bits=p.bits,
            tile=p.tile,
            bound=str(bound_for(p, key[0][2], DOMAINS[profile])),
            regs=base["resources"][chosen]["regs"],
        )
    return answer


def inspect_binaries(base, cache_dir, disassembler):
    """Check the FP opcode families in every measured SM89 image, including the double-to-float store."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    sections = re.compile(r"^\s*\.section\s+\.text\.(\w+),")
    opcodes = re.compile(r"/\*[0-9a-fA-F]+\*/\s*(?:@!?[A-Z0-9]+\s+)?([A-Z][A-Z0-9.]*)\s+")
    totals = Counter()
    for group, path, identity in module_images(plans(), cache_dir, Nvrtc(), base["arch"], floating=True):
        _require(identity in base["modules"], "binary identity before disassembly")
        asm = subprocess.check_output([disassembler, "-c", str(path)], encoding="utf-8")
        per_kernel = {}
        name = None
        for line in asm.splitlines():
            if match := sections.search(line):
                name = match[1]
                per_kernel[name] = Counter()
            elif name and (match := opcodes.search(line)):
                op = match[1]
                if op.startswith(("F", "D", "H")) or "MMA" in op:
                    per_kernel[name][op] += 1
        _require(set(per_kernel) == {p.name for p in group}, "disassembled kernel inventory")
        for p in group:
            # This conversion belongs to the compiler-generated integer block-index division.
            # Matrix loads, arithmetic and output conversions have no FTZ or directed-round flags.
            address_conversion = "F2I.FTZ.U32.TRUNC.NTZ"
            data_ops = {"FADD", "FMUL"} if p.bits == 32 else {"DADD", "DMUL", "F2F.F64.F32", "F2F.F32.F64"}
            counts = per_kernel[p.name]
            _require(
                set(counts) == data_ops | {address_conversion} and counts[address_conversion] == 1,
                f"unexpected FP instructions in {p.name}",
            )
            totals.update(counts)
    return dict(sorted(totals.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--first", type=Path, default=FILES[0], help="first calibration and hold-out record")
    ap.add_argument(
        "--confirm", type=Path, default=FILES[1], help="independent confirmation of the first record"
    )
    ap.add_argument("--mnk", type=int, nargs=3)
    ap.add_argument("--profile", choices=DOMAINS, default="unit")
    ap.add_argument("--layout", choices=LAYOUTS, default="row")
    ap.add_argument("--budget", type=Fraction, default=Fraction(1, 256))
    ap.add_argument("--max-registers", type=int)
    ap.add_argument("--nvdisasm", help="also verify the floating-point instructions in all measured cubins")
    ap.add_argument("--cache", type=Path, help="CUDA image cache for disassembly")
    args = ap.parse_args()
    if bool(args.nvdisasm) != bool(args.cache):
        ap.error("supply both --nvdisasm and --cache for a binary replay")
    first = args.first.read_bytes()
    base, repeat = json.loads(first), json.loads(args.confirm.read_bytes())
    print(json.dumps(verify(base, repeat, first)))
    if args.nvdisasm:
        print(json.dumps(inspect_binaries(base, args.cache, args.nvdisasm)))
    if args.mnk:
        print(
            json.dumps(
                dispatch(
                    base,
                    repeat,
                    args.mnk,
                    args.profile,
                    args.layout,
                    args.budget,
                    max_registers=args.max_registers,
                )
            )
        )


if __name__ == "__main__":
    main()
