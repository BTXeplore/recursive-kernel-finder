"""Independent algebra, executable examples, hardware replay and scope checks."""
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
import os
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from cerebellum import invoke
from ..consumer import guarded, modular, readout, xor_power
from ..consumer.synthesis import compile_bank
from ..consumer.check_guarded import verify as check_guarded
from .algebra import execute, lost_bit, plan, verify
from .bounds import power_bound, valuations
from .cuda import emit, schedules
from .policy import ARCHIVE, CASES, learn, recommend, replay, report

CONSUMER = ARCHIVE.parents[1]/"consumer"


def reference(rows, a, b, w):
    c = xor_power.schoolbook(a, b)
    return [sum(x*y for x, y in zip(c, r)) % (1 << w) for r in rows]


def flatten_rank(R):
    n = len(R[0])
    pivots = {}
    for i in range(n):
        v = [Fraction(row[i ^ j]) for row in R for j in range(n)]
        for j, b in sorted(pivots.items()):
            if v[j]:
                v = [x-v[j]*y for x, y in zip(v, b)]
        if any(v):
            j = next(k for k, x in enumerate(v) if x)
            pivots[j] = [x/v[j] for x in v]
    return len(pivots)


class SpectrumTests(unittest.TestCase):
    def test_signed_quotient_and_rank(self):
        rng = Random(2026)
        for n in (1, 2, 4, 8, 16):
            for signs in ((0,), (-1, 1), (-2, 0, 1, 4)):
                R = [[rng.choice(signs) for _ in range(n)] for _ in range(3)]
                p = plan(R)
                self.assertEqual(len(p.active), flatten_rank(R))
                periods = [k for k in range(n) if any(
                    all(row[i ^ k] == sign*row[i] for row in R for i in range(n)) for sign in (-1, 1))]
                self.assertEqual(list(p.kernel), periods)
                self.assertEqual(len(periods)*p.q, n)
                for bits in (1, 3, 16, 32, 64):
                    a, b = [[rng.randrange(-(1 << 65), 1 << 65) for _ in range(n)] for _ in range(2)]
                    self.assertEqual(execute(p, a, b, bits), reference(R, a, b, bits))
        p = plan([[1,-1,-1,1], [-2,2,2,-2]])
        self.assertEqual((p.q, p.phase, p.widths(32)), (1, 3, [32]))
        self.assertEqual(plan([[1,0,0,0], [1,1,1,1]]).q, 4)

    def test_all_small_readers(self):
        # Each XOR difference covers N ordered basis pairs.
        for r in product((-1, 0, 1), repeat=8):
            R = (r[:4], r[4:])
            p = plan(R)
            for k in range(4):
                b = [0]*4
                b[k] = 1
                self.assertEqual(execute(p, [1,0,0,0], b, 3), [row[k] % 8 for row in R])
            if max(p.shifts):
                failure = lost_bit(p)
                self.assertEqual((failure["expected"], failure["one_bit_short"]), (1 << 31, 0))

    def test_power_bounds(self):
        # Enumerate the actual additive image of the *uncompressed* flattening.
        # At each word width its two-torsion has size 2**number_of_visible_entries.
        def count(rows, bits):
            n, modulus = len(rows[0]), 1 << bits
            cols = [tuple(r[i ^ j] for i in range(n)) for r in rows for j in range(n)]
            image = {tuple(sum(a*b for a, b in zip(x, col)) % modulus for col in cols)
                     for x in product(range(modulus), repeat=n)}
            return sum(all(2*x % modulus == 0 for x in y) for y in image)

        for values in product((-1, 0, 1), repeat=4):
            rows = [values[:2], values[2:]]
            p = plan(rows)
            for bits in range(1, 4):
                res = power_bound(p, bits=bits)
                self.assertEqual(1 << res["lower"], count(rows, bits))
            square = [[x*y for x in a for y in b] for a in rows for b in rows]
            direct = power_bound(plan(square), bits=2)
            lifted = power_bound(p, power=2, bits=2)
            self.assertEqual(direct["lower"], lifted["lower"])
            self.assertEqual(1 << lifted["lower"], count(square, 2))
        for bits in (4, 5, 9, 32, 64):
            self.assertEqual(valuations([[1, 31], [31, 1]], bits), [0, 6] if bits > 6 else [0])
        for case in CASES.values():
            res = power_bound(plan(case), power=6)
            self.assertEqual((res["lower"], res["upper"], res["sufficient_guard_bits"]),
                             (8**6, 8**6, 18))
        for bad in (True, 0, 65, -1, 2.5):
            with self.assertRaises(ValueError):
                power_bound(plan([[1]]), bad)
        one = power_bound(plan([[1, 3]]), power=11)
        self.assertEqual((one["lower"], one["upper"]), (2047, 2047))
        more = power_bound(plan([[1, 3], [3, 1]]), power=11)
        self.assertEqual((more["lower"], more["upper"], more["exact"]), (2047, 2048, False))
        self.assertEqual(power_bound(plan([[4]]), power=16)["upper"], 0)

    def test_negative_cases(self):
        for bad in ([], [[1, 1, 1]], [[1, 0], [1]], [[1.0]], [[True]], [[128]]):
            with self.assertRaises(ValueError):
                plan(bad)
        with self.assertRaises(ValueError):
            invoke("rkf_spectral_plan", {"readers": [[1]], "domain": "fp32"})
        p = plan([[1, 0], [0, 1]])
        self.assertEqual(p.widths(32), [33, 33])
        with self.assertRaises(ValueError):
            verify(replace(p, shifts=(0, 0)))
        with self.assertRaises(ValueError):
            emit(replace(p, phase=1), schedules(p)[0])
        self.assertEqual(schedules(plan([[1]*64])), ())

    def test_guarded_classification(self):
        for mod in (2, 4):
            self.assertEqual(guarded.ring_atoms(mod), modular.reachable(mod)[0])
        _, _, table = compile_bank()
        rec = guarded.verify_table(table)
        self.assertEqual(rec, json.loads((CONSUMER/"evidence/guarded.json").read_bytes()))
        self.assertEqual(rec["histogram"], [1, 128, 4544, 1888])
        self.assertEqual(sum(x["count"] for x in rec["excluded"] if x["survives_mod8"]), 192)
        gpu = json.loads((CONSUMER/"evidence/guarded-sm89.json").read_bytes())
        self.assertEqual(gpu.pop("device")["bitwise_checked"], 592)
        self.assertEqual(check_guarded(), gpu)

    def test_preserve_strict_contract(self):
        spec = json.loads((ARCHIVE.parent/"pair.json").read_bytes())
        request = dict(recipe=spec, emit="cuda", domain="uint32")
        result = invoke("rkf_plan_readout", request)
        self.assertEqual(result["chosen"]["minimum"], 3)
        widened = result["guarded_alternative"]
        self.assertEqual((widened["products"], widened["numerator_bits"]), (2, 33))
        self.assertIn(">> 1", widened["source"])
        from cerebellum.agent import _table
        self.assertIsNone(readout.plan(spec, domain="Z", catalog=_table())["guarded_alternative"])
        record = readout.plan(spec, domain="uint32", catalog=_table())
        with TemporaryDirectory() as folder:
            target = Path(folder)/"out"
            readout.emit_plan(record, target)
            self.assertEqual((target/"guarded.cu").read_bytes(), widened["source"].encode())
            record["guarded_alternative"]["shift"] = 2
            with self.assertRaises(ValueError):
                readout.emit_plan(record, Path(folder)/"invalid")

    def test_archive_and_feedback(self):
        from .measure import fixture
        from .policy import digest
        for name in CASES:
            record = json.loads((ARCHIVE/(name+".json")).read_bytes())
            repeat = json.loads((ARCHIVE/(name+"-repeat.json")).read_bytes())
            result = replay(name)
            self.assertTrue(result["clears_late"])
            self.assertFalse(result["can_prune"] or result["can_dispatch"])
            self.assertEqual(len(result["repeat"]), 3)
            lock = learn(record["scope"], record["train"])
            self.assertEqual(lock, record["lock"])
            keys = list(record["scope"]["bank"])
            self.assertCountEqual(recommend(record["scope"], lock), keys)
            self.assertEqual(recommend(dict(record["scope"], dtype="float"), lock), keys)
            for invalid in (None, dict(lock, order=keys[:-1]), dict(lock, order=[None])):
                self.assertEqual(recommend(record["scope"], invalid), keys)
            for t in record["train"] + record["test"] + repeat["trials"]:
                a, b, expected = fixture(CASES[name], t["batch"], t["seed"])
                self.assertEqual(t["input_sha256"], [digest(x.tobytes()) for x in (a, b)])
                self.assertEqual(t["output_sha256"], digest(expected.tobytes()))
            record["test"][0]["order"][0].reverse()
            with self.assertRaises(ValueError):
                report(record)
            record["test"][0]["order"][0].reverse()
            record["train"][0]["us"][keys[0]][0] *= 2
            with self.assertRaises(ValueError):
                report(record)

    def test_setbacks_change_priority_without_exclusion(self):
        # Synthetic times. A wins twice but loses badly on a third shape.
        data = json.loads((ARCHIVE/"low.json").read_bytes())
        scope = data["scope"]
        keys = list(scope["bank"])
        a, b = [k for k in keys if k.startswith("early_")][:2]
        for i, row in enumerate(data["train"]):
            for k, values in row["us"].items():
                values[:] = [10 if k == a and i < 2 else 10.2 if k == b else 20]*len(values)
        decision = learn(scope, data["train"])
        self.assertEqual(decision["first"], b)
        self.assertEqual(decision["lost_on"][a], [data["train"][2]["batch"]])
        self.assertCountEqual(recommend(scope, decision), keys)

    def test_agent_scope(self):
        spec = dict(domain="uint32", readers=CASES["high"])
        result = invoke("rkf_spectral_plan", spec)
        self.assertEqual((result["rational_rank"], result["quotient"]), (8, 8))
        bound = invoke("rkf_spectral_plan", dict(spec, power=64))["tensor_power"]
        self.assertEqual(bound["lower"], str(8**64))
        self.assertTrue(bound["exact"])
        selected = result["hardware_feedback"]["historical_first"]
        detail = invoke("rkf_spectral_plan", dict(spec, schedule=selected))
        self.assertIn("uint4", detail["source"])
        self.assertTrue(detail["hardware_feedback"]["selected_on_training"])
        other = invoke("rkf_spectral_plan", dict(spec, schedule=result["schedules"][0]))
        self.assertFalse(other["hardware_feedback"]["selected_on_training"])
        new = invoke("rkf_spectral_plan", dict(spec, readers=CASES["high"][:-1]))
        self.assertEqual(new["hardware_feedback"]["status"], "unmeasured")
        with self.assertRaises(ValueError):
            invoke("rkf_spectral_plan", dict(spec, schedule="unknown"))
        mixed = plan(CASES["mixed"])
        self.assertTrue(all(s.pack == 1 for s in schedules(mixed)))

    @unittest.skipUnless(os.getenv("KERNELFINDER_TEST_CUDA") == "1", "opt-in SM89")
    def test_device_variants(self):
        import cupy as cp
        import numpy as np
        from .measure import fixture
        if cp.cuda.Device().compute_capability != "89":
            self.skipTest("SM89 required")
        cases = [*CASES.values(), [[0]], [[1,-1,-1,1]], [[2,-3,0,7],[1,1,1,-1],[0,0,0,0]],
                 [[1,2,0,0,1,2,0,0],[1,-1,1,-1,1,-1,1,-1]], [[3,1,1,-1]], [[2,0],[0,-2]],
                 [[1 if i == j else 0 for i in range(32)] for j in range(32)]]
        for readers in cases:
            p = plan(readers)
            a, b, expected = fixture(readers, 67, 8831)
            x, y = cp.asarray(a), cp.asarray(b)
            output = cp.empty_like(cp.asarray(expected))
            for s in schedules(p):
                fn = cp.RawKernel(emit(p, s), "run", options=("--std=c++17",))
                output.fill(0xdeadbeef)
                fn(((67*s.lanes(p)+s.block-1)//s.block,), (s.block,), (x,y,output,np.uint32(67)))
                np.testing.assert_array_equal(output.get(), expected, err_msg=s.key)
            np.testing.assert_array_equal(a, x.get())
            np.testing.assert_array_equal(b, y.get())
