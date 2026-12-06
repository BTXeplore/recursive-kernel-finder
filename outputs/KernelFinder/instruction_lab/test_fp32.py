import json
import math
import os
import random
import struct
import unittest
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .fp32_benchmark import FILES
from .fp32_error import DOMAINS, Domain, bound_for, check_inputs, round_integer, spacing
from .fp32_evidence import dispatch, measured, verify
from .fp32_probes import RECORD, WITNESSES, collect, numerical_oracle
from .gemm_candidates import Plan, plans


class Numerics(unittest.TestCase):
    def test_ties_underflow_and_overflow(self):
        for sign in (-1, 1):
            self.assertEqual(round_integer(sign * ((1 << 24) + 1), 32, 0), sign * (1 << 24))
            self.assertEqual(round_integer(sign * ((1 << 24) + 3), 32, 0), sign * ((1 << 24) + 4))
            self.assertEqual(round_integer(sign, 32, 150), 0)
            self.assertEqual(round_integer(sign * 3, 32, 150), sign * 4)
            self.assertEqual(round_integer(sign * ((1 << 24) - 1), 32, 150), sign * (1 << 24))
            self.assertEqual(round_integer(sign * 3, 64, 1075), sign * 4)
        for bits, p, shift in ((32, 24, 104), (64, 53, 971)):
            largest = ((1 << p) - 1) << shift
            self.assertEqual(round_integer(largest, bits, 0), largest)
            with self.assertRaises(OverflowError):
                round_integer(largest + (1 << (shift - 1)), bits, 0)

    def test_random_rounding_against_host_formats(self):
        rng = random.Random(406041)
        for bits, scales in ((32, (0, 23, 100, 149, 150, 160)), (64, (0, 52, 1020, 1074, 1075, 1080))):
            for scale in scales:
                for _ in range(70):
                    # Binary32 oracle inputs have <=50 significant bits, hence exact in host double.
                    # Fraction -> Python float is a single correctly rounded conversion for binary64.
                    n = rng.randrange(-(1 << (50 if bits == 32 else 70)), 1 << (50 if bits == 32 else 70))
                    real = Fraction(n, 1 << scale)
                    host = float(real)
                    if bits == 32:
                        host = struct.unpack("<f", struct.pack("<f", host))[0]
                    got = round_integer(n, bits, scale)
                    self.assertEqual(Fraction(got, 1 << scale), Fraction(host))
                    self.assertLessEqual(abs(n - got), spacing(bits, scale, abs(n)) // 2)

    def test_stored_domain(self):
        f = np.float32
        tiny = np.nextafter(f(0), f(1))
        data = np.array([0, -0.0, 1, -1, 0.0625, -0.5], dtype=f)[::2]

        def accepts(array, domain):
            return check_inputs(array, domain.a_cap, domain.a_scale)

        self.assertTrue(accepts(data, DOMAINS["grid"]))
        for x in (tiny, -tiny, f(0.1)):
            self.assertTrue(accepts(np.array([x], dtype=f), DOMAINS["unit"]))
            self.assertFalse(accepts(np.array([x], dtype=f), DOMAINS["grid"]))
        for x in (math.inf, -math.inf, math.nan, np.nextafter(f(1), f(2))):
            self.assertFalse(accepts(np.array([x], dtype=f), DOMAINS["unit"]))
        self.assertFalse(accepts(np.array([1.0], dtype=np.float64), DOMAINS["unit"]))

    def test_range_grid_and_padding(self):
        p = Plan("ordinary", "early", 32, "c", "level", "row", "shared")
        self.assertEqual(bound_for(p, 256, DOMAINS["grid"]), 0)
        self.assertLess(bound_for(p, 256, DOMAINS["unit"]), Fraction(1, 256))
        self.assertGreater(bound_for(p, 256, DOMAINS["wide"]), Fraction(1, 256))
        self.assertEqual(bound_for(p, 193, DOMAINS["unit"]), bound_for(p, 208, DOMAINS["unit"]))
        self.assertIsNone(bound_for(p, 2, Domain((1 << 128) - 1, 0, (1 << 128) - 1, 0)))
        with self.assertRaises(ValueError):
            bound_for(p, 0, DOMAINS["grid"])

    def test_hardware_witnesses_against_cpu(self):
        catalog = {p.name: p for p in plans()}
        record = json.loads(RECORD.read_bytes())
        for key, row in record["examples"].items():
            a, b = WITNESSES[key]
            expected_names = {
                p.name
                for p in catalog.values()
                if p.tile == "a" and p.comm == "direct" and p.layout == "row" and p.schedule == "level"
            }
            self.assertEqual(row["outputs_binary32"].keys(), expected_names)
            for name, words in row["outputs_binary32"].items():
                got = np.array([int(x, 16) for x in words], dtype=np.uint32).view(np.float32)
                np.testing.assert_equal(got, numerical_oracle(catalog[name], a, b))
        original = record["examples"]["unit_cancellation"]["outputs_binary32"]
        self.assertEqual(original["gemm_ordinary_early_32_a_level_row_direct"][2], "33800000")
        self.assertEqual(original["gemm_seven_cse_early_32_a_level_row_direct"][2], "00000000")
        self.assertEqual(original["gemm_seven_cse_early_64_a_level_row_direct"][2], "33800000")
        self.assertTrue(
            all(v[0] == "3f800000" for v in record["examples"]["final_store"]["outputs_binary32"].values())
        )


class Policy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.repeat = measured()

    def test_verifier_and_tampering(self):
        first = FILES[0].read_bytes()
        self.assertEqual(
            verify(self.base, self.repeat, first),
            {"both": 124, "ordinary_only": 14, "seven_only": 0, "neither": 42, "switch": 0},
        )
        altered = deepcopy(self.repeat)
        r = altered["cases"][0]
        r["pairs"][0]["switch"] = True
        with self.assertRaisesRegex(ValueError, "paired decision"):
            verify(self.base, altered, first, check_references=False)
        altered = deepcopy(self.repeat)
        r = altered["cases"][0]
        name = next(iter(r["error_num"]))
        r["error_num"][name] = 10**200
        with self.assertRaisesRegex(ValueError, "exceeds certificate"):
            verify(self.base, altered, first, check_references=False)
        altered = deepcopy(self.repeat)
        altered["cases"][0]["cells"][0]["seven"] = "changed"
        with self.assertRaisesRegex(ValueError, "contestants differ"):
            verify(self.base, altered, first, check_references=False)

    def test_policy_is_contract_specific(self):
        def choose(profile, budget, **kwargs):
            return dispatch(self.base, self.repeat, (256, 256, 256), profile, "row", budget, **kwargs)

        self.assertEqual(choose("grid", 0)["bound"], "0")
        self.assertEqual(choose("unit", 0)["reason"], "uncertified")
        self.assertEqual(choose("unit", "1/16384")["bits"], 64)
        self.assertEqual(choose("unit", "1/256")["bits"], 32)
        self.assertEqual(choose("wide", "1/256")["reason"], "uncertified")
        self.assertEqual(choose("grid", 0, max_registers=1)["kernel"], None)
        self.assertEqual(
            dispatch(self.base, self.repeat, (3, 5, 7), "unit", "bt", 1)["reason"], "unmeasured_shape"
        )
        with self.assertRaises(ValueError):
            choose("unit", -1)

    @unittest.skipUnless(os.environ.get("RKF_GEMM_GPU_TEST"), "opt-in RTX 4060 Laptop CUDA replay")
    def test_public_launch_and_new_witnesses(self):
        from .driver import GPU
        from .seven_axis import execute_fp32_gemm

        with TemporaryDirectory() as temp, ExitStack() as stack:
            cache = Path(os.environ.get("RKF_GEMM_CACHE", temp))
            gpu = GPU(stack, 0)
            a = np.eye(256, dtype=np.float32)
            b = np.roll(a, 1, axis=0)
            for budget, layout, contract, bits in (("1/16384", "row", "unit", 64), ("0", "bt", "grid", 32)):
                name, out = execute_fp32_gemm(
                    gpu,
                    a,
                    b if layout == "row" else b.T,
                    profile=contract,
                    budget=budget,
                    cache=cache,
                    layout=layout,
                )
                np.testing.assert_equal(out, b)
                self.assertEqual(name["bits"], bits)
            with self.assertRaisesRegex(ValueError, "uncertified"):
                execute_fp32_gemm(gpu, a, b, profile="unit", budget=0, cache=cache)
            b[0, 0] = np.nextafter(np.float32(0), np.float32(1))
            with self.assertRaisesRegex(ValueError, "range or grid"):
                execute_fp32_gemm(gpu, a, b, profile="grid", budget=0, cache=cache)
            with self.assertRaisesRegex(ValueError, "unmeasured_shape"):
                execute_fp32_gemm(gpu, a[:1, :], b, profile="unit", budget=1, cache=cache)
            self.assertEqual(json.loads(json.dumps(collect(cache))), json.loads(RECORD.read_bytes()))
