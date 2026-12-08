import json
import os
import unittest
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from itertools import product
from pathlib import Path
from struct import pack, unpack
from tempfile import TemporaryDirectory

from .gemm_benchmark import paired_decision
from .gemm_candidates import FORMULAS, SCHEDULES, plans, select
from .gemm_evidence import FIRST, dispatch, read_pair, verify
from .gemm_program import allocate, allocation, compile_program, split_phases


def reference(values):
    a, b, c, d, e, f, g, h = values
    return (a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h)


def replay_slots(code, sinks, inputs, initial=(), clobber=False):
    slots, _ = allocate(code, sinks, initial)
    if clobber:
        slots = dict.fromkeys(slots, 0)
    bank = {slots[v]: inputs[v] for v in initial}

    def read(r):
        i = abs(r)
        value = bank[slots[i]] if i in slots else inputs[i]
        return value if r > 0 else -value

    for i, s in code:
        a, b = read(s.a), read(s.b)
        bank[slots[i]] = a * b if s.op == "mul" else a + b
    return tuple(read(v) for v in sinks)


class ProgramTests(unittest.TestCase):
    def test_exhaustive_signed_products(self):
        catalog = [compile_program(f, s) for f in FORMULAS for s in SCHEDULES]
        for values in product((-1, 0, 1), repeat=8):
            oracle = reference(values)
            for p in catalog:
                self.assertEqual(p.run(values), oracle)

    def test_peak_by_independent_interval_sweep(self):
        peaks = []
        for f in FORMULAS:
            for s in SCHEDULES:
                p = compile_program(f, s)
                pre, post = split_phases(p)
                for code, initial, outputs in (
                    (list(enumerate(p.steps, 9)), (), p.outputs),
                    (pre, (), p.products),
                    (post, p.products, p.outputs),
                ):
                    slots, bound = allocate(code, outputs, initial)
                    actual = []
                    for t in range(len(code) + 1):
                        defined = set(initial) | {i for i, _ in code[:t]}
                        wanted = {abs(r) for _, op in code[t:] for r in (op.a, op.b)} | set(
                            map(abs, outputs)
                        )
                        live = [slots[v] for v in defined & wanted]
                        self.assertEqual(len(set(live)), len(live))
                        self.assertTrue(all(0 <= r < bound for r in live))
                        actual.append(len(live))
                    self.assertEqual(max(actual), bound)
                peaks.append(allocation(p)[1])
        self.assertEqual(peaks, [8, 5, 9, 8, 9, 11])

    def test_late_signed_mixing_and_clobber(self):
        terms = [(2, -7, 11, 3, -2, 0, 1, 5), (-3, 6, 0, -4, 2, 1, -1, 5)]
        for f in FORMULAS:
            for s in SCHEDULES:
                p = compile_program(f, s)
                pre, post = split_phases(p)
                products = [replay_slots(pre, p.products, dict(enumerate(t, 1))) for t in terms]
                accumulated = dict(zip(p.products, map(sum, zip(*products))))
                self.assertEqual(
                    replay_slots(post, p.outputs, accumulated, p.products),
                    tuple(map(sum, zip(*(reference(t) for t in terms)))),
                )
                self.assertNotEqual(
                    replay_slots(
                        list(enumerate(p.steps, 9)), p.outputs, dict(enumerate(terms[0], 1)), clobber=True
                    ),
                    reference(terms[0]),
                )

    def test_losing_a_sign_and_float32_rounding(self):
        p = compile_program("seven_cse", "level")
        values = (2, -7, 11, 3, -2, 0, 1, 5)
        incorrect = replace(p, steps=tuple(replace(v, a=abs(v.a), b=abs(v.b)) for v in p.steps))
        self.assertNotEqual(incorrect.run(values), reference(values))

        # IEEE binary32, round after each primitive, including the addition at 2**24.
        def f32(v):
            return unpack("f", pack("f", v))[0]

        values = (0, 0, 1, 2**24, 1, 0, 0, 1)
        v = [0, *map(f32, values)]

        def read(r):
            return v[r] if r > 0 else -v[-r]

        for op in p.steps:
            a, b = read(op.a), read(op.b)
            v.append(f32(a * b if op.op == "mul" else a + b))
        replay = tuple(read(r) for r in p.outputs)
        self.assertEqual(replay, (0, 0, 0, 2**24))
        self.assertEqual(reference(values), (0, 0, 1, 2**24))
        observed = json.loads(FIRST.with_name("alphatensor-fp32-counterexample.json").read_bytes())
        self.assertEqual(tuple(observed["input_a"] + observed["input_b"]), values)
        self.assertEqual(tuple(observed["output"]["seven_cse"]), replay)
        self.assertEqual(tuple(observed["output"]["ordinary"]), reference(values))


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.repeat = read_pair()

    def test_recorded_contracts_and_changed_raw_sample(self):
        winners = verify(self.base, self.repeat, FIRST.read_bytes(), check_inputs=False)
        self.assertEqual(len(winners), 4)
        self.assertEqual({k[1::2] for k in winners}, {(32, "c")})
        corrupted = deepcopy(self.repeat)
        corrupted["shapes"][0]["holdout"][0]["samples_ns"][0] = [0, 0]
        with self.assertRaisesRegex(ValueError, "timing data"):
            verify(self.base, corrupted, FIRST.read_bytes(), check_inputs=False)

    def test_margin_multiplicity_and_resource_constraints(self):
        self.assertFalse(paired_decision([[105, 100]] * 25, 80)["switch"])
        self.assertTrue(paired_decision([[106, 100]] * 22 + [[100, 100]] * 3, 80)["switch"])
        self.assertFalse(paired_decision([[106, 100]] * 20 + [[100, 100]] * 5, 80)["switch"])
        pool = {
            p.formula: p
            for p in plans()
            if p.bits == 32
            and p.layout == "row"
            and p.comm == "shared"
            and p.schedule == "depth"
            and p.fusion == "early"
            and p.tile == "a"
        }
        times = {p.name: [t] for p, t in zip(pool.values(), (12, 10, 8))}
        resources = {
            p.name: {"regs": r, "active_blocks": b}
            for p, r, b in zip(pool.values(), (60, 65, 72), (8, 7, 6))
        }

        def pick(**limits):
            return select(times, resources, bits=32, layout="row", **limits)

        self.assertEqual(pick(max_slots=8), pool["seven_plain"].name)
        self.assertEqual(pick(max_registers=64), pool["ordinary"].name)
        self.assertIsNone(pick(min_blocks=9))
        self.assertIsNone(pick(max_slots=0))

    def test_free_tile_and_constrained_dispatch(self):
        args = self.base, self.repeat, (129, 257, 193), 32, "bt"
        self.assertEqual(dispatch(*args)["reason"], "ordinary_default")
        self.assertEqual(dispatch(*args, "c")["reason"], "replicated_switch")
        self.assertEqual(dispatch(*args, "c", max_registers=64)["reason"], "ordinary_default")
        self.assertEqual(dispatch(*args, max_registers=0)["reason"], "infeasible")
        self.assertIsNone(dispatch(self.base, self.repeat, (128, 256, 192), 32, "bt")["kernel"])

    @unittest.skipUnless(os.environ.get("RKF_GEMM_GPU_TEST"), "opt-in RTX 4060 Laptop CUDA replay")
    def test_device_float_counterexample(self):
        from .gemm_benchmark import float_counterexample

        with TemporaryDirectory() as tmp:
            result = float_counterexample(Path(tmp))
        expected = json.loads(FIRST.with_name("alphatensor-fp32-counterexample.json").read_bytes())
        self.assertEqual(result, expected)

    @unittest.skipUnless(os.environ.get("RKF_GEMM_GPU_TEST"), "opt-in RTX 4060 Laptop CUDA replay")
    def test_public_gpu_entry_point(self):
        import numpy as np

        from .driver import GPU
        from .seven_axis import prepare_modular_gemm

        m, n, k = (129, 257, 193)
        rng = np.random.default_rng(123)
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            cache = Path(os.environ.get("RKF_GEMM_CACHE", tmp))
            gpu = GPU(stack, 0)
            for w, l, tile, reason in (
                (32, "bt", "c", "replicated_switch"),
                (64, "row", None, "ordinary_default"),
            ):
                dtype = np.dtype(f"uint{w}")
                a = rng.integers(0, 17, (m, k), dtype=dtype)
                b = rng.integers(0, 21, (k, n), dtype=dtype)
                x, y, z = (gpu.allocate(i * j * dtype.itemsize) for i, j in ((m, k), (k, n), (m, n)))
                gpu.upload(x, a.ravel())
                gpu.upload(y, (b if l == "row" else b.T.copy()).ravel())
                decision, launch = prepare_modular_gemm(
                    gpu, (m, n, k), bits=w, layout=l, cache=cache, tile=tile
                )
                self.assertEqual(decision["reason"], reason)
                launch(x, y, z)
                result = np.asarray(gpu.download(z, m * n, "I" if w == 32 else "Q")).reshape(m, n)
                np.testing.assert_array_equal(a @ b, result)


if __name__ == "__main__":
    unittest.main()
