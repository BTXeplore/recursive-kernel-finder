"""Deterministic checks for productive calibration, including strict ties."""
import unittest

from .productive import run


def replay(samples, *, policy="G", guard_ns=20, margin_ns=4, window=2, overhead=3):
    # Idle time between blocks and the policy update have separate prices.
    ticks, start, seen = [], 0, []
    for duration in samples:
        ticks.extend([start, start + duration, start + duration + overhead])
        start += duration + overhead + 7

    def callback(name):
        def work(i):
            seen.append((i, name))
            return i * i
        return work

    report = run(iter(range(len(samples))), callback("default"), callback("challenger"),
                 policy=policy, window=window, guard_ns=guard_ns, margin_ns=margin_ns,
                 clock=iter(ticks).__next__)
    return report, seen


class ProductiveTests(unittest.TestCase):
    def test_guard_ties_and_rejected_trial(self):
        for cost in (19, 20):
            report, seen = replay([1, cost - 1, 1, 1, 1, 1])
            self.assertIs(report["explore"], False)
            self.assertEqual(report["selected"], "default")
            self.assertEqual(report["second_ns"], 2)
            self.assertEqual(seen, list(enumerate(["default"] * 6)))

    def test_strict_margin_for_both_policies(self):
        for policy in ("G", "D"):
            for saving in (3, 4, 5):
                first = 21 if policy == "G" else 20
                samples = [2, first - 2, first - saving - 3, 3, 100, 1]
                report, seen = replay(samples, policy=policy)
                winner = "challenger" if saving > 4 else "default"
                actions = ["default"] * 2 + ["challenger"] * 2 + [winner] * 2
                self.assertIs(report["explore"], True)
                self.assertEqual(report["selected"], winner)
                self.assertEqual(seen, list(enumerate(actions)))
                self.assertEqual(report["results"], [i * i for i in range(6)])
                self.assertEqual(report["total_ns"], sum(samples) + 18)
                self.assertEqual(report["ledger"], [
                    dict(index=i, action=actions[i], sample_ns=t, billed_ns=t+3)
                    for i, t in enumerate(samples)])

    def test_no_padding_for_partial_input(self):
        for length in range(5):
            report, seen = replay([15, 15, 2, 2][:length])
            self.assertEqual(len(seen), length)
            self.assertIs(report["explore"], None if length < 2 else True)
            self.assertEqual(report["selected"], None if length < 4 else "challenger")

    def test_large_integer_and_custom_window(self):
        n = 10**25
        report, seen = replay([n + 1, n, 3], guard_ns=n, margin_ns=0, window=1)
        self.assertEqual(report["selected"], "challenger")
        self.assertEqual(seen[-1], (2, "challenger"))
        report, _ = replay([0, 0, 0], policy="D", guard_ns=None, margin_ns=0, window=1)
        self.assertIs(report["explore"], True)
        self.assertEqual(report["selected"], "default")

    def test_failing_work_is_never_retried(self):
        calls = []

        def fail(i):
            calls.append(i)
            raise RuntimeError("failed")

        with self.assertRaisesRegex(RuntimeError, "failed"):
            run([0, 1, 2], calls.append, fail, policy="D", window=1)
        self.assertEqual(calls, [0, 1])

    def test_validation(self):
        for options in ({}, {"policy": "other"}, {"guard_ns": True}, {"guard_ns": -1},
                        {"policy": "D", "window": 0}, {"policy": "D", "window": True},
                        {"policy": "D", "margin_ns": -1}, {"policy": "D", "margin_ns": False}):
            with self.assertRaises(ValueError):
                run([], int, int, **options)
        with self.assertRaises(TypeError):
            run([], int, None, policy="D")
        for times in ([True], [2, 1], [0, 2, 1], [0, 1, 2, 1]):
            with self.assertRaises(ValueError):
                run([1, 2], int, int, policy="D", clock=iter(times).__next__)
