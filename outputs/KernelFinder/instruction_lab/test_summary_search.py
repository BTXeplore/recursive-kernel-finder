import itertools
import unittest
from dataclasses import replace

from . import layout_ablation as la
from .summary_search import (
    Domain,
    Prices,
    Reader,
    WireReplay,
    root_choices,
    run,
    synthesize,
)


class SummarySearchTests(unittest.TestCase):
    def test_prefixes_ties_duplicates_empty_and_epochs(self):
        d = Domain(
            (0, 3, 1, 2),
            (0, 0, 1, 1),
            (
                Reader(3, 2, "q", "v0"),
                Reader(5, 2, "q", "v0"),
                Reader(5, 2, "q", "v1"),
                Reader(8, 0, "q2", "v0"),
                Reader(0, 1, "q2", "v0"),
            ),
        )
        scores = {"q": [3, 2, 3, 1, 2, 3], "q2": [2, 2, 1, 3, 3, 0]}

        def value(rank, epoch, idx):
            return rank, epoch, idx

        ref = []
        for r in d.readers:
            vector = scores[r.score_key]
            ids = sorted(range(len(vector)), key=lambda i: (-vector[i], i))[: r.k]
            ref.append([(i, vector[i], value(r.rank, r.value_key, i)) for i in ids])
        for p in synthesize(d, Prices(3, 1)).values():
            w = WireReplay(d)
            self.assertEqual(run(d, p, scores, value, wire=w), ref)
            self.assertEqual(
                (w.wire, w.cross, w.messages),
                (p.cost.wire, p.cost.cross_island, p.cost.messages),
            )
        for flag in (
            "complete_disjoint_scores",
            "finite_total_order",
            "local_immutable_values",
        ):
            with self.assertRaises(ValueError):
                replace(d, **{flag: False})
        with self.assertRaises(ValueError):
            replace(d, full_scores_live=True)
        with self.assertRaises(ValueError):
            run(d, p, {**scores, "q": [float("nan")] * 6}, value)
        # The global max is index 2, missing from the union of the two local top-1s.
        partials = ((6, 0, 5), (0, 6, 5))
        self.assertEqual(max(range(3), key=lambda j: sum(x[j] for x in partials)), 2)
        self.assertEqual({max(range(3), key=x.__getitem__) for x in partials}, {0, 1})

    def test_interval_dynamic_program_against_all_trees_and_encodings(self):
        d = Domain((1, 5, 2, 3), (0, 0, 1, 1), (Reader(2, 0, "q", "v"),))
        k = 2
        for root, price, extra in itertools.product((0, 2), (0, 3), (0, 5)):
            ranks = tuple(range(root, 4)) + tuple(range(root))

            # Literal grammar enumerator. Don't merge states or call the planner's join or cost.
            def brute(rs):
                if len(rs) == 1:
                    n = d.rows[rs[0]]
                    yield (False, n, 0, 0, 0)
                    yield (True, min(k, n), 0, 0, n)
                    return
                for m in range(1, len(rs)):
                    for left, right in itertools.product(brute(rs[:m]), brute(rs[m:])):
                        lc, ln, lb, lf, ls = left
                        rc, rn, rb, rf, rr = right
                        ship = rn * (8 if rc else 4)
                        cost = (
                            lb + rb + ship,
                            lf + rf + ship * (d.islands[rs[0]] != d.islands[rs[m]]),
                        )
                        if not lc and not rc:
                            yield (False, ln + rn, *cost, ls + rr)
                        yield (True, min(k, ln + rn), *cost, ls + rr + ln + rn)

            real = min(
                b + extra * f + price * s for flag, _, b, f, s in brute(ranks) if flag
            )
            p = Prices(extra, price)
            self.assertEqual(
                p.key(root_choices(d, k, root, p)["recursive"].cost)[0], real
            )

    def test_all_bounds_at_every_partial_assignment_and_budget(self):
        n = la.Node
        ops = (
            n("hc_pre", (0, 1), (2, 3), (128, 8), True),
            n("hc_post", (2,), (4,), (32,), True),
            n("mlp", (3, 4), (5,), (16,), False),
            n("hc_post", (5, 2), (6,), (128,), True),
            n("return", (6, 3), (), (), False),
        )
        for machine in (la.Machine(13, 4, 28, 19, 15), la.Machine(8, 4, 2, 17, 80)):
            model = la.Model(ops, machine)
            opt, w = la.oracle(ops, machine)
            self.assertEqual(model.complete(w), opt)

            def check(i, state, bits, model=model):
                remainder = sum(n.movable for n in ops[i:])
                exact = min(
                    model.complete((*bits, *tail))
                    for tail in itertools.product((False, True), repeat=remainder)
                )
                for flags in la.ARMS.values():
                    self.assertLessEqual(la.lower(model, i, state, flags), exact)
                if i == len(ops):
                    return
                for local in (False, True) if ops[i].movable else (False,):
                    check(
                        i + 1,
                        model.step(i, state, local),
                        (*bits, local) if ops[i].movable else bits,
                    )

            check(0, la.initial(), ())
            for arm, budget in itertools.product(la.ARMS, (1, 3, 99)):
                a = la.bounded(model, arm, budget, True)
                self.assertLessEqual(a["lower"], opt)
                self.assertLessEqual(opt, a["best"])
                self.assertEqual(
                    a["assignments"],
                    a["pending_assignments"]
                    + a["proven_assignments"]
                    + a["completed_leaves"],
                )
                if not a["pending_assignments"]:
                    self.assertEqual(a["lower"], a["best"])
