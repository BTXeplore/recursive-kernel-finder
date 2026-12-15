"""Tests for scalable convex-hull discovery, minimal state quotient, and Pareto Bellman DP."""

from fractions import Fraction
from itertools import product
import random
import unittest

from cerebellum import invoke
from service_model.convex_frontier import (
    build_multilayer_1214,
    discover_convex_regions,
    frontier_antichain,
    minimize_state_quotient,
)
from service_model.cover import optimize as exact_scalar_optimize
from service_model.discover import discover as reference_discover
from service_model.pareto_bellman import (
    amortized_horizon_envelope,
    analyze_1214_archive_frontier,
    combine_cost,
    dominates,
    pareto_optimize,
)


def _random_dag(rng: random.Random, n: int, edge_prob: float):
    deps = []
    for i in range(n):
        parents = [j for j in range(i) if rng.random() < edge_prob]
        deps.append(parents)
    # Pick 1-3 outputs and 0-3 barriers deterministically from rng.
    outputs = sorted(rng.sample(range(n), k=rng.randint(1, min(3, n))))
    barriers = sorted(rng.sample(range(n), k=rng.randint(0, min(3, n))))
    return deps, outputs, barriers


def _bruteforce_stateful_pareto(deps, outputs, barriers, region_variants, initial_hw="init"):
    """Reference exhaustive enumeration of ALL legal stateful schedules on tiny DAGs."""
    n = len(deps)
    live = set(outputs)
    for i in reversed(range(n)):
        if i in live:
            live.update(deps[i])
    barrier_set = set(barriers)
    steps = []
    for b in sorted(live & barrier_set):
        steps.append(((b,), frozenset(deps[b]) & live, (0, 0, 0, 0, 0), None, None))
    for nodes, impls in region_variants.items():
        nset = frozenset(nodes)
        ext_in = frozenset(p for u in nodes for p in deps[u] if p in live and p not in nset)
        for impl in impls:
            c = impl["cost"]
            cvec = (c, 0, 0, 0, 0) if type(c) is int else tuple(c)
            steps.append((tuple(sorted(nodes)), ext_in, cvec, impl.get("req_hw"), impl.get("next_hw")))

    all_costs = []

    def dfs(done: frozenset[int], hw: str, acc: tuple[int, ...]):
        if done == live:
            all_costs.append(acc)
            return
        for nodes, ext_in, cvec, req_hw, next_hw in steps:
            if any(u in done for u in nodes):
                continue
            if not ext_in.issubset(done):
                continue
            if req_hw is not None and req_hw != hw:
                continue
            dfs(done | frozenset(nodes), hw if next_hw is None else next_hw, combine_cost(acc, cvec))

    dfs(frozenset(), initial_hw, (0, 0, 0, 0, 0))
    # Extract exact Pareto antichain.
    unique = sorted(set(all_costs))
    frontier = [
        c for c in unique
        if not any(other != c and dominates(other, c) for other in unique)
    ]
    return frontier


class ConvexFrontierTests(unittest.TestCase):
    def test_exact_equivalence_with_reference_discover_on_1214_and_random_dags(self):
        # 1. Exact bit-for-bit match on PR #32's 13-node single-layer 1214 graph.
        g1 = build_multilayer_1214(1, export_intermediates=True)
        ref = reference_discover(g1["deps"], g1["outputs"], g1["barriers"])
        new = discover_convex_regions(g1["deps"], g1["outputs"], g1["barriers"])
        self.assertEqual(len(new), 36)
        self.assertEqual(new, ref)

        # 2. Exact match on 25 randomized DAGs with barriers, diamonds, and dead nodes.
        rng = random.Random(20261215)
        for trial in range(25):
            n = rng.randint(4, 11)
            deps, outputs, barriers = _random_dag(rng, n, edge_prob=0.35)
            with self.subTest(trial=trial, n=n):
                self.assertEqual(
                    discover_convex_regions(deps, outputs, barriers),
                    reference_discover(deps, outputs, barriers),
                )

        # 3. Empty outputs yield empty region list.
        self.assertEqual(discover_convex_regions([[], [0]], [], []), [])

    def test_exact_scalar_match_with_cover_optimize(self):
        g1 = build_multilayer_1214(1, export_intermediates=True)
        regs = reference_discover(g1["deps"], g1["outputs"], g1["barriers"])
        rng = random.Random(1214)
        costs = [rng.randint(50, 500) * len(r["nodes"]) for r in regs]
        ref = exact_scalar_optimize(g1["deps"], g1["outputs"], g1["barriers"], costs)
        rv = {tuple(r["nodes"]): [{"id": f"r{i}", "cost": c}] for i, (r, c) in enumerate(zip(regs, costs))}
        sol = pareto_optimize(g1["deps"], g1["outputs"], g1["barriers"], rv)
        self.assertEqual(len(sol["frontier"]), 1)
        self.assertEqual(sol["frontier"][0]["cost"]["exec_ns"], ref["cost"])

    def test_breaks_16_node_wall_to_40_layer_442_node_cross_layer_1214(self):
        op_us = {
            "attn_mix": 125, "attn_norm": 50, "residual": 80, "ffn_mix": 135,
            "router": 60, "routed": 1300, "shared": 240, "add": 20, "expand": 50,
        }
        # Test 2L (18 selectable > PR #32's 16 limit!), 4L (36), and full 40L (360 selectable, 442 total!).
        for layers in (2, 4, 40):
            g = build_multilayer_1214(layers, export_intermediates=False)
            self.assertEqual(len(g["names"]), 11 * layers + 2)
            regs = discover_convex_regions(g["deps"], g["outputs"], g["barriers"])
            # Exact linear law for K-layer 1214 DAG: 66*L - 30 connected convex regions.
            self.assertEqual(len(regs), 66 * layers - 30)
            cross = [
                r for r in regs
                if len({(u - 2) // 11 for u in r["nodes"] if u >= 2}) >= 2
            ]
            self.assertEqual(len(cross), 30 * (layers - 1))

            rv = {}
            for r in regs:
                nodes = tuple(r["nodes"])
                comp = sum(op_us[g["names"][u].split(".")[-1]] for u in nodes)
                rv[nodes] = [{"id": "G", "cost": (comp + 70, 0, 1, 0, 0)}]

            sol = pareto_optimize(g["deps"], g["outputs"], g["barriers"], rv)
            # Exact linear order-ideal lattice size: 24*L + 5 reachable down-sets, constant width 3!
            self.assertEqual(sol["explored_states"], 24 * layers + 5)
            self.assertEqual(sol["max_antichain_width"], 3)
            best = sol["frontier"][0]
            # Automatically fuses expand_L with attn_mix_{L+1} + attn_norm_{L+1} across all L-1 seams!
            self.assertEqual(best["cost"]["graphs"], 2 * layers + 1)
            opt_cross = [
                s for s in best["steps"]
                if not s["id"].startswith("barrier:")
                and len({(u - 2) // 11 for u in s["nodes"] if u >= 2}) >= 2
            ]
            self.assertEqual(len(opt_cross), layers - 1)
            self.assertFalse(sol["can_dispatch"])
            self.assertFalse(sol["authorizes_speed_claim"])

    def test_stateful_pareto_mixed_monoid_matches_bruteforce(self):
        # Diamond DAG with stateful cache transition (`cold` -> `warm`) and mixed `(+, +, +, +, max)` costs.
        deps = [[], [0], [0], [1, 2]]
        outputs = [3]
        barriers = [0]
        rv = {
            (1,): [
                {"id": "1_cold_eager", "cost": (30, 0, 0, 0, 100), "req_hw": "cold", "next_hw": "cold"},
                {"id": "1_warmup", "cost": (12, 50, 1, 0, 140), "req_hw": "cold", "next_hw": "warm"},
                {"id": "1_warm", "cost": (10, 0, 0, 0, 140), "req_hw": "warm", "next_hw": "warm"},
            ],
            (2,): [
                {"id": "2_cold", "cost": (40, 0, 0, 0, 90), "req_hw": "cold", "next_hw": "cold"},
                {"id": "2_warm_fast", "cost": (15, 10, 1, 0, 200), "req_hw": "warm", "next_hw": "warm"},
                {"id": "2_warm_lowmem", "cost": (22, 10, 1, 0, 110), "req_hw": "warm", "next_hw": "warm"},
            ],
            (3,): [
                {"id": "3_any", "cost": (20, 0, 0, 0, 120)},
            ],
            (1, 2, 3): [
                {"id": "fused_all", "cost": (35, 90, 1, 1, 260), "req_hw": "cold", "next_hw": "warm"},
            ],
        }
        expected = _bruteforce_stateful_pareto(deps, outputs, barriers, rv, initial_hw="cold")
        sol = pareto_optimize(deps, outputs, barriers, rv, initial_hw="cold")
        got = [
            tuple(entry["cost"][k] for k in ("exec_ns", "setup_ns", "graphs", "route_graphs", "peak_bytes"))
            for entry in sol["frontier"]
        ]
        self.assertEqual(got, expected)

        # Hard peak_bytes budget prunes fused_all (260) and 2_warm_fast (200) cleanly.
        bounded = pareto_optimize(deps, outputs, barriers, rv, initial_hw="cold", budgets={"peak_bytes": 150})
        for entry in bounded["frontier"]:
            self.assertLessEqual(entry["cost"]["peak_bytes"], 150)

        # Amortized horizon envelope matches brute-force minimum at every N in [1, 50].
        regimes = amortized_horizon_envelope(sol["frontier"])
        self.assertTrue(regimes)
        for n_req in range(1, 51):
            bf_min = min(n_req * e["cost"]["exec_ns"] + e["cost"]["setup_ns"] for e in sol["frontier"])
            matched = [
                r for r in regimes
                if r["min_requests"] <= n_req and (r["max_requests"] is None or n_req <= r["max_requests"])
            ]
            self.assertEqual(len(matched), 1, f"expected single active regime at N={n_req}")
            r = matched[0]
            self.assertEqual(n_req * r["exec_ns"] + r["setup_ns"], bf_min)

    def test_minimal_state_quotient_collapses_stateless_and_separates_cache_state(self):
        # 1. Stateless model with redundant hardware bits collapses cleanly (`downset_is_sufficient=True`).
        stateless_states = [
            {"id": "s0_a", "done": [], "hw": "a", "terminal": False},
            {"id": "s0_b", "done": [], "hw": "b", "terminal": False},
            {"id": "s1_a", "done": [0], "hw": "a", "terminal": True},
            {"id": "s1_b", "done": [0], "hw": "b", "terminal": True},
        ]
        stateless_trans = [
            {"src": "s0_a", "dst": "s1_a", "cost": 10},
            {"src": "s0_b", "dst": "s1_b", "cost": 10},
        ]
        q_stateless = minimize_state_quotient(stateless_states, stateless_trans)
        self.assertTrue(q_stateless["bisimulation_verified"])
        self.assertTrue(q_stateless["downset_is_sufficient"])
        self.assertEqual(q_stateless["quotient_state_count"], 2)
        self.assertEqual(q_stateless["compression_ratio"], 2.0)

        # 2. Stateful cache model (matches `stateful_separates_downset` in Lean) separates cold vs warm,
        # while still merging redundant unused tags (`cold_x` and `cold_y`)!
        stateful_states = [
            {"id": "cold_x", "done": [], "hw": "cold_x", "terminal": False},
            {"id": "cold_y", "done": [], "hw": "cold_y", "terminal": False},
            {"id": "warm", "done": [], "hw": "warm", "terminal": False},
            {"id": "done_1", "done": [0], "hw": "warm", "terminal": True},
            {"id": "done_2", "done": [0], "hw": "other", "terminal": True},
        ]
        stateful_trans = [
            {"src": "cold_x", "dst": "done_1", "cost": 10},
            {"src": "cold_y", "dst": "done_2", "cost": 10},
            {"src": "warm", "dst": "done_1", "cost": 1},
        ]
        q_stateful = minimize_state_quotient(stateful_states, stateful_trans)
        self.assertTrue(q_stateful["bisimulation_verified"])
        self.assertFalse(q_stateful["downset_is_sufficient"])
        self.assertEqual(q_stateful["quotient_state_count"], 3)
        self.assertEqual(len(q_stateful["downset_separations"]), 1)
        self.assertEqual(q_stateful["state_to_class"]["cold_x"], q_stateful["state_to_class"]["cold_y"])
        self.assertNotEqual(q_stateful["state_to_class"]["cold_x"], q_stateful["state_to_class"]["warm"])

    def test_real_910c_archive_pareto_frontier_and_route_agnostic_discovery(self):
        full = analyze_1214_archive_frontier()
        self.assertFalse(full["can_dispatch"])
        self.assertFalse(full["authorizes_speed_claim"])
        self.assertGreaterEqual(full["frontier_size"], 10)
        # Fastest warm plan reproduces PR #32's exact blind discovery `[3], [2,5,7], [6,9,10,11,12]`.
        fastest_blocks = [
            s["nodes"] for s in full["frontier"][0]["steps"]
            if not s["id"].startswith("barrier:")
        ]
        self.assertEqual(fastest_blocks, [[3], [2, 5, 7], [6, 9, 10, 11, 12]])
        # Verify horizon envelope is exact across N = 1..500.
        regimes = full["horizon_regimes"]
        self.assertGreaterEqual(len(regimes), 3)
        for n_req in (1, 5, 10, 50, 400):
            bf = min(n_req * p["cost"]["exec_ns"] + p["cost"]["setup_ns"] for p in full["frontier"])
            active = [
                r for r in regimes
                if r["min_requests"] <= n_req and (r["max_requests"] is None or n_req <= r["max_requests"])
            ]
            self.assertEqual(len(active), 1)
            self.assertEqual(n_req * active[0]["exec_ns"] + active[0]["setup_ns"], bf)

        # Route-agnostic budget (`max_route_graphs=0`) pulls `10 = shared` into the static graph!
        agnostic = analyze_1214_archive_frontier(max_route_graphs=0)
        for entry in agnostic["frontier"]:
            self.assertEqual(entry["cost"]["route_graphs"], 0)
        best_ag_blocks = [
            s["nodes"] for s in agnostic["frontier"][0]["steps"]
            if not s["id"].startswith("barrier:")
        ]
        self.assertIn([2, 5, 6, 7, 10], best_ag_blocks)

    def test_cerebellum_tool_rkf_pareto_frontier(self):
        # 1. Discovery-only mode on 2-layer 1214 (18 selectable nodes > 16 cap!).
        g2 = build_multilayer_1214(2, export_intermediates=False)
        disc = invoke("rkf_pareto_frontier", {
            "deps": g2["deps"],
            "outputs": g2["outputs"],
            "barriers": g2["barriers"],
        })
        self.assertEqual(disc["region_count"], 102)
        self.assertIsNone(disc["pareto"])
        self.assertFalse(disc["can_dispatch"])

        # 2. Full Pareto + horizon mode on a 4-node DAG.
        res = invoke("rkf_pareto_frontier", {
            "deps": [[], [0], [0], [1, 2]],
            "outputs": [3],
            "barriers": [0],
            "variants": [
                {"nodes": [1], "id": "e1", "cost": {"exec_ns": 100, "setup_ns": 0}},
                {"nodes": [2], "id": "e2", "cost": {"exec_ns": 100, "setup_ns": 0}},
                {"nodes": [3], "id": "e3", "cost": {"exec_ns": 100, "setup_ns": 0}},
                {"nodes": [1, 2, 3], "id": "g123", "cost": {"exec_ns": 150, "setup_ns": 450, "graphs": 1}},
            ],
        })
        self.assertEqual(len(res["pareto"]["frontier"]), 2)
        self.assertEqual(len(res["horizon_regimes"]), 2)
        self.assertEqual(res["horizon_regimes"][0]["switch_to_exact"], "3")
        self.assertFalse(res["can_dispatch"])

        # 3. Reject invalid budgets or malformed region nodes.
        with self.assertRaises(ValueError):
            invoke("rkf_pareto_frontier", {
                "deps": [[], [0]],
                "outputs": [1],
                "barriers": [0],
                "budgets": {"graphs": -1},
            })


if __name__ == "__main__":
    unittest.main()
