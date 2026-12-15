# Minimal Sufficient Hardware State, Monoid Pareto Bellman DP, and Scalable Cross-Layer Frontier Discovery

This note documents the formal theorems in
[`MinimalStateFrontier.lean`](../instruction_lab/lean/MinimalStateFrontier.lean)
and the exact solvers in [`convex_frontier.py`](convex_frontier.py) and
[`pareto_bellman.py`](pareto_bellman.py). It directly extends PR #32
([`BoundaryDiscovery.lean`](../instruction_lab/lean/BoundaryDiscovery.lean),
[`discover.py`](discover.py), [`cover.py`](cover.py)) without modifying any
archived SHA-256-pinned file.

---

## 1. Two Structural Bottlenecks Resolved

### Bottleneck 1 — Beyond Stateless Down-Sets & Scalar Latency

PR #32 proved Bellman optimality over completed down-sets `done : V → Prop`
with scalar `Nat` costs, and empirically demonstrated in `REPORT.md` that equal
completed sets do not predict identical device time when physical state (graph
cache residency, route specialization, cold setup amortization, peak memory)
intervenes.

`MinimalStateFrontier.lean` lifts the entire theory to a **Stateful Hardware
Scheduling Model** `StatefulModel E H A M C` with physical state
`(done, hw) ∈ State E × H` and costs valued in any **ordered commutative monoid**
`(M, ⊕, 0, ≼)`:

| Theorem (`RKF.MinimalStateFrontier.*`) | Statement | Lean Axioms |
|---|---|---|
| `pareto_bellman_optimal` | Every legal schedule is dominated by a point on any Bellman-valid Pareto frontier over any `CostMonoid M` (including `(exec, setup, graphs, peak_bytes)` under `(+, +, +, max)`). | none |
| `horizon_optimal_on_frontier` | For every request horizon $N \ge 1$, amortized cost $N \cdot \text{exec} + \text{setup}$ attains its global lower bound on the Pareto frontier. | none |
| `bisim_schedule_transfer` / `quotient_bellman_optimal` | Any cost-preserving bisimulation quotient preserves all achievable schedule costs and lifts Pareto optimality to the full physical state space. | `propext` / none |
| `maxBisim_is_bisim` & `maxBisim_coarsest` | The greatest cost-preserving bisimulation `MaxBisim` yields the **unique canonical minimal sufficient state quotient** `MinState`, refining every valid state abstraction. | none / `Quot.sound` |
| `downset_sufficient_when_stateless` | When legality and cost depend only on `done`, `MinState` collapses onto PR #32's completed down-set. | `Quot.sound` |
| `stateful_separates_downset` | Constructive 1-node cold/warm graph-cache counterexample proving equal down-sets strictly separate in `MinState`. | `propext` |

`minimize_state_quotient` in [`convex_frontier.py`](convex_frontier.py) computes
this exact canonical quotient via partition refinement, verifies the
bisimulation axioms, and emits explicit `downset_separations` witnesses.

### Bottleneck 2 — Breaking the 16-Node Exponential Wall Without Approximation

`discover.py` (`_MAX_SELECTABLE = 16`) and `cover.py` (`_MAX_LIVE = 18`) branch
over subsets of $2^{|V|}$ and cannot represent even a 2-layer DeepSeek-1214 DAG
(24 nodes, 18 selectable).

`MinimalStateFrontier.lean` proves two exact structural laws:
- `barrier_blocks_convex_crossing` & `barrier_separates_connected_regions`:
  barriers prevent connected barrier-free order-convex regions from straddling
  cuts.
- `downset_eq_of_antichain_eq`: on finite/well-founded DAGs, a completed
  down-set is uniquely determined by its maximal-element frontier antichain.

Using root-ordered **order-convex hull growth** (`discover_convex_regions`,
guaranteed complete and duplicate-free by `BoundaryDiscovery.hull_least_safe`)
and **minimum-vertex-indexed order-ideal Pareto DP** (`pareto_optimize`),
exact discovery and exact global optimization scale linearly with model depth:

| DeepSeek-1214 Layers $L$ | Total Nodes | Selectable Nodes | Exact Convex Regions ($66L - 30$) | Cross-Layer Regions ($30(L-1)$) | Order-Ideal States ($24L + 5$) | Max Antichain Width | Optimal Graphs ($2L+1$ vs $3L$) | Cross-Layer Fusions |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13 | 9 | 36 | 0 | 29 | 3 | 3 | 0 |
| 2 | 24 | 18 | 102 | 30 | 53 | 3 | 5 | 1 |
| 4 | 46 | 36 | 234 | 90 | 101 | 3 | 9 | 3 |
| 10 | 112 | 90 | 630 | 270 | 245 | 3 | 21 | 9 |
| **40** | **442** | **360** | **2,610** | **1,170** | **965** | **3** | **81** | **39** |

Across all 40 layers (442 nodes), exact convex discovery finishes in ~20 ms and
exact global DP over all 965 reachable order ideals finishes in ~120 ms—automatically
discovering cross-layer fusion of
`[L_i.routed, L_i.shared, L_i.add, L_i.expand, L_{i+1}.attn_mix, L_{i+1}.attn_norm]`
at all 39 inter-layer seams (subject to future device calibration; no cross-layer
device speedup is claimed here).

---

## 2. Real 910C Archive Pareto Frontier (`analyze_1214_archive_frontier`)

Applied directly to PR #32's frozen 910C calibration data
(`outputs/KernelFinder/ascend/auto1214/measurements.json`), exact 5-axis Pareto
DP over `(exec_ns, setup_ns, static_graphs, route_graphs, peak_bytes)` recovers
PR #32's minimum-latency plan (`[3], [2,5,7], [6,9,10,11,12]`) as the
infinite-horizon endpoint AND uncovers two structures invisible to single-scalar
optimization:

1. **Route-Agnostic Optimal Plan (`max_route_graphs = 0`, valid for unseen prompts)**:
   Automatically pulls the shared expert (`10 = shared`) backwards across the
   `lookup` barrier into a single universal static graph
   `[attn_mix, residual, ffn_mix, router, shared]` (`[2, 5, 6, 7, 10]`),
   requiring zero route-specialized graphs while preserving static capture of
   both mixers and the shared expert.
2. **Exact Amortized Horizon Envelope (`N * exec_ns + setup_ns`)**:
   Separates cold-start ($N \le 6$), routed-only, 240-graph (`[3]` uncaptured),
   and 280-graph ($N \ge 387$ under the modeled per-graph setup costs) regimes
   with exact rational switching thresholds.

All solver outputs keep `can_dispatch = False` and `authorizes_speed_claim = False`;
device deployment still requires paired hardware measurement.

---

## 3. Five Open Questions for Pure-Mathematics & Multi-AI Research

The Lean theorems above establish a clean foundation for a broader mathematical
theory of hardware-aware compilation. Five concrete open directions stand out:

1. **Approximate / $\varepsilon$-Bisimulation Metrics on `MinState`**:
   Real device latency has bounded measurement noise and cache interference.
   Replace exact equality `a₂.stepCost = a₁.stepCost` with a Kantorovich /
   Hausdorff pseudometric $d(s_1, s_2)$ on `PhysState` and prove a quantitative
   Bellman approximation bound $|V(s_1) - V(s_2)| \le L \cdot d(s_1, s_2)$ that
   collapses near-equivalent hardware states without losing $\varepsilon$-optimality.
2. **Coalgebraic & Categorical Unification (Final Coalgebra = Minimal Sufficient State)**:
   `CostBisim` and `MaxBisim` are the coalgebraic bisimulation of the functor
   $F(X) = \mathbf{2} \times \mathcal{P}_{\text{fin}}(M \times X)$ (or graded
   over the poset of order ideals $J(P)$). Characterize when the final coalgebra
   morphism commutes with tensor/parallel composition of DAGs (monoidal
   categories / string diagrams of convex regions).
3. **Treewidth / Dilworth Antichain Width Bounds on $J(P)$**:
   By Dilworth's theorem, the order-ideal lattice $J(P)$ of a poset of width $w$
   and height $h$ has $|J(P)| \le (h + 1)^w$. For layered transformer DAGs with
   residual/KV skip edges spanning $k$ layers, characterize exact asymptotic
   growth of $|J(P)|$ and design exact separator-treewidth DP when $w$ grows
   (e.g., long-range skip connections or speculative draft trees).
4. **Stochastic / Distributional Cost Monoids (Dynamic MoE Routing)**:
   In MoE serving, the next expert tuple is drawn from an unknown/shifted
   routing distribution $\mu$. Lift `CostMonoid` to the monoid of **convex
   risk functionals / stochastic dominance orders** on `(exec, miss_penalty)`
   distributions so graph-cache hit/miss trade-offs sit inside the exact same
   Bellman fixed point.
5. **Non-Monotone / Coupled Resource Interference (Negative Interaction Witnesses)**:
   `CostMonoid` assumes monotonicity `a ≼ b ∧ c ≼ d → a ⊕ c ≼ b ⊕ d`, which
   holds for additive latency and `max` peak memory, yet fails when downstream
   consumers exhibit L2 cache thrashing or scheduling rank reversals (as observed
   in PR #29 and PR #31). What is the weakest algebraic structure (e.g.,
   interval-valued monoids or bounded-interaction semi-rings) that retains sound
   pruning without assuming strict monotonicity?
