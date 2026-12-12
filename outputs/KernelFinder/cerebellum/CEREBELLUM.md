# RKF Cerebellum Architecture (`Core` vs `Lab`)

This experimental package groups contract checks, calibration and replay tools.
A registry entry describes the intended use of a module. Only a linked measurement
establishes a result for that device and protocol. Dispatch uses the explicit
measured batch sizes in each segment. Unmeasured sizes require a fallback.

The proposed division of work is

- **AI Brain (LLM / Human Engineer)**: Reads framework code, spots structural fusion opportunities (e.g., offline `[20480, 32]` weight packing, `HcNextBoundary`/`HcNormed` seams, `2×2560` UB-resident tiling), and proposes candidate kernel templates.
- **RKF Cerebellum (`outputs/KernelFinder/cerebellum/`)**: Provides fast, fail-closed physical reflexes, contract enforcement, hardware-truth calibration, graph-native multi-seed regime selection, and end-to-end de-confounded auditing.

---

## 1. Core vs Lab Separation & Promotion Iron Law

| Layer | Modules | Role & Guarantee |
|---|---|---|
| **Core (Cerebellum Backbone)** | `cut_contract.py`, `plan_selection.py`, `instruction_lab/{tensor_factors,egraph_rewriter,maxplus_scheduler,witness_feedback,targets}.py`, `cerebellum/{architecture,witness_db,primitives,cli}.py` | Minimal, hardware-verified, completeness-preserving backbone covered by CI. |
| **Lab (Exploratory Research)** | `instruction_lab/{seven_axis,whole_model_benders,spatial_noc_router,combinatorial_solver,deepinfer_megakernel,carrier_catapult,looped_gemma_tala}.py` | Exploratory math & architecture prototypes; never trusted on production paths without ablation. |

**Lab → Core Promotion Iron Law (`check_lab_promotion_gate`)**:
A Lab module may promote to Core **only** after real-hardware A/B ablation proves:
1. `soundness_preserved == True` (fail-closed);
2. `completeness_mode in {"exact", "order_only"}`. A `pac_certified` label alone provides no verifiable bound on losing the optimum over an adaptive search. Keep it in Lab until a separate verifier exists. This check validates reported fields. Independent measurement records are still required.
3. `independent_seeds >= 2` (never promote on a single seed);
4. Either `compile_pruned_pct >= 10.0%` OR `confirmed_speedup_gain_pct >= 2.0%` vs Core-only baseline on real silicon.

---

## 2. Nine tools over MCP, Python and the CLI

The [setup guide](README.md) covers the stdio server, the Codex launcher and the limits of each result. The first four primitives audit decisions.

1. **`rkf_check_contract` (`check_contract`)**:
   Verifies SSA live-value / residual-consumer preservation (`cut_contract.verify_interfaces`), closed seams (Engram / last layer), precision gates (`bit_exact` vs `atol_rtol`), static disassembly legality (`witness_feedback.witness_legal`), and cross-chip Hardware Witness DB hard cliffs (e.g. 910C 256 KiB UB ceiling).
2. **`rkf_calibrate_hw` (`calibrate_hw`)**:
   Reconciles declared static target specs against live silicon/simulator probe facts. Immediately returns `DRIFT_BLOCKED` on discrete topology mismatches (such as Blackhole `10×12` vs real `14×10` empty `{8,9}`).
3. **`rkf_search_regime` (`search_regime`)**:
   Delegates each batch size `M` to `plan_selection.select()` (independent screening vs confirmation seeds), flags eager-only measurements on decode shapes (`M <= 64`), and coalesces confirmed winners into a compact piecewise dispatch table.
4. **`rkf_audit_e2e` (`audit_e2e`)**:
   Enforces mandatory explicit `baseline_label` (e.g., `CANN 9.2 G133` vs `CANN 9.3`), formal `jit_delta == 0`, multi-round confirmation, speculative decoding (`accept_len`) de-confounding (`norm_step_ms` & `step_rate`), `A1-vs-A2` self-noise logits envelope checks, and peak HBM ceilings.

Five more tools connect proposals with observations.

5. `rkf_witnesses` returns the recorded hardware constraints for a target.
6. `rkf_plan_readout` synthesizes a bounded bilinear readout and can return source with historical results for a matching program.
7. `rkf_check_invariant` tests whether a linear constraint is incompatible with the stated error budget.
8. `rkf_reduce_disassembly` summarizes one SASS or AI Core entry. Use the local `inspect` command to bind the report to an object.
9. `rkf_replay_evidence` recomputes archived kernel comparisons or the DeepSeek hot32 decision.

### Quick CLI Usage (inside `outputs/KernelFinder`)

```bash
py -m cerebellum manifest
py -m cerebellum call rkf_replay_evidence --json cerebellum/examples/hot32.json
py -m cerebellum architecture
py -m cerebellum witnesses --target ascend_910c --fast-mem-bytes 300000
py -m cerebellum check-contract --json contract.json
py -m cerebellum calibrate-hw --json probe.json
py -m cerebellum search-regime --json records.json
py -m cerebellum audit-e2e --json audit.json
```
