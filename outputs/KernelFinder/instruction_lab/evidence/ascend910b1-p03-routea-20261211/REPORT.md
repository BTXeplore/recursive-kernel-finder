# Route A: can RKF's search beat the `v0.3.1-p0_3` MK-MHC-BRIDGE baseline?

Status: **negative result, with the search machinery left in place.** Date 2026-12-11.

## Question

Given a hand-tuned operator (`p0_3`, 4 stages fused into one AscendC kernel, 88% of the HBM roof at
large M), can RKF's search find a better fusion boundary or kernel plan? The study object is the
search mechanism, not a hand-written kernel.

## What was added

| Layer | Change |
|---|---|
| IR primitives | `sigmoid`, `exp`, `softmax_rows`, `normalize_rows`, `normalize_cols`, `matmul.hf32_bits` in `cann/ir.py`, with shape/attribute validation |
| Lean admission | matching type rules in `formal/current/RecursiveFuser/FusionAdmission.lean`; `lake build` 50 jobs |
| Stage templates | `ordered_region_stage` fallback, `P03ProjectionSinkhorn`, `P03FullBridge/rounds02..20` in `cann/lowerings.py` |
| Boundary annotations | optional `edge_notes` in graph records; regions carry fusible producer/consumer edges and the bytes they would save; a boundary with `device_ns = null` keeps its candidates `unproven` |
| Capacity model | `memory_model="streaming"`: graph inputs are read-once streams, a stage's capacity is its tile working set (`--tile-rows`), not the peak of all port buffers |
| Cost model | `cann/device_model.py`: calibrated `bytes/BW + launches*launch_us`, explicitly labelled as a model, with CLI overrides |

## Search results (CPU, reproducible)

- 5-node chain: 15 candidates; 43-node chain (20 Sinkhorn rounds): **946 candidates**, `complete=true`.
- Full-chain candidate `P03FullBridge/rounds20/0-鈥?42`: `admitted / exact_flat_port_semantics`,
  `materialized_bytes = 10,489,856`; `cann check` replays **966/966 admitted** with the same
  `request_sha256` (`2f73141e鈥).
- Byte ledger (certificate model): fused vs one stage per node saves 4.69% at rows=128 and 5.44% at
  rows=4096; the saving is the 42 interior boundaries no longer materialised.

### Capacity and tiling sweep

216 configurations (36 graph variants x capacities 64/192/512 KiB x tile rows 2/8) are recorded in
`capacity-tile-sweep.json`. With a hardware-faithful tile (one row is 4x4096 at FP32 = 64 KiB, so a
192 KiB UB holds about 2 rows), the partition search selects **one fully fused segment** at every
capacity 鈥?the same design the vendor shipped.

### Coverage hole found by the sweep

Every variant with a trailing `cast` (the production Side-A shape, `emit_fp32_cast=True`) is split
into two segments at every capacity, because the `P03FullBridge` template does not cover the cast:

| graph | capacity | segments | traffic |
|---|---|---:|---:|
| `r20_m96_fp32=0` | any | 1 | 3,936,768 |
| `r20_m96_fp32=1` | any | 2 | 3,950,592 |

This is a template gap, not a parameter effect; the fix is a cast-aware family variant.

## Device time data and the cost model

`component-device-times-910b1.json` holds per-op device medians mined from the author's existing
msprof profiles (HcPost / HcPre / RmsNorm / Cast at M = 7鈥?6378). Summing the four components
predicts the native chain at M=96 to within 5.9% (81.4 us vs 86.5 us measured). A pure
bytes+launch model does not: its held-out error is 33.8% (`MODEL_FAIL`), because effective
bandwidth ramps from 283 to 998 GB/s between M=12 and M=8192 and the native chain's intermediates
sit in L2 below 192 MiB.

## Why the answer is negative

1. **Inside the operator there is no better cut.** Once the capacity model uses the real UB working
   set, the search reproduces the vendor's fully fused design.
2. **Cross-operator fusion is bounded.** Removing `branch_out`, `norm_out`/`norm_fp32_out` and
   `residual_next` is worth about 10-12 us per call at M=96 (15-19% of the bridge), i.e. roughly
   +1.0-1.5% end to end 鈥?below the +3.45% the baseline already achieves.
3. **The remaining headroom is a scheduling dimension RKF does not model.** Measured effective
   bandwidth: the fused kernel runs at 149.6 GB/s at M=96 (the native four-op chain reaches 236.5)
   and 907.6 GB/s at M=8192. The 3-6x space at small M lives in wave scheduling, AIC/AIV pairing and
   synchronisation, none of which appear in the current cost model.
4. **There is no AscendC code-generation backend**, so a selected plan cannot be executed; the only
   executable implementations in this study are hand-written Triton ports, which are explicitly out
   of scope for any RKF-attributed claim.

## Attribution

- Search artefacts (candidates, admission, segmentations, byte ledgers): RKF.
- IR/Lean/template/model code and device measurements: engineering work, labelled as such.
- Hand-written Triton ports from an earlier pass are **not** part of this PR and are not attributed
  to RKF.

## Reproduction

```sh
cd outputs/KernelFinder
python -m unittest discover -s instruction_lab -t .        # 150 tests
python finder.py cann search evidence/ascend910b1-p03-routea-20261211/graphs/p03-sinkhorn-20rounds.json \
  --soc Ascend910B --max-nodes 43 --budget 10000 --capacity-budgets 196608 \
  --memory-model streaming --tile-rows 2 --emit-check /tmp/request.json
python finder.py cann check /tmp/request.json
```

## Limitations

- The capacity model has no double-buffering and no cross-segment residency; its absolute working
  set is optimistic.
- The cost model is a calibrated fit, not a measurement; it must not be used to rank candidates
  until its held-out error is below 10%.
- The mid-range shapes (M=240/512/1035) have no msprof buckets; the component table covers only
  decode (<=96) and prefill (>=4179) sizes.
- The 8-card end-to-end comparison was not run in this study.
