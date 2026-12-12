# RKF Cerebellum architecture

A model or engineer proposes an optimization and defines the observable outputs.
RKF checks the stated contract, inspects the target and replays evidence.
A matching measurement applies to the recorded device, shape and protocol.
Dispatch uses the explicit measured batch sizes in each segment. Unmeasured
sizes require a fallback.

## 1. Core and Lab

Run `python -m rkf architecture` from the checkout root for the current
[registry](architecture.py). Each Core entry states its role and mathematical
assumptions. Lab entries identify outstanding experiments. Many other modules
implement backends or replay protocols outside these two lists.

A Lab proposal needs independent hardware A/B measurements against Core.
The `check_lab_promotion_gate` function checks these reported fields.

1. `soundness_preserved` must be true.
2. `completeness_mode` must be `exact` or `order_only`. A `pac_certified` label
   alone supplies no verifiable bound on losing the optimum in an adaptive search.
3. At least two independent seeds are required.
4. The improvement must reach 10% fewer wasted compilations or 2% confirmed runtime gain.

The gate does not authenticate a measurement. Review the associated records.

## 2. Public interface

Start with `python -m rkf` from the repository root, or call `rkf_guide` over MCP.
The [guide](README.md) explains the tools and evidence boundaries. The
[task catalog](topics.py) maps intent to implementation, tests and examples.
The [tool catalog](catalog.py) defines the shared JSON schemas. Topic membership
does not confer Core status. Check the original measurements before reusing a result.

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
