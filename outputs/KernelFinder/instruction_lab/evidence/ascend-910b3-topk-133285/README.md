# Ordered Top-k on one Ascend 910B3

Can selecting 64 items from each of two 32,768-element chunks beat a direct selection over 65,536 elements? Both plans use the same key encoding, final selection and decoder. The contract returns scores and global IDs in descending score order, breaking ties by ascending ID. Inputs are integral FP32 scores in [−31, 31] with IDs permuted in blocks of eight.

| Measured on HiDev | Direct | Two chunks |
|---|---:|---:|
| Median latency across 200 held-out inputs | 101.6175 µs | 104.23 µs |

Each input contributes its median of four timed calls per arm. The host timer covers CANN dispatch through stream synchronization with inputs already on device. Compilation, upload, readback and verification fall outside the timer. Each of four fresh processes ran both plans on the same inputs in a balanced order. The published selection rule required a paired ratio above 1.05 and a bootstrap lower bound above 1 in every process. All four retained direct selection. The CPU verifier reconstructed both output arrays and checked their recorded hashes for all 1,760 invocations, including warm-up.

## Replay without a device

With Python and NumPy, run from the repository root. The verifier checks the frozen source hashes, recreates the input and reference outputs, checks sample order, and recomputes timing statistics from the four raw files.

```sh
python outputs/KernelFinder/instruction_lab/evidence/ascend-910b3-topk-133285/audit.py
```

The expected fields include `heldout_pairs = 800`, `port_mismatches = 0` and `decision = retain_direct`. [Frozen protocol](protocol.json) · [Full summary and SHA-256 digests](summary.json) · [Launch 0](run-0.json) · [Launch 1](run-1.json) · [Launch 2](run-2.json) · [Launch 3](run-3.json)

## Repeat on a device

Copy the [source package](runtime.zip) into a new empty directory on an Ascend host and extract it there. Keep the zip alongside the extracted files for the audit. Its `run.sh` records the original Python and toolkit paths, builds the C++ driver from source and launches the four processes. Adapt the interpreter and toolkit paths for your installation and report them with your results. Keep the original protocol, seeds and source identifiers so the CPU audit can compare runs.
