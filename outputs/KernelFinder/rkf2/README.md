# RKF2 offline planning

RKF2 asks what to keep, which plan to choose and when another observation is worth its cost. Each calculation uses a finite model. The examples are synthetic. Their costs do not predict measured speedups.

The [A2 study and replication commands](../../../docs/rkf2/README.md) separate the cost of a measured policy from a replay of an alternative. The proposed intervention has no new hardware timings.

## Quick start

Use Python 3.10 or newer. The commands below use the standard library. Run them from `outputs/KernelFinder`.

```sh
python -B -m rkf2 slot
python -B -m rkf2 plan
python -B -m rkf2 design
python -B -m rkf2 adapt
python -B -m rkf2 gate
python -B -m rkf2 cover
```

Each command prints JSON. Add `--stdin` to supply a JSON object. For example, give `design` the first observation and ask which column to read next.

```sh
echo '{"rows":[[0,0,0],[0,1,0],[1,0,0],[1,0,1]],"costs":[1,2,2],"observed":{"0":1}}' | python -B -m rkf2 design --stdin
```

Two hypotheses remain. Only column 2 separates them. The result reports `first=[2]` and `worst_cost=2`, excluding the observation already paid for.

| Command | Question | Example result |
| --- | --- | --- |
| [slot](representation.py) | Which bit should survive until one reader is revealed? | 4 worst-case products over GF(2), down from 5 without storage |
| [plan](planner.py) | How does setup reuse change the cheapest cover of a dependency graph? | The three rules choose variants 2, 3 and 4 |
| [design](experiment.py) | Which deterministic experiment minimizes worst remaining cost? | Read column 0 first, then 1 or 2 depending on the answer |
| [adapt](adaptive.py) | Which contexts can share one label within both error tolerances? | Two classes merge after a second observation |
| [gate](gate.py) | Does a paid signal improve expected net savings? | Probe at horizon 6 with an expected benefit of 5 ns |
| [cover](PROBE_COVER.md) | Can fixed probes separate two choices despite a shared offset? | Probes 0 and 2 cost 4 in total |

## Check a plan

```python
from rkf2 import planner

problem = planner.example()
report = planner.propose(**problem)
assert planner.verify(report, **problem)
assert [report["plans"][arm]["common_cost"] for arm in planner.ARMS] == [92, 48, 44]
```

Number nodes in topological order and list each node's prerequisites in `deps`. Each variant implements a nonempty set of nodes as one step. The caller must ensure it produces all required outputs. A legal schedule covers each node once and satisfies all external prerequisites before a step. The solver counts optimal ordered variant sequences. The verifier enumerates schedules independently using the same price model.

All requests start at position zero. `reset_every` starts a fresh setup epoch. A variant pays its `hot` price per call and its `setup` fee per key. Keys are private to each variant. Use `none` for no setup, `constant` for one key per epoch, or `ordered` for one per distinct binding in that epoch. By default positions have distinct bindings.

* **A** counts requested calls alone.
* **A+** also charges qualification of the full template and one ordered key per template position in every epoch.
* **B** qualifies the longest requested prefix in each epoch and counts distinct ordered bindings. Compare all three selections using `common_cost`, which applies B's prices.

## Calibrate on useful work

[productive.run](productive.py) calls one of two interchangeable functions once per input block. Each function must finish the work before returning. The controller keeps every result and never repeats a block for calibration. Use comparable blocks and include any synchronization inside each callback.

The first window uses the default. **G** tries the challenger in the second window only when the first window strictly exceeds `guard_ns`. **D** always tries it. Both policies keep the challenger for subsequent blocks only when its trial saves strictly more than `margin_ns`. Both thresholds apply to whole windows. Ties favor the default.

```python
from rkf2.productive import run

# Synthetic clock readings for selection, completion and the end of each update.
ticks = iter([0, 12, 13, 20, 32, 33, 40, 47, 48, 50, 57, 58, 60, 67, 68])
report = run(range(5), lambda x: x * x, lambda x: x ** 2,
             policy="G", guard_ns=20, margin_ns=5, clock=ticks.__next__)
assert report["results"] == [0, 1, 4, 9, 16]
assert report["selected"] == "challenger"
assert report["total_ns"] == 50
```

The two windows take 24 and 14 ns in this simulation. The last block takes 7 ns. Five 1 ns updates bring the bill to 50 ns. The ledger excludes gaps between blocks and recording the ledger itself. With fewer than two complete windows, `selected` remains `None`. In normal use the clock defaults to `time.monotonic_ns`. This example makes no hardware performance claim.

## Experiments with time order

[ordered.py](ordered.py) works on a table with one row per distinct hypothesis and one integer answer per time. Each observation costs one. Reading a later column forfeits the opportunity to read any earlier column. All columns still occur, including skipped observations. The solver assumes that reading or skipping them has no effect on the future.

~~~python
from rkf2 import ordered

answers = [(0,0,0), (0,1,0), (0,0,1), (1,0,1)]
assert ordered.adaptive(answers)["worst"] == 3
backwards = [row[::-1] for row in answers]
assert ordered.adaptive(backwards)["worst"] == 2
assert len(ordered.fixed(backwards)) == 3
~~~

The first answer in the reversed table tells us which of the next two observations separates the remaining pair. A fixed set has to work for both pairs. The adaptive tree uses integer answer keys and zero-based row and column numbers. Both functions reject duplicate rows. The exact searches are for small instances.

Use `ordered.refine(free, extra)` when one stream of answers is already available. The two integer tables share shape, row order and timestamps. At each time, read the free answer, then decide whether to inspect the extra answer before moving on. The result gives a fixed set, the optimal adaptive worst cost and a policy tree. Individual tables may have duplicates if the combined rows are distinct.

## Further checks

[automerge](automerge.py) verifies minimum context counts by inclusion–exclusion. [prefix_policy](prefix_policy.py) estimates relative prices under an additive model. [repeated](repeated.py) invalidates a periodic prediction on its first observed mismatch. [trial](trial.py) checks the consistency of frozen comparisons against caller-supplied records. The caller remains responsible for their authenticity.

Use small inputs. Exact state searches can grow exponentially and enumerating schedules can take factorial time. The full test suite requires NumPy for `experiment.two_rounds` and `experiment.gap_bound`.

```sh
python -B -m unittest discover -s rkf2 -t .
```

The repository's MIT license applies.
