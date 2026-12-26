# Choosing a fixed set of probes under shared drift

Run from `outputs/KernelFinder` with Python 3.10 or newer.

```python
from rkf2.probe_cover import solve, verify, infer

centers = [[20, 10, 10], [10, 20, 10]]
gaps = [-3, 3]                 # price A minus price B
costs = [3, 5, 1]
errors = [1, 1, 1]
tau = 2
cert = solve(centers, gaps, costs, errors, tau)
assert verify(centers, gaps, costs, errors, tau, cert)
assert cert["selected"] == [0, 2] and cert["cost"] == 4
assert infer(centers, gaps, errors, tau, [0, 2], [120, 110])["allowed"] == ["A"]
assert infer(centers, gaps, errors, tau, [0, 2], [120, 120])["allowed"] == ["B"]
assert infer(centers, gaps, errors, tau, [0, 2], [120, 115])["status"] == "unknown"
```

All columns in an observation share one arbitrary offset. For candidate row i and measured column p the offset must be within errors[p] of the observed value minus centers[i][p]. Intersect these closed intervals to retain plausible rows. A is safe if all retained gaps are at most tau. B is safe if all retained gaps are at least −tau. Empty and conflicting explanations require an explicit fallback.

For two actions, a collection of nonempty acceptable sets has empty intersection exactly when it contains two disjoint sets. Two such rows are distinguishable if their center differences across some selected pair p,q differ by strictly more than twice the sum of the two errors. The witness records such a pair for each conflict. With three or more actions a pair test alone can miss a joint conflict.

This solves a finite, fixed-set problem with additive fees. It does not guarantee the table covers new devices. Estimate fees separately, charge them once per observation, and use the workload horizon to decide whether to probe. The separate `gate` module supports expected-value decisions. It needs one consistent unit for fees and gains. A decision based on expected value can exceed a per-row tolerance. No hardware is dispatched.

Run `python -B -m unittest rkf2.test_probe_cover` to check certificates, error boundaries and small exhaustive cases.
