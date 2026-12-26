"""Calibrate two interchangeable callbacks on useful work, one call per block."""
from time import monotonic_ns


def run(blocks, default, challenger, *, policy="G", guard_ns=None,
        margin_ns=0, window=2, clock=monotonic_ns):
    """Return every callback result, a timing ledger and a decision for later blocks.

    Both callbacks accept a single block. They must produce equivalent observable
    results and complete the work before returning. Keep work comparable across
    windows. Exceptions propagate without retrying a block.

    G tries the challenger only if the first window exceeds guard_ns. D always
    tries it. A trial earns the remaining blocks only if the saving strictly
    exceeds margin_ns. Both thresholds refer to whole windows, in nanoseconds.
    A short input ends immediately, even in the middle of a window.
    """
    if policy not in ("G", "D"):
        raise ValueError("expected policy G or D")
    if type(window) is not int or window <= 0:
        raise ValueError("window must be a positive integer")
    if type(margin_ns) is not int or margin_ns < 0:
        raise ValueError("margin_ns must be a nonnegative integer")
    if guard_ns is not None or policy == "G":
        if type(guard_ns) is not int or guard_ns < 0:
            raise ValueError("G requires a nonnegative integer guard_ns")
    if not all(callable(f) for f in (default, challenger, clock)):
        raise TypeError("expected two callbacks and a clock")

    results, ledger = [], []
    first = second = total = 0
    explore = selected = None
    previous = None
    for i, block in enumerate(blocks):
        start = clock()
        if type(start) is not int or (previous is not None and start < previous):
            raise ValueError("expected a monotonic integer clock")
        use_trial = (window <= i < 2 * window and explore) or (
            i >= 2 * window and selected == "challenger")
        result = (challenger if use_trial else default)(block)
        end = clock()
        if type(end) is not int or end < start:
            raise ValueError("expected a monotonic integer clock")
        sample = end - start
        if i < window:
            first += sample
            if i + 1 == window:
                explore = policy == "D" or first > guard_ns
        elif i < 2 * window:
            second += sample
            if i + 1 == 2 * window:
                switch = explore and first - second > margin_ns
                selected = "challenger" if switch else "default"
        previous = clock()
        if type(previous) is not int or previous < end:
            raise ValueError("expected a monotonic integer clock")
        billed = previous - start
        total += billed
        results.append(result)
        ledger.append(dict(index=i, action="challenger" if use_trial else "default",
                           sample_ns=sample, billed_ns=billed))

    return dict(policy=policy, results=results, ledger=ledger, total_ns=total,
                first_ns=first, second_ns=second, explore=explore, selected=selected)
