"""Prefix-only periodic candidates. Missing observations do not count as checks.

An index is a consecutive position, not a process id. Keep separate clocks for
different protocols. No stability assumption is licensed by a prefix match.
"""


def _labels(values):
    if type(values) is not list or any(type(x) is not int for x in values):
        raise ValueError('labels must be a list of integer symbols')


def fit(observations, min_cycles=2):
    """Find the shortest exact period supported by complete observed cycles."""
    _labels(observations)
    if type(min_cycles) is not int or min_cycles < 2:
        raise ValueError('at least two cycles are required')
    for p in range(1, len(observations)//min_cycles+1):
        if all(observations[i] == observations[i-p] for i in range(p,len(observations))):
            return observations[:p]
    return None


class CheckedPeriod:
    """Emit a hypothesis before seeing a symbol. First disagreement invalidates it."""
    def __init__(self, observations, min_cycles=2):
        self.pattern = fit(observations, min_cycles)
        self.index = len(observations)
        self.mismatch = None
        self.checked = 0

    def predict(self):
        if self.pattern is None or self.mismatch is not None:
            return None
        return self.pattern[self.index % len(self.pattern)]

    def advance(self, observed=None):
        if observed is not None:
            _labels([observed])
        prediction = self.predict()
        if prediction is not None and observed is not None:
            self.checked += 1
            if observed != prediction:
                self.mismatch = (self.index,prediction,observed)
        self.index += 1
