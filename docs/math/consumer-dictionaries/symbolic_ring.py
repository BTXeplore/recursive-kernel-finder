"""Online strategy for the directed ring G_r, using only integer arithmetic."""

from fractions import Fraction


class Controller:
    """Start a play at (0, "C", 0) and supply one revealed vertex per step.

    With q=None every main step updates the line. For integer or Fraction
    q >= 5, the range of exits is a minimum dictionary at tolerance 1/q.
    The longest layers come first to minimize the worst price for every
    horizon among such dictionaries. See deadlines.zh.md for the proof.
    """

    __slots__ = ("r", "L", "a", "layer", "limit", "depth",
                 "m", "b0", "d", "zd", "_kind", "_bit")

    def __init__(self, r, q=None):
        if type(r) is not int:
            raise TypeError("r must be an integer")
        if r < 2:
            raise ValueError("r must be at least 2")
        self.r = r
        self.L, self.a = None, 0
        if q is not None:
            if type(q) not in (int, Fraction):
                raise TypeError("q must be an integer, a Fraction or None")
            if q < 5:
                raise ValueError("q must be at least 5")
            # -numerator = -ceil(q) * denominator + gap
            neg_L, gap = divmod(-q.numerator, q.denominator)
            self.L = -neg_L
            self.a = r * gap // q.denominator

        self._kind = self._bit = None
        self._enter(0)

    def worst_price(self, h):
        """Optimal worst price from an empty cache, independent of play so far."""
        if type(h) is not int:
            raise TypeError("h must be an integer")
        if h < 0:
            raise ValueError("h must be nonnegative")
        if not h:
            return 0
        if self.L is None:
            return h + 2
        turns, tail = divmod(h, self.r * self.L - self.a)
        long_count = self.r - self.a
        long_span = long_count * self.L
        if tail <= long_span:
            extra = tail // self.L
        else:
            extra = long_count + (tail - long_span) // (self.L - 1)
        return h + 2 + turns * self.r + extra

    def _enter(self, i):
        self.layer = i
        self.limit = None if self.L is None else self.L - 3 - (i >= self.r - self.a)
        self.depth = 0
        self.m, self.b0, self.d, self.zd = 0, 0, 1, i

    def _next_layer(self):
        j = self.layer + 1
        return 0 if j == self.r else j

    def _legal(self, i, kind, b):
        if type(i) is not int or type(kind) is not str:
            return False
        if type(b) is not int or b not in (0, 1):
            return False
        prev = self._kind
        if prev is None:
            return (i, kind, b) == (0, "C", 0)
        if prev == "C":
            return i == self.layer and kind in ("C", "A")
        if prev in ("A", "B"):
            other = "B" if prev == "A" else "A"
            check = kind == "G" + prev and b == self._bit
            return i == self.layer and (kind == other or check)
        return ((i, kind, b) == (self.layer, prev, self._bit) or
                (i, kind, b) == (self._next_layer(), "C", 0))

    def _update(self, kind, b):
        # Join the hit at x on d*y = m*x + b0 to the guard (xg, b).
        x, xg = (b, 6) if kind == "A" else (5 - b, -1)
        delta = xg - x
        rise = b * self.d - self.m * x - self.b0
        self.m = rise if delta > 0 else -rise
        self.d *= abs(delta)
        self.zd *= abs(delta)  # Maintain i*d without a large product.
        self.b0 = b * self.d - self.m * xg
        self.depth += 1

    def step(self, vertex):
        """Consume (layer, kind, bit) and return two points spanning the dual exit.

        Each integer row (X, Y, Z, D) represents (X/D, Y/D, Z/D) with D > 0.
        An invalid vertex raises ValueError without changing the state.
        """
        if (not isinstance(vertex, tuple) or len(vertex) != 3
                or not self._legal(*vertex)):
            raise ValueError("expected the root or a legal successor in G_r")
        i, kind, b = vertex
        if i != self.layer:  # Only a guard-to-entry edge advances the ring.
            self._enter(i)
        self._kind, self._bit = kind, b

        if kind in ("GA", "GB"):
            xg = 6 if kind == "GA" else -1
            return (xg, b, i, 1), (2, 0, self._next_layer(), 1)
        if kind != "C" and (self.limit is None or self.depth < self.limit):
            self._update(kind, b)
        # Entry, updated and frozen lines all use the points at x = 0, 1.
        return ((0, self.b0, self.zd, self.d),
                (self.d, self.b0 + self.m, self.zd, self.d))
