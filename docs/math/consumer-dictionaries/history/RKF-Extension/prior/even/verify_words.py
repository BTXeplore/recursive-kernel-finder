"""Check the extended commutator of rational.md by noncommutative expansion.

Run with Python 3 and NumPy. NumPy only stores object arrays. All scalar
arithmetic uses integers and fractions.Fraction.

The coefficient slots are (epsilon, L_x, L_y, layer 9, auxiliary), paired
with (partial, B_x, B_y, layer 9, auxiliary). Splitting each of the first
four slots into its two halves gives 9 by 9 arrays. The eight blocks of
T_x, T_y are free letters. The diagonal blocks of N_x, N_y, P_x, P_y
commute only with each other. No dimension or random sample of a matrix
is used for these letters.

The only parameter denominator is c = 1 - gamma*d. Each entry of c times
the extended operator has degree at most 2 in d. The contraction in (6)
has degree at most 1. After multiplying the commutator by c**2 each word
has coefficient of degree at most 5. Six exact evaluations with c != 0
therefore suffice. The check starts after (6), so does not address the
rank cost of the replacement or the tensor congruences.
"""

from fractions import Fraction as F

import numpy as np


def normalize(word):
    """Sort each maximal string of diagonal letters between free letters."""
    out = []
    diagonal = []
    for letter in word:
        if letter.startswith("T"):
            out.extend(sorted(diagonal))
            diagonal.clear()
            out.append(letter)
        else:
            diagonal.append(letter)
    out.extend(sorted(diagonal))
    return tuple(out)


class Poly:
    """A sparse rational linear combination of normalized words."""

    __slots__ = ("terms",)

    def __init__(self, value=0):
        if isinstance(value, Poly):
            self.terms = value.terms
        elif isinstance(value, str):
            self.terms = {(value,): F(1)}
        elif isinstance(value, dict):
            self.terms = value
        else:
            self.terms = {(): F(value)} if value else {}

    def __bool__(self):
        return bool(self.terms)

    def __neg__(self):
        return Poly({word: -coef for word, coef in self.terms.items()})

    def __add__(self, other):
        result = dict(self.terms)
        for word, coef in Poly(other).terms.items():
            result[word] = result.get(word, 0) + coef
            if not result[word]:
                del result[word]
        return Poly(result)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        result = {}
        for word_a, coef_a in self.terms.items():
            for word_b, coef_b in Poly(other).terms.items():
                word = normalize(word_a + word_b)
                result[word] = result.get(word, 0) + coef_a * coef_b
                if not result[word]:
                    del result[word]
        return Poly(result)

    __rmul__ = __mul__

    def __repr__(self):
        return repr(self.terms)


def check(d):
    q, h = -8, -6
    alpha, gamma = F(-1, 3), F(-2, 9)
    c = 1 - gamma * d
    I = np.eye(2, dtype=object)
    E = np.array([[1], [1]], dtype=object)
    f = np.array([[0], [1]], dtype=object)
    H = np.array([[-1, 1]], dtype=object)
    v = np.array([[0, 1]], dtype=object)
    eps, sx, sy = slice(0, 2), slice(2, 4), slice(4, 6)
    lo, ext = slice(6, 8), slice(8, 9)

    def label(w, r):
        a, b = Poly("a" + w), Poly("b" + w)
        n_top, nu = Poly("m" + w), Poly("n" + w)
        P = np.diag([a, b]).astype(object)
        N = np.diag([n_top, nu]).astype(object)
        T = np.array(
            [[Poly(f"T{w}{i}{j}") for j in range(2)] for i in range(2)],
            dtype=object,
        )
        J = H @ T @ E
        tau = np.array([[b - a]], dtype=object) - gamma * J
        u = tau - np.array([[gamma / c * nu]], dtype=object)
        theta = np.array([[b - gamma**2 * d / c * nu]], dtype=object) - c * u

        # The extended operator (10), with h D_w handled in product().
        L = np.zeros((9, 9), dtype=object)
        L[r, eps] = 4 * alpha * (E @ v)
        L[eps, r] = 4 * alpha * (f @ H)
        L[eps, eps] = 4 * alpha * (f @ tau @ v)
        L[r, lo] = (q // 2) * I
        L[eps, lo] = (-gamma * q / 2) * (f @ H @ T)
        L[lo, r] = 2 * I
        L[lo, eps] = -2 * gamma * (T @ E @ v)
        L[lo, lo] = h * P + F(q, h) * T
        L[r, ext] = E
        L[eps, ext] = f @ u
        L[lo, ext] = alpha * (T @ E + f * nu * (1 / c))
        L[ext, r] = -8 * c * H
        L[ext, eps] = -8 * c * (u @ v)
        L[ext, lo] = -2 * q * alpha * (v * nu + c * (H @ T))
        L[ext, ext] = h * theta
        return L, P, N + T, T

    X, Px, Wx, Tx = label("x", sx)
    Y, Py, Wy, Ty = label("y", sy)
    # Equation (6). Only mixed products are needed.
    R = np.zeros((9, 9), dtype=object)
    R[6:, 6:] = np.eye(3, dtype=object)
    R[eps, eps] = d * I
    R[sx, eps] = R[eps, sx] = Wx
    R[sy, eps] = R[eps, sy] = Wy
    R[sx, sy] = -Px @ Ty - Tx @ Py
    R[sy, sx] = -Py @ Tx - Ty @ Px

    def product(X, P, Y, Q, s, t):
        # D_x epsilon = L_x + epsilon P_x. In the alternating sum use
        # D_x L_y = -L_x P_y after dropping a symmetric part by (2).
        A = np.zeros((9, 9), dtype=object)
        A[eps, eps], A[s, eps], A[s, t] = P, I, -Q
        # partial D_y = B_y + P_y partial, B_x D_y = -P_x B_y
        # modulo the transposed symmetric part. The D_x D_y terms cancel.
        B = np.zeros_like(A)
        B[eps, eps], B[eps, t], B[s, t] = Q, I, -P
        return X @ R @ Y + h * (A @ Y + X @ B)

    diff = product(X, Px, Y, Py, sx, sy) - product(Y, Py, X, Px, sy, sx)
    for (i, j), entry in np.ndenumerate(diff):
        if entry:
            raise AssertionError((d, i, j, entry))


if __name__ == "__main__":
    for d in range(6):
        check(d)
    print("PASS: every word coefficient in all 81 entries vanishes after (6)")
