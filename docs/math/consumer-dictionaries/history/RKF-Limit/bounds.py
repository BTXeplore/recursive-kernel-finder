"""Finite k cost bounds. Counts are integers. No limiting estimate is used."""
from argparse import ArgumentParser
from math import comb


def bounds(k):
    if k < 11:
        raise ValueError("Choose k >= 11")
    n = sum(comb(k, j) for j in range(11))
    m = comb(k, 9)
    high = min(1 << k, sum(comb(k, j) * comb(12-j, 2) for j in range(11)) - m + m % 2)
    lean = (comb(k-2, 9) + 219) // 220
    lower78 = max(comb(k-4, 7), (9*comb(k-2, 9) + k + 15) // (k+16))
    def clique(t):
        # Count the complement: at most two vertices in the clique.
        hit = comb(k, 11) - sum(comb(t, j) * comb(k-t, 11-j) for j in range(3))
        return (hit + t*(t-1) - 1) // (t*(t-1))
    lower_clique, t = max((clique(t), t) for t in range(3, k+1))
    low = max(lean, lower78, lower_clique)
    assert low <= high - n
    return dict(k=k, single=n, ninth_lower=lean, lower78=lower78, best_t=t,
                clique_lower=lower_clique, gap_lower=low, gap_upper=high-n,
                joint_lower=low+n, joint_upper=high, M=m)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('k', type=int, nargs='*', default=[11, 12, 32, 64, 128, 256, 512])
    for size in parser.parse_args().k:
        print(bounds(size))
