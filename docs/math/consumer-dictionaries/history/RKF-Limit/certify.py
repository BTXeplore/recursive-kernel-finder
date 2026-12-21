"""Certificate for the XOR linear consumer family over Z/(2**32).
Inputs are sparse rows of (output_mask, integer_coefficient) pairs.
Numbering starts at bit zero. Standard library only, Python 3.10+.
"""
import json
from math import comb
from argparse import ArgumentParser
from bounds import bounds


def moment(k, row):
    v = 0
    for index, weight in row:
        if type(index) is not int or not (0 <= index < 1 << k):
            raise ValueError("output mask outside the k-bit cube")
        if type(weight) is not int:
            raise ValueError("coefficients must be integers")
        if weight % 2:
            v ^= 1 | (index << 1)
    return v


def positions(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length()-1
        mask ^= low


def reduce_row(pivots, v, used=0):
    while v:
        p = v.bit_length()-1
        if p not in pivots:
            break
        vec, cert = pivots[p]
        v ^= vec
        used ^= cert
    return v, used


def classify(k, rows):
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    moments = [moment(k, row) for row in rows]
    pivots = {}
    for i, vec in enumerate(moments):
        v, used = reduce_row(pivots, vec, 1 << i)
        if v:
            pivots[v.bit_length()-1] = (v, used)
    odd = next((i for i, v in enumerate(moments) if v & 1), None)
    directions = {}
    for i in range(k):
        v, used = reduce_row(pivots, 2 << i)
        if not v:
            ids = list(positions(used))
            check = 0
            for j in ids:
                check ^= moments[j]
            assert check == (2 << i)
            directions[i] = ids
    full = len(pivots) == k + 1
    assert full == (odd is not None and len(directions) == k)
    out = dict(moment_rank=len(pivots), odd_row=odd, full_left_quotient=odd is not None,
               zero_mass_unit_witnesses=directions, full_moment_span=full)
    # A finite rank test alone cannot certify convergence of a sequence.
    if odd is not None:
        n = sum(comb(k, j) for j in range(11))
        out.update(single=n, joint_lower=n, joint_upper=1 << k)
        if k >= 11:
            out['joint_upper'] = bounds(k)['joint_upper']
            for t in range(3, len(directions) + 1):
                hit = comb(k, 11) - sum(comb(t, j)*comb(k-t, 11-j) for j in range(3))
                den = t * (t-1)
                low = n + (hit+den-1)//den
                if low > out['joint_lower']:
                    out.update(joint_lower=low, clique_size=t)
    return out


def check():
    for k in range(1,5):
        full = 0
        for mask in range(1, 1 << (1 << k)):
            ms = list(positions(mask))
            info = classify(k, [[(i, 1)] for i in ms])
            span = {0}
            for i in ms:
                span |= {j ^ i ^ ms[0] for j in span}
            assert info['full_left_quotient']
            assert set(info['zero_mass_unit_witnesses']) == {i for i in range(k) if 1 << i in span}
            full += info['full_moment_span']
        print('k, full affine families', k, full)
    assert not classify(15, [[(1,1),(2,1)],[(5,2)]])['full_left_quotient']
    for k in (11,16,32,64,128):
        rows = [[((1 << i)-1,1)] for i in range(k+1)]
        info = classify(k, rows)
        assert info['full_moment_span']
        assert info['joint_lower'] == info['single'] + bounds(k)['clique_lower']
        assert info['joint_lower'] <= info['joint_upper']
        # Odd coefficients and even perturbations preserve the moment certificate.
        assert classify(k,[[(i,-3),(1,4)] for [(i,_)] in rows]) == info
    print('PASS: 65808 nonempty raw families, even rows and prefix witnesses')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--input', help='JSON object with keys k and rows')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    if args.check:
        if not __debug__:
            raise SystemExit("Enable assertions")
        check()
    else:
        problem = dict(k=11, rows=[[((1<<i)-1, 1)] for i in range(12)])
        if args.input:
            with open(args.input, encoding='utf8') as f:
                problem = json.load(f)
        print(json.dumps(classify(**problem), indent=2))
