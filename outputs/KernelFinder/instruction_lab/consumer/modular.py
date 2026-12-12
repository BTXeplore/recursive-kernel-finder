"""Independent product lower bounds via finite ring homomorphisms.

No determinant test, sign convention, or search-bank normalization is shared
with the synthesis engine. Integers descend to both fields. Words descend
to the four-element residue ring, which is not a field.
"""
from functools import lru_cache
from itertools import product
from operator import index


@lru_cache(maxsize=3)
def reachable(p):
    """All coefficient tensors modulo p reachable with <=1 and <=2 products."""
    if type(p) is not int or p not in (2,3,4):
        raise ValueError("expected modulus 2, 3 or 4")
    vectors = tuple(product(range(p), repeat=2))
    # Include the zero vector, so these are inclusive upper level sets.
    one = frozenset(tuple((u[i]*v[j]*w[k])%p for k,i,j in product(range(2), repeat=3))
                    for u,v,w in product(vectors, repeat=3))
    two = frozenset(tuple((a+b)%p for a,b in zip(x,y,strict=True)) for x,y in product(one,repeat=2))
    return one,two


def lower(row, p):
    one,two = reachable(p)
    row = tuple(index(c)%p for c in row)
    if len(row) != 8:
        raise ValueError("expected two 2x2 readouts")
    if not any(row):
        return 0
    if row in one:
        return 1
    if row in two:
        return 2
    # This is a lower bound. No search for three terms in this ring is needed.
    return 3


def certificate(row):
    mod2, mod3 = lower(row, 2), lower(row, 3)
    mod4 = lower(row,4)
    return {"mod2":mod2, "mod3":mod3, "mod4":mod4, "integer":max(mod2,mod3), "uint32":mod4}
