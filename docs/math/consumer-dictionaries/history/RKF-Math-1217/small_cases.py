"""Two small checks that separate visible information from multiplication costs.
Run with Python 3.10+ and the standard library.
"""
from itertools import product


def quotient():
    states = list(product(range(8), repeat=2))
    def observe(x):
        a,b = x
        return (a+3*b) % 8, (3*a+b) % 8
    obs = [observe(x) for x in states]
    act = [states.index((a,0)) for a,b in states]
    traces = [(y,obs[z]) for y,z in zip(obs,act)]
    assert len(set(obs)) == 8 and len(set(traces)) == 64
    assert traces[0][0] == traces[states.index((5,1))][0]
    print("Z/8 counts", len(set(obs)), "->", len(set(traces)), "after one projection")


def f2_rank(outputs):
    # Encode the full 2 x 2 x outputs truth tensor in a bit mask.
    def pack(f):
        return sum(f(a,b,c) << (a+2*b+4*c)
                   for a,b,c in product(range(2),range(2),range(outputs)))
    target=pack(lambda i,j,z: int((i^j)==z))
    simple={pack(lambda i,j,z: (x>>i)&(y>>j)&(w>>z)&1)
            for x,y,w in product(range(1,4),range(1,4),range(1,1<<outputs))}
    space={0}
    for r in range(1,4):
        space |= {old^p for old in space for p in simple}
        if target in space:
            return r
    raise AssertionError("rank exceeded 3")


def lifted():
    # Two products and a single exact right shift solve both readouts.
    probes=set()
    for a,b,c,d in product(range(2),repeat=4):
        p=(a+b)*(c+d)
        m=(a-b)*(c-d)
        assert (p+m)%2 == (p-m)%2 == 0
        assert ((p+m)%4//2,(p-m)%4//2) == ((a*c+b*d)%2,(a*d+b*c)%2)
        if c==d==0:
            probes.add(tuple((a*x+b*y)%2 for x,y in product(range(2), repeat=2)))
    assert len(probes)==4
    ranks=[f2_rank(t) for t in (1,2)]
    assert ranks==[2,3]
    print("F2 native single/joint", ranks, "one guard bit single/joint [2, 2]")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    quotient()
    lifted()
