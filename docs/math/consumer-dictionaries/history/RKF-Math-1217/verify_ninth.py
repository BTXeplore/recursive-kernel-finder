"""Sparse symbolic checks for the degree-nine argument. Standard library only.
No model weights, no network. Do not use -O.
"""
from collections import Counter
from itertools import combinations, product
from math import comb
from verify_gap import column, Q, H, LAM, I, J, bounds


def expanded(left, right):
    """For (linear combination of rows) C_ij (combination of columns),
    calculate the unperturbed constant and the coefficients of lambda times
    F, G_i and G_j. Distinct ordered entries stay independent.
    """
    c = 0
    lin = Counter()
    for (x, u), (y, v) in product(left.items(), right.items()):
        for a,b,sign in [(I,J,1),(J,I,-1)]:
            weight = u*v*sign
            aa, bb = column(a,x), column(b,y)
            for row,f in aa.items():
                lin[b,row,y] += weight*f
                c += weight*f*Q**row.bit_count()*bb.get(row,0)
                for col,g in bb.items():
                    lin[0,row,col] -= weight*f*g
            for col,g in bb.items():
                lin[a,x,col] += weight*g
    assert c % (2*LAM) == 0
    assert all(f%2==0 for f in lin.values())
    return c//(2*LAM)%2, {key for key,f in lin.items() if f%4}


def check_local():
    assert H%4 == 2 and Q**11 == -2*LAM and 64-3*10 >= 34
    # Up to relabeling, a pair of outside subsets is determined by its
    # cardinalities and intersection. The last case needs 21 coordinates.
    n=0
    for over in range(10):
        u=511<<2
        v=511<<(2+9-over)
        z=1023<<(2+9-over)
        assert (u&v).bit_count()==over and (u&z).bit_count()==over
        p,q=u|I,u|J
        x={p:1,u:2}
        y={v|J:1,v:2}
        assert expanded(x,y)==(int(u==v), {(I,q,v|J),(J,p,v|I)})
        assert expanded(x,{z:1})==(0, {(I,q,z)})
        assert expanded({p:1},{z:1})==(0, {(J,p,z)})
        n+=3
    return n


def check_rows():
    # Enumerate all distances including disjoint sets. By symmetry this
    # covers the possible relative positions of an ordered row/column pair.
    row=frozenset(range(11))
    lost=[]
    for d in range(12):
        col=frozenset(range(d,d+11))
        full=Counter()
        clipped=Counter()
        for i,j in combinations(row,2):
            for a in (i,j):
                if a in col:
                    key=(a,row-{a},col-{a})
                    full[key]+=1
                    if {i,j}<=col:
                        clipped[key]+=1
        assert len(full)==11-d and all(v==10 for v in full.values())
        if any(v%2 for v in clipped.values()):
            lost.append(d)
    assert comb(11,2)%2==1
    assert lost==[1,3,5,7,9]
    return lost


def demo():
    # Give one explicit counterexample to projecting away outside columns.
    # Single G_0 entry corresponds to row {0..10}, column {0..9,11}.
    row=set(range(11))
    col=set(range(10))|{11}
    both=sum(0 in pair and set(pair)<=col for pair in combinations(row,2))
    only=sum(0 in pair for pair in combinations(row,2))
    assert both==9 and only==10
    print("One off-diagonal error appears", both, "times vs", only, "times")


def gap9(k):
    assert k>=11
    result=(comb(k-2,9)+219)//220
    assert comb(k,11)*220==4*comb(k,2)*comb(k-2,9)
    return result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    print("Local identities checked:",check_local())
    print("Distances with odd error multiplicity if columns are clipped:",check_rows())
    demo()
    print("k  single  degree9_gap  combined_lower")
    for k in (11,12,16,32,64,256,2048,4096):
        n,_,_,_,r = bounds(k)
        print(k,n,gap9(k),max(n+gap9(k),r))
