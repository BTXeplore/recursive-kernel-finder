"""Checks the second handoff with exact arithmetic. Python 3 and SymPy."""
from itertools import product
from math import gcd
from random import Random
import sympy as sp

I = sp.eye(2)
J = sp.Matrix([[0,1],[1,1]])
X = sp.Matrix([[1,0],[0,0]])
Y = sp.Matrix([[0,1],[0,0]])


def flatten(a):
    return a.reshape(a.rows*a.cols,1)


def rank2(m):
    b = [sum((int(v)&1)<<i for i,v in enumerate(row)) for row in m.tolist()]
    piv={}
    for u in b:
        while u:
            j=u.bit_length()-1
            if j not in piv:
                piv[j]=u
                break
            u ^= piv[j]
    return len(piv)


def small():
    assert abs(sp.Matrix.hstack(*map(flatten,[I,J,X,Y])).det())==1
    assert all((x*x-x-1)%2 for x in (0,1))
    count=0
    for x,y in product(range(-7,8),repeat=2):
        g=gcd(x,y)
        u,v=(x//g,y//g) if g else (1,0)
        H=sp.Matrix([[v,u+v],[-u,-v]])
        assert H.det()%2==1
        rs=[Y,Y.T,sp.Matrix([[1,-1],[1,-1]])]
        for B in (I,J,x*X+y*Y):
            a,c,d,b=list(H*B)
            assert a+b==0
            weights=[c+a,d-a,a]
            num=sum((w*H.adjugate()*R for w,R in zip(weights,rs)),sp.zeros(2))
            assert num == H.det()*B
            for w in (1,4,32):
                L=1<<w
                assert not any(int(v)%L for v in num*pow(int(H.det()),-1,L)-B)
                count+=1
    # All subsets of the nine nonzero pure matrices over F2.
    vectors=[sp.Matrix(v) for v in [(1,0),(0,1),(1,1)]]
    atoms=[flatten(x*y.T) for x in vectors for y in vectors]
    def cost(mats):
        from itertools import combinations
        for r in range(1,5):
            for cols in combinations(atoms,r):
                if rank2(sp.Matrix.hstack(*cols,*map(flatten,mats)))==r:
                    return r
        raise AssertionError
    assert cost([I,J])==3 and cost([I,J,X,Y])==4
    assert all(cost([I,J,T])==3 for T in (X,Y,X+Y))
    print("PASS",count,"coefficient checks and complete binary dictionary enumeration")


def comm(a,b):
    return a*b-b*a


def blocks():
    u=sp.ones(5,1)
    v=sp.Matrix([1,1,1,-1,-1])
    p=(sp.eye(5)-u*v.T)[:4,:]
    q=sp.eye(4).col_join(v[:4,:].T)
    assert p*q==sp.eye(4) and q*p==sp.eye(5)-u*v.T
    anchor=[p[:,i]*q[i,:] for i in range(3)]
    for t in (1,2,3):
        for d in (1,2,4):
            a,b,c=[sp.diag(*([z]*t),sp.zeros(2*d)) for z in anchor]
            z=sp.diag(sp.zeros(4*t),*([J]*d))
            assert comm(a,z).is_zero_matrix and comm(b,z).is_zero_matrix
            ks=[comm(i,j) for i,j in ((a,b),(a,c),(b,c))]
            for rk in (lambda m: m.rank(),rank2):
                assert rk(ks[0])==2*t
                assert rk(sp.Matrix.hstack(*ks))==3*t
                assert rk(sp.Matrix.vstack(*ks))==3*t
            f=z*z-z-sp.eye(z.rows)
            assert z.rows-f.rank()==2*d
    print("PASS 9 block families over Q and F2, irreducible multiplicities 1, 2, 4")


def inequality():
    # Directly test the block-rank argument with random rectangular factors.
    rng=Random(37)
    for _ in range(100):
        n,s=rng.randint(2,7),rng.randint(1,4)
        R=lambda i,j: sp.Matrix(i,j,lambda a,b:rng.choice([0,0,0,-1,1]))
        A,B,Z=[R(n,s) for _ in range(3)]
        a,b,z=[R(s,n) for _ in range(3)]
        if rng.randrange(3)==0:
            Z,z=A,a
        k=B*a-A*b
        x=Z*a-A*z
        y=Z*b-B*z
        for rk in (lambda m:m.rank(),rank2):
            delta=2*s-rk(k)
            l,j=rk(x.row_join(y)),rk(x.col_join(y))
            assert 2*rk(z)-delta<=rk(Z)+l
            assert 2*rk(Z)-delta<=rk(z)+j
            assert 3*min(rk(Z),rk(z))<=3*delta+min(2*l+j,l+2*j)
    print("PASS 200 rectangular rank tests")


if __name__=="__main__":
    small()
    blocks()
    inequality()
