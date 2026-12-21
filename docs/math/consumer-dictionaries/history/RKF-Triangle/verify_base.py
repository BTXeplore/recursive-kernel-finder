from itertools import product
from sympy import Matrix, diag, eye, Rational, zeros

def make(a,b,c,tau):
    s=a+b+c
    t=max(s%2,s-2*tau)
    n=[(s-2*j-t)//2 for j in [a,b,c]]
    assert min(n)>=0 and t+sum(n)<=tau and (s-t)%2==0
    kinds=[-1]*t+[v for v in range(3) for _ in range(n[v])]
    return kinds+[-2]*(tau-len(kinds))

def check(a,b,c,tau):
    m=tau+1
    r=m+tau
    T=[zeros(m,r) for _ in range(3)]
    d=[(-1)**i*(i+1) for i in range(m)]
    weights=[]
    for i,kind in enumerate(make(a,b,c,tau)):
        vals=[(1,0)]*3
        val=d[i]
        if kind==-1: vals=[(2,0),(Rational(1,2),Rational(3,2)),(Rational(1,2),Rational(1,2))]
        elif kind==-2:
            vals=[(1,1)]*3
            val=Rational(val,2)
        else: vals[kind]=(1,1)
        weights += [val,val]
        for j,(u,v) in enumerate(vals):
            T[j][i,2*i]=u
            T[j][i,2*i+1]=v
    for x in T: x[-1,-1]=1
    W=diag(*weights,d[-1])
    D=diag(*d)
    for j,expected in enumerate([a,b,c]):
        X,Y,Z=T[j],T[(j+1)%3],T[(j+2)%3]
        assert X*W*Y.T==D
        R=W*Y.T*D.inv()
        S=W*Z.T*D.inv()
        assert X*R==eye(m)==X*S and (R-S).rank()==expected
        assert (R*X-eye(r)).col_join(S*X-eye(r)).rank()==tau+expected

if __name__=='__main__':
    n=0
    for tau in range(8):
        for a,b,c in product(range(tau+1),repeat=3):
            if 2*max(a,b,c)>a+b+c: continue
            check(a,b,c,tau)
            n+=1
    print("PASS:",n,"simultaneous base triples, including (2,3,2) and (7,7,7) with tau=7")
