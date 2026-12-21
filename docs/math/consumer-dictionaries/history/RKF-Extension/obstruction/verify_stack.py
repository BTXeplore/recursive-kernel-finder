"""Direct experiment proposed by the original RKF unification conversation."""
from sympy import Matrix, Rational, eye, ones
from verify_triangle import data

edges = {(1,2):tuple(range(8)), (2,3):(0,1,2,3,5,4,7,6), (1,3):(0,1,2,3,5,4,6,7)}
def edge(x,y):
    return data(edges[min(x,y),max(x,y)],x<y)

def four(x,y,G):
    # Keep column order fixed by X even when the centre edge changes.
    cols = [edge(x,b) for b in (1,2,3) if b!=x]
    rows = [edge(a,y) for a in (1,2,3) if a!=y]
    return Matrix.vstack(*[Matrix.hstack(*[K*G*J-(eye(8)-K)*(eye(8)-J)
                           for _,_,_,J,_ in cols]) for _,_,K,_,_ in rows])
for G in [eye(8),eye(8)+Rational(2,9)*(ones(8)+eye(8))**2]:
    for X in (1,2,3):
        A,B=[four(X,Y,G) for Y in (1,2,3) if Y!=X]
        stack=A.col_join(B).rank()
        print("X =",X,"separate",A.rank(),B.rank(),"stack",stack)
        assert stack==[9,10,9][X-1]
        if X==2:
            assert [A.rank(),B.rank()]==[7,7]
print("PASS: stacking coefficient matrices only, no common rank budget assumed")
