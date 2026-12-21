"""Exact checks of the paired-matchings rank and the simultaneous star bound."""

import sympy as s


def incidence(order):
    n = len(order)
    b = n//2
    eye=s.eye(n)
    lo=eye[:,list(order[:b])]
    hi=eye[:,list(order[b:])]
    return lo+hi,(hi-lo).T,hi

def matchings(points):
    if not points:
        yield ()
        return
    for j in points[1:]:
        for rest in matchings(tuple(x for x in points if x!=points[0] and x!=j)):
            yield ((points[0],j),) + rest

def cycles(pairs1,pairs2):
    graph={}
    for x,y in pairs1+pairs2:
        graph.setdefault(x,[]).append(y)
        graph.setdefault(y,[]).append(x)
    todo=set(graph)
    lengths=[]
    while todo:
        before=len(todo)
        stack=[next(iter(todo))]
        while stack:
            u=stack.pop()
            if u in todo:
                todo.remove(u)
                stack.extend(graph[u])
        lengths.append((before-len(todo))//2)
    return sorted(lengths)

def test_pairs(n):
    b = n//2
    E,H,f=incidence(tuple(range(n)))
    I=s.eye(n)
    K=E*f.T
    J=f*H
    eps=s.ones(n)+I
    def R(P,Q):
        return P+Q-I+s.Rational(2,9)*P*eps.T*eps*Q
    F=R(K,J)
    assert F.rank()==b
    counts={}
    for pairs in matchings(tuple(range(n))):
        v,w=zip(*pairs)
        e,h,g=incidence(v+w)
        rho=F.row_join(R(K,g*e.T)).rank()
        lengths=cycles(tuple((z,z+b) for z in range(b)),pairs)
        assert rho == b+(H*h.T).rank()==n-sum(u%2==0 for u in lengths)
        counts[rho]=counts.get(rho,0)+1
    print('matching size',n,'rank: count',counts)

def test_star():
    X=s.eye(5).row_join(s.ones(5,1))
    Y=s.eye(5).row_join(s.Matrix([1,3,5,1,8]))
    Z=s.eye(5).row_join(s.Matrix([2,5,1,2,2]))
    u=s.ones(5,1)
    def norm(B,W):
        T=B.T*(X*s.diag(*(W.T*u))*B.T).inv()
        return s.diag(*(W.T*u))*T,[X*s.diag(*(W.T*z))*T for z in s.Matrix([[1,4,2],[2,3,5],[4,1,2],[2,1,1],[5,5,1]]).columnspace()]
    R,A=norm(Y,Z)
    S,B=norm(Z,Y)
    T=s.Matrix.hstack(*(R-S).nullspace())
    parts=[A[i]*Q[0]-Q[0]*A[i] for i in (1,2) for Q in (A,B)]
    full=s.Matrix.hstack(*parts)
    restricted=s.Matrix.hstack(*(C*T for C in parts))
    assert restricted.rank()<=4
    print('star n=5, r=6, t=2, full / restricted',full.rank(),restricted.rank())
if __name__=='__main__':
    for n in (4,6,8): test_pairs(n)
    test_star()
