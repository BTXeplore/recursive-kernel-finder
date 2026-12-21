"""Exact rational tests of glue.md and gap.md. Requires SymPy."""
import sympy as s

def comm(a,b):
    return a*b-b*a

def base(l):
    # Visible Walsh labels 1,2,3. The hidden coordinate 0 is last.
    states = [1,2,3]+list(range(4,4+l))+[0]
    r = len(states)
    p0 = s.diag(*[int(x<4) for x in states])
    p1 = s.eye(r)-p0
    ds = [s.Matrix(r,r,lambda i,j:int(states[j]<4 and
                states[i]==(states[j]^a))) for a in (1,2,3)]
    w = s.Matrix(r,4,lambda i,j: (-1)**((states[i]&int(j)).bit_count())
                 if states[i]<4 else 0)
    assert w.rank()==4
    assert w*w.T==4*p0
    for a,d in enumerate(ds,1):
        assert d*w==w*s.diag(*[(-1)**((a&j).bit_count()) for j in range(4)])
    a,b,c = [d[:-1,:-1] for d in ds]
    k,l2 = comm(a,b),comm(a,c)
    ranks = (k.rank(),k.row_join(l2).rank(),k.col_join(l2).rank())
    assert ranks==(2,3,3)
    return [p0,p1]+ds

def linear_lift(core, a):
    n = a.rows
    free = s.symbols("x:"+str(2*n+1))
    x = a.row_join(s.Matrix(free[:n])).col_join(s.Matrix(1,n+1,free[n:]))
    eq = [v for d in core for v in comm(x,d)]
    mat,rhs = s.linear_eq_to_matrix(eq, free)
    assert mat.rank()==len(free)
    sol = s.linsolve((mat,rhs),free)
    return None if sol==s.EmptySet else x.subs(dict(zip(free,next(iter(sol)))))

def pair():
    core = base(2)
    x,y = [s.diag(s.zeros(3),b) for b in (s.diag(1,-1),s.Matrix([[0,1],[1,0]]))]
    u,v = [linear_lift(core,b) for b in (x,y)]
    assert u==s.diag(x,0) and v==s.diag(y,0)
    assert linear_lift(core, x+y)==u+v
    assert comm(u,v).rank()==2
    assert (u+v).charpoly().as_expr().factor()==s.Symbol('lambda')**4*(s.Symbol('lambda')**2-2)
    assert linear_lift(core,s.eye(5).elementary_row_op("n->n+km",row=0,row2=3,k=1)) is None
    assert comm(core[2][:-1,:-1]+x,core[3][:-1,:-1]+y).rank()==4
    print("PASS saturated anchors, unique lifts, inconsistent linear system, cross obstruction")

def shear(h,d,q):
    m = (d+1)*h
    core = base(m)
    tags = [s.Matrix([i**j for i in range(1,d+1)]) for j in range(q)]
    # Dense Vandermonde columns.
    maps = [s.kronecker_product(z,s.eye(h)) for z in tags]
    I = s.eye(m)
    P,Q = I[:,:h],I[:,h:]
    N = [Q*b*P.T for b in maps]
    assert all(x*y==s.zeros(m) for x in N for y in N)
    assert s.Matrix.hstack(*maps).rank()==q*h
    cols = [s.diag(s.zeros(3),x) for x in N]
    assert all(comm(x,b[:-1,:-1]).is_zero_matrix for x in cols for b in core)
    # Verify a common rank-one list, each item has nonzero pivot weight.
    adj = P - sum([Q*b for b in maps],s.zeros(m,h))
    left = s.Matrix.hstack(adj,Q,*[Q*b for b in maps])
    right = s.Matrix.hstack(P,Q,*([P]*q))
    assert left.cols==m+q*h and left*right.T==I
    for i,b in enumerate(N):
        sl = slice(m+i*h,m+(i+1)*h)
        assert left[:,sl]*right[:,sl].T==b
    # Eliminate right Q, then left P with arbitrary sample rational coefficients.
    coeff=lambda i,j:s.Rational((3*i+5*j)%11-5,i+j+1)
    D=s.Matrix.vstack(s.eye(3+h),s.Matrix(d*h,3+h,coeff))
    R=s.eye(m+3)[:,list(range(3))+list(range(3+h,m+3))].T
    R[:,3:3+h]=s.Matrix(3+d*h,h,coeff)
    proj = [R*b[:-1,:-1]*D for b in core]
    for b,z in zip(core[2:],proj[2:]):
        assert z[:3,:3]==b[:3,:3] and z[3:,:].is_zero_matrix
    flat=s.Matrix.hstack(*[R*x*D for x in cols])
    assert flat[:3,:].is_zero_matrix and flat[:,3:].rank()==q*h
    print("PASS shear h,d,q =",h,d,q,"exact count by proved formula",4+m+q*h)

if __name__=="__main__":
    pair()
    for q in (1,2,3,4):
        shear(2,4,q)
