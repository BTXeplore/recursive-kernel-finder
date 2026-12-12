"""Synthesize word-only programs via simple roots of a determinant pencil."""
from itertools import product
from instruction_lab.tensor_factors import Factor
from .pencil import det, witness_error
from .modular import lower

MOD = 1 << 32


def signed(value):
    return (value + MOD//2) % MOD - MOD//2


def word_error(row, terms):
    if (len(row) != 8 or any(type(x) is not int or abs(x)>1 for x in row)
            or any(len(v) != 2 or any(type(x) is not int or x != signed(x) for x in v)
                   for term in terms for v in (term.left,term.right,term.output))):
        return "invalid word factors or target"
    for k,i,j in product((0,1),repeat=3):
        got = sum(f.left[i]*f.right[j]*f.output[k] for f in terms)
        if (got-row[4*k+2*i+j])%MOD:
            return (i,j,k)
    return None


def lifted_pair(row):
    """Solve det(A + t B)=0 (or swap A,B) and invert a unit change of basis."""
    a,b = row[:4],row[4:]
    swap = det(b)%2==0
    if swap:
        a,b = b,a

    def matrix(t):
        return tuple(signed(x+t*y) for x,y in zip(a,b,strict=True))

    # Both roots must exist mod 2 and be simple. For a quadratic with
    # odd leading coefficient, roots 0 and 1 ensure both derivatives are odd.
    if det(b)%2==0 or det(matrix(0))%2 or det(matrix(1))%2:
        raise ValueError("two simple roots mod 2 required")

    def lift(t):
        for bit in range(1,32):
            if det(matrix(t)) & (1<<bit):
                t += 1<<bit
        if det(matrix(t))%MOD:
            raise ArithmeticError("root lift failed")
        return t

    u,v = lift(0),lift(1)
    inv = pow(v-u,-1,MOD)
    factors = []
    for t,w in ((u,(v,-1)),(v,(-u,1))):
        m = matrix(t)
        pivot = next((i for i,x in enumerate(m) if x%2),None)
        if pivot is None:
            raise ArithmeticError("matrix has no unit pivot")
        i,j = divmod(pivot,2)
        scale = pow(m[pivot],-1,MOD)
        left = (m[j],m[2+j])
        right = tuple(signed(m[2*i+r]*scale) for r in (0,1))
        output = tuple(signed(c*inv) for c in (reversed(w) if swap else w))
        factors.append(Factor(left,right,output))
    if word_error(row, factors) is not None:
        raise ArithmeticError("incorrect lifted program")
    return tuple(factors)


def word_program(row, integer):
    bound = lower(row,4)
    if len(integer) == bound:
        terms = integer
    elif len(integer)==3 and bound==2:
        terms = lifted_pair(row)
    else:
        raise ArithmeticError("no certified word program")
    if word_error(row,terms) is not None:
        raise ArithmeticError("word certificate failed")
    if len(integer)>bound and witness_error(row,terms) is None:
        raise ArithmeticError("integer lower bound contradicted")
    return terms


def cuts(row):
    """Choose a nonzero minor of least absolute value in each flattening."""
    result = []
    for axis in range(3):
        def at(k,i,j):
            pos = [i,j]
            pos.insert(axis,k)
            return row[4*pos[2]+2*pos[0]+pos[1]]
        options = []
        for i,j,u,v in product(range(2),repeat=4):
            value = at(0,i,j)*at(1,u,v)-at(1,i,j)*at(0,u,v)
            if value:
                options.append((abs(value),(i,j,u,v)))
        result.append(min(options,default=(0,(0,0,0,0))))
    return result
