"""Executable finite checks accompanying B/close.md."""
from itertools import product

def span(cols, goals):
    piv={}
    def reduce(x):
        while x and x.bit_length() in piv:
            x^=piv[x.bit_length()]
        return x
    for x in cols:
        x=reduce(x)
        if x: piv[x.bit_length()]=x
    return [i for i,y in enumerate(goals) if reduce(y)]

def case(s,p):
    g=len(s)
    verts=[(i,j) for i,m in enumerate(s) for j in range(1,m)]
    tree=[(v,((1 if v[0]==0 else 0),1)) for v in verts if v!=(0,1)] if p>=2 else []
    groups=tree if p>=2 else [(v,) for v in verts]
    a=p if p>=2 else 0
    q=a+len(groups)+1
    assert q==len(verts)+max(1,p)
    goals=[1<<j for j in range(q)]
    goals[-1]|=(1<<a)-1
    def obs(i,x,y):
        def cell(j,l):return (x>>j)&(y>>l)&1
        out=cell(0,0)<<i if i<a else 0
        assert i<a or cell(0,0)==0
        for u,vs in enumerate(groups):
            for l,j in vs:
                if i==l:
                    out^=(cell(0,0)^cell(j,j)^cell(0,j)^cell(j,0))<<(a+u)
        for j in range(1,s[i]):
            out^=cell(0,j)<<(q-1)
            if p>=2:
                out^=(cell(0,j)^cell(j,0))<<q
                assert all(cell(j,k)==0 for k in range(1,s[i]) if k!=j)
        return out
    for omit in range(q+1):
        edit={}
        if omit<a:edit[omit]=(1,'P')
        elif a<=omit<q-1:
            for u,(i,j) in enumerate(groups[omit-a]):
                edit[i]=(j,'U' if p>=2 and u==0 else 'V')
        cols=[]
        for i,m in enumerate(s):
            j,mode=edit.get(i,(-1,'C'))
            for l in range(1,m):
                if l!=j:cols.append(obs(i,1<<l,1<<l))
            if i<a and mode!='P':
                cols.append(1<<i)
            if j>0:
                x=(1<<j)|int(mode in ('P','V'))
                y=(1<<j)|int(mode in ('P','U'))
                cols.append(obs(i,x,y))
        if omit==q:cols.append(obs(0,3,3 if p>=2 else 2))
        assert span(cols,goals)==([omit] if omit<q else []),(s,p,omit)
    return q+1

N=0; cases=0
for g in range(1,5):
    for s in product(range(2,5),repeat=g):
        for p in range(g+1):
            N+=case(s,p)
            cases+=1
print(cases,N)
# Enumerate elementary zero-coordinate implication for arbitrary binary rank-one inputs.
total=0
for m in range(2,9):
    for x,y in product(range(1,1<<m),repeat=2):
        if ((x&1)&(y&1)) and ((x&y).bit_count()%2)!=1: continue
        if any((x>>i)&(y>>j)&1 for i in range(1,m) for j in range(1,m) if i!=j): continue
        d=(x&1)*((y>>1).bit_count()%2)
        r=(y&1)*((x>>1).bit_count()%2)
        if d!=r: continue
        assert d==0
        total+=1
print(total)
