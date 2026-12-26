"""Metered finite-state planning for two execution alternatives, all times in ns."""
from statistics import median
if __package__:
    from .automerge import solve,verify
else:
    from automerge import solve,verify

def budget(n, first, per_call, *, estimate=1500, block=8, copies=6):
    """Spend only if prior potential savings cover other captures + all probes.
    first is an observed total setup quote for one complete implementation.
    The reserve covers CPU planning and fences. This is a policy, not a guarantee.
    """
    if n<0 or first<0 or per_call<=0 or estimate<0 or block<=0 or copies<=0:
        raise ValueError("invalid quote")
    fee=first+3*block*2*copies*per_call+2_000_000
    return dict(estimated_fee=fee,allowance=n*estimate,explore=n*estimate>=fee)

def encoding(g,r,tau,radius):
    if not g or len(g)!=len(r) or not g[0] or type(radius)!=int or radius<0 or type(tau)!=int or tau<0:
        raise ValueError("invalid tables or tolerances")
    width=len(g[0])
    if any(len(x)!=width or any(type(a)!=int or a<0 for a in x) for x in g+r):
        raise ValueError("rectangular nonnegative integer prices required")
    diff=[[a-b for a,b in zip(u,v)] for u,v in zip(g,r)]
    rows=list(diff)
    # A class admits one integer price per arm within radius iff max-min <= 2r.
    # Encode an inadmissible pair as a synthetic edge for the same exact solver.
    forbidden=[]
    for i in range(width):
        for j in range(i+1,width):
            mx,x=max((abs(v[i]-v[j]),x) for x,v in enumerate(g+r))
            if mx>2*radius:
                row=[0]*width
                row[i],row[j]=tau+1,-tau-1
                rows.append(row)
                forbidden.append([i,j,x,mx])
    return rows,forbidden

def reduce_state(g,r,tau=500,radius=1500):
    rows,forbidden=encoding(g,r,tau,radius)
    cert=solve(rows,tau)
    labels=cert['labels']
    classes=[ [j for j,v in enumerate(labels) if v==k] for k in range(max(labels)+1)]
    def fit(row):
        return [(min(row[j] for j in block)+max(row[j] for j in block))//2 for block in classes]
    prices=[fit(row) for row in g+r]
    return dict(labels=labels,actions=cert['actions'][:len(g)],prices=prices,
                radius=radius,tau=tau,edges=forbidden,proof=cert)

def validate_state(g,r,state):
    rows,forbidden=encoding(g,r,state['tau'],state['radius'])
    cert=state['proof']
    if not verify(rows,state['tau'],cert) or state['edges']!=forbidden:return False
    if state['labels']!=cert['labels'] or state['actions']!=cert['actions'][:len(g)]:return False
    prices=state['prices']
    if len(prices)!=2*len(g):return False
    return all(len(pred)==len(set(state['labels'])) and
               all(type(pred[k])==int and abs(row[j]-pred[k])<=state['radius']
                   for j,k in enumerate(state['labels']))
               for row,pred in zip(g+r,prices))

def changes(old,new):
    s=[];m=[]
    for i in range(len(new)):
        for j in range(i+1,len(new)):
            if old[i]==old[j] and new[i]!=new[j]:s.append([i,j])
            if old[i]!=old[j] and new[i]==new[j]:m.append([i,j])
    return dict(split=s,merge=m)

class Learner:
    def __init__(self,targets,contexts,*,tau=500,radius=1500):
        self.targets=targets
        self.contexts=contexts
        self.tau=tau;self.radius=radius
        self.rounds=[]
        self.labels=[0]*contexts
    def observe(self,quotes):
        # quotes: list of two rectangular tables, G then R.
        if len(quotes)!=2 or any(len(t)!=self.targets or any(len(row)!=self.contexts for row in t) for t in quotes):
            raise ValueError("bad observation shape")
        encoding(quotes[0],quotes[1],self.tau,self.radius)
        rounds=self.rounds+[quotes]
        fit=[[[round(median(s[a][x][j] for s in rounds)) for j in range(self.contexts)]
              for x in range(self.targets)] for a in range(2)]
        state=reduce_state(*fit,self.tau,self.radius)
        assert validate_state(*fit,state)
        event=dict(fit=fit,state=state,**changes(self.labels,state['labels']))
        self.rounds=rounds;self.labels=state['labels'].copy()
        return event
