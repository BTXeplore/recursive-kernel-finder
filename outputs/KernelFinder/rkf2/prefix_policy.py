"""Use an orthogonal schedule on actual requests. Only the relative prices are identifiable."""
from statistics import median
if __package__:
    from .automerge import solve,verify
    from .adaptive import changes
else:
    from automerge import solve,verify
    from adaptive import changes

def design(t):
    # +1 for g; six nonconstant columns in the order-8 Walsh matrix.
    if type(t)!=int or t not in range(8):raise ValueError("invalid design row")
    return [["r" if (t & (3*x+j+1)).bit_count()%2 else "g" for j in range(3)] for x in range(2)]

def fit(samples,counts,tau=500):
    """samples hold rounds of eight complete positive wall times, indexed by design row."""
    if not samples or any(len(v)!=8 or any(type(t)!=int or t<=0 for t in v) for v in samples):
        raise ValueError('eight measured ns per round required')
    if len(counts)!=2 or any(len(v)!=3 or any(type(c)!=int or c<=0 for c in v) for v in counts):
        raise ValueError('two targets by three slots with positive integer weights')
    if type(tau)!=int or tau<0:raise ValueError('invalid loss budget')
    times=[median(q) for q in zip(*samples)]
    table=[[round(sum(v*(1 if design(t)[x][j]=='g' else -1) for t,v in enumerate(times))/(4*counts[x][j]))
            for j in range(3)] for x in range(2)]
    cert=solve(table,tau)
    assert verify(table,tau,cert)
    policy=[[row[l] for l in cert['labels']] for row in cert['actions']]
    def predict(p):
        return sum(times)/8+sum((1 if p[x][j]=='g' else -1)*table[x][j]*counts[x][j]/2
                                for x in range(2) for j in range(3))
    error=max(abs(predict(design(t))-v) for t,v in enumerate(times))
    return dict(diff=table,cert=cert,policy=policy,period_ns=round(predict(policy)),max_residual_ns=round(error))
