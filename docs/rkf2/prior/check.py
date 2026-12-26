"""Independent replay of aggregate synthetic timings. Python 3.10+, stdlib only."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from math import factorial, prod
from pathlib import Path
from statistics import correlation

ROOT = Path(__file__).resolve().parent
N, SPLIT, UNIT = 72, 30, 8000
MARGIN = 19200  # strict > 2.4 microseconds per replay
COLOUR = ('12301231223012210', '30123103223012301')
CAL = (range(8), range(5, 11))


def read(name, fields):
    with (ROOT / name).open(encoding='ascii', newline='') as f:
        rows = csv.reader(f)
        assert next(rows) == fields.split()
        for row in rows:
            assert len(row) == len(fields.split()) and all(v.isdecimal() for v in row)
            yield tuple(map(int, row))


def load():
    runs = list(read('rounds.csv', 'round condition notify_offset control_event control_wall control_submit'))
    assert [row[0] for row in runs] == list(range(N))
    panels = list(read('panels.csv', 'round segment slot event wall submit control_event control_wall control_submit'))
    assert [row[:3] for row in panels] == [(i,s,j) for i in range(N) for s in (0,1) for j in range(17)]
    assert all(min(v) == 0 for j in range(0,len(panels),17) for v in list(zip(*panels[j:j+17]))[3:])
    return runs, [tuple(row[3:] for row in panels[j:j+34]) for j in range(0,len(panels),34)]


def panel_test(panels, offset):
    """Fit event phase on calibration slots. Test wall on other slots."""
    labels, stats = [], [[0,0,0], [0,0,0]]
    for row in panels:
        pair = []
        for s in (0,1):
            segment = row[s*17:s*17+17]
            values = [[] for _ in range(4)]
            for j in CAL[s]:
                values[int(COLOUR[s][j])].append(segment[j][offset])
            means = [Fraction(sum(v),len(v)) for v in values]
            c = means.index(max(means))
            pair.append(c)
            held = [j for j in range(17) if j not in CAL[s]]
            low = min(segment[j][offset+1] for j in held)
            for j in held:
                actual = segment[j][offset+1] - low > MARGIN
                pred = int(COLOUR[s][j]) == c
                stats[s][0] += 1
                stats[s][1] += actual
                stats[s][2] += actual != pred
        labels.append(tuple(pair))
    return labels, stats


def freeze(prefix):
    """Pick the shortest exact period with at least two copies in the prefix."""
    for p in range(1,len(prefix)//2+1):
        if prefix[p:] == prefix[:-p]:
            return tuple(prefix[:p])
    return ()


def replay(seq):
    ring = freeze(seq[:SPLIT])
    assert ring
    prediction = [ring[t%len(ring)] for t in range(SPLIT,N)]
    hits = sum(x == y for x,y in zip(prediction,seq[SPLIT:]))
    return ring,hits


def ways(counter):
    return factorial(sum(counter.values())) // prod(factorial(n) for n in counter.values())


def count(labels, groups, lag, start, length):
    """Count whole sequences with length consecutive matches beginning at start."""
    cells = defaultdict(Counter)
    for g,y in zip(groups,labels):
        cells[g][y] += 1
    total = prod(ways(c) for c in cells.values())
    # All rows of one residue in the window must take a common label.
    classes = []
    for j in range(start,start+lag):
        req = Counter(groups[j:start+lag+length:lag])
        possible = [y for y in cells[groups[j]] if all(cells[g][y]>=n for g,n in req.items())]
        classes.append((req,possible))
    classes.sort(key=lambda pair: len(pair[1]))

    def search(index):
        if index == lag:
            return prod(ways(c) for c in cells.values())  # free rows outside this window
        req,possible = classes[index]
        found = 0
        for y in possible:
            if all(cells[g][y]>=n for g,n in req.items()):
                for g,n in req.items():
                    cells[g][y] -= n
                found += search(index+1)
                for g,n in req.items():
                    cells[g][y] += n
        return found
    return search(0),total


def scan(labels, groups, length):
    # For these particular data every feasible window has exactly one solution,
    # the observed ordering. Verify both conditions before claiming a union size.
    windows = feasible = 0
    for lag in range(1,N-length+1):
        for start in range(N-length-lag+1):
            windows += 1
            solutions,total = count(labels,groups,lag,start,length)
            if solutions:
                feasible += 1
                assert solutions == 1
                assert labels[start:start+length] == labels[start+lag:start+lag+length]
    assert feasible > 0
    print(f'{length} pairs, {feasible}/{windows} feasible windows, union tail = 1/{total}')
    return total


def main():
    if not __debug__:
        raise RuntimeError('Run without optimization to retain verification checks.')
    runs, panels = load()
    gaps = Counter(b[2]-a[2] for a,b in zip(runs,runs[1:]))
    print('Notification increments and counts:', dict(gaps))
    assert runs[0][2] == 0 and gaps == {50:71}
    phase, held = panel_test(panels,0)
    _, control = panel_test(panels,3)
    print('Held slots [count, slow, errors] by segment:', held, 'same-graph control:',control)
    assert held == [[648,152,0],[792,197,0]]
    assert sum(v[1] for v in control)==0 and sum(v[2] for v in control)==349
    ring,hits = replay(phase)
    print('Prefix phase ring:', *(''.join(map(str,part)) for part in zip(*ring)))
    print(f'Frozen suffix hits: {hits}/{N-SPLIT}')
    # A binary choice with no phase grouping.
    choice = [row[17+5][1] - row[17+6][1] > MARGIN for row in panels]
    flags, correct = replay(choice)
    print('Binary slow-choice residues:', [r for r,x in enumerate(flags) if x], 'suffix hits:',correct)
    assert len(ring)==len(flags)==15 and hits==correct==42
    names = ('event','wall','submit','control_event','control_wall','control_submit')
    for j,name in enumerate(names):
        flat = [v[j] for row in panels for v in row]
        print(f'{name} has {sum(x>MARGIN for x in flat)} slow, '
              f'fast max {max(x for x in flat if x<=MARGIN)/UNIT:g} us, '
              f'slow min {min((x/UNIT for x in flat if x>MARGIN),default="-")}')
        if j>=2:
            assert max(flat)<=MARGIN
    corr = []
    for col in (3,4,5):
        seq = [r[col] for r in runs]
        corr.append(round(correlation(seq[15:],seq[:-15]),6))
    print('Same-graph cross-round correlations at lag 15:',corr)
    # No colour, fitted phase, or forward choice is used in the randomization.
    labels = [tuple(v[0]>MARGIN for v in row) for row in panels]
    assert labels == [tuple(v[1]>MARGIN for v in row) for row in panels]
    assert len(set(labels)) == len(set(phase)) == len(set(zip(labels,phase))) == 9
    full = [p for p in range(1,N//2+1) if labels[p:] == labels[:-p]]
    print('Perfect lags through 36:',full)
    assert full == [15,30]
    groups = [r[1] for r in runs]
    assert Counter(Counter(groups).values()) == {1:20,2:20,3:4}
    print('Within-condition exchangeability')
    for length in (57,42):
        assert scan(labels,groups,length) == 21233664
    print('Separate adjacent-pair exchangeability sensitivity')
    assert scan(labels,[i//2 for i in range(N)],57) == 2**33
    print('All aggregate checks passed.')


if __name__ == '__main__':
    main()
