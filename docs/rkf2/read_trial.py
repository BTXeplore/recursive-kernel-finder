"""Replay a shift.py result archive using the standard library. Never extract code."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import statistics as stats
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shift
import phase_code


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def colors(pad, delta):
    return [((p >> 4) ^ (p >> 7)) & 3 for p in shift.positions(pad, delta)]


def validate_prices(prices, measure_seed, first):
    rng = random.Random(measure_seed)
    sets = iter(prices)
    result = {}
    require(len(prices) == 24, "wrong number of panels")
    for sham in (first, 1-first):
        events, walls, submits = [], [], []
        for rep in range(-2, 12):
            order = list(range(37))
            rng.shuffle(order)
            if rep < 0:
                continue
            flag, r, data = next(sets)
            require((sham, rep) == (flag, r) and order == [d[0] for d in data], "panel schedule")
            ev = r % 2 == 0
            for j, device, wall, submit in data:
                require(0 < submit <= wall and (device > 0 if ev else device == -1), "timing")
            data = sorted(data)
            if ev:
                events.append([d[1] for d in data])
            else:
                walls.append([d[2] for d in data])
                submits.append([d[3] for d in data])
        for name, vals in zip(("event", "wall", "submit"), (events, walls, submits)):
            result[sham, name] = [stats.median(col) / 4000 for col in zip(*vals)]
    return result


def routes(ledger, seed):
    require(len(ledger) == 192, "ledger length")
    tape = [[], [], []]
    for r, order in enumerate(shift.bill_order(seed)):
        for offset, tag in enumerate(order):
            rr, t, j, sample, total = ledger[3*r+offset]
            require((rr, t) == (r, tag), "block order")
            require(total > 0 and sample <= total and (sample > 0 if t else sample == 0), "block timing")
            tape[t].append((j, sample, total))
    costs = {}
    for t, (label, rows) in enumerate(zip("FDG", tape)):
        a = sum(x[1] for x in rows[:2])
        b = sum(x[1] for x in rows[2:4])
        test = (t == 1 or t == 2 and a > 7744000)
        change = test and a-b > 307200
        require([x[0] for x in rows] == [25]*2+[25+test]*2+[25+change]*60, "online action")
        if t:
            costs[label+"_trial"] = int(test)
            costs[label+"_change"] = int(change)
        for end in (16, 64):
            costs[label+str(64*end)] = sum(x[2] for x in rows[:end])
    return costs


def topology(report, pad, mode, delta):
    counts = {"target": [], "pad": []}
    for test, n, _ in shift.captures(pad, mode, delta):
        counts["target" if test else "pad"].append(n)
    seen = set()
    ids = {}
    for name, j, n, names, model, stream, note, seq, uniform in report["topology"]:
        require(j >= 0 and (name, j) not in seen and counts[name][j] == n, "capture")
        seen.add((name, j))
        require(seq and uniform and len(names) == 1, "task ids or type")
        if name == "target":
            found = re.fullmatch(r"NOTIFY_RECORD_(\d+)", note)
            if found:
                ids[j] = int(found.group(1))
    require(len(seen) == 47, "missing graph")
    if len(ids) == 37:
        base = min(ids.values())
        if "audit" in report:
            require([ids[j]-base for j, _ in report["audit"]] == list(range(37)), "first use order")
        return base
    return None


def rows(path):
    with tarfile.open(path, "r:xz") as archive:
        def get(name):
            file = archive.extractfile(name)
            require(file is not None, "missing file")
            return file.read()

        source = get("run.py").replace(b"\r\n", b"\n").rstrip()+b"\n"
        require(hashlib.sha256(source).hexdigest() ==
                "256c61a92748a6a0d3b2a932c2cc1c1905ab53f787d9082a4dcded0d5229ad4e", "source")
        require(json.loads(get("schedule.json")) == shift.design(), "schedule")
        last = 0
        for i, pad, mode, seed, measure, first, delta, kind in shift.design():
            idx, name, before, extra, main = json.loads(get("result%d.json" % i))
            role, start, end, report = main
            require((i, kind, "S") == (idx, name, role) and last <= before <= start < end, "timeline")
            last = end
            require(kind == "N" or start-before >= 7_000_000_000, "short pause")
            require((extra is None) == (kind in "NW"), "interruption")
            if extra is not None:
                require(extra[0] == kind and before <= extra[1] < extra[2] <= start, "insert timing")
                if kind in "CR":
                    topology(extra[3], pad, mode, delta)
            order = list(range(37))
            random.Random(seed).shuffle(order)
            require([j for j, _ in report["audit"]] == order, "audit schedule")
            require(len(report["capture_ns"]) == 37 and min(report["capture_ns"]) > 0
                    and min(dict(report["audit"]).values()) > 0, "fees")
            notify = topology(report, pad, mode, delta)
            prices = validate_prices(report["prices"], measure, first)
            yield i, notify, report, prices, routes(report["ledger"], seed)


def phase(c, y, group):
    means = [stats.mean(y[j] for j in group if c[j] == k) for k in range(4)]
    return max(range(4), key=means.__getitem__)


def local(c, state):
    return [c[j] == state for j in range(19, 24)]


def score(path):
    output, by, labels, chips = [], Counter(), [], Counter()
    previous = None
    for i, notify, report, prices, costs in rows(path):
        _, pad, mode, _, _, first, delta, kind = shift.design()[i]
        chips[report["soc"]] += 1
        c, unshifted = colors(pad, delta), colors(pad, 0)
        row = dict(i=i, insert=kind, shift=delta, pad=pad, mode=mode, sham_first=first,
                   step=notify-previous if previous is not None and notify is not None else "",
                   setup=report["capture_ns"][26], audit=dict(report["audit"])[26], **costs)
        previous = notify
        for key, vals in prices.items():
            sham, name = key
            pre = phase(c, vals, range(8))
            post = phase(c, vals, range(25,31))
            if not sham:
                row[name] = str(pre)+str(post)
            base = min(vals[19:24])
            truth = [x-base > 2.4 for x in vals[19:24]]
            for variant, pred in (("actual", local(c, post)), ("fixed",local(unshifted,post))):
                by[sham, name, delta, variant] += sum(x != y for x, y in zip(truth,pred))
            by[sham,name,delta,"peaks"] += sum(truth)
            if key == (0,"wall"):
                row["gap_us"] = round(vals[25]-vals[26], 6)
                row["slow"] = "".join(str(int(x)) for x in truth)
                row["pred"] = "".join(str(int(x)) for x in local(c, phase(c,prices[0,"event"],range(25,31))))
        actual = local(c,phase(c, prices[0,"event"], range(25,31)))
        fixed = local(unshifted,phase(c, prices[0,"event"], range(25,31)))
        labels.append((delta, actual, fixed, row["slow"]))
        output.append(row)

    print("chip", dict(chips))
    old = phase_code.freeze(phase_code.panel_test(phase_code.load()[1],0)[0][:30])
    schedule = "".join(r["insert"] for r in output[30:])
    prefix = [tuple(map(int,r["event"])) for r in output[:30]]
    anchored = next((k for k in range(15) if tuple(prefix) == phase_code.word(old, k, 30)), None)
    if any(r["event"] != r["wall"] for r in output[:30]):
        anchored = None
    print("secondary clock diagnostic", phase_code.diagnose(
        [r["gap_us"] for r in output], schedule, old, anchored))
    for key in ("event","wall","submit"):
        hits = sum(output[i][key] == output[i-15][key] for i in range(15,30))
        print("prefix", key, "lag-15", hits, "/15",
              "sham positive labels (all panels)", sum(by[1,key,s,"peaks"] for s in (0,16)))
    print("notification increments",dict(Counter((r["insert"],r["step"]) for r in output[1:])))
    for group in (0,16):
        held = [(a,b,list(map(int,y))) for s,a,b,y in labels[30:] if s == group]
        misses = [sum(sum(x != z for x,z in zip(row[v],row[2])) for row in held) for v in (0,1)]
        print("local suffix", group, "event to wall errors (actual/fixed)", misses, "of", 5*len(held))
    for tag in "GD":
        for count in ("1024","4096"):
            base = sum(r["F"+count] for r in output)
            diffs = [r["F"+count] - r[tag+count] for r in output]
            cold = [r["setup"]+r["audit"] for r in output]
            print(tag, count, "fixed ns",base,"net ns",sum(diffs),"worst ns",min(diffs),
                  "trials",sum(r[tag+"_trial"] for r in output),
                  "changes",sum(r[tag+"_change"] for r in output),
                  "wins",sum(x>0 for x in diffs),
                  "24-process blocks", [sum(diffs[k:k+24]) for k in range(0,72,24)],
                  "minus all setup+audit",sum(diffs)-sum(cold),
                  "minus triggered fees (sensitivity only)",
                  sum(diffs)-sum(x for x,r in zip(cold,output) if r[tag+"_trial"]))
    return output


if __name__ == "__main__":
    if len(sys.argv) not in (2,3):
        raise SystemExit("Usage: python read_trial.py raw.tar.xz [new.csv]")
    out = score(sys.argv[1])
    if len(sys.argv) == 3:
        with Path(sys.argv[2]).open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)
