"""Check measured prior bills. Replay only supported columns, with no imputation."""
from collections import Counter
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "outputs" / "KernelFinder"))
from rkf2.productive import run


def replay(rows, order=range(16)):
    """Use the measured default or explicitly observed challenger for that block."""
    times = []
    def clock():
        return times.pop(0) if times else 0

    def block(i, other):
        a = rows[i]
        if other and a["chosen"] != 26:
            raise ValueError("missing challenger observation")
        ns = a["chosen_ns" if other else "fixed_ns"]
        # Time translation preserves all elapsed times. No measured update fee.
        times.extend((cursor[0]+ns, cursor[0]+ns))
        cursor[0] += ns
        return 25+int(other)

    cursor = [0]
    def sample_clock():
        return clock() if times else cursor[0]

    return run(order, lambda i: block(i, False), lambda i: block(i, True),
               guard_ns=7744000, margin_ns=307200, clock=sample_clock)


def main():
    if not __debug__:
        raise RuntimeError("checks require assertions")
    with Path(__file__).with_name("bills.csv").open(encoding="ascii") as f:
        data = [{k:int(v) for k,v in rec.items()} for rec in csv.DictReader(f)]
    assert len(data) == 72*16
    fixed = chosen = calibration = 0
    for order, case in [(range(16), "forward"), (range(15,-1,-1), "reverse")]:
        balance, conditional, trials, switched = [], 0, [], []
        for i in range(72):
            rows = data[16*i:16*i+16]
            assert [(r["process"],r["block"]) for r in rows] == [(i,k) for k in range(16)]
            assert Counter(r["other_first"] for r in rows) == {0:8,1:8}
            assert len(set(r["chosen"] for r in rows)) == 1
            assert all(r["chosen"] in (25,26) and min(r["fixed_ns"],r["chosen_ns"])>0
                       and (r["cal_ns"]>0 if k==0 else r["cal_ns"]==0) for k,r in enumerate(rows))
            a = sum(r["fixed_ns"] for r in rows)
            if case == "forward":
                fixed += a
                chosen += sum(r["chosen_ns"] for r in rows)
                calibration += rows[0]["cal_ns"]
            try:
                result = replay(rows, order)
            except ValueError as e:
                if str(e) != "missing challenger observation":
                    raise
                balance.append(None)
                continue
            if result["explore"]:
                trials.append(i)
                conditional += rows[0]["cal_ns"]
            if result["selected"] == "challenger":
                switched.append(i)
            balance.append(a-result["total_ns"])
        print(case, "missing", balance.count(None), "trials", trials, "switch", switched)
        assert None not in balance, "cannot quote a complete replay"
        if None not in balance:
            print("offline replay, ns", sum(balance), "less historical calibration at triggers",
                  sum(balance)-conditional, "three chronological blocks",
                  [sum(balance[k:k+24]) for k in (0,24,48)])
            if case == "forward":
                assert sum(balance) == 36311490
    print("measured prior, ns", dict(fixed=fixed, chosen=chosen, calibration=calibration,
                                      net=fixed-chosen-calibration))
    assert (fixed,chosen,calibration) == (4294466250,4256764400,85211700)


if __name__ == "__main__":
    main()
