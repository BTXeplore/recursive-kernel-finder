"""In-memory fixtures for the reader. All prices here are synthetic."""
import contextlib
import io
import json
from pathlib import Path
import random
import sys
import tarfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase_code as pc
import read_trial as rd
import shift


def ledger(seed):
    data = []
    for i, order in enumerate(shift.bill_order(seed)):
        for t in order:
            j = 26 if t and i >= 2 else 25
            ns = 4000000 if j == 25 else 3500000
            data.append([i,t,j,ns if t else 0,ns+3])
    return data


def fixture():
    # An uncompressed, in-memory collection of reports, with no driver calls.
    blobs = {"run.py": HERE.joinpath("shift.py").read_bytes(),
             "schedule.json": json.dumps(shift.design()).encode()}
    labels = list(zip(map(int,"230010113000210"), map(int,"102303202300132")))
    step = 0
    for i, pad, mode, seed, measure, first, delta, kind in shift.design():
        offset = 20_000_000_000*i
        step += int(kind in "CR")
        pre, post = labels[step%15]
        step += 1
        order = list(range(37))
        random.Random(seed).shuffle(order)
        topo = []
        count = [0,0]
        for is_target, n, add in shift.captures(pad,mode,delta):
            j = count[is_target]
            count[is_target] += 1
            note = f"NOTIFY_RECORD_{i*50+order.index(j)}" if is_target else ""
            topo.append(["target" if is_target else "pad",j,n,[["add" if add else "mul"]],
                         0,0,note,True,True])
        colors = rd.colors(pad,delta)
        rng = random.Random(measure)
        prices = []
        for sham in (first,1-first):
            for rep in range(-2,12):
                js = list(range(37))
                rng.shuffle(js)
                if rep < 0:
                    continue
                data = []
                for j in js:
                    is_slow = not sham and colors[j] == (pre if j < 18 else post)
                    ns = 220000 + int(is_slow)*20000
                    data.append([j, ns if rep%2==0 else -1,ns+3000,1000])
                prices.append([sham,rep,data])
        report = dict(soc="simulated", prices=prices, capture_ns=[100]*37,
                      audit=[[j,50] for j in order], ledger=ledger(seed), topology=topo)
        extra = None if kind in "NW" else [kind,offset,offset+100,{"topology":topo}]
        main = ["S",offset+(0 if kind=="N" else 7_000_000_000),offset+9_000_000_000,report]
        blobs[f"result{i}.json"] = json.dumps([i,kind,offset,extra,main]).encode()

    class Archive:
        def extractfile(self, name):
            return io.BytesIO(blobs[name])

    return contextlib.nullcontext(Archive())


class ReaderTests(unittest.TestCase):
    def test_synthetic(self):
        from unittest.mock import patch
        log = io.StringIO()
        with patch.object(tarfile,"open",return_value=fixture()), contextlib.redirect_stdout(log):
            rows = rd.score("simulated")
        self.assertIn("'extra_step': 'CR'", log.getvalue())
        self.assertTrue(all(r["pred"] == r["slow"] for r in rows))
        self.assertEqual(rows[0]["F1024"]-rows[0]["G1024"],7_000_000)

    def test_bad_choice(self):
        data = ledger(11)
        next(r for r in data if r[:2]==[4,2])[2]=25
        with self.assertRaises(ValueError):
            rd.routes(data,11)

    def test_reject_missing_prefix(self):
        self.assertEqual(pc.diagnose([0]*72,"N"*42,[(1,0)]*15,None)["status"],
                         "prefix rejected")


if __name__ == "__main__":
    unittest.main()
