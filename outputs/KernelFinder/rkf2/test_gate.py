"""Compare the exact parametric policy with brute-force pointwise Bellman."""
from collections import defaultdict
from fractions import Fraction
import json
from random import Random
import unittest
if __package__:
    from .gate import compile_gate, decision, signature, compile_report
else:
    from gate import compile_gate, decision, signature, compile_report


def direct(rows, n, unlock, level=0):
    actions = [(0, "stay")]
    if level >= unlock:
        actions.append((sum(r["weight"]*r["gain"]*n for r in rows), "switch"))
    if level < len(rows[0]["signals"]):
        bins = defaultdict(list)
        for r in rows:
            bins[r["signals"][level]].append(r)
        cost = sum(r["weight"]*r["fees"][level] for r in rows)
        actions.append((sum(direct(b, n, unlock, level+1)[0] for b in bins.values())-cost, "probe"))
    return max(actions, key=lambda p:p[0])


def scenario(d, signals=(), fees=(), weight=1):
    return dict(gain=d, weight=weight, signals=list(signals), fees=list(fees))


class TestGate(unittest.TestCase):
    def test_free_signal_can_change_action_not_value(self):
        a = compile_gate([scenario(1)])
        b = compile_gate([scenario(2, ["fast"], [0]),scenario(-2, ["slow"], [0])],0)
        self.assertEqual(signature(a),signature(b))
        self.assertNotEqual(signature(a,True), signature(b,True))
        self.assertEqual(decision(b,1)["action"],"probe")
        self.assertEqual(decision(b,1,["slow"])["action"],"stay")

    def test_fee_sunk(self):
        rows = [scenario(1,["a"],[100]),scenario(300,["b"],[100])]
        t = compile_gate(rows)
        self.assertEqual(decision(t,1)["action"],"probe")
        self.assertEqual(decision(t,1,["a"])["action"],"switch")
        self.assertFalse(decision(t,1,["never"])["known"])
        with self.assertRaises(ValueError):decision(t,0,["a"])

    def test_not_perfect_information(self):
        t = compile_gate([scenario(10,["unknown"],[1]),scenario(-10,["unknown"],[1])])
        self.assertEqual(decision(t,10**20)["action"],"stay")

    def test_tie(self):
        t = compile_gate([scenario(300,["win"],[3000])])
        self.assertEqual(decision(t,10)["action"],"stay")
        self.assertEqual(decision(t,11)["action"],"probe")
        self.assertEqual(signature(t)["differences"],[[1,0,1],[11,300,1]])

    def test_late_branch(self):
        t = compile_gate([scenario(d,[tag,str(d)],[3,10]) for tag,d in
                         [("normal",-5),("normal",1),("slow",-1),("slow",8)]])
        self.assertEqual(decision(t,6,["normal"])["action"],"stay")
        self.assertEqual(decision(t,6,["slow"])["action"],"probe")

    def test_roundtrip(self):
        x = compile_report([scenario(11,["ok"],[3])],8)
        self.assertEqual(json.loads(json.dumps(x)),x)

    def test_invalid(self):
        for x in [[],[scenario(0,[],[-1])],[scenario(True)],[scenario(1,weight=0)],
                  [scenario(0,[1],[0])],[scenario(1),scenario(1,["x"],[0])]]:
            with self.assertRaises(ValueError):compile_gate(x)
        with self.assertRaises(ValueError):compile_gate([scenario(5)],2)
        with self.assertRaises(ValueError):decision(compile_gate([scenario(4)]),-1)

    def test_random_exact_oracle(self):
        rng = Random(113)
        for _ in range(240):
            k = rng.randrange(5)
            unlock = rng.randrange(k+1)
            rows = [scenario(rng.randrange(-20,21),[str(rng.randrange(2)) for j in range(k)],
                             [rng.randrange(19) for j in range(k)],rng.randrange(1,5))
                    for j in range(rng.randrange(1,16))]
            t = compile_gate(rows,unlock)
            profile = signature(t,True)
            self.assertEqual(profile,signature(compile_gate(rows[::-1],unlock),True))
            for n in [*range(24),48,119,10**13]:
                v,a=direct(rows,n,unlock)
                y=Fraction(v,sum(r["weight"] for r in rows))
                d=decision(t,n)
                self.assertEqual((Fraction(*d["benefit_ns"]),d["action"]),(y,a))
                q=profile["differences"]
                reconstructed=sum(Fraction(p,r)*max(0,min(n+1,q[i+1][0] if i+1<len(q) else n+1)-s)
                                  for i,(s,p,r) in enumerate(q))
                self.assertEqual(reconstructed,y)
                self.assertEqual([b for h,b in profile["first_actions"] if h<=n][-1],a)

if __name__=="__main__":
    unittest.main()
