"""Offline checks for exact minimization, repricing and evidence replacement."""
import json
from random import Random
import unittest
from copy import deepcopy
if __package__:
    from .adaptive import Learner,budget,reduce_state,validate_state
    from .test_automerge import partitions
else:
    from adaptive import Learner,budget,reduce_state,validate_state
    from test_automerge import partitions

class TestAdaptive(unittest.TestCase):
    def test_rebuild(self):
        learner=Learner(1,3,tau=100,radius=500)
        q=[[[1000,1000,1000]],[[700,1300,1000]]]
        first=learner.observe(q)
        self.assertIn([0,1],first['split'])
        self.assertEqual(len(first['split']),2)
        self.assertEqual(len(set(first['state']['labels'])),2)
        clone=json.loads(json.dumps(first['state']))
        self.assertTrue(validate_state(*q,clone))
        second=learner.observe(q[::-1])
        self.assertEqual(second['state']['labels'],[0,0,0])
        self.assertIn([0,1],second['merge'])
        self.assertEqual(second['state']['actions'],[['g']])
    def test_price_only(self):
        g,r=[[1,5,3]],[[2,6,4]]
        a=reduce_state(g,r,0,1)
        self.assertEqual(len(set(a['labels'])),2)
        self.assertEqual(a['actions'],[['g','g']])
        self.assertTrue(validate_state(g,r,a))
        self.assertEqual(reduce_state(g,r,0,2)['labels'],[0,0,0])
        forged=deepcopy(a);forged['prices'][0][0]=15
        self.assertFalse(validate_state(g,r,forged))
    def test_tau_inclusive_and_witness(self):
        g=[[11,9],[20,23]];r=[[9,11],[22,21]]
        self.assertEqual(reduce_state(g,r,2,10)['labels'],[0,0])
        s=reduce_state(g,r,1,10)
        self.assertEqual(s['labels'],[0,1])
        s['proof']['witnesses'][0]['loss']=3
        self.assertFalse(validate_state(g,r,s))
    def test_both_actions(self):
        a=reduce_state([[15,15],[11,10]],[[11,10],[15,16]],1,1)
        self.assertEqual(a['labels'],[0,0])
        self.assertEqual(a['actions'],[['r'],['g']])
    def test_exact_small_tables(self):
        rng=Random(511)
        for n in range(1,7):
            for _ in range(16):
                g,r=[[[rng.randrange(9) for j in range(n)] for x in range(2)] for a in range(2)]
                tau,rad=rng.randrange(4),rng.randrange(5)
                cert=reduce_state(g,r,tau,rad)
                def legal(labels):
                    for c in set(labels):
                        v=[i for i,x in enumerate(labels) if x==c]
                        for row in g+r:
                            if max(row[i] for i in v)-min(row[i] for i in v)>2*rad:return False
                        for a,b in zip(g,r):
                            if not any(all(s*(a[i]-b[i])<=tau for i in v) for s in (1,-1)):return False
                    return True
                opt=min(len(set(p)) for p in partitions(n) if legal(p))
                self.assertEqual(opt,len(set(cert['labels'])))
                self.assertTrue(validate_state(g,r,cert))
    def test_budget(self):
        self.assertFalse(budget(10,100,10)['explore'])
        self.assertTrue(budget(2000,100,10)['explore'])
        self.assertFalse(budget(2000,2_000_000,10)['explore'])
    def test_invalid(self):
        with self.assertRaises(ValueError):reduce_state([[0]],[[True]])
        with self.assertRaises(ValueError):reduce_state([[10]],[[5,6]])
        lr=Learner(1,2)
        with self.assertRaises(ValueError):lr.observe([[[2]],[[1]]])
        self.assertEqual(lr.rounds,[])
if __name__=='__main__':unittest.main()
