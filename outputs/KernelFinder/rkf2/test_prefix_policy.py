import unittest
if __package__:
    from .prefix_policy import design,fit
else:
    from prefix_policy import design,fit

class TestProbe(unittest.TestCase):
    def test_all_pairs(self):
        features=[[1 if a=='g' else -1 for row in design(t) for a in row] for t in range(8)]
        cols=list(zip(*features))
        for j,a in enumerate(cols):
            self.assertEqual(sum(a),0)
            for k,b in enumerate(cols):
                self.assertEqual(sum(x*y for x,y in zip(a,b)),8*(j==k))
    def test_known_prices(self):
        counts=[[3]*3,[2]*3]
        g=[[20]*3,[20]*3]
        r=[[11,23,19],[23,17,19]]
        def cost(p):
            return 20+sum((g if p[x][j]=='g' else r)[x][j]*counts[x][j] for x in range(2) for j in range(3))
        actual=[cost(design(h)) for h in range(8)]
        # Complement the time trend to model interleaving with reverse order.
        p=fit([[v+sign*h for h,v in enumerate(actual)] for sign in [-1,1]],counts,tau=0)
        self.assertEqual(p['period_ns'],cost(p['policy']))
        self.assertEqual(p['max_residual_ns'],0)
        self.assertEqual(p['policy'],[list('rgr'),list('grr')])
        self.assertEqual(p['diff'],[[9,-3,1],[-3,3,1]])
    def test_invalid(self):
        with self.assertRaises(ValueError):fit([[1]*7],[[1]*3]*2)
        with self.assertRaises(ValueError):design(8)
        with self.assertRaises(ValueError):fit([[1]*8],[[1]*3,[0]*3])
if __name__=='__main__':unittest.main()
