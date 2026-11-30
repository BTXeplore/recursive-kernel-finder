"""Verify the optimized scheduler against its exhaustive selection rule."""
import itertools
import math
import random
import unittest

from finder import next_interior


def exhaustive(lo,hi,seen):
    tested=sorted({lo,hi}|{v for v in seen if lo<v<hi})
    interior=[v for v in range(lo+1,hi) if v not in seen]
    return max(interior,key=lambda n:min(abs(math.log(n/p)) for p in tested),default=None)


class SelectionTests(unittest.TestCase):
    def test_all_small_brackets(self):
        for lo in (1,33):
            hi=lo+10
            for mask in itertools.product((False,True),repeat=9):
                seen={lo,hi,hi+3}|{lo+i for i,selected in enumerate(mask,1) if selected}
                self.assertEqual(next_interior(lo,hi,seen),exhaustive(lo,hi,seen))

    def test_sparse_and_dense_brackets(self):
        rng=random.Random(1729)
        for _ in range(120):
            lo=rng.randrange(1,3900)
            hi=rng.randrange(lo+1,min(lo+185,4097))
            seen={lo,hi,*rng.sample(range(lo+1,hi),rng.randrange(hi-lo))}
            self.assertEqual(next_interior(lo,hi,seen),exhaustive(lo,hi,seen))


if __name__=="__main__":
    unittest.main()
