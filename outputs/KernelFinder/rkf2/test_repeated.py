import unittest
from .repeated import CheckedPeriod, fit


class TestRepeated(unittest.TestCase):
    def test_exact_prefix(self):
        self.assertIsNone(fit([]))
        self.assertIsNone(fit([0,1,0]))
        self.assertEqual(fit([1,2,1,2,1,2,1]),[1,2])
        self.assertEqual(fit([1]*4),[1])
        self.assertIsNone(fit([1,2,1,2],3))
        self.assertIsNone(fit([1,2,1,2,2]))

    def test_missing_and_disagreement(self):
        p=CheckedPeriod([1,2,1,2])
        self.assertEqual(p.predict(),1)
        p.advance()
        self.assertEqual(p.checked,0)
        self.assertEqual(p.predict(),2)
        p.advance(2)
        p.advance(2)
        self.assertIsNone(p.predict())
        self.assertEqual(p.mismatch,(6,1,2))
        p.advance(3)
        self.assertEqual(p.mismatch,(6,1,2))
        self.assertEqual(p.checked,2)

    def test_reject_malformed(self):
        for xs in ([None], [True], [1.2], '12'):
            self.assertRaises(ValueError,fit,xs)
        self.assertRaises(ValueError,fit,[1],1)
        p=CheckedPeriod([0,1,1])
        p.advance(2)
        self.assertIsNone(p.predict())
