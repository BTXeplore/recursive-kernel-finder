import unittest
from types import SimpleNamespace

from cut_contract import verify_allocations, verify_interfaces


class ContractTests(unittest.TestCase):
    inputs = ["x"]
    outputs = ["r", "y"]
    steps = [{"name": "r", "uses": ["x"]}, {"name": "s", "uses": ["r"]},
             {"name": "t", "uses": ["s"]}, {"name": "y", "uses": ["r", "t"]}]
    stages = [(["r", "s"], ["x"], ["r", "s"]), (["t"], ["s"], ["t"]),
              (["y"], ["r", "t"], ["y"])]

    def test_read_across_skipped_stage(self):
        verify_interfaces(self.steps, self.inputs, self.outputs, self.stages)

    def test_physical_ranges(self):
        def tensor(start):
            return SimpleNamespace(data=SimpleNamespace(ptr=start), shape=(3,), dtype="float32",
                                   flags=SimpleNamespace(c_contiguous=True), nbytes=12)
        shapes = {"r":["i"], "s":["i"]}
        verify_allocations({"r":tensor(64), "s":tensor(76)}, shapes, {"i":3})
        for start in (64, 72, 77):
            with self.subTest(start=start), self.assertRaises(ValueError):
                verify_allocations({"r":tensor(64), "s":tensor(start)}, shapes, {"i":3})

    def test_corrupt_contracts(self):
        first, middle, last = self.stages
        for parts in ([ (first[0], first[1], ["s"]), middle, last ],
                      [first, middle, (last[0], ["t"], ["y"])],
                      [first, middle, (last[0], last[1], [])],
                      [first, (["t"], ["s"], ["t", "x"]), last],
                      [first, last, middle]):
            with self.subTest(parts=parts), self.assertRaises(ValueError):
                verify_interfaces(self.steps, self.inputs, self.outputs, parts)
