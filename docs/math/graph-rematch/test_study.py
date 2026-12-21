"""Negative controls for the sealed comparison. No network or device access."""
import copy
import unittest
from unittest.mock import patch

import study
from freeze import project, unique
from select_trial import HERE, load


class Integrity(unittest.TestCase):
    def test_frozen_inputs(self):
        self.assertEqual(study.validate_screen()[0]["nominee"], "r2sub")
        snapshot = study.sealed()
        with patch("pathlib.Path.read_bytes", autospec=True, side_effect=original) as reader:
            self.assertEqual(snapshot, study.freeze())
        permitted = {HERE / "LOCK.json", HERE / "evidence/g1/summary.json"}
        paths = {call.args[0] for call in reader.call_args_list}
        self.assertEqual({p for p in paths if HERE in p.parents}, permitted)

    def test_invalid_rounds(self):
        data = load((HERE / "evidence/g1/summary.json").read_bytes())["rounds"]
        for rows in (data[:1], data[::-1], data*2, [data[0], data[0]]):
            with self.assertRaises(ValueError):
                project(rows)
        for key, wrong in (("complete", 1), ("hit_matches", False), ("preemptions", True),
                           ("total_steps", 0), ("detail_sha256", data[1]["detail_sha256"])):
            rows = copy.deepcopy(data)
            rows[0][key] = wrong
            with self.assertRaises(ValueError):
                project(rows)

    def test_duplicate_and_decimal(self):
        with self.assertRaises(ValueError):
            unique([("steps", 42), ("steps", 1)])
        rows = load((HERE / "evidence/g1/summary.json").read_bytes())["rounds"]
        rows[0]["duration_s"] = "77.000000000000000001"
        with self.assertRaises(ValueError):
            project(rows)

    def test_bad_projection(self):
        pack = study.sealed()
        pack["projections"][0]["baseline"]["steps"] += 1
        rows = load((HERE / "evidence/g1/summary.json").read_bytes())["rounds"]
        with self.assertRaises(ValueError):
            study.score_pair(pack["projections"][0], pack["history"], rows[0])


original = study.Path.read_bytes
