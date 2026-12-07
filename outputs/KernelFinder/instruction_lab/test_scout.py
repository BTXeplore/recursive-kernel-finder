import sqlite3
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from instruction_lab import scout


class ScoutTest(unittest.TestCase):
    def test_public_json_replays_the_typed_python_domain(self):
        # JSON arrays round-trip Python tuple fields in Domain.asdict().
        row = next(scout.archive_cases("holdout"))
        k = row["id"]
        got, hit = scout.checked_observation(k, scout.proposal(k), {k: row})
        self.assertEqual(got["output_sha256"], row["output_sha256"])
        self.assertEqual(hit, scout.cpu_hit(row))
        with self.assertRaises(ValueError):
            scout.checked_observation(
                k, scout.proposal(k), {k: {**row, "output_sha256": "bad"}}
            )

    def test_feedback_uses_only_visited_groups_and_prunes_identical_programs(self):
        pool = {
            k: {
                "id": k,
                "group": str(k % 2),
                "baseline_cost": 100,
                "proposed_cost": 80,
                "equivalent_program": k == 0,
            }
            for k in range(7)
        }
        self.assertEqual(scout.pick(pool, [], "fifo"), 1)
        left = [(1, 1), (2, 0)]
        right = [(1, 0), (2, 1)]
        self.assertEqual(scout.pick(pool, left, "ucb"), 3)
        self.assertEqual(scout.pick(pool, right, "ucb"), 4)
        self.assertEqual(
            scout.pick(pool, left, "coverage"), scout.pick(pool, right, "coverage")
        )
        with self.assertRaises(ValueError):
            scout.cpu_hit(
                {
                    "strongest": "ref",
                    "paired_cpu_region_ns": {"ref": [100] * 6, "generated": [0] * 6},
                }
            )

    def test_restart_between_observation_and_visits_preserves_budget_and_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            args = Namespace(
                budget=2, size=42, start=32768, source="live", fold="holdout"
            )
            db = sqlite3.connect(path / "test.db")
            db.executescript(scout.SCHEMA)
            scout.init(db, args)
            with self.assertRaises(ValueError):
                scout.audit(db, 1)
            first = scout.status(db, path)
            self.assertGreaterEqual(first["eligible"], 2)
            db.execute(
                "CREATE TRIGGER interrupt BEFORE INSERT ON scout_visits BEGIN SELECT RAISE(ABORT,'interrupted'); END"
            )
            with self.assertRaises(sqlite3.IntegrityError):
                scout.step(db, 1)
            self.assertEqual(
                db.execute("SELECT count(*) FROM scout_visits").fetchone()[0], 0
            )
            self.assertGreater(
                db.execute("SELECT count(*) FROM scout_observations").fetchone()[0], 0
            )
            db.execute("DROP TRIGGER interrupt")
            db.commit()
            db.close()
            db = sqlite3.connect(path / "test.db")
            try:
                with patch.object(
                    scout,
                    "checked_observation",
                    side_effect=AssertionError("duplicate probe"),
                ):
                    scout.step(db, 1)
                self.assertTrue(
                    all(
                        v["visits"] == 1
                        for v in scout.status(db, path)["policies"].values()
                    )
                )
                scout.step(db, 9)
                self.assertEqual(scout.status(db, path)["state"], "auditing")
                scout.audit(db, 1)
                after = scout.status(db, path)
                self.assertEqual(after["audit"]["done"], 1)
                self.assertEqual(after["next_argv"][-1], "audit")
                self.assertTrue(
                    all(v["visits"] == 2 for v in after["policies"].values())
                )
                self.assertEqual(
                    db.execute("PRAGMA integrity_check").fetchone()[0], "ok"
                )
            finally:
                db.close()
