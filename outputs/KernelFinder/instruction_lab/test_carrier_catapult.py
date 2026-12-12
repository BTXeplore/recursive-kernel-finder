"""Unit tests for the Carrier + Opportunistic NPU Catapult (`carrier_catapult.py` & `npu_scout_runner.py`)."""
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from .carrier_catapult import (
    catapult_status,
    catapult_tick,
    enqueue_default_ascend_pack,
    enqueue_mission,
    ingest_from_scout_db,
    init_catapult_schema,
    parse_npu_smi_info,
    probe_npu_runway,
    select_next_mission,
    train_ranker_for_epoch,
)
from .scout import SCHEMA as SCOUT_SCHEMA


SAMPLE_910B_PARTIAL = """
+--------------------------------------------------------------------------------------------------------+
| npu-smi 24.1.rc2                 Version: 24.1.rc2                                                     |
+---------------------------+---------------+------------------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)        |
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)                |
+===========================+===============+============================================================+
| 0     910B3               | OK            | 195.2       58                0    / 0                     |
| 0                         | 0000:C1:00.0  | 82          2410 / 15053      52100/ 65536                 |
+===========================+===============+============================================================+
| 1     910B3               | OK            | 88.1        41                0    / 0                     |
| 0                         | 0000:C2:00.0  | 0           1200 / 15053      0    / 65536                 |
+===========================+===============+============================================================+
| 2     910B3               | OK            | 92.4        82                0    / 0                     |
| 0                         | 0000:C3:00.0  | 0           1200 / 15053      0    / 65536                 |
+===========================+===============+============================================================+
| 3     910B3               | OK            | 90.0        43                0    / 0                     |
| 0                         | 0000:C4:00.0  | 0           1200 / 15053      1024 / 65536                 |
+===========================+===============+============================================================+
+---------------------------+---------------+------------------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)            |
+===========================+===============+============================================================+
| 0       0                 | 12345         | python3                  | 51800                         |
+===========================+===============+============================================================+
"""

SAMPLE_910B_ALL8_IDLE = "\n".join(
    [
        "+--------------------------------------------------------------------------------------------------------+",
        "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)        |",
        "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)                |",
        "+===========================+===============+============================================================+",
    ]
    + [
        f"| {i}     910B1               | OK            | 85.0        40                0    / 0                     |\n"
        f"| 0                         | 0000:C{i}:00.0  | 0           1100 / 15053      0    / 65536                 |\n"
        "+===========================+===============+============================================================+"
        for i in range(8)
    ]
    + [
        "| NPU     Chip              | Process id    | Process name             | Process memory(MB)            |",
        "| No running processes found in NPU 0..7                                                                 |",
    ]
)

SAMPLE_910C_DUAL_DIE = """
+--------------------------------------------------------------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)        |
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)                |
+===========================+===============+============================================================+
| 0     Ascend910C          | OK            | 140.0       44                0    / 0                     |
| 0                         | 0000:01:00.0  | 0           0    / 0          0    / 65536                 |
| 1                         | 0000:01:00.1  | 65          0    / 0          42000/ 65536                 |
+===========================+===============+============================================================+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)            |
+===========================+===============+============================================================+
| 0       1                 | 9999          | sglang_worker            | 41900                         |
+===========================+===============+============================================================+
"""


class TestCarrierCatapult(unittest.TestCase):
    def _open_db(self, path: Path) -> sqlite3.Connection:
        db = sqlite3.connect(path / "search.sqlite3")
        db.row_factory = sqlite3.Row
        init_catapult_schema(db)
        return db

    def test_parse_npu_smi_910b_and_910c_polite_guardrails(self):
        devs = parse_npu_smi_info(SAMPLE_910B_PARTIAL)
        self.assertEqual(len(devs), 4)
        # Card 0: active process + high HBM + high AICore -> busy.
        self.assertFalse(devs[0].idle)
        # Card 1: 0 procs, 0 HBM, 0% AICore, 41C -> IDLE!
        self.assertTrue(devs[1].idle)
        # Card 2: 82C > 78C thermal ceiling -> busy!
        self.assertFalse(devs[2].idle)
        self.assertTrue(any("thermal" in r for r in devs[2].busy_reasons))
        # Card 3: 1024 MB > 512 MB leftover HBM -> busy!
        self.assertFalse(devs[3].idle)
        self.assertTrue(any("hbm_used" in r for r in devs[3].busy_reasons))

        rw_single = probe_npu_runway(group_size=8, mock_npu_smi_text=SAMPLE_910B_PARTIAL)
        self.assertEqual(rw_single["runway_tier"], "single")
        self.assertEqual(rw_single["idle_logical_ids"], [1])

        rw_group = probe_npu_runway(group_size=8, mock_npu_smi_text=SAMPLE_910B_ALL8_IDLE)
        self.assertEqual(rw_group["runway_tier"], "group")
        self.assertEqual(rw_group["idle_logical_ids"], list(range(8)))

        devs_910c = parse_npu_smi_info(SAMPLE_910C_DUAL_DIE)
        self.assertEqual(len(devs_910c), 2)
        self.assertTrue(devs_910c[0].idle)   # die 0 idle
        self.assertFalse(devs_910c[1].idle)  # die 1 running sglang_worker

        # Real Huawei CANN 8.x container variant: `Chip Phy-ID` + `NA` Power
        sample_cann8 = """
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)        |
| Chip  Phy-ID              | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)                |
+===========================+===============+============================================================+
| 0     910B3               | OK            | NA          42                0    / 0                     |
| 0     0                   | 0000:C1:00.0  | 0           1200 / 15053      0    / 65536                 |
| 1     910B3               | OK            | NA          55                0    / 0                     |
| 0     1                   | 0000:C2:00.0  | 0           1200 / 15053      0    / 65536                 |
+===========================+===============+============================================================+
| NPU   Chip   Phy-ID       | Process id    | Process name             | Process memory(MB)            |
| 1     0      1            | 7777          | vllm_worker              | 28000                         |
"""
        devs_cann8 = parse_npu_smi_info(sample_cann8)
        self.assertEqual(len(devs_cann8), 2)
        self.assertTrue(devs_cann8[0].idle)
        self.assertFalse(devs_cann8[1].idle)
        self.assertTrue(any("active_processes:1" in r for r in devs_cann8[1].busy_reasons))

    def test_preflight_static_gate_grounds_illegal_910b3_g42_mission(self):
        with TemporaryDirectory() as tmp:
            db = self._open_db(Path(tmp))
            try:
                bad = enqueue_mission(
                    db,
                    mission_id="g42-bad-legacy",
                    kind="g42_stage2_single",
                    tier="single",
                    min_cards=1,
                    payload={
                        "block_m": 32,
                        "block_k": 512,
                        "outputs": 24,
                        "output_pad": 24,
                        "mode": "cube_fp32_dot",
                        "bufs": 2,
                        "pretransposed_w": False,
                        "has_mask_n": False,
                        "nd_format_guard": False,
                    },
                )
                self.assertEqual(bad["status"], "grounded_static")
                self.assertFalse(bad["static_gate"]["passed"])
                # Grounded missions must NEVER be selected for launch!
                self.assertIsNone(select_next_mission(db, "single", 1, current_epoch=0))
            finally:
                db.close()

    def test_polite_yield_stop_file_and_tier_dispatch_with_blind_epoch_isolation(self):
        with TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            db = self._open_db(tpath)
            try:
                enq = enqueue_default_ascend_pack(db, group_size=8, blind_epoch=0)
                self.assertTrue(all(m["status"] == "queued" for m in enq))

                # 1. STOP file immediately halts dispatch.
                stop = tpath / "CATAPULT_STOP"
                stop.write_text("stop", encoding="utf-8")
                res_stop = catapult_tick(db, tpath, backend="cpu", mock_npu_smi_text=SAMPLE_910B_ALL8_IDLE)
                self.assertEqual(res_stop["action"], "stopped")
                stop.unlink()

                # 2. Only 1 idle card -> launches Tier-1 single mission (NEVER 8-card group!).
                res1 = catapult_tick(
                    db, tpath, backend="cpu", group_size=8, current_epoch=0,
                    mock_npu_smi_text=SAMPLE_910B_PARTIAL,
                )
                self.assertEqual(res1["action"], "launched")
                self.assertEqual(res1["sortie"]["tier"], "single")
                self.assertEqual(res1["sortie"]["cards"], [1])
                self.assertEqual(res1["sortie"]["mission_id"], "sel-224351-single-e0")
                self.assertTrue(res1["sortie"]["receipt"]["parity_ok"])

                # 3. All 8 cards idle -> launches Tier-2 8-card group mission immediately!
                res2 = catapult_tick(
                    db, tpath, backend="cpu", group_size=8, current_epoch=0,
                    mock_npu_smi_text=SAMPLE_910B_ALL8_IDLE,
                )
                self.assertEqual(res2["action"], "launched")
                self.assertEqual(res2["sortie"]["tier"], "group")
                self.assertEqual(res2["sortie"]["cards"], list(range(8)))
                self.assertEqual(res2["sortie"]["mission_id"], "sel-224351-group8-e0")
                self.assertTrue(res2["sortie"]["receipt"]["parity_ok"])

                # 4. Run one G42 Stage-2 mission on 1 idle card -> verifies < 2e-5 FP64 parity!
                res3 = catapult_tick(
                    db, tpath, backend="cpu", group_size=8, current_epoch=0,
                    mock_npu_smi_text=SAMPLE_910B_PARTIAL,
                )
                self.assertEqual(res3["action"], "launched")
                self.assertIn("g42-s2-", res3["sortie"]["mission_id"])
                self.assertTrue(res3["sortie"]["receipt"]["parity_ok"])
                self.assertLess(res3["sortie"]["receipt"]["max_abs_err_vs_fp64"], 2e-5)

                # 5. STRICT BLIND-EPOCH ISOLATION:
                # CPU dry runs never train the NPU ranker, including later epochs.
                _, used_e0 = train_ranker_for_epoch(db, current_epoch=0)
                _, used_e1 = train_ranker_for_epoch(db, current_epoch=1)
                self.assertEqual(used_e0, 0)
                self.assertEqual(used_e1, 0)
                self.assertNotEqual(res1["sortie"]["status"], "confirmed")
                # A simulated, device-checked receipt only becomes visible in the next epoch.
                with db:
                    db.execute("""UPDATE catapult_sorties SET receipt_json = json_set(
                        receipt_json, '$.device_output_checked', 1, '$.evidence_kind', 'ascend_test')
                        WHERE sortie_id = ?""", (res1["sortie"]["sortie_id"],))
                self.assertEqual(train_ranker_for_epoch(db, 0)[1], 0)
                self.assertEqual(train_ranker_for_epoch(db, 1)[1], 1)

                st = catapult_status(db)
                self.assertEqual(len(st["recent_sorties"]), 3)
            finally:
                db.close()

    def test_ingest_from_astra_scout_db(self):
        with TemporaryDirectory() as tmp:
            db = self._open_db(Path(tmp))
            try:
                db.executescript(SCOUT_SCHEMA)
                prop = {
                    "id": 224351,
                    "control": "balanced",
                    "group": "fewer_messages",
                    "equivalent_program": False,
                    "baseline_cost": 1000,
                    "proposed_cost": 720,
                    "plan_sha256": "deadbeef",
                }
                with db:
                    db.execute("INSERT INTO scout_pool(id, seq, proposal) VALUES (?, ?, ?)", (224351, 0, json.dumps(prop)))
                    db.execute("INSERT INTO scout_observations(id, hit, receipt) VALUES (?, ?, ?)", (224351, 1, "{}"))
                ing = ingest_from_scout_db(db, group_size=8, blind_epoch=0)
                ids = {m["mission_id"] for m in ing}
                self.assertIn("scout-224351-single-e0", ids)
                self.assertIn("scout-224351-group8-e0", ids)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
