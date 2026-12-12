"""Carrier + Opportunistic NPU Catapult ("航母放侦察机") for Recursive Kernel Finder.

Bridges CPU-side candidate synthesis (`scout.py`, `summary_search.py`, `combinatorial_solver.py`)
with polite, opportunistic Ascend 910B (8-card) / 910C (8-card / 16-die) on-device verification:

1. Polite NPU Runway Sniffer (`parse_npu_smi_info`, `probe_npu_runway`):
   - Parses real `npu-smi info` output locally or over SSH (both 910B single-die and 910C dual-die).
   - Marks a device IDLE only when zero external processes are attached, HBM <= idle threshold,
     AI Core utilization <= idle threshold, and temperature <= thermal ceiling.
   - Classifies available runway into `none` (0 idle), `single` (1..group_size-1 idle), or
     `group` (>= group_size idle) so Tier-1 single-card scouts never wait for all 8 cards.
2. Pre-Flight Static Gate:
   - Grounds fatally illegal missions (e.g., Ascend 910B3 non-pow2 `arange`, Cube FP32 `tl.dot`,
     or >168 KiB UB overflow via `audit_g42_stage2_for_910b3`) before consuming a single NPU second.
3. Strict Blind-Epoch Feedback Isolation:
   - Hardware receipts collected in `blind_epoch = E` are tagged `applied_to_epoch = E + 1`.
   - `PairwiseHardwareRanker` (TpuGraphs-style untrusted proposer) only learns from feedback with
     `applied_to_epoch <= current_epoch`, preserving strict within-epoch blindness while feeding
     real latency lessons into the next search epoch.
4. Multi-Seed Confirmation Discipline:
   - Never declares a winner on a single screening seed; requires >= 5% paired median gain and
     >= 80% faster rounds across independent confirmation seeds (3011, 5011) plus exact numerical
     / SHA-256 parity.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import time

from .combinatorial_solver import select_g42_stage2_910b3_config
from .hardware_feedback_v2 import PairwiseHardwareRanker, audit_g42_stage2_for_910b3
from .targets import ASCEND_910B3, TargetSpec

HERE = Path(__file__).resolve().parent
KERNEL_FINDER_DIR = HERE.parent

CATAPULT_SCHEMA = """
CREATE TABLE IF NOT EXISTS catapult_missions(
    mission_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    tier TEXT NOT NULL CHECK(tier IN ('single', 'group')),
    min_cards INTEGER NOT NULL,
    candidate_id INTEGER,
    priority REAL NOT NULL,
    blind_epoch INTEGER NOT NULL DEFAULT 0,
    features_json TEXT NOT NULL,
    static_gate_json TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS catapult_sorties(
    sortie_id INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id TEXT NOT NULL REFERENCES catapult_missions(mission_id),
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    cards_json TEXT NOT NULL,
    runway_snapshot_json TEXT NOT NULL,
    exit_code INTEGER NOT NULL,
    timed_out INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    receipt_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS catapult_feedback(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sortie_id INTEGER NOT NULL REFERENCES catapult_sorties(sortie_id),
    mission_id TEXT NOT NULL REFERENCES catapult_missions(mission_id),
    blind_epoch INTEGER NOT NULL,
    applied_to_epoch INTEGER NOT NULL,
    features_json TEXT NOT NULL,
    measured_us REAL NOT NULL,
    baseline_us REAL NOT NULL,
    speedup REAL NOT NULL,
    confirmed INTEGER NOT NULL,
    parity_ok INTEGER NOT NULL,
    refutation_cuts_json TEXT NOT NULL
);
"""


def init_catapult_schema(db: sqlite3.Connection) -> None:
    db.executescript(CATAPULT_SCHEMA)


# ---------------------------------------------------------------------------
# 1. Real `npu-smi info` Parser & Polite Idle Runway Sniffer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NpuDeviceStatus:
    logical_id: int
    npu_id: int
    chip_id: int
    name: str
    health: str
    power_w: float
    temp_c: int
    aicore_pct: int
    hbm_used_mb: int
    hbm_total_mb: int
    processes: tuple[dict, ...]
    idle: bool
    busy_reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["processes"] = list(self.processes)
        data["busy_reasons"] = list(self.busy_reasons)
        return data


_ROW1_COL0_RE = re.compile(r"^(\d+)\s+([A-Za-z0-9_.\- ]*[A-Za-z][A-Za-z0-9_.\- ]*)$")
_ROW1_COL2_RE = re.compile(r"^([0-9.]+|N/?A)\s+(\d+|N/?A)\b", re.IGNORECASE)
_ROW2_COL0_RE = re.compile(r"^(\d+)(?:\s+(\d+))?$")
_ROW2_COL2_RE = re.compile(
    r"^(\d+|N/?A)\s+(\d+)\s*/\s*(\d+)(?:\s+(\d+)\s*/\s*(\d+))?",
    re.IGNORECASE,
)


def parse_npu_smi_info(
    text: str,
    max_idle_hbm_mb: int = 512,
    max_idle_aicore_pct: int = 5,
    max_temp_c: int = 78,
) -> list[NpuDeviceStatus]:
    """Parse standard Huawei `npu-smi info` table text.

    Handles:
      - Ascend 910B1/910B2/910B3/910B4 (1 die/NPU) and Ascend 910C (2 dies/NPU)
      - Both CANN 7.x (`Chip | Bus-Id`) and CANN 8.x (`Chip Phy-ID | Bus-Id`)
      - Containerized `Power(W) = NA` rows and 1-pair or 2-pair Memory/HBM columns
    """
    lines = text.splitlines()
    raw_devices: list[dict] = []
    procs_by_key: dict[tuple[int, int], list[dict]] = {}

    in_proc_table = False
    pending_npu: dict | None = None

    for line in lines:
        s = line.strip()
        if not s or s.startswith("+") or s.startswith("="):
            continue
        if "Process id" in s and "Process name" in s:
            in_proc_table = True
            pending_npu = None
            continue
        if not (s.startswith("|") and s.endswith("|")):
            continue

        cols = [c.strip() for c in s.strip("|").split("|")]

        if not in_proc_table:
            if len(cols) < 3:
                continue
            if "NPU" in cols[0] or "Chip" in cols[0] or "npu-smi" in cols[0]:
                continue

            # Row 2 (chip/die utilization row under pending_npu)
            if pending_npu is not None:
                m2_id = _ROW2_COL0_RE.match(cols[0])
                m2_stat = _ROW2_COL2_RE.match(cols[2]) if m2_id else None
                if m2_id and m2_stat:
                    chip_id = int(m2_id.group(1))
                    aicore_raw = m2_stat.group(1)
                    aicore_pct = int(aicore_raw) if aicore_raw.isdigit() else 100
                    # When two `used / total` pairs appear (`Memory-Usage  HBM-Usage`),
                    # the second pair is HBM-Usage(MB). Otherwise fall back to the first pair.
                    if m2_stat.group(4) is not None and m2_stat.group(5) is not None:
                        hbm_used_mb = int(m2_stat.group(4))
                        hbm_total_mb = int(m2_stat.group(5))
                    else:
                        hbm_used_mb = int(m2_stat.group(2))
                        hbm_total_mb = int(m2_stat.group(3))
                    raw_devices.append({
                        **pending_npu,
                        "chip_id": chip_id,
                        "aicore_pct": aicore_pct,
                        "hbm_used_mb": hbm_used_mb,
                        "hbm_total_mb": hbm_total_mb,
                    })
                    continue

            # Row 1 (NPU identity + health + power + temp)
            m1_id = _ROW1_COL0_RE.match(cols[0])
            m1_stat = _ROW1_COL2_RE.match(cols[2]) if m1_id else None
            if m1_id and m1_stat and ":" not in cols[1]:
                npu_id = int(m1_id.group(1))
                name = m1_id.group(2).strip()
                health = cols[1].split()[0] if cols[1] else "UNKNOWN"
                try:
                    power_w = float(m1_stat.group(1))
                except ValueError:
                    power_w = 0.0
                temp_raw = m1_stat.group(2)
                temp_c = int(temp_raw) if temp_raw.isdigit() else 0
                pending_npu = {
                    "npu_id": npu_id,
                    "name": name,
                    "health": health,
                    "power_w": power_w,
                    "temp_c": temp_c,
                }
                continue
        else:
            if "No running processes found" in s or len(cols) < 4:
                continue
            id_nums = re.findall(r"\d+", cols[0])
            if not id_nums or not cols[1].isdigit():
                continue
            npu_id = int(id_nums[0])
            chip_id = int(id_nums[1]) if len(id_nums) >= 2 else 0
            mem_mb = int(cols[3]) if cols[3].isdigit() else 0
            procs_by_key.setdefault((npu_id, chip_id), []).append({
                "pid": int(cols[1]),
                "name": cols[2],
                "memory_mb": mem_mb,
            })

    devices: list[NpuDeviceStatus] = []
    for logical_id, item in enumerate(raw_devices):
        key = (item["npu_id"], item["chip_id"])
        procs = tuple(procs_by_key.get(key, []))
        reasons = []
        if item["health"].upper() != "OK":
            reasons.append(f"unhealthy:{item['health']}")
        if procs:
            reasons.append(f"active_processes:{len(procs)}")
        if item["hbm_used_mb"] > max_idle_hbm_mb:
            reasons.append(f"hbm_used:{item['hbm_used_mb']}MB>{max_idle_hbm_mb}MB")
        if item["aicore_pct"] > max_idle_aicore_pct:
            reasons.append(f"aicore:{item['aicore_pct']}%>{max_idle_aicore_pct}%")
        if item["temp_c"] > max_temp_c:
            reasons.append(f"thermal:{item['temp_c']}C>{max_temp_c}C")

        devices.append(NpuDeviceStatus(
            logical_id=logical_id,
            npu_id=item["npu_id"],
            chip_id=item["chip_id"],
            name=item["name"],
            health=item["health"],
            power_w=item["power_w"],
            temp_c=item["temp_c"],
            aicore_pct=item["aicore_pct"],
            hbm_used_mb=item["hbm_used_mb"],
            hbm_total_mb=item["hbm_total_mb"],
            processes=procs,
            idle=len(reasons) == 0,
            busy_reasons=tuple(reasons),
        ))
    return devices


def probe_npu_runway(
    group_size: int = 8,
    ssh_target: str | None = None,
    mock_npu_smi_text: str | None = None,
    max_idle_hbm_mb: int = 512,
    max_idle_aicore_pct: int = 5,
    max_temp_c: int = 78,
    timeout_s: int = 15,
) -> dict:
    """Sniff local or remote Ascend NPU runway politely and classify launch tier."""
    if mock_npu_smi_text is not None:
        raw = mock_npu_smi_text
        source = "mock"
    else:
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "--", ssh_target, "npu-smi info"] if ssh_target else ["npu-smi", "info"]
        source = f"ssh:{ssh_target}" if ssh_target else "local"
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            return {
                "ok": False,
                "source": source,
                "error": str(exc),
                "total_devices": 0,
                "idle_logical_ids": [],
                "busy_logical_ids": [],
                "runway_tier": "none",
                "group_size": group_size,
                "devices": [],
            }
        if proc.returncode != 0:
            return {
                "ok": False,
                "source": source,
                "error": (proc.stderr or proc.stdout).strip()[:400],
                "total_devices": 0,
                "idle_logical_ids": [],
                "busy_logical_ids": [],
                "runway_tier": "none",
                "group_size": group_size,
                "devices": [],
            }
        raw = proc.stdout

    devices = parse_npu_smi_info(
        raw,
        max_idle_hbm_mb=max_idle_hbm_mb,
        max_idle_aicore_pct=max_idle_aicore_pct,
        max_temp_c=max_temp_c,
    )
    idle_ids = [d.logical_id for d in devices if d.idle]
    busy_ids = [d.logical_id for d in devices if not d.idle]
    if len(idle_ids) >= group_size and group_size > 0:
        tier = "group"
    elif len(idle_ids) >= 1:
        tier = "single"
    else:
        tier = "none"

    return {
        "ok": True,
        "source": source,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_devices": len(devices),
        "idle_logical_ids": idle_ids,
        "busy_logical_ids": busy_ids,
        "runway_tier": tier,
        "group_size": group_size,
        "devices": [d.to_dict() for d in devices],
    }


# ---------------------------------------------------------------------------
# 2. Pre-Flight Static Gate & Blind-Epoch Mission Queue
# ---------------------------------------------------------------------------

def preflight_mission_gate(kind: str, payload: dict, target: TargetSpec = ASCEND_910B3) -> dict:
    """Run deterministic CPU static hardware gate before any mission touches an NPU."""
    if kind == "g42_stage2_single":
        audit = audit_g42_stage2_for_910b3(
            block_m=int(payload.get("block_m", 4)),
            block_k=int(payload.get("block_k", 512)),
            outputs=int(payload.get("outputs", 24)),
            output_pad=int(payload.get("output_pad", 32)),
            mode=str(payload.get("mode", "aiv_fp32")),
            bufs=int(payload.get("bufs", 1)),
            pretransposed_w=bool(payload.get("pretransposed_w", True)),
            rows=int(payload.get("rows", 64)),
            has_mask_n=bool(payload.get("has_mask_n", True)),
            nd_format_guard=bool(payload.get("nd_format_guard", True)),
            target=target,
        )
        return {
            "passed": bool(audit["legal"]),
            "gate": "ascend_910b3_ub_dtype_pow2",
            "audit": audit,
        }

    if kind in ("selection_224351_single", "selection_224351_hccl_group"):
        case_id = int(payload.get("case_id", 224351))
        if case_id < 0:
            return {"passed": False, "gate": "selection_contract", "reason": "negative case_id"}
        return {"passed": True, "gate": "selection_contract", "case_id": case_id}

    if kind == "hcpre_ffn_probe":
        script = HERE / "benchmarks" / "ascend-hcpre" / "ffn_probe.py"
        return {
            "passed": script.is_file(),
            "gate": "hcpre_script_exists",
            "script": str(script),
        }

    return {"passed": False, "gate": "unknown_kind", "reason": f"unsupported mission kind {kind!r}"}


def mission_feature_vector(kind: str, tier: str, min_cards: int, payload: dict) -> list[float]:
    """Fixed 7-D feature vector compatible with `PairwiseHardwareRanker`."""
    kind_idx = {
        "selection_224351_single": 0.2,
        "selection_224351_hccl_group": 0.4,
        "g42_stage2_single": 0.6,
        "hcpre_ffn_probe": 0.8,
    }.get(kind, 1.0)
    rows = float(payload.get("rows", 64))
    block_m = float(payload.get("block_m", 4))
    proxy_gain = float(payload.get("proxy_gain", 0.1))
    msg_saved = float(payload.get("messages_saved", 0))
    bytes_saved = float(payload.get("bytes_saved", 0))
    return [
        kind_idx,
        1.0 if tier == "group" else 0.0,
        float(min_cards) / 8.0,
        min(4.0, rows / 256.0),
        min(4.0, block_m / 8.0),
        proxy_gain,
        min(4.0, (msg_saved * 0.25) + (bytes_saved / 4096.0)),
    ]


def enqueue_mission(
    db: sqlite3.Connection,
    mission_id: str,
    kind: str,
    tier: str,
    min_cards: int,
    payload: dict,
    priority: float = 1.0,
    candidate_id: int | None = None,
    blind_epoch: int = 0,
    target: TargetSpec = ASCEND_910B3,
) -> dict:
    """Validate via Pre-Flight Static Gate and atomically enqueue (or ground) a mission."""
    init_catapult_schema(db)
    gate = preflight_mission_gate(kind, payload, target=target)
    status = "queued" if gate["passed"] else "grounded_static"
    feats = mission_feature_vector(kind, tier, min_cards, payload)
    with db:
        db.execute(
            """
            INSERT OR IGNORE INTO catapult_missions(
                mission_id, kind, tier, min_cards, candidate_id, priority,
                blind_epoch, features_json, static_gate_json, payload_json, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mission_id,
                kind,
                tier,
                int(min_cards),
                candidate_id,
                float(priority),
                int(blind_epoch),
                json.dumps(feats),
                json.dumps(gate, sort_keys=True),
                json.dumps(payload, sort_keys=True),
                status,
            ),
        )
    row = db.execute("SELECT * FROM catapult_missions WHERE mission_id=?", (mission_id,)).fetchone()
    return {
        "mission_id": row["mission_id"],
        "kind": row["kind"],
        "tier": row["tier"],
        "min_cards": row["min_cards"],
        "status": row["status"],
        "blind_epoch": row["blind_epoch"],
        "static_gate": json.loads(row["static_gate_json"]),
    }


def enqueue_default_ascend_pack(
    db: sqlite3.Connection,
    group_size: int = 8,
    blind_epoch: int = 0,
) -> list[dict]:
    """Queue the flagship Ascend 910B/910C scout sortie pack (#224351 single+group, G42 Stage-2, ffn_probe)."""
    out = []
    # 1. Astra's flagship #224351 single-card interleaved scout (1 idle card).
    out.append(enqueue_mission(
        db,
        mission_id=f"sel-224351-single-e{blind_epoch}",
        kind="selection_224351_single",
        tier="single",
        min_cards=1,
        candidate_id=224351,
        priority=10.0,
        blind_epoch=blind_epoch,
        payload={"case_id": 224351, "proxy_gain": 0.25, "messages_saved": 4, "bytes_saved": 28},
    ))
    # 2. Astra's flagship #224351 full-group HCCL collective scout (8 idle cards).
    out.append(enqueue_mission(
        db,
        mission_id=f"sel-224351-group{group_size}-e{blind_epoch}",
        kind="selection_224351_hccl_group",
        tier="group",
        min_cards=group_size,
        candidate_id=224351,
        priority=12.0,
        blind_epoch=blind_epoch,
        payload={"case_id": 224351, "world_size": group_size, "proxy_gain": 0.25, "messages_saved": 4, "bytes_saved": 28},
    ))
    # 3. 910B3-hardened G42 Stage-2 adaptive shapes (1 idle card each, UB <= 168 KiB pre-flight gated).
    for rows, prio in ((64, 9.0), (256, 8.5), (1024, 8.0)):
        cfg = select_g42_stage2_910b3_config(rows)
        cfg["rows"] = rows
        cfg["proxy_gain"] = 0.35
        out.append(enqueue_mission(
            db,
            mission_id=f"g42-s2-r{rows}-{cfg['mode']}-e{blind_epoch}",
            kind="g42_stage2_single",
            tier="single",
            min_cards=1,
            priority=prio,
            blind_epoch=blind_epoch,
            payload=cfg,
        ))
    # 4. Astra's real-checkpoint FFN npu_hc_pre_v3 single-card probe.
    out.append(enqueue_mission(
        db,
        mission_id=f"hcpre-ffn-probe-e{blind_epoch}",
        kind="hcpre_ffn_probe",
        tier="single",
        min_cards=1,
        priority=7.5,
        blind_epoch=blind_epoch,
        payload={"rows": 256, "proxy_gain": 0.20},
    ))
    return out


def ingest_from_scout_db(
    db: sqlite3.Connection,
    group_size: int = 8,
    blind_epoch: int = 0,
    max_new: int = 8,
) -> list[dict]:
    """Pull promising non-equivalent candidates directly from Astra's `scout_pool` / `scout_observations`.

    Solves the overnight serial bottleneck: the moment CPU `scout` finds a positive or high-gain
    candidate, the Catapult immediately queues both Tier-1 (1-card) and Tier-2 (group) sorties.
    """
    init_catapult_schema(db)
    has_pool = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='scout_pool'"
    ).fetchone()
    if not has_pool:
        return []

    rows = db.execute(
        """
        SELECT p.id, p.proposal, o.hit
        FROM scout_pool p
        LEFT JOIN scout_observations o ON o.id = p.id
        ORDER BY COALESCE(o.hit, 0) DESC, p.seq ASC
        """
    ).fetchall()

    enqueued = []
    for r in rows:
        if len(enqueued) >= max_new:
            break
        prop = json.loads(r["proposal"])
        if prop.get("equivalent_program"):
            continue
        base_c = max(1, int(prop.get("baseline_cost", 1)))
        prop_c = int(prop.get("proposed_cost", base_c))
        gain = (base_c - prop_c) / float(base_c)
        hit = int(r["hit"]) if r["hit"] is not None else 0
        # Queue candidates that either passed CPU screen (`hit == 1`) or have >= 5% proxy gain.
        if hit == 0 and gain < 0.05:
            continue
        cid = int(r["id"])
        prio = (10.0 if hit else 5.0) + gain * 10.0
        payload = {
            "case_id": cid,
            "control": prop.get("control"),
            "group": prop.get("group"),
            "proxy_gain": round(gain, 4),
            "messages_saved": 4 if prop.get("group") == "fewer_messages" else 0,
            "bytes_saved": max(0, base_c - prop_c),
        }
        enqueued.append(enqueue_mission(
            db,
            mission_id=f"scout-{cid}-single-e{blind_epoch}",
            kind="selection_224351_single",
            tier="single",
            min_cards=1,
            candidate_id=cid,
            priority=prio,
            blind_epoch=blind_epoch,
            payload=payload,
        ))
        if prop.get("group") == "fewer_messages":
            enqueued.append(enqueue_mission(
                db,
                mission_id=f"scout-{cid}-group{group_size}-e{blind_epoch}",
                kind="selection_224351_hccl_group",
                tier="group",
                min_cards=group_size,
                candidate_id=cid,
                priority=prio + 1.0,
                blind_epoch=blind_epoch,
                payload={**payload, "world_size": group_size},
            ))
    return enqueued


# ---------------------------------------------------------------------------
# 3. Blind-Isolated TpuGraphs Pairwise Feedback Learning
# ---------------------------------------------------------------------------

def train_ranker_for_epoch(db: sqlite3.Connection, current_epoch: int) -> tuple[PairwiseHardwareRanker, int]:
    """Train `PairwiseHardwareRanker` strictly on receipts with `applied_to_epoch <= current_epoch`.

    Guarantees ZERO information leakage into the active blind cohort while letting epoch E+1
    exploit every real NPU measurement from epochs <= E.
    """
    init_catapult_schema(db)
    rows = db.execute(
        """
        SELECT features_json, measured_us, baseline_us, speedup
        FROM catapult_feedback JOIN catapult_sorties USING (sortie_id)
        WHERE applied_to_epoch <= ? AND parity_ok = 1 AND measured_us > 0 AND baseline_us > 0
          AND json_extract(receipt_json, '$.device_output_checked') = 1
          AND json_extract(receipt_json, '$.evidence_kind') GLOB 'ascend_*'
        ORDER BY id ASC
        """,
        (int(current_epoch),),
    ).fetchall()
    ranker = PairwiseHardwareRanker(dim=7)
    if len(rows) < 2:
        return ranker, len(rows)
    # Lower target value = better candidate -> use inverse speedup (1 / speedup) so higher speedup ranks first!
    samples = [
        (json.loads(r["features_json"]), 1.0 / max(1e-6, float(r["speedup"])))
        for r in rows
    ]
    ranker.fit(samples, epochs=80, lr=0.15, min_rel_margin=0.01)
    return ranker, len(rows)


def select_next_mission(
    db: sqlite3.Connection,
    runway_tier: str,
    idle_count: int,
    current_epoch: int = 0,
) -> dict | None:
    """Pick highest-priority queued mission runnable on the current idle runway tier."""
    init_catapult_schema(db)
    if runway_tier == "none" or idle_count < 1:
        return None
    allowed_tiers = ("single", "group") if runway_tier == "group" else ("single",)
    placeholders = ",".join("?" for _ in allowed_tiers)
    rows = db.execute(
        f"""
        SELECT * FROM catapult_missions
        WHERE status = 'queued' AND tier IN ({placeholders}) AND min_cards <= ?
        ORDER BY blind_epoch ASC, priority DESC, mission_id ASC
        """,
        (*allowed_tiers, int(idle_count)),
    ).fetchall()
    if not rows:
        return None

    ranker, feedback_used = train_ranker_for_epoch(db, current_epoch)

    def sort_key(r):
        tier_boost = 0 if (runway_tier == "group" and r["tier"] == "group") else 1
        feats = json.loads(r["features_json"])
        # Only blend learned pairwise ranker when prior-epoch feedback exists; never leak current epoch!
        learned_penalty = ranker.score(feats) if feedback_used >= 2 else 0.0
        return (r["blind_epoch"], tier_boost, -float(r["priority"]) + 0.5 * learned_penalty, r["mission_id"])

    best = min(rows, key=sort_key)
    return {
        "mission_id": best["mission_id"],
        "kind": best["kind"],
        "tier": best["tier"],
        "min_cards": int(best["min_cards"]),
        "candidate_id": best["candidate_id"],
        "priority": float(best["priority"]),
        "blind_epoch": int(best["blind_epoch"]),
        "features": json.loads(best["features_json"]),
        "payload": json.loads(best["payload_json"]),
        "prior_epoch_feedback_count": feedback_used,
    }


# ---------------------------------------------------------------------------
# 4. Sortie Launcher (Local / SSH / CPU Dry-Run) & Atomic Receipt Recorder
# ---------------------------------------------------------------------------

def _check_multi_seed_confirmation(receipt: dict) -> tuple[bool, bool]:
    """Verify strict multi-seed confirmation & numerical/hash parity before promoting any candidate."""
    parity_ok = receipt.get("parity_ok") is True
    if not parity_ok:
        return False, False
    confirm = receipt.get("confirmation", [])
    if (not receipt.get("evidence_kind", "").startswith("ascend_")
            or receipt.get("device_output_checked") is not True
            or receipt.get("screening", {}).get("seed") != 1009
            or [c.get("seed") for c in confirm] != [3011, 5011]):
        return False, True
    ok = all(
        5.0 <= float(c.get("median_gain_pct", 0.0)) < 100.0
        and 0.80 <= float(c.get("faster_fraction", 0.0)) <= 1.0
        and c.get("rounds", 0) >= 2
        for c in confirm
    )
    return ok, True


def launch_sortie(
    db: sqlite3.Connection,
    state_dir: Path,
    mission: dict,
    runway: dict,
    backend: str = "cpu",
    ssh_target: str | None = None,
    remote_workdir: str | None = None,
    timeout_s: int = 90,
) -> dict:
    """Execute one bounded, pinned, polite scout sortie and record receipt + next-epoch feedback."""
    init_catapult_schema(db)
    cards = runway["idle_logical_ids"][: mission["min_cards"]]
    visible = ",".join(str(c) for c in cards)
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    sortie_dir = Path(state_dir) / "catapult_sorties"
    sortie_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    stamp += f"_{time.time_ns()}"
    spec_path = sortie_dir / f"{stamp}_{mission['mission_id']}_spec.json"
    out_path = sortie_dir / f"{stamp}_{mission['mission_id']}_receipt.json"

    spec_obj = {
        "mission_id": mission["mission_id"],
        "kind": mission["kind"],
        "tier": mission["tier"],
        "cards": cards,
        "backend": backend,
        "payload": mission["payload"],
    }
    spec_path.write_text(json.dumps(spec_obj, indent=2, sort_keys=True), encoding="utf-8")

    with db:
        db.execute("UPDATE catapult_missions SET status='running' WHERE mission_id=?", (mission["mission_id"],))

    timed_out = False
    exit_code = 0
    stderr_tail = ""

    if ssh_target:
        # Polite remote sortie pinned to exact idle `ASCEND_RT_VISIBLE_DEVICES`.
        rdir = remote_workdir or "."
        args = ["python3", "-m", "instruction_lab.npu_scout_runner", "--backend", backend,
                "--spec-json", json.dumps(spec_obj, separators=(",", ":"))]
        remote_cmd = (f"cd {shlex.quote(rdir)} && ASCEND_RT_VISIBLE_DEVICES={shlex.quote(visible)} "
                      + shlex.join(args))
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "--", ssh_target, remote_cmd]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
            exit_code = proc.returncode
            stderr_tail = proc.stderr[-800:]
            if exit_code == 0 and proc.stdout.strip():
                out_path.write_text(proc.stdout.strip() + "\n", encoding="utf-8")
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = 124
            stderr_tail = f"sortie timed out after {timeout_s}s"
    else:
        env = dict(os.environ)
        env["ASCEND_RT_VISIBLE_DEVICES"] = visible
        cmd = [
            sys.executable,
            "-m",
            "instruction_lab.npu_scout_runner",
            "--backend",
            backend,
            "--spec",
            str(spec_path),
            "--out",
            str(out_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(KERNEL_FINDER_DIR),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            exit_code = proc.returncode
            stderr_tail = proc.stderr[-800:]
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = 124
            stderr_tail = f"sortie timed out after {timeout_s}s"

    finished_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    receipt: dict = {}
    if out_path.is_file():
        try:
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            receipt = {"parse_error": True, "stderr": stderr_tail}
    else:
        receipt = {"missing_receipt": True, "stderr": stderr_tail}

    if timed_out:
        status = "timeout"
        mission_status = "timeout"
    elif (exit_code != 0 or not isinstance(receipt, dict) or receipt.get("mission_id") != mission["mission_id"]
          or receipt.get("kind") != mission["kind"] or receipt.get("cards") != cards):
        status = "failed"
        mission_status = "failed"
    else:
        if backend == "cpu":
            receipt["device_output_checked"] = False
        confirmed, parity_ok = _check_multi_seed_confirmation(receipt)
        status = "confirmed" if confirmed else ("parity_failed" if not parity_ok else "completed_keep_baseline")
        mission_status = "done"

    with db:
        cur = db.execute(
            """
            INSERT INTO catapult_sorties(
                mission_id, started_at, finished_at, cards_json, runway_snapshot_json,
                exit_code, timed_out, status, receipt_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mission["mission_id"],
                started_at,
                finished_at,
                json.dumps(cards),
                json.dumps(runway, sort_keys=True),
                exit_code,
                1 if timed_out else 0,
                status,
                json.dumps(receipt, sort_keys=True),
            ),
        )
        sortie_id = cur.lastrowid
        db.execute("UPDATE catapult_missions SET status=? WHERE mission_id=?", (mission_status, mission["mission_id"]))

        if status in ("confirmed", "completed_keep_baseline", "parity_failed"):
            confirmed_flag, parity_flag = _check_multi_seed_confirmation(receipt)
            meas_us = float(receipt.get("candidate_median_us", 0.0))
            base_us = float(receipt.get("baseline_median_us", 0.0))
            speedup = (base_us / meas_us) if (meas_us > 0.0 and base_us > 0.0) else 0.0
            cuts = receipt.get("refutation_cuts", [])
            if not parity_flag:
                cuts = [*cuts, {"kind": "numerical_parity_failed", "mission_id": mission["mission_id"]}]
            db.execute(
                """
                INSERT INTO catapult_feedback(
                    sortie_id, mission_id, blind_epoch, applied_to_epoch,
                    features_json, measured_us, baseline_us, speedup,
                    confirmed, parity_ok, refutation_cuts_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sortie_id,
                    mission["mission_id"],
                    int(mission["blind_epoch"]),
                    int(mission["blind_epoch"]) + 1,  # STRICT BLINDNESS: only feeds next epoch!
                    json.dumps(mission["features"]),
                    meas_us,
                    base_us,
                    round(speedup, 4),
                    1 if confirmed_flag else 0,
                    1 if parity_flag else 0,
                    json.dumps(cuts),
                ),
            )

    return {
        "sortie_id": sortie_id,
        "mission_id": mission["mission_id"],
        "tier": mission["tier"],
        "cards": cards,
        "status": status,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "receipt": receipt,
    }


def catapult_tick(
    db: sqlite3.Connection,
    state_dir: Path,
    backend: str = "cpu",
    group_size: int = 8,
    current_epoch: int = 0,
    ssh_target: str | None = None,
    remote_workdir: str | None = None,
    mock_npu_smi_text: str | None = None,
    single_timeout_s: int = 90,
    group_timeout_s: int = 180,
    stop_file: Path | None = None,
) -> dict:
    """One polite opportunistic patrol tick: sniff runway -> select mission -> launch -> return."""
    init_catapult_schema(db)
    sf = stop_file or (Path(state_dir) / "CATAPULT_STOP")
    if sf.is_file():
        return {"action": "stopped", "reason": f"STOP file present: {sf}"}

    # For pure CPU dry-run without mock text, synthesize an explicit CPU-only runway notice.
    if backend == "cpu" and mock_npu_smi_text is None and ssh_target is None:
        runway = {
            "ok": True,
            "source": "cpu_dry_run",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_devices": group_size,
            "idle_logical_ids": list(range(group_size)),
            "busy_logical_ids": [],
            "runway_tier": "group",
            "group_size": group_size,
            "devices": [],
        }
    else:
        runway = probe_npu_runway(
            group_size=group_size,
            ssh_target=ssh_target,
            mock_npu_smi_text=mock_npu_smi_text,
        )

    if not runway["ok"] or runway["runway_tier"] == "none":
        return {"action": "yield", "reason": "no_idle_npu_runway", "runway": runway}

    mission = select_next_mission(
        db,
        runway_tier=runway["runway_tier"],
        idle_count=len(runway["idle_logical_ids"]),
        current_epoch=current_epoch,
    )
    if mission is None:
        return {"action": "idle_deck", "reason": "no_queued_mission_matching_runway", "runway": runway}

    timeout_s = group_timeout_s if mission["tier"] == "group" else single_timeout_s
    sortie = launch_sortie(
        db=db,
        state_dir=state_dir,
        mission=mission,
        runway=runway,
        backend=backend,
        ssh_target=ssh_target,
        remote_workdir=remote_workdir,
        timeout_s=timeout_s,
    )
    return {"action": "launched", "runway_tier": runway["runway_tier"], "sortie": sortie}


def catapult_status(db: sqlite3.Connection) -> dict:
    """Summarize Catapult deck queue, completed sorties, confirmed wins, and blind feedback."""
    init_catapult_schema(db)
    missions = db.execute("SELECT status, tier, COUNT(*) AS n FROM catapult_missions GROUP BY status, tier").fetchall()
    sorties = db.execute("SELECT status, COUNT(*) AS n FROM catapult_sorties GROUP BY status").fetchall()
    fb = db.execute(
        "SELECT blind_epoch, applied_to_epoch, COUNT(*) AS n, SUM(confirmed) AS confirmed FROM catapult_feedback GROUP BY blind_epoch, applied_to_epoch"
    ).fetchall()
    recent = db.execute(
        "SELECT sortie_id, mission_id, cards_json, status, started_at, finished_at FROM catapult_sorties ORDER BY sortie_id DESC LIMIT 10"
    ).fetchall()
    return {
        "missions": [dict(r) for r in missions],
        "sorties": [dict(r) for r in sorties],
        "feedback_by_epoch": [dict(r) for r in fb],
        "recent_sorties": [
            {
                "sortie_id": r["sortie_id"],
                "mission_id": r["mission_id"],
                "cards": json.loads(r["cards_json"]),
                "status": r["status"],
                "started_at": r["started_at"],
                "finished_at": r["finished_at"],
            }
            for r in recent
        ],
    }


def catapult_loop(
    db: sqlite3.Connection,
    state_dir: Path,
    backend: str = "ascend",
    group_size: int = 8,
    current_epoch: int = 0,
    ssh_target: str | None = None,
    remote_workdir: str | None = None,
    interval_s: int = 30,
    max_seconds: int = 21600,
    max_sorties: int = 32,
    auto_ingest_scout: bool = True,
) -> dict:
    """Unattended polite patrol loop: watches idle NPU windows, launches bounded sorties, yields immediately."""
    t0 = time.monotonic()
    sorties_run = 0
    yields = 0
    history = []
    while (time.monotonic() - t0) < max_seconds and sorties_run < max_sorties:
        if auto_ingest_scout:
            ingest_from_scout_db(db, group_size=group_size, blind_epoch=current_epoch)
        res = catapult_tick(
            db=db,
            state_dir=state_dir,
            backend=backend,
            group_size=group_size,
            current_epoch=current_epoch,
            ssh_target=ssh_target,
            remote_workdir=remote_workdir,
        )
        history.append({"t_s": round(time.monotonic() - t0, 2), "action": res["action"]})
        if res["action"] == "stopped":
            break
        if res["action"] == "launched":
            sorties_run += 1
        elif res["action"] == "idle_deck":
            break
        else:
            yields += 1
            time.sleep(max(1, interval_s))
    return {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "sorties_run": sorties_run,
        "yields": yields,
        "status": catapult_status(db),
        "history": history[-20:],
    }


# ---------------------------------------------------------------------------
# 5. CLI Integration for `finder.py --state <dir> catapult ...`
# ---------------------------------------------------------------------------

def add_arguments(subparsers) -> None:
    p = subparsers.add_parser(
        "catapult",
        help="opportunistic 1-card/8-card Ascend NPU scout catapult coupled with blind-isolated feedback",
    )
    sub = p.add_subparsers(dest="catapult_command", required=True)

    sp = sub.add_parser("probe", help="politely sniff local or SSH npu-smi runway availability")
    sp.add_argument("--ssh", dest="ssh_target", help="SSH host for remote Ascend server")
    sp.add_argument("--group-size", type=int, default=8)

    sp = sub.add_parser("enqueue-pack", help="enqueue flagship Ascend pack (#224351 single/group, G42 Stage-2, ffn_probe)")
    sp.add_argument("--group-size", type=int, default=8)
    sp.add_argument("--epoch", type=int, default=0)

    sp = sub.add_parser("ingest", help="ingest promising candidates from scout_pool/scout_observations")
    sp.add_argument("--group-size", type=int, default=8)
    sp.add_argument("--epoch", type=int, default=0)
    sp.add_argument("--max-new", type=int, default=8)

    sp = sub.add_parser("tick", help="run one polite runway-check + bounded sortie cycle")
    sp.add_argument("--backend", choices=("cpu", "ascend"), default="cpu")
    sp.add_argument("--group-size", type=int, default=8)
    sp.add_argument("--epoch", type=int, default=0)
    sp.add_argument("--ssh", dest="ssh_target")
    sp.add_argument("--remote-workdir")
    sp.add_argument("--single-timeout-s", type=int, default=90)
    sp.add_argument("--group-timeout-s", type=int, default=180)

    sp = sub.add_parser("loop", help="run unattended polite patrol loop over idle NPU windows")
    sp.add_argument("--backend", choices=("cpu", "ascend"), default="ascend")
    sp.add_argument("--group-size", type=int, default=8)
    sp.add_argument("--epoch", type=int, default=0)
    sp.add_argument("--ssh", dest="ssh_target")
    sp.add_argument("--remote-workdir")
    sp.add_argument("--interval-s", type=int, default=30)
    sp.add_argument("--max-seconds", type=int, default=21600)
    sp.add_argument("--max-sorties", type=int, default=32)

    sub.add_parser("status", help="summarize catapult deck missions, sorties, and epoch feedback")


def dispatch(db: sqlite3.Connection, state_dir: Path, args, lock_fn) -> dict:
    cmd = args.catapult_command
    if cmd == "probe":
        return probe_npu_runway(group_size=args.group_size, ssh_target=args.ssh_target)
    if cmd == "status":
        return catapult_status(db)
    with lock_fn(state_dir, "catapult.lock"):
        if cmd == "enqueue-pack":
            return {"enqueued": enqueue_default_ascend_pack(db, group_size=args.group_size, blind_epoch=args.epoch)}
        if cmd == "ingest":
            return {
                "ingested": ingest_from_scout_db(
                    db, group_size=args.group_size, blind_epoch=args.epoch, max_new=args.max_new
                )
            }
        if cmd == "tick":
            return catapult_tick(
                db=db,
                state_dir=state_dir,
                backend=args.backend,
                group_size=args.group_size,
                current_epoch=args.epoch,
                ssh_target=args.ssh_target,
                remote_workdir=args.remote_workdir,
                single_timeout_s=args.single_timeout_s,
                group_timeout_s=args.group_timeout_s,
            )
        if cmd == "loop":
            return catapult_loop(
                db=db,
                state_dir=state_dir,
                backend=args.backend,
                group_size=args.group_size,
                current_epoch=args.epoch,
                ssh_target=args.ssh_target,
                remote_workdir=args.remote_workdir,
                interval_s=args.interval_s,
                max_seconds=args.max_seconds,
                max_sorties=args.max_sorties,
            )
    raise ValueError(f"unknown catapult command {cmd!r}")
