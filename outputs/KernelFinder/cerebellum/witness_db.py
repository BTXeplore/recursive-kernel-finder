"""Cross-chip Hardware Witness DB: persistent physical-cliff and quirk memory.

Stores verified real-silicon observations (UB/L2 cliffs, wave occupancy boundaries,
vendor SDK bugs, verified topology corrections) so AI brains receive instant
pre-flight warnings before generating or compiling doomed kernels.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DEFAULT_WITNESS_DB_PATH = Path(__file__).resolve().parent / "hardware_witnesses.json"


def load_witnesses(db_path: Path = DEFAULT_WITNESS_DB_PATH) -> Dict[str, Any]:
    if not db_path.is_file():
        return {"schema_version": 1, "targets": {}, "witnesses": []}
    return json.loads(db_path.read_text(encoding="utf-8"))


def query_witnesses(
    target: str,
    *,
    fast_mem_bytes: Optional[int] = None,
    op_tags: Optional[Iterable[str]] = None,
    batch_m: Optional[int] = None,
    db_path: Path = DEFAULT_WITNESS_DB_PATH,
) -> Dict[str, Any]:
    """Query pre-flight hardware cliffs, SDK quirks, and verified winning regimes."""
    db = load_witnesses(db_path)
    target_key = target.lower().strip()
    tags = {t.lower().strip() for t in (op_tags or ())}

    spec = db.get("targets", {}).get(target_key)
    matched: List[Dict[str, Any]] = []
    hard_blocks: List[Dict[str, Any]] = []

    for w in db.get("witnesses", []):
        w_target = str(w.get("target", "")).lower()
        if target_key and not (w_target == target_key or target_key.startswith(w_target) or w_target.startswith(target_key)):
            continue
        w_tags = {str(t).lower() for t in w.get("tags", ())}
        if tags and w_tags and not (tags & w_tags):
            continue

        triggered = False
        reason = w.get("summary", "")

        limit_bytes = w.get("fast_mem_limit_bytes")
        if fast_mem_bytes is not None and limit_bytes is not None and fast_mem_bytes > int(limit_bytes):
            triggered = True
            reason = (
                f"Requested fast_mem_bytes={fast_mem_bytes} exceeds verified {w['target']} "
                f"hard cliff {limit_bytes}B: {w['summary']}"
            )

        m_lo = w.get("batch_m_min")
        m_hi = w.get("batch_m_max")
        if batch_m is not None and (m_lo is not None or m_hi is not None):
            in_lo = (m_lo is None) or (batch_m >= int(m_lo))
            in_hi = (m_hi is None) or (batch_m <= int(m_hi))
            if not (in_lo and in_hi):
                continue

        entry = {
            "id": w["id"],
            "severity": w.get("severity", "info"),
            "kind": w.get("kind", "observation"),
            "triggered": triggered,
            "summary": reason,
            "action": w.get("action", ""),
            "evidence_ref": w.get("evidence_ref", ""),
        }
        matched.append(entry)
        if triggered and w.get("severity") == "hard_cliff":
            hard_blocks.append(entry)

    return {
        "target": target_key,
        "known_target": spec is not None,
        "target_spec": spec,
        "hard_block_count": len(hard_blocks),
        "hard_blocks": hard_blocks,
        "witnesses": matched,
    }


def record_witness(
    entry: Dict[str, Any],
    *,
    db_path: Path = DEFAULT_WITNESS_DB_PATH,
) -> Dict[str, Any]:
    """Append or update a witness entry by `id` (explicitly caller-invoked)."""
    for req in ("id", "target", "kind", "severity", "summary"):
        if not entry.get(req):
            raise ValueError(f"witness entry missing required field {req!r}")
    db = load_witnesses(db_path)
    witnesses = [w for w in db.get("witnesses", []) if w.get("id") != entry["id"]]
    witnesses.append(entry)
    db["witnesses"] = witnesses
    db_path.write_text(json.dumps(db, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return entry
