"""Zero-dependency CLI & MCP manifest exporter for RKF Cerebellum.

Usage (from outputs/KernelFinder):
  py -m cerebellum manifest
  py -m cerebellum architecture
  py -m cerebellum witnesses --target ascend_910c --fast-mem-bytes 300000
  py -m cerebellum check-contract --json path/to/contract.json
  py -m cerebellum calibrate-hw --json path/to/probe.json
  py -m cerebellum search-regime --json path/to/records.json
  py -m cerebellum audit-e2e --json path/to/audit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .architecture import architecture_summary
from .primitives import (
    MCP_TOOL_MANIFEST,
    audit_e2e,
    calibrate_hw,
    check_contract,
    search_regime,
)
from .witness_db import query_witnesses


def _load_json_arg(path_str: str) -> Dict[str, Any]:
    if path_str == "-":
        return json.loads(sys.stdin.read())
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="rkf-cerebellum", description="RKF Cerebellum CLI / MCP interface")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("manifest", help="Print MCP tool manifest JSON schema for AI agents")
    sub.add_parser("architecture", help="Print Core vs Lab module boundary and promotion law")

    p_wit = sub.add_parser("witnesses", help="Query cross-chip Hardware Witness DB")
    p_wit.add_argument("--target", required=True)
    p_wit.add_argument("--fast-mem-bytes", type=int, default=None)
    p_wit.add_argument("--batch-m", type=int, default=None)
    p_wit.add_argument("--tags", nargs="*", default=None)

    for name in ("check-contract", "calibrate-hw", "search-regime", "audit-e2e"):
        p = sub.add_parser(name, help=f"Run Cerebellum primitive {name} from JSON input (or '-' for stdin)")
        p.add_argument("--json", required=True, dest="json_path")

    args = parser.parse_args(argv)

    if args.cmd == "manifest":
        result = MCP_TOOL_MANIFEST
        exit_code = 0
    elif args.cmd == "architecture":
        result = architecture_summary()
        exit_code = 0 if result["registry_integrity"]["ok"] else 1
    elif args.cmd == "witnesses":
        result = query_witnesses(
            args.target,
            fast_mem_bytes=args.fast_mem_bytes,
            op_tags=args.tags,
            batch_m=args.batch_m,
        )
        exit_code = 0 if result["hard_block_count"] == 0 else 2
    elif args.cmd == "check-contract":
        result = check_contract(_load_json_arg(args.json_path))
        exit_code = 0 if result["passed"] else 2
    elif args.cmd == "calibrate-hw":
        payload = _load_json_arg(args.json_path)
        result = calibrate_hw(
            payload["target"],
            payload["observed_probe"],
            declared_spec=payload.get("declared_spec"),
        )
        exit_code = 0 if result["topology_valid"] else 2
    elif args.cmd == "search-regime":
        payload = _load_json_arg(args.json_path)
        result = search_regime(
            payload["records_by_m"],
            execution_mode=payload.get("execution_mode", "graph"),
            decode_graph_threshold_m=int(payload.get("decode_graph_threshold_m", 64)),
        )
        exit_code = 0
    elif args.cmd == "audit-e2e":
        payload = _load_json_arg(args.json_path)
        result = audit_e2e(
            payload["arm_a"],
            payload["arm_b"],
            baseline_label=payload.get("baseline_label", ""),
            self_noise_baseline=payload.get("self_noise_baseline"),
            hbm_cap_mib=int(payload.get("hbm_cap_mib", 65536)),
        )
        exit_code = 0 if result["verdict"] != "REJECTED_FAIL_CLOSED" else 2
    else:
        raise SystemExit(f"unknown command: {args.cmd}")

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return exit_code
