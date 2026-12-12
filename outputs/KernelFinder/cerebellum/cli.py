"""RKF Cerebellum CLI, compiler tools and local MCP server.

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
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from .agent import SCHEMAS, invoke
from .architecture import architecture_summary
from .feedback import archive, inspect_object, TOOLS
from .server import decode, serve
from .catalog import MCP_TOOL_MANIFEST
from .guide import guide, render
from .topics import TOPICS
from .primitives import audit_e2e, calibrate_hw, check_contract, search_regime
from .witness_db import query_witnesses


def _load_json_arg(path_str: str) -> Dict[str, Any]:
    if path_str == "-":
        return decode(sys.stdin.buffer.read().decode("utf-8-sig"))
    return decode(Path(path_str).read_text(encoding="utf-8-sig"))


def registration():
    return dict(command=sys.executable,args=["-B","-E","-s","-m","cerebellum","serve"],
                cwd=str(Path(__file__).resolve().parents[1]), startup_timeout_sec=20,tool_timeout_sec=60)


def codex_args():
    exe = shutil.which("codex")
    if not exe:
        raise FileNotFoundError("codex CLI not on PATH")
    args = [exe]
    for k,v in registration().items():
        args.extend(["-c",f"mcp_servers.rkf_cerebellum.{k}={json.dumps(v,ensure_ascii=False)}"])
    return args


def codex_config():
    """Return the minimal local registration, with JSON strings valid in TOML."""
    return "[mcp_servers.rkf_cerebellum]\n"+"".join(
        f"{k} = {json.dumps(v,ensure_ascii=False)}\n" for k,v in registration().items())


def main(argv: Optional[List[str]] = None, *, prog="rkf-cerebellum") -> int:
    parser = argparse.ArgumentParser(prog=prog, description="RKF compiler and MCP tools",
                                     epilog="From the repository root use python -m rkf finder --help for experiment commands.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    nav = sub.add_parser("guide", help="Browse tasks or search by keyword, module or tool")
    nav.add_argument("query", nargs="?", default="")
    nav.add_argument("--json", action="store_true", help="Print structured results")
    demo = sub.add_parser("demo", help="Run a fixed offline example")
    demo.add_argument("topic", choices=[t.key for t in TOPICS])
    check = sub.add_parser("check", help="Audit navigation, symbols, tests and tool coverage")
    check.add_argument("--sync", action="store_true", help="Refresh the generated task table in README.md")
    sub.add_parser("manifest", help="Print MCP tool manifest JSON schema for AI agents")
    sub.add_parser("architecture", help="Print Core vs Lab module boundary and promotion law")

    launch = sub.add_parser("codex",help="Launch Codex with the local tools for this session only")
    launch.add_argument("--check",action="store_true",help="Show the effective registration and exit")
    sub.add_parser("codex-config",help="Print a project-local TOML stanza for this Python environment")
    sub.add_parser("serve", help="Serve read-only MCP tools on stdio")
    call = sub.add_parser("call", help="Invoke any MCP tool without an MCP client")
    call.add_argument("name", choices=sorted(SCHEMAS))
    call.add_argument("--json", required=True, dest="json_path")
    inspect = sub.add_parser("inspect", help="Disassemble a local device object and reduce the result")
    inspect.add_argument("binary", type=Path)
    inspect.add_argument("--target", required=True, choices=sorted(TOOLS))
    inspect.add_argument("--entry", required=True)
    inspect.add_argument("--tools", type=Path)
    inspect.add_argument("--cta-threads", type=int)
    inspect.add_argument("--fast-bytes", type=int)
    inspect.add_argument("--out", type=Path)

    p_wit = sub.add_parser("witnesses", help="Query cross-chip Hardware Witness DB")
    p_wit.add_argument("--target", required=True)
    p_wit.add_argument("--fast-mem-bytes", type=int, default=None)
    p_wit.add_argument("--batch-m", type=int, default=None)
    p_wit.add_argument("--tags", nargs="*", default=None)

    for name in ("check-contract", "calibrate-hw", "search-regime", "audit-e2e"):
        p = sub.add_parser(name, help=f"Run Cerebellum primitive {name} from JSON input (or '-' for stdin)")
        p.add_argument("--json", required=True, dest="json_path")

    args = parser.parse_args(argv)

    if args.cmd == "codex":
        extra = ["mcp","get","rkf_cerebellum","--json"] if args.check else []
        return subprocess.run([*codex_args(),*extra],cwd=Path(__file__).resolve().parents[3]).returncode
    if args.cmd == "codex-config":
        sys.stdout.buffer.write(codex_config().encode("utf8"))
        return 0
    if args.cmd == "serve":
        return serve()
    if args.cmd == "guide":
        try:
            result = guide(args.query)
        except ValueError as exc:
            parser.error(str(exc))
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(render(result))
        return 0 if result["matches"] else 1
    if args.cmd == "check":
        from .maintenance import check_index
        result = check_index(sync=args.sync)
        exit_code = 0 if result["ok"] else 1
    elif args.cmd in ("call", "demo"):
        name = args.name if args.cmd == "call" else "rkf_demo"
        try:
            payload = _load_json_arg(args.json_path) if args.cmd == "call" else {"topic": args.topic}
            result = invoke(name, payload)
            exit_code = 0
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, RecursionError,
                AttributeError, ImportError, OSError) as exc:
            result = {"error": str(exc)[:280], "tool": name}
            exit_code = 2
    elif args.cmd == "inspect":
        result,dump = inspect_object(args.binary,args.target,args.entry,tools=args.tools,
                                     cta_threads=args.cta_threads,fast_bytes=args.fast_bytes)
        if args.out:
            archive(args.out,result,dump)
        exit_code = 0
    elif args.cmd == "manifest":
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

    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return exit_code
