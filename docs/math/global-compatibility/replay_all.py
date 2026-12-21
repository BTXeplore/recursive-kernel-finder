"""Offline checks for the joint-cost study. No model, tokens or network."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
KF = HERE.parents[2] / "outputs" / "KernelFinder"
CASES = """
check_price.py
A/verify.py A/check_varying.py A/check_shift.py
B/check.py B/check_shift.py B/test_close.py B/test_innovation.py B/table_test.py
mask/check.py mask/check_precision.py
anchor/word_plan.py anchor/check_selection.py
search/test_global_check.py search/transfer.py
""".split()
SYMBOLIC = ["anchor/check.py", "anchor/check_round2.py", "anchor/check_jordan.py"]


def run(cmd, cwd):
    result = subprocess.run(cmd, cwd=cwd, text=True, encoding="utf8",
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise SystemExit(result.stderr[-1300:] or result.stdout[-1300:] or "check failed")
    print("OK", " ".join(map(str, cmd[1:])), flush=True)
    return result.stdout


def main(args):
    py = [sys.executable, "-B", "-X", "utf8"]
    std = py + ["-I", "-S", "-Werror"]
    run(py + ["-S", "-m", "unittest", "instruction_lab.consumer.test_block_price",
              "service_model.test_compatibility"], KF)
    for name in CASES:
        case = HERE/name
        run(std+[case.name], case.parent)
    if args.symbolic:
        for name in SYMBOLIC:
            case = HERE/name
            run(py+[case.name], case.parent)
    if args.lean:
        run(["lean", "-DwarningAsError=true", "GlobalPrice.lean"], HERE)
    suffix = [] if args.first else ["--service", "evidence"]
    screen = json.loads(run(std+["search/global_check.py", *suffix], HERE))
    service = json.loads(run(std+["protocol/replay.py", *(["--inputs-only"] if args.first else [])], HERE))
    analysis = json.loads(run(std+["experiment.py", *([] if args.first else ["--full"])], HERE))
    if not screen["device"]["lock_matches"] or service["candidate"] != "row2":
        raise SystemExit("identity mismatch")
    print("Scope:", service["scope"])
    if not args.first:
        print("Paired rounds above both speed lines:", service["both_count"])
        print("Throughput and operational gates:", service["throughput_acceptance_kv_preemption_all_pass"])
        print("Pooled rate change in percent:", analysis["actual"]["total"]["factor_pct"]["rate_ratio"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", action="store_true", help="no final score, use only screen and G1")
    parser.add_argument("--symbolic", action="store_true", help="also run SymPy checks")
    parser.add_argument("--lean", action="store_true", help="also check Lean 4.36 propositions")
    main(parser.parse_args())
