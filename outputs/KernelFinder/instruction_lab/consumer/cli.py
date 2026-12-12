"""Lightweight registration: normal finder commands do not import NumPy or CuPy."""
import json
from pathlib import Path


def add_arguments(sub):
    p = sub.add_parser("consumers", help="infer two integer readouts and synthesize their formula")
    p.add_argument("file", type=Path)
    p.add_argument("--domain", choices=("Z", "uint32"), required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--verify-lean", action="store_true", help="check the coefficient witness and all-depth contract in Lean 4")
    q = sub.add_parser("discover-rules", help="recover and certify the complete two-readout table")
    for command in (p,q):
        command.add_argument("--engine", choices=("numpy","cuda"), default="numpy")
    q.add_argument("--verify-lean", action="store_true", help="check all 6561 integer and uint32 certificates")
    q.add_argument("--lean-jobs", type=int, default=1)
    q.add_argument("--cross-check", action="store_true", help="also compare the independent CPU enumeration")
    x = sub.add_parser("tensor-powers", help="compare the two integer XOR programs in product counts")
    x.add_argument("--max-n", type=int, default=12)
    f = sub.add_parser("check-invariant", help="check whether box errors can repair an affine invariant")
    f.add_argument("file", type=Path)


def run(args):
    if args.command == "tensor-powers":
        from .xor_power import count_table
        if not 0 <= args.max_n <= 128:
            raise ValueError("expected 0 <= max-n <= 128")
        return count_table(args.max_n)
    if args.command == "check-invariant":
        from .pencil import linear_conflict
        spec = json.loads(args.file.read_text(encoding="utf8"))
        if not isinstance(spec, dict) or set(spec) != {"residual_lower", "tolerance", "weights", "radii"}:
            raise ValueError("provide residual_lower, tolerance, weights and radii")
        if not all(isinstance(spec[k],list) for k in ("weights","radii")):
            raise ValueError("weights and radii must be lists")
        return linear_conflict(**spec)
    if args.command == "consumers":
        from .readout import plan, emit_plan
        result = plan(json.loads(args.file.read_text(encoding="utf8")),
                      domain=args.domain, cuda=args.engine=="cuda")
        if args.verify_lean:
            from instruction_lab.tensor_factors import Factor
            from .certificate import verify
            result["lean"] = verify(result["chosen"]["target"],
                                    tuple(Factor(**v) for v in result["integer_factors"]))
        if args.output:
            emit_plan(result,args.output)
        return result
    if args.command == "discover-rules":
        from .synthesis import compile_bank
        if args.cross_check and args.engine != "cuda":
            raise ValueError("cross-check requires --engine cuda")
        receipt, base, table = compile_bank(args.engine=="cuda")
        if args.cross_check:
            other, cpu_base, cpu = compile_bank(False)
            if (base != cpu_base or table != cpu or receipt["word"] != other["word"]
                    or receipt["witness_sha256"] != other["witness_sha256"]):
                raise ArithmeticError("CPU/GPU disagreement")
            receipt["cpu_rechecked"] = True
        if args.verify_lean:
            from .certificate import verify_all
            receipt["lean_replay"] = verify_all(table,args.lean_jobs)
        return receipt
    raise ValueError("unknown consumer command")
