"""Run V2 E-Graph algebraic rewrites, Max-Plus double-buffer scheduling, and Lean axiom audit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .combinatorial_solver import ContractionOp
from .egraph_rewriter import Add, Inv, Mul, RSum, Var, emit_egraph_lean_certificates, saturate_and_extract
from .maxplus_scheduler import solve_maxplus_contraction


HERE = Path(__file__).resolve().parent
LEAN_DIR = HERE / "lean"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def build_v2_showcase() -> dict:
    # 1. V2 Axis R: Untrusted E-Graph saturation -> shortest certified Lean 4 rewrite traces.
    egraph_specs = [
        {
            "name": "g42_dual_scale_hoist",
            "title": "G42 / RMSNorm 双分支归约合并 + 标量外提",
            "start": Add(
                RSum(20480, Mul(Mul(Var(0), Inv(0)), Var(1))),
                RSum(20480, Mul(Mul(Var(0), Inv(0)), Var(2))),
            ),
            "vars": {0: "x[k]", 1: "w1[k]", 2: "w2[k]"},
            "invs": {0: "inv_rms"},
        },
        {
            "name": "quant_double_scale_hoist",
            "title": "量化激活/权重双缩放因子合并外提",
            "start": RSum(3840, Mul(Mul(Var(0), Inv(0)), Mul(Inv(1), Var(1)))),
            "vars": {0: "x_q[k]", 1: "w_q[k]"},
            "invs": {0: "s_x", 1: "s_w"},
        },
        {
            "name": "shared_input_contraction_fuse",
            "title": "共享输入并行线性收缩合并与公因式提取",
            "start": Add(
                RSum(3840, Mul(Var(0), Var(1))),
                RSum(3840, Mul(Var(0), Var(2))),
            ),
            "vars": {0: "x[k]", 1: "w_a[k]", 2: "w_b[k]"},
            "invs": {},
        },
    ]

    egraph_cases = []
    egraph_summary = []
    for spec in egraph_specs:
        res = saturate_and_extract(spec["start"], max_states=1500, max_depth=8)
        egraph_cases.append({"name": spec["name"], "result": res})
        egraph_summary.append({
            "name": spec["name"],
            "title": spec["title"],
            "before": res["start_expr"].pretty(spec["vars"], spec["invs"]),
            "after": res["best_expr"].pretty(spec["vars"], spec["invs"]),
            "start_cost": res["start_cost"],
            "best_cost": res["best_cost"],
            "cost_reduction_pct": res["cost_reduction_pct"],
            "trace_steps": len(res["trace"]),
            "trace": [[list(p), r] for p, r in res["trace"]],
            "eclass_states_explored": res["eclass_states_explored"],
            "lean_theorem": f"EGraphRewriteCerts.{spec['name']}_equiv",
        })

    cert_path = emit_egraph_lean_certificates(egraph_cases, LEAN_DIR / "EGraphRewriteCerts.lean")

    # 2. V2 Axis S: Max-Plus double-buffering (bufs=2) vs serial (bufs=1) across 3 chips.
    mp_ops = [
        (ContractionOp("Attn_Q_Proj", 1024, 3840, 3840), {
            "nvidia_sm89": ("fp8_e4m3", "fp8_e4m3"),
            "ascend_910c": ("fp8_e4m3", "fp8_e4m3"),
            "tenstorrent_blackhole": ("bfp8", "bfp8"),
        }),
        (ContractionOp("MLP_Gate_GeGLU", 1024, 10240, 3840), {
            "nvidia_sm89": ("fp4_e2m1", "fp8_e4m3"),
            "ascend_910c": ("fp4_e2m1", "fp8_e4m3"),
            "tenstorrent_blackhole": ("bfp4", "bfp8"),
        }),
        (ContractionOp("G42_MHC_Proj", 4096, 24, 20480), {
            "nvidia_sm89": ("bf16", "fp32"),
            "ascend_910c": ("bf16", "fp32"),
            "tenstorrent_blackhole": ("bfp8", "bf16"),
        }),
    ]
    maxplus_results = []
    for op, chip_dtypes in mp_ops:
        for chip, (da, db) in chip_dtypes.items():
            maxplus_results.append(solve_maxplus_contraction(op, chip, da, db))

    report = {
        "egraph_cert_file": cert_path.name,
        "egraph_rewrites": egraph_summary,
        "maxplus_schedules": maxplus_results,
    }
    (HERE / "v2-showcase.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def audit_v2_lean_and_axioms(lean_bin: str) -> dict:
    """Compile V2 Lean modules with `-DwarningAsError=true` and run a `grh-lean`-style `#print axioms` audit."""
    if Path(lean_bin).is_file():
        lean_bin = str(Path(lean_bin).resolve())
    with TemporaryDirectory(prefix="rkf-v2-lean-") as tmp:
        tmp_path = Path(tmp)
        env = {**os.environ, "LEAN_PATH": tmp}
        for mod in ("MaxPlusPipeline", "AlgebraicRewrite", "EGraphRewriteCerts"):
            subprocess.run(
                [lean_bin, "-DwarningAsError=true", "-o", str(tmp_path / f"{mod}.olean"), f"{mod}.lean"],
                cwd=LEAN_DIR,
                env=env,
                check=True,
            )

        # Build a temporary axiom-audit driver file checking key V2 theorems.
        theorems = [
            "MaxPlusPipeline.sim2Aux_closed",
            "MaxPlusPipeline.overlap2_le_serial2",
            "MaxPlusPipeline.overlap2_strictly_faster",
            "MaxPlusPipeline.overlap3_le_serial3",
            "AlgebraicRewrite.verifyTrace_sound",
            "EGraphRewriteCerts.g42_dual_scale_hoist_equiv",
            "EGraphRewriteCerts.quant_double_scale_hoist_equiv",
            "EGraphRewriteCerts.shared_input_contraction_fuse_equiv",
        ]
        audit_lines = [
            "import MaxPlusPipeline",
            "import AlgebraicRewrite",
            "import EGraphRewriteCerts",
            *(f"#print axioms {t}" for t in theorems),
        ]
        audit_file = tmp_path / "AxiomAudit.lean"
        audit_file.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [lean_bin, str(audit_file)],
            cwd=LEAN_DIR,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        found = {}
        for line in proc.stdout.splitlines():
            line = line.strip()
            if "depends on axioms:" in line:
                name, rest = line.split("depends on axioms:", 1)
                axs = [a.strip() for a in rest.strip().strip("[]").split(",") if a.strip()]
                bad = [a for a in axs if a not in ALLOWED_AXIOMS]
                if bad:
                    raise RuntimeError(f"disallowed axioms in {name.strip()}: {bad}")
                found[name.strip().strip("'")] = axs
            elif "does not depend on any axioms" in line:
                name = line.split("does not depend on any axioms", 1)[0].strip().strip("'")
                found[name] = []
        return {"verified_theorems": found, "allowed_axioms": sorted(ALLOWED_AXIOMS)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", help="Optional Lean 4.36.0 executable for immediate kernel & axiom audit")
    args = parser.parse_args()
    rep = build_v2_showcase()
    print("=== V2 AXIS R: E-GRAPH EQUALITY SATURATION -> LEAN 4 PROOF TRACES ===")
    for item in rep["egraph_rewrites"]:
        print(f"  {item['name']:30s} | cost {item['start_cost']:4d} -> {item['best_cost']:4d} (-{item['cost_reduction_pct']:5.1f}%) | {item['trace_steps']} steps | states={item['eclass_states_explored']}")
        print(f"    BEFORE: {item['before']}")
        print(f"    AFTER : {item['after']}")
    print("\n=== V2 AXIS S: MAX-PLUS DOUBLE-BUFFER (bufs=2) VS SERIAL (bufs=1) ===")
    for m in rep["maxplus_schedules"]:
        w = m["winner"]
        sb = m["best_serial_buf1"]
        db = m["best_double_buf2"]
        s_str = f"b1@({sb['tile']['tm']},{sb['tile']['tn']},{sb['tile']['tk']})={sb['total_cycles']:,d}" if sb else "none"
        d_str = f"b2@({db['tile']['tm']},{db['tile']['tn']},{db['tile']['tk']})={db['total_cycles']:,d}" if db else "none"
        print(f"  {m['target']:22s} {m['op']:15s} ({m['dtype_a']}x{m['dtype_b']}): WINNER=bufs:{m['winner_bufs']} ({m['double_vs_serial_cycle_speedup']}x) | {s_str} vs {d_str}")
    if args.lean:
        audit = audit_v2_lean_and_axioms(args.lean)
        print(f"\n=== GRH-LEAN STYLE AXIOM AUDIT (0 sorryAx, standard axioms only) ===")
        for thm, axs in audit["verified_theorems"].items():
            print(f"  OK {thm}: {axs if axs else 'no axioms (pure kernel!)'}")
