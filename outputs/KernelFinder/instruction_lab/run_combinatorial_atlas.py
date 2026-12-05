"""Generate the verified cross-chip combinatorial optimization & G42 Stage-2 atlas artifact."""
import json
from pathlib import Path

import torch

from .combinatorial_solver import (
    ContractionOp,
    branch_and_bound_pipeline,
    emit_g42_stage2_triton_kernel,
    g42_stage2_tiled_reference,
    lagrangian_dual_certificate,
    solve_contraction_tiling,
)
from .joint_planner import (
    emit_joint_lean_certificates,
    estimate_hessian_sensitivity,
    joint_lagrangian_sweep,
    joint_pareto_dp,
)
from .witness_feedback import WitnessFeedbackStore


HERE = Path(__file__).resolve().parent
KF_ROOT = HERE.parent


def build_atlas() -> dict:
    gemma = json.loads((KF_ROOT / "norm_formula.json").read_text(encoding="utf-8"))
    sizes = {"row": 724, "feature": 3840}

    # 1. Load or build compressed SM89 SASS witness cache.
    cache_path = HERE / "witness-cache-sm89.json"
    if cache_path.is_file():
        wstore = WitnessFeedbackStore.load(cache_path)
    else:
        wstore = WitnessFeedbackStore("nvidia_sm89")
        sched_dir = HERE / "evidence-3840-gemma" / "schedules"
        for tag, cta in (
            ("scalar_b128", 128), ("scalar_b256", 256),
            ("vec4_b128", 128), ("vec4_b256", 256),
            ("vec4_fma_b128", 128), ("vec4_fma_b256", 256),
        ):
            p = sched_dir / tag / "kernels.sass.txt"
            if p.is_file():
                wstore.ingest_sass_file(p, schedule_tag=tag, cta_threads=cta)
        wstore.compute_stage_pareto_pruning()
        wstore.save(cache_path)

    # 2. Cross-chip Joint Quantization + Fusion Co-Search.
    hess = estimate_hessian_sensitivity(gemma, sizes, num_samples=6, seed=1009)
    joint_by_chip = {}
    for target, trows, ws in (
        ("nvidia_sm89", 2, wstore),
        ("ascend_910c", 12, None),
        ("tenstorrent_blackhole", 64, None),
    ):
        rep = joint_pareto_dp(gemma, sizes, target_name=target, hessian_map=hess, witness_store=ws, tile_rows=trows)
        rep["lagrangian_sweep"] = joint_lagrangian_sweep(rep, lambdas=(0, 64, 1024, 16384, 65536, 1048576))
        joint_by_chip[target] = rep

    emit_joint_lean_certificates(joint_by_chip["nvidia_sm89"], HERE / "lean" / "JointFrontierCerts.lean")

    # 3. Stage-2 G42 MHC Zero-Materialization Contraction across 3 chips (T=4096).
    g42_op = ContractionOp(name="g42_mhc_proj", m=4096, n=24, k=20480, hessian_a=12, hessian_b=30, bits_c=32)
    g42_native_bytes = 4096 * 20480 * (2 + 2 + 2 + 4 + 4) + 24 * 20480 * 4 + 4096 * 24 * 4
    g42_stage1_bytes = 4096 * 20480 * (2 + 4 + 4) + 24 * 20480 * 4 + 4096 * 24 * 4
    g42_by_chip = {}
    for target, dtypes_a, dtypes_b in (
        ("nvidia_sm89", ("bf16", "fp8_e4m3", "fp4_e2m1"), ("fp32", "bf16", "fp8_e4m3", "fp4_e2m1")),
        ("ascend_910c", ("bf16", "fp8_e4m3"), ("fp32", "bf16", "fp8_e4m3")),
        ("tenstorrent_blackhole", ("bf16", "bfp8", "bfp4"), ("fp32", "bf16", "bfp8", "bfp4")),
    ):
        res = solve_contraction_tiling(g42_op, target, allowed_dtypes_a=dtypes_a, allowed_dtypes_b=dtypes_b)
        bf16_fp32 = next(
            (x for x in res["all_feasible"] if x["dtype_a"] == "bf16" and x["dtype_b"] == "fp32"),
            None,
        )
        best_any = res["frontier"][0]
        g42_by_chip[target] = {
            "exact_bf16_fp32": bf16_fp32,
            "best_quantized": best_any,
            "stage1_traffic_bytes": g42_stage1_bytes,
            "native_traffic_bytes": g42_native_bytes,
            "stage2_exact_vs_stage1_reduction": round(g42_stage1_bytes / bf16_fp32["traffic_bytes"], 2) if bf16_fp32 else None,
            "stage2_exact_vs_native_reduction": round(g42_native_bytes / bf16_fp32["traffic_bytes"], 2) if bf16_fp32 else None,
            "stage2_quant_vs_stage1_reduction": round(g42_stage1_bytes / best_any["traffic_bytes"], 2),
            "frontier": res["frontier"],
            "stats": res["stats"],
        }

    # Verify numerical parity of Stage-2 K-tiled reference vs exact FP64 (T=16, K=20480, tm=8, tk=512).
    rng = torch.Generator(device="cpu").manual_seed(3011)
    x_bf16 = torch.randn((16, 20480), generator=rng).bfloat16()
    x_bf16[0].fill_(0)
    w_fp32 = (torch.randn((24, 20480), generator=rng, dtype=torch.float32) * 0.02).contiguous()
    y_stage2 = g42_stage2_tiled_reference(x_bf16, w_fp32, eps=1e-20, tm=8, tk=512)
    x64 = x_bf16.double()
    y_fp64 = (x64 @ w_fp32.double().T) * torch.rsqrt(x64.square().mean(dim=1, keepdim=True) + 1e-20)
    g42_parity_err = float((y_stage2.double() - y_fp64).abs().max())

    # Emit Stage-2 Triton-Ascend fused kernel source.
    triton_src = emit_g42_stage2_triton_kernel(block_m=32, block_k=512)
    triton_path = HERE / "g42_stage2_fused_triton.py"
    triton_path.write_text(triton_src, encoding="utf-8")

    # 4. Exact A* Branch-and-Bound + Lagrangian Dual Optimality Proof across an 8-Contraction LLM Layer!
    layer_ops = [
        ContractionOp("G42_MHC_Proj", m=1024, n=24, k=20480, hessian_a=14, hessian_b=32),
        ContractionOp("Attn_Q_Proj",  m=1024, n=3840, k=3840, hessian_a=18, hessian_b=24),
        ContractionOp("Attn_K_Proj",  m=1024, n=1024, k=3840, hessian_a=22, hessian_b=28),
        ContractionOp("Attn_V_Proj",  m=1024, n=1024, k=3840, hessian_a=16, hessian_b=20),
        ContractionOp("Attn_O_Proj",  m=1024, n=3840, k=3840, hessian_a=15, hessian_b=18),
        ContractionOp("MLP_Gate_GeGLU", m=1024, n=10240, k=3840, hessian_a=10, hessian_b=12),
        ContractionOp("MLP_Up_GeGLU",   m=1024, n=10240, k=3840, hessian_a=10, hessian_b=12),
        ContractionOp("MLP_Down_Proj",  m=1024, n=3840, k=10240, hessian_a=12, hessian_b=16),
    ]
    bnb_by_chip = {}
    for target in ("nvidia_sm89", "ascend_910c", "tenstorrent_blackhole"):
        block_opts = []
        for op in layer_ops:
            res = solve_contraction_tiling(op, target)
            opts = [
                {
                    "op": op.name,
                    "label": f"{item['dtype_a']}x{item['dtype_b']}@({item['tile']['tm']},{item['tile']['tn']},{item['tile']['tk']})",
                    "cost": item["traffic_bytes"],
                    "err": item["err"],
                    "tile": item["tile"],
                    "dtype_a": item["dtype_a"],
                    "dtype_b": item["dtype_b"],
                }
                for item in res["frontier"]
            ]
            block_opts.append(opts)
        min_e = sum(min(o["err"] for o in b) for b in block_opts)
        max_e = sum(max(o["err"] for o in b) for b in block_opts)
        budget = min_e + int(0.18 * (max_e - min_e))
        bnb = branch_and_bound_pipeline(block_opts, error_budget=budget)
        dual = lagrangian_dual_certificate(block_opts, error_budget=budget, primal_cost=bnb["optimal_cost"])
        bnb_by_chip[target] = {
            "branch_and_bound": bnb,
            "lagrangian_dual": dual,
        }

    atlas = {
        "witness_store": wstore.to_dict(),
        "hessian_gemma_3840": hess,
        "joint_co_search": joint_by_chip,
        "g42_stage2": {
            "parity_max_abs_err_vs_fp64": g42_parity_err,
            "triton_kernel_file": triton_path.name,
            "chips": g42_by_chip,
        },
        "exact_pipeline_bnb": bnb_by_chip,
    }
    out_path = HERE / "combinatorial-atlas.json"
    out_path.write_text(json.dumps(atlas, indent=2), encoding="utf-8")
    return atlas


if __name__ == "__main__":
    atlas = build_atlas()
    print("=== G42 STAGE-2 ZERO-MATERIALIZATION (T=4096) ===")
    print(f"  CPU Stage-2 tiled parity vs FP64 max_abs_err = {atlas['g42_stage2']['parity_max_abs_err_vs_fp64']:.3e}")
    for chip, info in atlas["g42_stage2"]["chips"].items():
        ex = info["exact_bf16_fp32"]
        q = info["best_quantized"]
        print(
            f"  {chip:22s}: exact BF16xFP32 tile={ex['tile']} -> {ex['traffic_bytes']/1e6:.1f} MB "
            f"({info['stage2_exact_vs_stage1_reduction']}x vs Stage-1, {info['stage2_exact_vs_native_reduction']}x vs Native) | "
            f"best quant {q['dtype_a']}x{q['dtype_b']} -> {q['traffic_bytes']/1e6:.1f} MB ({info['stage2_quant_vs_stage1_reduction']}x vs Stage-1)"
        )
    print("\n=== 8-CONTRACTION LLM LAYER: EXACT A* BRANCH-AND-BOUND + LAGRANGIAN DUAL ===")
    for chip, info in atlas["exact_pipeline_bnb"].items():
        b = info["branch_and_bound"]
        d = info["lagrangian_dual"]
        st = b["stats"]
        print(
            f"  {chip:22s}: raw_space={st['raw_combinatorial_space']:>10,d} | expanded={st['nodes_expanded']:>5d} "
            f"(pruned {st['effective_pruning_pct']:.4f}%) | optimal={b['optimal_cost']/1e6:.1f} MB | "
            f"dual_LB={d['dual_lower_bound']/1e6:.1f} MB | certified_gap={d['certified_duality_gap_pct']:.4f}% | "
            f"proved_opt={b['proved_optimal']}"
        )
