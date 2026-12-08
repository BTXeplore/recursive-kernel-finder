"""Run V3 (80-layer Benders + Treewidth DAG) & V4 (Spatial NoC + 32-chip Galaxy) and Lean axiom audit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .combinatorial_solver import ContractionOp, solve_contraction_tiling
from .spatial_noc_router import (
    emit_spatial_lean_certificates,
    optimize_multichip_comm,
    optimize_spatial_layout,
)
from .whole_model_benders import (
    emit_whole_model_lean_certificates,
    solve_branching_dag_fpt,
    solve_whole_model_80l,
)


HERE = Path(__file__).resolve().parent
LEAN_DIR = HERE / "lean"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def build_v3_v4_atlas() -> dict:
    # 1. V3 Part A: Treewidth FPT Diamond-DAG Parallel Branch Join (GeGLU Gate || Up -> Mul).
    gate_op = ContractionOp("MLP_Gate_GeGLU", 1024, 10240, 3840, hessian_a=10, hessian_b=12)
    up_op = ContractionOp("MLP_Up_GeGLU", 1024, 10240, 3840, hessian_a=10, hessian_b=12)
    fpt_diamond = {}
    for chip in ("nvidia_sm89", "ascend_910c", "tenstorrent_blackhole"):
        rg = solve_contraction_tiling(gate_op, chip)
        ru = solve_contraction_tiling(up_op, chip)
        ba = [{"cost": x["traffic_bytes"], "err": x["err"], "label": f"G:{x['dtype_a']}x{x['dtype_b']}"} for x in rg["all_feasible"]]
        bb = [{"cost": x["traffic_bytes"], "err": x["err"], "label": f"U:{x['dtype_a']}x{x['dtype_b']}"} for x in ru["all_feasible"]]
        joined = solve_branching_dag_fpt(ba, bb, separator_cost=1024 * 10240 * 2, separator_err=0)
        fpt_diamond[chip] = {
            "raw_join_pairs": joined["raw_join_pairs"],
            "fpt_pruned_pairs": joined["fpt_pruned_pairs"],
            "frontier_size": joined["frontier_size"],
            "best_min_cost": joined["frontier"][0],
            "best_min_err": joined["frontier"][-1],
        }

    # 2. V3 Part B: 80-Layer (640-Contraction) Heterogeneous Whole-Model Benders + Dual!
    whole_80l = [solve_whole_model_80l(chip, num_layers=80) for chip in ("nvidia_sm89", "ascend_910c", "tenstorrent_blackhole")]
    cert_80l = emit_whole_model_lean_certificates(whole_80l, LEAN_DIR / "WholeModel80LCerts.lean")

    # 3. V4 Axis L & C: Blackhole 10x12 Spatial Placement + 32-Chip Galaxy Blackhole AllReduce!
    spatial_16 = optimize_spatial_layout(num_cores=16, chip_w=10, chip_h=12, offset_x=1, offset_y=2)
    spatial_8 = optimize_spatial_layout(num_cores=8, chip_w=10, chip_h=12, offset_x=2, offset_y=1)
    comm_table = optimize_multichip_comm()
    cert_spatial = emit_spatial_lean_certificates(spatial_16, LEAN_DIR / "SpatialNoCCerts.lean")

    # Save compact report (strip redundant per-layer mult array for lean JSON).
    compact_80l = []
    for c in whole_80l:
        copy = {k: v for k, v in c.items() if k not in ("frontier_by_mult", "layer_mults")}
        compact_80l.append(copy)

    atlas = {
        "v3_treewidth_diamond": fpt_diamond,
        "v3_whole_model_80l": compact_80l,
        "v3_lean_cert": cert_80l.name,
        "v4_spatial_layout_16c": spatial_16,
        "v4_spatial_layout_8c": spatial_8,
        "v4_multichip_comm": comm_table,
        "v4_lean_cert": cert_spatial.name,
    }
    (HERE / "v3-v4-grand-atlas.json").write_text(json.dumps(atlas, indent=2, ensure_ascii=False), encoding="utf-8")
    return atlas


def audit_v3_v4_lean_and_axioms(lean_bin: str) -> dict:
    """Compile all V3+V4 Lean modules with `-DwarningAsError=true` and run `#print axioms` audit."""
    if Path(lean_bin).is_file():
        lean_bin = str(Path(lean_bin).resolve())
    with TemporaryDirectory(prefix="rkf-v3v4-lean-") as tmp:
        tmp_path = Path(tmp)
        env = {**os.environ, "LEAN_PATH": tmp}
        mods = (
            "PrecisionLattice",
            "ContractionTiling",
            "TreewidthBenders",
            "WholeModel80LCerts",
            "SpatialCommGeometry",
            "SpatialNoCCerts",
        )
        for mod in mods:
            subprocess.run(
                [lean_bin, "-DwarningAsError=true", "-o", str(tmp_path / f"{mod}.olean"), f"{mod}.lean"],
                cwd=LEAN_DIR,
                env=env,
                check=True,
            )

        theorems = [
            "TreewidthBenders.parallel_pareto_congruence",
            "TreewidthBenders.scaleRD_preserves_monotone",
            "TreewidthBenders.selectPlan_sound",
            "TreewidthBenders.checkWholeModelDual_sound",
            "WholeModel80LCerts.nvidia_sm89.dual_80L_sound",
            "WholeModel80LCerts.ascend_910c.dual_80L_sound",
            "WholeModel80LCerts.tenstorrent_blackhole.dual_80L_sound",
            *(f"WholeModel80LCerts.{chip}.{name}"
              for chip in ("nvidia_sm89", "ascend_910c", "tenstorrent_blackhole")
              for name in ("primal_80L_feasible", "benders_gap_bracket")),
            "SpatialCommGeometry.manhattan_triangle",
            "SpatialCommGeometry.pairwise_le_bboxHalfPerim",
            "SpatialCommGeometry.mesh2D_strictly_fewer_steps_than_ring",
            "SpatialCommGeometry.sharded_offset_grid_safe",
            "SpatialNoCCerts.blackhole_subgrid_bijection_all",
            "SpatialNoCCerts.galaxy_32chip_mesh_beats_ring",
        ]
        audit_lines = [
            "import TreewidthBenders",
            "import WholeModel80LCerts",
            "import SpatialCommGeometry",
            "import SpatialNoCCerts",
            *(f"#print axioms {t}" for t in theorems),
        ]
        audit_file = tmp_path / "AxiomAuditV3V4.lean"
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
        if set(found) != set(theorems):
            raise RuntimeError(f"incomplete audit: {set(theorems) - set(found)}")
        return {"verified_theorems": found, "allowed_axioms": sorted(ALLOWED_AXIOMS)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", help="Optional Lean 4.36.0 executable for kernel + axiom audit")
    args = parser.parse_args()
    atlas = build_v3_v4_atlas()
    print("=== V3 PART A: TREEWIDTH FPT DIAMOND DAG (GeGLU Gate || Up) ===")
    for chip, info in atlas["v3_treewidth_diamond"].items():
        print(f"  {chip:22s}: raw_pairs={info['raw_join_pairs']:4d} -> fpt_pairs={info['fpt_pruned_pairs']:3d} -> frontier={info['frontier_size']:2d}")
    print("\n=== V3 PART B: 80-LAYER (640-CONTRACTION) WHOLE-MODEL BENDERS + DUAL ===")
    for c in atlas["v3_whole_model_80l"]:
        bp = c["auto_layer_bit_profile"]
        print(
            f"  {c['target']:22s}: space~10^{c['log10_combinatorial_space']:.1f} | "
            f"primal={c['primal_cost_bytes']/1e9:6.2f} GB | dual_LB={c['dual_lower_bound_bytes']/1e9:6.2f} GB | "
            f"gap={c['certified_duality_gap_pct']:.4f}% | bits(L0/mid/L79)={bp['layer_0_avg_bits']}/{bp['layer_mid_avg_bits']}/{bp['layer_last_avg_bits']}"
        )
    print("\n=== V4 AXIS L: BLACKHOLE 10x12 TENSIX SPATIAL CORE PLACEMENT (16 CORES) ===")
    s16 = atlas["v4_spatial_layout_16c"]
    print(
        f"  BEST={s16['best_layout']['layout']} (span={s16['best_layout']['bbox_half_perim_hops']} hops, "
        f"MST={s16['best_layout']['mst_total_hops']}, bijection_safe={s16['best_layout']['bijection_safe']}) "
        f"vs scattered (span={s16['scattered_baseline']['bbox_half_perim_hops']}, MST={s16['scattered_baseline']['mst_total_hops']}) "
        f"-> {s16['span_reduction_vs_scattered']}x span reduction"
    )
    print("\n=== V4 AXIS C: MULTI-CHIP ALLREDUCE (1D RING VS 2D MESH) ===")
    for row in atlas["v4_multichip_comm"]:
        print(
            f"  {row['topology']:32s}: Ring={row['ring_latency_steps']:2d} hops ({row['ring_est_us']:6.2f} us) vs "
            f"2D-Mesh={row['mesh2d_latency_steps']:2d} hops ({row['mesh2d_est_us']:6.2f} us) -> {row['hop_reduction']}x fewer hops ({row['est_speedup']}x faster)"
        )
    if args.lean:
        audit = audit_v3_v4_lean_and_axioms(args.lean)
        print(f"\n=== V3+V4 AXIOM AUDIT ({len(audit['verified_theorems'])} THEOREMS) ===")
        for thm, axs in audit["verified_theorems"].items():
            print(f"  OK {thm}: {axs if axs else 'no axioms (pure kernel!)'}")
