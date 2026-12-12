"""Hardware target specifications and backend-agnostic stage resource analysis."""
from dataclasses import asdict, dataclass
from math import ceil, prod


@dataclass(frozen=True)
class TargetSpec:
    name: str
    vendor: str
    arch: str
    backend: str
    disassembler: str
    engines: tuple
    warp_or_vector_lanes: int
    vec_fp32_width: int
    candidate_blocks: tuple
    onchip_fast_bytes: int
    l2_bytes: int
    sync_protocol: str
    notes: str
    tile_align: int = 1
    # Unified Decoupled Scratchpad Machine (DSM) extensions (backward-compatible defaults).
    usable_fast_bytes: int | None = None
    tile_align_3d: tuple = (1, 1, 1)
    mat_native_dtypes: tuple = ()
    interconnect: str = "single_chip"
    memory_spaces: tuple = ()
    core_counts: tuple = ()

    @property
    def effective_fast_bytes(self) -> int:
        return self.usable_fast_bytes if self.usable_fast_bytes is not None else self.onchip_fast_bytes

    def to_dict(self):
        data = asdict(self)
        data["effective_fast_bytes"] = self.effective_fast_bytes
        return data


NVIDIA_SM89 = TargetSpec(
    name="nvidia_sm89",
    vendor="NVIDIA",
    arch="sm_89",
    backend="ptx_sass",
    disassembler="nvdisasm",
    engines=("vec", "mat", "dma"),
    warp_or_vector_lanes=32,
    vec_fp32_width=4,
    candidate_blocks=(32, 64, 128, 256),
    onchip_fast_bytes=48 * 1024,
    l2_bytes=24 * 1024 * 1024,  # RTX 4060 Laptop (AD107) physical L2 = 24 MiB
    sync_protocol="warp_shfl_and_cta_bar_sync",
    notes="Ada Lovelace SM89 (AD107 RTX 4060 Laptop): 24 SMs, 24 MiB L2, 32-lane warp, 128-bit LDG.E.128/STG.E.128, shfl.sync + bar.sync.",
    usable_fast_bytes=48 * 1024,
    tile_align_3d=(1, 1, 4),
    mat_native_dtypes=("tf32", "bf16", "fp16", "fp8_e4m3", "int8"),
    interconnect="pcie_single",
    memory_spaces=(("smem", 48 * 1024), ("l2", 24 * 1024 * 1024)),
    core_counts=(("sm", 24),),
)

ASCEND_910B3 = TargetSpec(
    name="ascend_910b3",
    vendor="Huawei",
    arch="ascend910b3",
    backend="triton_ascend_bisheng",
    disassembler="llvm-objdump",
    engines=("mat", "vec", "dma"),
    warp_or_vector_lanes=64,
    vec_fp32_width=8,
    candidate_blocks=(64, 128, 256),
    onchip_fast_bytes=192 * 1024,
    l2_bytes=192 * 1024 * 1024,
    sync_protocol="mode2_cross_core_event_flags",
    notes="DaVinci A2 (910B3): 20 AIC : 40 AIV (1:2), 192 KiB physical AIV UB (~168 KiB usable), 512 KiB AIC L1, 16x16 Cube fractal (no native IEEE FP32xFP32 Cube).",
    tile_align=16,
    usable_fast_bytes=168 * 1024,
    tile_align_3d=(16, 16, 16),
    mat_native_dtypes=("bf16", "fp16", "int8"),
    interconnect="hccs_mesh",
    memory_spaces=(("ub", 192 * 1024), ("ub_usable", 168 * 1024), ("aic_l1", 512 * 1024), ("l2", 192 * 1024 * 1024)),
    core_counts=(("aic", 20), ("aiv", 40)),
)

ASCEND_910C = TargetSpec(
    name="ascend_910c",
    vendor="Huawei",
    arch="ascend910c",
    backend="ascend_c_plan",
    disassembler="llvm-objdump",
    engines=("mat", "vec", "dma"),
    warp_or_vector_lanes=64,
    vec_fp32_width=8,
    candidate_blocks=(64, 128, 256),
    onchip_fast_bytes=256 * 1024,
    l2_bytes=192 * 1024 * 1024,
    sync_protocol="mode2_cross_core_event_flags",
    notes="DaVinci AIC:AIV 1:2, 256 KiB AIV UB, 512 KiB AIC L1, GM/L2 tile handoff via mode 2 flags.",
    # Preserve the published scalar traffic model. Cube schedules use tile_align_3d.
    tile_align=1,
    usable_fast_bytes=224 * 1024,
    tile_align_3d=(16, 16, 16),
    mat_native_dtypes=("bf16", "fp16", "fp8_e4m3", "int8"),
    interconnect="hccs_superpod",
    memory_spaces=(("ub", 256 * 1024), ("ub_usable", 224 * 1024), ("aic_l1", 512 * 1024), ("l2", 192 * 1024 * 1024)),
    core_counts=(("aic", 24), ("aiv", 48)),
)

TENSTORRENT_BLACKHOLE = TargetSpec(
    name="tenstorrent_blackhole",
    vendor="Tenstorrent",
    arch="blackhole_tensix",
    backend="tt_metalium_plan",
    disassembler="tt-metal-disasm",
    engines=("fpu", "sfpu", "noc"),
    warp_or_vector_lanes=32,
    vec_fp32_width=8,
    candidate_blocks=(32, 64, 128),
    onchip_fast_bytes=1536 * 1024,
    l2_bytes=1536 * 1024 * 120,
    sync_protocol="l1_circular_buffer_and_2d_noc",
    notes="Blackhole Tensix: 1.5 MiB physical L1 SRAM per core (~1.375 MiB usable after fw/runtime reserve), 5 RISC-V baby cores, 32x32 tile FPU+SFPU (BFP8=1088B, BFP4=576B), dual 2D Torus NoC0/NoC1.",
    tile_align=32,
    usable_fast_bytes=1408 * 1024,
    tile_align_3d=(32, 32, 32),
    mat_native_dtypes=("bfp4", "bfp8", "bf16", "fp16"),
    interconnect="2d_torus_400gbe",
    memory_spaces=(("l1", 1536 * 1024), ("l1_usable", 1408 * 1024)),
    core_counts=(("tensix", 120),),
)

GOOGLE_TPU_V6E = TargetSpec(
    name="google_tpu_v6e",
    vendor="Google",
    arch="tpu_v6e_trillium",
    backend="pallas_mosaic_xla",
    disassembler="xla_hlo_llo_dump",
    engines=("mat", "vec", "dma"),
    warp_or_vector_lanes=128,
    vec_fp32_width=8,
    candidate_blocks=(128, 256),
    onchip_fast_bytes=32 * 1024 * 1024,
    l2_bytes=32 * 1024 * 1024,
    sync_protocol="dma_semaphore_and_vliw_barriers",
    notes="Google TPU v6e (Trillium) Decoupled Scratchpad Machine: 256x256 MXU (BF16/FP8->FP32), 8x128 VPU, software-managed 32 MiB VMEM + SMEM, async HBM<->VMEM DMA semaphores, 2D Torus ICI.",
    tile_align=8,
    usable_fast_bytes=28 * 1024 * 1024,
    tile_align_3d=(8, 128, 128),
    mat_native_dtypes=("bf16", "fp8_e4m3", "int8"),
    interconnect="2d_torus_ici",
    memory_spaces=(("vmem", 32 * 1024 * 1024), ("vmem_usable", 28 * 1024 * 1024), ("smem", 1024 * 1024)),
    core_counts=(("tensorcore", 1), ("mxu", 2)),
)

NVIDIA_SM100 = TargetSpec(
    name="nvidia_sm100",
    vendor="NVIDIA",
    arch="sm_100",
    backend="ptx_sass_tcgen05",
    disassembler="nvdisasm",
    engines=("vec", "mat", "dma", "comm"),
    warp_or_vector_lanes=32,
    vec_fp32_width=4,
    candidate_blocks=(64, 128, 192, 240, 256),
    onchip_fast_bytes=228 * 1024,
    l2_bytes=126 * 1024 * 1024,
    sync_protocol="tma_mbarrier_cluster_2cta_and_pdl",
    notes=(
        "Blackwell SM100 (DeepInfer production target): 2-CTA clusters, tcgen05 UMMA + 256 KiB TMEM (512 cols), "
        "228 KiB usable SMEM, 64,512-reg warpgroup reconfiguration budget, TMA + PDL + NVLink SymBuffer, native MXFP8/MXFP4."
    ),
    tile_align=16,
    usable_fast_bytes=228 * 1024,
    tile_align_3d=(16, 128, 32),
    mat_native_dtypes=("tf32", "bf16", "fp16", "fp8_e4m3", "fp4_e2m1"),
    interconnect="nvlink_symm_mem",
    memory_spaces=(
        ("smem", 228 * 1024),
        ("tmem", 256 * 1024),
        ("reg_reconfig_budget", 64512 * 4),
        ("l2", 126 * 1024 * 1024),
    ),
    core_counts=(("sm", 128), ("cta_cluster_2sm", 64)),
)

ASCEND_950DT = TargetSpec(
    name="ascend_950dt",
    vendor="Huawei",
    arch="ascend950dt",
    backend="ascend_c_bisheng_cann93",
    disassembler="llvm-objdump",
    engines=("mat", "vec", "dma", "comm"),
    warp_or_vector_lanes=64,
    vec_fp32_width=8,
    candidate_blocks=(64, 128, 256),
    onchip_fast_bytes=256 * 1024,
    l2_bytes=192 * 1024 * 1024,
    sync_protocol="mix_1aic_2aiv_intrablock_ffts_and_hccs_symm",
    notes=(
        "Ascend 950DT (DeepInfer CANN 9.3 target): __mix__(1, 2) 1 AIC : 2 AIV heterogeneous megakernels, "
        "512 KiB AIC L1 (dual-bank), 64 KiB L0A/L0B, 256 KiB L0C, 256 KiB AIV UB, 16 intra-block flags, "
        "32 buffer IDs, native HF32/BF16/FP8/MXFP4 + HCCS SymBuffer."
    ),
    tile_align=16,
    usable_fast_bytes=256 * 1024,
    tile_align_3d=(16, 16, 32),
    mat_native_dtypes=("hf32", "bf16", "fp16", "fp8_e4m3", "fp4_e2m1", "int8"),
    interconnect="hccs_symm_supernode",
    memory_spaces=(
        ("ub", 256 * 1024),
        ("aic_l1", 512 * 1024),
        ("l0a", 64 * 1024),
        ("l0b", 64 * 1024),
        ("l0c", 256 * 1024),
        ("l2", 192 * 1024 * 1024),
    ),
    core_counts=(("aic", 32), ("aiv", 64)),
)

TARGETS = {
    NVIDIA_SM89.name: NVIDIA_SM89,
    NVIDIA_SM100.name: NVIDIA_SM100,
    ASCEND_910B3.name: ASCEND_910B3,
    ASCEND_910C.name: ASCEND_910C,
    ASCEND_950DT.name: ASCEND_950DT,
    TENSTORRENT_BLACKHOLE.name: TENSTORRENT_BLACKHOLE,
    GOOGLE_TPU_V6E.name: GOOGLE_TPU_V6E,
}


def dsm_profile(target: TargetSpec) -> dict:
    """Return a unified Decoupled Scratchpad Machine (DSM) capability summary for any target."""
    return {
        "name": target.name,
        "vendor": target.vendor,
        "arch": target.arch,
        "engines": list(target.engines),
        "physical_fast_bytes": target.onchip_fast_bytes,
        "usable_fast_bytes": target.effective_fast_bytes,
        "l2_bytes": target.l2_bytes,
        "tile_align_3d": list(target.tile_align_3d),
        "mat_native_dtypes": list(target.mat_native_dtypes),
        "interconnect": target.interconnect,
        "memory_spaces": dict(target.memory_spaces),
        "core_counts": dict(target.core_counts),
        "is_software_scratchpad": target.vendor in ("Google", "Huawei", "Tenstorrent"),
    }


def get_target(name):
    if name not in TARGETS:
        raise ValueError(f"unknown target {name!r}; expected one of {sorted(TARGETS)}")
    return TARGETS[name]


def stage_resource_profile(stage, steps_by_name, shapes, dims, target=NVIDIA_SM89, dtype_bytes=4):
    """Estimate backend-agnostic memory traffic, live working set, and tiling advice."""
    def elem_count(name):
        return prod(dims[axis] for axis in shapes[name])

    read_elements = sum(elem_count(name) for name in stage.reads)
    write_elements = sum(elem_count(name) for name in stage.writes)
    total_elements = read_elements + write_elements

    # Peak simultaneous feature-axis buffers per row inside this stage.
    width = dims.get("feature", 1)
    rows = dims.get("row", 1)
    live = {name for name in stage.reads if "feature" in shapes[name]}
    peak_live_features = len(live)
    for index, name in enumerate(stage.equations):
        if "feature" in shapes[name]:
            live.add(name)
            peak_live_features = max(peak_live_features, len(live))
        remaining_uses = set()
        for later in stage.equations[index + 1:]:
            remaining_uses.update(steps_by_name[later]["uses"])
        # External stage writes can be streamed out immediately on definition.
        live = {v for v in live if v in remaining_uses}

    row_working_bytes = peak_live_features * width * dtype_bytes
    total_working_bytes = total_elements * dtype_bytes
    fits_onchip_single_row = row_working_bytes <= target.onchip_fast_bytes

    # Recommend tile_rows and slot count for multi-engine handoff (especially Ascend L2/UB).
    if row_working_bytes == 0:
        tile_rows = rows
    else:
        max_rows_in_fast = max(1, target.onchip_fast_bytes // max(1, row_working_bytes))
        tile_rows = min(rows, max_rows_in_fast)
    tile_count = ceil(rows / max(1, tile_rows))
    recommended_slots = 2 if tile_count >= 2 else 1

    return {
        "stage": stage.name,
        "equations": list(stage.equations),
        "reads": list(stage.reads),
        "writes": list(stage.writes),
        "read_elements": read_elements,
        "write_elements": write_elements,
        "logical_io_elements": total_elements,
        "logical_io_bytes": total_working_bytes,
        "peak_live_feature_tensors": peak_live_features,
        "row_working_bytes": row_working_bytes,
        "fits_onchip_single_row": fits_onchip_single_row,
        "recommended_tile_rows": tile_rows,
        "recommended_tile_count": tile_count,
        "recommended_handoff_slots": recommended_slots,
        "target": target.name,
    }


def emit_ascend_handoff_plan(recipe, report, chain, shapes, target=ASCEND_910C, dtype_bytes=4):
    """Emit a deterministic Ascend 910C multi-stage tiling and mode-2 sync specification.

    This produces a compile/planning artifact only; it never fabricates NPU timing or execution.
    """
    dims = report["axis_sizes"]
    steps_by_name = {step["name"]: step for step in report["steps"]}
    stage_profiles = [
        stage_resource_profile(stage, steps_by_name, shapes, dims, target=target, dtype_bytes=dtype_bytes)
        for stage in chain
    ]
    handoffs = []
    for index in range(len(chain) - 1):
        producer = chain[index]
        consumer = chain[index + 1]
        crossing = [name for name in producer.writes if name in consumer.reads]
        crossing_row_bytes = sum(
            (dims["feature"] if "feature" in shapes[name] else 1) * dtype_bytes for name in crossing
        )
        tile_rows = min(stage_profiles[index]["recommended_tile_rows"],
                        stage_profiles[index + 1]["recommended_tile_rows"])
        slot_bytes = crossing_row_bytes * tile_rows
        slots = 2 if (slot_bytes * 2 <= target.l2_bytes // 4 and dims["row"] > tile_rows) else 1
        handoffs.append({
            "between": [producer.name, consumer.name],
            "crossing_tensors": crossing,
            "tile_rows": tile_rows,
            "tiles": ceil(dims["row"] / max(1, tile_rows)),
            "slots": slots,
            "slot_bytes": slot_bytes,
            "total_ring_bytes": slot_bytes * slots,
            "sync_protocol": target.sync_protocol,
            "mode2_flags": [
                {"slot": s, "ready_flag": 8 + (index * 2 + s) % 8,
                 "recycle_flag": 4 + (index * 2 + s) % 4}
                for s in range(slots)
            ],
        })
    return {
        "target": target.to_dict(),
        "execution_status": "planning_only_no_ascend_npu",
        "shape": dims,
        "plan_key": "/".join(stage.name for stage in chain),
        "stages": stage_profiles,
        "handoffs": handoffs,
        "total_logical_io_elements": sum(s["logical_io_elements"] for s in stage_profiles),
        "total_logical_io_bytes": sum(s["logical_io_bytes"] for s in stage_profiles),
    }
