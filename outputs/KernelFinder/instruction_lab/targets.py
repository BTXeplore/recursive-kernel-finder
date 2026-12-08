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

    def to_dict(self):
        return asdict(self)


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
    l2_bytes=32 * 1024 * 1024,
    sync_protocol="warp_shfl_and_cta_bar_sync",
    notes="Ada Lovelace SM89: 32-lane warp, 128-bit LDG.E.128/STG.E.128, shfl.sync + bar.sync.",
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
    notes="Blackhole Tensix: 1.5 MiB software-managed L1 SRAM per core, 5 RISC-V baby cores, 32x32 tile FPU+SFPU (BFP8=1088B, BFP4=576B), dual 2D Mesh NoC.",
    tile_align=32,
)

TARGETS = {
    NVIDIA_SM89.name: NVIDIA_SM89,
    ASCEND_910C.name: ASCEND_910C,
    TENSTORRENT_BLACKHOLE.name: TENSTORRENT_BLACKHOLE,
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
