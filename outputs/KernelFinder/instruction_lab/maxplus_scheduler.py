"""Max-Plus Hardware Pipeline Overlap Scheduler (V2 Axis S).

Models serial (`bufs = 1`) vs double-buffered overlapped (`bufs = 2`) execution across
NVIDIA SM89, Huawei Ascend 910C, and Tenstorrent Blackhole using the exact Max-Plus algebra
formalized in `MaxPlusPipeline.lean` and the calibrated block-float byte model in `ContractionTiling.lean`.

Note: All cycle estimates here are analytical roofline / Max-Plus planning figures,
distinct from measured on-device wall-clock microseconds.
"""
from dataclasses import asdict, dataclass

from .combinatorial_solver import (
    ContractionOp,
    TileSpec,
    ceil_div,
    contraction_grid,
    matrix_bytes,
    tile_onchip_bytes,
    tiled_traffic_bytes,
)
from .joint_planner import DEFAULT_DTYPES_BY_TARGET, DTYPES
from .targets import get_target


@dataclass(frozen=True)
class PipelineProfile:
    """Analytical per-chip DMA bandwidth and compute throughput parameters (1 GHz normalized cycles)."""
    target_name: str
    dma_bytes_per_cycle: int    # effective off-chip bytes per normalized cycle
    macs_per_cycle: int         # effective MACs (2 FLOPs) per normalized cycle
    stages: int                 # 2 = DMA+Compute, 3 = DMA+Mat+Vec
    notes: str


PIPELINE_PROFILES = {
    "nvidia_sm89": PipelineProfile(
        target_name="nvidia_sm89",
        dma_bytes_per_cycle=256,
        macs_per_cycle=32768,
        stages=2,
        notes="SM89 analytical roofline (256 GB/s GDDR6, ~65 TFLOPS tensor @ 1GHz normalized).",
    ),
    "ascend_910c": PipelineProfile(
        target_name="ascend_910c",
        dma_bytes_per_cycle=1600,
        macs_per_cycle=196608,
        stages=3,
        notes="Ascend 910C analytical roofline (1.6 TB/s HBM, MTE2->Cube->Vector 3-stage pipeline).",
    ),
    "tenstorrent_blackhole": PipelineProfile(
        target_name="tenstorrent_blackhole",
        dma_bytes_per_cycle=512,
        macs_per_cycle=131072,
        stages=3,
        notes="Blackhole Tensix analytical roofline (512 GB/s GDDR, Reader->FPU->SFPU 3-stage pipeline).",
    ),
}


def serial2(steps: int, dma: int, comp: int) -> int:
    """Exact Python mirror of `MaxPlusPipeline.serial2`."""
    return steps * (dma + comp)


def overlap2(steps: int, dma: int, comp: int) -> int:
    """Exact Python mirror of `MaxPlusPipeline.overlap2`."""
    if steps <= 0:
        return 0
    return dma + (steps - 1) * max(dma, comp) + comp


def serial3(steps: int, s1: int, s2: int, s3: int) -> int:
    """Exact Python mirror of `MaxPlusPipeline.serial3`."""
    return steps * (s1 + s2 + s3)


def overlap3(steps: int, s1: int, s2: int, s3: int) -> int:
    """Exact Python mirror of `MaxPlusPipeline.overlap3`."""
    if steps <= 0:
        return 0
    return s1 + s2 + s3 + (steps - 1) * max(s1, s2, s3)


def tile_step_cycles(
    tm: int,
    tn: int,
    tk: int,
    bits_a: int,
    bits_b: int,
    scale_a: int,
    scale_b: int,
    tile_align: int,
    profile: PipelineProfile,
) -> tuple[int, int]:
    """Return `(dma_cycles, compute_cycles)` for one K-chunk `(tm, tn, tk)`."""
    chunk_bytes = (
        matrix_bytes(tm, tk, bits_a, scale_a, tile_align)
        + matrix_bytes(tn, tk, bits_b, scale_b, tile_align)
    )
    dma = max(1, ceil_div(chunk_bytes, profile.dma_bytes_per_cycle))
    # Multiply-accumulate volume for one tile step: tm * tn * tk MACs.
    macs = tm * tn * tk
    comp = max(1, ceil_div(macs, profile.macs_per_cycle))
    return dma, comp


def contraction_maxplus_cycles(
    op: ContractionOp,
    tile: TileSpec,
    dtype_a: str,
    dtype_b: str,
    target_name: str,
) -> dict:
    """Compute exact Max-Plus makespan for a tiled contraction (`bufs=1` serial vs `bufs=2` overlapped)."""
    target = get_target(target_name)
    profile = PIPELINE_PROFILES[target_name]
    spec_a, spec_b = DTYPES[dtype_a], DTYPES[dtype_b]
    k_steps = ceil_div(op.k, tile.tk)
    out_tiles = ceil_div(op.m, tile.tm) * ceil_div(op.n, tile.tn)
    dma, comp = tile_step_cycles(
        tile.tm, tile.tn, tile.tk,
        spec_a.bits, spec_b.bits, spec_a.scale_group, spec_b.scale_group,
        target.tile_align, profile,
    )
    per_tile_cycles = overlap2(k_steps, dma, comp) if tile.bufs >= 2 else serial2(k_steps, dma, comp)
    epilogue_write = max(1, ceil_div(matrix_bytes(tile.tm, tile.tn, op.bits_c, 0, target.tile_align), profile.dma_bytes_per_cycle))
    total_cycles = out_tiles * (per_tile_cycles + epilogue_write)
    bottleneck_lb = out_tiles * (k_steps * max(dma, comp) + epilogue_write)
    return {
        "k_steps": k_steps,
        "out_tiles": out_tiles,
        "dma_cycles_per_step": dma,
        "comp_cycles_per_step": comp,
        "per_tile_cycles": per_tile_cycles,
        "total_cycles": total_cycles,
        "maxplus_bottleneck_lb": bottleneck_lb,
        "overlap_efficiency": round(bottleneck_lb / max(1, total_cycles), 4),
    }


def solve_maxplus_contraction(
    op: ContractionOp,
    target_name: str,
    dtype_a: str,
    dtype_b: str,
) -> dict:
    """Find the minimum-makespan `(tm, tn, tk, bufs)` schedule under calibrated on-chip capacity,
    comparing best serial (`bufs=1`) vs best double-buffered (`bufs=2`) schedules."""
    target = get_target(target_name)
    spec_a, spec_b = DTYPES[dtype_a], DTYPES[dtype_b]
    tm_grid, tn_grid, tk_grid = contraction_grid(op)

    best_by_bufs = {1: None, 2: None}
    for bufs in (1, 2):
        for tm in tm_grid:
            for tn in tn_grid:
                for tk in tk_grid:
                    oc = tile_onchip_bytes(
                        tm, tn, tk, spec_a.bits, spec_b.bits, op.bits_c, bufs,
                        scale_a=spec_a.scale_group, scale_b=spec_b.scale_group,
                        tile_align=target.tile_align,
                    )
                    if oc > target.onchip_fast_bytes:
                        continue
                    tile = TileSpec(tm, tn, tk, bufs)
                    mp = contraction_maxplus_cycles(op, tile, dtype_a, dtype_b, target_name)
                    traffic = tiled_traffic_bytes(
                        op, tile, spec_a.bits, spec_b.bits,
                        scale_a=spec_a.scale_group, scale_b=spec_b.scale_group,
                        tile_align=target.tile_align,
                    )
                    cand = {
                        "tile": asdict(tile),
                        "onchip_bytes": oc,
                        "traffic_bytes": traffic,
                        **mp,
                    }
                    rank = (cand["total_cycles"], traffic, -tk, oc)
                    if best_by_bufs[bufs] is None or rank < best_by_bufs[bufs][0]:
                        best_by_bufs[bufs] = (rank, cand)

    serial_best = best_by_bufs[1][1] if best_by_bufs[1] else None
    double_best = best_by_bufs[2][1] if best_by_bufs[2] else None
    if serial_best is None and double_best is None:
        raise ValueError(f"no legal tile fits {target_name} for {op.name} ({dtype_a}x{dtype_b})")

    if double_best is not None and (serial_best is None or double_best["total_cycles"] < serial_best["total_cycles"]):
        winner_bufs = 2
        winner = double_best
    else:
        winner_bufs = 1
        winner = serial_best

    speedup = (
        round(serial_best["total_cycles"] / max(1, double_best["total_cycles"]), 3)
        if serial_best and double_best else 1.0
    )
    return {
        "op": op.name,
        "target": target_name,
        "dtype_a": dtype_a,
        "dtype_b": dtype_b,
        "winner_bufs": winner_bufs,
        "double_vs_serial_cycle_speedup": speedup,
        "winner": winner,
        "best_serial_buf1": serial_best,
        "best_double_buf2": double_best,
    }
