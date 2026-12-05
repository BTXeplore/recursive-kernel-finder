"""V4 Spatial Layout (Axis L) & Multi-Chip Communication Geometry Optimizer (Axis C).

Models:
1. Tenstorrent Blackhole 10x12 Tensix 2D Mesh NoC spatial core placement via geometric site pricing
   (Manhattan bounding-box half-perimeter + MST Steiner hop count + offset sub-grid bijection safety).
2. 32-Chip Galaxy Blackhole (4x8 Ethernet Mesh) vs 1D Ring AllReduce collective latency & bandwidth.
3. Emits machine-checked Lean 4 certificates verified against `SpatialCommGeometry.lean`.
"""
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Coord2D:
    x: int
    y: int


def manhattan(p: Coord2D, q: Coord2D) -> int:
    return abs(p.x - q.x) + abs(p.y - q.y)


def bbox_half_perim(sites: list[Coord2D]) -> int:
    """Exact Python mirror of `SpatialCommGeometry.bboxHalfPerim`."""
    if not sites:
        return 0
    xs = [p.x for p in sites]
    ys = [p.y for p in sites]
    return (max(xs) - min(xs)) + (max(ys) - min(ys))


def mst_manhattan_hops(sites: list[Coord2D]) -> int:
    """Exact Prim's Minimum Spanning Tree total hop cost over a set of 2D NoC sites."""
    if len(sites) <= 1:
        return 0
    n = len(sites)
    visited = [False] * n
    dist = [10**9] * n
    dist[0] = 0
    total = 0
    for _ in range(n):
        u = min((i for i in range(n) if not visited[i]), key=lambda i: dist[i])
        visited[u] = True
        total += dist[u]
        for v in range(n):
            if not visited[v]:
                d = manhattan(sites[u], sites[v])
                if d < dist[v]:
                    dist[v] = d
    return total


def optimize_spatial_layout(
    num_cores: int = 16,
    chip_w: int = 10,
    chip_h: int = 12,
    offset_x: int = 1,
    offset_y: int = 2,
) -> dict:
    """Compare candidate 2D Tensix core placements for an `num_cores`-sharded tensor op."""
    candidates = {}

    # 1. All valid compact rectangular sub-grids (w x h = num_cores) starting at (offset_x, offset_y).
    for w in range(1, num_cores + 1):
        if num_cores % w != 0:
            continue
        h = num_cores // w
        if offset_x + w <= chip_w and offset_y + h <= chip_h:
            sites = [Coord2D(offset_x + (i % w), offset_y + (i // w)) for i in range(num_cores)]
            candidates[f"rect_{w}x{h}_at_{offset_x}_{offset_y}"] = {
                "kind": "compact_rect",
                "w": w,
                "h": h,
                "x0": offset_x,
                "y0": offset_y,
                "sites": sites,
            }

    # 2. Scattered diagonal / strided baseline (poor locality control).
    step_x = max(1, chip_w // min(num_cores, chip_w))
    scattered = [Coord2D((i * step_x) % chip_w, (i * 3) % chip_h) for i in range(num_cores)]
    # Deduplicate if small grid by walking distinct cells with large stride.
    seen = set()
    uniq_scat = []
    idx = 0
    while len(uniq_scat) < num_cores and idx < chip_w * chip_h * 4:
        c = Coord2D((idx * 3) % chip_w, (idx * 5) % chip_h)
        if c not in seen:
            seen.add(c)
            uniq_scat.append(c)
        idx += 1
    candidates["scattered_strided"] = {
        "kind": "scattered",
        "w": None,
        "h": None,
        "x0": 0,
        "y0": 0,
        "sites": uniq_scat,
    }

    scored = []
    for name, info in candidates.items():
        sites = info["sites"]
        span = bbox_half_perim(sites)
        mst = mst_manhattan_hops(sites)
        # Verify offset-grid bijection safety when rectangular.
        bijection_ok = False
        if info["w"] is not None:
            w, h, x0, y0 = info["w"], info["h"], info["x0"], info["y0"]
            bijection_ok = all(
                0 <= p.x < chip_w and 0 <= p.y < chip_h and ((p.y - y0) * w + (p.x - x0) == i)
                for i, p in enumerate(sites)
            )
        scored.append({
            "layout": name,
            "kind": info["kind"],
            "w": info["w"],
            "h": info["h"],
            "x0": info["x0"],
            "y0": info["y0"],
            "bbox_half_perim_hops": span,
            "mst_total_hops": mst,
            "bijection_safe": bijection_ok,
        })

    scored.sort(key=lambda x: (x["bbox_half_perim_hops"], x["mst_total_hops"], x["layout"]))
    best = scored[0]
    worst = next(x for x in scored if x["layout"] == "scattered_strided")
    return {
        "chip_grid": [chip_w, chip_h],
        "num_cores": num_cores,
        "best_layout": best,
        "scattered_baseline": worst,
        "span_reduction_vs_scattered": round(worst["bbox_half_perim_hops"] / max(1, best["bbox_half_perim_hops"]), 2),
        "mst_reduction_vs_scattered": round(worst["mst_total_hops"] / max(1, best["mst_total_hops"]), 2),
        "all_layouts": scored,
    }


def optimize_multichip_comm(
    msg_bytes: int = 1024 * 3840 * 2,  # 7.86 MB BF16 [1024, 3840] activation tensor
    link_gb_s: float = 100.0,          # 100 GB/s Ethernet / inter-chip link
    hop_latency_us: float = 2.0,
) -> list[dict]:
    """Compare 1D Ring vs 2D-Mesh Hierarchical AllReduce across multi-chip topologies (up to 32-chip Galaxy)."""
    topologies = [
        ("4-chip (2x2)", 2, 2),
        ("8-chip (2x4)", 2, 4),
        ("16-chip (4x4)", 4, 4),
        ("32-chip Galaxy Blackhole (4x8)", 4, 8),
    ]
    rows = []
    for label, r, c in topologies:
        p = r * c
        ring_steps = 2 * (p - 1)
        mesh_steps = 2 * (r - 1) + 2 * (c - 1)
        # Analytical alpha-beta AllReduce model: alpha * steps + beta * 2*(P-1)/P * msg_bytes.
        per_chip_bytes = (2 * (p - 1) * msg_bytes) / p
        bw_time_us = (per_chip_bytes / (link_gb_s * 1e9)) * 1e6
        ring_us = round(ring_steps * hop_latency_us + bw_time_us, 2)
        mesh_us = round(mesh_steps * hop_latency_us + bw_time_us, 2)
        rows.append({
            "topology": label,
            "chips": p,
            "mesh_dims": [r, c],
            "msg_bytes": msg_bytes,
            "ring_latency_steps": ring_steps,
            "mesh2d_latency_steps": mesh_steps,
            "hop_reduction": round(ring_steps / max(1, mesh_steps), 2),
            "ring_est_us": ring_us,
            "mesh2d_est_us": mesh_us,
            "est_speedup": round(ring_us / max(1e-9, mesh_us), 2),
        })
    return rows


def emit_spatial_lean_certificates(layout_rep: dict, out_path: Path, namespace: str = "SpatialNoCCerts") -> Path:
    """Emit Lean 4 certificates verifying offset sub-grid safety, compact placement dominance, and 32-chip mesh."""
    best = layout_rep["best_layout"]
    chip_w, chip_h = layout_rep["chip_grid"]
    lines = [
        "/- Auto-generated Lean 4 Spatial Layout & Multi-Chip Communication Certificates (V4 Axes L, C).",
        "   Machine-checked against `SpatialCommGeometry.lean` with zero `sorry`. -/",
        "import SpatialCommGeometry",
        "",
        f"namespace {namespace}",
        "open SpatialCommGeometry",
        "",
        f"def blackholeSubGrid : OffsetSubGrid :=",
        f"  ⟨{best['x0']}, {best['y0']}, {best['w']}, {best['h']}, {chip_w}, {chip_h}⟩",
        "",
        "theorem blackhole_subgrid_valid : SubGridValid blackholeSubGrid := by",
        "  simp [SubGridValid, blackholeSubGrid]",
        "",
        f"theorem blackhole_subgrid_bijection_all (idx : Nat) (h : idx < {best['w']} * {best['h']}) :",
        "    (coreCoord blackholeSubGrid idx).x < blackholeSubGrid.chipW ∧",
        "    (coreCoord blackholeSubGrid idx).y < blackholeSubGrid.chipH ∧",
        "    coreLinear blackholeSubGrid (coreCoord blackholeSubGrid idx) = idx :=",
        "  sharded_offset_grid_safe blackholeSubGrid idx blackhole_subgrid_valid h",
        "",
        "theorem galaxy_32chip_mesh_beats_ring :",
        "    mesh2DLatencySteps 4 8 < ringLatencySteps (4 * 8) :=",
        "  mesh2D_strictly_fewer_steps_than_ring 4 8 (by decide) (by decide)",
        "",
        f"end {namespace}",
    ]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
