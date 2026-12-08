/- Auto-generated Lean 4 Spatial Layout & Multi-Chip Communication Certificates (V4 Axes L, C).
   Machine-checked against `SpatialCommGeometry.lean` with zero `sorry`. -/
import SpatialCommGeometry

namespace SpatialNoCCerts
open SpatialCommGeometry

def blackholeSubGrid : OffsetSubGrid :=
  ⟨1, 2, 4, 4, 10, 12⟩

theorem blackhole_subgrid_valid : SubGridValid blackholeSubGrid := by
  simp [SubGridValid, blackholeSubGrid]

theorem blackhole_subgrid_bijection_all (idx : Nat) (h : idx < 4 * 4) :
    (coreCoord blackholeSubGrid idx).x < blackholeSubGrid.chipW ∧
    (coreCoord blackholeSubGrid idx).y < blackholeSubGrid.chipH ∧
    coreLinear blackholeSubGrid (coreCoord blackholeSubGrid idx) = idx :=
  sharded_offset_grid_safe blackholeSubGrid idx blackhole_subgrid_valid h

theorem galaxy_32chip_mesh_beats_ring :
    mesh2DLatencySteps 4 8 < ringLatencySteps (4 * 8) :=
  mesh2D_strictly_fewer_steps_than_ring 4 8 (by decide) (by decide)

end SpatialNoCCerts
