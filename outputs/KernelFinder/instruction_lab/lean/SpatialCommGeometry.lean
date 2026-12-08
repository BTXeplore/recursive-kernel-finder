/- Formal V4 Foundation: Spatial Core-Grid Layout (Axis L) & Multi-Chip Communication Geometry (Axis C).
   Inspired by Tenstorrent 2D Mesh NoC (Blackhole 10x12 Tensix grid & 32-chip Galaxy Blackhole)
   and geometric site-pricing of shared tensors (`openai/math` Euclidean/convex-hull width idea).
   Also proves sharded offset-grid bijection safety (directly preventing Tenstorrent sharded
   core-grid offset bugs!). Verified in standalone Lean 4 with zero `sorry`. -/

namespace SpatialCommGeometry

/-! ### Part 1: 2D Mesh NoC Coordinate Metric & Triangle Inequality -/

structure Coord2D where
  x : Nat
  y : Nat
  deriving DecidableEq, Repr

/-- Exact 1D absolute distance over `Nat`. -/
def dist1D (a b : Nat) : Nat :=
  if a ≤ b then b - a else a - b

/-- 2D Manhattan NoC hop distance on a Tensix / Galaxy mesh. -/
def manhattan (p q : Coord2D) : Nat :=
  dist1D p.x q.x + dist1D p.y q.y

theorem dist1D_self (a : Nat) : dist1D a a = 0 := by
  simp [dist1D]

theorem dist1D_symm (a b : Nat) : dist1D a b = dist1D b a := by
  unfold dist1D
  split <;> split <;> omega

theorem dist1D_triangle (a b c : Nat) : dist1D a c ≤ dist1D a b + dist1D b c := by
  unfold dist1D
  split <;> split <;> split <;> omega

theorem manhattan_self (p : Coord2D) : manhattan p p = 0 := by
  simp [manhattan, dist1D_self]

theorem manhattan_symm (p q : Coord2D) : manhattan p q = manhattan q p := by
  simp only [manhattan, dist1D_symm]

theorem manhattan_triangle (p q r : Coord2D) :
    manhattan p r ≤ manhattan p q + manhattan q r := by
  unfold manhattan
  have hx := dist1D_triangle p.x q.x r.x
  have hy := dist1D_triangle p.y q.y r.y
  omega

/-! ### Part 2: Tensor-Site Geometric Pricing (Bounding-Box Half-Perimeter Lower Bound) -/

def minNatList : List Nat → Nat
  | []      => 0
  | [x]     => x
  | x :: xs => min x (minNatList xs)

def maxNatList : List Nat → Nat
  | []      => 0
  | [x]     => x
  | x :: xs => max x (maxNatList xs)

/-- 2D Manhattan convex-hull width (bounding-box half-perimeter): `spanX + spanY`.
    This prices the irreducible spatial dispersion of a tensor shared across a set of NoC sites. -/
def bboxHalfPerim (sites : List Coord2D) : Nat :=
  match sites with
  | [] => 0
  | _  =>
    let xs := sites.map Coord2D.x
    let ys := sites.map Coord2D.y
    (maxNatList xs - minNatList xs) + (maxNatList ys - minNatList ys)

private theorem minNatList_le {x : Nat} {xs : List Nat} (h : x ∈ xs) :
    minNatList xs ≤ x := by
  induction xs with
  | nil => cases h
  | cons a rest ih =>
    cases rest with
    | nil =>
      simp only [List.mem_singleton] at h
      subst h
      simp [minNatList]
    | cons b bs =>
      simp only [List.mem_cons] at h
      simp only [minNatList]
      rcases h with rfl | htail
      · exact Nat.min_le_left _ _
      · exact Nat.le_trans (Nat.min_le_right _ _) (ih (List.mem_cons.mpr htail))

private theorem le_maxNatList {x : Nat} {xs : List Nat} (h : x ∈ xs) :
    x ≤ maxNatList xs := by
  induction xs with
  | nil => cases h
  | cons a rest ih =>
    cases rest with
    | nil =>
      simp only [List.mem_singleton] at h
      subst h
      simp [maxNatList]
    | cons b bs =>
      simp only [List.mem_cons] at h
      simp only [maxNatList]
      rcases h with rfl | htail
      · exact Nat.le_max_left _ _
      · exact Nat.le_trans (ih (List.mem_cons.mpr htail)) (Nat.le_max_right _ _)

/-- Geometric Pricing Bound: any pairwise hop distance between two sites of a shared tensor
    never exceeds the bounding-box half-perimeter `bboxHalfPerim sites`. -/
theorem pairwise_le_bboxHalfPerim {sites : List Coord2D} {p q : Coord2D}
    (hp : p ∈ sites) (hq : q ∈ sites) :
    manhattan p q ≤ bboxHalfPerim sites := by
  cases sites with
  | nil => cases hp
  | cons s ss =>
    simp only [bboxHalfPerim]
    have hpx_lo := minNatList_le (List.mem_map_of_mem (f := Coord2D.x) hp)
    have hpx_hi := le_maxNatList (List.mem_map_of_mem (f := Coord2D.x) hp)
    have hqx_lo := minNatList_le (List.mem_map_of_mem (f := Coord2D.x) hq)
    have hqx_hi := le_maxNatList (List.mem_map_of_mem (f := Coord2D.x) hq)
    have hpy_lo := minNatList_le (List.mem_map_of_mem (f := Coord2D.y) hp)
    have hpy_hi := le_maxNatList (List.mem_map_of_mem (f := Coord2D.y) hp)
    have hqy_lo := minNatList_le (List.mem_map_of_mem (f := Coord2D.y) hq)
    have hqy_hi := le_maxNatList (List.mem_map_of_mem (f := Coord2D.y) hq)
    unfold manhattan dist1D
    split <;> split <;> omega

/-- Concrete Spatial Layout Proof (Tenstorrent Blackhole Tensix Grid):
    Packing 8 sharded cores into a compact 2x4 rectangle gives `bboxHalfPerim = 4` hops,
    strictly dominating an 8-core diagonal scatter (`bboxHalfPerim = 14` hops — 3.5x lower span!). -/
def compact2x4 : List Coord2D :=
  [⟨0,0⟩, ⟨1,0⟩, ⟨2,0⟩, ⟨3,0⟩, ⟨0,1⟩, ⟨1,1⟩, ⟨2,1⟩, ⟨3,1⟩]

def scatteredDiag8 : List Coord2D :=
  [⟨0,0⟩, ⟨1,1⟩, ⟨2,2⟩, ⟨3,3⟩, ⟨4,4⟩, ⟨5,5⟩, ⟨6,6⟩, ⟨7,7⟩]

theorem compact_layout_dominates_scattered :
    bboxHalfPerim compact2x4 = 4 ∧
    bboxHalfPerim scatteredDiag8 = 14 ∧
    bboxHalfPerim compact2x4 * 3 < bboxHalfPerim scatteredDiag8 := by
  decide

/-! ### Part 3: Multi-Chip Collective Communication Bounds (Axis C: Ring / 2D-Mesh AllReduce) -/

/-- Exact Ring AllReduce per-chip byte volume (scaled by `P` to avoid integer division rounding):
    each of `P` chips executes `(P - 1)` reduce-scatter steps + `(P - 1)` all-gather steps,
    moving `2 * (P - 1) * (msgBytes / P)` bytes. -/
def ringAllReduceBytesScaled (P msgBytes : Nat) : Nat :=
  2 * (P - 1) * msgBytes

/-- Exact 2D-Mesh (rows `R` x cols `C`) hierarchical AllReduce per-chip byte volume (scaled by `R * C`):
    Step 1: Ring Reduce-Scatter along rows (`(C - 1) * R * msgBytes`),
    Step 2: Ring AllReduce along cols on `1/C`-sharded tensor (`2 * (R - 1) * msgBytes`),
    Step 3: Ring All-Gather along rows (`(C - 1) * R * msgBytes`).
    Wait — total per-chip bytes is STILL `2 * (R*C - 1) / (R*C) * msgBytes`, while latency steps
    drop dramatically from `2 * (R*C - 1)` down to `2 * (R + C - 2)`! -/
def ringLatencySteps (P : Nat) : Nat :=
  2 * (P - 1)

def mesh2DLatencySteps (R C : Nat) : Nat :=
  2 * (R - 1) + 2 * (C - 1)

/-- 2D-Mesh Latency Advantage Theorem:
    For ANY non-degenerate 2D chip grid (`R ≥ 2`, `C ≥ 2`), 2D-Mesh AllReduce takes STRICTLY FEWER
    synchronization/latency hops than a flat 1D Ring over `P = R * C` chips! -/
theorem mesh2D_strictly_fewer_steps_than_ring (R C : Nat) (hR : R ≥ 2) (hC : C ≥ 2) :
    mesh2DLatencySteps R C < ringLatencySteps (R * C) := by
  unfold mesh2DLatencySteps ringLatencySteps
  -- Prove (R - 1) + (C - 1) < R * C - 1 <=> R + C < R * C + 1 <=> (R - 1) * (C - 1) ≥ 1.
  have hprod : (R - 1) * (C - 1) ≥ 1 := Nat.mul_pos (by omega) (by omega)
  have hexp : (R - 1) * (C - 1) + R + C - 1 = R * C := by
    cases R with
    | zero => omega
    | succ r =>
      cases C with
      | zero => omega
      | succ c =>
        simp only [Nat.add_sub_cancel]
        rw [Nat.succ_mul, Nat.mul_succ]
        omega
  omega

/-- Concrete Galaxy Blackhole 32-Chip Proof (`4 x 8` Ethernet Mesh vs 32-Chip 1D Ring):
    2D-Mesh cuts AllReduce synchronization hops from `62` down to `20` (> 3x latency reduction!). -/
theorem galaxy_blackhole_32chip_mesh_3x_fewer_hops :
    mesh2DLatencySteps 4 8 = 20 ∧
    ringLatencySteps 32 = 62 ∧
    mesh2DLatencySteps 4 8 * 3 < ringLatencySteps 32 := by
  decide

/-! ### Part 4: Sharded Offset Core-Grid Bijection Safety (Prevents Tenstorrent Sharded Offset Bugs!) -/

/-- Offset sub-grid descriptor: a rectangular shard grid starting at `(x0, y0)` with dimensions
    `(w, h)` inside a chip grid `(chipW, chipH)`. -/
structure OffsetSubGrid where
  x0    : Nat
  y0    : Nat
  w     : Nat
  h     : Nat
  chipW : Nat
  chipH : Nat
  deriving DecidableEq, Repr

def SubGridValid (g : OffsetSubGrid) : Prop :=
  g.w ≥ 1 ∧ g.h ≥ 1 ∧ g.x0 + g.w ≤ g.chipW ∧ g.y0 + g.h ≤ g.chipH

/-- Map linear shard core index `idx < w * h` to physical 2D core coordinate `(x, y)`. -/
def coreCoord (g : OffsetSubGrid) (idx : Nat) : Coord2D :=
  ⟨g.x0 + idx % g.w, g.y0 + idx / g.w⟩

/-- Inverse map: physical 2D coordinate `(x, y)` inside `g` back to linear shard index `idx`. -/
def coreLinear (g : OffsetSubGrid) (c : Coord2D) : Nat :=
  (c.y - g.y0) * g.w + (c.x - g.x0)

/-- Bijection & Bounds Safety Theorem:
    For EVERY valid offset sub-grid `g` and EVERY shard index `idx < g.w * g.h`,
    1) `coreCoord g idx` stays strictly inside physical chip bounds `[0, chipW) x [0, chipH)`, and
    2) `coreLinear g (coreCoord g idx) = idx` (exact lossless round-trip, zero core aliasing!). -/
theorem sharded_offset_grid_safe (g : OffsetSubGrid) (idx : Nat)
    (hval : SubGridValid g) (hidx : idx < g.w * g.h) :
    (coreCoord g idx).x < g.chipW ∧
    (coreCoord g idx).y < g.chipH ∧
    coreLinear g (coreCoord g idx) = idx := by
  rcases hval with ⟨hw, hh, hx, hy⟩
  simp only [coreCoord, coreLinear]
  have hmod : idx % g.w < g.w := Nat.mod_lt idx (by omega)
  have hdiv : idx / g.w < g.h := Nat.div_lt_of_lt_mul hidx
  have hdm := Nat.div_add_mod idx g.w
  refine ⟨by omega, by omega, ?_⟩
  simp only [Nat.add_sub_cancel_left]
  rw [Nat.mul_comm (idx / g.w) g.w]
  exact hdm

end SpatialCommGeometry
