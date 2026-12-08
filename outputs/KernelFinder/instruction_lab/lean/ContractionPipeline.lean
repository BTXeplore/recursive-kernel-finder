import ContractionTiling
import PipelineBounds

namespace ContractionPipeline
open ContractionTiling PrecisionLattice PipelineBounds

structure Device where
  capacity  : Nat
  formats   : List DType
  tileAlign : Nat := 1

structure Grid where
  m : Nat
  n : Nat
  k : Nat
  bitsC : Nat
  hessianA : Nat
  hessianB : Nat
  rows : List Nat
  cols : List Nat
  depths : List Nat
  buffers : List Nat

structure Choice where
  a : DType
  b : DType
  tile : TileSpec

def Grid.contraction (d : Device) (g : Grid) (a b : DType) : Contraction :=
  { m := g.m
    n := g.n
    k := g.k
    bitsA := bits a
    bitsB := bits b
    bitsC := g.bitsC
    scaleA := scaleGroup a
    scaleB := scaleGroup b
    scaleC := 0
    tileAlign := d.tileAlign }

def Grid.error (g : Grid) (a b : DType) := weightedErr g.hessianA a + weightedErr g.hessianB b

def Grid.score (d : Device) (g : Grid) (x : Choice) : JointScore :=
  ⟨tiledTraffic (g.contraction d x.a x.b) x.tile, g.error x.a x.b⟩

def Legal (d : Device) (g : Grid) (x : Choice) : Prop :=
  x.a ∈ d.formats ∧ x.b ∈ d.formats ∧ x.tile.tm ∈ g.rows ∧ x.tile.tn ∈ g.cols ∧
  x.tile.tk ∈ g.depths ∧ x.tile.bufs ∈ g.buffers ∧
  TileFits (g.contraction d x.a x.b) x.tile d.capacity

instance (d : Device) (g : Grid) (x : Choice) : Decidable (Legal d g x) := by
  unfold Legal TileFits
  infer_instance

def Offers (d : Device) (g : Grid) (s : JointScore) := ∃ x, Legal d g x ∧ g.score d x = s

/-- At fixed (tm, tn), reducing the K tile and the buffer count preserves the calibrated capacity
    bound (including 2D tile padding and shared block-exponent overhead).
    The output-stationary traffic formula depends only on (tm, tn). -/
theorem floor_footprint (c : Contraction) (t : TileSpec) {k : Nat}
    (hk : k ≤ t.tk) (hb : 1 ≤ t.bufs) :
    tileOnChipBytes c ⟨t.tm, t.tn, k, 1⟩ ≤ tileOnChipBytes c t := by
  have ha := matrixBytes_mono_dims (bits := c.bitsA) (scaleGroup := c.scaleA) (align := c.tileAlign)
    (Nat.le_refl t.tm) hk
  have hb' := matrixBytes_mono_dims (bits := c.bitsB) (scaleGroup := c.scaleB) (align := c.tileAlign)
    (Nat.le_refl t.tn) hk
  exact Nat.add_le_add_right (Nat.mul_le_mul hb (Nat.add_le_add ha hb')) _

/-- Scan each (tm, tn) once per dtype pair at its smallest possible footprint. -/
def Grid.stripCosts (g : Grid) (d : Device) (a b : DType) : List Nat :=
  let c := g.contraction d a b
  let k := g.depths.min?.getD 0
  g.rows.flatMap fun m => g.cols.filterMap fun n =>
    let t : TileSpec := ⟨m, n, k, 1⟩
    if tileOnChipBytes c t ≤ d.capacity then some (tiledTraffic c t) else none

def Grid.options (d : Device) (g : Grid) : List JointScore :=
  d.formats.flatMap fun a => d.formats.filterMap fun b =>
    (g.stripCosts d a b).min?.map fun cost => ⟨cost, g.error a b⟩

theorem options_cover (d : Device) (g : Grid) (s : JointScore) (h : Offers d g s) :
    ∃ r ∈ g.options d, ParetoDom r s := by
  obtain ⟨x, ⟨ha, hb, hm, hn, hk, _, _, _, _, hbuf, hcap⟩, rfl⟩ := h
  obtain ⟨k, hmin, hle⟩ := min_le_member hk
  have cap := Nat.le_trans (floor_footprint _ x.tile hle hbuf) hcap
  have mem : (g.score d x).hwCost ∈ g.stripCosts d x.a x.b := by
    apply List.mem_flatMap.mpr
    refine ⟨x.tile.tm, hm, List.mem_filterMap.mpr ⟨x.tile.tn, hn, ?_⟩⟩
    simp only [hmin, Option.getD_some, cap, ↓reduceIte]
    rfl
  obtain ⟨cost, hcost, hleCost⟩ := min_le_member mem
  refine ⟨⟨cost, g.error x.a x.b⟩, List.mem_flatMap.mpr ⟨x.a, ha, ?_⟩, hleCost, Nat.le_refl _⟩
  exact List.mem_filterMap.mpr ⟨x.b, hb, by simp [hcost]⟩

/-- Replay the concrete tilings on the original grid, including their actual K and buffer counts. -/
def replay (d : Device) : List Grid → List Choice → Option JointScore
  | [], [] => some ⟨0, 0⟩
  | g :: gs, x :: xs =>
    if Legal d g x then (replay d gs xs).map ((g.score d x).add ·) else none
  | _, _ => none

theorem replay_sound {d gs xs s} (h : replay d gs xs = some s) : Attains (Offers d) gs s := by
  induction gs generalizing xs s with
  | nil =>
    cases xs <;> simp [replay] at h
    subst s
    exact .nil
  | cons g gs ih =>
    cases xs with
    | nil => simp [replay] at h
    | cons x xs =>
      by_cases legal : Legal d g x
      · simp only [replay, legal, ↓reduceIte, Option.map_eq_some_iff] at h
        obtain ⟨t, ht, rfl⟩ := h
        exact .cons ⟨x, legal, rfl⟩ (ih ht)
      · simp [replay, legal] at h

def LowerBound (d : Device) (gs : List Grid) (budget lower : Nat) : Prop :=
  ∀ s, Attains (Offers d) gs s → s.err ≤ budget → lower ≤ s.hwCost

private theorem liftLower {d gs budget lower}
    (h : ∀ r, Attains Listed (gs.map (Grid.options d)) r → r.err ≤ budget → lower ≤ r.hwCost) :
    LowerBound d gs budget lower := by
  intro s plan feas
  obtain ⟨r, hr, hc, he⟩ := reduce_plan _ (options_cover d) plan
  exact Nat.le_trans (h r hr (Nat.le_trans he feas)) hc

theorem certifiedDual {d gs budget lower p q}
    (h : checkDual p q budget lower (gs.map (Grid.options d)) = true) :
    LowerBound d gs budget lower :=
  liftLower fun _ plan => checkDual_sound h plan

structure Optimal (d : Device) (gs : List Grid) (budget : Nat) (s : JointScore) : Prop where
  attained : Attains (Offers d) gs s
  feasible : s.err ≤ budget
  minimal : LowerBound d gs budget s.hwCost

theorem certify {d gs xs budget s p q}
    (witness : replay d gs xs = some s) (feasible : s.err ≤ budget)
    (excluded : noCheaper p q budget s.hwCost (gs.map (Grid.options d)) = true) :
    Optimal d gs budget s :=
  ⟨replay_sound witness, feasible, liftLower fun _ plan => noCheaper_sound excluded plan⟩

end ContractionPipeline
