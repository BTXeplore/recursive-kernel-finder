import ContractionTiling
import PeriodicCost

/-! Exact tile dispatch for the pinned SM89 49,152-byte capacity model:
    BF16 x BF16 -> FP32, N = K = 3840, scale groups 0 and alignment 1.
    Only M varies. The grid and traffic functions mirror combinatorial_solver.py. -/

namespace SM89Projection
open ContractionTiling

def projection (m : Nat) : Contraction := ⟨m, 3840, 3840, 16, 16, 32, 0, 0, 0, 1⟩
def tile (x y : Nat) : TileSpec := ⟨x, y, 64, 1⟩
def cost (m x y : Nat) := tiledTraffic (projection m) (tile x y)
def reduced (m x y : Nat) := ceilDiv 3840 y * m + 3840 * ceilDiv m x

theorem normalized (m x y : Nat) :
    cost m x y = 7680 * reduced m x y + 15360*m := by
  have a : matrixBytes m 3840 16 0 1 = 7680*m := by
    simp [matrixBytes, padUp, storageBytes, packedBytes]
    omega
  have b : matrixBytes 3840 3840 16 0 1 = 29491200 := by decide
  have o : matrixBytes m 3840 32 0 1 = 15360*m := by
    simp [matrixBytes, padUp, storageBytes, packedBytes]
    omega
  change ceilDiv 3840 y * matrixBytes m 3840 16 0 1 +
    ceilDiv m x * matrixBytes 3840 3840 16 0 1 + matrixBytes m 3840 32 0 1 = _
  rw [a,b,o]
  unfold reduced
  grind

def gap (m : Nat) : Int := (cost m 96 64 : Int) - (cost m 64 96 : Int)

theorem residue_formula (m : Nat) :
    gap m = 153600 * ((m % 192 : Nat) : Int) -
      (if 65 ≤ m % 192 ∧ m % 192 ≤ 96 ∨ 129 ≤ m % 192 then 29491200 else 0) := by
  unfold gap
  rw [normalized,normalized]
  simp only [reduced, ceilDiv]
  simp
  split <;> omega

theorem ties (m : Nat) : gap m = 0 ↔ m % 192 = 0 := by
  rw [residue_formula]
  split <;> omega

theorem first_wins (m : Nat) :
    gap m < 0 ↔ (65 ≤ m % 192 ∧ m % 192 ≤ 96 ∨ 129 ≤ m % 192) := by
  rw [residue_formula]
  split <;> omega

theorem repeats (m : Nat) : gap (m+192) = gap m := by
  rw [residue_formula, residue_formula]
  simp

/-- Fixed grid for M ≥ 512. Smaller row counts also offer tm = M. -/
def dims : List Nat := [1,4,8,16,24,32,48,64,96,128,256,512]
def depths : List Nat := [64,128,256,512,1024,2048,3840]


/-- Larger K tiles and more buffering cannot make an otherwise oversized tile fit. -/
private theorem min_footprint (m : Nat) (t : TileSpec) (hk : 64 ≤ t.tk) (hb : 1 ≤ t.bufs) :
    tileOnChipBytes (projection 512) (tile t.tm t.tn) ≤ tileOnChipBytes (projection m) t := by
  have a : matrixBytes t.tm 64 16 0 1 ≤ matrixBytes t.tm t.tk 16 0 1 :=
    matrixBytes_mono_dims (Nat.le_refl _) hk
  have b : matrixBytes t.tn 64 16 0 1 ≤ matrixBytes t.tn t.tk 16 0 1 :=
    matrixBytes_mono_dims (Nat.le_refl _) hk
  exact Nat.add_le_add_right (Nat.mul_le_mul hb (Nat.add_le_add a b)) _

theorem both_fit (m : Nat) : TileFits (projection m) (tile 96 64) 49152 ∧ TileFits (projection m) (tile 64 96) 49152 := by
  change TileFits (projection 0) (tile 96 64) 49152 ∧ TileFits (projection 0) (tile 64 96) 49152
  unfold TileFits
  decide +kernel

private theorem footprint_mono {x y a b : Nat} (hx : x ≤ a) (hy : y ≤ b) :
    tileOnChipBytes (projection 512) (tile x y) ≤ tileOnChipBytes (projection 512) (tile a b) := by
  have hA : matrixBytes x 64 16 0 1 ≤ matrixBytes a 64 16 0 1 := matrixBytes_mono_dims hx (Nat.le_refl _)
  have hB : matrixBytes y 64 16 0 1 ≤ matrixBytes b 64 16 0 1 := matrixBytes_mono_dims hy (Nat.le_refl _)
  have hC : matrixBytes x y 32 0 1 ≤ matrixBytes a b 32 0 1 := matrixBytes_mono_dims hx hy
  exact Nat.add_le_add (Nat.mul_le_mul_left 1 (Nat.add_le_add hA hB)) hC

private theorem dynamic_strict (m : Nat) (hm : 145 ≤ m) :
    cost m 96 64 < cost m m 32 := by
  have h := ceilDiv_ge_one m m (by omega) (by omega)
  rw [normalized, normalized]
  unfold reduced
  have a : ceilDiv 3840 64 = 60 := by decide
  have b : ceilDiv 3840 32 = 120 := by decide
  have u : ceilDiv m 96 = (m+96-1)/96 := rfl
  rw [a,b,u]
  omega

/-- The immediately preceding row count requires a third shape. -/
theorem counterexample_144 :
    TileFits (projection 144) (tile 48 128) 49152 ∧
    cost 144 48 128 = 123863040 ∧ min (cost 144 96 64) (cost 144 64 96) = 127549440 := by
  unfold TileFits
  decide +kernel

def dispatch (m : Nat) : TileSpec :=
  if 65 ≤ m % 192 ∧ m % 192 ≤ 96 ∨ 129 ≤ m % 192 then tile 96 64 else tile 64 96

def increment (n x y : Nat) : Int :=
  (cost (n+1) x y : Int) - (cost n x y : Int)

private theorem increment96 (n : Nat) :
    increment n 96 64 = increment (n % 96) 96 64 := by
  simp only [increment, normalized, reduced, ContractionTiling.ceilDiv]
  simp
  omega

private theorem increment64 (n : Nat) :
    increment n 64 96 = increment (n % 64) 64 96 := by
  simp only [increment, normalized, reduced, ContractionTiling.ceilDiv]
  simp
  omega

def planA : PeriodicCost.Plan := ⟨96, by decide, fun i => increment i.val 96 64, cost 0 96 64⟩
def planB : PeriodicCost.Plan := ⟨64, by decide, fun i => increment i.val 64 96, cost 0 64 96⟩

private theorem recovers (p : PeriodicCost.Plan) (x y : Nat)
    (base : p.setup = (cost 0 x y : Int))
    (step : ∀ n, PeriodicCost.step p n = increment n x y) (n : Nat) :
    PeriodicCost.cost p n = (cost n x y : Int) := by
  induction n with
  | zero => simpa [PeriodicCost.cost, PeriodicCost.prefixCost] using base
  | succ n ih =>
    unfold PeriodicCost.cost at *
    rw [PeriodicCost.prefixCost, step, increment]
    omega

theorem gap_eq (n : Nat) : PeriodicCost.gap planA planB n = gap n := by
  unfold PeriodicCost.gap gap
  rw [recovers planA 96 64 rfl (fun t => (increment96 t).symm),
      recovers planB 64 96 rfl (fun t => (increment64 t).symm)]

theorem gap_recurrence (n : Nat) :
    gap (n+192+1) - gap (n+192) = gap (n+1) - gap n := by
  simp only [← gap_eq]
  exact PeriodicCost.gap_lrs planA planB n

theorem effective_hits (target : Int) :
    PeriodicCost.hits planA planB target = true ↔ ∃ n, gap n = target := by
  rw [PeriodicCost.hits_spec]
  simp only [gap_eq]

/-- Includes the shape-specific row tile `tm = m` that the search adds below 512. -/
def InGrid (m : Nat) (t : TileSpec) : Prop :=
  (t.tm ∈ dims ∨ t.tm = m) ∧ t.tn ∈ dims ∧ t.tk ∈ depths ∧ TileFits (projection m) t 49152

/-- The capacity-bound extractor tests (extent,1,64,1) on both axes. Every
    feasible tile's extents pass these tests; conversely the probe itself fits. -/
theorem extent_probes {m : Nat} {t : TileSpec} (grid : InGrid m t) :
    tileOnChipBytes (projection m) (tile t.tm 1) ≤ 49152 ∧
    tileOnChipBytes (projection m) (tile t.tn 1) ≤ 49152 := by
  obtain ⟨_,_,hk,px,py,_,hb,cap⟩ := grid
  have minDepth : 64 ≤ t.tk := by simp [depths] at hk; omega
  have fit := Nat.le_trans (min_footprint m t minDepth hb) cap
  have swap : tileOnChipBytes (projection 512) (tile t.tn 1) =
      tileOnChipBytes (projection 512) (tile 1 t.tn) := by
    simp [tileOnChipBytes, tile, projection, matrixBytes, padUp, Nat.add_comm]
  exact ⟨Nat.le_trans (footprint_mono (Nat.le_refl _) py) fit,
    Nat.le_trans (swap ▸ footprint_mono px (Nat.le_refl _)) fit⟩

private def otherCorners : List (Nat × Nat) := [(8,256), (48,128), (64,64), (128,48), (256,8)]

private theorem cover_other {x y : Nat} (hx : x ∈ dims) (hy : y ∈ dims)
    (ha : (x,y) ≠ (96,64)) (hb : (x,y) ≠ (64,96))
    (hfit : tileOnChipBytes (projection 512) (tile x y) ≤ 49152) :
    ∃ p ∈ otherCorners, x ≤ p.1 ∧ y ≤ p.2 := by
  have all := (by decide +kernel : dims.all (fun u => dims.all (fun v =>
    if tileOnChipBytes (projection 512) (tile u v) ≤ 49152 ∧ (u,v) ≠ (96,64) ∧ (u,v) ≠ (64,96)
    then otherCorners.any (fun p => decide (u ≤ p.1 ∧ v ≤ p.2))
    else true)) = true)
  have accepted := List.all_eq_true.mp (List.all_eq_true.mp all x hx) y hy
  simp [hfit, ha, hb] at accepted
  obtain ⟨u,v,member,dominates⟩ := accepted
  exact ⟨(u,v), member, dominates⟩

private theorem corners_strict (m : Nat) (hm : 145 ≤ m) (p : Nat × Nat) (hp : p ∈ otherCorners) :
    min (cost m 96 64) (cost m 64 96) < cost m p.1 p.2 := by
  by_cases large : 512 ≤ m
  · simp only [otherCorners, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl | rfl
    all_goals simp only [normalized, reduced, ceilDiv]
    all_goals simp <;> omega
  · have all := (by decide +kernel : (List.range 512).all (fun n =>
        if 145 ≤ n then otherCorners.all (fun c =>
          decide (min (reduced n 96 64) (reduced n 64 96) < reduced n c.1 c.2))
        else true) = true)
    have row := List.all_eq_true.mp all m (List.mem_range.mpr (by omega))
    simp only [hm, ite_true] at row
    have less := of_decide_eq_true (List.all_eq_true.mp row p hp)
    simp only [normalized]
    omega

private theorem footprint_mono_depth_buffers (m x y : Nat) {k l b f : Nat} (hk : k ≤ l) (hb : b ≤ f) :
    tileOnChipBytes (projection 0) ⟨x,y,k,b⟩ ≤ tileOnChipBytes (projection m) ⟨x,y,l,f⟩ := by
  have left : matrixBytes x k 16 0 1 ≤ matrixBytes x l 16 0 1 := matrixBytes_mono_dims (Nat.le_refl _) hk
  have right : matrixBytes y k 16 0 1 ≤ matrixBytes y l 16 0 1 := matrixBytes_mono_dims (Nat.le_refl _) hk
  exact Nat.add_le_add_right (Nat.mul_le_mul hb (Nat.add_le_add left right)) _

/-- Both contenders can run only at depth 64, with one buffer. -/
private theorem only_schedule {m x y k b : Nat} (shape : (x,y) = (96,64) ∨ (x,y) = (64,96))
    (hk : k ∈ depths) (hfit : TileFits (projection m) ⟨x,y,k,b⟩ 49152) : k = 64 ∧ b = 1 := by
  have skip : k = 64 ∨ 128 ≤ k := by simp [depths] at hk; omega
  have minDepth : 64 ≤ k := by omega
  obtain ⟨_,_,_,pos,fit⟩ := hfit
  change 1 ≤ b at pos
  have largeDepth : 49152 < tileOnChipBytes (projection 0) ⟨x,y,128,1⟩ := by
    rcases shape with h | h <;> cases h <;> decide +kernel
  have twoBuf : 49152 < tileOnChipBytes (projection 0) ⟨x,y,64,2⟩ := by
    rcases shape with h | h <;> cases h <;> decide +kernel
  constructor
  · rcases skip with h | h
    · exact h
    · have bound := footprint_mono_depth_buffers m x y h pos
      omega
  · by_cases many : 2 ≤ b
    · have bound := footprint_mono_depth_buffers m x y minDepth many
      omega
    · omega

private theorem classify {m : Nat} (hm : 145 ≤ m) (t : TileSpec) (grid : InGrid m t) :
    t = tile 96 64 ∨ t = tile 64 96 ∨
    min (cost m 96 64) (cost m 64 96) < tiledTraffic (projection m) t := by
  obtain ⟨hx,hy,hk,hfit⟩ := grid
  by_cases isA : (t.tm,t.tn) = (96,64)
  · obtain ⟨depth,buf⟩ := only_schedule (Or.inl isA) hk hfit
    cases t
    simp_all [tile]
  by_cases isB : (t.tm,t.tn) = (64,96)
  · obtain ⟨depth,buf⟩ := only_schedule (Or.inr isB) hk hfit
    cases t
    simp_all [tile]
  right; right
  have minDepth : 64 ≤ t.tk := by simp [depths] at hk; omega
  obtain ⟨px,py,_,hb,hcap⟩ := hfit
  have fit := Nat.le_trans (min_footprint m t minDepth hb) hcap
  rcases hx with fixed | specific
  · obtain ⟨p,hp,hu,hv⟩ := cover_other fixed hy isA isB fit
    exact Nat.lt_of_lt_of_le (corners_strict m hm p hp) (tiledTraffic_ge_capacityLB (projection m) t p.1 p.2 px py hu hv)
  · have narrow : t.tn < 48 := by
      apply Nat.lt_of_not_ge
      intro h
      have bad : 49152 < tileOnChipBytes (projection 512) (tile 145 48) := by decide
      have bound := footprint_mono (a := t.tm) (b := t.tn) (by omega : 145 ≤ t.tm) (by omega : 48 ≤ t.tn)
      omega
    have limit : t.tn ≤ 32 := by simp [dims] at hy; omega
    have lower := tiledTraffic_ge_capacityLB (projection m) t m 32 px py (by omega) limit
    exact Nat.lt_of_le_of_lt (Nat.min_le_left _ _) (Nat.lt_of_lt_of_le (dynamic_strict m hm) lower)

private theorem selected_value (m : Nat) :
    tiledTraffic (projection m) (dispatch m) = min (cost m 96 64) (cost m 64 96) := by
  unfold dispatch
  split <;> rename_i phase
  · have h := (first_wins m).mpr phase
    unfold gap at h
    change cost m 96 64 = min (cost m 96 64) (cost m 64 96)
    exact (Nat.min_eq_left (by omega)).symm
  · have h := mt (first_wins m).mp phase
    unfold gap at h
    change cost m 64 96 = min (cost m 96 64) (cost m 64 96)
    exact (Nat.min_eq_right (by omega)).symm

theorem dispatch_optimal (m : Nat) (hm : 145 ≤ m) :
    InGrid m (dispatch m) ∧ ∀ t, InGrid m t →
      tiledTraffic (projection m) (dispatch m) ≤ tiledTraffic (projection m) t := by
  constructor
  · unfold dispatch
    split
    · exact ⟨Or.inl (by decide), by decide, by decide, (both_fit m).1⟩
    · exact ⟨Or.inl (by decide), by decide, by decide, (both_fit m).2⟩
  · intro t grid
    rw [selected_value]
    rcases classify hm t grid with rfl | rfl | h
    · exact Nat.min_le_left _ _
    · exact Nat.min_le_right _ _
    · exact Nat.le_of_lt h

/-- Every other minimum is the swapped plan at a multiple of 192. Its depth,
    buffer count and footprint match, so the solver's lexicographic rank selects tm=64. -/
theorem dispatch_canonical {m : Nat} (hm : 145 ≤ m) (t : TileSpec) (grid : InGrid m t)
    (tied : tiledTraffic (projection m) t = tiledTraffic (projection m) (dispatch m)) :
    t = dispatch m ∨ (m % 192 = 0 ∧ dispatch m = tile 64 96 ∧ t = tile 96 64 ∧
      tileOnChipBytes (projection m) (tile 64 96) = tileOnChipBytes (projection m) t) := by
  rcases classify hm t grid with rfl | rfl | h
  · by_cases phase : 65 ≤ m % 192 ∧ m % 192 ≤ 96 ∨ 129 ≤ m % 192
    · left; simp [dispatch, phase]
    · have sel : dispatch m = tile 64 96 := by simp [dispatch, phase]
      rw [sel] at tied
      change cost m 96 64 = cost m 64 96 at tied
      have zero : gap m = 0 := by unfold gap; omega
      exact Or.inr ⟨(ties m).mp zero, sel, rfl, (by decide +kernel :
        tileOnChipBytes (projection 0) (tile 64 96) = tileOnChipBytes (projection 0) (tile 96 64))⟩
  · by_cases phase : 65 ≤ m % 192 ∧ m % 192 ≤ 96 ∨ 129 ≤ m % 192
    · have sel : dispatch m = tile 96 64 := by simp [dispatch, phase]
      rw [sel] at tied
      have neg := (first_wins m).mpr phase
      unfold gap at neg
      change cost m 64 96 = cost m 96 64 at tied
      omega
    · left; simp [dispatch, phase]
  · rw [selected_value] at tied
    omega

#print axioms residue_formula
#print axioms ties
#print axioms counterexample_144
#print axioms extent_probes
#print axioms dispatch_optimal
#print axioms dispatch_canonical
#print axioms gap_eq
#print axioms gap_recurrence
#print axioms effective_hits

end SM89Projection
