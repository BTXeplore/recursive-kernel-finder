import ContractionPipeline

namespace SuffixFrontier
open PrecisionLattice PipelineBounds

/-- The suffix identifies which transitions remain legal. Prefix cost is an additive offset. -/
structure State where
  stages : List (List JointScore)
  budget : Nat

def Within (s : State) (cap : Nat) : Prop :=
  ∃ v, Attains Listed s.stages v ∧ v.err ≤ s.budget ∧ v.hwCost ≤ cap

theorem bellman (options : List JointScore) (rest : List (List JointScore)) (b c : Nat) :
    Within ⟨options :: rest, b⟩ c ↔
    ∃ a ∈ options, a.err ≤ b ∧ a.hwCost ≤ c ∧ Within ⟨rest, b-a.err⟩ (c-a.hwCost) := by
  constructor
  · rintro ⟨_, h, he, hc⟩
    cases h with
    | @cons _ _ a t ha ht =>
      simp only [JointScore.add] at he hc
      exact ⟨a, ha, by omega, by omega, t, ht, by dsimp; omega, by omega⟩
  · rintro ⟨a, ha, he, hc, t, ht, hte, htc⟩
    dsimp at hte
    exact ⟨_, .cons ha ht, by dsimp [JointScore.add]; omega, by dsimp [JointScore.add]; omega⟩

/-- Every kept point is attainable and every original plan is componentwise covered. -/
structure Exact (stages : List (List JointScore)) (points : List JointScore) : Prop where
  attainable : ∀ v ∈ points, Attains Listed stages v
  cover : ∀ v, Attains Listed stages v → ∃ x ∈ points, ParetoDom x v

theorem empty : Exact [] [⟨0,0⟩] := by
  constructor
  · intro v h
    simp at h
    subst v
    exact .nil
  · intro v h
    cases h
    exact ⟨_, .head _, paretoDom_refl _⟩

def pairs (options points : List JointScore) :=
  options.flatMap fun a => points.map (a.add ·)

/-- A finite certificate for one backward DP fold. The two directions prevent both fabricated
    scores and disappearance of unsupported Pareto points. -/
def reductionOK (raw kept : List JointScore) : Bool :=
  kept.all (fun x => raw.contains x) && raw.all (fun y => kept.any (fun x => paretoDomBool x y))

theorem fold_exact {stages points options kept} (h : Exact stages points)
    (checked : reductionOK (pairs options points) kept = true) : Exact (options :: stages) kept := by
  simp only [reductionOK, Bool.and_eq_true] at checked
  obtain ⟨real, cover⟩ := checked
  constructor
  · intro v hv
    have mem := List.mem_of_elem_eq_true (List.all_eq_true.mp real v hv)
    obtain ⟨a, ha, m⟩ := List.mem_flatMap.mp mem
    obtain ⟨t, ht, rfl⟩ := List.mem_map.mp m
    exact .cons ha (h.attainable t ht)
  · intro v path
    cases path with
    | @cons _ _ a t ha ht =>
      obtain ⟨z, hz, hc, he⟩ := h.cover _ ht
      have mem : a.add z ∈ pairs options points :=
        List.mem_flatMap.mpr ⟨a, ha, List.mem_map.mpr ⟨z, hz, rfl⟩⟩
      obtain ⟨x, hx, dom⟩ := List.any_eq_true.mp (List.all_eq_true.mp cover _ mem)
      exact ⟨x, hx, paretoDom_trans ((paretoDomBool_iff ..).mp dom)
        ⟨Nat.add_le_add_left hc _, Nat.add_le_add_left he _⟩⟩

theorem exact_query {stages points} (s : Exact stages points) (b c : Nat) :
    Within ⟨stages, b⟩ c ↔ ∃ x ∈ points, x.err ≤ b ∧ x.hwCost ≤ c := by
  constructor
  · rintro ⟨v, hv, he, hc⟩
    obtain ⟨x, hx, dx, de⟩ := s.cover _ hv
    exact ⟨x, hx, Nat.le_trans de he, Nat.le_trans dx hc⟩
  · rintro ⟨x, hx, he, hc⟩
    exact ⟨x, s.attainable x hx, he, hc⟩

/-- Covers strict inequalities as well, so comparing against a parametric target preserves ties. -/
theorem exists_iff {stages points} (h : Exact stages points) (P : JointScore → Prop)
    (closed : ∀ x y, ParetoDom x y → P y → P x) :
    (∃ v, Attains Listed stages v ∧ P v) ↔ ∃ v ∈ points, P v := by
  constructor
  · rintro ⟨v, hv, hp⟩
    obtain ⟨x, hx, hd⟩ := h.cover v hv
    exact ⟨x, hx, closed x v hd hp⟩
  · rintro ⟨v, hv, hp⟩
    exact ⟨v, h.attainable v hv, hp⟩

/-- Lift a covered suffix to an arbitrary fixed prefix; each local completion remains feasible
    wherever it replaces the dominated completion, at no greater objective cost. -/
theorem prefix_safe {stages points} (h : Exact stages points) (pre v : JointScore)
    (path : Attains Listed stages v) :
    ∃ x ∈ points, Attains Listed stages x ∧ ParetoDom (pre.add x) (pre.add v) := by
  obtain ⟨x, hx, dc, de⟩ := h.cover _ path
  exact ⟨x, hx, h.attainable x hx, Nat.add_le_add_left dc _, Nat.add_le_add_left de _⟩

/-- A breakpoint certificate valid for *all* budgets from x.err up to the next cheaper error. -/
def cellOK (points : List JointScore) (x : JointScore) (stop : Option Nat) : Bool :=
  points.contains x && points.all (fun y => decide (x.hwCost ≤ y.hwCost) ||
    stop.any (fun b => decide (b ≤ y.err)))

theorem cell_optimal {stages points x stop} (h : Exact stages points)
    (cell : cellOK points x stop = true) {b : Nat} (lo : x.err ≤ b) (hi : ∀ u ∈ stop, b < u) :
    Within ⟨stages,b⟩ x.hwCost ∧ ∀ v, Attains Listed stages v → v.err ≤ b → x.hwCost ≤ v.hwCost := by
  simp only [cellOK, Bool.and_eq_true] at cell
  obtain ⟨mem, rest⟩ := cell
  refine ⟨⟨x, h.attainable x (List.mem_of_elem_eq_true mem), lo, Nat.le_refl _⟩, ?_⟩
  intro v hv he
  obtain ⟨y, hy, hc, hey⟩ := h.cover _ hv
  have split := List.all_eq_true.mp rest y hy
  simp only [Bool.or_eq_true] at split
  rcases split with cost | upper
  · exact Nat.le_trans (of_decide_eq_true cost) hc
  · cases stop with
    | none => simp at upper
    | some u =>
      have bound : u ≤ y.err := by simpa using upper
      have lt := hi u rfl
      omega

/-- Integer affine recurrences closed by induction, including descending target costs. -/
def linear (a d : Int) : Nat → Int
  | 0 => a
  | n+1 => linear a d n + d

theorem linear_closed (a d : Int) (n : Nat) : linear a d n = a + (n : Int)*d := by
  induction n with
  | zero => simp [linear]
  | succ n ih => simp [linear, ih, Int.add_mul, Int.add_assoc]

/-- Exact integer cutoffs on a budget cell; a signed affine target has at most one crossing. -/
theorem increasing_cut (a u : Int) {d : Int} (hd : 0 < d) (n : Nat) :
    linear a d n ≤ u ↔ (n : Int) ≤ (u-a)/d := by
  rw [linear_closed, Int.le_ediv_iff_mul_le hd]
  omega

theorem decreasing_cut (a u : Int) {d : Int} (hd : 0 < d) (n : Nat) :
    u ≤ linear a (-d) n ↔ (n : Int) ≤ (a-u)/d := by
  rw [linear_closed, Int.mul_neg, Int.le_ediv_iff_mul_le hd]
  omega

theorem hits_target (a u : Int) {d : Int} (hd : 0 < d) :
    (∃ t : Nat, linear a d t = u) ↔ a ≤ u ∧ d ∣ u-a := by
  constructor
  · rintro ⟨t, ht⟩
    rw [linear_closed, Int.mul_comm (t : Int) d] at ht
    have nonneg := Int.mul_nonneg (Int.le_of_lt hd) (Int.natCast_nonneg t)
    exact ⟨by omega, (t : Int), by omega⟩
  · rintro ⟨h, k, hk⟩
    have pos : 0 ≤ k := by
      apply Int.le_of_not_gt
      intro hn
      have prod := Int.mul_neg_of_pos_of_neg hd hn
      omega
    refine ⟨k.toNat, ?_⟩
    rw [linear_closed, Int.toNat_of_nonneg pos, Int.mul_comm k d]
    omega

inductive Sign where | infeasible | lt | eq | gt deriving DecidableEq, Repr

def classify (points : List JointScore) (b c : Int) : Sign :=
  if !points.any (fun x => decide ((x.err : Int) ≤ b)) then .infeasible
  else if points.any (fun x => decide ((x.err : Int) ≤ b ∧ (x.hwCost : Int) < c)) then .lt
  else if points.any (fun x => decide ((x.err : Int) ≤ b ∧ (x.hwCost : Int) ≤ c)) then .eq
  else .gt

/-- Specification of the returned sign over all attainable schedules, including infeasibility. -/
theorem classify_spec {stages points} (h : Exact stages points) (b c : Int) :
    (classify points b c = .infeasible ↔ ¬ ∃ x, Attains Listed stages x ∧ (x.err : Int) ≤ b) ∧
    (classify points b c = .lt ↔ ∃ x, Attains Listed stages x ∧ (x.err : Int) ≤ b ∧ (x.hwCost : Int) < c) ∧
    (classify points b c = .eq ↔
      (∃ x, Attains Listed stages x ∧ (x.err : Int) ≤ b ∧ (x.hwCost : Int) ≤ c) ∧
      ¬ ∃ x, Attains Listed stages x ∧ (x.err : Int) ≤ b ∧ (x.hwCost : Int) < c) ∧
    (classify points b c = .gt ↔
      (∃ x, Attains Listed stages x ∧ (x.err : Int) ≤ b) ∧
      ¬ ∃ x, Attains Listed stages x ∧ (x.err : Int) ≤ b ∧ (x.hwCost : Int) ≤ c) := by
  rw [exists_iff h (fun x => (x.err : Int) ≤ b) (by rintro x y ⟨_, de⟩ hp; omega),
      exists_iff h (fun x => (x.err : Int) ≤ b ∧ (x.hwCost : Int) < c)
        (by rintro x y ⟨dc, de⟩ ⟨he, hc⟩; exact ⟨by omega, by omega⟩),
      exists_iff h (fun x => (x.err : Int) ≤ b ∧ (x.hwCost : Int) ≤ c)
        (by rintro x y ⟨dc, de⟩ ⟨he, hc⟩; exact ⟨by omega, by omega⟩)]
  simp only [classify, Bool.not_eq_true', Bool.eq_false_iff, List.any_eq_true, decide_eq_true_eq]
  split <;> (try split) <;> (try split) <;> grind

/-- RKF's known grid cover supplies this table to the search. A byte/error exclusion at a
    compressed boundary also excludes the original physical-grid plans. -/
theorem grid_exclusion {d gs points b c}
    (h : Exact (gs.map (ContractionPipeline.Grid.options d)) points)
    (no : ¬ ∃ x ∈ points, x.err ≤ b ∧ x.hwCost ≤ c) :
    ∀ v, Attains (ContractionPipeline.Offers d) gs v → v.err ≤ b → c < v.hwCost := by
  intro v hv he
  obtain ⟨r, hr, rc, re⟩ := reduce_plan _ (ContractionPipeline.options_cover d) hv
  apply Nat.lt_of_not_ge
  intro hc
  exact no ((exact_query h b c).mp ⟨r, hr, Nat.le_trans re he, Nat.le_trans rc hc⟩)

end SuffixFrontier
