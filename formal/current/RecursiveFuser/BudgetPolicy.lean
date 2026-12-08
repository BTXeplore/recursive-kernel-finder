import RecursiveFuser.FusionBudget

namespace RecursiveFuser.FusionBudget.BudgetPolicy

/-- Minimize modeled traffic, then minimize peak among the traffic ties. -/
def LexLE (x y : Score) : Prop :=
  x.traffic < y.traffic ∨ (x.traffic = y.traffic ∧ x.peak ≤ y.peak)

instance (x y : Score) : Decidable (LexLE x y) := inferInstanceAs (Decidable (_ ∨ _))

private theorem lex_refl (x : Score) : LexLE x x := Or.inr ⟨rfl, Nat.le_refl _⟩

private theorem lex_trans {x y z : Score} (h : LexLE x y) (k : LexLE y z) : LexLE x z := by
  unfold LexLE at *
  omega

private theorem lex_reverse {x y : Score} (h : ¬ LexLE x y) : LexLE y x := by
  unfold LexLE at *
  omega

theorem lex_antisymm {x y : Score} (h : LexLE x y) (k : LexLE y x) : x = y := by
  cases x
  cases y
  simp only [LexLE] at h k
  congr <;> omega

/-- An optimum specifies the score. Distinct plans can realize the same score. -/
structure Minimum (allowed : Score → Prop) (x : Score) : Prop where
  feasible : allowed x
  least : ∀ y, allowed y → LexLE x y

/-- One result type covers both certified infeasibility and a realized optimum. -/
def Describes (allowed : Score → Prop) : Option Score → Prop
  | none => ¬ ∃ y, allowed y
  | some x => Minimum allowed x

private theorem describes_unique {allowed : Score → Prop} {a b : Option Score}
    (ha : Describes allowed a) (hb : Describes allowed b) : a = b := by
  cases a with
  | none =>
    cases b with
    | none => rfl
    | some y => exact (ha ⟨y, hb.feasible⟩).elim
  | some x =>
    cases b with
    | none => exact (hb ⟨x, ha.feasible⟩).elim
    | some y => exact congrArg some (lex_antisymm (ha.least y hb.feasible) (hb.least x ha.feasible))

private def insertBest (x : Score) : Option Score → Option Score
  | none => some x
  | some y => if LexLE x y then some x else some y

/-- Reference policy for an unordered table, including dominated points and duplicates. -/
def choose (cap : Nat) : List Score → Option Score
  | [] => none
  | x :: xs => if x.peak ≤ cap then insertBest x (choose cap xs) else choose cap xs

private theorem insert_spec {allowed : Score → Prop} {o : Option Score} (x : Score)
    (h : Describes allowed o) : Describes (fun v => v = x ∨ allowed v) (insertBest x o) := by
  cases o with
  | none =>
    refine ⟨Or.inl rfl, ?_⟩
    rintro y (rfl | hy)
    · exact lex_refl _
    · exact (h ⟨y, hy⟩).elim
  | some y =>
    by_cases hxy : LexLE x y
    · simp only [insertBest, hxy, ↓reduceIte]
      refine ⟨Or.inl rfl, ?_⟩
      rintro z (rfl | hz)
      · exact lex_refl _
      · exact lex_trans hxy (h.least z hz)
    · simp only [insertBest, hxy, ↓reduceIte]
      refine ⟨Or.inr h.feasible, ?_⟩
      rintro z (rfl | hz)
      · exact lex_reverse hxy
      · exact h.least z hz

theorem choose_spec (cap : Nat) (points : List Score) :
    Describes (fun v => v ∈ points ∧ v.peak ≤ cap) (choose cap points) := by
  induction points with
  | nil => simp [choose, Describes]
  | cons x xs ih =>
    by_cases hx : x.peak ≤ cap
    · simp only [choose, hx, ↓reduceIte]
      have he : (fun v => v ∈ x :: xs ∧ v.peak ≤ cap) =
          (fun v => v = x ∨ (v ∈ xs ∧ v.peak ≤ cap)) := by
        funext v
        simp only [List.mem_cons]
        apply propext
        grind
      exact he ▸ insert_spec x ih
    · simp only [choose, hx, ↓reduceIte]
      have he : (fun v => v ∈ x :: xs ∧ v.peak ≤ cap) =
          (fun v => v ∈ xs ∧ v.peak ≤ cap) := by
        funext v
        simp only [List.mem_cons]
        apply propext
        grind
      exact he ▸ ih

/-- Two tables with the same scores give identical results for every cap, regardless of
    enumeration or multiplicity. -/
theorem choose_ext (cap : Nat) {xs ys : List Score} (same : ∀ v, v ∈ xs ↔ v ∈ ys) :
    choose cap xs = choose cap ys := by
  have h := choose_spec cap xs
  simp only [same] at h
  exact describes_unique h (choose_spec cap ys)

/-- Pareto coverage is sufficient even for an attainable score omitted from the table:
    its covering point satisfies the cap and is lexicographically at least as good. -/
theorem choose_graph_spec {ι : Type} {g : ι → List (Edge ι)} {t s : ι}
    {points : List Score} (ex : Exact g t s points) (cap : Nat) :
    Describes (fun v => Runs g t s v ∧ v.peak ≤ cap) (choose cap points) := by
  have hp := choose_spec cap points
  cases h : choose cap points with
  | none =>
    rw [h] at hp
    rintro ⟨v, run, hc⟩
    obtain ⟨w, hm, _, hpeak⟩ := ex.cover v run
    exact hp ⟨w, hm, Nat.le_trans hpeak hc⟩
  | some x =>
    rw [h] at hp
    obtain ⟨⟨hm, hc⟩, least⟩ := hp
    refine ⟨⟨ex.real x hm, hc⟩, ?_⟩
    rintro v ⟨run, hv⟩
    obtain ⟨w, hw, htraffic, hpeak⟩ := ex.cover v run
    apply lex_trans (least w ⟨hw, Nat.le_trans hpeak hv⟩)
    unfold LexLE
    omega

theorem choose_none_iff {ι : Type} {g : ι → List (Edge ι)} {t s : ι}
    {points : List Score} (ex : Exact g t s points) (cap : Nat) :
    choose cap points = none ↔ ¬ ∃ v, Runs g t s v ∧ v.peak ≤ cap := by
  constructor
  · intro h
    have hs := choose_graph_spec ex cap
    rw [h] at hs
    exact hs
  · intro h
    exact describes_unique (choose_graph_spec ex cap) h

theorem choose_some_iff {ι : Type} {g : ι → List (Edge ι)} {t s : ι}
    {points : List Score} (ex : Exact g t s points) (cap : Nat) (x : Score) :
    choose cap points = some x ↔ Minimum (fun v => Runs g t s v ∧ v.peak ≤ cap) x := by
  constructor
  · intro h
    have hs := choose_graph_spec ex cap
    rw [h] at hs
    exact hs
  · intro h
    exact describes_unique (choose_graph_spec ex cap) h

/-- Independent exact frontier constructions agree even when they retain different points. -/
theorem choose_exact_eq {ι : Type} {g : ι → List (Edge ι)} {t s : ι} {xs ys : List Score}
    (hx : Exact g t s xs) (hy : Exact g t s ys) (cap : Nat) : choose cap xs = choose cap ys :=
  describes_unique (choose_graph_spec hx cap) (choose_graph_spec hy cap)

/-- Ordered frontier lookup returns the last entry meeting the inclusive cap. -/
def rightmost (cap : Nat) : List Score → Option Score
  | [] => none
  | x :: xs => (rightmost cap xs).orElse (fun _ => if x.peak ≤ cap then some x else none)

/-- Production lookup may use the rightmost feasible entry in a frontier sorted by
    increasing peak and strictly decreasing traffic. -/
theorem choose_rightmost (cap : Nat) {points : List Score}
    (ordered : points.Pairwise (fun x y => x.peak < y.peak ∧ y.traffic < x.traffic)) :
    choose cap points = rightmost cap points := by
  induction points with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨head, tail⟩ := List.pairwise_cons.mp ordered
    have ht := ih tail
    have hs := choose_spec cap xs
    cases h : choose cap xs with
    | none =>
      simp [choose, rightmost, ← ht, h, insertBest]
    | some y =>
      rw [h] at hs
      have hy := (head y hs.feasible.1).2
      have hn : ¬ LexLE x y := by
        unfold LexLE
        omega
      simp [choose, rightmost, ← ht, h, insertBest, hn]

end RecursiveFuser.FusionBudget.BudgetPolicy
