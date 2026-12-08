import RecursiveFuser.BudgetPolicy

namespace RecursiveFuser.FusionBudget.BudgetPolicy

/-- Indices address each state's outgoing edges in the frozen graph. A witness succeeds
    exactly when it consumes the full list and stops at the terminal. -/
def replay {ι : Type} [DecidableEq ι] (g : ι → List (Edge ι)) (terminal : ι) :
    ι → List Nat → Option Score
  | s, [] => if s = terminal then some ⟨0, 0⟩ else none
  | s, i :: path => if s = terminal then none else do
      let edge ← (g s)[i]?
      let suffix ← replay g terminal edge.dst path
      return edge.weight.extend suffix

variable {ι : Type} [DecidableEq ι] {g : ι → List (Edge ι)} {t s : ι} {v : Score}

/-- Every accepted witness realizes its reported score in the graph. -/
theorem replay_sound {path : List Nat} (h : replay g t s path = some v) : Runs g t s v := by
  induction path generalizing s v with
  | nil =>
    by_cases hs : s = t
    · subst s
      simp [replay] at h
      subst v
      exact Runs.done
    · simp [replay, hs] at h
  | cons i path ih =>
    by_cases hs : s = t
    · simp [replay, hs] at h
    · cases he : (g s)[i]? with
      | none => simp [replay, hs, he] at h
      | some e =>
        cases hv : replay g t e.dst path with
        | none => simp [replay, hs, he, hv] at h
        | some w =>
          simp [replay, hs, he, hv] at h
          subst v
          exact Runs.step (List.mem_of_getElem? he) (ih hv)

/-- If the terminal has no outgoing edge, every modeled run has an index witness. -/
theorem replay_complete (sink : g t = []) (run : Runs g t s v) :
    ∃ path, replay g t s path = some v := by
  induction run with
  | done => exact ⟨[], by simp [replay]⟩
  | @step s e w hm _ ih =>
    obtain ⟨path, hv⟩ := ih
    obtain ⟨i, he⟩ := List.getElem?_of_mem hm
    have hs : s ≠ t := by
      intro h
      subst s
      simp [sink] at hm
    exact ⟨i :: path, by simp [replay, hs, he, hv]⟩

/-- Check both parts of a compiler claim. The table fixes the optimal score and the
    edge indices must realize exactly that score under this graph's numbering. -/
def accepts {ι : Type} [DecidableEq ι] (g : ι → List (Edge ι)) (terminal s : ι)
    (points : List Score) (cap : Nat) : Option (Score × List Nat) → Bool
  | none => decide (choose cap points = none)
  | some (v, path) => decide (choose cap points = some v ∧ replay g terminal s path = some v)

theorem accepts_some_iff {points : List Score} (ex : Exact g t s points) (cap : Nat)
    (v : Score) (path : List Nat) :
    accepts g t s points cap (some (v, path)) = true ↔
      Minimum (fun w => Runs g t s w ∧ w.peak ≤ cap) v ∧ replay g t s path = some v := by
  simp [accepts, choose_some_iff ex cap v]

theorem accepts_none_iff {points : List Score} (ex : Exact g t s points) (cap : Nat) :
    accepts g t s points cap none = true ↔ ¬ ∃ v, Runs g t s v ∧ v.peak ≤ cap := by
  simp [accepts, choose_none_iff ex cap]


/-- Edge eligibility for the suffix policy. The cap applies to both the edge and the
    child. A parent's peak can mask peak differences between tied child plans. -/
private def matchesScore (fronts : ι → List Score) (cap : Nat) (v : Score) (e : Edge ι) : Bool :=
  decide (e.weight.peak ≤ cap ∧ (choose cap (fronts e.dst)).map e.weight.extend = some v)

/-- Deterministic transition, indexed in the frozen graph's local edge ordering. -/
private def firstStep (g : ι → List (Edge ι)) (fronts : ι → List Score) (cap : Nat) (s : ι) :
    Option (Nat × Edge ι) := do
  let v ← choose cap (fronts s)
  let i ← (g s).findIdx? (matchesScore fronts cap v)
  let e ← (g s)[i]?
  return (i, e)

/-- A valid canonical path follows the first matching transition at every state,
    including after reaching a child whose peak was masked by its parent. -/
private def followsFirst (g : ι → List (Edge ι)) (t : ι) (fronts : ι → List Score) (cap : Nat) :
    ι → List Nat → Bool
  | s, [] => decide (s = t)
  | s, i :: path => if s = t then false else
      match firstStep g fronts cap s with
      | none => false
      | some (j, e) => decide (i = j) && followsFirst g t fronts cap e.dst path

private theorem follows_unique {fronts : ι → List Score} {cap : Nat} {p q : List Nat}
    (hp : followsFirst g t fronts cap s p = true) (hq : followsFirst g t fronts cap s q = true) :
    p = q := by
  induction p generalizing s q with
  | nil =>
    have hs : s = t := by simpa [followsFirst] using hp
    cases q with
    | nil => rfl
    | cons j qs => simp [followsFirst, hs] at hq
  | cons i ps ih =>
    by_cases hs : s = t
    · simp [followsFirst, hs] at hp
    · cases q with
      | nil => simp [followsFirst, hs] at hq
      | cons j qs =>
        cases hn : firstStep g fronts cap s with
        | none => simp [followsFirst, hs, hn] at hp
        | some next =>
          obtain ⟨k, e⟩ := next
          simp [followsFirst, hs, hn] at hp hq
          rw [hp.1, hq.1, ih hp.2 hq.2]

/-- Certify the unique physical path dictated by the pinned edge order and suffix policy. -/
def acceptsCanonical {ι : Type} [DecidableEq ι] (g : ι → List (Edge ι)) (t s : ι)
    (fronts : ι → List Score) (cap : Nat) (claim : Option (Score × List Nat)) : Bool :=
  accepts g t s (fronts s) cap claim && match claim with
    | none => true
    | some (_, path) => followsFirst g t fronts cap s path

theorem acceptsCanonical_implies_accepts {fronts : ι → List Score} {cap : Nat}
    {claim : Option (Score × List Nat)} (h : acceptsCanonical g t s fronts cap claim = true) :
    accepts g t s (fronts s) cap claim = true := (Bool.and_eq_true_iff.mp h).1

/-- Fixed graph and local edge order, state, tables, and cap admit at most one claim.
    This includes the path itself as well as its score. -/
theorem acceptsCanonical_unique {fronts : ι → List Score} {cap : Nat} {a b : Option (Score × List Nat)}
    (ha : acceptsCanonical g t s fronts cap a = true)
    (hb : acceptsCanonical g t s fronts cap b = true) : a = b := by
  cases a with
  | none =>
    cases b with
    | none => rfl
    | some b =>
      obtain ⟨v, p⟩ := b
      simp [acceptsCanonical, accepts] at ha hb
      simp [ha] at hb
  | some a =>
    obtain ⟨v, p⟩ := a
    cases b with
    | none =>
      simp [acceptsCanonical, accepts] at ha hb
      simp [hb] at ha
    | some b =>
      obtain ⟨w, q⟩ := b
      simp [acceptsCanonical, accepts] at ha hb
      have hscore := Option.some.inj (ha.1.1.symm.trans hb.1.1)
      simp [hscore, follows_unique ha.2 hb.2]


private theorem extend_lex (a : Score) {x y : Score} (h : LexLE x y) :
    LexLE (a.extend x) (a.extend y) := by
  rcases h with h | ⟨hte, hpe⟩
  · exact Or.inl (Nat.add_lt_add_left h _)
  · exact Or.inr ⟨by simp [Score.extend, hte],
      Nat.max_le.mpr ⟨Nat.le_max_left _ _, Nat.le_trans hpe (Nat.le_max_right _ _)⟩⟩

omit [DecidableEq ι] in
/-- Optimizing a suffix under the same cap can only improve the realized parent score.
    Consequently every optimum at a nonterminal has a first edge matching that optimum. -/
private theorem matching_exists {fronts : ι → List Score} {cap : Nat}
    (ex : ∀ z, Exact g t z (fronts z)) (hs : s ≠ t) (sel : choose cap (fronts s) = some v) :
    ∃ e, e ∈ g s ∧ matchesScore fronts cap v e = true := by
  have opt := (choose_some_iff (ex s) cap v).mp sel
  obtain ⟨run, within⟩ := opt.feasible
  cases run with
  | done => exact (hs rfl).elim
  | @step _ e w hm hw =>
    obtain ⟨edgeCap, childCap⟩ := Nat.max_le.mp within
    cases hz : choose cap (fronts e.dst) with
    | none => exact ((choose_none_iff (ex e.dst) cap).mp hz ⟨w, hw, childCap⟩).elim
    | some z =>
      have child := (choose_some_iff (ex e.dst) cap z).mp hz
      have h₁ := extend_lex e.weight (child.least w ⟨hw, childCap⟩)
      have h₂ := opt.least (e.weight.extend z)
        ⟨Runs.step hm child.feasible.1, Nat.max_le.mpr ⟨edgeCap, child.feasible.2⟩⟩
      exact ⟨e, hm, by simp [matchesScore, hz, edgeCap, lex_antisymm h₁ h₂]⟩

omit [DecidableEq ι] in
private theorem firstStep_exists {fronts : ι → List Score} {cap : Nat}
    (ex : ∀ z, Exact g t z (fronts z)) (hs : s ≠ t) (sel : choose cap (fronts s) = some v) :
    ∃ i e z, firstStep g fronts cap s = some (i, e) ∧ (g s)[i]? = some e ∧
      choose cap (fronts e.dst) = some z ∧ e.weight.extend z = v := by
  have hi := List.findIdx?_eq_some_of_exists (matching_exists ex hs sel)
  let i := (g s).findIdx (matchesScore fronts cap v)
  change (g s).findIdx? (matchesScore fronts cap v) = some i at hi
  have hp := List.of_findIdx?_eq_some hi
  cases he : (g s)[i]? with
  | none => simp [he] at hp
  | some e =>
    simp only [he] at hp
    cases hz : choose cap (fronts e.dst) with
    | none => simp [matchesScore, hz] at hp
    | some z =>
      simp [matchesScore, hz] at hp
      exact ⟨i, e, z, by simp [firstStep, sel, hi, he], he, hz, hp.2⟩

private theorem canonical_path_exists {fronts : ι → List Score} {cap : Nat}
    (rank : ι → Nat) (sink : g t = []) (desc : ∀ a e, e ∈ g a → rank e.dst < rank a)
    (ex : ∀ z, Exact g t z (fronts z)) (sel : choose cap (fronts s) = some v) :
    ∃ p, replay g t s p = some v ∧ followsFirst g t fronts cap s p = true := by
  induction hr : rank s using Nat.strongRecOn generalizing s v with
  | ind n ih =>
    by_cases hs : s = t
    · subst s
      have run := ((choose_some_iff (ex t) cap v).mp sel).feasible.1
      cases run with
      | done => exact ⟨[], by simp [replay], by simp [followsFirst]⟩
      | step hm _ => simp [sink] at hm
    · obtain ⟨i, e, z, hn, he, hz, hscore⟩ := firstStep_exists ex hs sel
      have lt := desc s e (List.mem_of_getElem? he)
      obtain ⟨p, hp, hfirst⟩ := ih (rank e.dst) (by omega) hz rfl
      exact ⟨i :: p, by simp [replay, hs, he, hp, hscore], by simp [followsFirst, hs, hn, hfirst]⟩

/-- Exact tables on a terminal-sink graph with a decreasing natural rank admit a
    canonical compiler claim for every cap, including the infeasible case. -/
theorem acceptsCanonical_exists {fronts : ι → List Score}
    (rank : ι → Nat) (sink : g t = []) (desc : ∀ a e, e ∈ g a → rank e.dst < rank a)
    (ex : ∀ z, Exact g t z (fronts z)) (cap : Nat) :
    ∃ claim, acceptsCanonical g t s fronts cap claim = true := by
  cases hv : choose cap (fronts s) with
  | none => exact ⟨none, by simp [acceptsCanonical, accepts, hv]⟩
  | some v =>
    obtain ⟨p, hp, hf⟩ := canonical_path_exists rank sink desc ex hv
    exact ⟨some (v, p), by simp [acceptsCanonical, accepts, hv, hp, hf]⟩


omit [DecidableEq ι] in
private theorem firstStep_congr {xs ys : ι → List Score} {cap : Nat}
    (h : ∀ a, choose cap (xs a) = choose cap (ys a)) (s : ι) :
    firstStep g xs cap s = firstStep g ys cap s := by
  have same (v : Score) : matchesScore xs cap v = matchesScore ys cap v := by
    funext e
    simp [matchesScore, h]
  simp only [firstStep, h, same]

private theorem followsFirst_congr {xs ys : ι → List Score} {cap : Nat}
    (h : ∀ a, choose cap (xs a) = choose cap (ys a)) (s : ι) (path : List Nat) :
    followsFirst g t xs cap s path = followsFirst g t ys cap s path := by
  induction path generalizing s with
  | nil => rfl
  | cons i path ih => simp only [followsFirst, firstStep_congr h, ih]

/-- Changing the certified table representation at every state leaves even the
    accepted physical path unchanged, provided the graph's edge numbering is fixed. -/
theorem acceptsCanonical_exact_eq {xs ys : ι → List Score}
    (hx : ∀ a, Exact g t a (xs a)) (hy : ∀ a, Exact g t a (ys a))
    (cap : Nat) (claim : Option (Score × List Nat)) :
    acceptsCanonical g t s xs cap claim = acceptsCanonical g t s ys cap claim := by
  have h (a : ι) := choose_exact_eq (hx a) (hy a) cap
  cases claim with
  | none => simp [acceptsCanonical, accepts, h]
  | some pair =>
    obtain ⟨v, p⟩ := pair
    simp [acceptsCanonical, accepts, h, followsFirst_congr h]

end RecursiveFuser.FusionBudget.BudgetPolicy
