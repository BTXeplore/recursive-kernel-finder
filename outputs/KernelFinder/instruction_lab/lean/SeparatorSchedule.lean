import MaxPlusPipeline

namespace SeparatorSchedule

/-- Any combiner monotone in both arguments supports exact min-elimination across a separator. -/
def BiMonotone (op : Nat → Nat → Nat) : Prop :=
  ∀ {a₁ a₂ b₁ b₂ : Nat}, a₁ ≤ a₂ → b₁ ≤ b₂ → op a₁ b₁ ≤ op a₂ b₂

def joinedWith (op : Nat → Nat → Nat) (keys : List κ) (left right : κ → List Nat) : List Nat :=
  keys.flatMap fun k => (left k).flatMap fun a => (right k).map (op a ·)

def eliminatedWith (op : Nat → Nat → Nat) (keys : List κ) (left right : κ → List Nat) : List Nat :=
  keys.filterMap fun k => do
    let a ← (left k).min?
    let b ← (right k).min?
    return op a b

/-- Min-sum elimination when left and right have no remaining shared variable once k is fixed.
    Each list contains costs of legal assignments. An empty list means infeasible. -/
def joined (keys : List κ) (left right : κ → List Nat) : List Nat :=
  joinedWith (· + ·) keys left right

def eliminated (keys : List κ) (left right : κ → List Nat) : List Nat :=
  eliminatedWith (· + ·) keys left right

private theorem minWitness {xs : List Nat} {x : Nat} (hx : x ∈ xs) :
    ∃ m, xs.min? = some m ∧ m ≤ x := by
  cases h : xs.min? with
  | none => simp [List.min?_eq_none_iff.mp h] at hx
  | some m => exact ⟨m, rfl, (List.min?_eq_some_iff.mp h).2 _ hx⟩

/-- Universal bi-monotone separator elimination: unifies serial `+`, overlapped `max`,
    and full double-buffered `MaxPlusPipeline.overlap2 steps` across treewidth bags. -/
theorem separator_exact_bimonotone (op : Nat → Nat → Nat) (hmono : BiMonotone op)
    (keys : List κ) (left right : κ → List Nat) :
    (eliminatedWith op keys left right).min? = (joinedWith op keys left right).min? := by
  have subset : eliminatedWith op keys left right ⊆ joinedWith op keys left right := by
    intro n hn
    obtain ⟨k, hk, he⟩ := List.mem_filterMap.mp hn
    cases hl : (left k).min? <;> cases hr : (right k).min? <;> simp [hl, hr] at he
    subst n
    exact List.mem_flatMap.mpr ⟨k, hk, List.mem_flatMap.mpr ⟨_, (List.min?_eq_some_iff.mp hl).1,
      List.mem_map.mpr ⟨_, (List.min?_eq_some_iff.mp hr).1, rfl⟩⟩⟩
  have cover (n) (hn : n ∈ joinedWith op keys left right) :
      ∃ v ∈ eliminatedWith op keys left right, v ≤ n := by
    obtain ⟨k, hk, h⟩ := List.mem_flatMap.mp hn
    obtain ⟨a, ha, h⟩ := List.mem_flatMap.mp h
    obtain ⟨b, hb, rfl⟩ := List.mem_map.mp h
    obtain ⟨u, hu, hle⟩ := minWitness ha
    obtain ⟨v, hv, hle'⟩ := minWitness hb
    exact ⟨op u v, List.mem_filterMap.mpr ⟨k, hk, by simp [hu, hv]⟩, hmono hle hle'⟩
  cases h : (joinedWith op keys left right).min? with
  | none =>
    apply List.min?_eq_none_iff.mpr
    cases he : eliminatedWith op keys left right with
    | nil => rfl
    | cons x _ =>
      have bad := subset (show x ∈ eliminatedWith op keys left right by simp [he])
      simp [List.min?_eq_none_iff.mp h] at bad
  | some m =>
    obtain ⟨hm, hmin⟩ := List.min?_eq_some_iff.mp h
    obtain ⟨v, hv, hvle⟩ := cover _ hm
    have eq := Nat.le_antisymm hvle (hmin _ (subset hv))
    exact List.min?_eq_some_iff.mpr ⟨eq ▸ hv, fun _ hx => hmin _ (subset hx)⟩

theorem biMonotone_add : BiMonotone (· + ·) := fun ha hb => Nat.add_le_add ha hb

theorem biMonotone_max : BiMonotone max := by
  intro a₁ a₂ b₁ b₂ ha hb; omega

theorem biMonotone_overlap2 (steps : Nat) : BiMonotone (MaxPlusPipeline.overlap2 steps) := by
  intro a₁ a₂ b₁ b₂ ha hb
  cases steps with
  | zero => simp [MaxPlusPipeline.overlap2]
  | succ n =>
    simp only [MaxPlusPipeline.overlap2]
    have hmul : n * max a₁ b₁ ≤ n * max a₂ b₂ := Nat.mul_le_mul_left n (by omega)
    omega

theorem separator_exact (keys : List κ) (left right : κ → List Nat) :
    (eliminated keys left right).min? = (joined keys left right).min? :=
  separator_exact_bimonotone (· + ·) biMonotone_add keys left right

theorem separator_exact_max (keys : List κ) (left right : κ → List Nat) :
    (eliminatedWith max keys left right).min? = (joinedWith max keys left right).min? :=
  separator_exact_bimonotone max biMonotone_max keys left right

theorem separator_exact_overlap2 (steps : Nat) (keys : List κ) (left right : κ → List Nat) :
    (eliminatedWith (MaxPlusPipeline.overlap2 steps) keys left right).min? =
    (joinedWith (MaxPlusPipeline.overlap2 steps) keys left right).min? :=
  separator_exact_bimonotone (MaxPlusPipeline.overlap2 steps) (biMonotone_overlap2 steps) keys left right

/-- Affine issue times on tile index i. Read starts at i*P and compute at i*P+d.
    Edges enforce exclusive use of each engine and reuse of the same physical slot. -/
def Edges (d c slots pitch : Nat) : Prop := ∀ i : Nat,
  i*pitch + d ≤ (i+1)*pitch ∧
  i*pitch + d + c ≤ (i+1)*pitch + d ∧
  i*pitch + d + c ≤ (i+slots)*pitch

theorem affine_edges_iff (d c slots pitch : Nat) :
    Edges d c slots pitch ↔ d ≤ pitch ∧ c ≤ pitch ∧ d+c ≤ slots*pitch := by
  constructor
  · intro h; have h0 := h 0; simp at h0; omega
  · intro ⟨h₁,h₂,h₃⟩ i; simp only [Nat.add_mul, Nat.one_mul]; omega

def slots (overlap : Bool) : Nat := if overlap then 2 else 1
def period (overlap : Bool) (d c : Nat) := if overlap then max d c else d+c

theorem optimal_period (o : Bool) (d c : Nat) :
    Edges d c (slots o) (period o d c) ∧ ∀ t, Edges d c (slots o) t → period o d c ≤ t := by
  simp only [affine_edges_iff]
  constructor
  · cases o <;> simp [slots, period] <;> omega
  · intro t h
    cases o <;> simp [slots, period] at h ⊢ <;> omega

theorem overlap_finish (n d c : Nat) :
    n * period true d c + d + c = MaxPlusPipeline.overlap2 (n+1) d c := by
  simp [period, MaxPlusPipeline.overlap2]; omega

end SeparatorSchedule
