import Init

/-!
# Single-coordinate probes classify all bounded Top-1 futures

Each ID receives an independent nonnegative integer increment at most B.
The reader observes the winner's ID, breaking ties by the smaller ID.
An ID's threshold is its first winning increment against the original peak,
clipped to B+1 if no permitted increment suffices.
-/

namespace RKF.SelectionThreshold

variable {n : Nat}
abbrev Scores (n : Nat) := Fin n → Nat

def Ahead (i j : Fin n) (a b : Nat) : Prop := b < a ∨ (b = a ∧ i ≤ j)

def Wins (x z : Scores n) (i : Fin n) : Prop :=
  ∀ j, Ahead i j (x i + z i) (x j + z j)

def Peak (x : Scores n) (w : Fin n) : Prop := ∀ j, Ahead w j (x w) (x j)

def threshold (x : Scores n) (w : Fin n) (B : Nat) (i : Fin n) : Nat :=
  min (B+1) (x w - x i + if w < i then 1 else 0)

def probe (i : Fin n) (t : Nat) : Scores n := fun j => if j = i then t else 0

variable {x y z : Scores n} {w v i : Fin n} {B t : Nat}

private theorem reaches_peak (hw : Peak x w) (ht : t ≤ B) :
    Ahead i w (x i + t) (x w) ↔ threshold x w B i ≤ t := by
  have h := hw i
  unfold Ahead at *
  unfold threshold
  split <;> omega

theorem probe_iff (hw : Peak x w) (ht : t ≤ B) :
    Wins x (probe i t) i ↔ threshold x w B i ≤ t := by
  rw [← reaches_peak hw ht]
  constructor
  · intro h
    specialize h w
    simp [probe] at h
    unfold Ahead at *
    split at h <;> omega
  · intro h j
    have hj := hw j
    simp [probe]
    unfold Ahead at *
    split
    · subst j
      omega
    · omega

/-- Every contender whose threshold is reachable has an exact score gap. -/
private theorem gap (hx : Peak x w) (hy : Peak y w)
    (eq : threshold x w B = threshold y w B) (reachable : threshold x w B i ≤ B) :
    x w + y i = y w + x i := by
  have same := congrFun eq i
  have xi := hx i
  have yi := hy i
  unfold Ahead at xi yi
  unfold threshold at same reachable
  omega

private theorem transfer (hx : Peak x w) (hy : Peak y w)
    (eq : threshold x w B = threshold y w B) (hz : ∀ j, z j ≤ B)
    (h : Wins x z i) : Wins y z i := by
  intro j
  have hi : Ahead i w (x i + z i) (x w) := by
    have h' := h w
    unfold Ahead at *
    omega
  have ei := (reaches_peak hx (hz i)).mp hi
  by_cases ej : threshold y w B j ≤ z j
  · -- Both reach the original peak, so their relative order is unchanged.
    have gi := gap hx hy eq (Nat.le_trans ei (hz i))
    have gj := gap hy hx eq.symm (Nat.le_trans ej (hz j))
    have hij := h j
    unfold Ahead at hij ⊢
    omega
  · -- An unreachable contender still loses to the original peak.
    have yi := (reaches_peak (i := i) hy (hz i)).mpr (eq ▸ ei)
    have yj := mt (reaches_peak (i := j) hy (hz j)).mp ej
    unfold Ahead at yi yj ⊢
    omega

def SameProbes (x y : Scores n) (B : Nat) : Prop :=
  ∀ i t, t ≤ B → (Wins x (probe i t) i ↔ Wins y (probe i t) i)

def SameFutures (x y : Scores n) (B : Nat) : Prop :=
  ∀ z : Scores n, (∀ j, z j ≤ B) → ∀ i, Wins x z i ↔ Wins y z i

/-- The clipped integer is characterized by all legal threshold tests. -/
theorem probes_iff (hx : Peak x w) (hy : Peak y v) :
    SameProbes x y B ↔ threshold x w B = threshold y v B := by
  constructor
  · intro h
    funext i
    have cmp (s : Nat) (le : s ≤ B) :
        threshold x w B i ≤ s ↔ threshold y v B i ≤ s := by
      rw [← probe_iff hx le, ← probe_iff hy le]
      exact h i s le
    have a : threshold x w B i ≤ B+1 := Nat.min_le_left _ _
    have b : threshold y v B i ≤ B+1 := Nat.min_le_left _ _
    by_cases same : threshold x w B i = threshold y v B i
    · exact same
    · -- The smaller of the unequal thresholds is a valid separating probe.
      have witness := cmp (min (threshold x w B i) (threshold y v B i)) (by omega)
      omega
  · intro eq i s le
    rw [probe_iff hx le, probe_iff hy le, eq]

/-- All multivariate futures and just the single-coordinate tests induce
the same partition, exactly equality of threshold vectors. -/
theorem futures_iff (hx : Peak x w) (hy : Peak y v) :
    SameFutures x y B ↔ threshold x w B = threshold y v B := by
  constructor
  · intro h
    apply (probes_iff hx hy).mp
    intro j s le
    exact h (probe j s) (by intro a; unfold probe; split <;> omega) j
  · intro eq
    have same : w = v := by
      have he := congrFun eq w
      have hv := hy w
      simp [threshold] at he
      unfold Ahead at hv
      split at he <;> omega
    subst v
    intro f hf j
    exact ⟨transfer hx hy eq hf, transfer hy hx eq.symm hf⟩

end RKF.SelectionThreshold
