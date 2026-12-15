/- A self-contained lemma set about the exact launch predicate in the
   assisted 1214 candidate. It makes no latency or hardware optimality claim. -/
namespace WaveLaw

def waves (jobs : Nat) : Nat := (jobs+47)/48

-- Each five-block program keeps its coefficients and loops five times.
def five (n : Nat) : Prop := 48 ≤ n ∧ 50 * waves n ≤ 11 * waves (5*n)

def gap (n : Nat) : Int := 50 * (waves n : Int) - 11 * (waves (5*n) : Int)

theorem decides (n : Nat) : five n ↔ 48 ≤ n ∧ gap n ≤ 0 := by
  unfold five gap
  omega

theorem drift (n : Nat) : gap (n+48) = gap n - 5 := by
  have h₁ : waves (n+48) = waves n + 1 := by unfold waves; omega
  have h₂ : waves (5*(n+48)) = waves (5*n) + 5 := by unfold waves; omega
  unfold gap
  rw [h₁, h₂]
  omega

theorem recurrence (n : Nat) : gap (n+96) - 2 * gap (n+48) + gap n = 0 := by
  rw [show n+96 = (n+48)+48 by omega, drift (n+48), drift n]
  omega

theorem gap_not_zero (n : Nat) (pos : 0 < n) : gap n ≠ 0 := by
  unfold gap waves
  omega

theorem early_switch : gap 48 = -5 ∧ gap 49 = 34 ∧ five 48 ∧ ¬ five 49 := by
  unfold gap five waves
  omega

theorem last_rejection : gap 345 = 4 ∧ gap 346 = -7 ∧ ¬ five 345 := by
  unfold gap five waves
  omega

theorem threshold (k : Nat) : (∀ n, k ≤ n → five n) ↔ 346 ≤ k := by
  constructor
  · intro h
    apply Classical.byContradiction
    intro hbad
    exact last_rejection.2.2 (h 345 (by omega))
  · intro hk n hn
    have h₁ : 5 * waves n ≤ waves (5*n) + 4 := by unfold waves; omega
    have h₂ : 37 ≤ waves (5*n) := by unfold waves; omega
    unfold five
    by_cases h : waves n ≤ 8 <;> omega

-- Revised 1214 rule: require an extra period's drift before selecting reuse.
def rematch (n : Nat) : Prop := 48 ≤ n ∧ gap n ≤ -5

theorem shifted (n : Nat) (hn : 48 ≤ n) : rematch (n+48) ↔ five n := by
  unfold rematch
  rw [drift, decides]
  omega

theorem first_tie : rematch 48 ∧ gap 48 = -5 ∧ ¬ rematch 49 := by
  unfold rematch gap waves
  omega

theorem rematch_threshold (k : Nat) :
    (∀ n, k ≤ n → rematch n) ↔ 394 ≤ k := by
  constructor
  · intro h
    apply Classical.byContradiction
    intro bad
    exact last_rejection.2.2 ((shifted 345 (by decide)).mp (h 393 (by omega)))
  · intro hk n hn
    have he : n - 48 + 48 = n := by omega
    have ok := (threshold 346).mpr (by decide) (n-48) (by omega)
    have step := (shifted (n-48) (by omega)).mpr ok
    rw [he] at step
    exact step

end WaveLaw
