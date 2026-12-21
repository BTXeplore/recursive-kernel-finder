import Std

/-!
Combinatorial part of the upper bound in series.md and word.md.
The coefficient construction is a premise, not a theorem of this file.
For each m-subset the series algorithm uses one product per pair
(p,q) of nonnegative indices with p+q ≤ 10-m.  The word algorithm
replaces the three products on each 9-subset by two and adds a single
correction exactly when the number of 9-subsets is odd.
-/

namespace RKFLimit.Powers

/-- Pascal recurrence, including zero outside the triangle. -/
def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _+1 => 0
  | k+1, j+1 => binom k j + binom k (j+1)

theorem binom_one (k : Nat) : binom k 1 = k := by
  induction k with
  | zero => rfl
  | succ k ih => rw [binom, binom, ih, Nat.add_comm]

theorem binom_le_pow (k j : Nat) : binom k j ≤ k ^ j := by
  induction k generalizing j with
  | zero =>
    cases j with
    | zero => exact Nat.le_refl 1
    | succ j => exact Nat.zero_le _
  | succ k ih =>
    cases j with
    | zero => exact Nat.le_refl 1
    | succ j =>
      rw [binom]
      calc
        _ ≤ k^j + k^(j+1) := Nat.add_le_add (ih j) (ih (j+1))
        _ = k^j * (k+1) := by rw [Nat.pow_succ, Nat.mul_succ, Nat.add_comm]
        _ ≤ (k+1)^j * (k+1) :=
          Nat.mul_le_mul_right _ (Nat.pow_le_pow_left (Nat.le_succ k) j)
        _ = (k+1)^(j+1) := (Nat.pow_succ _ _).symm

/-- The new diagonal p+q=d contributes d+1 pairs. -/
def pairs : Nat → Nat
  | 0 => 1
  | d+1 => pairs d + (d+2)

theorem pairs_count (d : Nat) : pairs d = binom (d+2) 2 := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [pairs, ih]
    change binom (d+2) 2 + (d+2) = binom (d+2) 1 + binom (d+2) 2
    rw [binom_one, Nat.add_comm]

/-- Sum over subset sizes strictly below the final argument. -/
def layers (k : Nat) (weight : Nat → Nat) : Nat → Nat
  | 0 => 0
  | j+1 => layers k weight j + weight j * binom k j

def base (k : Nat) := layers k (fun _ => 1) 11
def series (k : Nat) := layers k (fun j => pairs (10-j)) 11
def word (k : Nat) := series k - binom k 9 + binom k 9 % 2
def overhead (k : Nat) := layers k (fun j => pairs (10-j) - 1) 9

theorem series_exact (k : Nat) :
    series k = base k + 2 * binom k 9 + overhead k := by
  simp only [series, base, overhead, layers, Nat.reduceSub, pairs, Nat.reduceAdd]
  omega

theorem word_exact (k : Nat) :
    word k = base k + binom k 9 + overhead k + binom k 9 % 2 := by
  rw [word, series_exact]
  omega

theorem overhead_bound (k : Nat) (hk : 0 < k) :
    overhead k ≤ 273 * k^8 := by
  have b (j : Nat) (hj : j ≤ 8) : binom k j ≤ k^8 :=
    Nat.le_trans (binom_le_pow k j) (Nat.pow_le_pow_right hk hj)
  have b0 := b 0 (by decide)
  have b1 := b 1 (by decide)
  have b2 := b 2 (by decide)
  have b3 := b 3 (by decide)
  have b4 := b 4 (by decide)
  have b5 := b 5 (by decide)
  have b6 := b 6 (by decide)
  have b7 := b 7 (by decide)
  have b8 := b 8 (by decide)
  simp only [overhead, layers, Nat.reduceSub, pairs, Nat.reduceAdd]
  omega

theorem series_bound (k : Nat) (hk : 0 < k) :
    series k ≤ base k + 2 * binom k 9 + 273 * k^8 := by
  rw [series_exact]
  exact Nat.add_le_add_left (overhead_bound k hk) _

theorem word_bound (k : Nat) (hk : 0 < k) :
    base k + binom k 9 ≤ word k ∧
    word k ≤ base k + binom k 9 + 274 * k^8 := by
  have h := overhead_bound k hk
  have hp : 1 ≤ k^8 := Nat.one_le_pow 8 k hk
  rw [word_exact]
  omega

/-- If the stated product construction exists, its count gives this bound. -/
theorem upper_of_construction (k r : Nat) (hk : 0 < k) (construction : r ≤ word k) :
    r ≤ base k + binom k 9 + 274 * k^8 :=
  Nat.le_trans construction (word_bound k hk).2

end RKFLimit.Powers
