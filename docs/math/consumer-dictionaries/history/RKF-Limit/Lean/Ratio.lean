import Subsets

/-! Double counting a marked position and the quantitative ninth-order bound. -/
namespace RKFLimit

private theorem pascal_step (n j : Nat) :
    binom (n+1) (j+1) = binom n (j+1) + binom n j := by
  unfold binom
  rw [ways]

private theorem marked_position (n j : Nat) :
    (j+1) * binom (n+1) (j+1) = (n+1) * binom n j := by
  induction n generalizing j with
  | zero => cases j <;> simp [binom, ways]
  | succ n ih =>
    cases j with
    | zero =>
      have a := ih 0
      have b : binom n 0 = 1 := by simp [binom, ways]
      have c : binom (n+1) 0 = 1 := rfl
      rw [b, Nat.mul_one] at a
      rw [pascal_step, c, Nat.mul_one]
      omega
    | succ j =>
      rw [pascal_step, Nat.mul_add, ih (j+1), Nat.succ_mul (j+1), ih j,
          pascal_step n j, Nat.succ_mul (n+1), Nat.mul_add]
      omega

private theorem double_count (k : Nat) :
    110 * binom (k+2) 11 = (k+2) * (k+1) * binom k 9 := by
  calc
    _ = 10 * (11 * binom (k+2) 11) := by omega
    _ = 10 * ((k+2) * binom (k+1) 10) := by rw [marked_position (k+1) 10]
    _ = (k+2) * (10 * binom (k+1) 10) := by ac_rfl
    _ = _ := by rw [marked_position k 9, Nat.mul_assoc]

theorem ninth_ratio {k s : Nat}
    (h : binom (k+2) 11 ≤ binom (k+2) 2 * (4*s)) :
    binom k 9 ≤ 220*s := by
  have pair : 2 * binom (k+2) 2 = (k+2) * (k+1) := by
    have one : binom (k+1) 1 = k+1 := by
      have z : binom k 0 = 1 := by simp [binom, ways]
      simpa [z] using marked_position k 0
    rw [marked_position (k+1) 1, one]
  have pos : 0 < (k+2) * (k+1) := Nat.mul_pos (by omega) (by omega)
  apply Nat.le_of_mul_le_mul_left _ pos
  calc
    _ = 110 * binom (k+2) 11 := (double_count k).symm
    _ ≤ 110 * (binom (k+2) 2 * (4*s)) := Nat.mul_le_mul_left 110 h
    _ = (2 * binom (k+2) 2) * (220*s) := by
      rw [Nat.mul_left_comm 110, Nat.mul_assoc 2, Nat.mul_left_comm 2]
      congr 1
      omega
    _ = _ := by rw [pair]

private def fact : Nat → Nat
  | 0 => 1
  | d+1 => fact d * (d+1)

private theorem falling_bound (n d : Nat) :
    (n - (d-1)) ^ d ≤ fact d * binom n d := by
  induction d generalizing n with
  | zero => simp [fact, binom, ways]
  | succ d ih =>
    cases n with
    | zero => simp
    | succ n =>
      rw [Nat.pow_succ, fact, Nat.mul_assoc, marked_position]
      calc
        _ ≤ (n - (d-1)) ^ d * (n+1) := by
          apply Nat.mul_le_mul _ (by omega)
          cases d with
          | zero => simp
          | succ d => exact Nat.pow_le_pow_left (by omega) _
        _ ≤ (fact d * binom n d) * (n+1) := Nat.mul_le_mul_right _ (ih n)
        _ = _ := by ac_rfl

theorem ninth_polynomial {k s : Nat}
    (h : binom (k+2) 11 ≤ binom (k+2) 2 * (4*s)) :
    (k-8)^9 ≤ (220*362880)*s := by
  have f : fact 9 = 362880 := by decide
  have b := falling_bound k 9
  rw [f] at b
  calc
    _ ≤ 362880 * binom k 9 := b
    _ ≤ 362880 * (220*s) := Nat.mul_le_mul_left _ (ninth_ratio h)
    _ = _ := by ac_rfl

end RKFLimit
