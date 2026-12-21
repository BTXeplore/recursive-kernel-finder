import Layers

/-! Exact divisibility of the error after truncating the product expansion. -/
namespace RKFLimit.High

variable {X V : Type}

private theorem trunc_empty (P A : V → Cube X) (j : Nat) (x y z : X) :
    truncation P A [] j x y z = 1 := by
  induction j with
  | zero => rfl
  | succ j ih =>
    change truncation P A [] j x y z + 0 = 1
    rw [ih,Int.add_zero]

private theorem trunc_step (P A : V → Cube X) (i : V) (l : List V)
    (j : Nat) (x y z : X) :
    truncation P A (i::l) (j+1) x y z =
      P i x y z * truncation P A l (j+1) x y z +
      A i x y z * truncation P A l j x y z := by
  induction j with
  | zero =>
    simp only [truncation,layer,plus,mul]
    grind
  | succ j ih =>
    change truncation P A (i::l) (j+1) x y z +
        (P i x y z * layer P A l (j+2) x y z + A i x y z * layer P A l (j+1) x y z) =
      P i x y z * (truncation P A l (j+1) x y z + layer P A l (j+2) x y z) +
      A i x y z * (truncation P A l j x y z + layer P A l (j+1) x y z)
    rw [ih]
    grind

/-- Each omitted monomial contains at least j+1 factors divisible by 8. -/
theorem trunc_pow (P A : V → Cube X) (ha : ∀ i x y z, (8 : Int) ∣ A i x y z)
    (l : List V) (j : Nat) (x y z : X) :
    (8 : Int)^(j+1) ∣ (truncation P A l j x y z -
      (l.map fun i => plus (P i) (A i) x y z).prod) := by
  induction l generalizing j with
  | nil => simp [trunc_empty]
  | cons i l ih =>
    let t := (l.map fun a => plus (P a) (A a) x y z).prod
    rw [List.map_cons, List.prod_cons]
    cases j with
    | zero =>
      change (8 : Int)^1 ∣ (P i x y z * truncation P A l 0 x y z -
        (P i x y z + A i x y z) * t)
      rw [show P i x y z * truncation P A l 0 x y z - (P i x y z + A i x y z) * t =
        P i x y z * (truncation P A l 0 x y z - t) - A i x y z * t by grind]
      exact Int.dvd_sub (Int.dvd_mul_of_dvd_right (ih 0))
        (Int.dvd_mul_of_dvd_left (ha i x y z))
    | succ j =>
      rw [trunc_step]
      change (8 : Int)^(j+2) ∣ (P i x y z * truncation P A l (j+1) x y z +
        A i x y z * truncation P A l j x y z - (P i x y z + A i x y z) * t)
      rw [show P i x y z * truncation P A l (j+1) x y z +
          A i x y z * truncation P A l j x y z - (P i x y z + A i x y z) * t =
        P i x y z * (truncation P A l (j+1) x y z - t) +
          (truncation P A l j x y z - t) * A i x y z by grind]
      apply Int.dvd_add (Int.dvd_mul_of_dvd_right (ih (j+1)))
      rw [Int.pow_succ]
      exact Int.mul_dvd_mul (ih j) (ha i x y z)

theorem trunc_congr (P A : V → Cube X) (ha : ∀ i x y z, (8 : Int) ∣ A i x y z)
    (l : List V) (x y z : X) :
    ((2 : Int)^32) ∣ (truncation P A l 10 x y z -
      (l.map fun i => plus (P i) (A i) x y z).prod) := by
  exact Int.dvd_trans (show (2 : Int)^32 ∣ (8 : Int)^11 from ⟨2, by decide⟩)
    (trunc_pow P A ha l 10 x y z)

end RKFLimit.High
