import UpperCore
import Consumer

namespace RKFLimit.High
variable {X V : Type}

def layer (P A : V → Cube X) : List V → Nat → Cube X
  | [], 0 => fun _ _ _ => 1
  | [], _+1 => fun _ _ _ => 0
  | i::l, 0 => mul (P i) (layer P A l 0)
  | i::l, j+1 => plus (mul (P i) (layer P A l (j+1))) (mul (A i) (layer P A l j))

def truncation (P A : V → Cube X) (l : List V) : Nat → Cube X
  | 0 => layer P A l 0
  | d+1 => plus (truncation P A l d) (layer P A l (d+1))

theorem first_layer (P A R : V → Cube X) (l : List V) :
    layer P A l 0 = layer P R l 0 := by
  induction l <;> simp_all [layer]

theorem layer_cost (P A : V → Cube X) {b : Nat}
    (hp : ∀ i, Budget 1 (P i)) (ha : ∀ i, Budget b (A i))
    (l : List V) (j : Nat) :
    Budget (b^j * binom l.length j) (layer P A l j) := by
  induction l generalizing j with
  | nil =>
    cases j with
    | zero =>
      exact (Budget.pure (fun _ => 1) (fun _ => 1) (fun _ => 1)).eqOf
        (by funext; simp [layer,pure3])
    | succ d =>
      rw [List.length_nil,show binom 0 (d+1) = 0 by rfl, Nat.mul_zero]
      exact Budget.zero
  | cons i l ih =>
    cases j with
    | zero =>
      rw [layer]
      have h := (hp i).mul (ih 0)
      rw [Nat.one_mul] at h
      simpa [binom,ways] using h
    | succ d =>
      rw [layer]
      apply (((hp i).mul (ih (d+1))).add ((ha i).mul (ih d))).weaken
      rw [List.length_cons,show binom (l.length+1) (d+1) =
        binom l.length (d+1) + binom l.length d by rfl,Nat.mul_add, Nat.one_mul]
      apply Nat.le_of_eq
      rw [Nat.pow_succ]
      congr 1
      ac_rfl

theorem low_cost (P A : V → Cube X) (hp : ∀ i, Budget 1 (P i)) (ha : ∀ i, Budget 4 (A i))
    (l : List V) (j : Nat) (hk : 0 < l.length) :
    Budget ((j+1) * 4^j * l.length^j) (truncation P A l j) := by
  have h (d : Nat) := (layer_cost P A hp ha l d).weaken
    (Nat.mul_le_mul_left _ (show binom l.length d ≤ l.length^d by
      rw [sameBinom]; exact Powers.binom_le_pow _ _))
  induction j with
  | zero => simpa [truncation] using h 0
  | succ j ih =>
    rw [truncation]
    apply (ih.add (h _)).weaken
    rw [Nat.succ_mul (j+1), Nat.add_mul _ (4^(j+1))]
    apply Nat.add_le_add_right
    apply Nat.mul_le_mul
    · exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) (by omega))
    · exact Nat.pow_le_pow_right hk (by omega)
end RKFLimit.High
