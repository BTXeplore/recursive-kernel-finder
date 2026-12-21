import Ninth
import Ratio
import Powers

open LocalBlocks (Integral pert)
namespace RKFLimit
open Concrete

theorem sameBinom (k j : Nat) : binom k j = Powers.binom k j := by
  induction k generalizing j with
  | zero => cases j <;> rfl
  | succ k ih =>
    cases j with
    | zero => rfl
    | succ j =>
      change binom k (j+1) + binom k j = _
      rw [ih, ih, Powers.binom, Nat.add_comm]

theorem ball_eq (k j : Nat) : ways true k (j+1) = ways true k j + binom k (j+1) := by
  induction k generalizing j with
  | zero => cases j <;> rfl
  | succ k ih =>
    cases j with
    | zero =>
      have a := ih 0
      simp only [ways, binom] at a ⊢
      omega
    | succ j =>
      change ways true k (j+1+1) + ways true k (j+1) =
        ways true k (j+1) + ways true k j + (binom k (j+1+1) + binom k (j+1))
      have a := ih j
      have b := ih (j+1)
      omega

theorem sameLayers (k d : Nat) :
    ways true k d = Powers.layers k (fun _ => 1) (d+1) := by
  induction d with
  | zero => simp [Powers.layers,Powers.binom,ways]
  | succ d ih => rw [ball_eq, ih, sameBinom]; simp only [Powers.layers, Nat.one_mul]

theorem cost_pair {k n r : Nat} (hk : 2 ≤ k)
    (h : binom k 11 ≤ binom k 2 * (4*(r-n))) :
    binom (k-2) 9 ≤ 220*(r-n) ∧
    (k-10)^9 ≤ (220*362880)*(r-n) := by
  have e : k = (k-2)+2 := by omega
  rw [e] at h
  exact ⟨ninth_ratio h, by simpa only [Nat.sub_sub] using ninth_polynomial h⟩

/-- Restriction certificate for a consumer of arbitrary input and output types.
The bound uses the actual number of original products, not the length of a
possibly cheaper decomposition after restriction. -/
theorem consumer_ninth {V A B C : Type} [DecidableEq V] (vs : List V)
    (hd : vs.Nodup) (hk : 2 ≤ vs.length) (l : List (Restrict.Term A B C))
    (U : Small vs → Form A) (W : Small vs → Form B)
    (d : Form C) (w : V → Form C)
    (F : Integral (Small vs)) (G : V → Integral (Small vs))
    (hD : Restrict.slice U W d (Restrict.tensor l) = pert (domain vs hd).D F)
    (hM : ∀ a, Restrict.slice U W (w a) (Restrict.tensor l) =
      pert ((domain vs hd).M a) (G a)) :
    Powers.base vs.length ≤ l.length ∧
    binom (vs.length-2) 9 ≤ 220*(l.length - Powers.base vs.length) ∧
    (vs.length-10)^9 ≤ (220*362880)*(l.length - Powers.base vs.length) := by
  obtain ⟨r,e,h0,h1⟩ := Restrict.simultaneous U W d w l rfl
  obtain ⟨hn,h⟩ := ninth_count vs hd F G r (h0.trans hD) (fun a => (h1 a).trans (hM a))
  have b : ways true vs.length 10 = Powers.base vs.length := sameLayers _ _
  rw [e,b] at hn h
  exact ⟨hn,cost_pair hk h⟩

theorem upper_count (k r : Nat) (hk : 0 < k) (construction : r ≤ Powers.word k) :
    r - Powers.base k ≤ binom k 9 + 274 * k^8 := by
  have h := Powers.upper_of_construction k r hk construction
  rw [sameBinom]
  omega

#print axioms consumer_ninth
#print axioms upper_count
end RKFLimit
