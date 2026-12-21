import Telescope
import Truncate

namespace RKFLimit
open High

theorem base_ten (k : Nat) : binom k 10 ≤ Powers.base k := by
  change binom k 10 ≤ Powers.layers k (fun _ => 1) (10+1)
  rw [Powers.layers, Nat.one_mul, sameBinom]
  omega

/-- An unconditional word construction, with a deliberately loose degree-nine
coefficient. This does not use the premise of Powers.upper_of_construction. -/
theorem word_ninth {k : Nat} (hk : 0 < k) :
    ∃ l : List (IntegerTerm (Bits k)),
      l.length ≤ Powers.base k + (10*4^9+3*5^9)*k^9 ∧
      ∀ x y z, ((2:Int)^32) ∣ (integerTensor l x y z - xorTarget x y z) := by
  let vs := List.finRange k
  have e : vs.length = k := List.length_finRange
  have m := low_cost P A P_cost A_cost vs 9 (by rw [e]; exact hk)
  have t := layer_cost P R P_cost R_cost vs 10
  have b := (packet_cost vs 9 _ _ (default_packet _)).eqOf (remove_packet vs 9)
  have top := m.add (t.add b)
  have eq : truncation P A vs 10 = plus (truncation P A vs 9)
      (plus (layer P R vs 10) (minus (layer P A vs 10) (layer P R vs 10))) := by
    change plus _ (layer P A vs 10) = _
    funext x y z
    simp only [plus,minus]
    omega
  obtain ⟨l,hl,he⟩ := top.eqOf eq
  refine ⟨l,?_,?_⟩
  · rw [e,Nat.one_pow,Nat.one_mul] at hl
    have bound := Nat.mul_le_mul_left (3*5^9)
      (show binom k 9 ≤ k^9 by rw [sameBinom]; exact Powers.binom_le_pow _ _)
    have lt := base_ten k
    rw [Nat.add_mul]
    omega
  · intro x y z
    rw [he]
    have h := Int.dvd_add (trunc_congr P A A8 vs x y z) (full_congr x y z)
    have cancel (a b c : Int) : a-b+(b-c)=a-c := by omega
    unfold vs at *
    rw [cancel] at h
    exact h

/-- The minimum is stated using a witness algorithm and its minimality.
Any nonnegative guard width is allowed in the comparison. -/
theorem both_ninth {k : Nat} (hk : 2 ≤ k) (d : Nat)
    (l : List (IntegerTerm (Bits k)))
    (h : ∀ x y z, ((2:Int)^(32+d)) ∣ (integerTensor l x y z - 2^d * xorTarget x y z))
    (minimal : ∀ w : List (IntegerTerm (Bits k)),
      (∀ x y z, ((2:Int)^32) ∣ (integerTensor w x y z - xorTarget x y z)) →
        l.length ≤ w.length) :
    Powers.base k ≤ l.length ∧
    binom (k-2) 9 ≤ 220*(l.length - Powers.base k) ∧
    (k-10)^9 ≤ (220*362880)*(l.length - Powers.base k) ∧
    l.length - Powers.base k ≤ (10*4^9+3*5^9)*k^9 := by
  obtain ⟨hn,hl,hc⟩ := ninth hk d l h
  obtain ⟨w,hw,he⟩ := word_ninth (k:=k) (by omega)
  have hm := minimal w he
  exact ⟨hn,hl,hc,by omega⟩

#print axioms word_ninth
#print axioms both_ninth
end RKFLimit
