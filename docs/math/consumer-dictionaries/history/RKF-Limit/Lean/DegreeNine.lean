import Both
import SingleLower
import SingleUpper

namespace RKFLimit

/-- The same theorem covers zero guards, a fixed cap, and arbitrary guards. -/
def feasible (k : Nat) (allow : Nat → Prop) (n : Nat) :=
  ∃ d : Nat, allow d ∧ ∃ l : List (IntegerTerm (Bits k)), l.length = n ∧
    ∀ x y z, ((2:Int)^(32+d)) ∣ (integerTensor l x y z - 2^d * xorTarget x y z)

theorem minimum {p : Nat → Prop} (n : Nat) (h : p n) :
    ∃ m, p m ∧ ∀ t, p t → m ≤ t := by
  classical
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases e : ∃ a, a < n ∧ p a
    · obtain ⟨a,ha,hp⟩ := e
      exact ih a ha hp
    · refine ⟨n,h,?_⟩
      intro t ht
      by_cases lt : t < n
      · exact False.elim (e ⟨t,lt,ht⟩)
      · omega

theorem baseline (k : Nat) :
    (∃ l : List (IntegerTerm (Bits k)), l.length = Powers.base k ∧
      ∀ x y, ((2:Int)^32) ∣ (integerTensor l x y (fun _ => false) -
        xorTarget x y (fun _ => false))) ∧
    (∀ (d : Nat) (l : List (IntegerTerm (Bits k))),
      (∀ x y, ((2:Int)^(32+d)) ∣ (integerTensor l x y (fun _ => false) -
        2^d * xorTarget x y (fun _ => false))) → Powers.base k ≤ l.length) := by
  obtain ⟨l,hl,h⟩ := single_upper (k:=k)
  have e := single_lower 0 l (by simpa using h)
  exact ⟨⟨l,Nat.le_antisymm hl e,h⟩,fun d r hr => single_lower d r hr⟩

/-- Finite two-sided bounds for the actual optimum, with explicit constants.
Set allow = (· = 0) for word-only programs and (fun _ => True) for arbitrary
exact uniform shifts. No algorithmic upper-bound premise is needed. -/
theorem degree_nine (k : Nat) (hk : 2 ≤ k) (allow : Nat → Prop) (h0 : allow 0) :
    ∃ r, feasible k allow r ∧ (∀ t, feasible k allow t → r ≤ t) ∧
      Powers.base k ≤ r ∧
      binom (k-2) 9 ≤ 220*(r - Powers.base k) ∧
      (k-10)^9 ≤ (220*362880)*(r - Powers.base k) ∧
      r - Powers.base k ≤ (10*4^9+3*5^9)*k^9 := by
  have ok (w : List (IntegerTerm (Bits k)))
      (hw : ∀ x y z, ((2:Int)^32) ∣ (integerTensor w x y z - xorTarget x y z)) :
      feasible k allow w.length := ⟨0,h0,w,rfl,by simpa using hw⟩
  obtain ⟨w,_,hw⟩ := word_ninth (k:=k) (by omega)
  obtain ⟨r,hr,minr⟩ := minimum _ (ok w hw)
  refine ⟨r,hr,minr,?_⟩
  obtain ⟨d,_,l,he,h⟩ := hr
  subst r
  exact both_ninth hk d l h (fun t ht => minr _ (ok t ht))

#print axioms baseline
#print axioms degree_nine
end RKFLimit
