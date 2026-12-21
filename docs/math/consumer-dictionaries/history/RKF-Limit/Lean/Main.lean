import XorLower
import Guard

namespace RKFLimit

abbrev Bits (k : Nat) := Fin k → Bool

def xorTarget {k : Nat} (x y z : Bits k) : Int :=
  3 ^ ((List.finRange k).countP fun i => x i ^^ y i ^^ z i)

theorem prod_bits {V : Type} (vs : List V) (p : V → Bool) :
    (vs.map fun a => if p a then (3:Int) else 1).prod = 3 ^ (vs.countP p) := by
  induction vs with
  | nil => rfl
  | cons a vs ih =>
    rw [List.map_cons,List.prod_cons,List.countP_cons,ih]
    cases hp : p a <;> simp [Int.pow_succ,Int.mul_comm]

def toBits {k : Nat} (x : List (Fin k)) : Bits k := fun i => decide (i ∈ x)

theorem raw_eq {k : Nat} (x y z : List (Fin k)) :
    raw (List.finRange k) x y z = xorTarget (toBits x) (toBits y) (toBits z) :=
  prod_bits _ (fun a => toBits x a ^^ toBits y a ^^ toBits z a)

def pull {k : Nat} (t : IntegerTerm (Bits k)) : IntegerTerm (List (Fin k)) :=
  ⟨t.u ∘ toBits,t.v ∘ toBits,t.w ∘ toBits⟩

theorem pull_eq {k : Nat} (l : List (IntegerTerm (Bits k))) (x y z : List (Fin k)) :
    integerTensor (l.map pull) x y z = integerTensor l (toBits x) (toBits y) (toBits z) := by
  simp [integerTensor,pull,Function.comp_def]

/-- Degree-nine obstruction for the original bit tensor. The only algorithmic
assumption is coefficientwise equality modulo the widened word modulus.
The guard width d is arbitrary, including zero. -/
theorem ninth {k : Nat} (hk : 2 ≤ k) (d : Nat)
    (l : List (IntegerTerm (Bits k)))
    (h : ∀ x y z, ((2:Int)^(32+d)) ∣ (integerTensor l x y z - 2^d * xorTarget x y z)) :
    Powers.base k ≤ l.length ∧
    binom (k-2) 9 ≤ 220*(l.length - Powers.base k) ∧
    (k-10)^9 ≤ (220*362880)*(l.length - Powers.base k) := by
  have ha (x y z : List (Fin k)) :
      ((2:Int)^(32+d)) ∣ (integerTensor (l.map pull) x y z - 2^d * raw (List.finRange k) x y z) := by
    rw [pull_eq,raw_eq]
    exact h _ _ _
  obtain ⟨r,hr,E,he⟩ := normalize d (raw (List.finRange k)) (l.map pull) ha
  have H := xor_lower (List.finRange k) (List.nodup_finRange k) List.mem_finRange
    (by rw [List.length_finRange]; exact hk) r E he
  rw [hr,List.length_map,List.length_finRange] at H
  exact H

#print axioms ninth
end RKFLimit
