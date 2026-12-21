import DegreeNine

/-! The direct two-product formula and the exact gap at the eleventh power. -/
namespace RKFLimit
open High

variable {k : Nat}

private def signBit (i : Fin k) : Vec (Bits k) := fun x => if x i then -1 else 1

private def xorBit (i : Fin k) : Cube (Bits k) :=
  fun x y z => if x i ^^ y i ^^ z i then 3 else 1

private theorem xor_bit_cost (i : Fin k) : Budget 2 (xorBit i) := by
  have h := (Budget.pure (fun _ : Bits k => 2) (fun _ => 1) (fun _ => 1)).add
    (Budget.pure (fun x => -signBit i x) (signBit i) (signBit i))
  apply h.eqOf
  funext x y z
  simp only [xorBit,signBit,plus,pure3]
  cases x i <;> cases y i <;> cases z i <;> decide

private def xorProduct (l : List (Fin k)) : Cube (Bits k) :=
  fun x y z => (l.map fun i => xorBit i x y z).prod

private theorem xor_product_cost (l : List (Fin k)) :
    Budget (2^l.length) (xorProduct l) := by
  induction l with
  | nil =>
    exact (Budget.pure (fun _ => 1) (fun _ => 1) (fun _ => 1)).eqOf
      (by funext x y z; simp [xorProduct,pure3])
  | cons i l ih =>
    rw [List.length_cons,Nat.pow_succ,Nat.mul_comm]
    exact (xor_bit_cost i).mul ih

/-- No reduction modulo a word and no guard bits are needed. -/
theorem walsh_upper (k : Nat) : Budget (2^k) (@xorTarget k) := by
  have h := xor_product_cost (List.finRange k)
  rw [List.length_finRange] at h
  apply h.eqOf
  funext x y z
  exact (prod_bits (List.finRange k) (fun i => x i ^^ y i ^^ z i)).symm

set_option maxHeartbeats 800000 in
theorem base_eleven : Powers.base 11 = 2047 := by decide +kernel

def singleFeasible (k : Nat) (allow : Nat → Prop) (n : Nat) :=
  ∃ d : Nat, allow d ∧ ∃ l : List (IntegerTerm (Bits k)), l.length = n ∧
    ∀ x y, ((2:Int)^(32+d)) ∣ (integerTensor l x y (fun _ => false) -
      2^d * xorTarget x y (fun _ => false))

theorem single_eleven (allow : Nat → Prop) (h0 : allow 0) :
    singleFeasible 11 allow 2047 ∧ ∀ t, singleFeasible 11 allow t → 2047 ≤ t := by
  have b := baseline 11
  rw [base_eleven] at b
  obtain ⟨⟨l,hl,he⟩,lower⟩ := b
  refine ⟨⟨0,h0,l,hl,by simpa using he⟩,?_⟩
  rintro t ⟨d,_,r,rfl,hr⟩
  exact lower d r hr

theorem joint_eleven (allow : Nat → Prop) (h0 : allow 0) :
    feasible 11 allow 2048 ∧ ∀ t, feasible 11 allow t → 2048 ≤ t := by
  have lower (t : Nat) (ht : feasible 11 allow t) : 2048 ≤ t := by
    obtain ⟨d,_,r,rfl,hr⟩ := ht
    have h := (ninth (k:=11) (by decide) d r hr).2.1
    rw [base_eleven, show binom (11-2) 9 = 1 by decide +kernel] at h
    omega
  obtain ⟨l,hl,he⟩ := walsh_upper 11
  have hf : feasible 11 allow l.length := by
    refine ⟨0,h0,l,rfl,?_⟩
    simp [he]
  have eq : l.length = 2048 := Nat.le_antisymm hl (lower _ hf)
  exact ⟨eq ▸ hf,lower⟩

#print axioms walsh_upper
#print axioms base_eleven
#print axioms single_eleven
#print axioms joint_eleven
end RKFLimit
