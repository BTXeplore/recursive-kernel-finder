import Truncate
import UpperBits

/-! A pure-word certificate for the all-zero output alone. -/
namespace RKFLimit
open High

variable {k : Nat}

private def singleP (i : Fin k) : Cube (Bits k) :=
  pure3 (p i) (p i) (fun _ => 1)

private def singleA (i : Fin k) : Cube (Bits k) :=
  pure3 (fun x => -8 * v i x) (v i) (fun _ => 1)

private theorem single8 (i : Fin k) (x y z : Bits k) :
    (8 : Int) ∣ singleA i x y z := by
  simp only [singleA,pure3,v]
  cases x i <;> cases y i <;> decide

private theorem single_bit (i : Fin k) (x y : Bits k) :
    plus (singleP i) (singleA i) x y (fun _ => false) =
      (if x i ^^ y i ^^ false then (3 : Int) else 1) := by
  simp only [singleP,singleA,plus,pure3,p,v]
  cases x i <;> cases y i <;> decide

private theorem single_cost (l : List (Fin k)) (j : Nat) :
    Budget (ways true l.length j) (truncation singleP singleA l j) := by
  have one (d : Nat) : Budget (binom l.length d) (layer singleP singleA l d) := by
    have h := layer_cost singleP singleA
      (fun i => Budget.pure (p i) (p i) (fun _ => 1))
      (fun i => Budget.pure (fun x => -8 * v i x) (v i) (fun _ => 1)) l d
    simpa using h
  induction j with
  | zero => simpa [truncation,ways,binom] using one 0
  | succ j ih =>
    rw [ball_eq,truncation]
    exact ih.add (one (j+1))

/-- At output zero the bit matrix is (1,3)ᵀ(1,3) minus 8 e₁e₁ᵀ.
Each retained subset therefore needs only one product, without guard bits. -/
theorem single_upper {k : Nat} :
    ∃ l : List (IntegerTerm (Bits k)), l.length ≤ Powers.base k ∧
      ∀ x y, ((2 : Int)^32) ∣
        (integerTensor l x y (fun _ => false) - xorTarget x y (fun _ => false)) := by
  obtain ⟨l,hl,he⟩ := single_cost (List.finRange k) 10
  rw [List.length_finRange,sameLayers] at hl
  refine ⟨l,hl,?_⟩
  intro x y
  rw [he]
  have h := trunc_congr singleP singleA single8 (List.finRange k) x y (fun _ => false)
  simp only [single_bit] at h
  unfold xorTarget
  rw [← prod_bits]
  exact h

#print axioms single_upper
end RKFLimit
