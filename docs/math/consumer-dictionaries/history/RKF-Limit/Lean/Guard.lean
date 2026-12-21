import Simultaneous

/-!
Exact widening followed by one common shift. Multiplying the output
coefficients by the same rational scalar preserves the number of terms.
The error tensor is the entrywise integer quotient by the widened modulus.
-/
namespace RKFLimit

structure IntegerTerm (A : Type) where
  u : A → Int
  v : A → Int
  w : A → Int

def integerTensor {A : Type} (l : List (IntegerTerm A)) (x y z : A) : Int :=
  (l.map fun p => p.w z * p.v y * p.u x).sum

def IntegerTerm.scaleOutput {A : Type} (c : Rat) (p : IntegerTerm A) : Restrict.Term A A A :=
  ⟨fun x => ↑(p.u x), fun y => ↑(p.v y), fun z => c * ↑(p.w z)⟩

theorem scale_tensor {A : Type} (c : Rat) (l : List (IntegerTerm A)) (x y z : A) :
    Restrict.tensor (l.map (IntegerTerm.scaleOutput c)) x y z =
      c * (integerTensor l x y z : Rat) := by
  induction l with
  | nil =>
    change (0:Rat) = c * ((0:Int):Rat)
    grind
  | cons p l ih =>
    change c * ↑(p.w z) * ↑(p.v y) * ↑(p.u x) +
      Restrict.tensor (l.map (IntegerTerm.scaleOutput c)) x y z =
      c * ((p.w z * p.v y * p.u x + integerTensor l x y z : Int) : Rat)
    rw [ih, Rat.intCast_add, Rat.intCast_mul, Rat.intCast_mul]
    grind

theorem normalize {A : Type} (d : Nat) (T : A → A → A → Int) (l : List (IntegerTerm A))
    (h : ∀ x y z, ((2:Int)^(32+d)) ∣ (integerTensor l x y z - 2^d * T x y z)) :
    ∃ r : List (Restrict.Term A A A), r.length = l.length ∧
      ∃ E : A → A → A → Int, ∀ x y z,
        Restrict.tensor r x y z = (T x y z : Rat) + LocalBlocks.lam * (E x y z : Rat) := by
  let c : Rat := 1 / (2^d)
  let E := fun x y z => (integerTensor l x y z - 2^d * T x y z) / (2^(32+d))
  refine ⟨l.map (IntegerTerm.scaleOutput c), List.length_map _, E, ?_⟩
  intro x y z
  have hp : 0 < (2:Rat)^d := Rat.pow_pos (by grind)
  have hc : c * 2^d = 1 := Rat.div_mul_cancel (by grind)
  have eq : (2:Int)^(32+d) * E x y z = integerTensor l x y z - 2^d * T x y z :=
    Int.mul_ediv_cancel' (h x y z)
  rw [Int.pow_add] at eq
  have cast := congrArg (fun a : Int => (a : Rat)) eq
  simp only [Rat.intCast_sub, Rat.intCast_mul, Rat.intCast_pow, Rat.intCast_ofNat] at cast
  rw [scale_tensor]
  unfold LocalBlocks.lam
  grind

#print axioms normalize
end RKFLimit
