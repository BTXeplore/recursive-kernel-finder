import UpperCore
import Main

/-!
An integral one-coordinate construction for the upper bound.
The small signed representative of -2/9 has 9c + 2 = -4 · 2^32.
-/
namespace RKFLimit.High

variable {k : Nat}

def p (i : Fin k) : Vec (Bits k) := fun x => if x i then 3 else 1
def u (i : Fin k) : Vec (Bits k) := fun x => if x i then -3 else 1
def v (i : Fin k) : Vec (Bits k) := fun x => if x i then 1 else 0

def c : Int := -1908874354

theorem c_exact : 9 * c + 2 = -4 * (2 : Int)^32 := by decide

def P (i : Fin k) : Cube (Bits k) := pure3 (p i) (p i) (p i)

def R (i : Fin k) : Cube (Bits k) := pure3 (fun x => c * u i x) (u i) (u i)

def E (i : Fin k) : Cube (Bits k) :=
  tan3 (p i) (p i) (p i)
    (fun x => -c * (p i x - 6 * v i x))
    (fun x => 6 * c * v i x)
    (fun x => 6 * c * v i x)

def A (i : Fin k) : Cube (Bits k) := plus (R i) (E i)

/-- Checking the eight bit triples also covers the zero and singleton weights. -/
theorem A8 (i : Fin k) (x y z : Bits k) : (8:Int) ∣ A i x y z := by
  simp only [A,R,E,tan3,plus,pure3,p,u,v]
  cases x i <;> cases y i <;> cases z i <;> decide

theorem bit_congr (i : Fin k) (x y z : Bits k) :
    ((2:Int)^32) ∣ (plus (P i) (A i) x y z - if x i ^^ y i ^^ z i then 3 else 1) := by
  simp only [P,A,R,E,tan3,plus,pure3,p,u,v]
  cases x i <;> cases y i <;> cases z i <;> decide

private theorem prod_congr {V : Type} (l : List V) (f g : V → Int) (m : Int)
    (h : ∀ i, m ∣ (f i - g i)) :
    m ∣ ((l.map f).prod - (l.map g).prod) := by
  induction l with
  | nil => simp
  | cons i l ih =>
    obtain ⟨a,ha⟩ := h i
    obtain ⟨b,hb⟩ := ih
    simp only [List.map_cons,List.prod_cons]
    refine ⟨a * (l.map f).prod + g i * b, ?_⟩
    grind

theorem full_congr (x y z : Bits k) :
    ((2:Int)^32) ∣ (((List.finRange k).map fun i => plus (P i) (A i) x y z).prod -
      xorTarget x y z) := by
  unfold xorTarget
  rw [← prod_bits]
  exact prod_congr _ _ _ _ (fun i => bit_congr i x y z)

theorem A_cost (i : Fin k) : Budget 4 (A i) :=
  (Budget.pure (fun x => c * u i x) (u i) (u i)).add
    (Budget.tangent (p i) (p i) (p i)
      (fun x => -c * (p i x - 6 * v i x))
      (fun x => 6 * c * v i x)
      (fun x => 6 * c * v i x))

#print axioms A8
#print axioms full_congr
#print axioms A_cost
end RKFLimit.High
