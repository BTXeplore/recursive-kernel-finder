import Std

/-!
Local algebra and arithmetic in split.md, ceiling.md and rigidity/.
Linear rank estimates, the tensor construction, and analytic limits are
paper arguments. No assumptions here about RKF having a half-width algorithm.
-/
namespace RKF.Geometry

/- Given independent selected columns on each diagonal block, off-diagonal
   entries on one side do not spoil independence.  Work directly with the
   maps on coefficient tuples, restricted to the selected columns. -/
theorem triangular {X Y A B : Type} (low : X → A) (high : X → Y → B)
    (hl : ∀ x x', low x = low x' → x = x')
    (hh : ∀ x y y', high x y = high x y' → y = y')
    (x x' : X) (y y' : Y)
    (e : (low x, high x y) = (low x', high x' y')) :
    (x, y) = (x', y') := by
  have hx := hl _ _ (congrArg Prod.fst e)
  subst x'
  have hy := hh x _ _ (congrArg Prod.snd e)
  subst y'
  rfl

/- Each exterior output can use a different selected block.
   There need not be a common set of independent columns. -/
theorem separateOutputs {J : Type} {X Y : J → Type}
    (f : (j : J) → X j → Y j)
    (inj : ∀ j x x', f j x = f j x' → x = x')
    (a b : (j : J) → X j)
    (eq : (fun j => f j (a j)) = (fun j => f j (b j))) : a = b := by
  funext j
  exact inj j _ _ (congrFun eq j)

/- At saturation, a difference known to live in two transverse image
   spaces vanishes.  No basis of either space is needed. -/
theorem uniqueProduct {V : Type} (left right : V → Prop)
    (sub : V → V → V) (zero : V)
    (cancel : ∀ x y, sub x y = zero → x = y)
    (transverse : ∀ v, left v → right v → v = zero)
    (xy xy' yx yx' : V) (swap : sub xy xy' = sub yx yx')
    (l : left (sub xy xy')) (r : right (sub yx yx')) : xy = xy' := by
  apply cancel
  apply transverse _ l
  rw [swap]
  exact r

/- The finite compression bounds after the subspace estimates. -/
theorem compressionLower (s r₂ μ leftCost rightCost : Nat)
    (l : leftCost + 2*r₂ ≤ 4*s) (r : rightCost + 2*r₂ ≤ 4*s)
    (m : μ ≤ leftCost + rightCost) : 4*r₂ + μ ≤ 8*s := by omega

theorem compressionCeiling (s₀ r₂ μ f e : Nat)
    (loss : f + r₂ = 2*s₀ + 2*e)
    (domain image : Nat)
    (d : domain ≤ 2*f+e) (h : image ≤ 2*f+e)
    (c : μ ≤ domain + image) :
    4*r₂ + μ ≤ 8*s₀ + 10*e := by omega

/- Cleared denominators for eta=37/500 and c=299/25. -/
theorem room : 2 * 463^9 > (500 : Nat)^9 := by decide
theorem capacity : 63 * 299^2 > (90 : Nat) * 100 * 25^2 := by decide

-- D is 5! times 12500^5. N/D is the order-five Taylor polynomial
-- at (37*299)/(500*25). The analytic lower bound is proved in the text.
def D : Nat := 120 * 12500^5
def N : Nat :=
  let a := 37 * 299
  let b := 500 * 25
  120*b^5 + 120*a*b^4 + 60*a^2*b^3 + 20*a^3*b^2 + 5*a^4*b + a^5

-- 225/299 + (1 - D/N)/2 > 104609/100000.
theorem strictBound :
    (450*N + 299*N)*100000 > 299*D*100000 + 104609*598*N := by decide

/- Single-center specialization of threshold.md. -/
theorem starRoom : 2 * 937^9 > (1000 : Nat)^9 := by decide
theorem starCapacity : 685 * 11 * 12 > (90 : Nat) * 1000 := by decide
theorem starGap :
    (5 * 1000^11 - 2 * 937^11) * 100000 >
      (4 : Nat) * 100559 * 1000^11 := by decide

-- Telescoping expansion used when adding a new space of labels.
-- The three equations are the corresponding multilinearity instances.
theorem extensionSum (abc gac ggc ggg first second third : Int)
    (x : abc = first + gac) (y : gac = second + ggc)
    (z : ggc = third + ggg) :
    abc - ggg = first + second + third := by omega

end RKF.Geometry
