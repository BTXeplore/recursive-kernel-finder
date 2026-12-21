import Sylvester

/-!
A uniform bound for a vertical concatenation. The two parameter values
can be shared by every row, but the expansion coefficients may depend on
both the row p and the parameter w.
-/
namespace RKFLimit.Pencil
variable {I P J U : Type} {m d τ : Nat}

/-- Vertical concatenation of the family X E(w). -/
def stack (ps : List P) (X : Mat I P) (E : U → Mat P J) : Mat (U × I) J :=
  fun wi j => prod ps X (E wi.1) wi.2 j

theorem two_point (ps : List P) (hd : ps.Nodup) (hc : ∀ p, p ∈ ps)
    (hr : ps.length = m + τ) (X : Mat I P) (E : U → Mat P J)
    (hX : ∀ k, Cost k X → m ≤ k)
    (u v : U) (hu : Cost d (prod ps X (E u))) (hv : Cost d (prod ps X (E v)))
    (a b : U → P → Rat)
    (expand : ∀ w p j, E w p j = a w p * E u p j + b w p * E v p j) :
    Cost (2 * (d + τ)) (stack ps X E) := by
  have eu := sylvester ps hd hc hr X (E u) hX hu
  have ev := sylvester ps hd hc hr X (E v) hX hv
  let weights := fun (c : U → P → Rat) (wi : U × I) p => X wi.2 p * c wi.1 p
  rw [Nat.two_mul]
  apply Cost.eqOf ((eu.mulRows (weights a) ps).add (ev.mulRows (weights b) ps))
  funext wi j
  unfold stack prod weights
  clear hd hc hr hX hu hv eu ev
  induction ps with
  | nil => simp [Rat.zero_add]
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [expand wi.1 p j, ih]
    grind

#print axioms two_point
end RKFLimit.Pencil
