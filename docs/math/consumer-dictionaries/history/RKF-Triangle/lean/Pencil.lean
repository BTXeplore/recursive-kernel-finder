import Generic
import TwoPoint

/-!
A rank bound for two rational pencils sharing a left factor.
There are no invertibility assumptions on individual slices.
-/
namespace RKFLimit.Pencil

variable {I P J U L : Type} {m d τ : Nat}

/-- X diag(f(w)) Y minus X diag(g(w)) Z. The right factors Y,Z are
already in row form, i.e. they correspond to transposed column factors. -/
def diff (ps : List P) (X : Mat I P) (Y Z : Mat P J)
    (f g : U → P → Rat) (w : U) : Mat I J :=
  fun i j => prod ps X (fun p k => f w p * Y p k) i j -
             prod ps X (fun p k => g w p * Z p k) i j

theorem diff_factor (ps : List P) (X : Mat I P) (Y Z : Mat P J)
    (f g : U → P → Rat) (w : U) :
    diff ps X Y Z f g w =
      prod ps X (fun p j => f w p * Y p j - g w p * Z p j) := by
  funext i j
  unfold diff prod
  induction ps with
  | nil => simp [r0]
  | cons p ps ih =>
    simp only [List.map_cons,List.sum_cons]
    grind

/-- The parameters can be any nonempty family closed under u + t w,
provided f,g respect these operations. The output includes every parameter. -/
theorem pencil_bound (ps : List P) (hd : ps.Nodup) (hc : ∀ p, p ∈ ps)
    (hr : ps.length = m + τ) (X : Mat I P) (Y Z : Mat P J)
    (hX : ∀ k, Cost k X → m ≤ k)
    (base : U) (mix : U → Rat → U → U) (f g : U → P → Rat)
    (hf : ∀ u t w p, f (mix u t w) p = f u p + t * f w p)
    (hg : ∀ u t w p, g (mix u t w) p = g u p + t * g w p)
    (h : ∀ w, Cost d (diff ps X Y Z f g w)) :
    Cost (2 * (d + τ)) (fun (wi : U × I) j => diff ps X Y Z f g wi.1 wi.2 j) := by
  let E := fun w p j => f w p * Y p j - g w p * Z p j
  have he (w) : Cost d (prod ps X (E w)) := by
    rw [← diff_factor]
    exact h w
  obtain ⟨u,v,a,b,hab⟩ := generic_pair ps hc base mix f g hf hg
  have expand (w p j) : E w p j = a w p * E u p j + b w p * E v p j := by
    obtain ⟨ef,eg⟩ := hab w p
    unfold E
    rw [ef,eg]
    grind
  apply Cost.eqOf (two_point ps hd hc hr X E hX u v (he u) (he v) a b expand)
  funext wi j
  exact congrFun (congrFun (diff_factor ps X Y Z f g wi.1) wi.2) j

/-- Any specified subfamily, for instance the original generators. -/
theorem generators (ps : List P) (hd : ps.Nodup) (hc : ∀ p, p ∈ ps)
    (hr : ps.length = m + τ) (X : Mat I P) (Y Z : Mat P J)
    (hX : ∀ k, Cost k X → m ≤ k)
    (base : U) (mix : U → Rat → U → U) (f g : U → P → Rat)
    (hf : ∀ u t w p, f (mix u t w) p = f u p + t * f w p)
    (hg : ∀ u t w p, g (mix u t w) p = g u p + t * g w p)
    (h : ∀ w, Cost d (diff ps X Y Z f g w)) (pick : L → U) :
    Cost (2 * (d + τ))
      (fun (li : L × I) j => diff ps X Y Z f g (pick li.1) li.2 j) :=
  submatrix (pencil_bound ps hd hc hr X Y Z hX base mix f g hf hg h)
    (fun (li : L × I) => (pick li.1,li.2)) id

#print axioms diff_factor
#print axioms pencil_bound
#print axioms generators
end RKFLimit.Pencil
