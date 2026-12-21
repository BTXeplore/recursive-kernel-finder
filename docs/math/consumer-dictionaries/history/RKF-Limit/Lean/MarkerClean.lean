import MarkerPatch

/-!
Retained rows have a unit leading coefficient and tails on discarded rows.
No left tail meets the right support, and no right tail meets the left
support. This removes all cross terms for every diagonal simultaneously.
-/
namespace RKFLimit.Marker
open LocalBlocks (Integral Residue)

variable {α Row V β : Type}

def CrossFree (s t : Row) (u v : Combination Row) : Prop :=
  (∀ j ∈ v, s ≠ j.2) ∧
  (∀ i ∈ u, i.2 ≠ t ∧ ∀ j ∈ v, i.2 ≠ j.2)

theorem cross_of_disjoint {s t : Row} {u v : Combination Row}
    (A B : Row → Prop) (hs : ¬B s) (ht : ¬A t) (hd : ∀ i, A i → ¬B i)
    (hu : ∀ i ∈ u, A i.2) (hv : ∀ j ∈ v, B j.2) : CrossFree s t u v := by
  constructor
  · intro j hj e
    exact hs (e.symm ▸ hv j hj)
  · intro i hi
    refine ⟨fun e => ht (e ▸ hu i hi), ?_⟩
    intro j hj e
    exact hd _ (hu i hi) (e.symm ▸ hv j hj)

theorem sumZ_vanish {l : Combination Row} {f : Row → Int}
    (h : ∀ i ∈ l, f i.2 = 0) : sumZ l f = 0 :=
  (sumZ_congr (g:=fun _ => 0) h).trans (sumZ_zero l)

theorem head_sum (s : Row) (u : Combination Row) (f : Row → Int) :
    sumZ ((1,s)::u) f = f s + sumZ u f := by simp [sumZ]

theorem diagonal_head [DecidableEq Row] {s t : Row} {u v : Combination Row}
    (h : CrossFree s t u v) (f : Row → Int) :
    (sumZ ((1,s)::u) fun i => sumZ ((1,t)::v) fun j => if i=j then f i else 0) =
      if s=t then f s else 0 := by
  have e₁ : (sumZ v fun j => if s=j then f s else 0) = 0 :=
    sumZ_vanish (fun j hj => ite_eq_right (h.1 j hj))
  have e₂ : (sumZ u fun i => sumZ ((1,t)::v) fun j => if i=j then f i else 0) = 0 := by
    apply sumZ_vanish
    intro i hi
    apply sumZ_vanish
    intro j hj
    rcases List.mem_cons.mp hj with rfl|hj
    · exact ite_eq_right (h.2 i hi).1
    · exact ite_eq_right ((h.2 i hi).2 j hj)
  rw [head_sum,e₂,head_sum,e₁,Int.add_zero,Int.add_zero]

theorem form_ext {x y : Form α} (h : ∀ v, x.act v = y.act v) : x=y := by
  obtain ⟨x,hx⟩ := x
  obtain ⟨y,hy⟩ := y
  have e : x = y := funext h
  subst y
  rfl

section
variable [DecidableEq α] [DecidableEq Row] [DecidableEq V]

structure CleanCell (K : Family α Row V) (G : V → Integral α) (D : V → α → Int)
    (a b : V) (x y : Form α) (s t : Row) where
  u : Combination Row
  v : Combination Row
  L : Combination α
  R : Combination α
  hu : SupportedRows K a b ((1,s)::u)
  hv : SupportedRows K a b ((1,t)::v)
  hL : SupportedZ K a b L
  hR : SupportedZ K a b R
  left_eq : x = liftedLeft K a b ((1,s)::u) L
  right_eq : y = liftedRight K a b ((1,t)::v) R
  cross : CrossFree s t u v
  right_even : ∀ i ∈ (1,s)::u, (2:Int) ∣ rightPair K (err G D) a ((1,t)::v) R i.2
  left_even : ∀ j ∈ (1,t)::v, (2:Int) ∣ leftPair K (err G D) b ((1,s)::u) L j.2

namespace Lift
variable {K : Family α Row V} {r : Nat} (d : Lift K r)

theorem cleanCoeff (D : V → α → Int) {a b : V} (hne : a≠b)
    {x y : Form α} {s t : Row} (cert : CleanCell K d.G D a b x y s t) :
    Residue (d.coeff x y a b)
      (if s=t then 1 + D a (K.erase a s) + D b (K.erase b s) else 0) := by
  have h := clean_patch K d.G d.inv D hne cert.hu cert.hv cert.hL cert.hR
    cert.right_even cert.left_even
  unfold diagonal at h
  rw [diagonal_head cert.cross (fun i => 1 + D a (K.erase a i) + D b (K.erase b i))] at h
  rw [←cert.left_eq,←cert.right_eq] at h
  exact h

theorem cleanEntry [DecidableEq β] (D : V → α → Int) {a b : V} (hne : a≠b)
    {x y : β → Form α} (ρ : β → Row) (i j : β) (hinj : ρ i = ρ j → i=j)
    (cert : CleanCell K d.G D a b (x i) (y j) (ρ i) (ρ j)) :
    Residue (d.coeff (x i) (y j) a b)
      (if i=j then 1 + D a (K.erase a (ρ i)) + D b (K.erase b (ρ i)) else 0) := by
  have eq : ρ i = ρ j ↔ i=j := ⟨hinj,congrArg ρ⟩
  simpa only [eq] using d.cleanCoeff D hne cert

end Lift
end
#print axioms Lift.cleanCoeff
#print axioms Lift.cleanEntry



end RKFLimit.Marker
