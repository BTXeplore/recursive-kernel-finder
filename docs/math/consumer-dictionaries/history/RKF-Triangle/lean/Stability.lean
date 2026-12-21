import Finite

/-!
Linearity in the slice parameters and a perturbation version.
-/
namespace RKFLimit.Pencil

variable {I J : Type} {n m r τ d e t : Nat}

def weighted (D : Fin n → Mat I J) (u : Fin n → Rat) : Mat I J :=
  fun i j => ((List.finRange n).map fun l => u l * D l i j).sum

def vertical {L : Type} (D : L → Mat I J) : Mat (L × I) J :=
  fun li j => D li.1 li.2 j

theorem weighted_diff (X : Mat (Fin m) (Fin r)) (Y Z : Mat (Fin r) J)
    (A B : Mat (Fin n) (Fin r)) (u : Fin n → Rat) :
    weighted (diff (List.finRange r) X Y Z A B) u =
      diff (List.finRange r) X Y Z (combine A) (combine B) u := by
  funext i j
  simp only [weighted,diff,prod,combine]
  induction List.finRange n with
  | nil =>
    simp only [List.map_nil,List.sum_nil,Rat.zero_mul,Rat.mul_zero]
    grind
  | cons l ls ih =>
    simp only [List.map_cons,List.sum_cons]
    rw [ih]
    clear ih
    induction List.finRange r with
    | nil => simp [r0,Rat.zero_add]
    | cons p ps hi =>
      simp only [List.map_cons,List.sum_cons]
      grind

theorem stack_bound (hr : r = m + τ)
    (X : Mat (Fin m) (Fin r)) (R : Mat (Fin r) (Fin m))
    (Y Z : Mat (Fin r) J) (A B : Mat (Fin n) (Fin r))
    (hinv : ∀ i j, prod (List.finRange r) X R i j = if i = j then 1 else 0)
    (h : ∀ u, Cost d (weighted (diff (List.finRange r) X Y Z A B) u)) :
    Cost (2 * (d + τ)) (vertical (diff (List.finRange r) X Y Z A B)) :=
  finite_bound hr X R Y Z A B hinv (fun u => by rw [← weighted_diff]; exact h u)

/-- Each weighted sum has rank no greater than the entire stack. -/
theorem weighted_cost {D : Fin n → Mat I J} (h : Cost e (vertical D))
    (u : Fin n → Rat) : Cost e (weighted D u) := by
  let S : Mat (Fin n × I) J := vertical D
  suffices aux : ∀ (k) (M : Mat (Fin n × I) J), Cost k M →
      Cost k (fun i j => ((List.finRange n).map fun l => u l * M (l,i) j).sum) from
    aux e S h
  intro k M hk
  induction hk with
  | nil =>
    apply Cost.eqOf Cost.nil
    funext i j
    induction List.finRange n <;> simp_all [Rat.zero_add]
  | more a b _ ih =>
    apply Cost.eqOf (Cost.more (fun i => ((List.finRange n).map fun l => u l * a (l,i)).sum) b ih)
    funext i j
    clear ih
    induction List.finRange n with
    | nil => simp [Rat.zero_add]
    | cons l ls hi =>
      simp only [List.map_cons,List.sum_cons]
      grind

theorem neg_cost {M : Mat I J} (h : Cost e M) : Cost e (fun i j => -M i j) := by
  induction h with
  | nil => simpa using (@Cost.nil I J)
  | more a b _ ih =>
    apply Cost.eqOf (Cost.more (fun i => -a i) b ih)
    funext i j
    grind

/-- Actual difference = model D plus an error F. If the weighted
error bound is unavailable, take t=e via weighted_cost. -/
theorem stable_bound (hr : r = m + τ)
    (X : Mat (Fin m) (Fin r)) (R : Mat (Fin r) (Fin m))
    (Y Z : Mat (Fin r) J) (A B : Mat (Fin n) (Fin r))
    (hinv : ∀ i j, prod (List.finRange r) X R i j = if i = j then 1 else 0)
    (D F : Fin n → Mat (Fin m) J)
    (eq : ∀ l i j, diff (List.finRange r) X Y Z A B l i j = D l i j + F l i j)
    (hd : ∀ u, Cost d (weighted D u)) (ht : ∀ u, Cost t (weighted F u))
    (he : Cost e (vertical F)) :
    Cost (2 * (d + t + τ) + e) (vertical D) := by
  have allu (u) : Cost (d+t) (weighted (diff (List.finRange r) X Y Z A B) u) := by
    apply Cost.eqOf ((hd u).add (ht u))
    funext i j
    unfold weighted
    induction List.finRange n with
    | nil => simp [Rat.zero_add]
    | cons l ls ih =>
      simp only [List.map_cons,List.sum_cons]
      rw [ih,eq]
      grind
  apply Cost.eqOf ((stack_bound hr X R Y Z A B hinv allu).add (neg_cost he))
  funext li j
  unfold vertical
  rw [eq]
  grind

#print axioms weighted_diff
#print axioms stack_bound
#print axioms weighted_cost
#print axioms stable_bound
end RKFLimit.Pencil
