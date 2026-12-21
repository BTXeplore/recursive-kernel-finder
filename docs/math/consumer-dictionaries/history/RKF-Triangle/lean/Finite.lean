import Pencil

/-!
Finite-dimensional specialization. A right inverse certifies the
rank of X. The parameter values are explicit rational coefficients.
-/
namespace RKFLimit.Pencil

variable {I P J : Type} {m n r d τ : Nat}

theorem transpose {T : Mat I J} (ht : Cost n T) :
    Cost n (fun j i => T i j) := by
  induction ht with
  | nil => exact .nil
  | more u v _ ih =>
    apply Cost.eqOf (Cost.more v u ih)
    funext j i
    rw [Rat.mul_comm]

theorem cost_right {X : Mat I P} (hx : Cost n X) (ps : List P) (R : Mat P J) :
    Cost n (prod ps X R) := by
  apply Cost.eqOf (transpose ((transpose hx).mulRows (fun j p => R p j) ps))
  funext i j
  unfold prod
  simp only [Rat.mul_comm]

theorem identity_minor [DecidableEq I] (is : List I) (hd : is.Nodup)
    {M : Mat I I} (he : ∀ i ∈ is, ∀ j ∈ is, M i j = if i = j then 1 else 0)
    (h : Cost n M) : is.length ≤ n := by
  induction is generalizing M n with
  | nil => exact Nat.zero_le _
  | cons i is ih =>
    obtain ⟨hi,hd'⟩ := List.nodup_cons.mp hd
    have hn : M i i ≠ 0 := by rw [he i (by simp) i (by simp)]; simp
    obtain ⟨k,hk,hk'⟩ := h.pivot i i hn
    rw [hk,List.length_cons]
    apply Nat.succ_le_succ
    apply ih hd' _ hk'
    intro a ha b hb
    have hne : a ≠ i := fun eq => hi (eq ▸ ha)
    unfold schur
    rw [he a (by simp [ha]) i (by simp), ite_eq_right hne, Rat.div_def,
        he a (by simp [ha]) b (by simp [hb])]
    grind

theorem right_inverse (ps : List P) (X : Mat (Fin m) P) (R : Mat P (Fin m))
    (hinv : ∀ i j, prod ps X R i j = if i = j then 1 else 0) :
    ∀ k, Cost k X → m ≤ k := by
  intro k hk
  have h := identity_minor (List.finRange m) (List.nodup_finRange m)
    (fun i _ j _ => hinv i j) (cost_right hk ps R)
  simpa only [List.length_finRange] using h

/-- Linear combinations of the rows of an n × r coefficient table. -/
def combine (A : Mat (Fin n) P) (u : Fin n → Rat) (p : P) : Rat :=
  ((List.finRange n).map fun i => u i * A i p).sum

def basis (i : Fin n) : Fin n → Rat := fun j => if i = j then 1 else 0

theorem combine_basis (A : Mat (Fin n) P) (i : Fin n) :
    combine A (basis i) = A i := by
  funext p
  have eq (j : Fin n) : basis i j * A j p = if i = j then A j p else 0 := by
    unfold basis
    split <;> simp [Rat.one_mul]
  simp only [combine,eq]
  exact (delta (List.finRange n) (List.nodup_finRange n) i (fun j => A j p)).trans
    (ite_eq_left (List.mem_finRange i))

def mixVec (u : Fin n → Rat) (t : Rat) (w : Fin n → Rat) :=
  fun i => u i + t * w i

theorem combine_linear (A : Mat (Fin n) P) (u : Fin n → Rat) (t : Rat)
    (w : Fin n → Rat) (p : P) :
    combine A (mixVec u t w) p = combine A u p + t * combine A w p := by
  unfold combine mixVec
  induction List.finRange n with
  | nil => simp [Rat.zero_add]
  | cons i is ih =>
    simp only [List.map_cons,List.sum_cons]
    grind

/-- Explicit finite statement. X R = I, r = m + τ, and every
linear combination has difference of rank at most d. -/
theorem finite_bound (hr : r = m + τ)
    (X : Mat (Fin m) (Fin r)) (R : Mat (Fin r) (Fin m))
    (Y Z : Mat (Fin r) J) (A B : Mat (Fin n) (Fin r))
    (hinv : ∀ i j, prod (List.finRange r) X R i j = if i = j then 1 else 0)
    (h : ∀ u, Cost d (diff (List.finRange r) X Y Z (combine A) (combine B) u)) :
    Cost (2 * (d + τ))
      (fun (wi : Fin n × Fin m) j => diff (List.finRange r) X Y Z A B wi.1 wi.2 j) := by
  apply Cost.eqOf (generators (List.finRange r) (List.nodup_finRange r) List.mem_finRange
    (List.length_finRange.trans hr) X Y Z (right_inverse _ X R hinv)
    (fun _ => 0) mixVec (combine A) (combine B) (combine_linear A) (combine_linear B) h basis)
  funext wi j
  simp only [diff,combine_basis]

#print axioms right_inverse
#print axioms combine_linear
#print axioms combine_basis
#print axioms finite_bound
end RKFLimit.Pencil
