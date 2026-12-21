import OuterRank

/-!
Sylvester's rank inequality over the rationals, via elimination of
a block triangular matrix. All bounds use explicit outer products.
-/
namespace RKFLimit.Pencil

variable {I J K L P : Type} {m n d τ : Nat}

theorem submatrix {T : Mat I J} (h : Cost n T) (f : K → I) (g : L → J) :
    Cost n (fun i j => T (f i) (g j)) := by
  induction h with
  | nil => exact .nil
  | more u v _ ih => exact .more (fun i => u (f i)) (fun j => v (g j)) ih

/-- The top right block vanishes. Pivots in the lower right block
preserve the upper left block and cost one outer product each. -/
theorem triangular {n : Nat} (T : Mat (I ⊕ P) (K ⊕ J)) (h : Cost n T)
    (hz : ∀ i j, T (.inl i) (.inr j) = 0)
    (hmin : ∀ k, Cost k (fun i q => T (.inl i) (.inl q)) → m ≤ k) :
    ∃ k, m + k = n ∧ Cost k (fun p j => T (.inr p) (.inr j)) := by
  by_cases hn : ∃ p j, T (.inr p) (.inr j) ≠ 0
  · obtain ⟨p,j,hpj⟩ := hn
    obtain ⟨s,hs,hs'⟩ := h.pivot (.inr p) (.inr j) hpj
    let S := schur T (.inr p) (.inr j)
    have top (i q) : S (.inl i) q = T (.inl i) q := by
      unfold S schur
      rw [hz, Rat.div_def]
      grind
    obtain ⟨k,hk,hk'⟩ := triangular S hs' (fun i q => by rw [top,hz])
      (fun r hr => hmin r (by simpa only [top] using hr))
    refine ⟨k+1,by omega,?_⟩
    apply Cost.eqOf (Cost.more (fun q => T (.inr q) (.inr j) / T (.inr p) (.inr j))
      (fun t => T (.inr p) (.inr t)) hk')
    funext q t
    unfold S schur
    grind
  · have le := hmin n (submatrix h Sum.inl Sum.inl)
    refine ⟨n-m,by omega,?_⟩
    apply Cost.eqOf (Cost.zero _)
    funext p j
    exact Classical.byContradiction (fun h' => hn ⟨p,j,h'⟩)
termination_by n
decreasing_by omega

def prod (ps : List P) (X : Mat I P) (E : Mat P J) : Mat I J :=
  fun i j => (ps.map fun p => X i p * E p j).sum

theorem prod_cost (ps : List P) (X : Mat I P) (E : Mat P J) :
    Cost ps.length (prod ps X E) := by
  induction ps with
  | nil => exact .nil
  | cons p ps ih => exact .more (fun i => X i p) (E p) ih

theorem delta [DecidableEq P] (ps : List P) (hd : ps.Nodup)
    (p : P) (f : P → Rat) :
    (ps.map fun q => if p = q then f q else 0).sum =
      if p ∈ ps then f p else 0 := by
  induction ps with
  | nil => simp
  | cons a ps ih =>
    obtain ⟨ha,hd'⟩ := List.nodup_cons.mp hd
    rw [List.map_cons,List.sum_cons,ih hd']
    by_cases he : p = a
    · subst p
      simp [ha, Rat.add_zero]
    · simp [he,Rat.zero_add]

private theorem correction {U : Mat I J} (h : Cost d U) (P : Type) :
    Cost d (fun (i : I ⊕ P) (j : P ⊕ J) =>
      Sum.elim (fun a => Sum.elim (fun _ => 0) (fun b => -U a b) j)
        (fun _ => 0) i) := by
  induction h with
  | nil =>
    apply Cost.eqOf Cost.nil
    funext i j
    cases i <;> cases j <;> simp
  | more u v _ ih =>
    apply Cost.eqOf (Cost.more (Sum.elim (fun i => -u i) (fun _ => 0))
      (Sum.elim (fun _ => 0) v) ih)
    funext i j
    cases i <;> cases j <;> simp only [Sum.elim] <;> grind

/-- If X has at least m independent rows and m+τ columns, multiplication
by X loses at most τ in rank. The list enumerates the column labels once. -/
theorem sylvester (ps : List P) (hd : ps.Nodup) (hc : ∀ p, p ∈ ps)
    (hr : ps.length = m + τ) (X : Mat I P) (E : Mat P J)
    (hX : ∀ k, Cost k X → m ≤ k) (h : Cost d (prod ps X E)) :
    Cost (d + τ) E := by
  classical
  let A : Mat (I ⊕ P) P := Sum.elim X (fun p q => if p = q then 1 else 0)
  let B : Mat P (P ⊕ J) := fun q => Sum.elim (fun p => if p = q then 1 else 0) (E q)
  let T : Mat (I ⊕ P) (P ⊕ J) := fun i j => prod ps A B i j +
    Sum.elim (fun a => Sum.elim (fun _ => 0) (fun b => -prod ps X E a b) j)
      (fun _ => 0) i
  have ht : Cost (ps.length + d) T := (prod_cost ps A B).add (correction h P)
  have hz (i j) : T (.inl i) (.inr j) = 0 := by
    change prod ps X E i j + -prod ps X E i j = 0
    grind
  have hl (i p) : T (.inl i) (.inl p) = X i p := by
    have point (q : P) : X i q * (if p = q then 1 else 0) =
        if p = q then X i q else 0 := by split <;> simp [Rat.mul_one]
    simp only [T,prod,A,B,Sum.elim,Rat.add_zero,point]
    exact (delta ps hd p (X i)).trans (ite_eq_left (hc p))
  have he (p j) : T (.inr p) (.inr j) = E p j := by
    have point (q : P) : (if p = q then 1 else 0) * E q j =
        if p = q then E q j else 0 := by split <;> simp [Rat.one_mul]
    simp only [T,prod,A,B,Sum.elim,Rat.add_zero,point]
    exact (delta ps hd p (fun q => E q j)).trans (ite_eq_left (hc p))
  obtain ⟨k,hk,hk'⟩ := triangular T ht hz
    (fun r h' => hX r (by simpa only [hl] using h'))
  have eq : k = d + τ := by omega
  simpa only [he,eq] using hk'

#print axioms triangular
#print axioms sylvester
end RKFLimit.Pencil
