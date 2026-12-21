import OuterRank

namespace RKFLimit
variable {α β : Type} {n : Nat}

/-- Contribution of one tensor product to the skew flattening after
arbitrary row and column combinations. The two input axes are independent. -/
structure SkewTerm (α : Type) where
  a : Rat
  b : Rat
  c : Rat
  u : Fin 3 → α → Rat
  v : Fin 3 → α → Rat

def SkewTerm.entry (t : SkewTerm α) : Mat α α :=
  fun x y =>
  t.a*(t.u 0 x*t.v 1 y - t.u 1 x*t.v 0 y) +
  t.b*(t.u 0 x*t.v 2 y - t.u 2 x*t.v 0 y) +
  t.c*(t.u 1 x*t.v 2 y - t.u 2 x*t.v 1 y)

theorem SkewTerm.bound (t : SkewTerm α) : Cost 2 t.entry := by
  obtain ⟨a,b,c,u,v⟩ := t
  by_cases h : a = 0
  · apply Cost.eqOf (Cost.more (fun x => b*u 0 x+c*u 1 x) (v 2)
        (Cost.more (u 2) (fun y => -b*v 0 y-c*v 1 y) Cost.nil))
    funext i j
    simp only [SkewTerm.entry]
    grind
  · apply Cost.eqOf (Cost.more (fun x => u 0 x-c/a*u 2 x) (fun y => a*v 1 y+b*v 2 y)
        (Cost.more (fun x => u 1 x+b/a*u 2 x) (fun y => -a*v 0 y+c*v 2 y) Cost.nil))
    funext i j
    have hb : b/a*a=b := Rat.div_mul_cancel h
    have hc : c/a*a=c := Rat.div_mul_cancel h
    simp only [SkewTerm.entry, Rat.div_def] at *
    grind

def skew (l : List (SkewTerm α)) : Mat α α :=
  fun i j => (l.map fun t => t.entry i j).sum

theorem skewCost (l : List (SkewTerm α)) : Cost (2*l.length) (skew l) := by
  induction l with
  | nil => exact .nil
  | cons a l ih =>
    rw [List.length_cons, Nat.mul_succ, Nat.add_comm]
    apply Cost.eqOf (a.bound.add ih)
    funext i j
    simp [skew]

/-- Drop a biorthogonal set of pivots. The row/column embeddings need
not be disjoint, as their cross-pairing is zero. -/
theorem deflate [DecidableEq α] (p : List α) (hd : p.Nodup)
    (r c : β → α) {T : Mat α α} (h : Cost n T)
    (diag : ∀ i ∈ p, ∀ j ∈ p, T i j = if i = j then 1 else 0)
    (cross : ∀ i ∈ p, ∀ j, T (r j) i = 0) :
    ∃ t, n = t + p.length ∧ Cost t (fun i j => T (r i) (c j)) := by
  induction p generalizing n T with
  | nil =>
    refine ⟨n,rfl,?_⟩
    apply Cost.eqOf (h.select r c (fun _ => 1) (fun _ => 1))
    funext i j
    grind
  | cons a l ih =>
    obtain ⟨ha,hl⟩ := List.nodup_cons.mp hd
    have e := diag a (by simp) a (by simp)
    simp at e
    obtain ⟨m,hm,hs⟩ := h.pivot a a (by grind)
    have rows (i : β) (j : α) : schur T a a (r i) j = T (r i) j := by
      unfold schur
      rw [cross a (by simp) i,Rat.div_def]
      grind
    have de : ∀ i ∈ l, ∀ j ∈ l, schur T a a i j = if i = j then 1 else 0 := by
      intro i hi j hj
      have hin : i ≠ a := by intro h'; rw [h'] at hi; contradiction
      have hia := diag i (by simp [hi]) a (by simp)
      simp [hin] at hia
      unfold schur
      rw [hia,Rat.div_def, diag i (by simp [hi]) j (by simp [hj])]
      grind
    obtain ⟨t,ht,hf⟩ := ih hl hs de (by
      intro i hi j
      rw [rows, cross i (by simp [hi]) j])
    refine ⟨t,by simp; omega,?_⟩
    apply Cost.eqOf hf
    funext i j
    exact (rows i (c j)).symm

/-- A checkable witness for the change of basis applied to the 3-slice
skew flattening. Identity pivots encode the two nonsingular blocks. -/
structure NormalForm (α β : Type) [DecidableEq α] (n s : Nat) (M : Mat β β) where
  terms : List (SkewTerm α)
  count : terms.length = n+s
  pivots : List α
  size : pivots.length = 2*n
  unique : pivots.Nodup
  row : β → α
  col : β → α
  diag : ∀ i ∈ pivots, ∀ j ∈ pivots, skew terms i j = if i = j then 1 else 0
  cross : ∀ i ∈ pivots, ∀ j, skew terms (row j) i = 0
  block : ∀ i j, skew terms (row i) (col j) = M i j

theorem NormalForm.bound [DecidableEq α] {s : Nat} {M : Mat β β}
    (cert : NormalForm α β n s M) : Cost (2*s) M := by
  obtain ⟨t,h,hc⟩ := deflate cert.pivots cert.unique cert.row cert.col
    (skewCost cert.terms) cert.diag cert.cross
  rw [cert.size, cert.count] at h
  have he : t = 2*s := by omega
  rw [he] at hc
  apply Cost.eqOf hc
  funext i j
  exact (cert.block i j).symm

#print axioms NormalForm.bound
end RKFLimit
