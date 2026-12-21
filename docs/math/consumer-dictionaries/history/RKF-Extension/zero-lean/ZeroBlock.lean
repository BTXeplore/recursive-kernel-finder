import Simultaneous

/-!
# Two slices and a common block over ℚ

For a sum of r simple 3-tensors, let M = T(H₁,H₂,z₀), N = T(x₀,Y,Z).
If the matrix B with columns T(H₁,H₂,Z k) has outer-product cost t,
M and N have matrix decompositions with combined cost at most r+t.

The case B = 0 is proved by substitution on the last axis of the tensor.
In the general case we first eliminate columns of B while keeping z₀ fixed.
All index types may be different. No disjointness is needed.
-/
namespace RKFLimit.ZeroBlock
open Restrict

variable {A B C I J P Q : Type}

private theorem tensor_cons (s : Term A B C) (l : List (Term A B C)) (x y z) :
    tensor (s::l) x y z = s.w z * s.v y * s.u x + tensor l x y z := rfl

private theorem slice_cost (l : List (Term A B C)) (a : I → A) (b : J → B) (z : C) :
    Cost l.length (fun i j => tensor l (a i) (b j) z) := by
  induction l with
  | nil => exact .nil
  | cons s l ih =>
    apply Cost.eqOf (Cost.more (fun i => s.u (a i)) (fun j => s.w z * s.v (b j)) ih)
    funext i j
    rw [tensor_cons, Rat.mul_comm (s.u _)]

/-- Perform the same column operation on every first/second coordinate pair. -/
private def shift (z : C) (c : C → Rat) (s : Term A B C) : Term A B C :=
  ⟨s.u, s.v, fun w => s.w w - s.w z * c w⟩

private theorem tensor_shift (z : C) (c : C → Rat) (l : List (Term A B C)) (x y w) :
    tensor (l.map (shift z c)) x y w = tensor l x y w - tensor l x y z * c w := by
  induction l with
  | nil => simp [tensor,r0]
  | cons s l ih =>
    simp only [List.map_cons, tensor_cons, ih, shift]
    grind

/-- Make the coefficient of a selected product zero, then delete it.
Only the nonvanishing of a single tensor entry is required. -/
private theorem remove_product (l : List (Term A B C)) (a : A) (b : B) (z : C)
    (nz : tensor l a b z ≠ 0) :
    ∃ (r : List (Term A B C)) (c : C → Rat), l.length = r.length + 1 ∧
      ∀ x y w, tensor r x y w = tensor l x y w - tensor l x y z * c w := by
  induction l with
  | nil => exact False.elim (nz rfl)
  | cons s l ih =>
    by_cases h : s.w z = 0
    · have hn : tensor l a b z ≠ 0 := by
        simpa only [tensor_cons,h,Rat.zero_mul,Rat.zero_add] using nz
      obtain ⟨r,c,hr,e⟩ := ih hn
      refine ⟨s::r,c,by simp only [List.length_cons,hr],?_⟩
      intro x y w
      rw [tensor_cons, e, tensor_cons, tensor_cons, h]
      grind
    · let c := fun w => s.w w / s.w z
      refine ⟨l.map (shift z c),c,by simp,?_⟩
      intro x y w
      rw [tensor_shift,tensor_cons,tensor_cons]
      have he : c w * s.w z = s.w w := Rat.div_mul_cancel h
      grind

private theorem add_back {n : Nat} {N : Mat P Q} (k : Q) (d : Q → Rat)
    (h : Cost n (fun i j => N i j - N i k * d j)) : Cost (n+1) N := by
  apply Cost.eqOf (Cost.more (fun i => N i k) d h)
  funext i j
  grind

/-- Exact zero block. The budgets for the two rectangular slices sum to the
original list length. Zero products count towards that length. -/
theorem split_zero (l : List (Term A B C)) (a : I → A) (b : J → B) (z₀ : C)
    (x₀ : A) (y : P → B) (z : Q → C)
    (zero : ∀ i j k, tensor l (a i) (b j) (z k) = 0) :
    ∃ m p, m + p = l.length ∧ Cost m (fun i j => tensor l (a i) (b j) z₀) ∧
      Cost p (fun i k => tensor l x₀ (y i) (z k)) := by
  by_cases hn : ∃ i k, tensor l x₀ (y i) (z k) ≠ 0
  · obtain ⟨i,k,hk⟩ := hn
    obtain ⟨r,c,hr,e⟩ := remove_product l x₀ (y i) (z k) hk
    have keep (i j w) : tensor r (a i) (b j) w = tensor l (a i) (b j) w := by
      rw [e,zero]
      grind
    obtain ⟨m,p,hmp,hm,hp⟩ := split_zero r a b z₀ x₀ y z
      (by intro i j w; rw [keep,zero])
    refine ⟨m,p+1,by omega,?_,?_⟩
    · simpa only [keep] using hm
    · apply add_back k (fun j => c (z j))
      simpa only [e] using hp
  · refine ⟨l.length,0,rfl,slice_cost l a b z₀,?_⟩
    apply Cost.eqOf Cost.nil
    funext i k
    exact Classical.byContradiction fun h => hn ⟨i,k,h⟩
termination_by l.length
decreasing_by omega

#print axioms split_zero

private theorem lower_cost {n : Nat} {D : Mat I Q} (h : Cost n D) (i : I) (k : Q)
    (nz : D i k ≠ 0) :
    ∃ (t : Nat) (c : Q → Rat), n = t + 1 ∧ Cost t (fun u j => D u j - D u k * c j) := by
  obtain ⟨t,a,b,S,ht,hs,hb,e⟩ := h.pick i k nz
  let c := fun j => b j / b k
  refine ⟨t,c,ht,?_⟩
  apply Cost.eqOf (hs.cols k c)
  funext u j
  rw [e]
  have he : c j * b k = b j := Rat.div_mul_cancel hb
  grind

/-- Separate the distinguished coordinate before column elimination. The map
from these new coordinates to the old ones need not be injective. -/
private def separate (z₀ : C) (z : Q → C) (s : Term A B C) : Term A B (Option Q) :=
  ⟨s.u,s.v,fun w => s.w (w.elim z₀ z)⟩

private theorem tensor_separate (z₀ : C) (z : Q → C) (l : List (Term A B C)) (x y w) :
    tensor (l.map (separate z₀ z)) x y w = tensor l x y (w.elim z₀ z) := by
  simp [tensor,separate,Function.comp_def]

/-- Matrix of the output slices restricted to the common block. -/
def block (T : A → B → C → Rat) (a : I → A) (b : J → B) (z : Q → C) : Mat (I × J) Q :=
  fun ij k => T (a ij.1) (b ij.2) (z k)

/-- Eliminate one nonzero column at a time from the common block. Each
elimination costs at most one extra product for N and leaves M unchanged. -/
theorem split_cost {C : Type} {t : Nat} (l : List (Term A B C)) (a : I → A) (b : J → B) (z₀ : C)
    (x₀ : A) (y : P → B) (z : Q → C) (h : Cost t (block (tensor l) a b z)) :
    ∃ m p, m + p ≤ l.length + t ∧ Cost m (fun i j => tensor l (a i) (b j) z₀) ∧
      Cost p (fun i k => tensor l x₀ (y i) (z k)) := by
  by_cases hn : ∃ i k, block (tensor l) a b z i k ≠ 0
  · obtain ⟨i,k,hk⟩ := hn
    obtain ⟨u,c,hu,hc⟩ := lower_cost h i k hk
    let r := (l.map (separate z₀ z)).map (shift (some k) (fun w => w.elim 0 c))
    have hr : r.length = l.length := by simp [r]
    have keep (i j) : tensor r i j none = tensor l i j z₀ := by
      unfold r
      rw [tensor_shift, tensor_separate, tensor_separate]
      simp [Rat.sub_eq_add_neg, Rat.add_zero]
    have changeCol (i j q) :
        tensor r i j (some q) = tensor l i j (z q) - tensor l i j (z k) * c q := by
      unfold r
      rw [tensor_shift, tensor_separate, tensor_separate]
      rfl
    have h' : Cost u (block (tensor r) a b some) := by
      apply Cost.eqOf hc
      funext ij q
      exact changeCol _ _ _
    obtain ⟨m,p,hmp,hm,hp⟩ := split_cost r a b none x₀ y some h'
    refine ⟨m,p+1,by omega,?_,?_⟩
    · simpa only [keep] using hm
    · apply add_back k c
      simpa only [changeCol] using hp
  · have hz (i j k) : tensor l (a i) (b j) (z k) = 0 :=
      Classical.byContradiction fun h' => hn ⟨(i,j),k,h'⟩
    obtain ⟨m,p,hmp,hm,hp⟩ := split_zero l a b z₀ x₀ y z hz
    exact ⟨m,p,by omega,hm,hp⟩
termination_by t
decreasing_by omega

#print axioms split_cost

/-- Lower bounds for both rectangular matrix decompositions give a lower
bound on the length of *every* decomposition of the tensor. -/
theorem rank_bound {m p t : Nat} (l : List (Term A B C)) (a : I → A) (b : J → B) (z₀ : C)
    (x₀ : A) (y : P → B) (z : Q → C) (h : Cost t (block (tensor l) a b z))
    (hm : ∀ n, Cost n (fun i j => tensor l (a i) (b j) z₀) → m ≤ n)
    (hp : ∀ n, Cost n (fun i k => tensor l x₀ (y i) (z k)) → p ≤ n) :
    m + p ≤ l.length + t := by
  obtain ⟨u,v,huv,hu,hv⟩ := split_cost l a b z₀ x₀ y z h
  exact Nat.le_trans (Nat.add_le_add (hm u hu) (hp v hv)) huv

/-- Any nonzero diagonal suffices. The off-diagonal entries need vanish
only on the chosen finite minor. -/
theorem diagonal_cost (is : List I) (hd : is.Nodup) {M : Mat I I}
    (diag : ∀ i ∈ is, ∀ j ∈ is, M i j ≠ 0 ↔ i = j)
    (n : Nat) (h : Cost n M) : is.length ≤ n := by
  induction is generalizing M n with
  | nil => exact Nat.zero_le _
  | cons i is ih =>
    obtain ⟨hi,hd'⟩ := List.nodup_cons.mp hd
    have h₀ := (diag i (by simp) i (by simp)).mpr rfl
    obtain ⟨u,hu,hs⟩ := h.pivot i i h₀
    have ht : is.length ≤ u := by
      apply ih hd' _ u hs
      intro j hj k hk
      have hji : j ≠ i := fun h' => hi (h' ▸ hj)
      have hz : M j i = 0 := Classical.byContradiction fun hn =>
        hji ((diag j (by simp [hj]) i (by simp)).mp hn)
      have he : schur M i i j k = M j k := by
        unfold schur
        rw [hz,Rat.div_def]
        grind
      rw [he]
      exact diag j (by simp [hj]) k (by simp [hk])
    rw [hu,List.length_cons]
    exact Nat.succ_le_succ ht

/-- Two diagonal minors, allowing a common block of cost at most t.
The additive form also covers t greater than the total minor size. -/
theorem diagonal_defect {t : Nat} (l : List (Term A B C)) (a : I → A) (b : I → B) (z₀ : C)
    (x₀ : A) (y : Q → B) (z : Q → C) (h : Cost t (block (tensor l) a b z))
    (is : List I) (qs : List Q) (hi : is.Nodup) (hq : qs.Nodup)
    (hm : ∀ i ∈ is, ∀ j ∈ is, tensor l (a i) (b j) z₀ ≠ 0 ↔ i = j)
    (hp : ∀ i ∈ qs, ∀ j ∈ qs, tensor l x₀ (y i) (z j) ≠ 0 ↔ i = j) :
    is.length + qs.length ≤ l.length + t :=
  rank_bound l a b z₀ x₀ y z h (diagonal_cost is hi hm) (diagonal_cost qs hq hp)

/-- Exact zero block. The diagonal values in each minor may vary. -/
theorem diagonal_zero (l : List (Term A B C)) (a : I → A) (b : I → B) (z₀ : C)
    (x₀ : A) (y : Q → B) (z : Q → C) (zero : ∀ i j k, tensor l (a i) (b j) (z k) = 0)
    (is : List I) (qs : List Q) (hi : is.Nodup) (hq : qs.Nodup)
    (hm : ∀ i ∈ is, ∀ j ∈ is, tensor l (a i) (b j) z₀ ≠ 0 ↔ i = j)
    (hp : ∀ i ∈ qs, ∀ j ∈ qs, tensor l x₀ (y i) (z j) ≠ 0 ↔ i = j) :
    is.length + qs.length ≤ l.length := by
  have h : Cost 0 (block (tensor l) a b z) := by
    apply Cost.eqOf Cost.nil
    funext ij k
    exact zero _ _ _
  exact diagonal_defect l a b z₀ x₀ y z h is qs hi hq hm hp

#print axioms rank_bound
#print axioms diagonal_cost
#print axioms diagonal_defect
#print axioms diagonal_zero

/-- Evaluation on three arbitrary linear functionals, in the same order as
`RKFLimit.Restrict.slice`. This includes changing the basis on every axis. -/
def contract (T : A → B → C → Rat) (x : Form A) (y : Form B) (z : Form C) : Rat :=
  x.act fun i => y.act fun j => z.act (T i j)

private def onForms (s : Term A B C) : Term (Form A) (Form B) (Form C) :=
  ⟨fun x => x.act s.u, fun y => y.act s.v, fun z => z.act s.w⟩

private theorem tensor_forms (l : List (Term A B C)) :
    tensor (l.map onForms) = contract (tensor l) := by
  funext x y z
  induction l with
  | nil =>
    have he : tensor ([] : List (Term A B C)) = (fun _ _ _ => 0) := rfl
    rw [he]
    simp [tensor,contract,Form.zero]
  | cons s l ih =>
    rw [List.map_cons,tensor_cons,ih]
    have he : tensor (s::l) = (fun x y z => s.w z * s.v y * s.u x + tensor l x y z) := rfl
    rw [he]
    simp only [contract,linear_end,linear_mid,Form.lin,onForms]

/-- Same split with arbitrary linear functionals supplied directly. -/
theorem split_forms {t : Nat} (l : List (Term A B C)) (a : I → Form A) (b : J → Form B)
    (z₀ : Form C) (x₀ : Form A) (y : P → Form B) (z : Q → Form C)
    (h : Cost t (block (contract (tensor l)) a b z)) :
    ∃ m p, m + p ≤ l.length + t ∧ Cost m (fun i j => contract (tensor l) (a i) (b j) z₀) ∧
      Cost p (fun i k => contract (tensor l) x₀ (y i) (z k)) := by
  rw [← tensor_forms] at h
  simpa only [tensor_forms,List.length_map] using split_cost (l.map onForms) a b z₀ x₀ y z h

/-- With finite index types `Fin m` and `Fin p` this yields m+p ≤ r+t. -/
theorem diagonal_forms {t : Nat} (l : List (Term A B C)) (a : I → Form A) (b : I → Form B)
    (z₀ : Form C) (x₀ : Form A) (y : Q → Form B) (z : Q → Form C)
    (h : Cost t (block (contract (tensor l)) a b z))
    (is : List I) (qs : List Q) (hi : is.Nodup) (hq : qs.Nodup)
    (hm : ∀ i ∈ is, ∀ j ∈ is, contract (tensor l) (a i) (b j) z₀ ≠ 0 ↔ i = j)
    (hp : ∀ i ∈ qs, ∀ j ∈ qs, contract (tensor l) x₀ (y i) (z j) ≠ 0 ↔ i = j) :
    is.length + qs.length ≤ l.length + t := by
  obtain ⟨u,v,huv,hu,hv⟩ := split_forms l a b z₀ x₀ y z h
  exact Nat.le_trans (Nat.add_le_add (diagonal_cost is hi hm u hu) (diagonal_cost qs hq hp v hv)) huv

#print axioms split_forms
#print axioms diagonal_forms

end RKFLimit.ZeroBlock
