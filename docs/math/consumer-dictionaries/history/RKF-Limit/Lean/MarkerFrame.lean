import HalfBridge
import MarkerConcrete

/-!
From one pair of completed vectors per retained background to the
polynomial rank bound. The completion data have no edge-dependent vectors.
-/
namespace RKFLimit.Marker.Geometry
open LocalBlocks (Integral)
variable {α Row V I : Type} [DecidableEq α] [DecidableEq Row] [DecidableEq V]
variable {K : Family α Row V} {A B : List V} {r : Nat}

structure Completion (g : Geometry K A B I) (G : V → Integral α) (D : V → α → Int) where
  keep : List I
  unique : keep.Nodup
  cutLeft : I → Prop
  cutRight : I → Prop
  disjoint : ∀ i, cutLeft i → ¬cutRight i
  retained : ∀ i ∈ keep, ¬cutLeft i ∧ ¬cutRight i
  u : I → Combination I
  v : I → Combination I
  L : I → Combination α
  R : I → Combination α
  tailLeft : ∀ i ∈ keep, ∀ t ∈ u i, cutLeft t.2
  tailRight : ∀ j ∈ keep, ∀ t ∈ v j, cutRight t.2
  validLeft : ∀ i ∈ keep, g.Good ((1,i)::u i)
  validRight : ∀ j ∈ keep, g.Good ((1,j)::v j)
  freeLeft : ∀ i ∈ keep, Free K A B (L i)
  freeRight : ∀ j ∈ keep, Free K A B (R j)
  kernelLeft : ∀ i ∈ keep, g.KernelX (err G D) ((1,i)::u i) (L i)
  kernelRight : ∀ j ∈ keep, g.KernelY (err G D) ((1,j)::v j) (R j)
  active : ∀ i ∈ keep, ∃ a ∈ A, ∃ b ∈ B, D a (g.P b i) % 2 = D b (g.P a i) % 2

variable {g : Geometry K A B I} {D : V → α → Int} {d : Lift K r}

def Completion.frame (w : Completion g d.G D) : Frame d D A B I where
  ha := g.nodupA
  hb := g.nodupB
  apart := g.separate
  keep := w.keep
  hd := w.unique
  x i := g.x ((1,i)::w.u i) (w.L i)
  y j := g.y ((1,j)::w.v j) (w.R j)
  label := g.T
  inj := by
    intro a ha b hb i hi j hj
    exact g.t_inj ha hb (w.validLeft i hi (1,i) (by simp)) (w.validRight j hj (1,j) (by simp))
  cell := by
    intro a ha b hb i hi j hj
    have hc := cross_of_disjoint w.cutLeft w.cutRight (w.retained i hi).2
      (w.retained j hj).1 w.disjoint (w.tailLeft i hi) (w.tailRight j hj)
    exact g.cell ha hb (w.validLeft i hi) (w.validRight j hj)
      (w.freeLeft i hi) (w.freeRight j hj) hc (w.kernelLeft i hi) (w.kernelRight j hj)
  active := by
    intro i hi
    obtain ⟨a,ha,b,hb,e⟩ := w.active i hi
    have vi : g.valid i := w.validLeft i hi (1,i) (by simp)
    obtain ⟨_,_,ep,eq,_⟩ := g.mark a ha b hb i vi
    refine ⟨a,ha,b,hb,?_⟩
    rw [eq,ep]
    exact e

theorem Completion.bound (w : Completion g d.G D) :
    w.keep.length ≤ 2*(r-K.enum.length) := (w.frame (d:=d)).rank

#print axioms Completion.frame
#print axioms Completion.bound
def frame (g : Geometry K A B I) (d : Lift K r) (D : V → α → Int)
    (w : Completion g d.G D) : Frame d D A B I := w.frame (d:=d)

end RKFLimit.Marker.Geometry


namespace RKFLimit.Marker
open LocalBlocks (Integral)
open Average Concrete

variable {α Row V I : Type} [DecidableEq α] [DecidableEq Row] [DecidableEq V]
variable {K : Family α Row V} {A B : List V} {r : Nat}

namespace Geometry

/-- A single side of the constrained solve. Its pivots need not be active.
The two sides are only coupled by the requirement of disjoint pivot lists. -/
structure Solved (g : Geometry K A B I) (kernel : Combination I → Combination α → Prop)
    (pivots : List I) (i : I) where
  tail : Combination I
  correction : Combination α
  supported : ∀ j ∈ tail, j.2 ∈ pivots
  valid : g.Good ((1,i)::tail)
  free : Free K A B correction
  solved : kernel ((1,i)::tail) correction

structure PivotData (g : Geometry K A B I) (G : V → Integral α) (D : V → α → Int)
    (hits : List I) (x y : Nat) where
  left : List I
  right : List I
  cardLeft : left.length ≤ x
  cardRight : right.length ≤ y
  apart : ∀ i ∈ left, i ∉ right
  solveLeft : ∀ i ∈ hits, i ∉ left → i ∉ right →
    Nonempty (Solved g (g.KernelX (err G D)) left i)
  solveRight : ∀ i ∈ hits, i ∉ left → i ∉ right →
    Nonempty (Solved g (g.KernelY (err G D)) right i)

variable {g : Geometry K A B I} {D : V → α → Int} {G : V → Integral α}
variable {hits : List I} {x y : Nat} [DecidableEq I]

namespace PivotData
variable (p : PivotData g G D hits x y)

def keep : List I := hits.filter fun i => decide (i ∉ p.left ∧ i ∉ p.right)

theorem mem_keep (i : I) :
    i ∈ p.keep ↔ i ∈ hits ∧ i ∉ p.left ∧ i ∉ p.right := by
  simp [keep]

theorem count (hn : hits.Nodup) : hits.length ≤ p.keep.length + (x+y) := by
  have sub : hits ⊆ p.keep ++ (p.left ++ p.right) := by
    intro i hi
    simp only [List.mem_append,p.mem_keep,hi]
    grind
  have h := hn.length_le_of_subset sub
  rw [List.length_append,List.length_append] at h
  exact Nat.le_trans h (Nat.add_le_add_left (Nat.add_le_add p.cardLeft p.cardRight) _)

noncomputable def lsol (i : I) (h : i ∈ p.keep) :
    Solved g (g.KernelX (err G D)) p.left i :=
  Classical.choice (p.solveLeft i ((p.mem_keep i).mp h).1
    ((p.mem_keep i).mp h).2.1 ((p.mem_keep i).mp h).2.2)

noncomputable def rsol (i : I) (h : i ∈ p.keep) :
    Solved g (g.KernelY (err G D)) p.right i :=
  Classical.choice (p.solveRight i ((p.mem_keep i).mp h).1
    ((p.mem_keep i).mp h).2.1 ((p.mem_keep i).mp h).2.2)

noncomputable def complete (hn : hits.Nodup)
    (active : ∀ i ∈ hits, ∃ a ∈ A, ∃ b ∈ B, D a (g.P b i) % 2 = D b (g.P a i) % 2) :
    Completion g G D where
  keep := p.keep
  unique := hn.sublist List.filter_sublist
  cutLeft i := i ∈ p.left
  cutRight i := i ∈ p.right
  disjoint := p.apart
  retained := fun i hi => ((p.mem_keep i).mp hi).2
  u i := if h : i ∈ p.keep then (p.lsol i h).tail else []
  v j := if h : j ∈ p.keep then (p.rsol j h).tail else []
  L i := if h : i ∈ p.keep then (p.lsol i h).correction else []
  R j := if h : j ∈ p.keep then (p.rsol j h).correction else []
  tailLeft := by intro i hi; simpa only [dite_eq_left hi] using (p.lsol i hi).supported
  tailRight := by intro j hj; simpa only [dite_eq_left hj] using (p.rsol j hj).supported
  validLeft := by intro i hi; simpa only [dite_eq_left hi] using (p.lsol i hi).valid
  validRight := by intro j hj; simpa only [dite_eq_left hj] using (p.rsol j hj).valid
  freeLeft := by intro i hi; simpa only [dite_eq_left hi] using (p.lsol i hi).free
  freeRight := by intro j hj; simpa only [dite_eq_left hj] using (p.rsol j hj).free
  kernelLeft := by intro i hi; simpa only [dite_eq_left hi] using (p.lsol i hi).solved
  kernelRight := by intro j hj; simpa only [dite_eq_left hj] using (p.rsol j hj).solved
  active := fun i hi => active i ((p.mem_keep i).mp hi).1
end PivotData


theorem frames {d : Lift K r} (hn : hits.Nodup)
    (active : ∀ i ∈ hits, ∃ a ∈ A, ∃ b ∈ B, D a (g.P b i) % 2 = D b (g.P a i) % 2)
    (p : PivotData g d.G D hits x y) :
    ∃ f : Frame d D A B I, hits.length ≤ f.keep.length + (x+y) :=
  ⟨g.frame d D (p.complete hn active),p.count hn⟩

end Geometry

def hitList (vs marks : List V) (hit : List V → Bool) : List (List V) :=
  (sets false vs 9).filter fun i => !(marks.any fun a => decide (a ∈ i)) && hit i

theorem hitList_unique {vs : List V} (hd : vs.Nodup) (marks : List V) (hit : List V → Bool) :
    (hitList vs marks hit).Nodup := (sets_unique false hd 9).sublist List.filter_sublist

theorem hitList_length (vs marks : List V) (hit : List V → Bool) :
    (hitList vs marks hit).length = hitRows vs marks hit :=
  List.countP_eq_length_filter.symm

theorem hitList_valid {vs : List V} {hit : List V → Bool}
    {i : List V} (hi : i ∈ hitList vs (A ++ B) hit) : ValidNine vs A B i ∧ hit i := by
  obtain ⟨hm,he⟩ := List.mem_filter.mp hi
  obtain ⟨hs,hw⟩ := (sets_mem false vs 9 i).mp hm
  simp only [Bool.and_eq_true,Bool.not_eq_true'] at he
  have hn := List.any_eq_false.mp he.1
  exact ⟨⟨hs,hw,fun a ha h => hn a (by simp [ha]) (decide_eq_true h),
    fun b hb h => hn b (by simp [hb]) (decide_eq_true h)⟩,he.2⟩

/-- A per-trial interface to the frames field of Sampling. No frame,
rank certificate or count of retained rows is an input. -/
theorem sampling_frame {k x y : Nat} (hk : 11 ≤ k) (d : Lift (standard k) r)
    (D : Fin k → Small (List.finRange k) → Int)
    (A B : List (Fin k)) (hu : A.Nodup) (hv : B.Nodup) (sep : ∀ a ∈ A, ∀ b ∈ B, a ≠ b)
    (hit : List (Fin k) → Bool)
    (active : ∀ i, ValidNine (List.finRange k) A B i → hit i →
      ∃ a ∈ A, ∃ b ∈ B, D a (oneMark (List.finRange k) b i) % 2 =
        D b (oneMark (List.finRange k) a i) % 2)
    (p : Geometry.PivotData (finGeometry hk A B hu hv sep) d.G D
      (hitList (List.finRange k) (A ++ B) hit) x y) :
    ∃ f : Frame d D A B (List (Fin k)),
      hitRows (List.finRange k) (A ++ B) hit ≤ f.keep.length + (x+y) := by
  rw [← hitList_length]
  apply Geometry.frames (hitList_unique (List.nodup_finRange k) _ _) _ p
  intro i hi
  exact active i (hitList_valid hi).1 (hitList_valid hi).2

#print axioms Geometry.frames
#print axioms sampling_frame



namespace Geometry
variable {g : Geometry K A B I} {kernel : Combination I → Combination α → Prop}

/-- A pivot is recorded only when the preceding pivots cannot supply a
tail for that row. No common choice of pivots on the two sides is needed. -/
inductive Independent (g : Geometry K A B I)
    (kernel : Combination I → Combination α → Prop) : List I → Prop
  | nil : Independent g kernel []
  | step {i : I} {p : List I} (prev : Independent g kernel p)
      (blocked : ¬Nonempty (Solved g kernel p i)) : Independent g kernel (i::p)

/-- A one-sided dimension bound stated on the failures of a constrained solve. -/
def LossBound (g : Geometry K A B I) (kernel : Combination I → Combination α → Prop)
    (hits : List I) (n : Nat) : Prop :=
  ∀ p : List I, p ⊆ hits → p.Nodup → Independent g kernel p → p.length ≤ n

theorem greedy (g : Geometry K A B I) (kernel : Combination I → Combination α → Prop)
    (rows : List I) (hn : rows.Nodup) :
    ∃ p : List I, p ⊆ rows ∧ p.Nodup ∧ Independent g kernel p ∧
      ∀ i ∈ rows, i ∉ p → Nonempty (Solved g kernel p i) := by
  classical
  induction rows with
  | nil => exact ⟨[],by simp,by simp,.nil,by simp⟩
  | cons i l ih =>
    obtain ⟨hi,hl⟩ := List.nodup_cons.mp hn
    obtain ⟨p,hs,hp,ind,solve⟩ := ih hl
    by_cases h : Nonempty (Solved g kernel p i)
    · refine ⟨p, fun {_} hx => List.mem_cons_of_mem _ (hs hx),hp,ind,?_⟩
      intro j hj ne
      rcases List.mem_cons.mp hj with rfl|hj
      · exact h
      · exact solve j hj ne
    · refine ⟨i::p,List.cons_subset_cons i hs,
        List.nodup_cons.mpr ⟨fun e => hi (hs e),hp⟩,.step ind h,?_⟩
      intro j hj ne
      have nj : j ∉ p := fun e => ne (List.mem_cons_of_mem _ e)
      have inl : j ∈ l := (List.mem_cons.mp hj).resolve_left
        (fun e => ne (List.mem_cons.mpr (.inl e)))
      obtain ⟨w⟩ := solve j inl nj
      exact ⟨⟨w.tail,w.correction,fun t ht => List.mem_cons_of_mem _ (w.supported t ht),
        w.valid,w.free,w.solved⟩⟩

theorem disjoint_pivots [DecidableEq I] {G : V → Integral α} {D : V → α → Int}
    {hits : List I} {x y : Nat} (hn : hits.Nodup)
    (hx : g.LossBound (g.KernelX (err G D)) hits x)
    (hy : g.LossBound (g.KernelY (err G D)) hits y) :
    Nonempty (PivotData g G D hits x y) := by
  obtain ⟨p,hp,np,ip,sp⟩ := g.greedy (g.KernelX (err G D)) hits hn
  let rest := hits.filter fun i => decide (i ∉ p)
  have sub : rest ⊆ hits := List.filter_sublist.subset
  obtain ⟨q,hq,nq,iq,sq⟩ := g.greedy (g.KernelY (err G D)) rest
    (hn.sublist List.filter_sublist)
  refine ⟨⟨p,q,hx p hp np ip,hy q (fun {_} e => sub (hq e)) nq iq,?_,?_,?_⟩⟩
  · intro i hpi hqi
    exact (of_decide_eq_true (List.mem_filter.mp (hq hqi)).2) hpi
  · exact fun i hi hpi _ => sp i hi hpi
  · intro i hi hpi hqi
    exact sq i (List.mem_filter.mpr ⟨hi,decide_eq_true hpi⟩) hqi

end Geometry

theorem sampling_frame_of_losses {k x y : Nat} (hk : 11 ≤ k) (d : Lift (standard k) r)
    (D : Fin k → Small (List.finRange k) → Int)
    (A B : List (Fin k)) (hu : A.Nodup) (hv : B.Nodup) (sep : ∀ a ∈ A, ∀ b ∈ B, a ≠ b)
    (hit : List (Fin k) → Bool)
    (active : ∀ i, ValidNine (List.finRange k) A B i → hit i →
      ∃ a ∈ A, ∃ b ∈ B, D a (oneMark (List.finRange k) b i) % 2 =
        D b (oneMark (List.finRange k) a i) % 2)
    (hx : let g := finGeometry hk A B hu hv sep
          g.LossBound (g.KernelX (err d.G D)) (hitList (List.finRange k) (A ++ B) hit) x)
    (hy : let g := finGeometry hk A B hu hv sep
          g.LossBound (g.KernelY (err d.G D)) (hitList (List.finRange k) (A ++ B) hit) y) :
    ∃ f : Frame d D A B (List (Fin k)),
      hitRows (List.finRange k) (A ++ B) hit ≤ f.keep.length + (x+y) := by
  obtain ⟨p⟩ := Geometry.disjoint_pivots (hitList_unique (List.nodup_finRange k) _ _) hx hy
  exact sampling_frame hk d D A B hu hv sep hit active p

#print axioms sampling_frame_of_losses
end RKFLimit.Marker
