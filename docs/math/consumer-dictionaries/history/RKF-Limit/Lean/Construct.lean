import SliceRank
import LocalBlocks

/-!
From a list of shared rank-one terms to the skew flattening witness.
Only the row axis changes basis. If B is the inverse of D, the three
new block rows have coefficients (0, -B, 0), (B, 0, 0), (-NB, MB, -I).
They yield two identity pivots and lower row (0, 0, MBN - NBM).
-/
open LocalBlocks (Square total total_mul total_add total_zero total_ite tri tri_add_right
  tri_scale_right Inverse)
namespace RKFLimit

/-- Three slices share u and v. The first coefficient may vanish. -/
structure SharedTerm (α : Type) where
  u : α → Rat
  v : α → Rat
  a : Rat
  b : Rat
  c : Rat

variable {α : Type}

def sharedSlice (w : SharedTerm α → Rat) (l : List (SharedTerm α)) : Square α :=
  fun i j => (l.map fun t => w t * t.v j * t.u i).sum

/-- The two pivot groups and the surviving group. -/
inductive Layer (α : Type) where
  | fst (i : α) | snd (i : α) | last (i : α)
  deriving DecidableEq

namespace Construct
open Layer

def pivots (L : List α) : List (Layer α) := L.map fst ++ L.map snd

theorem pivots_size (L : List α) : (pivots L).length = 2 * L.length := by
  simp [pivots]
  omega

theorem pivots_unique {L : List α} (hn : L.Nodup) : (pivots L).Nodup := by
  unfold pivots
  rw [List.nodup_append]
  refine ⟨?_, ?_, ?_⟩
  · apply List.pairwise_map.mpr
    exact List.Pairwise.imp (by intros; simp_all) hn
  · apply List.pairwise_map.mpr
    exact List.Pairwise.imp (by intros; simp_all) hn
  · intro x hx y hy
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hx
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp hy
    simp

theorem mem_pivots {L : List α} {x : Layer α} (h : x ∈ pivots L) :
    (∃ i ∈ L, x = fst i) ∨ (∃ i ∈ L, x = snd i) := by
  rcases List.mem_append.mp h with h|h
  · obtain ⟨i,hi,rfl⟩ := List.mem_map.mp h
    exact .inl ⟨i,hi,rfl⟩
  · obtain ⟨i,hi,rfl⟩ := List.mem_map.mp h
    exact .inr ⟨i,hi,rfl⟩

def applyRow (L : List α) (B M N : Square α) (r : Fin 3) (x : Layer α)
    (u : α → Rat) : Rat :=
  match x, r with
  | .fst i, 1 => -total L (fun k => B i k * u k)
  | .snd i, 0 => total L (fun k => B i k * u k)
  | .last i, 0 => -tri L (N i) B u
  | .last i, 1 => tri L (M i) B u
  | .last i, 2 => -u i
  | _, _ => 0

def applyCol (v : α → Rat) (r : Fin 3) (x : Layer α) : Rat :=
  match x, r with
  | .fst i, 0 | .snd i, 1 | .last i, 2 => v i
  | _, _ => 0

def transform (L : List α) (B M N : Square α) (t : SharedTerm α) : SkewTerm (Layer α) :=
  ⟨t.a,t.b,t.c,fun r x => applyRow L B M N r x t.u,applyCol t.v⟩

theorem applyRow_lin (L : List α) (B M N : Square α) (r : Fin 3) (x : Layer α)
    (c : Rat) (u v : α → Rat) :
    applyRow L B M N r x (fun k => c * u k + v k) =
      c * applyRow L B M N r x u + applyRow L B M N r x v := by
  have aux (i : α) : total L (fun k => B i k * (c * u k + v k)) =
      c * total L (fun k => B i k * u k) + total L (fun k => B i k * v k) := by
    rw [← total_mul, ← total_add]
    congr 1
    funext k
    grind
  match x,r with
  | .fst _, 0 | .fst _, 1 | .fst _, 2 | .snd _, 0 | .snd _, 1 | .snd _, 2
  | .last _, 0 | .last _, 1 | .last _, 2 =>
    simp only [applyRow, aux, tri_add_right, tri_scale_right] <;> grind

theorem applyRow_zero (L : List α) (B M N : Square α) (r : Fin 3) (x : Layer α) :
    applyRow L B M N r x (fun _ => 0) = 0 := by
  have h := applyRow_lin L B M N r x 1 (fun _ => 0) (fun _ => 0)
  simp only [Rat.one_mul, Rat.zero_add] at h
  grind


/-- Evaluate a transformed block entry directly on the three slices. -/
def reduced (L : List α) (B M N D U V : Square α) (x y : Layer α) : Rat :=
  match y with
  | .fst j => -applyRow L B M N 1 x (fun k => D k j) -
               applyRow L B M N 2 x (fun k => U k j)
  | .snd j =>  applyRow L B M N 0 x (fun k => D k j) -
               applyRow L B M N 2 x (fun k => V k j)
  | .last j => applyRow L B M N 0 x (fun k => U k j) +
               applyRow L B M N 1 x (fun k => V k j)

theorem skew_cons (t : SkewTerm α) (l : List (SkewTerm α)) (i j : α) :
    skew (t::l) i j = t.entry i j + skew l i j := rfl

theorem slice_cons (w : SharedTerm α → Rat) (t : SharedTerm α) (l : List (SharedTerm α)) :
    sharedSlice w (t::l) = fun i j => w t * t.v j * t.u i + sharedSlice w l i j := rfl

theorem aggregate (L : List α) (B M N : Square α) (l : List (SharedTerm α))
    (x y : Layer α) :
    skew (l.map (transform L B M N)) x y =
      reduced L B M N (sharedSlice SharedTerm.a l) (sharedSlice SharedTerm.b l)
        (sharedSlice SharedTerm.c l) x y := by
  induction l with
  | nil =>
    cases y <;> simp only [List.map_nil, reduced, sharedSlice, skew, List.sum_nil,
      applyRow_zero] <;> grind
  | cons t l ih =>
    rw [List.map_cons, skew_cons, ih, slice_cons, slice_cons, slice_cons]
    cases y <;> simp only [reduced, applyRow_lin, SkewTerm.entry, transform, applyCol] <;> grind

theorem skew_eq {L : List α} {B M N D : Square α} {l : List (SharedTerm α)}
    (hD : sharedSlice SharedTerm.a l = D)
    (hM : sharedSlice SharedTerm.b l = M)
    (hN : sharedSlice SharedTerm.c l = N) (x y : Layer α) :
    skew (l.map (transform L B M N)) x y = reduced L B M N D M N x y := by
  rw [aggregate, hD, hM, hN]

theorem BD [DecidableEq α] {L : List α} {D B : Square α}
    (hn : L.Nodup) (h : Inverse L D B) {i : α} (hi : i ∈ L) (j : α) :
    total L (fun k => B i k * D k j) = if i=j then 1 else 0 := by
  have e := h.2 j (fun k => if i=k then 1 else 0)
  unfold tri at e
  let v := fun r => total L (fun k => B r k * D k j)
  have p : (fun r => (if i=r then 1 else 0) * v r) =
      (fun r => if r=i then v r else 0) := by funext; split <;> grind
  change total L (fun r => (if i=r then 1 else 0) * v r) = _ at e
  rw [p,total_ite L hn i v,ite_eq_left hi] at e
  exact e


theorem diagonal [DecidableEq α] {L : List α} {D B : Square α}
    (hn : L.Nodup) (h : Inverse L D B) (M N : Square α)
    (x : Layer α) (hx : x ∈ pivots L) (y : Layer α) (hy : y ∈ pivots L) :
    reduced L B M N D M N x y = if x=y then 1 else 0 := by
  rcases mem_pivots hx with ⟨i,hi,rfl⟩ | ⟨i,hi,rfl⟩ <;>
    rcases mem_pivots hy with ⟨j,hj,rfl⟩ | ⟨j,hj,rfl⟩ <;>
    simp [reduced, applyRow, BD hn h hi] <;> grind

theorem cross {L : List α} {D B : Square α} (h : Inverse L D B) (M N : Square α)
    (x : Layer α) (hx : x ∈ pivots L) (i : α) :
    reduced L B M N D M N (last i) x = 0 := by
  rcases mem_pivots hx with ⟨j,_,rfl⟩ | ⟨j,_,rfl⟩ <;>
    simp only [reduced,applyRow,h.2] <;> grind

theorem remaining (L : List α) (D B M N : Square α) (i j : α) :
    reduced L B M N D M N (last i) (last j) = LocalBlocks.comm L M B N i j := by
  simp only [reduced,applyRow,LocalBlocks.comm]
  grind

end Construct

open Construct

/-- Explicit normal form from the shared list. No nonvanishing hypothesis is
imposed on any individual coefficient or on the two non-pivot slices. -/
def sharedNormalForm [DecidableEq α] {L : List α} {B M N D : Square α}
    (hn : L.Nodup) (hI : Inverse L D B) (l : List (SharedTerm α))
    {s : Nat} (hc : l.length = L.length + s)
    (hD : sharedSlice SharedTerm.a l = D)
    (hM : sharedSlice SharedTerm.b l = M)
    (hN : sharedSlice SharedTerm.c l = N) :
    NormalForm (Layer α) α L.length s (LocalBlocks.comm L M B N) where
  terms := l.map (transform L B M N)
  count := by rw [List.length_map,hc]
  pivots := pivots L
  size := pivots_size L
  unique := pivots_unique hn
  row := Layer.last
  col := Layer.last
  diag := by
    intro x hx y hy
    rw [skew_eq hD hM hN]
    exact diagonal hn hI M N x hx y hy
  cross := by
    intro x hx i
    rw [skew_eq hD hM hN]
    exact cross hI M N x hx i
  block := by
    intro i j
    rw [skew_eq hD hM hN]
    exact remaining L D B M N i j

theorem sharedCommCost [DecidableEq α] {L : List α} {B M N D : Square α}
    (hn : L.Nodup) (hI : Inverse L D B) (l : List (SharedTerm α))
    {s : Nat} (hc : l.length = L.length + s)
    (hD : sharedSlice SharedTerm.a l = D)
    (hM : sharedSlice SharedTerm.b l = M)
    (hN : sharedSlice SharedTerm.c l = N) :
    Cost (2*s) (LocalBlocks.comm L M B N) :=
  (sharedNormalForm hn hI l hc hD hM hN).bound

/-- The same two pivot groups prove that the list has at least n terms,
so the surplus can be defined by natural subtraction without an assumption. -/
theorem sharedLength [DecidableEq α] {L : List α} {B M N D : Square α}
    (hn : L.Nodup) (hI : Inverse L D B) (l : List (SharedTerm α))
    (hD : sharedSlice SharedTerm.a l = D)
    (hM : sharedSlice SharedTerm.b l = M)
    (hN : sharedSlice SharedTerm.c l = N) :
    L.length ≤ l.length := by
  have h := skewCost (l.map (transform L B M N))
  have hd : ∀ x ∈ pivots L, ∀ y ∈ pivots L,
      skew (l.map (transform L B M N)) x y = if x=y then 1 else 0 := by
    intro x hx y hy
    rw [skew_eq hD hM hN]
    exact diagonal hn hI M N x hx y hy
  have hx : ∀ x ∈ pivots L, ∀ i, skew (l.map (transform L B M N)) (.last i) x = 0 := by
    intro x hx i
    rw [skew_eq hD hM hN]
    exact cross hI M N x hx i
  obtain ⟨t,eq,_⟩ := deflate (pivots L) (pivots_unique hn) Layer.last Layer.last h hd hx
  rw [List.length_map, pivots_size] at eq
  omega

theorem sharedSurplus [DecidableEq α] {L : List α} {B M N D : Square α}
    (hn : L.Nodup) (hI : Inverse L D B) (l : List (SharedTerm α))
    (hD : sharedSlice SharedTerm.a l = D)
    (hM : sharedSlice SharedTerm.b l = M)
    (hN : sharedSlice SharedTerm.c l = N) :
    L.length ≤ l.length ∧
      Cost (2*(l.length - L.length)) (LocalBlocks.comm L M B N) := by
  have h := sharedLength hn hI l hD hM hN
  exact ⟨h, sharedCommCost hn hI l (by omega) hD hM hN⟩

#print axioms sharedSurplus
#print axioms sharedNormalForm
#print axioms sharedCommCost
end RKFLimit
