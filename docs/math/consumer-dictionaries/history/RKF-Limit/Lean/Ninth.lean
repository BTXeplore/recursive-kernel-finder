import Simultaneous
import Concrete
import Triangle
import Subsets

open LocalBlocks (Integral pert)
namespace RKFLimit
open Concrete
variable {V : Type} [DecidableEq V]

def domain (vs : List V) (hd : vs.Nodup) :=
  Concrete.family vs hd (enumSets true vs 10)
    (enumSets_unique true hd 10) (enumSets_complete true vs 10)

theorem edge_bound {α Row : Type} [DecidableEq α] [DecidableEq Row]
    (K : Family α Row V)
    (F : Integral α) (G : V → Integral α) (l : List (Product α V))
    (hD : liftSlice Product.d l = pert K.D F)
    (hM : ∀ a, liftSlice (fun p => p.w a) l = pert (K.M a) (G a))
    (rows : List Row) (hr : rows.Nodup)
    (edges : List (V × V)) (hd : edges.Nodup)
    (sep : ∀ e ∈ edges, e.1 ≠ e.2)
    (cover : ∀ i ∈ rows, ∃ t : Triangle V, Supported edges (fun i a => K.inc i a) i t) :
    rows.length ≤ edges.length * (4*(l.length-K.enum.length)) := by
  classical
  have hn := K.lengthAll F l hD
  have he := K.glueAll F G l (s:=l.length-K.enum.length) (by omega) hD hM
  let f := fun e : V × V => if h : e.1 ≠ e.2 then Classical.choose (he e.1 e.2 h)
    else (⟨fun _ _ => 0,fun _ => .off α,fun _ => .off α,fun _ => .off α,
      fun _ => .off α,fun _ => .neither⟩ : Frame α Row)
  apply triangle_bound rows hr edges hd (fun i a => K.inc i a) cover (K.E G) f
  · intro e h
    unfold f
    rw [dite_eq_left (sep e h)]
    exact (Classical.choose_spec (he _ _ (sep e h))).1
  · intro e h
    unfold f
    rw [dite_eq_left (sep e h)]
    exact (Classical.choose_spec (he _ _ (sep e h))).2

theorem cover_all (vs : List V) (hd : vs.Nodup) (i : Eleven vs) :
    ∃ t : Triangle V, Supported (pairs vs) (fun i a => (domain vs hd).inc i a) i t := by
  obtain ⟨w,hw,hle⟩ := i
  match w with
  | [] | [_] | [_,_] => simp at hle
  | a :: b :: c :: tl =>
    refine ⟨⟨a,b,c⟩,?_,?_,?_,?_,?_,?_⟩
    · exact decide_eq_true (show a ∈ a::b::c::tl by simp)
    · exact decide_eq_true (show b ∈ a::b::c::tl by simp)
    · exact decide_eq_true (show c ∈ a::b::c::tl by simp)
    · apply pair_mem.mpr
      exact List.Sublist.trans (.cons_cons _ (.cons_cons _ (List.nil_sublist _))) hw
    · apply pair_mem.mpr
      exact List.Sublist.trans (.cons_cons _ (.cons _ (.cons_cons _ (List.nil_sublist _)))) hw
    · apply pair_mem.mpr
      exact List.Sublist.trans (.cons _ (.cons_cons _ (.cons_cons _ (List.nil_sublist _)))) hw

/-- Unconditional over rational decompositions of the specified lifted slices.
No symmetry or support assumptions on the terms or errors. -/
theorem ninth_count (vs : List V) (hd : vs.Nodup) (F : Integral (Small vs))
    (G : V → Integral (Small vs)) (l : List (Product (Small vs) V))
    (hD : liftSlice Product.d l = pert (domain vs hd).D F)
    (hM : ∀ a, liftSlice (fun p => p.w a) l = pert ((domain vs hd).M a) (G a)) :
    ways true vs.length 10 ≤ l.length ∧
    binom vs.length 11 ≤ binom vs.length 2 * (4*(l.length - ways true vs.length 10)) := by
  have sep : ∀ e ∈ pairs vs, e.1 ≠ e.2 := by
    rintro ⟨a,b⟩ he
    have h := hd.sublist (pair_mem.mp he)
    simpa using h
  have h := edge_bound (domain vs hd) F G l hD hM
    (enumSets false vs 11) (enumSets_unique false hd 11) (pairs vs)
    (pairs_unique hd) sep (fun i _ => cover_all vs hd i)
  have e : (domain vs hd).enum.length = ways true vs.length 10 := enumSets_length true vs 10
  have hn := (domain vs hd).lengthAll F l hD
  rw [e] at hn
  rw [e, pairs_length] at h
  exact ⟨hn, Nat.le_trans (Nat.le_of_eq (enumSets_length false vs 11).symm) h⟩

#print axioms ninth_count
end RKFLimit
