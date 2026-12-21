import ZeroBlock
import Subsets

/-!
# A fixed rational lift and arbitrary masks

We count the two chosen minors in the Boolean ball.  The proof for the
fixed lift uses only its two empty-slice minors and one exact zero block.
No hypothesis is made on the remaining entries.
-/
namespace RKFLimit.ZeroBlock
open Restrict
variable {α V : Type}

abbrev Selected (p : α → Bool) := {i : α // p i}

def selectedList (L : List α) (p : α → Bool) : List (Selected p) :=
  (L.filter p).attachWith _ (fun _ h => (List.mem_filter.mp h).2)

theorem selected_length (L : List α) (p : α → Bool) :
    (selectedList L p).length = L.countP p := by
  rw [selectedList,List.length_attachWith,List.countP_eq_length_filter]

theorem selected_unique {L : List α} (hd : L.Nodup) (p : α → Bool) :
    (selectedList L p).Nodup :=
  attach_nodup (hd.sublist List.filter_sublist) _

/-- Two independently selected principal minors. In the common block,
each column is an entire matrix on the first mask. -/
def maskedBlock (T : α → α → α → Rat) (H Z : α → Bool) :
    Mat (Selected H × Selected H) (Selected Z) :=
  block T Subtype.val Subtype.val Subtype.val

theorem masked_defect {t : Nat} (l : List (Term α α α)) (e : α) (L : List α) (hd : L.Nodup)
    (H Z : α → Bool) (h : Cost t (maskedBlock (tensor l) H Z))
    (h₁ : ∀ i j, H i → H j → (tensor l i j e ≠ 0 ↔ i = j))
    (h₂ : ∀ i j, Z i → Z j → (tensor l e i j ≠ 0 ↔ i = j)) :
    L.countP H + L.countP Z ≤ l.length + t := by
  rw [← selected_length,← selected_length]
  apply diagonal_defect l Subtype.val Subtype.val e e Subtype.val Subtype.val h
    _ _ (selected_unique hd H) (selected_unique hd Z)
  · intro i _ j _
    rw [h₁ _ _ i.property j.property]
    exact ⟨Subtype.ext,congrArg Subtype.val⟩
  · intro i _ j _
    rw [h₂ _ _ i.property j.property]
    exact ⟨Subtype.ext,congrArg Subtype.val⟩

/-- Distinct ordered sublists of size at most d. -/
abbrev Ball (vs : List V) (d : Nat) := {s : List V // good true vs d s}

def empty (vs : List V) (d : Nat) : Ball vs d :=
  ⟨[],List.nil_sublist _,Nat.zero_le d⟩

variable {vs : List V} {d : Nat}

def above (u : Nat) (s : Ball vs d) : Bool := decide (u < s.val.length)

private theorem count_low (hd : vs.Nodup) {u : Nat} (hu : u ≤ d) :
    (enumSets true vs d).countP (fun i => decide (¬ (above u i = true))) =
      ways true vs.length u := by
  let p := fun i : Ball vs d => decide (¬ (above u i = true))
  let L := ((enumSets true vs d).filter p).map Subtype.val
  have hl : L.Nodup := by
    apply List.pairwise_map.mpr
    apply List.Pairwise.imp _ ((enumSets_unique true hd d).sublist List.filter_sublist)
    intro i j hij he
    exact hij (Subtype.ext he)
  have hm (s : List V) : s ∈ L ↔ s ∈ sets true vs u := by
    rw [sets_mem]
    constructor
    · intro hs
      obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hs
      refine ⟨i.property.1,?_⟩
      have hp := (List.mem_filter.mp hi).2
      simpa [p,above] using hp
    · rintro ⟨hs,h⟩
      have le : s.length ≤ u := h
      let i : Ball vs d := ⟨s,hs,Nat.le_trans le hu⟩
      refine List.mem_map.mpr ⟨i,List.mem_filter.mpr ⟨enumSets_complete true vs d i,?_⟩,rfl⟩
      simp [p,above,i,le]
  have he : L.length = (sets true vs u).length :=
    Nat.le_antisymm (hl.length_le_of_subset fun s hs => (hm s).mp hs)
      ((sets_unique true hd u).length_le_of_subset fun s hs => (hm s).mpr hs)
  rw [sets_length] at he
  rw [List.countP_eq_length_filter,← he,List.length_map]

theorem count_above (hd : vs.Nodup) {u : Nat} (hu : u ≤ d) :
    (enumSets true vs d).countP (above u) + ways true vs.length u = ways true vs.length d := by
  have e := List.length_eq_countP_add_countP (l := enumSets true vs d) (above u)
  rw [enumSets_length,count_low hd hu] at e
  exact e.symm

#print axioms selected_length
#print axioms selected_unique
#print axioms masked_defect
#print axioms count_above

/-- Two strict cutoffs in any Boolean ball. The common block may have
nonzero rank. Both masks are counted with their actual cardinalities. -/
theorem layers_defect (hd : vs.Nodup) {u v t : Nat} (hu : u ≤ d) (hv : v ≤ d)
    (l : List (Term (Ball vs d) (Ball vs d) (Ball vs d)))
    (h : Cost t (maskedBlock (tensor l) (above u) (above v)))
    (h₁ : ∀ i j : Ball vs d, u < i.val.length → u < j.val.length →
      (tensor l i j (empty vs d) ≠ 0 ↔ i = j))
    (h₂ : ∀ i j : Ball vs d, v < i.val.length → v < j.val.length →
      (tensor l (empty vs d) i j ≠ 0 ↔ i = j)) :
    2 * ways true vs.length d - ways true vs.length u - ways true vs.length v ≤ l.length + t := by
  have e := masked_defect l (empty vs d) (enumSets true vs d) (enumSets_unique true hd d)
    (above u) (above v) h
    (fun i j hi hj => h₁ i j (of_decide_eq_true hi) (of_decide_eq_true hj))
    (fun i j hi hj => h₂ i j (of_decide_eq_true hi) (of_decide_eq_true hj))
  have cu := count_above hd hu
  have cv := count_above hd hv
  omega

private theorem scale_ne_zero {m : Rat} (hm : m ≠ 0) (w : Nat) : m * (-8)^w ≠ 0 := by
  induction w with
  | zero => simp [hm]
  | succ w ih =>
    rw [Rat.pow_succ]
    grind

/-- The lift with the top two layers against layers 5 through 10.
The two empty-slice formulas are used only on the corresponding minors.
This is a statement about equality over ℚ, including the zero block. -/
theorem fixed_lift [DecidableEq V] (hd : vs.Nodup) (m : Rat) (hm : m ≠ 0)
    (l : List (Term (Ball vs 10) (Ball vs 10) (Ball vs 10)))
    (h₁ : ∀ i j : Ball vs 10, 9 ≤ i.val.length → 9 ≤ j.val.length →
      tensor l i j (empty vs 10) = if i = j then m * (-8)^i.val.length else 0)
    (h₂ : ∀ i j : Ball vs 10, 5 ≤ i.val.length → 5 ≤ j.val.length →
      tensor l (empty vs 10) i j = if i = j then m * (-8)^i.val.length else 0)
    (hz : ∀ i j k : Ball vs 10, 9 ≤ i.val.length → 9 ≤ j.val.length → 5 ≤ k.val.length →
      tensor l i j k = 0) :
    2 * ways true vs.length 10 - ways true vs.length 8 - ways true vs.length 4 ≤ l.length := by
  have h : Cost 0 (maskedBlock (tensor l) (above 8) (above 4)) := by
    apply Cost.eqOf Cost.nil
    funext ij k
    exact hz _ _ _ (of_decide_eq_true ij.1.property)
      (of_decide_eq_true ij.2.property) (of_decide_eq_true k.property)
  apply layers_defect hd (u:=8) (v:=4) (by decide) (by decide) l h
  · intro i j hi hj
    rw [h₁ i j hi hj]
    by_cases e : i = j <;> simp [e,scale_ne_zero hm]
  · intro i j hi hj
    rw [h₂ i j hi hj]
    by_cases e : i = j <;> simp [e,scale_ne_zero hm]

#print axioms layers_defect
#print axioms fixed_lift

end RKFLimit.ZeroBlock
