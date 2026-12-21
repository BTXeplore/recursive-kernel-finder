import Ninth

/-!
The bitwise tensor in the transformed basis. The ambient type can contain
other coordinates. Only membership in the supplied list is used.
-/
namespace RKFLimit
open Concrete

/-- Entries of weights zero, one, two and three are 1, 0, -8 and 48. -/
def localBit (i j z : Bool) : Int :=
  match i,j,z with
  | false,false,false => 1
  | true,false,false | false,true,false | false,false,true => 0
  | true,true,false | true,false,true | false,true,true => -8
  | true,true,true => 48

variable {V : Type} [DecidableEq V]

def bitEntry (vs x y z : List V) : Int :=
  (vs.map fun a => localBit (decide (a ∈ x)) (decide (a ∈ y)) (decide (a ∈ z))).prod

omit [DecidableEq V] in
private theorem prod_at_zero {vs : List V} {a : V} (ha : a ∈ vs)
    (f : V → Int) (h : f a = 0) : (vs.map f).prod = 0 := by
  obtain ⟨s,t,rfl⟩ := List.append_of_mem ha
  simp [List.prod_append,h]

omit [DecidableEq V] in
private theorem prod_at_one {vs : List V} (hd : vs.Nodup) {a : V} (ha : a ∈ vs)
    (f g : V → Int) (c : Int) (he : f a = c * g a)
    (h : ∀ b, b ≠ a → f b = g b) : (vs.map f).prod = c * (vs.map g).prod := by
  obtain ⟨s,t,rfl⟩ := List.append_of_mem ha
  obtain ⟨_,ht,hs⟩ := List.nodup_append.mp hd
  have es : s.map f = s.map g := List.map_congr_left fun b hb =>
    h b (hs b hb a (by simp))
  have et : t.map f = t.map g := by
    apply List.map_congr_left
    intro b hb
    apply h
    intro e
    subst b
    exact (List.nodup_cons.mp ht).1 hb
  simp only [List.map_append,List.map_cons,List.prod_append,List.prod_cons,es,et,he]
  grind

private theorem diagonal_prod (vs x : List V) :
    bitEntry vs x x [] = (-8)^((vs.filter fun a => decide (a ∈ x)).length) := by
  induction vs with
  | nil => simp [bitEntry]
  | cons a tl ih =>
    unfold bitEntry at *
    rw [List.map_cons,List.prod_cons,ih]
    by_cases h : a ∈ x
    · simp [h,localBit,Int.pow_succ,Int.mul_comm]
    · simp [h,localBit]

theorem empty_entry (vs : List V) (hd : vs.Nodup) (i j : Small vs) :
    bitEntry vs i.val j.val [] = (domain vs hd).D i j := by
  change _ = if i=j then (-8)^i.val.length else 0
  by_cases e : i=j
  · subst j
    have eq := filter_unique i.property.1 hd (fun a => decide (a ∈ i.val))
      (by intro a _; simp)
    rw [diagonal_prod,eq,ite_eq_left rfl]
  · rw [ite_eq_right e]
    apply Classical.byContradiction
    intro hn
    apply e
    apply Subtype.ext
    apply sublist_ext hd i.property.1 j.property.1
    intro a
    by_cases ha : a ∈ vs
    · by_cases hi : a ∈ i.val <;> by_cases hj : a ∈ j.val <;>
        simp [hi,hj] <;> apply hn <;> unfold bitEntry <;>
        apply prod_at_zero ha <;> simp [hi,hj,localBit]
    · have hi : a ∉ i.val := fun h => ha (i.property.1.subset h)
      have hj : a ∉ j.val := fun h => ha (j.property.1.subset h)
      simp [hi,hj]


theorem bitEntry_symm (vs x y z : List V) : bitEntry vs x y z = bitEntry vs y x z := by
  unfold bitEntry
  apply congrArg List.prod
  apply List.map_congr_left
  intro a _
  cases decide (a ∈ x) <;> cases decide (a ∈ y) <;> cases decide (a ∈ z) <;> rfl

private theorem single_present (vs : List V) (hd : vs.Nodup) (i j : Small vs)
    (a : V) (ha : a ∈ vs) (hi : a ∈ i.val) :
    bitEntry vs i.val j.val [a] = (domain vs hd).M a i j := by
  let K := domain vs hd
  have h : K.has i a := decide_eq_true hi
  rw [K.present h]
  by_cases hj : a ∈ j.val
  · have hne : K.del a i ≠ j := by
      intro e
      have hp : K.has j a := decide_eq_true hj
      have hn := K.hasDel h a
      rw [e,hp] at hn
      simp at hn
    have hz : K.D (K.del a i) j = 0 := ite_eq_right hne
    rw [hz, show K.D i j = bitEntry vs i.val j.val [] from (empty_entry vs hd i j).symm,
      Int.mul_zero, Int.zero_sub, ← Int.neg_mul]
    unfold bitEntry
    apply prod_at_one hd ha
    · simp [hi,hj,localBit]
    · intro b hb
      simp [hb]
  · have hne : i ≠ j := by intro e; subst j; contradiction
    have hz : K.D i j = 0 := ite_eq_right hne
    rw [hz,Int.mul_zero,Int.sub_zero]
    rw [show K.D (K.del a i) j = bitEntry vs (i.val.erase a) j.val []
          from (empty_entry vs hd (Concrete.del a i) j).symm]
    unfold bitEntry
    apply prod_at_one hd ha
    · have hn := (hd.sublist i.property.1).not_mem_erase (a:=a)
      simp [hi,hj,hn,localBit]
    · intro b hb
      simp [hb,List.mem_erase_of_ne hb]

theorem single_entry (vs : List V) (hd : vs.Nodup) (i j : Small vs)
    (a : V) (ha : a ∈ vs) :
    bitEntry vs i.val j.val [a] = (domain vs hd).M a i j := by
  by_cases hi : a ∈ i.val
  · exact single_present vs hd i j a ha hi
  by_cases hj : a ∈ j.val
  · rw [bitEntry_symm,(domain vs hd).Msym]
    exact single_present vs hd j i a ha hj
  have hz : (domain vs hd).M a i j = 0 := by
    have hn : (domain vs hd).has i a = false := decide_eq_false hi
    have hm : (domain vs hd).has j a = false := decide_eq_false hj
    simp [Family.M,Family.down,hn,hm]
  rw [hz]
  unfold bitEntry
  apply prod_at_zero ha
  simp [hi,hj,localBit]

#print axioms empty_entry
#print axioms single_entry
end RKFLimit
