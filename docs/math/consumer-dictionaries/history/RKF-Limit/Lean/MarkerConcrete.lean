import MarkerGeometry

/-!
Concrete marker geometry on ordered sublists. Adding marks means filtering
the common ambient order, so the same ten-set has the same representative
on every incident edge. Invalid background indices are never tested.
-/
namespace RKFLimit.Marker
open Concrete
variable {V : Type} [DecidableEq V] {vs A B : List V} {a b : V} {i : List V}

def ValidNine (vs A B i : List V) : Prop :=
  i.Sublist vs ∧ i.length = 9 ∧ (∀ a ∈ A, a ∉ i) ∧ (∀ b ∈ B, b ∉ i)

def insertMark (vs : List V) (a : V) (i : List V) : List V :=
  vs.filter (fun j => decide (j=a ∨ j ∈ i))

theorem insert_sub (vs : List V) (a : V) (i : List V) : (insertMark vs a i).Sublist vs :=
  List.filter_sublist

theorem insert_mem (ha : a ∈ vs) (hi : i.Sublist vs) (x : V) :
    x ∈ insertMark vs a i ↔ x=a ∨ x∈i := by
  simp only [insertMark,List.mem_filter,decide_eq_true_eq]
  constructor
  · exact And.right
  · intro h
    refine ⟨?_,h⟩
    rcases h with rfl|h
    · exact ha
    · exact hi.subset h

theorem insert_erase (hd : vs.Nodup) (ha : a ∈ vs) (hi : i.Sublist vs) (hn : a ∉ i) :
    (insertMark vs a i).erase a = i := by
  have nd := hd.sublist (insert_sub vs a i)
  apply sublist_ext hd (List.erase_sublist.trans (insert_sub vs a i)) hi
  intro x
  by_cases e : x=a <;> simp [nd.mem_erase_iff,insert_mem ha hi,e,hn]

theorem insert_length (hd : vs.Nodup) (ha : a ∈ vs) (hi : i.Sublist vs) (hn : a ∉ i) :
    (insertMark vs a i).length = i.length + 1 := by
  have hm := (insert_mem ha hi a).mpr (.inl rfl)
  have h := List.length_erase_of_mem hm
  rw [insert_erase hd ha hi hn] at h
  have := List.length_pos_of_mem hm
  omega

theorem insert_comm (hd : vs.Nodup) (ha : a ∈ vs) (hb : b ∈ vs) (hi : i.Sublist vs) :
    insertMark vs b (insertMark vs a i) = insertMark vs a (insertMark vs b i) := by
  apply sublist_ext hd (insert_sub ..) (insert_sub ..)
  intro x
  simp only [insert_mem hb (insert_sub vs a i),insert_mem ha (insert_sub vs b i),
    insert_mem ha hi,insert_mem hb hi,or_left_comm (a:=x=b) (b:=x=a)]

def asSmall (vs i : List V) : Small vs :=
  if h : i.Sublist vs ∧ i.length ≤ 10 then ⟨i,h⟩
  else ⟨[],List.nil_sublist _,Nat.zero_le _⟩

def asEleven (vs : List V) (hk : 11 ≤ vs.length) (i : List V) : Eleven vs :=
  if h : i.Sublist vs ∧ i.length = 11 then ⟨i,h⟩
  else ⟨vs.take 11, List.take_sublist _ _, by rw [List.length_take,Nat.min_eq_left hk]⟩

theorem asSmall_val (h : i.Sublist vs) (hw : i.length ≤ 10) :
    (asSmall vs i).val = i := by simp [asSmall,h,hw]

theorem asEleven_val (hk : 11 ≤ vs.length) (h : i.Sublist vs) (hw : i.length = 11) :
    (asEleven vs hk i).val = i := by simp [asEleven,h,hw]


def oneMark (vs : List V) (a : V) (i : List V) : Small vs :=
  asSmall vs (insertMark vs a i)

def twoMarks (vs : List V) (hk : 11 ≤ vs.length) (a b : V) (i : List V) : Eleven vs :=
  asEleven vs hk (insertMark vs b (insertMark vs a i))

theorem oneMark_val (hd : vs.Nodup) (ha : a ∈ vs)
    (hi : i.Sublist vs) (hw : i.length = 9) (hn : a ∉ i) :
    (oneMark vs a i).val = insertMark vs a i := by
  exact asSmall_val (insert_sub ..) (by rw [insert_length hd ha hi hn,hw]; decide)

theorem twoMarks_val (hd : vs.Nodup) (hk : 11 ≤ vs.length) (ha : a ∈ vs) (hb : b ∈ vs)
    (hne : a≠b) (hi : i.Sublist vs) (hw : i.length = 9) (han : a ∉ i) (hbn : b ∉ i) :
    (twoMarks vs hk a b i).val = insertMark vs b (insertMark vs a i) := by
  have h : b ∉ insertMark vs a i := by simp [insert_mem ha hi,hne.symm,hbn]
  exact asEleven_val hk (insert_sub ..)
    (by rw [insert_length hd hb (insert_sub ..) h,insert_length hd ha hi han,hw])

theorem mark_laws (hd : vs.Nodup) (hk : 11 ≤ vs.length) (ha : a ∈ vs) (hb : b ∈ vs)
    (hne : a≠b) (hi : i.Sublist vs) (hw : i.length = 9) (han : a ∉ i) (hbn : b ∉ i) :
    let K := domain vs hd
    let t := twoMarks vs hk a b i
    K.inc t a ∧ K.inc t b ∧ K.erase b t = oneMark vs a i ∧
    K.erase a t = oneMark vs b i ∧ K.del a (oneMark vs a i) = asSmall vs i := by
  let t := twoMarks vs hk a b i
  have et : t.val = insertMark vs b (insertMark vs a i) :=
    twoMarks_val hd hk ha hb hne hi hw han hbn
  have et' : t.val = insertMark vs a (insertMark vs b i) := et.trans (insert_comm hd ha hb hi)
  have at' : a ∈ t.val := by rw [et',insert_mem ha (insert_sub ..)]; exact .inl rfl
  have bt : b ∈ t.val := by rw [et,insert_mem hb (insert_sub ..)]; exact .inl rfl
  refine ⟨decide_eq_true at',decide_eq_true bt,?_,?_,?_⟩
  · apply Subtype.ext
    change (Concrete.erase b t).val = _
    rw [Concrete.erase_eq bt,et,oneMark_val hd ha hi hw han]
    exact insert_erase hd hb (insert_sub ..) (by simp [insert_mem ha hi,hne.symm,hbn])
  · apply Subtype.ext
    change (Concrete.erase a t).val = _
    rw [Concrete.erase_eq at',et',oneMark_val hd hb hi hw hbn]
    exact insert_erase hd ha (insert_sub ..) (by simp [insert_mem hb hi,hne,han])
  · apply Subtype.ext
    change (oneMark vs a i).val.erase a = (asSmall vs i).val
    rw [oneMark_val hd ha hi hw han,insert_erase hd ha hi han,asSmall_val hi (by omega)]

def concreteGeometry (vs : List V) (hd : vs.Nodup) (hk : 11 ≤ vs.length)
    (A B : List V) (hu : A.Nodup) (hv : B.Nodup) (ha : A ⊆ vs) (hb : B ⊆ vs)
    (sep : ∀ a ∈ A, ∀ b ∈ B, a ≠ b) : Geometry (domain vs hd) A B (List V) where
  S := asSmall vs
  P := oneMark vs
  T := twoMarks vs hk
  valid := ValidNine vs A B
  nodupA := hu
  nodupB := hv
  separate := sep
  injective := by
    rintro i j ⟨hi,wi,_⟩ ⟨hj,wj,_⟩ e
    have eq := congrArg Subtype.val e
    rw [asSmall_val hi (by omega),asSmall_val hj (by omega)] at eq
    exact eq
  mark := by
    rintro a ah b bh i ⟨hi,hw,an,bn⟩
    exact mark_laws hd hk (ha ah) (hb bh) (sep a ah b bh) hi hw (an a ah) (bn b bh)

def finGeometry {k : Nat} (hk : 11 ≤ k) (A B : List (Fin k)) (hu : A.Nodup)
    (hv : B.Nodup) (sep : ∀ a ∈ A, ∀ b ∈ B, a ≠ b) :
    Geometry (domain (List.finRange k) (List.nodup_finRange k)) A B (List (Fin k)) :=
  concreteGeometry (List.finRange k) (List.nodup_finRange k)
    (by rw [List.length_finRange]; exact hk) A B hu hv
    (fun _ _ => List.mem_finRange _) (fun _ _ => List.mem_finRange _) sep

#print axioms finGeometry
end RKFLimit.Marker
