import Family

/-!
A concrete family on ordered sublists of a fixed list without duplicates.
Membership extensionality follows from the common ambient order.
-/
namespace RKFLimit
namespace Concrete

variable {V : Type}
abbrev Small (vs : List V) := {w : List V // w.Sublist vs ∧ w.length ≤ 10}
abbrev Eleven (vs : List V) := {w : List V // w.Sublist vs ∧ w.length = 11}

theorem filter_unique {vs w : List V} (hw : w.Sublist vs) (hd : vs.Nodup)
    (p : V → Bool) (hp : ∀ a ∈ vs, p a = true ↔ a ∈ w) : vs.filter p = w := by
  induction hw with
  | slnil => rfl
  | @cons w vs a h ih =>
    obtain ⟨ha,hn⟩ := List.nodup_cons.mp hd
    have no : ¬ p a = true := fun e => ha (h.subset ((hp a (by simp)).mp e))
    rw [List.filter_cons,ite_eq_right no]
    exact ih hn (fun b hb => hp b (by simp [hb]))
  | @cons_cons w vs a h ih =>
    obtain ⟨ha,hn⟩ := List.nodup_cons.mp hd
    have yes := (hp a (by simp)).mpr (by simp)
    rw [List.filter_cons,ite_eq_left yes]
    congr 1
    apply ih hn
    intro b hb
    have ne : b ≠ a := by intro e; rw [e] at hb; contradiction
    simpa [ne] using hp b (by simp [hb])

variable [DecidableEq V] {vs : List V}

theorem sublist_ext (hd : vs.Nodup) {u v : List V}
    (hu : u.Sublist vs) (hv : v.Sublist vs)
    (h : ∀ a, decide (a ∈ u) = decide (a ∈ v)) : u=v := by
  let p := fun a => decide (a ∈ u)
  have e₁ : vs.filter p = u := filter_unique hu hd p (by intros; simp [p])
  have e₂ : vs.filter p = v := filter_unique hv hd p (by
    intro a _
    unfold p
    rw [h, decide_eq_true_eq])
  exact e₁.symm.trans e₂

def del (a : V) (i : Small vs) : Small vs :=
  ⟨i.val.erase a, List.erase_sublist.trans i.property.1,
    Nat.le_trans List.length_erase_le i.property.2⟩

/-- When the endpoint is absent its image is unused. The empty set is
a valid default even when the ambient enumeration is empty. -/
def erase (a : V) (i : Eleven vs) : Small vs :=
  if ha : a ∈ i.val then
    ⟨i.val.erase a, List.erase_sublist.trans i.property.1, by
      rw [List.length_erase_of_mem ha, i.property.2]
      decide⟩
  else ⟨[], List.nil_sublist vs, Nat.zero_le _⟩

theorem erase_eq {a : V} {i : Eleven vs} (h : a ∈ i.val) :
    (erase a i).val = i.val.erase a := by simp [erase,h]

theorem mem_del {w : List V} (hd : w.Nodup) (a v : V) :
    decide (v ∈ w.erase a) = if v=a then false else decide (v ∈ w) := by
  by_cases e : v=a <;> simp [hd.mem_erase_iff,e]

def family (vs : List V) (hd : vs.Nodup)
    (enum : List (Small vs)) (unique : enum.Nodup) (complete : ∀ i, i ∈ enum) :
    Family (Small vs) (Eleven vs) V where
  enum := enum
  unique := unique
  complete := complete
  has i v := decide (v ∈ i.val)
  inc i v := decide (v ∈ i.val)
  del := del
  erase := erase
  weight i := i.val.length
  small i := i.property.2
  ext := by
    intro i j h
    exact Subtype.ext (sublist_ext hd i.property.1 j.property.1 h)
  extRow := by
    intro i j h
    exact Subtype.ext (sublist_ext hd i.property.1 j.property.1 h)
  hasDel := by
    intro i a _ v
    exact mem_del (hd.sublist i.property.1) a v
  hasErase := by
    intro i a h v
    have ha : a ∈ i.val := of_decide_eq_true h
    rw [erase_eq ha]
    exact mem_del (hd.sublist i.property.1) a v
  wtDel := by
    intro i a h
    have ha : a ∈ i.val := of_decide_eq_true h
    have := List.length_pos_of_mem ha
    change i.val.length = (i.val.erase a).length + 1
    rw [List.length_erase_of_mem ha]
    omega
  wtErase := by
    intro i a h
    have ha : a ∈ i.val := of_decide_eq_true h
    rw [erase_eq ha, List.length_erase_of_mem ha, i.property.2]

#print axioms family
end Concrete
end RKFLimit
