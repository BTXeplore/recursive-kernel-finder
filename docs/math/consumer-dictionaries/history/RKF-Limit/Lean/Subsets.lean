import Std
namespace RKFLimit
variable {V : Type}

/-- Pascal's counts. With cap=true this is a ball, otherwise a layer. -/
def ways (cap : Bool) : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _+1 => if cap then 1 else 0
  | k+1, d+1 => ways cap k (d+1) + ways cap k d

abbrev binom := ways false

def sets (cap : Bool) : List V → Nat → List (List V)
  | _, 0 => [[]]
  | [], _+1 => if cap then [[]] else []
  | a::l,d+1 => sets cap l (d+1) ++ (sets cap l d).map (a :: ·)

def good (cap : Bool) (l : List V) (d : Nat) (w : List V) :=
  w.Sublist l ∧ (if cap then w.length ≤ d else w.length = d)

theorem sets_length (cap : Bool) (l : List V) (d : Nat) :
    (sets cap l d).length = ways cap l.length d := by
  induction l generalizing d with
  | nil => cases d <;> cases cap <;> simp [sets,ways]
  | cons a l ih => cases d <;> simp [sets,ways,ih]

theorem sets_mem (cap : Bool) (l : List V) (d : Nat) (w : List V) :
    w ∈ sets cap l d ↔ good cap l d w := by
  unfold good
  induction l generalizing d w with
  | nil =>
    cases w <;> cases d <;> cases cap <;> simp [sets]
  | cons a l ih =>
    cases d with
    | zero => cases w <;> cases cap <;> simp [sets]
    | succ d =>
      simp only [sets,List.mem_append,List.mem_map,ih,List.sublist_cons_iff]
      constructor
      · intro h
        rcases h with h|⟨v,⟨hs,hv⟩,rfl⟩
        · exact ⟨.inl h.1,h.2⟩
        · refine ⟨.inr ⟨v,rfl,hs⟩,?_⟩
          cases cap <;> simp_all
      · rintro ⟨h,e⟩
        rcases h with h|⟨v,rfl,hv⟩
        · exact .inl ⟨h,e⟩
        · refine .inr ⟨v,⟨hv,?_⟩,rfl⟩
          cases cap <;> simp_all

theorem sets_unique (cap : Bool) {l : List V} (h : l.Nodup) (d : Nat) :
    (sets cap l d).Nodup := by
  induction l generalizing d with
  | nil => cases d <;> cases cap <;> simp [sets]
  | cons a l ih =>
    obtain ⟨ha,hl⟩ := List.nodup_cons.mp h
    cases d with
    | zero => simp [sets]
    | succ d =>
      rw [sets,List.nodup_append]
      refine ⟨ih hl _,?_,?_⟩
      · apply List.pairwise_map.mpr
        apply List.Pairwise.imp _ (ih hl d)
        intro x y h eq
        exact h (List.cons.inj eq).2
      · intro x hx y hy eq
        obtain ⟨v,_,rfl⟩ := List.mem_map.mp hy
        have he := ((sets_mem cap l _ x).mp hx).1
        exact ha (he.subset (by rw [eq]; simp))

def enumSets (cap : Bool) (l : List V) (d : Nat) : List {w // good cap l d w} :=
  (sets cap l d).attachWith _ (fun x hx => (sets_mem cap l d x).mp hx)

theorem enumSets_length (cap : Bool) (l : List V) (d : Nat) :
    (enumSets cap l d).length = ways cap l.length d := by
  rw [enumSets,List.length_attachWith,sets_length]

theorem enumSets_complete (cap : Bool) (l : List V) (d : Nat) (w : {w // good cap l d w}) :
    w ∈ enumSets cap l d := by
  rw [enumSets,List.mem_attachWith,sets_mem]
  exact w.property

theorem attach_nodup {l : List V} (h : l.Nodup) {p : V → Prop}
    (hp : ∀ a ∈ l, p a) : (l.attachWith p hp).Nodup := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.attachWith_cons,List.nodup_cons]
    obtain ⟨ha,hl⟩ := List.nodup_cons.mp h
    exact ⟨by rw [List.mem_attachWith]; exact ha,ih hl _⟩

theorem enumSets_unique (cap : Bool) {l : List V} (h : l.Nodup) (d : Nat) :
    (enumSets cap l d).Nodup :=
  attach_nodup (sets_unique cap h d) _

def pairs : List V → List (V × V)
  | [] => []
  | a :: l => pairs l ++ l.map fun b => (a,b)

theorem pairs_length (l : List V) : (pairs l).length = binom l.length 2 := by
  have one (n : Nat) : ways false n 1 = n := by
    induction n with
    | zero => rfl
    | succ n ih => rw [ways,ih,ways]
  induction l with
  | nil => rfl
  | cons a l ih =>
    unfold binom at *
    rw [pairs,List.length_append,List.length_map,List.length_cons,ways,one,ih]

theorem pair_mem {l : List V} {a b : V} : (a,b) ∈ pairs l ↔ [a,b].Sublist l := by
  induction l with
  | nil => simp [pairs]
  | cons c l ih =>
    simp only [pairs,List.mem_append,ih,List.mem_map,List.sublist_cons_iff]
    simp
    grind

theorem pairs_unique {l : List V} (h : l.Nodup) : (pairs l).Nodup := by
  induction l with
  | nil => simp [pairs]
  | cons a l ih =>
    obtain ⟨ha,hl⟩ := List.nodup_cons.mp h
    rw [pairs,List.nodup_append]
    refine ⟨ih hl,?_,?_⟩
    · apply List.pairwise_map.mpr
      apply List.Pairwise.imp _ hl
      intro x y h eq
      exact h (congrArg Prod.snd eq)
    · intro x hx y hy eq
      obtain ⟨b,_,rfl⟩ := List.mem_map.mp hy
      subst x
      exact ha ((pair_mem.mp hx).subset (by simp))

end RKFLimit
