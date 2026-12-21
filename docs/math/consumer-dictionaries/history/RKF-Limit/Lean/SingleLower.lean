import Main

/-!
An algorithm for the empty slice alone already needs all the diagonal
pivots of weight at most ten. Other output coefficients are unconstrained.
-/
namespace RKFLimit
open Concrete
open LocalBlocks (Integral lam pert)

section
variable {V : Type} [DecidableEq V]

theorem axis_empty (vs : List V) (f : List V → Rat) : (axis vs []).act f = f [] := by
  induction vs with
  | nil => rfl
  | cons a vs ih =>
    rw [axis]
    simp only [List.not_mem_nil, decide_false]
    exact ih

private theorem empty_lift (vs : List V) (hd : vs.Nodup) (i j : Small vs)
    (l : List (Restrict.Term (List V) (List V) (List V)))
    (E : List V → List V → List V → Int)
    (h : ∀ x y, Restrict.tensor l x y [] = (raw vs x y [] : Rat) + lam * (E x y [] : Rat)) :
    ∃ b : Int, triple vs i.val j.val [] (Restrict.tensor l) =
      ((domain vs hd).D i j : Rat) + lam * (b : Rat) := by
  obtain ⟨b,hb⟩ := triple_int vs i.val j.val [] E
  refine ⟨b,?_⟩
  have he (x y : List V) :
      Restrict.tensor l x y [] = lam * (E x y [] : Rat) + (raw vs x y [] : Rat) := by
    rw [h,Rat.add_comm]
  rw [← hb, ← empty_entry, ← transform vs hd i.val j.val []]
  simp only [triple,axis_empty,he,Form.lin]
  exact Rat.add_comm _ _

theorem empty_length (vs : List V) (hd : vs.Nodup)
    (l : List (Restrict.Term (List V) (List V) (List V)))
    (E : List V → List V → List V → Int)
    (h : ∀ x y, Restrict.tensor l x y [] = (raw vs x y [] : Rat) + lam * (E x y [] : Rat)) :
    Powers.base vs.length ≤ l.length := by
  let U := fun i : Small vs => axis vs i.val
  let e := axis vs []
  have ht (i j : Small vs) := empty_lift vs hd i j l E h
  let F : Integral (Small vs) := fun i j => (ht i j).choose
  have he : Restrict.slice U U e (Restrict.tensor l) = pert (domain vs hd).D F := by
    funext i j
    exact (ht i j).choose_spec
  obtain ⟨r,hr,hd',_⟩ := Restrict.simultaneous U U e (fun _ : V => e) l rfl
  have hh := (domain vs hd).lengthAll F r (hd'.trans he)
  have hn : (domain vs hd).enum.length = Powers.base vs.length :=
    (enumSets_length true vs 10).trans (sameLayers _ _)
  rw [hn,hr] at hh
  exact hh
end

private def pullEmpty {k : Nat} (t : IntegerTerm (Bits k)) : IntegerTerm (List (Fin k)) :=
  ⟨t.u ∘ toBits, t.v ∘ toBits, fun _ => t.w (fun _ => false)⟩

theorem single_lower {k : Nat} (d : Nat) (l : List (IntegerTerm (Bits k)))
    (h : ∀ x y, ((2:Int)^(32+d)) ∣
      (integerTensor l x y (fun _ => false) - 2^d * xorTarget x y (fun _ => false))) :
    Powers.base k ≤ l.length := by
  let vs := List.finRange k
  let T := fun x y (_ : List (Fin k)) => raw vs x y []
  have he : toBits ([] : List (Fin k)) = fun _ => false := by funext i; simp [toBits]
  have ha (x y z : List (Fin k)) :
      ((2:Int)^(32+d)) ∣ (integerTensor (l.map pullEmpty) x y z - 2^d * T x y z) := by
    have hp : integerTensor (l.map pullEmpty) x y z =
        integerTensor l (toBits x) (toBits y) (fun _ => false) := by
      simp [integerTensor,pullEmpty,Function.comp_def]
    unfold T vs
    rw [hp,raw_eq,he]
    exact h _ _
  obtain ⟨r,hr,E,hE⟩ := normalize d T (l.map pullEmpty) ha
  have hn := empty_length vs (List.nodup_finRange k) r E (fun x y => hE x y [])
  unfold vs at hn
  rw [List.length_finRange,hr,List.length_map] at hn
  exact hn

#print axioms single_lower
end RKFLimit
