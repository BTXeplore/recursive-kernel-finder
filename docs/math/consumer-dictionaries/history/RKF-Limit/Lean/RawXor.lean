import BitSlice

/-! Change each bit from e₀,e₁ to e₀,e₁−3e₀ on all three axes. -/
namespace RKFLimit

variable {V : Type} [DecidableEq V]

def raw (vs x y z : List V) : Int :=
  (vs.map fun a =>
    if decide (a ∈ x) ^^ decide (a ∈ y) ^^ decide (a ∈ z) then (3 : Int) else 1).prod

private def prependBit (a : V) (b : Bool) (u : Form (List V)) : Form (List V) where
  act f := if b then u.act (fun i => f (a::i)) - 3 * u.act f else u.act f
  lin := by
    intro c f g
    cases b <;> simp only [Bool.false_eq_true, ite_false, ite_true, Form.lin] <;> grind

/-- The generated indices are subsequences of vs, in the order of vs. -/
def axis (vs x : List V) : Form (List V) :=
  match vs with
  | [] => ⟨fun f => f [], by intros; rfl⟩
  | a::xs => prependBit a (decide (a ∈ x)) (axis xs x)

theorem axis_int (vs x : List V) (f : List V → Int) :
    ∃ a : Int, (axis vs x).act (fun i => (f i : Rat)) = (a : Rat) := by
  induction vs generalizing f with
  | nil => exact ⟨f [], rfl⟩
  | cons a vs ih =>
    obtain ⟨u, hu⟩ := ih f
    obtain ⟨v, hv⟩ := ih (fun i => f (a::i))
    rw [axis]
    by_cases h : a ∈ x
    · refine ⟨v - 3*u, ?_⟩
      simp only [prependBit, h, decide_true, ite_true, hu, hv, Rat.intCast_sub,
        Rat.intCast_mul, Rat.intCast_ofNat]
    · exact ⟨u, by simpa [prependBit, h] using hu⟩

private theorem axis_support (vs x : List V) (f g : List V → Rat)
    (h : ∀ i, i ⊆ vs → f i = g i) : (axis vs x).act f = (axis vs x).act g := by
  induction vs generalizing f g with
  | nil => exact h [] (by simp)
  | cons a vs ih =>
    have h₀ := ih f g (fun i hi => h i (fun b hb => List.mem_cons_of_mem a (hi hb)))
    have h₁ := ih (fun i => f (a::i)) (fun i => g (a::i))
      (fun i hi => h (a::i) (List.cons_subset_cons a hi))
    simp only [axis, prependBit, h₀, h₁]

omit [DecidableEq V] in
private theorem scale_axis (u : Form (List V)) (r : Rat) (f : List V → Rat) :
    u.act (fun i => r * f i) = r * u.act f := by
  simpa only [Form.zero, Rat.add_zero] using u.lin r f (fun _ => 0)

private def mixBit (b : Bool) (f : Bool → Rat) : Rat :=
  if b then f true - 3 * f false else f false

private def oneAxis (vs : List V) (g : V → Bool → Rat) (i : List V) : Rat :=
  (vs.map fun a => g a (decide (a ∈ i))).prod

private theorem axis_prod (vs : List V) (hd : vs.Nodup) (x : List V)
    (g : V → Bool → Rat) :
    (axis vs x).act (oneAxis vs g) =
      (vs.map fun a => mixBit (decide (a ∈ x)) (g a)).prod := by
  induction vs with
  | nil => rfl
  | cons a vs ih =>
    obtain ⟨ha, ht⟩ := List.nodup_cons.mp hd
    have h₀ :
        (axis vs x).act (oneAxis (a::vs) g) = g a false * (axis vs x).act (oneAxis vs g) := by
      rw [← scale_axis]
      apply axis_support
      intro i hi
      have h : a ∉ i := fun he => ha (hi he)
      simp [oneAxis, h]
    have h₁ :
        (axis vs x).act (fun i => oneAxis (a::vs) g (a::i)) =
          g a true * (axis vs x).act (oneAxis vs g) := by
      rw [← scale_axis]
      apply axis_support
      intro i _
      have hm : (vs.map fun b => g b (decide (b ∈ a::i))) =
          (vs.map fun b => g b (decide (b ∈ i))) := by
        apply List.map_congr_left
        intro b hb
        have h : b ≠ a := fun he => ha (he ▸ hb)
        simp [h]
      simp only [oneAxis, List.map_cons, List.prod_cons, hm, List.mem_cons_self, decide_true]
    rw [axis]
    simp only [prependBit, h₁, h₀, ih ht, List.map_cons, List.prod_cons, mixBit]
    split <;> grind

private def rawBit (x y z : Bool) : Rat :=
  (((if x ^^ y ^^ z then 3 else 1) : Int) : Rat)

private theorem local_change (x y z : Bool) :
    mixBit x (fun i => mixBit y (fun j => mixBit z (rawBit i j))) =
      (localBit x y z : Rat) := by
  cases x <;> cases y <;> cases z <;> simp [mixBit, rawBit, localBit] <;> grind

omit [DecidableEq V] in
private theorem cast_prod (vs : List V) (f : V → Int) :
    ((vs.map f).prod : Rat) = (vs.map fun a => (f a : Rat)).prod := by
  induction vs with
  | nil => rfl
  | cons a vs ih => simp only [List.map_cons, List.prod_cons, Rat.intCast_mul, ih]

theorem transform (vs : List V) (hd : vs.Nodup) (x y z : List V) :
    (axis vs x).act (fun i => (axis vs y).act (fun j => (axis vs z).act
      (fun k => ((raw vs i j k : Int) : Rat)))) = (bitEntry vs x y z : Rat) := by
  let last := fun a i j => mixBit (decide (a ∈ z)) (rawBit i j)
  let middle := fun a i => mixBit (decide (a ∈ y)) (last a i)
  have third (i j : List V) :
      (axis vs z).act (fun k => (raw vs i j k : Rat)) =
      (vs.map fun a => last a (decide (a ∈ i)) (decide (a ∈ j))).prod := by
    simp only [raw, cast_prod]
    exact axis_prod vs hd z (fun a => rawBit (decide (a ∈ i)) (decide (a ∈ j)))
  have second (i : List V) :
      (axis vs y).act (fun j => (axis vs z).act (fun k => (raw vs i j k : Rat))) =
      (vs.map fun a => middle a (decide (a ∈ i))).prod := by
    simp only [third]
    exact axis_prod vs hd y (fun a => last a (decide (a ∈ i)))
  simp only [second, bitEntry, cast_prod]
  apply Eq.trans (axis_prod vs hd x middle)
  simp only [middle, last, local_change]

end RKFLimit
