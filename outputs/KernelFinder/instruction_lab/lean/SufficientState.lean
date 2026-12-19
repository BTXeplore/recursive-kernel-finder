import Init

/-!
# Minimal sufficient state for deterministic partial actions

An action may be refused. A successful step exposes a label, which can
include its exact charge. A finite experiment sees every visited state's
observation up to the first refusal. The equivalence proved here concerns
this declared experiment language. It makes no assumptions about timing
noise, the completeness of a supplied machine, or a concrete implementation.
-/

namespace RKF.SufficientState

universe u v w z
variable {S : Type u} {A : Type v} {O : Type w} {C : Type z}

structure Machine (S : Type u) (A : Type v) (O : Type w) (C : Type z) where
  observe : S → O
  step : S → A → Option (C × S)

inductive Trace (O : Type w) (C : Type z) where
  | stop (obs : O)
  | refused (obs : O)
  | took (obs : O) (label : C) (rest : Trace O C)

namespace Machine

variable (M : Machine S A O C) {x y : S}

def run (x : S) : List A → Trace O C
  | [] => .stop (M.observe x)
  | a :: rest =>
    match M.step x a with
    | none => .refused (M.observe x)
    | some (c, t) => .took (M.observe x) c (run t rest)

def Same (x y : S) : Prop := ∀ word, M.run x word = M.run y word

def Match (R : S → S → Prop) : Option (C × S) → Option (C × S) → Prop
  | none, none => True
  | some (c, s), some (d, t) => c = d ∧ R s t
  | _, _ => False

def Refine (R : S → S → Prop) (x y : S) : Prop :=
  M.observe x = M.observe y ∧ ∀ a, Match R (M.step x a) (M.step y a)

def Stable (R : S → S → Prop) : Prop := ∀ ⦃x y⦄, R x y → M.Refine R x y

/-- The depth zero partition looks only at current observations. -/
def Level : Nat → S → S → Prop
  | 0 => fun x y => M.observe x = M.observe y
  | n + 1 => M.Refine (Level n)

private theorem cons_iff (obs : M.observe x = M.observe y)
    (a : A) (test : List A → Prop) (empty : test []) :
    (∀ t, test t → M.run x (a :: t) = M.run y (a :: t)) ↔
      Match (fun s t => ∀ w, test w → M.run s w = M.run t w)
        (M.step x a) (M.step y a) := by
  cases hx : M.step x a <;> cases hy : M.step y a <;>
    simp [run, Match, hx, hy, obs]
  · exact ⟨[], empty⟩
  · exact ⟨[], empty⟩
  · constructor
    · intro h
      exact ⟨(h [] empty).1, fun t ht => (h t ht).2⟩
    · rintro ⟨eq, tails⟩ t ht
      exact ⟨eq, tails t ht⟩

/-- A complete round of refinement extends the tested horizon by one. -/
theorem level_iff (n : Nat) :
    M.Level n x y ↔ ∀ word, word.length ≤ n → M.run x word = M.run y word := by
  induction n generalizing x y with
  | zero =>
    constructor
    · intro h word hw
      have e : M.observe x = M.observe y := h
      cases word <;> simp_all [run]
    · intro h
      exact Trace.stop.inj (h [] (Nat.zero_le _))
  | succ n ih =>
    have rel : M.Level n = fun s t => ∀ word, word.length ≤ n →
        M.run s word = M.run t word := by
      funext s t
      exact propext ih
    rw [Level, rel]
    constructor
    · rintro ⟨obs, next⟩ (_ | ⟨a, t⟩) hw
      · simp [run, obs]
      · exact (M.cons_iff obs a (fun w => w.length ≤ n) (Nat.zero_le _)).mpr
          (next a) t (Nat.le_of_succ_le_succ hw)
    · intro h
      have obs : M.observe x = M.observe y := Trace.stop.inj (h [] (Nat.zero_le _))
      refine ⟨obs, fun a => ?_⟩
      apply (M.cons_iff obs a (fun w => w.length ≤ n) (Nat.zero_le _)).mp
      exact fun t ht => h (a :: t) (Nat.succ_le_succ ht)

/-- First separation after a nonempty continuation gives a shortest witness. -/
theorem first_split {n : Nat} (prev : M.Level n x y) (split : ¬ M.Level (n+1) x y) :
    ∃ word, word.length = n+1 ∧ M.run x word ≠ M.run y word ∧
      ∀ t, t.length < word.length → M.run x t = M.run y t := by
  rw [level_iff] at prev split
  obtain ⟨word, h⟩ := Classical.not_forall.mp split
  have len : word.length ≤ n+1 := Classical.byContradiction fun bad =>
    h (fun hw => (bad hw).elim)
  have separates := fun eq => h (fun _ => eq)
  have long : ¬ word.length ≤ n := fun hw => separates (prev word hw)
  refine ⟨word, by omega, separates, ?_⟩
  exact fun t ht => prev t (by omega)

theorem same_stable : M.Stable M.Same := by
  intro x y h
  have obs : M.observe x = M.observe y := Trace.stop.inj (h [])
  refine ⟨obs, fun a => ?_⟩
  have hs := (M.cons_iff obs a (fun _ => True) trivial).mp (fun t _ => h (a :: t))
  simp only [true_implies] at hs
  exact hs

theorem stable_sound {R : S → S → Prop} (stable : M.Stable R)
    (pair : R x y) : M.Same x y := by
  intro word
  induction word generalizing x y with
  | nil => exact congrArg Trace.stop (stable pair).1
  | cons a t ih =>
    obtain ⟨obs, steps⟩ := stable pair
    specialize steps a
    cases hx : M.step x a <;> cases hy : M.step y a <;>
      simp [Match, hx, hy, run, obs] at steps ⊢
    exact ⟨steps.1, ih steps.2⟩

theorem greatest_stable :
    M.Same x y ↔ ∃ R, M.Stable R ∧ R x y :=
  ⟨fun h => ⟨M.Same, M.same_stable, h⟩,
   fun ⟨_, stable, pair⟩ => M.stable_sound stable pair⟩

/-- A no-split round certifies the partition for all finite continuations,
even for machines with cycles. -/
theorem fixed_level {n : Nat}
    (fixed : ∀ ⦃s t⦄, M.Level n s t → M.Level (n+1) s t) :
    M.Level n x y ↔ M.Same x y :=
  ⟨M.stable_sound (R := M.Level n) fixed,
   fun h => (M.level_iff n).mpr (fun word _ => h word)⟩

/-! The canonical quotient is sufficient and every lossless key refines it. -/

def futureSetoid : Setoid S where
  r := M.Same
  iseqv := ⟨fun _ _ => rfl, fun h w => (h w).symm,
    fun h g w => (h w).trans (g w)⟩

abbrev Class := Quotient M.futureSetoid

def key (x : S) : M.Class := Quotient.mk _ x

theorem key_eq : M.key x = M.key y ↔ M.Same x y :=
  ⟨Quotient.exact, @Quotient.sound S M.futureSetoid x y⟩

private def keyStep (a : A) (x : S) : Option (C × M.Class) :=
  (M.step x a).map fun (c, t) => (c, M.key t)

private theorem step_respects (a : A) (h : M.Same x y) :
    M.keyStep a x = M.keyStep a y := by
  have m := (M.same_stable h).2 a
  cases hx : M.step x a <;> cases hy : M.step y a <;>
    simp [keyStep, Match, hx, hy, key_eq] at m ⊢
  exact m

/-- Observations and successor classes are independent of the chosen
representative, including for refused actions. -/
def quotient : Machine M.Class A O C where
  observe := Quotient.lift M.observe (fun _ _ h => (M.same_stable h).1)
  step := fun s a => Quotient.lift (M.keyStep a) (fun _ _ h => M.step_respects a h) s

theorem quotient_run (x : S) (w : List A) :
    M.quotient.run (M.key x) w = M.run x w := by
  induction w generalizing x with
  | nil => rfl
  | cons a t ih =>
    have hstep : M.quotient.step (M.key x) a = M.keyStep a x := rfl
    have hobs : M.quotient.observe (M.key x) = M.observe x := rfl
    rw [run, run, hstep, hobs]
    unfold keyStep
    cases M.step x a <;> simp [ih]

/-- Minimality among summaries from which every tested trace is recoverable.
This orders keys by the pairs they merge, independently of representation. -/
theorem minimal {K : Type _} (encode : S → K) (decode : K → List A → Trace O C)
    (correct : ∀ s w, decode (encode s) w = M.run s w)
    (merged : encode x = encode y) : M.key x = M.key y := by
  apply M.key_eq.mpr
  intro w
  rw [← correct, ← correct, merged]

section Projection

variable {D : Type _} (view : C → D)

/-- For example, forget a charge by projecting (output, ticks) to output. -/
def relabel : Machine S A O D where
  observe := M.observe
  step s a := (M.step s a).map fun (c, t) => (view c, t)

/-- Forgetting part of the step label can merge classes, never split them.
In both languages a refused action remains observable. -/
theorem relabel_monotone (h : M.Same x y) : (M.relabel view).Same x y := by
  refine (M.relabel view).stable_sound (R := M.Same) ?_ h
  intro s t eq
  refine ⟨(M.same_stable eq).1, fun a => ?_⟩
  have m := (M.same_stable eq).2 a
  cases hs : M.step s a <;> cases ht : M.step t a <;>
    simp [relabel, Match, hs, ht] at m ⊢
  exact ⟨congrArg view m.1, m.2⟩

end Projection

end Machine
end RKF.SufficientState

