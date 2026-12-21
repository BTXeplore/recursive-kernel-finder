import MinimalStateFrontier

open RKF.MinimalStateFrontier

namespace OneNode

def E : Unit → Unit → Prop := fun _ _ => False

def model : StatefulModel E Unit Unit (Nat × Nat) amortizedCost where
  block _ _ := True
  legal _ _ := True
  nextH _ _ := ()
  cost _ _ := (1, 0)

def start : PhysState E Unit where
  done := { done := fun _ => False, closed := by intro _ _ e; exact e.elim }
  hw := ()

def action : PhysAction model start where
  impl := ()
  allowed := trivial
  nonempty := ⟨(), trivial⟩
  fresh _ _ h := h
  ready := by intro _ _ e; exact e.elim

def plan : PhysSchedule model start :=
  .step action (.finish (fun _ => .inr trivial))

def fake (_ : PhysState E Unit) (c : Nat × Nat) := c = (0, 0)

theorem certified : ParetoBellman model fake where
  terminal_zero := by intro _ _; rfl
  step_dominates := by
    intro s a y _
    exact ⟨(0, 0), rfl, Nat.zero_le _, Nat.zero_le _⟩

theorem every_cost (p : PhysSchedule model start) : p.cost = (1, 0) := by
  cases p with
  | finish h => exact False.elim (h ())
  | step a t =>
    cases t with
    | finish _ => rfl
    | step b u => exact False.elim (b.fresh () trivial (.inr trivial))

theorem gap (n : Nat) (hn : 0 < n) :
    ParetoBellman model fake ∧ Nonempty (PhysSchedule model start) ∧
    ∀ c, fake start c → ∀ p : PhysSchedule model start,
      evalHorizon n c < evalHorizon n p.cost := by
  refine ⟨certified, ⟨plan⟩, ?_⟩
  intro c hc p
  change c = (0, 0) at hc
  rw [hc, every_cost p]
  simpa [evalHorizon] using hn

#print axioms gap

end OneNode
