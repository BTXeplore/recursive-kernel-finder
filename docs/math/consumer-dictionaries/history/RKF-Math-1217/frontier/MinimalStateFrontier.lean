import Init
import BoundaryDiscovery

/-!
# Minimal Sufficient Hardware State, Monoid Pareto Bellman Optimality, and Exact Barrier Cuts

Extends `RKF.BoundaryDiscovery` along two unifying axes:

1. **Minimal Sufficient State Quotient (Stateful Hardware Bellman DP)**:
   A physical execution state pairs a completed down-set `done` with a hardware
   state `hw : H` (captured graph cache, memory residency, stream state, etc.),
   and region costs live in an arbitrary ordered commutative monoid `(M, ⊕, 0, ≼)`
   (covering scalar latency `Nat`, latency + peak memory `(+, max)`, amortized
   `(exec, setup)`, and multi-objective `(exec, setup, graphs, peak_mem)`).
   We prove:
   - `pareto_bellman_optimal`: every legal schedule is dominated by a point on
     any Bellman-valid Pareto frontier.
   - `horizon_optimal_on_frontier`: for any request horizon `N`, amortized cost
     `N * exec + setup` attains its global lower bound on the Pareto frontier.
   - `bisim_schedule_transfer` & `quotient_bellman_optimal`: any cost-preserving
     bisimulation quotient preserves all achievable costs and Pareto optimality.
   - `maxBisim_is_bisim` & `maxBisim_coarsest`: the greatest cost-preserving
     bisimulation yields the **unique canonical minimal sufficient state quotient**
     (`MinState`), refining every valid state abstraction.
   - `downset_sufficient_when_stateless` & `stateful_separates_downset`:
     `MinState` collapses to the pure down-set when hardware is stateless, and
     strictly separates equal down-sets under stateful graph caching.

2. **Exact Structural Decomposition (Breaking the Exponential DAG Wall)**:
   - `barrier_blocks_convex_crossing` & `barrier_separates_connected_convex`:
     a barrier cut prevents any connected barrier-free order-convex region from
     spanning both sides.
   - `downset_eq_of_antichain_eq`: on finite/well-founded DAGs, a completed
     down-set is uniquely determined by its maximal-element frontier antichain.

All theorems are purely structural; device timings and hardware transitions
remain empirical inputs to the model.
-/

namespace RKF.MinimalStateFrontier

open RKF.BoundaryDiscovery

universe u v w z q

/-! ## 1. Ordered Commutative Monoid Cost Algebra -/

/-- A partially ordered commutative monoid with monotone addition.
Unifies additive latency, tropical peak memory (`max`), and vector Pareto costs. -/
structure CostMonoid (M : Type w) where
  zero : M
  add : M → M → M
  le : M → M → Prop
  le_refl : ∀ x, le x x
  le_trans : ∀ {x y z}, le x y → le y z → le x z
  zero_add : ∀ x, add zero x = x
  add_zero : ∀ x, add x zero = x
  add_assoc : ∀ x y z, add (add x y) z = add x (add y z)
  add_comm : ∀ x y, add x y = add y x
  add_le_add : ∀ {a b c d}, le a b → le c d → le (add a c) (add b d)

/-- Product of two ordered commutative monoids under componentwise operations. -/
def CostMonoid.prod {M₁ : Type w} {M₂ : Type z}
    (C₁ : CostMonoid M₁) (C₂ : CostMonoid M₂) : CostMonoid (M₁ × M₂) where
  zero := (C₁.zero, C₂.zero)
  add x y := (C₁.add x.1 y.1, C₂.add x.2 y.2)
  le x y := C₁.le x.1 y.1 ∧ C₂.le x.2 y.2
  le_refl x := ⟨C₁.le_refl x.1, C₂.le_refl x.2⟩
  le_trans h₁ h₂ := ⟨C₁.le_trans h₁.1 h₂.1, C₂.le_trans h₁.2 h₂.2⟩
  zero_add x := Prod.ext (C₁.zero_add x.1) (C₂.zero_add x.2)
  add_zero x := Prod.ext (C₁.add_zero x.1) (C₂.add_zero x.2)
  add_assoc x y z := Prod.ext (C₁.add_assoc x.1 y.1 z.1) (C₂.add_assoc x.2 y.2 z.2)
  add_comm x y := Prod.ext (C₁.add_comm x.1 y.1) (C₂.add_comm x.2 y.2)
  add_le_add h₁ h₂ := ⟨C₁.add_le_add h₁.1 h₂.1, C₂.add_le_add h₁.2 h₂.2⟩

/-- Scalar additive latency `(Nat, +, 0, ≤)`. -/
def natAddCost : CostMonoid Nat where
  zero := 0
  add := Nat.add
  le := Nat.le
  le_refl := Nat.le_refl
  le_trans := Nat.le_trans
  zero_add := Nat.zero_add
  add_zero := Nat.add_zero
  add_assoc := Nat.add_assoc
  add_comm := Nat.add_comm
  add_le_add h₁ h₂ := Nat.add_le_add h₁ h₂

/-- Peak-resource tropical monoid `(Nat, max, 0, ≤)` for UB/HBM peak memory. -/
def natMaxCost : CostMonoid Nat where
  zero := 0
  add := Nat.max
  le := Nat.le
  le_refl := Nat.le_refl
  le_trans := Nat.le_trans
  zero_add x := Nat.max_eq_right (Nat.zero_le x)
  add_zero x := Nat.max_eq_left (Nat.zero_le x)
  add_assoc := Nat.max_assoc
  add_comm := Nat.max_comm
  add_le_add h₁ h₂ := Nat.max_le.mpr ⟨Nat.le_trans h₁ (Nat.le_max_left _ _),
                                       Nat.le_trans h₂ (Nat.le_max_right _ _)⟩

/-- Latency + peak memory `(sum_ns, max_bytes)`. -/
def latencyPeakMemCost : CostMonoid (Nat × Nat) :=
  CostMonoid.prod natAddCost natMaxCost

/-- Amortized `(exec_ns, setup_ns)` cost monoid. -/
def amortizedCost : CostMonoid (Nat × Nat) :=
  CostMonoid.prod natAddCost natAddCost

/-- Unified 4-axis hardware cost: `(exec_ns, setup_ns, graphs, peak_bytes)`. -/
def fourAxisCost : CostMonoid ((Nat × Nat) × (Nat × Nat)) :=
  CostMonoid.prod amortizedCost (CostMonoid.prod natAddCost natMaxCost)

/-- Linear horizon scalarization `N * exec + setup` is monotone with respect to
componentwise Pareto dominance and preserves the additive monoid structure. -/
def evalHorizon (requests : Nat) (c : Nat × Nat) : Nat :=
  requests * c.1 + c.2

theorem evalHorizon_zero (requests : Nat) :
    evalHorizon requests amortizedCost.zero = 0 := by
  simp [evalHorizon, amortizedCost, CostMonoid.prod, natAddCost]

theorem evalHorizon_add (requests : Nat) (a b : Nat × Nat) :
    evalHorizon requests (amortizedCost.add a b) =
      evalHorizon requests a + evalHorizon requests b := by
  change requests * (a.1 + b.1) + (a.2 + b.2) =
    (requests * a.1 + a.2) + (requests * b.1 + b.2)
  rw [Nat.mul_add]
  omega

theorem evalHorizon_mono (requests : Nat) {a b : Nat × Nat}
    (h : amortizedCost.le a b) :
    evalHorizon requests a ≤ evalHorizon requests b := by
  rcases h with ⟨h₁, h₂⟩
  exact Nat.add_le_add (Nat.mul_le_mul_left requests h₁) h₂

/-! ## 2. Stateful Hardware Scheduling & Monoid Pareto Bellman Optimality -/

section Stateful

variable {V : Type u} {E : V → V → Prop} {H : Type v} {A : Type w} {M : Type z}

/-- Physical scheduling state: completed down-set paired with hardware state `hw`. -/
structure PhysState (E : V → V → Prop) (H : Type v) where
  done : Scheduler.State E
  hw : H

def PhysTerminal (s : PhysState E H) : Prop :=
  Scheduler.Terminal s.done

/-- Stateful hardware scheduling model with monoid-valued transition costs. -/
structure StatefulModel (E : V → V → Prop) (H : Type v) (A : Type w)
    (M : Type z) (C : CostMonoid M) where
  block : A → V → Prop
  legal : PhysState E H → A → Prop
  nextH : PhysState E H → A → H
  cost : PhysState E H → A → M

/-- A legal step from physical state `s`. -/
structure PhysAction {C : CostMonoid M} (mod : StatefulModel E H A M C)
    (s : PhysState E H) where
  impl : A
  allowed : mod.legal s impl
  nonempty : ∃ x, mod.block impl x
  fresh : ∀ x, mod.block impl x → ¬ s.done.done x
  ready : ∀ ⦃x y⦄, E x y → mod.block impl y → s.done.done x ∨ mod.block impl x

def PhysAction.next {C : CostMonoid M} {mod : StatefulModel E H A M C}
    {s : PhysState E H} (a : PhysAction mod s) : PhysState E H where
  done := {
    done := fun x => s.done.done x ∨ mod.block a.impl x
    closed := by
      intro x y e hy
      rcases hy with old | new
      · exact .inl (s.done.closed e old)
      · exact a.ready e new
  }
  hw := mod.nextH s a.impl

def PhysAction.stepCost {C : CostMonoid M} {mod : StatefulModel E H A M C}
    {s : PhysState E H} (a : PhysAction mod s) : M :=
  mod.cost s a.impl

/-- Every stateful action still covers an order-convex, DAG-safe region. -/
theorem PhysAction.convex {C : CostMonoid M} {mod : StatefulModel E H A M C}
    {s : PhysState E H} (a : PhysAction mod s) : OrderConvex E (mod.block a.impl) := by
  intro l m r hl hr p q
  rcases a.next.done.downward q (.inr hr) with old | new
  · exact (a.fresh l hl (s.done.downward p old)).elim
  · exact new

theorem PhysAction.safe {C : CostMonoid M} {mod : StatefulModel E H A M C}
    {s : PhysState E H} (a : PhysAction mod s) (dag : Acyclic E) :
    Acyclic (Contract E (mod.block a.impl)) :=
  (dag_contract_iff dag).mpr a.convex

/-- A complete legal schedule starting from physical state `s`. -/
inductive PhysSchedule {C : CostMonoid M} (mod : StatefulModel E H A M C) :
    PhysState E H → Type (max u v w) where
  | finish {s : PhysState E H} (terminal : PhysTerminal s) : PhysSchedule mod s
  | step {s : PhysState E H} (a : PhysAction mod s) (tail : PhysSchedule mod a.next) :
      PhysSchedule mod s

def PhysSchedule.cost {C : CostMonoid M} {mod : StatefulModel E H A M C}
    {s : PhysState E H} : PhysSchedule mod s → M
  | .finish _ => C.zero
  | .step a tail => C.add a.stepCost tail.cost

/-- Pareto Bellman certificate: at every state `s`, `frontier s` contains a
dominating lower bound for every Bellman backup from `a.next`. -/
structure ParetoBellman {C : CostMonoid M} (mod : StatefulModel E H A M C)
    (frontier : PhysState E H → M → Prop) : Prop where
  terminal_zero : ∀ s, PhysTerminal s → frontier s C.zero
  step_dominates : ∀ {s : PhysState E H} (a : PhysAction mod s) {y : M},
    frontier a.next y → ∃ x, frontier s x ∧ C.le x (C.add a.stepCost y)

/-- Unified Monoid Pareto Bellman Optimality: every legal schedule from `s`
is dominated by some vector in `frontier s`. -/
theorem pareto_bellman_optimal {C : CostMonoid M} {mod : StatefulModel E H A M C}
    {frontier : PhysState E H → M → Prop}
    (cert : ParetoBellman mod frontier) {s : PhysState E H}
    (p : PhysSchedule mod s) :
    ∃ x, frontier s x ∧ C.le x p.cost := by
  induction p with
  | finish terminal =>
    exact ⟨C.zero, cert.terminal_zero _ terminal, C.le_refl C.zero⟩
  | step a tail ih =>
    obtain ⟨y, hy, hle⟩ := ih
    obtain ⟨x, hx, hdom⟩ := cert.step_dominates a hy
    exact ⟨x, hx, C.le_trans hdom (C.add_le_add (C.le_refl a.stepCost) hle)⟩

/-- Amortized horizon corollary: for ANY number of requests `N`, the amortized
cost `N * exec + setup` of every legal schedule is lower-bounded by a point on
the Pareto frontier. -/
theorem horizon_optimal_on_frontier
    {mod : StatefulModel E H A (Nat × Nat) amortizedCost}
    {frontier : PhysState E H → (Nat × Nat) → Prop}
    (cert : ParetoBellman mod frontier) (requests : Nat)
    {s : PhysState E H} (p : PhysSchedule mod s) :
    ∃ x, frontier s x ∧ evalHorizon requests x ≤ evalHorizon requests p.cost := by
  obtain ⟨x, hx, hle⟩ := pareto_bellman_optimal cert p
  exact ⟨x, hx, evalHorizon_mono requests hle⟩

/-- Scalar specialization: singleton frontiers recover scalar Bellman optimality. -/
theorem scalar_bellman_from_pareto {C : CostMonoid M} {mod : StatefulModel E H A M C}
    (potential : PhysState E H → M)
    (zero : ∀ s, PhysTerminal s → potential s = C.zero)
    (bound : ∀ {s : PhysState E H} (a : PhysAction mod s),
      C.le (potential s) (C.add a.stepCost (potential a.next)))
    {s : PhysState E H} (p : PhysSchedule mod s) :
    C.le (potential s) p.cost := by
  have cert : ParetoBellman mod (fun st m => m = potential st) := {
    terminal_zero := fun st ht => (zero st ht).symm
    step_dominates := fun {_} a {y} hy => by
      subst hy
      exact ⟨potential _, rfl, bound a⟩
  }
  obtain ⟨x, hx, hle⟩ := pareto_bellman_optimal cert p
  simpa [hx] using hle

/-! ## 3. Cost-Preserving Bisimulation & Canonical Minimal Sufficient State -/

/-- A symmetric relation preserving termination, action costs, and transitions. -/
structure CostBisim {C : CostMonoid M} (mod : StatefulModel E H A M C)
    (R : PhysState E H → PhysState E H → Prop) : Prop where
  symm : ∀ {s₁ s₂}, R s₁ s₂ → R s₂ s₁
  term : ∀ {s₁ s₂}, R s₁ s₂ → (PhysTerminal s₁ ↔ PhysTerminal s₂)
  step : ∀ {s₁ s₂}, R s₁ s₂ → ∀ (a₁ : PhysAction mod s₁),
    ∃ (a₂ : PhysAction mod s₂), a₂.stepCost = a₁.stepCost ∧ R a₁.next a₂.next

/-- Bisimilar physical states have identical sets of achievable schedule costs. -/
theorem bisim_schedule_transfer {C : CostMonoid M} {mod : StatefulModel E H A M C}
    {R : PhysState E H → PhysState E H → Prop} (hb : CostBisim mod R) :
    ∀ {s₁ s₂ : PhysState E H}, R s₁ s₂ → ∀ (p₁ : PhysSchedule mod s₁),
      ∃ (p₂ : PhysSchedule mod s₂), p₂.cost = p₁.cost := by
  intro s₁ s₂ hr p₁
  induction p₁ generalizing s₂ with
  | finish terminal =>
    exact ⟨.finish ((hb.term hr).mp terminal), rfl⟩
  | step a₁ tail ih =>
    obtain ⟨a₂, hcost, hnext⟩ := hb.step hr a₁
    obtain ⟨tail₂, htail⟩ := ih hnext
    refine ⟨.step a₂ tail₂, ?_⟩
    simp only [PhysSchedule.cost, hcost, htail]

/-- A state abstraction `q : PhysState → Q` is a valid cost-preserving quotient
when its kernel is a `CostBisim`. -/
def ValidQuotient {C : CostMonoid M} (mod : StatefulModel E H A M C)
    {Q : Type q} (qMap : PhysState E H → Q) : Prop :=
  CostBisim mod (fun s₁ s₂ => qMap s₁ = qMap s₂)

/-- Any Pareto Bellman certificate defined purely on a valid quotient `Q` lifts
to global Pareto optimality on the full physical state space. -/
theorem quotient_bellman_optimal {C : CostMonoid M} {mod : StatefulModel E H A M C}
    {Q : Type q} (qMap : PhysState E H → Q) (_hq : ValidQuotient mod qMap)
    (qFrontier : Q → M → Prop)
    (qTerm : ∀ s, PhysTerminal s → qFrontier (qMap s) C.zero)
    (qStep : ∀ {s : PhysState E H} (a : PhysAction mod s) {y : M},
      qFrontier (qMap a.next) y → ∃ x, qFrontier (qMap s) x ∧ C.le x (C.add a.stepCost y))
    {s : PhysState E H} (p : PhysSchedule mod s) :
    ∃ x, qFrontier (qMap s) x ∧ C.le x p.cost :=
  pareto_bellman_optimal ⟨qTerm, qStep⟩ p

/-- Greatest cost-preserving bisimulation (Tarski union of all bisimulations). -/
def MaxBisim {C : CostMonoid M} (mod : StatefulModel E H A M C)
    (s₁ s₂ : PhysState E H) : Prop :=
  ∃ R : PhysState E H → PhysState E H → Prop, CostBisim mod R ∧ R s₁ s₂

theorem maxBisim_refl {C : CostMonoid M} (mod : StatefulModel E H A M C)
    (s : PhysState E H) : MaxBisim mod s s :=
  ⟨Eq, {
    symm := Eq.symm
    term := fun h => h ▸ Iff.rfl
    step := fun h a => h ▸ ⟨a, rfl, rfl⟩
  }, rfl⟩

theorem maxBisim_symm {C : CostMonoid M} {mod : StatefulModel E H A M C}
    {s₁ s₂ : PhysState E H} (h : MaxBisim mod s₁ s₂) : MaxBisim mod s₂ s₁ := by
  obtain ⟨R, hR, hr⟩ := h
  exact ⟨R, hR, hR.symm hr⟩

theorem maxBisim_trans {C : CostMonoid M} {mod : StatefulModel E H A M C}
    {s₁ s₂ s₃ : PhysState E H}
    (h₁₂ : MaxBisim mod s₁ s₂) (h₂₃ : MaxBisim mod s₂ s₃) :
    MaxBisim mod s₁ s₃ := by
  obtain ⟨R₁, hR₁, hr₁⟩ := h₁₂
  obtain ⟨R₂, hR₂, hr₂⟩ := h₂₃
  let Comp (x z : PhysState E H) : Prop :=
    (∃ y, R₁ x y ∧ R₂ y z) ∨ (∃ y, R₂ x y ∧ R₁ y z)
  have hComp : CostBisim mod Comp := {
    symm := by
      intro x z h
      rcases h with ⟨y, h1, h2⟩ | ⟨y, h2, h1⟩
      · exact .inr ⟨y, hR₂.symm h2, hR₁.symm h1⟩
      · exact .inl ⟨y, hR₁.symm h1, hR₂.symm h2⟩
    term := by
      intro x z h
      rcases h with ⟨y, h1, h2⟩ | ⟨y, h2, h1⟩
      · exact (hR₁.term h1).trans (hR₂.term h2)
      · exact (hR₂.term h2).trans (hR₁.term h1)
    step := by
      intro x z h a₁
      rcases h with ⟨y, h1, h2⟩ | ⟨y, h2, h1⟩
      · obtain ⟨a₂, hc1, hn1⟩ := hR₁.step h1 a₁
        obtain ⟨a₃, hc2, hn2⟩ := hR₂.step h2 a₂
        exact ⟨a₃, hc2.trans hc1, .inl ⟨a₂.next, hn1, hn2⟩⟩
      · obtain ⟨a₂, hc2, hn2⟩ := hR₂.step h2 a₁
        obtain ⟨a₃, hc1, hn1⟩ := hR₁.step h1 a₂
        exact ⟨a₃, hc1.trans hc2, .inr ⟨a₂.next, hn2, hn1⟩⟩
  }
  exact ⟨Comp, hComp, .inl ⟨s₂, hr₁, hr₂⟩⟩

/-- `MaxBisim` is itself a cost-preserving bisimulation. -/
theorem maxBisim_is_bisim {C : CostMonoid M} (mod : StatefulModel E H A M C) :
    CostBisim mod (MaxBisim mod) where
  symm := maxBisim_symm
  term := by
    rintro s₁ s₂ ⟨R, hR, hr⟩
    exact hR.term hr
  step := by
    rintro s₁ s₂ ⟨R, hR, hr⟩ a₁
    obtain ⟨a₂, hcost, hnext⟩ := hR.step hr a₁
    exact ⟨a₂, hcost, ⟨R, hR, hnext⟩⟩

/-- Canonical setoid and Minimal Sufficient State Quotient `MinState`. -/
def maxBisimSetoid {C : CostMonoid M} (mod : StatefulModel E H A M C) :
    Setoid (PhysState E H) where
  r := MaxBisim mod
  iseqv := ⟨maxBisim_refl mod, maxBisim_symm, maxBisim_trans⟩

abbrev MinState {C : CostMonoid M} (mod : StatefulModel E H A M C) :=
  Quotient (maxBisimSetoid mod)

def minQuot {C : CostMonoid M} (mod : StatefulModel E H A M C)
    (s : PhysState E H) : MinState mod :=
  Quotient.mk _ s

theorem minQuot_valid {C : CostMonoid M} (mod : StatefulModel E H A M C) :
    ValidQuotient mod (minQuot mod) := by
  have heq : (fun s₁ s₂ => minQuot mod s₁ = minQuot mod s₂) = MaxBisim mod := by
    funext s₁ s₂
    exact propext ⟨Quotient.exact, @Quotient.sound _ (maxBisimSetoid mod) s₁ s₂⟩
  simpa [ValidQuotient, heq] using maxBisim_is_bisim mod

/-- Universality (Coarsest / Minimal Sufficient State Theorem):
EVERY valid cost-preserving quotient `q` refines `minQuot` — two states merged
by `q` are guaranteed to be merged in `MinState`, and `minQuot` factors through
every valid abstraction. -/
theorem maxBisim_coarsest {C : CostMonoid M} (mod : StatefulModel E H A M C)
    {Q : Type q} (qMap : PhysState E H → Q) (hq : ValidQuotient mod qMap)
    {s₁ s₂ : PhysState E H} (heq : qMap s₁ = qMap s₂) :
    minQuot mod s₁ = minQuot mod s₂ :=
  Quotient.sound ⟨fun x y => qMap x = qMap y, hq, heq⟩

/-- Collapse theorem: when legality and cost depend only on the completed
down-set `done`, the hardware state `H` is redundant and `MinState` collapses
onto `Scheduler.State E`. -/
theorem downset_sufficient_when_stateless {C : CostMonoid M}
    (mod : StatefulModel E H A M C)
    (hLegal : ∀ s₁ s₂ a, s₁.done = s₂.done → (mod.legal s₁ a ↔ mod.legal s₂ a))
    (hCost : ∀ s₁ s₂ a, s₁.done = s₂.done → mod.cost s₁ a = mod.cost s₂ a)
    {s₁ s₂ : PhysState E H} (hd : s₁.done = s₂.done) :
    minQuot mod s₁ = minQuot mod s₂ := by
  have hq : ValidQuotient mod (fun s : PhysState E H => s.done) := {
    symm := Eq.symm
    term := by
      intro s₁ s₂ h
      cases s₁ with | mk d₁ hw₁ =>
      cases s₂ with | mk d₂ hw₂ =>
      dsimp at h
      subst h
      exact Iff.rfl
    step := by
      intro s₁ s₂ h a₁
      cases s₁ with | mk d₁ hw₁ =>
      cases s₂ with | mk d₂ hw₂ =>
      dsimp at h
      subst h
      refine ⟨{
        impl := a₁.impl
        allowed := (hLegal ⟨d₁, hw₁⟩ ⟨d₁, hw₂⟩ a₁.impl rfl).mp a₁.allowed
        nonempty := a₁.nonempty
        fresh := a₁.fresh
        ready := a₁.ready
      }, ?_, rfl⟩
      exact (hCost ⟨d₁, hw₁⟩ ⟨d₁, hw₂⟩ a₁.impl rfl).symm
  }
  exact maxBisim_coarsest mod (fun s => s.done) hq hd

end Stateful

/-! ## 4. Constructive Separation Witness: Why Down-Sets Fail Under Graph Caching -/

section SeparationWitness

private def emptyEdge : Unit → Unit → Prop := fun _ _ => False

/-- A 1-node DAG with a 1-bit hardware cache state (`false` = cold cost 10,
`true` = warm graph cache cost 1). -/
private def cacheModel : StatefulModel emptyEdge Bool Unit Nat natAddCost where
  block _ _ := True
  legal _ _ := True
  nextH _ _ := true
  cost s _ := if s.hw then 1 else 10

private def emptyDone : Scheduler.State emptyEdge where
  done _ := False
  closed := by intro _ _ e; exact False.elim e

private def coldState : PhysState emptyEdge Bool := ⟨emptyDone, false⟩
private def warmState : PhysState emptyEdge Bool := ⟨emptyDone, true⟩

/-- Two physical states with the exact same completed down-set (`emptyDone`)
cannot be merged into the same minimal sufficient state once caching affects
cost. This formalizes why `done` alone is insufficient on real hardware. -/
theorem stateful_separates_downset :
    coldState.done = warmState.done ∧
    minQuot cacheModel coldState ≠ minQuot cacheModel warmState := by
  refine ⟨rfl, ?_⟩
  intro hEq
  have hBisim : MaxBisim cacheModel coldState warmState := Quotient.exact hEq
  let aCold : PhysAction cacheModel coldState := {
    impl := ()
    allowed := trivial
    nonempty := ⟨(), trivial⟩
    fresh := fun _ _ h => h
    ready := fun _ _ e _ => False.elim e
  }
  obtain ⟨aWarm, hCost, _⟩ := (maxBisim_is_bisim cacheModel).step hBisim aCold
  have h10 : aCold.stepCost = 10 := rfl
  have h1 : aWarm.stepCost = 1 := rfl
  rw [h1, h10] at hCost
  exact absurd hCost (by decide)

end SeparationWitness

/-! ## 5. Exact Structural Decomposition: Barrier Cuts & Antichain Frontiers -/

section Decomposition

variable {V : Type u} {E : V → V → Prop}

/-- A directed barrier cut partitions non-barrier vertices into left `L` and
right `R` such that no path goes from `R` to `L`, and every path from `L` to
`R` passes through some barrier `b ∈ B`. -/
structure BarrierCut (E : V → V → Prop) (B L R : V → Prop) : Prop where
  disjoint_LB : ∀ x, L x → ¬ B x
  disjoint_RB : ∀ x, R x → ¬ B x
  disjoint_LR : ∀ x, L x → ¬ R x
  no_back : ∀ x y, L x → R y → ¬ Path E y x
  all_forward_through_B : ∀ x y, L x → R y → Path E x y →
    ∃ b, B b ∧ Path E x b ∧ Path E b y

/-- No barrier-free order-convex region can contain both a left vertex `l` and
a right vertex `r` connected by a directed path across a barrier cut. -/
theorem barrier_blocks_convex_crossing {B L R K : V → Prop}
    (cut : BarrierCut E B L R)
    (hConv : OrderConvex E K)
    (hNoB : ∀ x, K x → ¬ B x)
    {l r : V} (hl : L l) (hr : R r) (hkl : K l) (hkr : K r)
    (p : Path E l r) : False := by
  obtain ⟨b, hb, plb, pbr⟩ := cut.all_forward_through_B l r hl hr p
  exact hNoB b (hConv hkl hkr plb pbr) hb

/-- Undirected reachability restricted to a vertex subset `K`. -/
inductive UPath (E : V → V → Prop) (K : V → Prop) : V → V → Prop where
  | refl {x} : K x → UPath E K x x
  | fwd {x y z} : UPath E K x y → K z → E y z → UPath E K x z
  | bwd {x y z} : UPath E K x y → K z → E z y → UPath E K x z

/-- If every edge incident to `L` and `R` passes through barriers `B` (so there
is no direct edge between `L` and `R`), then NO connected barrier-free region
(even before checking convexity!) can straddle `L` and `R`. -/
theorem barrier_separates_connected_regions {L R K : V → Prop}
    (hCover : ∀ x, K x → L x ∨ R x)
    (hNoEdgeLR : ∀ x y, L x → R y → ¬ E x y)
    (hNoEdgeRL : ∀ x y, R x → L y → ¬ E x y)
    {x y : V} (p : UPath E K x y) :
    (L x → L y) ∧ (R x → R y) := by
  induction p with
  | refl _ => exact ⟨id, id⟩
  | @fwd u v _ hkv e ih =>
    constructor
    · intro hlx
      have hlu := ih.1 hlx
      rcases hCover v hkv with hlv | hrv
      · exact hlv
      · exact False.elim (hNoEdgeLR u v hlu hrv e)
    · intro hrx
      have hru := ih.2 hrx
      rcases hCover v hkv with hlv | hrv
      · exact False.elim (hNoEdgeRL u v hru hlv e)
      · exact hrv
  | @bwd u v _ hkv e ih =>
    constructor
    · intro hlx
      have hlu := ih.1 hlx
      rcases hCover v hkv with hlv | hrv
      · exact hlv
      · exact False.elim (hNoEdgeRL v u hrv hlu e)
    · intro hrx
      have hru := ih.2 hrx
      rcases hCover v hkv with hlv | hrv
      · exact False.elim (hNoEdgeLR v u hlv hru e)
      · exact hrv

/-- Maximal elements (the frontier antichain) of a completed down-set. -/
def FrontierAntichain (E : V → V → Prop) (s : Scheduler.State E) (m : V) : Prop :=
  s.done m ∧ ∀ y, s.done y → ¬ Path E m y

/-- On any DAG whose forward relation is converse-well-founded (in particular
every finite DAG), a down-set is uniquely determined by its maximal-element
antichain frontier. Thus encoding completed sets by their narrow frontier
antichain is a lossless bijection onto the order-ideal lattice `J(P)`. -/
theorem downset_eq_of_antichain_eq
    (wfFwd : WellFounded (fun y x => Path E x y))
    {s₁ s₂ : Scheduler.State E}
    (hFront : ∀ m, FrontierAntichain E s₁ m ↔ FrontierAntichain E s₂ m) :
    s₁.done = s₂.done := by
  have sub : ∀ (a b : Scheduler.State E),
      (∀ m, FrontierAntichain E a m → FrontierAntichain E b m) →
      ∀ x, a.done x → b.done x := by
    intro a b hAB x
    induction x using wfFwd.induction with
    | h x ih =>
      intro hax
      by_cases hmax : ∀ y, a.done y → ¬ Path E x y
      · exact (hAB x ⟨hax, hmax⟩).1
      · have hex : ∃ y, a.done y ∧ Path E x y := by
          apply Classical.byContradiction
          intro hno
          exact hmax (fun y hay pxy => hno ⟨y, hay, pxy⟩)
        obtain ⟨y, hay, pxy⟩ := hex
        exact b.downward pxy (ih y pxy hay)
  funext x
  exact propext ⟨sub s₁ s₂ (fun m hm => (hFront m).mp hm) x,
                 sub s₂ s₁ (fun m hm => (hFront m).mpr hm) x⟩

end Decomposition

end RKF.MinimalStateFrontier
