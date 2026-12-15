import Init

/-!
# Joint region discovery for a dependency graph

An edge goes from a producer to a consumer. Contracting a single region
identifies all its vertices and discards precisely its internal edges. A
path has positive length, so acyclicity excludes self-loops. All results
allow empty and disconnected regions. No finiteness assumption is needed
for the graph results. The evaluation theorem separately requires
well-founded dependencies outside the region.
-/

namespace RKF.BoundaryDiscovery

universe u v
variable {V : Type u} {E : V → V → Prop} {R : V → Prop} {x y z : V}

/-- A nonempty, finite directed walk. Vertices may repeat. -/
inductive Path (E : V → V → Prop) : V → V → Prop where
  | edge {x y : V} : E x y → Path E x y
  | snoc {x y z : V} : Path E x y → E y z → Path E x z

theorem Path.trans (p : Path E x y) (q : Path E y z) : Path E x z := by
  induction q with
  | edge e => exact .snoc p e
  | snoc _ e ih => exact .snoc ih e

def Acyclic (E : V → V → Prop) : Prop := ∀ x, ¬ Path E x x

/-- Every vertex strictly between two members of the region belongs to it. -/
def OrderConvex (E : V → V → Prop) (R : V → Prop) : Prop :=
  ∀ ⦃l m r⦄, R l → R r → Path E l m → Path E m r → R m

/-- The only nontrivial equivalence class consists of the region itself. -/
def regionSetoid (R : V → Prop) : Setoid V where
  r a b := a = b ∨ R a ∧ R b
  iseqv := by
    constructor
    · exact fun _ => .inl rfl
    · rintro _ _ (h | ⟨ha, hb⟩)
      · exact .inl h.symm
      · exact .inr ⟨hb, ha⟩
    · rintro a b c (rfl | ⟨ha, hb⟩) h
      · exact h
      · rcases h with rfl | ⟨_, hc⟩
        · exact .inr ⟨ha, hb⟩
        · exact .inr ⟨ha, hc⟩

abbrev Node (R : V → Prop) := Quotient (regionSetoid R)

def node (R : V → Prop) (x : V) : Node R := Quotient.mk _ x

theorem node_eq : node R x = node R y ↔ x = y ∨ R x ∧ R y :=
  ⟨Quotient.exact, @Quotient.sound V (regionSetoid R) x y⟩

/-- Original edges survive unless both endpoints are in the region. -/
def Contract (E : V → V → Prop) (R : V → Prop) (a b : Node R) : Prop :=
  ∃ x y, node R x = a ∧ node R y = b ∧ E x y ∧ ¬ (R x ∧ R y)

/-- A path either has both endpoints in the region or projects to a
nonempty quotient path. The alternatives can overlap. -/
theorem project (R : V → Prop) (p : Path E x y) :
    (R x ∧ R y) ∨ Path (Contract E R) (node R x) (node R y) := by
  induction p with
  | @edge b e =>
    by_cases h : R x ∧ R b
    · exact .inl h
    · exact .inr (.edge ⟨x, b, rfl, rfl, e, h⟩)
  | @snoc b c _ e ih =>
    by_cases h : R b ∧ R c
    · rcases ih with ⟨ha, _⟩ | p
      · exact .inl ⟨ha, h.2⟩
      · rw [← node_eq.mpr (.inr h)]
        exact .inr p
    · right
      have step : Contract E R (node R b) (node R c) := ⟨b, c, rfl, rfl, e, h⟩
      rcases ih with hab | p
      · rw [node_eq.mpr (.inr hab)]
        exact .edge step
      · exact .snoc p step

/-- A quotient path can use distinct representatives of the region at
successive edges. Keep its initial and final original segments in this case.
Both are nonempty since each surviving edge is an original edge. -/
private theorem liftSegments {a b : Node R} (p : Path (Contract E R) a b) :
    ∃ x y, node R x = a ∧ node R y = b ∧
      (Path E x y ∨ ∃ i j, R i ∧ R j ∧ Path E x i ∧ Path E j y) := by
  induction p with
  | edge e =>
    obtain ⟨x, y, hx, hy, edge, _⟩ := e
    exact ⟨x, y, hx, hy, .inl (.edge edge)⟩
  | snoc _ e ih =>
    obtain ⟨x, y, hx, hy, prev⟩ := ih
    obtain ⟨w, z, hw, hz, edge, _⟩ := e
    refine ⟨x, z, hx, hz, ?_⟩
    rcases node_eq.mp (hy.trans hw.symm) with rfl | ⟨ry, rw'⟩
    · rcases prev with p | ⟨i, j, ri, rj, pi, pj⟩
      · exact .inl (.snoc p edge)
      · exact .inr ⟨i, j, ri, rj, pi, .snoc pj edge⟩
    · rcases prev with p | ⟨i, _, ri, _, pi, _⟩
      · exact .inr ⟨y, w, ry, rw', p, .edge edge⟩
      · exact .inr ⟨i, w, ri, rw', pi, .edge edge⟩

/-- Expose the last edge of a closed path and rotate the path to its source. -/
private theorem rotateCycle (p : Path E x x) : ∃ y, E y x ∧ Path E y y := by
  cases p with
  | edge e => exact ⟨_, e, .edge e⟩
  | snoc q e => exact ⟨_, e, (Path.edge e).trans q⟩

/-- Some vertex of every quotient cycle represents an outside singleton. -/
private theorem outsideCycle {a : Node R} (p : Path (Contract E R) a a) :
    ∃ x, ¬ R x ∧ Path (Contract E R) (node R x) (node R x) := by
  obtain ⟨_, ⟨x, y, rfl, rfl, _, visible⟩, q⟩ := rotateCycle p
  by_cases hx : R x
  · exact ⟨y, fun hy => visible ⟨hx, hy⟩, p⟩
  · exact ⟨x, hx, q⟩

/-- Exact criterion, including inputs with cycles wholly inside the region.
An original cycle through any outside vertex survives contraction. The
other obstruction is a path that leaves the region and then reenters it. -/
theorem contract_acyclic_iff :
    Acyclic (Contract E R) ↔ OrderConvex E R ∧ (∀ x, ¬ R x → ¬ Path E x x) := by
  constructor
  · intro ac
    constructor
    · intro l m r hl hr p q
      by_cases hm : R m
      · exact hm
      · rcases project R p with h | pp
        · exact h.2
        rcases project R q with h | qq
        · exact h.1
        rw [node_eq.mpr (.inr (And.intro hl hr))] at pp
        exact (ac _ (qq.trans pp)).elim
    · intro x hx p
      rcases project R p with h | pp
      · exact hx h.1
      · exact ac _ pp
  · rintro ⟨convex, outside⟩ a p
    obtain ⟨x, hx, q⟩ := outsideCycle p
    obtain ⟨y, z, hy, hz, seg⟩ := liftSegments q
    have ey : y = x := (node_eq.mp hy).resolve_right (fun h => hx h.2)
    have ez : z = x := (node_eq.mp hz).resolve_right (fun h => hx h.2)
    subst y z
    rcases seg with cycle | ⟨_, _, ri, rj, pi, pj⟩
    · exact outside x hx cycle
    · exact hx (convex rj ri pj pi)

/-- A region of a DAG contracts to a DAG exactly when it is order convex. -/
theorem dag_contract_iff (dag : Acyclic E) :
    Acyclic (Contract E R) ↔ OrderConvex E R :=
  contract_acyclic_iff.trans ⟨And.left, fun h => ⟨h, fun x _ => dag x⟩⟩

section Hull

variable {S : V → Prop}

/-- Intersection of reflexive forward and backward reachability from the
seed set. The two witnesses need not be the same seed. -/
def Hull (E : V → V → Prop) (S : V → Prop) (m : V) : Prop :=
  (∃ l, S l ∧ (l = m ∨ Path E l m)) ∧
  (∃ r, S r ∧ (m = r ∨ Path E m r))

theorem seed_in_hull (h : S x) : Hull E S x :=
  ⟨⟨x, h, .inl rfl⟩, ⟨x, h, .inl rfl⟩⟩

theorem hull_convex : OrderConvex E (Hull E S) := by
  intro a m b ha hb p q
  obtain ⟨l, sl, left⟩ := ha.1
  obtain ⟨r, sr, right⟩ := hb.2
  refine ⟨⟨l, sl, .inr ?_⟩, ⟨r, sr, .inr ?_⟩⟩
  · rcases left with rfl | path
    · exact p
    · exact path.trans p
  · rcases right with rfl | path
    · exact q
    · exact q.trans path

/-- In a DAG, the hull is the least region that includes every seed and
can be replaced by one vertex without introducing a cycle. Minimality is
by inclusion. No cost or hardware feasibility assumption enters this result. -/
theorem hull_least_safe (dag : Acyclic E) (S : V → Prop) :
    (∀ x, S x → Hull E S x) ∧ Acyclic (Contract E (Hull E S)) ∧
    ∀ R : V → Prop, (∀ x, S x → R x) → Acyclic (Contract E R) →
      ∀ x, Hull E S x → R x := by
  refine ⟨fun _ => seed_in_hull, (dag_contract_iff dag).mpr hull_convex, ?_⟩
  rintro R contains safe x ⟨⟨l, sl, left⟩, ⟨r, sr, right⟩⟩
  rcases left with rfl | p
  · exact contains _ sl
  rcases right with rfl | q
  · exact contains _ sr
  exact (dag_contract_iff dag).mp safe (contains l sl) (contains r sr) p q

end Hull

section Interface

/-- Retain each region value that is either directly observed or read by
at least one outside consumer. -/
def LiveOut (E : V → V → Prop) (R observed : V → Prop) (x : V) : Prop :=
  R x ∧ (observed x ∨ ∃ y, ¬ R y ∧ E x y)

/-- Each outside vertex uses a fixed pure function of its predecessors.
Values may have different types at different vertices. Constant functions
can represent shared input data. -/
def EvaluatesOutside (E : V → V → Prop) (R : V → Prop) {T : V → Type v}
    (step : (x : V) → ((y : V) → E y x → T y) → T x)
    (values : (x : V) → T x) : Prop :=
  ∀ x, ¬ R x → values x = step x (fun y _ => values y)

/-- A replacement preserving the live-outs preserves all exterior values
and observations. The two evaluations use identical outside functions and
may differ arbitrarily inside the region off the interface. Well-foundedness
is required only on the induced outside graph, since acyclicity alone does
not rule out infinite descending dependency chains. -/
theorem liveOut_sufficient {observed : V → Prop} {T : V → Type v}
    {step : (x : V) → ((y : V) → E y x → T y) → T x}
    {before after : (x : V) → T x}
    (wf : WellFounded (fun x y => ¬ R x ∧ ¬ R y ∧ E x y))
    (h₁ : EvaluatesOutside E R step before)
    (h₂ : EvaluatesOutside E R step after)
    (agree : ∀ x, LiveOut E R observed x → before x = after x) :
    (∀ x, ¬ R x → before x = after x) ∧
    (∀ x, observed x → before x = after x) := by
  have outside : ∀ x, ¬ R x → before x = after x := by
    intro x
    induction x using wf.induction with
    | h x ih =>
      intro hx
      rw [h₁ x hx, h₂ x hx]
      apply congrArg (step x)
      funext y edge
      by_cases hy : R y
      · exact agree y ⟨hy, .inr ⟨x, hx, edge⟩⟩
      · exact ih y ⟨hy, hx, edge⟩ hy
  refine ⟨outside, ?_⟩
  intro x obs
  by_cases hx : R x
  · exact agree x ⟨hx, .inl obs⟩
  · exact outside x hx

end Interface

namespace Scheduler

universe w
variable {A : Type w}

/-- The completed operations form a down-set of the dependency order.
Closure under immediate predecessors suffices by induction on paths. -/
structure State (E : V → V → Prop) where
  done : V → Prop
  closed : ∀ ⦃x y⦄, E x y → done y → done x

theorem State.downward (s : State E) (p : Path E x y) (hy : s.done y) : s.done x := by
  induction p with
  | edge e => exact s.closed e hy
  | snoc _ e ih => exact ih (s.closed e hy)

def Terminal (s : State E) : Prop := ∀ x, s.done x

/-- Distinct implementations can cover the same block. Legality may impose
further constraints. Measured time is a nonnegative number of ticks and
can depend on the completed set and the chosen implementation. -/
structure Model (E : V → V → Prop) (A : Type w) where
  block : A → V → Prop
  legal : State E → A → Prop
  ticks : State E → A → Nat

/-- A legal action covers a nonempty set of fresh operations. Every
external predecessor is already complete. Internal dependencies are
handled by the chosen implementation of the block. -/
structure Action (M : Model E A) (s : State E) where
  impl : A
  allowed : M.legal s impl
  nonempty : ∃ x, M.block impl x
  fresh : ∀ x, M.block impl x → ¬ s.done x
  ready : ∀ ⦃x y⦄, E x y → M.block impl y → s.done x ∨ M.block impl x

variable {M : Model E A} {s : State E}

/-- The completed set grows by exactly the selected block. -/
def Action.next (a : Action M s) : State E where
  done x := s.done x ∨ M.block a.impl x
  closed := by
    intro x y e hy
    rcases hy with old | new
    · exact .inl (s.closed e old)
    · exact a.ready e new

def Action.cost (a : Action M s) : Nat := M.ticks s a.impl

/-- The difference between consecutive down-sets is convex. A path from
one newly executed operation to another cannot pass through an old one. -/
theorem Action.convex (a : Action M s) : OrderConvex E (M.block a.impl) := by
  intro l m r hl hr p q
  rcases a.next.downward q (.inr hr) with old | new
  · exact (a.fresh l hl (s.downward p old)).elim
  · exact new

theorem Action.safe (a : Action M s) (dag : Acyclic E) :
    Acyclic (Contract E (M.block a.impl)) :=
  (dag_contract_iff dag).mpr a.convex

/-- A finite legal schedule, indexed by its starting state. Stopping is
permitted only when all operations are complete. -/
inductive Schedule (M : Model E A) : State E → Type (max u w) where
  | finish {s : State E} (terminal : Terminal s) : Schedule M s
  | step {s : State E} (a : Action M s) (tail : Schedule M a.next) : Schedule M s

def Schedule.cost {s : State E} (p : Schedule M s) : Nat :=
  match p with
  | .finish _ => 0
  | .step a tail => a.cost + tail.cost

/-- A potential provides lower bounds for every legal action. -/
structure Bellman (M : Model E A) (potential : State E → Nat) : Prop where
  zero : ∀ s, Terminal s → potential s = 0
  bound : ∀ {s : State E} (a : Action M s),
    potential s ≤ a.cost + potential a.next

def Schedule.Tight (potential : State E → Nat) {s : State E} (p : Schedule M s) : Prop :=
  match p with
  | .finish _ => True
  | .step a tail => potential s = a.cost + potential a.next ∧ tail.Tight potential

variable {potential : State E → Nat}

theorem Bellman.lower_bound (cert : Bellman M potential) (p : Schedule M s) :
    potential s ≤ p.cost := by
  induction p with
  | finish terminal => exact Nat.le_of_eq (cert.zero _ terminal)
  | step a _ ih => exact Nat.le_trans (cert.bound a) (Nat.add_le_add_left ih a.cost)

theorem Bellman.tight_cost (cert : Bellman M potential) (p : Schedule M s)
    (tight : p.Tight potential) : potential s = p.cost := by
  induction p with
  | finish terminal => exact cert.zero _ terminal
  | step a tail ih =>
    simp only [Schedule.Tight] at tight
    exact tight.1.trans (congrArg (Nat.add a.cost) (ih tight.2))

/-- A tight terminal schedule minimizes total charged time among *all*
legal terminal schedules from the same state. The theorem assumes the
selected schedule exists and costs add. It needs no greedy-choice or
acyclicity hypothesis beyond the finite schedule witness. -/
theorem bellman_optimal (cert : Bellman M potential) (chosen : Schedule M s)
    (tight : chosen.Tight potential) :
    ∀ other : Schedule M s, chosen.cost ≤ other.cost := by
  intro other
  rw [← cert.tight_cost chosen tight]
  exact cert.lower_bound other

end Scheduler

end RKF.BoundaryDiscovery
