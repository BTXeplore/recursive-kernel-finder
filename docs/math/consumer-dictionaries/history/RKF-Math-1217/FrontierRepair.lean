import MinimalStateFrontier

open RKF.MinimalStateFrontier

namespace FrontierRepair

universe u v w z

variable {V : Type u} {E : V → V → Prop} {H : Type v} {A : Type w} {M : Type z}

/-- Each proposed point has a legal schedule as a witness. -/
def Realizable {C : CostMonoid M} (model : StatefulModel E H A M C)
    (frontier : PhysState E H → M → Prop) : Prop :=
  ∀ {s x}, frontier s x → ∃ p : PhysSchedule model s, p.cost = x

/-- A schedule that attains a minimum over natural scores exists whenever
there is at least one schedule. No finiteness assumption is necessary. -/
theorem attained {T : Type u} (score : T → Nat) (w : T) :
    ∃ t : T, ∀ t' : T, score t ≤ score t' := by
  classical
  suffices h : ∀ n : Nat, (∃ t, score t = n) → ∃ t, ∀ t', score t ≤ score t' from
    h (score w) ⟨w, rfl⟩
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    rintro ⟨t, ht⟩
    by_cases h : ∃ t', score t' < n
    · obtain ⟨t', ht'⟩ := h
      exact ih (score t') ht' ⟨t', rfl⟩
    · exact ⟨t, fun t' => ht ▸ Nat.le_of_not_lt (fun h' => h ⟨t', h'⟩)⟩

/-- The minimum is attained by a legal plan whose cost is actually on the
frontier, for every monotone natural-valued objective. -/
theorem frontier_attains_min
    {C : CostMonoid M} {model : StatefulModel E H A M C}
    {frontier : PhysState E H → M → Prop}
    (cert : ParetoBellman model frontier) (real : Realizable model frontier)
    (score : M → Nat) (mono : ∀ {x y}, C.le x y → score x ≤ score y)
    {s : PhysState E H} (w : PhysSchedule model s) :
    ∃ p : PhysSchedule model s, frontier s p.cost ∧
      (∀ q : PhysSchedule model s, score p.cost ≤ score q.cost) ∧
      (∀ x, frontier s x → score p.cost ≤ score x) := by
  obtain ⟨q, hq⟩ := attained (fun p : PhysSchedule model s => score p.cost) w
  obtain ⟨x, hx, hxq⟩ := pareto_bellman_optimal cert q
  obtain ⟨p, hp⟩ := real hx
  have optimal : ∀ r : PhysSchedule model s, score p.cost ≤ score r.cost := by
    intro r
    rw [hp]
    exact Nat.le_trans (mono hxq) (hq r)
  refine ⟨p, hp.symm ▸ hx, optimal, ?_⟩
  intro y hy
  obtain ⟨r, hr⟩ := real hy
  rw [← hr]
  exact optimal r

theorem horizon_attains_min
    {model : StatefulModel E H A (Nat × Nat) amortizedCost}
    {frontier : PhysState E H → (Nat × Nat) → Prop}
    (cert : ParetoBellman model frontier) (real : Realizable model frontier)
    (n : Nat) {s : PhysState E H} (w : PhysSchedule model s) :
    ∃ p : PhysSchedule model s, frontier s p.cost ∧
      (∀ q : PhysSchedule model s, evalHorizon n p.cost ≤ evalHorizon n q.cost) ∧
      (∀ x, frontier s x → evalHorizon n p.cost ≤ evalHorizon n x) :=
  frontier_attains_min cert real (evalHorizon n) (evalHorizon_mono n) w

/-- A realizable Bellman antichain equals the exact Pareto set for an
antisymmetric order. Antisymmetry is not a field of CostMonoid. -/
theorem exact_frontier
    {C : CostMonoid M} {model : StatefulModel E H A M C}
    {frontier : PhysState E H → M → Prop}
    (cert : ParetoBellman model frontier) (real : Realizable model frontier)
    (anti : ∀ {x y}, C.le x y → C.le y x → x = y)
    (chain : ∀ {s x y}, frontier s x → frontier s y → C.le x y → x = y)
    (s : PhysState E H) (x : M) :
    frontier s x ↔ (∃ p : PhysSchedule model s, p.cost = x) ∧
      (∀ q : PhysSchedule model s, C.le q.cost x → q.cost = x) := by
  constructor
  · intro hx
    refine ⟨real hx, ?_⟩
    intro q hqx
    obtain ⟨y, hy, hyq⟩ := pareto_bellman_optimal cert q
    have hxy : y = x := chain hy hx (C.le_trans hyq hqx)
    exact anti hqx (hxy ▸ hyq)
  · rintro ⟨⟨p, hp⟩, hmin⟩
    obtain ⟨y, hy, hyp⟩ := pareto_bellman_optimal cert p
    obtain ⟨q, hq⟩ := real hy
    have hqx : C.le q.cost x := by rw [hq, ← hp]; exact hyp
    exact (hq.symm.trans (hmin q hqx)) ▸ hy

#print axioms horizon_attains_min
#print axioms exact_frontier

end FrontierRepair
