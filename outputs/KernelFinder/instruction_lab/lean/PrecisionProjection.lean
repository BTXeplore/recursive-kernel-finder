import ContractionPipeline

namespace ContractionPipeline
open PrecisionLattice PipelineBounds ContractionTiling

/-- The strip enumerator uses a single buffer and the least depth. Those must be legal grid choices. -/
structure StripRealizable (g : Grid) : Prop where
  rows : ∀ m ∈ g.rows, 0 < m
  cols : ∀ n ∈ g.cols, 0 < n
  depth : ∃ k, g.depths.min? = some k ∧ 0 < k
  buffer : 1 ∈ g.buffers

private theorem legal_cost_mem {g : Grid} {d : Device} {x : Choice} (h : Legal d g x) :
    (g.score d x).hwCost ∈ g.stripCosts d x.a x.b := by
  obtain ⟨_, _, hm, hn, hk, _, _, _, _, hb, hc⟩ := h
  obtain ⟨_, hmin, hle⟩ := min_le_member hk
  have cap := Nat.le_trans (floor_footprint _ x.tile hle hb) hc
  apply List.mem_flatMap.mpr
  refine ⟨x.tile.tm, hm, List.mem_filterMap.mpr ⟨x.tile.tn, hn, ?_⟩⟩
  simp only [hmin, Option.getD_some, cap, ↓reduceIte]
  rfl

/-- The cheapest strip for a fixed precision pair has a feasible tile, and beats every legal tile
    for that very pair. Error stays identical because Grid.error depends only on a and b. -/
theorem precision_pair_minimum {g : Grid} {d : Device} (hg : StripRealizable g)
    {a b : DType} (ha : a ∈ d.formats) (hb : b ∈ d.formats) {cost : Nat}
    (hmin : (g.stripCosts d a b).min? = some cost) :
    ∃ t, Legal d g ⟨a,b,t⟩ ∧ g.score d ⟨a,b,t⟩ = ⟨cost,g.error a b⟩ ∧
      ∀ u, Legal d g ⟨a,b,u⟩ → cost ≤ (g.score d ⟨a,b,u⟩).hwCost := by
  obtain ⟨k, hk, hpos⟩ := hg.depth
  obtain ⟨mem, low⟩ := List.min?_eq_some_iff.mp hmin
  obtain ⟨m, hm, hcols⟩ := List.mem_flatMap.mp mem
  obtain ⟨n, hn, step⟩ := List.mem_filterMap.mp hcols
  simp only [hk, Option.getD_some] at step
  split at step <;> simp_all only [Option.some.injEq, reduceCtorEq]
  rename_i hfit
  let t : TileSpec := ⟨m,n,k,1⟩
  refine ⟨t, ⟨ha,hb,hm,hn,(List.min?_eq_some_iff.mp hk).1,hg.buffer,
    hg.rows m hm, hg.cols n hn,hpos,Nat.le_refl 1,hfit⟩, ?_, ?_⟩
  · exact congrArg (fun v => JointScore.mk v (g.error a b)) step
  · intro u hu
    exact low _ (legal_cost_mem (d := d) (g := g) (x := ⟨a,b,u⟩) hu)

/-- Logical input elements of this contraction held in literal E2M1, counted per operand use. -/
def Grid.fp4InputElements (g : Grid) (x : Choice) : Nat :=
  (if x.a = .fp4_e2m1 then g.m * g.k else 0) +
  (if x.b = .fp4_e2m1 then g.k * g.n else 0)

/-- Projecting a fixed input-format pair to its cheapest legal tile preserves E2M1 coverage. -/
theorem precision_pair_minimum_fp4 {g : Grid} {d : Device} (hg : StripRealizable g)
    {a b : DType} (ha : a ∈ d.formats) (hb : b ∈ d.formats) {cost : Nat}
    (hmin : (g.stripCosts d a b).min? = some cost) :
    ∃ t, Legal d g ⟨a,b,t⟩ ∧ (g.score d ⟨a,b,t⟩).hwCost = cost ∧
      ∀ u, Legal d g ⟨a,b,u⟩ →
        ParetoDom (g.score d ⟨a,b,t⟩) (g.score d ⟨a,b,u⟩) ∧
        g.fp4InputElements ⟨a,b,t⟩ = g.fp4InputElements ⟨a,b,u⟩ := by
  obtain ⟨t, ht, hs, best⟩ := precision_pair_minimum hg ha hb hmin
  have hc := congrArg JointScore.hwCost hs
  refine ⟨t, ht, hc, ?_⟩
  intro u hu
  exact ⟨⟨Nat.le_trans (Nat.le_of_eq hc) (best u hu), Nat.le_refl _⟩, rfl⟩

/-- At a common suffix interface, replacing a feasible prefix by a reachable one with
    lower or equal cost and error and at least as many E2M1 input elements is safe. -/
theorem fp4_coverage_safe_replacement {a b suffix : JointScore}
    {coveredA coveredB coveredSuffix byteCap errorCap : Nat}
    (dom : ParetoDom a b) (coverage : coveredB ≤ coveredA)
    (bytes : (b.add suffix).hwCost ≤ byteCap) (error : (b.add suffix).err ≤ errorCap) :
    (a.add suffix).hwCost ≤ byteCap ∧ (a.add suffix).err ≤ errorCap ∧
      coveredB + coveredSuffix ≤ coveredA + coveredSuffix := by
  obtain ⟨hc, he⟩ := paretoDom_add_right suffix dom
  exact ⟨Nat.le_trans hc bytes, Nat.le_trans he error, Nat.add_le_add_right coverage coveredSuffix⟩

private theorem precision_option_real {g : Grid} {d : Device} (hg : StripRealizable g)
    {s : JointScore} (hs : s ∈ g.options d) : Offers d g s := by
  obtain ⟨a, ha, hbs⟩ := List.mem_flatMap.mp hs
  obtain ⟨b, hb, hm⟩ := List.mem_filterMap.mp hbs
  obtain ⟨c, hmin, rfl⟩ := Option.map_eq_some_iff.mp hm
  obtain ⟨t, ht, hs, _⟩ := precision_pair_minimum hg ha hb hmin
  exact ⟨⟨a,b,t⟩, ht, hs⟩

private theorem projected_plan_real {α : Type} {gs : List α} {s : JointScore}
    {opts : α → List JointScore} {offers : α → JointScore → Prop}
    (real : ∀ g ∈ gs, ∀ a ∈ opts g, offers g a)
    (plan : Attains Listed (gs.map opts) s) : Attains offers gs s := by
  induction gs generalizing s with
  | nil => cases plan; exact .nil
  | cons g rest ih =>
    cases plan with
    | cons ha ht =>
      exact .cons (real g (.head _) _ ha) (ih (fun x hx => real x (.tail _ hx)) ht)

private theorem projected_budget_iff {α : Type} {gs : List α}
    {opts : α → List JointScore} {offers : α → JointScore → Prop}
    (cover : ∀ g a, offers g a → ∃ r ∈ opts g, ParetoDom r a)
    (real : ∀ g ∈ gs, ∀ a ∈ opts g, offers g a) (bytes error : Nat) :
    (∃ s, Attains offers gs s ∧ s.hwCost ≤ bytes ∧ s.err ≤ error) ↔
    ∃ s, Attains Listed (gs.map opts) s ∧ s.hwCost ≤ bytes ∧ s.err ≤ error := by
  constructor
  · rintro ⟨s,h,hc,he⟩
    obtain ⟨v,hv,vc,ve⟩ := reduce_plan _ cover h
    exact ⟨v,hv,Nat.le_trans vc hc,Nat.le_trans ve he⟩
  · rintro ⟨v,hv,hc,he⟩
    exact ⟨v,projected_plan_real real hv,hc,he⟩

/-- At any byte/error budget, keeping a cheapest feasible tile per precision pair gives exactly
    the same feasibility decision as the full independent-stage precision and tiling grid. -/
theorem precision_projection_iff {d : Device} {gs : List Grid}
    (hgs : ∀ g ∈ gs, StripRealizable g) (bytes error : Nat) :
    (∃ s, Attains (Offers d) gs s ∧ s.hwCost ≤ bytes ∧ s.err ≤ error) ↔
    ∃ s, Attains Listed (gs.map (Grid.options d)) s ∧ s.hwCost ≤ bytes ∧ s.err ≤ error :=
  projected_budget_iff (options_cover d) (fun g hg _ hs => precision_option_real (hgs g hg) hs) bytes error

/-- Each operand can select its own subset of the device-native formats at each stage. -/
structure PrecisionStage where
  grid : Grid
  formatsA : List DType
  formatsB : List DType

def PrecisionStage.offers (d : Device) (p : PrecisionStage) (s : JointScore) :=
  ∃ x, Legal d p.grid x ∧ x.a ∈ p.formatsA ∧ x.b ∈ p.formatsB ∧ p.grid.score d x = s

def PrecisionStage.options (d : Device) (p : PrecisionStage) : List JointScore :=
  (d.formats.filter (fun a => p.formatsA.contains a)).flatMap fun a =>
    (d.formats.filter (fun b => p.formatsB.contains b)).filterMap fun b =>
      (p.grid.stripCosts d a b).min?.map fun cost => ⟨cost, p.grid.error a b⟩

/-- Operand masks are applied before per-pair reduction. The resulting table preserves all
    simultaneous error/byte bounds on an independent pipeline, even with different masks at each stage. -/
theorem restricted_precision_projection_iff {d : Device} {ps : List PrecisionStage}
    (valid : ∀ p ∈ ps, StripRealizable p.grid) (bytes error : Nat) :
    (∃ s, Attains (PrecisionStage.offers d) ps s ∧ s.hwCost ≤ bytes ∧ s.err ≤ error) ↔
    ∃ s, Attains Listed (ps.map (PrecisionStage.options d)) s ∧ s.hwCost ≤ bytes ∧ s.err ≤ error := by
  apply projected_budget_iff
  · rintro p _ ⟨x, hx, ha, hb, rfl⟩
    obtain ⟨c, hmin, hle⟩ := min_le_member (legal_cost_mem hx)
    refine ⟨⟨c, p.grid.error x.a x.b⟩, List.mem_flatMap.mpr ⟨x.a, ?_, ?_⟩, hle, Nat.le_refl _⟩
    · exact List.mem_filter.mpr ⟨hx.1, List.contains_iff_mem.mpr ha⟩
    · exact List.mem_filterMap.mpr ⟨x.b, List.mem_filter.mpr ⟨hx.2.1, List.contains_iff_mem.mpr hb⟩,
        by simp [hmin]⟩
  · intro p hp s hs
    obtain ⟨a, ha, rest⟩ := List.mem_flatMap.mp hs
    obtain ⟨b, hb, best⟩ := List.mem_filterMap.mp rest
    obtain ⟨c, hmin, rfl⟩ := Option.map_eq_some_iff.mp best
    obtain ⟨had, hap⟩ := List.mem_filter.mp ha
    obtain ⟨hbd, hbp⟩ := List.mem_filter.mp hb
    obtain ⟨t, ht, score, _⟩ := precision_pair_minimum (valid p hp) had hbd hmin
    exact ⟨⟨a,b,t⟩, ht, List.contains_iff_mem.mp hap, List.contains_iff_mem.mp hbp, score⟩

end ContractionPipeline
