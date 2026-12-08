import RecursiveFuser.FusionBudget

namespace RecursiveFuser.FusionBudget

/-- Budget observations preserve feasibility under every traffic and capacity threshold. -/
def Attains {ι : Type} (g : ι → List (Edge ι)) (t s : ι) (cap cost : Nat) : Prop :=
  ∃ v, Runs g t s v ∧ v.peak ≤ cap ∧ v.traffic ≤ cost

/-- Every point on the right has an equally good or better witness on the left. -/
def covers (left right : List Score) : Bool :=
  right.all fun y => left.any fun x => decide (Dom x y)

theorem covers_iff {ι : Type} {g : ι → List (Edge ι)} {t a b : ι} {pa pb}
    (ha : Exact g t a pa) (hb : Exact g t b pb) :
    covers pa pb = true ↔ ∀ cap cost, Attains g t b cap cost → Attains g t a cap cost := by
  simp only [covers, List.all_eq_true, List.any_eq_true, decide_eq_true_eq]
  constructor
  · intro cov cap cost h
    obtain ⟨v, hv, hp, hc⟩ := (query_iff hb cap cost).mp h
    obtain ⟨u, hu, lt, lp⟩ := cov v hv
    exact (query_iff ha cap cost).mpr ⟨u, hu, Nat.le_trans lp hp, Nat.le_trans lt hc⟩
  · intro obs v hv
    have real := hb.real v hv
    have h := obs v.peak v.traffic ⟨v, real, Nat.le_refl _, Nat.le_refl _⟩
    obtain ⟨u, hu, hp, hc⟩ := (query_iff ha v.peak v.traffic).mp h
    exact ⟨u, hu, hc, hp⟩

structure KeepChoice (ι : Type) where
  kept : ι
  spill : Nat
  deriving DecidableEq, Repr

/-- A public output has zero dirty bytes. Charging the difference between
    the incoming and retained dirty bytes charges precisely the evicted ports. -/
theorem evicted_bytes {α : Type} (dirty : α → Nat) (keep : α → Bool) (ports : List α) :
    (ports.map dirty).sum - ((ports.filter keep).map dirty).sum =
      ((ports.filter (fun p => !(keep p))).map dirty).sum := by
  suffices (ports.map dirty).sum = ((ports.filter keep).map dirty).sum +
      ((ports.filter (fun p => !(keep p))).map dirty).sum by omega
  induction ports with
  | nil => simp
  | cons p ps ih =>
    cases h : keep p <;> simp [h, ih] <;> omega

/-- All costs of an incoming set that are not used by a direct stage are settled
    before it starts. The evicted ports add traffic only. -/
def charge (spill : Nat) (v : Score) : Score := ⟨spill + v.traffic, v.peak⟩

theorem charge_extend (spill : Nat) (v tail : Score) :
    (charge spill v).extend tail = charge spill (v.extend tail) := by
  simp [Score.extend, charge, Nat.add_assoc]

theorem charge_dom {x y : Score} (spill : Nat) (h : Dom x y) :
    Dom (charge spill x) (charge spill y) :=
  ⟨Nat.add_le_add_left h.1 _, h.2⟩

/-- Pareto pruning the direct-stage suffixes before charging this incoming
    interface's spill preserves both real witnesses and coverage. -/
theorem charge_reduction {raw kept : List Score} (spill : Nat)
    (ok : reduction raw kept = true) :
    reduction (raw.map (charge spill)) (kept.map (charge spill)) = true := by
  simp only [reduction, Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem,
    List.any_eq_true, decide_eq_true_eq] at ok ⊢
  constructor
  · intro v hv
    obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hv
    exact List.mem_map.mpr ⟨k, ok.1 k hk, rfl⟩
  · intro v hv
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hv
    obtain ⟨k, hk, dom⟩ := ok.2 r hr
    exact ⟨_, List.mem_map.mpr ⟨k, hk, rfl⟩, charge_dom spill dom⟩

def afterChoices {κ : Type} (cs : List (KeepChoice κ)) (scores : κ → List Score) : List Score :=
  cs.flatMap fun k => (scores k.kept).map (charge k.spill)

/-- The two Pareto filters used by the factored recurrence together cover
    the full enumeration, and each final score is a real score of that enumeration. -/
theorem two_level_reduction {κ : Type} (cs : List (KeepChoice κ)) (raw direct : κ → List Score)
    (out : List Score) (first : ∀ k ∈ cs, reduction (raw k.kept) (direct k.kept) = true)
    (second : reduction (afterChoices cs direct) out = true) :
    reduction (afterChoices cs raw) out = true := by
  have localCheck := fun k hk => charge_reduction k.spill (first k hk)
  simp only [reduction, Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem,
    List.any_eq_true, decide_eq_true_eq] at localCheck second ⊢
  constructor
  · intro v hv
    obtain ⟨k, hk, member⟩ := List.mem_flatMap.mp (second.1 v hv)
    exact List.mem_flatMap.mpr ⟨k, hk, (localCheck k hk).1 v member⟩
  · intro v hv
    obtain ⟨k, hk, member⟩ := List.mem_flatMap.mp hv
    obtain ⟨x, hx, xdom⟩ := (localCheck k hk).2 v member
    have shared : x ∈ afterChoices cs direct := List.mem_flatMap.mpr ⟨k, hk, hx⟩
    obtain ⟨y, hy, ydom⟩ := second.2 x shared
    exact ⟨y, hy, Nat.le_trans ydom.1 xdom.1, Nat.le_trans ydom.2 xdom.2⟩

def chargedEdge {ι κ : Type} (choice : KeepChoice κ) (e : Edge ι) : Edge ι :=
  ⟨e.dst, charge choice.spill e.weight⟩

def expanded {ι κ : Type} (choices : List (KeepChoice κ)) (direct : κ → List (Edge ι)) :
    List (Edge ι) :=
  choices.flatMap fun k => (direct k.kept).map (chargedEdge k)

/-- The concrete edge certificate compares both directions, including destination and both
    costs. Duplicates can represent equally scoring physical actions. -/
def sameEdges {ι : Type} [DecidableEq ι] (a b : List (Edge ι)) : Bool :=
  a.all (fun e => b.contains e) && b.all (fun e => a.contains e)

theorem sameEdges_iff {ι : Type} [DecidableEq ι] (a b : List (Edge ι)) :
    sameEdges a b = true ↔ ∀ e, e ∈ a ↔ e ∈ b := by
  simp only [sameEdges, Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem]
  constructor
  · rintro ⟨ab, ba⟩ e
    exact ⟨ab e, ba e⟩
  · intro h
    exact ⟨fun e => (h e).mp, fun e => (h e).mpr⟩

inductive FactoredRuns {ι κ : Type} (choices : ι → List (KeepChoice κ))
    (direct : κ → List (Edge ι)) (t : ι) : ι → Score → Prop where
  | done : FactoredRuns choices direct t t ⟨0,0⟩
  | stage {s k e v} : k ∈ choices s → e ∈ direct k.kept →
      FactoredRuns choices direct t e.dst v →
      FactoredRuns choices direct t s (charge k.spill (e.weight.extend v))

/-- A legal path of exactly the same score exists in each direction, for every
    interface, including intermediate cuts and the empty terminal schedule. -/
theorem runs_iff_factored {ι κ : Type} [DecidableEq ι]
    {g : ι → List (Edge ι)} {direct : κ → List (Edge ι)} {choices : ι → List (KeepChoice κ)}
    (rows : ∀ s, sameEdges (g s) (expanded (choices s) direct) = true) {t s : ι} {v : Score} :
    Runs g t s v ↔ FactoredRuns choices direct t s v := by
  constructor
  · intro run
    induction run with
    | done => exact .done
    | @step s e x he _ ih =>
      have h := ((sameEdges_iff ..).mp (rows s) e).mp he
      obtain ⟨k, hk, em⟩ := List.mem_flatMap.mp h
      obtain ⟨f, hf, rfl⟩ := List.mem_map.mp em
      change FactoredRuns choices direct t s ((charge k.spill f.weight).extend x)
      rw [charge_extend]
      exact .stage hk hf ih
  · intro run
    induction run with
    | done => exact .done
    | @stage s k e x hk he _ ih =>
      have member : chargedEdge k e ∈ expanded (choices s) direct :=
        List.mem_flatMap.mpr ⟨k, hk, List.mem_map.mpr ⟨e, he, rfl⟩⟩
      have orig := ((sameEdges_iff ..).mp (rows s) _).mpr member
      rw [← charge_extend]
      exact Runs.step orig ih

end RecursiveFuser.FusionBudget
