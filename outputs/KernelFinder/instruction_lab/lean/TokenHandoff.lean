import Init

namespace TokenHandoff

def chunkSize (rows ranks : Nat) : Nat := (rows - 1) / ranks + 1

theorem chunk_formula (rows ranks : Nat) (live : 0 < rows) (pos : 0 < ranks) :
    (rows + ranks - 1) / ranks = chunkSize rows ranks := by
  have e : rows + ranks - 1 = rows - 1 + ranks * 1 := by rw [Nat.mul_one]; omega
  rw [e, Nat.add_mul_div_left _ _ pos]
  rfl

theorem chunk_covers (rows ranks : Nat) (pos : 0 < ranks) :
    rows ≤ ranks * chunkSize rows ranks := by
  have split := Nat.div_add_mod (rows-1) ranks
  have small := Nat.mod_lt (rows-1) pos
  simp only [chunkSize, Nat.mul_add, Nat.mul_one]
  omega

theorem smaller_chunk_fails (rows ranks k : Nat) (live : 0 < rows)
    (smaller : k < chunkSize rows ranks) : k * ranks < rows := by
  have hk : k ≤ (rows-1) / ranks := by simpa only [chunkSize, Nat.lt_succ_iff] using smaller
  have h := Nat.le_trans (Nat.mul_le_mul_right ranks hk) (Nat.div_mul_le_self (rows-1) ranks)
  omega

/-- Read a token shard, padding its tail. The offset passed by the consumer is
    less than the physical chunk size. Only valid global rows are observable. -/
def readRow {α : Type} (rows width rank offset : Nat) (pad : α) (xs : Nat → α) : α :=
  if rank * width + offset < rows then xs (rank * width + offset) else pad

/-- A fixed rank order and a fixed reduction procedure. The procedure may round. -/
def full {ρ α β γ δ : Type} (ranks : List ρ) (reduce : List α → β)
    (consume : β → γ → δ) (contribution : ρ → Nat → α) (side : Nat → γ) (i : Nat) : δ :=
  consume (reduce (ranks.map fun r => contribution r i)) (side i)

def localRow {ρ α β γ δ : Type} (rows width rank offset : Nat) (padX : α) (padS : γ)
    (ranks : List ρ) (reduce : List α → β) (consume : β → γ → δ)
    (contribution : ρ → Nat → α) (side : Nat → γ) : δ :=
  consume (reduce (ranks.map fun r => readRow rows width rank offset padX (contribution r)))
    (readRow rows width rank offset padS side)

theorem owned_row {ρ α β γ δ : Type} (rows width rank offset : Nat) (padX : α) (padS : γ)
    (ranks : List ρ) (reduce : List α → β) (consume : β → γ → δ)
    (contribution : ρ → Nat → α) (side : Nat → γ) (valid : rank * width + offset < rows) :
    localRow rows width rank offset padX padS ranks reduce consume contribution side =
      full ranks reduce consume contribution side (rank * width + offset) := by
  simp [localRow, full, readRow, valid]

/-- Covers ragged batches as well as chunks containing only padding. -/
theorem owner_valid (rows width nRanks i : Nat) (pos : 0 < width)
    (cover : rows ≤ nRanks * width) (live : i < rows) :
    i / width < nRanks ∧ i % width < width ∧ i / width * width + i % width = i := by
  exact ⟨(Nat.div_lt_iff_lt_mul pos).2 (Nat.lt_of_lt_of_le live cover),
    Nat.mod_lt _ pos, by simpa [Nat.mul_comm] using Nat.div_add_mod i width⟩

theorem gather_row {ρ α β γ δ : Type} (rows width nRanks i : Nat) (padX : α) (padS : γ)
    (ranks : List ρ) (reduce : List α → β) (consume : β → γ → δ)
    (contribution : ρ → Nat → α) (side : Nat → γ) (pos : 0 < width)
    (cover : rows ≤ nRanks * width) (live : i < rows) :
    localRow rows width (i / width) (i % width) padX padS ranks reduce consume contribution side =
      full ranks reduce consume contribution side i := by
  obtain ⟨_, _, idx⟩ := owner_valid rows width nRanks i pos cover live
  have valid : i / width * width + i % width < rows := by rw [idx]; exact live
  rw [owned_row _ _ _ _ _ _ _ _ _ _ _ valid, idx]

/-- In a fixed integer grid, common residual terms cancel before final rounding.
    A backend must bound the collective discrepancy and both final roundings. -/
theorem mix_gain (residual gain x y : Int) :
    ((residual + gain*x) - (residual + gain*y)).natAbs = gain.natAbs * (x-y).natAbs := by
  have e : residual + gain*x - (residual + gain*y) = gain * (x-y) := by
    rw [Int.mul_sub]
    omega
  simp [e, Int.natAbs_mul]

theorem rounded_mix_budget (residual gain a b roundA roundB : Int) (eps etaA etaB : Nat)
    (reduction : (a-b).natAbs ≤ eps)
    (leftRound : roundA.natAbs ≤ etaA) (rightRound : roundB.natAbs ≤ etaB) :
    ((residual + gain*a + roundA) - (residual + gain*b + roundB)).natAbs ≤
      gain.natAbs * eps + etaA + etaB := by
  let d := (residual + gain*a) - (residual + gain*b)
  have e : (residual + gain*a + roundA) - (residual + gain*b + roundB) =
      (d + roundA) + (-roundB) := by dsimp [d]; omega
  have bound : d.natAbs ≤ gain.natAbs * eps := by
    dsimp [d]
    rw [mix_gain]
    exact Nat.mul_le_mul_left _ reduction
  rw [e]
  have first := Nat.le_trans (Int.natAbs_add_le d roundA) (Nat.add_le_add bound leftRound)
  exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add first (by simpa using rightRound))

theorem envelope_budget (residual gain a b roundA roundB : Int) (g eps etaA etaB budget : Nat)
    (hg : gain.natAbs ≤ g) (hr : (a-b).natAbs ≤ eps)
    (ha : roundA.natAbs ≤ etaA) (hb : roundB.natAbs ≤ etaB)
    (fits : g * eps + etaA + etaB ≤ budget) :
    ((residual + gain*a + roundA) - (residual + gain*b + roundB)).natAbs ≤ budget := by
  have localBound := rounded_mix_budget residual gain a b roundA roundB eps etaA etaB hr ha hb
  have scaled := Nat.mul_le_mul_right eps hg
  omega

/-- Broadcasting a batch sum mixes tokens. Computing it on each token separately changes it. -/
theorem cross_token_counterexample :
    ([2,3] : List Nat).map (fun _ => ([2,3] : List Nat).sum) ≠
      ([2,3] : List Nat).map (fun x => [x].sum) := by decide

/-- Nearest-ties-to-even BF16 on integer arguments in [-512,512]. Below magnitude
    256 the integer grid is exact. Between 256 and 512 the spacing is two. -/
def roundSmall (x : Int) : Int :=
  if x.natAbs ≤ 256 ∨ x % 2 = 0 then x else if x % 4 = 1 then x-1 else x+1

theorem bf16_tree_counterexample :
    roundSmall (roundSmall (256+1) - 256) = 0 ∧
    roundSmall (256 + roundSmall (1-256)) = 1 := by decide

inductive Layout where | replicated | owned deriving BEq
inductive Plan where
  | allreduceFull | scatterLocalGather | allreduceFullSlice | allreduceSliceLocal | scatterLocal
  | allreduceSliceLocalGather
  deriving DecidableEq

def Plan.layout : Plan → Layout
  | .allreduceFull | .scatterLocalGather | .allreduceSliceLocalGather => .replicated
  | _ => .owned

def Plan.rowLocal : Plan → Bool
  | .allreduceFull | .allreduceFullSlice => false
  | _ => true

def Plan.scatter : Plan → Bool
  | .scatterLocal | .scatterLocalGather => true
  | _ => false

def legalWithAgreement (layout : Layout) (rowOK reduceOK replicasOK : Bool)
    (allowed : Plan → Bool) (p : Plan) : Bool :=
  (p.layout == layout) && allowed p && (!p.rowLocal || rowOK) && (!p.scatter || reduceOK) &&
    (p != .allreduceSliceLocalGather || replicasOK)

def legal (layout : Layout) (rowOK reduceOK : Bool) (allowed : Plan → Bool) (p : Plan) : Bool :=
  legalWithAgreement layout rowOK reduceOK false allowed p

/-- Minimum over supplied costs only. The caller establishes both numerical
    conditions and supplies the eligible set for its repeatability contract. -/
def bestCost (ok : Plan → Bool) (timings : List (Plan × Nat)) : Option Nat :=
  ((timings.filter fun e => ok e.1).map Prod.snd).min?

theorem selected_cost (layout : Layout) (rowOK reduceOK : Bool) (allowed : Plan → Bool)
    (timings : List (Plan × Nat)) (v : Nat) :
    bestCost (legal layout rowOK reduceOK allowed) timings = some v ↔
      (∃ e ∈ timings, legal layout rowOK reduceOK allowed e.1 = true ∧ e.2 = v) ∧
      (∀ e ∈ timings, legal layout rowOK reduceOK allowed e.1 = true → v ≤ e.2) := by
  rw [bestCost, List.min?_eq_some_iff]
  simp [List.mem_map, List.mem_filter, and_assoc]
  grind

theorem no_feasible (ok : Plan → Bool) (timings : List (Plan × Nat)) :
    bestCost ok timings = none ↔ ∀ e ∈ timings, ok e.1 = false := by
  simp [bestCost]

end TokenHandoff
