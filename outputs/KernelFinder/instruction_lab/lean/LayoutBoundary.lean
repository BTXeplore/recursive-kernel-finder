import TokenHandoff

namespace LayoutBoundary

/-- Padded equal-size uncompressed AllGather with one owned shard per rank.
    Counts logical received bytes per rank, independent of transport routing. -/
def ingress (chunk ranks rowBytes : Nat) := chunk * (ranks - 1) * rowBytes

theorem ingress_mono (c p a b : Nat) (h : a ≤ b) :
    ingress c p a ≤ ingress c p b := Nat.mul_le_mul_left _ h

theorem shrink_saves (c p a b : Nat) :
    ingress c p (a+b) = ingress c p a + ingress c p b := Nat.mul_add _ _ _

/-- A cached replicated view can be shared by all readers of this port. -/
def materialize (payload : Nat) (demands : List Bool) : Nat :=
  if true ∈ demands then payload else 0

theorem duplicate_reader (p : Nat) (r : Bool) (rs : List Bool) :
    materialize p (r :: r :: rs) = materialize p (r :: rs) := by
  simp [materialize]

theorem preserved_liveout (p : Nat) (rs : List Bool) :
    materialize p (true :: rs) = p := by simp [materialize]

/-- Rank ownership does not imply that each recipient's full reference agrees. -/
def assembled {α : Type} (owner : Nat → Nat) (ref : Nat → Nat → α) (i : Nat) := ref (owner i) i

theorem replica_contract {α : Type} (owner : Nat → Nat) (ref : Nat → Nat → α)
    (valid : Nat → Prop) :
    (∀ r i, valid i → assembled owner ref i = ref r i) ↔
      (∀ r i, valid i → ref (owner i) i = ref r i) := Iff.rfl

theorem local_reassembly_iff {α : Type} (owner : Nat → Nat) (ref localResult : Nat → Nat → α)
    (valid : Nat → Prop)
    (own : ∀ i, valid i → localResult (owner i) i = ref (owner i) i) :
    (∀ r i, valid i → assembled owner localResult i = ref r i) ↔
      (∀ r i, valid i → ref (owner i) i = ref r i) := by
  constructor
  · intro h r i hi
    exact (own i hi).symm.trans (h r i hi)
  · intro h r i hi
    exact (own i hi).trans (h r i hi)

/-- The output type may be a tuple of all public ports. This requires a pure
    row function with side inputs aligned on the same row; native dispatch
    additionally needs a numerical implementation witness for the shape. -/
theorem pad_then_crop {α β γ : Type} (row : α → β → γ) (n width i : Nat)
    (xs : Nat → α) (side : Nat → β) (px : α) (ps : β) (live : i < n) :
    row (TokenHandoff.readRow n width 0 i px xs) (TokenHandoff.readRow n width 0 i ps side) =
      row (xs i) (side i) := by simp [TokenHandoff.readRow, live]

theorem replica_counterexample :
    assembled (fun i => i % 2) (fun r i => 7*r+i) 1 ≠ (7*0+1 : Nat) := by decide

theorem collective_gate (rowOK reduceOK replicasOK : Bool) (allowed : TokenHandoff.Plan → Bool) :
    TokenHandoff.legalWithAgreement .replicated rowOK reduceOK replicasOK allowed .allreduceSliceLocalGather =
      (allowed .allreduceSliceLocalGather && rowOK && replicasOK) := by
  have eq : (TokenHandoff.Layout.replicated == TokenHandoff.Layout.replicated) = true := rfl
  cases rowOK <;> cases replicasOK <;> simp [TokenHandoff.legalWithAgreement, eq,
    TokenHandoff.Plan.layout, TokenHandoff.Plan.rowLocal, TokenHandoff.Plan.scatter]

/-- If the aggregate receiving rate never exceeds cap, elapsed integral units
    bound the ceiling. Empirical throughput estimates do not supply the premise. -/
theorem rate_floor (amount cap elapsed : Nat) (pos : 0 < cap) (h : amount ≤ elapsed * cap) :
    (amount + cap - 1) / cap ≤ elapsed := by
  apply Nat.le_of_lt_succ
  apply (Nat.div_lt_iff_lt_mul pos).2
  rw [Nat.succ_mul]
  omega

theorem finish_floor (rlo r dlo d finish : Nat) (hr : rlo ≤ r) (hd : dlo ≤ d)
    (dep : r+d ≤ finish) : rlo+dlo ≤ finish := Nat.le_trans (Nat.add_le_add hr hd) dep

theorem join_floor (a b finish : Nat) (ha : a ≤ finish) (hb : b ≤ finish) :
    max a b ≤ finish := Nat.max_le.mpr ⟨ha, hb⟩

/-- Every listed payload reaches the same receiving rank during this region.
    The rate bound is on the aggregate of all concurrent transfers. -/
theorem shared_ingress_floor (amounts : List Nat) (cap elapsed pathFloor : Nat)
    (pos : 0 < cap) (shared : amounts.sum ≤ elapsed * cap) (dep : pathFloor ≤ elapsed) :
    max pathFloor ((amounts.sum + cap - 1) / cap) ≤ elapsed :=
  join_floor _ _ _ dep (rate_floor _ _ _ pos shared)

theorem prune_safe (candidateLo referenceHi candidate reference : Nat)
    (hlo : candidateLo ≤ candidate) (hhi : reference ≤ referenceHi)
    (cut : referenceHi < candidateLo) : reference < candidate := by omega

/-- A probe partitions a finite prior into signal groups. Each g already sums
    the weighted cost of one plan within one group. An optimal conditional
    decision is no more expensive than any fixed feasible plan. -/
theorem signal_value_nonnegative {P : Type} (groups : List (P → Nat))
    (pick : (P → Nat) → P) (fixed : P)
    (optimal : ∀ g ∈ groups, g (pick g) ≤ g fixed) :
    (groups.map (fun g => g (pick g))).sum ≤ (groups.map (fun g => g fixed)).sum := by
  induction groups with
  | nil => simp
  | cons g gs ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (optimal g (by simp)) (ih fun h mem => optimal h (by simp [mem]))

theorem zero_value_constant_decision {P : Type} (groups : List (P → Nat))
    (pick : (P → Nat) → P) (fixed : P) (noSwitch : ∀ g ∈ groups, g (pick g) = g fixed) :
    (groups.map (fun g => g fixed)).sum - (groups.map (fun g => g (pick g))).sum = 0 := by
  have equal : groups.map (fun g => g (pick g)) = groups.map (fun g => g fixed) :=
    List.map_congr_left noSwitch
  simp [equal]

theorem timing_tie : ¬ (7 < (7 : Nat)) := by decide
theorem local_win_global_loss : 4 < (7 : Nat) ∧ 7 < 4+5 := by decide
theorem overlap_counterexample : max 10 8 < (10+8 : Nat) := by decide
theorem wider_liveout_counterexample : ingress 32 8 10240 + ingress 32 8 40960 >
    ingress 32 8 40960 := by decide

end LayoutBoundary
