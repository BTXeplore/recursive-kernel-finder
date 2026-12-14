/- Barrier service model. Proofs for fixed resource order, supplied integer costs,
   and caller-provided error bounds. This does not certify a hardware trace. -/
namespace ServiceModel

section Graph
variable {V : Type} (edge : V → V → Prop) (cost finish : V → Nat)

/-- A serial resource edge and a data edge impose the same timing inequality. -/
def Feasible : Prop :=
  ∀ v, cost v ≤ finish v ∧ ∀ u, edge u v → finish u + cost v ≤ finish v

/-- A chain of equalities from time zero to a chosen endpoint. -/
inductive Tight : V → Prop where
  | root (v) : finish v = cost v → Tight v
  | extend (u v) : Tight u → edge u v → finish v = finish u + cost v → Tight v

/-- No feasible replacement clock can improve the witnessed completion time. -/
theorem critical {v : V} (path : Tight edge cost finish v)
    (other : V → Nat) (ok : Feasible edge cost other) : finish v ≤ other v := by
  induction path with
  | root i eq => exact eq ▸ (ok i).1
  | extend i j _ link eq ih =>
    rw [eq]
    exact Nat.le_trans (Nat.add_le_add_right ih _) ((ok j).2 i link)

theorem optimal {v : V} (ok : Feasible edge cost finish) (path : Tight edge cost finish v) :
    Feasible edge cost finish ∧ ∀ other, Feasible edge cost other → finish v ≤ other v :=
  ⟨ok, critical edge cost finish path⟩
end Graph

-- Disjoint clock atoms, with concurrent compute and network counted once.
theorem union_clock (computeOnly networkOnly both neither : Nat) :
    (computeOnly + both) + (networkOnly + both) + neither =
    (computeOnly + networkOnly + both + neither) + both := by omega

-- The slope and bias bound is propagated only on genuine value edges.
theorem propagate (gain actual previous localErr bound supplied : Nat)
    (lip : actual ≤ gain * previous + localErr)
    (prev : previous ≤ bound) (loc : localErr ≤ supplied) :
    actual ≤ gain * bound + supplied :=
  Nat.le_trans lip (Nat.add_le_add (Nat.mul_le_mul_left _ prev) loc)

-- Common comparison coordinate for the two arithmetic paths.
theorem through_ideal (r c z : Int) (e₀ e₁ : Nat)
    (a : z - e₀ ≤ r ∧ r ≤ z + e₀) (b : z - e₁ ≤ c ∧ c ≤ z + e₁) :
    r - (e₀ + e₁ : Nat) ≤ c ∧ c ≤ r + (e₀ + e₁ : Nat) := by omega

-- Apply against every competing logit at every decision; equality may tie.
theorem decision (winner challenger x y : Int) (eps : Nat)
    (a : winner - eps ≤ x) (b : y ≤ challenger + eps)
    (gap : 2 * (eps : Int) < winner - challenger) : y < x := by omega

theorem tie_witness : (2 : Int) - 1 = 0 + 1 := by decide

-- Dynamic admission counterexample. Job A takes two iterations from time zero.
-- B arrives at 10 and needs one. There are two lanes and a barrier per batch.
def pairWall (period : Nat) : Nat :=
  if 10 ≤ period then 2 * period else max 10 (2 * period) + period

theorem admission_reversal :
    (9 : Nat) < 10 ∧ 2 * 9 < 2 * 10 ∧ pairWall 9 = 27 ∧
    pairWall 10 = 20 ∧ pairWall 10 < pairWall 9 := by decide

-- Double counting arbitrary finite, possibly disconnected occupancy intervals.
-- The entry f j t is the duration of clock atom t occupied by request j.
private theorem sum_split {α : Type} (xs : List α) (f g : α → Nat) :
    (xs.map fun x => f x + g x).sum = (xs.map f).sum + (xs.map g).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    omega

theorem area {J T : Type} (jobs : List J) (atoms : List T) (f : J → T → Nat) :
    (jobs.map fun j => (atoms.map (f j)).sum).sum =
    (atoms.map fun t => (jobs.map fun j => f j t).sum).sum := by
  induction jobs with
  | nil =>
    induction atoms with
    | nil => rfl
    | cons _ _ ih =>
      simp at ih ⊢
      exact ih
  | cons j jobs ih =>
    simp only [List.map_cons, List.sum_cons, ih, sum_split]

-- Multiply the symmetric within-bucket cost and count contributions by
-- 2*n*m. Use this identity only when both n and m are positive.
theorem time_split (n m a b : Int) :
    (n+m)*(n*b-m*a) + (m-n)*(n*b+m*a) = 2*n*m*(b-a) := by
  grind

-- Every integer residual length in [k,k*cap] can be delivered in k events.
theorem chunk_witness (cap k total : Nat) (hc : 0 < cap)
    (low : k ≤ total) (high : total ≤ k * cap) :
    ∃ xs : List Nat, xs.length = k ∧ xs.sum = total ∧ ∀ x ∈ xs, 1 ≤ x ∧ x ≤ cap := by
  induction k generalizing total with
  | zero =>
    simp at high
    exact ⟨[], by simp [high]⟩
  | succ k ih =>
    rw [Nat.succ_mul] at high
    let x := min cap (total-k)
    have hx : 1 ≤ x ∧ x ≤ cap ∧ x ≤ total := by unfold x; omega
    have lo : k ≤ total-x := by unfold x; omega
    have room : k ≤ k*cap := Nat.le_mul_of_pos_right k hc
    have hi : total-x ≤ k*cap := by unfold x; omega
    obtain ⟨xs,hlen,hsum,hxs⟩ := ih (total-x) lo hi
    refine ⟨x::xs, by simp [hlen], ?_, ?_⟩
    · simp only [List.sum_cons, hsum]
      omega
    · intro y hy
      rcases List.mem_cons.mp hy with h | h
      · exact h ▸ ⟨hx.1,hx.2.1⟩
      · exact hxs y h

end ServiceModel
