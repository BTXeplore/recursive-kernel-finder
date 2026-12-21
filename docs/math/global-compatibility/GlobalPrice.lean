import Std

/-!
Arithmetic and finite-choice certificates for global compatibility.
The existence of the slice substitutions is proved separately in price.md.
This file verifies what those substitutions imply, not the pivot lemmas.
-/

namespace GlobalPrice

/-- Each row of a feasible plan contributes a nominal cost. For any rival,
the chosen row at its upper endpoint and every other row at its lower
endpoint maximize the difference, including when both plans use the same row. -/
theorem singleCorner {α : Type} [DecidableEq α]
    (lo hi c : α → Int) (chosen rival : α)
    (bounds : ∀ a, lo a ≤ c a ∧ c a ≤ hi a) :
    c chosen - c rival ≤
      hi chosen - (if rival = chosen then hi rival else lo rival) := by
  split
  next h => subst rival; omega
  next _ =>
    have h₁ := (bounds chosen).2
    have h₂ := (bounds rival).1
    omega

theorem sumCorner {α : Type} (entries : List α)
    (actual corner : α → Int) (h : ∀ i, actual i ≤ corner i) :
    (entries.map actual).sum ≤ (entries.map corner).sum := by
  induction entries with
  | nil => simp
  | cons i rest ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Int.add_le_add (h i) ih

/-- A single feasible scenario maximizes all rival differences simultaneously.
Optimizing only the rival at that scenario suffices for the worst regret. -/
theorem regret {Plan Scenario : Type}
    (valid : Plan → Prop) (allowed : Scenario → Prop)
    (cost : Scenario → Plan → Int)
    (chosen best : Plan) (corner : Scenario)
    (hc : allowed corner) (hb : valid best)
    (worst : ∀ s q, allowed s → valid q →
      cost s chosen - cost s q ≤ cost corner chosen - cost corner q)
    (opt : ∀ q, valid q → cost corner best ≤ cost corner q) :
    let r := cost corner chosen - cost corner best
    (∀ s q, allowed s → valid q → cost s chosen - cost s q ≤ r) ∧
    (∃ s q, allowed s ∧ valid q ∧ cost s chosen - cost s q = r) := by
  constructor
  · intro s q hs hq
    have w := worst s q hs hq
    have b := opt q hq
    omega
  · exact ⟨corner, best, hc, hb, rfl⟩

/-- Lower bounds from the two separate pivot charges. All widths are
natural numbers. The residual widths are witnesses, never subtractions. -/
theorem price (r core blocks full afterLabels afterInputs : Nat)
    (labels : afterLabels + blocks + full ≤ r)
    (inputs : afterInputs + 2 * blocks ≤ afterLabels)
    (leftover : core ≤ afterInputs)
    (assemble : r ≤ core + 3 * blocks + full) :
    r = core + 3 * blocks + full := by omega

/-- The extra block charge can also follow from a jointly surjective
projection in the word model. The intersection can lose at most r-d ranks. -/
theorem wordProjection (r d blocks full packed lost : Nat)
    (image : d ≤ r)
    (codimension : lost ≤ r - d)
    (reduction : 3 * blocks + full + packed ≤ d + lost) :
    3 * blocks + full + packed ≤ r := by omega

/-- A speedup per step reverses if additional steps more than absorb it.
The decomposition is twice the change in wall time in integral time units. -/
theorem stepDecomposition (s t a b : Int) :
    (a-b)*(s+t) + (s-t)*(a+b) = 2*(s*a-t*b) := by
  simp only [Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_comm a s,
             Int.mul_comm a t, Int.mul_comm b s, Int.mul_comm b t]
  omega

end GlobalPrice
