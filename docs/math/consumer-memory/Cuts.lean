import Std

/-!
Integer steps of the cache theorem. The subspace/flag constructions, the
shared-core theorem and the cost model are mathematical premises; this file
does not formalize the full linear algebra or the implementation.
-/
namespace ConsumerMemory

/-- A first cut can be kept or erased. Here d is the cost to serve the first
stage, r the demand rank in the next segment, i its intersection with live
rows, k the capacity. The construction retains exactly min k i useful rows. -/
theorem cut_or_join (d r i k rest : Int) :
    d + (r - min k i) + rest =
      max (d - k + r + rest) (d + r - i + rest) := by omega

/-- Price for jointly choosing the core and the first segment. -/
theorem core_or_slots (n d q k : Int) :
    3*n + d - min q k = max (3*n + d - q) (3*n + d - k) := by omega

/-- The upper bound is realized and all legal plans respect the lower bound. -/
theorem exact_of_certificates {Plan : Type} (legal : Plan → Prop) (cost : Plan → Int)
    (bound : Int) (constructed : Plan)
    (lower : ∀ p, legal p → bound ≤ cost p)
    (ok : legal constructed) (upper : cost constructed ≤ bound) :
    cost constructed = bound ∧ ∀ p, legal p → cost constructed ≤ cost p := by
  have eq := Int.le_antisymm upper (lower constructed ok)
  exact ⟨eq, fun p hp => Int.le_trans upper (lower p hp)⟩

/-- Dimension probe, maximized over the choice of the probe subspace. -/
structure Term where
  bias : Int
  rank : Int

def height (p : Term) (D t : Int) := p.bias + min D (p.rank+t)

def sharper (p q : Term) : Prop :=
  p.bias > q.bias ∧ p.bias+p.rank < q.bias+q.rank

theorem rank_gap (p q : Term) (h : sharper p q) :
    p.rank + 2 ≤ q.rank := by
  unfold sharper at h
  omega

/-- At its knee a retained term beats every other term by at least one. -/
theorem wins_at_knee (p q : Term) (D : Int)
    (h : sharper p q ∨ sharper q p) :
    height q D (D-p.rank) < height p D (D-p.rank) := by
  unfold sharper at h
  unfold height
  omega

/-- A winning term at a knee detected from the response table must have
exactly the indicated rank and bias. The conditions cover the endpoints. -/
theorem recover_at_knee (p : Term) (D t : Int) (h : Int → Int)
    (range : 0 ≤ p.rank ∧ p.rank ≤ D ∧ 0 ≤ t ∧ t ≤ D)
    (wins : h t = height p D t)
    (left : 0 < t → height p D (t-1) ≤ h (t-1) ∧ h (t-1) < h t)
    (right : t < D → height p D (t+1) ≤ h (t+1) ∧ h (t+1) = h t) :
    p.rank = D-t ∧ p.bias = h t-D := by
  unfold height at wins left right
  by_cases ht : 0 < t
  · have hl := left ht
    by_cases hd : t < D
    · have hr := right hd
      omega
    · omega
  · by_cases hd : t < D
    · have hr := right hd
      omega
    · omega

/-- Reserving k dimensions before an unknown r-dimensional request:
the gap between the best and worst feasible intersections. -/
theorem regret (D k r : Int) :
    min k r - max 0 (k+r-D) = min (min k r) (min (D-k) (D-r)) := by omega

end ConsumerMemory
