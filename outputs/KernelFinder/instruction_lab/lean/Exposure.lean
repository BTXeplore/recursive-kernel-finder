/- Integer measurements and predictions. No assertion on a device's latency law. -/
namespace Exposure

def cost (a b c e : Int) := c - (a - b) + e

theorem saving (a b c e : Int) : c - cost a b c e = a - b - e := by
  unfold cost
  omega

theorem breakeven (a b c e : Int) : cost a b c e < c ↔ e < a - b := by
  unfold cost
  omega

-- A nonempty interval proves a strict win exactly when its upper endpoint does.
theorem all_win (a b c lo hi : Int) (h : lo ≤ hi) :
    (∀ e, lo ≤ e → e ≤ hi → cost a b c e < c) ↔ hi < a - b := by
  constructor
  · intro win
    exact (breakeven a b c hi).mp (win hi h (by omega))
  · intro bound e _ he
    exact (breakeven a b c e).mpr (by omega)

-- Contributions in half-nanoseconds. s,m,r,t are signed savings at the four scopes.
def left2 (s m r t : Int) := (m - s) + (t - r)
def right2 (s m r t : Int) := (r - s) + (t - m)

theorem conserved (s m r t : Int) :
    2*s + left2 s m r t + right2 s m r t = 2*t := by
  unfold left2 right2
  omega

-- One realization cannot bound a future residual without extra hypotheses.
theorem reversal (a b c : Int) (_ : b < a) :
    ∃ e, c < cost a b c e := by
  exact ⟨a-b+1, by unfold cost; omega⟩

-- The bulk index selects all compressed positions on this domain.
theorem short_context (n : Nat) (h : n ≤ 32) :
    min 512 n = n ∧ min 512 (n / 2) = n / 2 ∧ (n+7) / 8 ≤ 2048 := by
  omega
-- All leave-one-out sums are positive iff the one omitting a maximum is.
-- Order sums and the tenth-largest gap are separate checks in the caller.
theorem drop_max (g : Nat → Int) (total p : Int) (k : Nat) (hk : k < 12)
    (greatest : ∀ j, j < 12 → g j ≤ g k) :
    (∀ j, j < 12 → 0 < total - g j - 11*p) ↔ 11*p < total - g k := by
  constructor
  · intro all
    have h := all k hk
    omega
  · intro h j hj
    have hx := greatest j hj
    omega

-- Floor-log guess and a single threshold comparison identify the scale.
-- v is the positive block maximum, u its positive trial scale.
theorem scale_bracket (v u : Int) (ha : 256*u ≤ v) (hb : v < 512*u) :
    let s := if 448*u < v then 2*u else u
    224*s < v ∧ v ≤ 448*s := by
  dsimp
  split <;> omega
end Exposure
