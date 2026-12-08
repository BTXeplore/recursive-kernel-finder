import Init

namespace SelectionOrderKey

/-- The ascending key sent to TopK for complete integral scores in the device replay. -/
def key (score id : Int) : Int := id - 512 * score

theorem order (s t i j : Int)
    (hi : 0 ≤ i ∧ i < 512) (hj : 0 ≤ j ∧ j < 512) :
    key s i < key t j ↔ t < s ∨ (s = t ∧ i < j) := by
  unfold key
  omega

/-- These exact integer bounds also hold before materializing the archived FP32 key. -/
theorem fixture_bounds (s i : Int) (hs : -63 ≤ s ∧ s ≤ 63) (hi : 0 ≤ i ∧ i < 384) :
    -32256 ≤ key s i ∧ key s i ≤ 32639 := by
  unfold key
  omega

example : key 0 0 = key 1 512 := by decide

/-- At score 1/1024, ID 1 should precede score 0, ID 0. Multiplying both keys
    by 1024 exhibits the reversed result without floating-point arithmetic. -/
example : (0 : Int) < 1024 * 1 - 512 * 1 := by decide

end SelectionOrderKey
