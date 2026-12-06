import TensorFactorData
import TensorFactorCheck

namespace TensorFactor

theorem schoolbook_exact : MatMulClaim 0 ordinary := verify_matmul (by decide +kernel)
theorem integer_exact : MatMulClaim 0 fromIntegerArchive := verify_matmul (by decide +kernel)
theorem integer_reduced : MatMulClaim 2 fromIntegerArchive := verify_matmul (by decide +kernel)
theorem binary_exact : MatMulClaim 2 fromBinaryArchive := verify_matmul (by decide +kernel)

theorem integer_product (a b : BilinearCut.Mat) (k : Fin 4) :
    evaluate 4 4 (entry a) (entry b) k fromIntegerArchive = entry (a.mul b) k := by
  simpa using integer_exact a b k

/-- Both inputs E₀₁ square to zero; the binary certificate produces 2 in the (0,1) entry over Z. -/
theorem binary_integer_counterexample : ¬ MatMulClaim 0 fromBinaryArchive := by
  let e : BilinearCut.Mat := ⟨0,1,0,0⟩
  have rejected : evaluate 4 4 (entry e) (entry e) 1 fromBinaryArchive % 0 ≠ entry (e.mul e) 1 % 0 := by
    decide +kernel
  exact fun h => rejected (h e e 1)

theorem counts : (ordinary.length, additions ordinary 4) = (8,4) ∧
    (fromIntegerArchive.length, additions fromIntegerArchive 4) = (7,22) ∧
    (fromBinaryArchive.length, additions fromBinaryArchive 4) = (7,24) := by decide +kernel

/-- Separate signed-unit forms, free signs and copies, one unit price for addition/subtraction. -/
theorem strict_crossover (mulCost addCost : Nat) :
    fromIntegerArchive.length*mulCost + additions fromIntegerArchive 4*addCost <
    ordinary.length*mulCost + additions ordinary 4*addCost ↔ 18*addCost < mulCost := by
  have ordinaryCost := counts.1
  have factorCost := counts.2.1
  simp only [Prod.mk.injEq] at ordinaryCost factorCost
  rw [ordinaryCost.1, ordinaryCost.2, factorCost.1, factorCost.2]
  omega

end TensorFactor
