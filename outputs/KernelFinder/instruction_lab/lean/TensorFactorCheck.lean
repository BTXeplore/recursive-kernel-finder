import TensorFactorSpec

namespace TensorFactor

abbrev Tensor := Nat → Nat → Nat → Int
def coefficient : List Factor → Tensor
  | [], _, _, _ => 0
  | f :: fs, i, j, k =>
    atIndex f.left i * atIndex f.right j * atIndex f.output k + coefficient fs i j k

def contract (m n : Nat) (x y : Nat → Int) (k : Nat) (t : Tensor) :=
  sumN m fun i => x i * sumN n (fun j => y j * t i j k)

private theorem sum_add (n : Nat) (f g : Nat → Int) :
    sumN n (fun i => f i + g i) = sumN n f + sumN n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumN, ih]; omega

private theorem sum_scale (n : Nat) (f : Nat → Int) (a : Int) :
    sumN n (fun i => f i * a) = sumN n f * a := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => simp only [sumN, ih, Int.add_mul]

private theorem sum_zero (n : Nat) : sumN n (fun _ => 0) = 0 := by
  induction n <;> simp [sumN, *]

private theorem contract_add (m n : Nat) (x y : Nat → Int) (k : Nat) (s t : Tensor) :
    contract m n x y k (fun i j o => s i j o + t i j o) =
    contract m n x y k s + contract m n x y k t := by
  simp [contract, Int.mul_add, sum_add]

private theorem contract_one (m n : Nat) (x y : Nat → Int) (k : Nat) (f : Factor) :
    contract m n x y k (fun i j o => atIndex f.left i * atIndex f.right j * atIndex f.output o) =
    dot m x f.left * dot n y f.right * atIndex f.output k := by
  have inner (i : Nat) : (fun j => y j * (atIndex f.left i * atIndex f.right j * atIndex f.output k)) =
      fun j => (y j * atIndex f.right j) * (atIndex f.left i * atIndex f.output k) := by
    funext j; grind
  simp only [contract, inner, sum_scale]
  have outer : (fun i => x i * (dot n y f.right * (atIndex f.left i * atIndex f.output k))) =
      fun i => (x i * atIndex f.left i) * (dot n y f.right * atIndex f.output k) := by
    funext i; grind
  change sumN m (fun i => x i * (dot n y f.right * (atIndex f.left i * atIndex f.output k))) = _
  rw [outer, sum_scale]
  exact (Int.mul_assoc _ _ _).symm

theorem evaluate_coefficients (m n : Nat) (x y : Nat → Int) (k : Nat) (fs : List Factor) :
    evaluate m n x y k fs = contract m n x y k (coefficient fs) := by
  induction fs with
  | nil => simp [evaluate, contract, coefficient, sum_zero]
  | cons f fs ih =>
    change _ = contract m n x y k (fun i j o => _ + coefficient fs i j o)
    rw [contract_add, contract_one, ← ih]; rfl

private theorem sum_mod_congr (n : Nat) (d : Int) (f g : Nat → Int)
    (h : ∀ i < n, f i % d = g i % d) : sumN n f % d = sumN n g % d := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumN]
    rw [Int.add_emod, ih (fun i hi => h i (by omega)), h n (by omega), ← Int.add_emod]

private theorem mul_mod_congr (x a b d : Int) (h : a % d = b % d) : x*a % d = x*b % d := by
  rw [Int.mul_emod, h, ← Int.mul_emod]

/-- Agreement on all unit input pairs suffices for the bilinear language in the public specification. -/
theorem check_sound {m n outputs : Nat} {d : Int} {fs : List Factor} {t : Tensor}
    (checked : ∀ (i : Fin m) (j : Fin n) (k : Fin outputs),
      coefficient fs i j k % d = t i j k % d) (x y : Nat → Int) (k : Fin outputs) :
    evaluate m n x y k fs % d = contract m n x y k t % d := by
  rw [evaluate_coefficients]
  apply sum_mod_congr
  intro i hi
  apply mul_mod_congr
  apply sum_mod_congr
  intro j hj
  exact mul_mod_congr _ _ _ _ (checked ⟨i,hi⟩ ⟨j,hj⟩ k)

def matmulTensor (i j k : Nat) : Int :=
  if i % 2 = j / 2 ∧ k = 2*(i/2) + j%2 then 1 else 0

private theorem contract_matmul (a b : BilinearCut.Mat) (k : Fin 4) :
    contract 4 4 (entry a) (entry b) k matmulTensor = entry (a.mul b) k := by
  have hk := k.isLt
  have casesK : k.val = 0 ∨ k.val = 1 ∨ k.val = 2 ∨ k.val = 3 := by omega
  rcases casesK with hk | hk | hk | hk <;> simp [hk, contract, sumN, matmulTensor, entry, BilinearCut.Mat.mul]

theorem verify_matmul {d : Int} {fs : List Factor}
    (checked : ∀ (i j k : Fin 4), coefficient fs i j k % d = matmulTensor i j k % d) :
    MatMulClaim d fs := by
  intro a b k
  rw [check_sound checked, contract_matmul]

end TensorFactor
