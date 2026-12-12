import TensorFactorCheck

/- A guarded word decoder for integer bilinear programs. The input hypothesis
   covers every unit pair, independent of how a factorization was found. -/
namespace TensorFactor.SpectralLift

theorem recover (scale word value : Int) (pos : 0 < scale) :
    (scale * value % (scale * word)) / scale = value % word := by
  rw [Int.mul_emod_mul_of_pos _ _ pos, Int.mul_ediv_cancel_left _ (Int.ne_of_gt pos)]

private theorem scaled_sum (n : Nat) (f : Nat → Int) (a : Int) :
    sumN n (fun i => a * f i) = a * sumN n f := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => simp only [sumN, ih, Int.mul_add]

private theorem scaled_contract (m n : Nat) (x y : Nat → Int) (k : Nat) (t : Tensor) (a : Int) :
    contract m n x y k (fun i j o => a * t i j o) = a * contract m n x y k t := by
  have inner (i : Nat) : (fun j => y j * (a * t i j k)) =
      fun j => a * (y j * t i j k) := by
    funext j
    exact Int.mul_left_comm _ _ _
  have outer : (fun i => x i * (a * sumN n fun j => y j * t i j k)) =
      fun i => a * (x i * sumN n fun j => y j * t i j k) := by
    funext i
    exact Int.mul_left_comm _ _ _
  simp only [contract, inner, scaled_sum, outer]

theorem decode {m n outputs : Nat} {guard word : Int} {fs : List Factor} {t : Tensor}
    (pos : 0 < guard)
    (checked : ∀ (i : Fin m) (j : Fin n) (k : Fin outputs),
      coefficient fs i j k % (guard * word) = guard * t i j k % (guard * word))
    (x y : Nat → Int) (k : Fin outputs) :
    (evaluate m n x y k fs % (guard * word)) / guard =
      contract m n x y k t % word := by
  rw [check_sound (t := fun i j o => guard * t i j o) checked,
      scaled_contract, recover _ _ _ pos]

/-- Accumulate all products before the shift, for an arbitrary reduction depth. -/
theorem decode_sum {m n outputs : Nat} {guard word : Int} {fs : List Factor} {t : Tensor}
    (pos : 0 < guard)
    (checked : ∀ (i : Fin m) (j : Fin n) (k : Fin outputs),
      coefficient fs i j k % (guard * word) = guard * t i j k % (guard * word))
    (depth : Nat) (x y : Nat → Nat → Int) (k : Fin outputs) :
    (sumN depth (fun r => evaluate m n (x r) (y r) k fs) % (guard * word)) / guard =
      sumN depth (fun r => contract m n (x r) (y r) k t) % word := by
  have allRows :
      sumN depth (fun r => evaluate m n (x r) (y r) k fs) % (guard * word) =
      guard * sumN depth (fun r => contract m n (x r) (y r) k t) % (guard * word) := by
    induction depth with
    | zero => simp [sumN]
    | succ n ih =>
      simp only [sumN]
      rw [Int.add_emod, ih, check_sound (t := fun i j o => guard * t i j o) checked,
          scaled_contract, ← Int.add_emod, Int.mul_add]
  rw [allRows, recover _ _ _ pos]

/-- T(a,b,c,d) = (ac+bd, ad+bc). Two products and one guard bit. -/
def pair : List Factor :=
  [⟨[1,1], [1,1], [1,1]⟩, ⟨[1,-1], [1,-1], [1,-1]⟩]

def traceCross (i j k : Nat) : Int :=
  if i = j then (if k = 0 then 1 else 0) else (if k = 1 then 1 else 0)

theorem pair_correct (x y : Nat → Int) (k : Fin 2) :
    (evaluate 2 2 x y k pair % (2 * 4294967296)) / 2 =
      contract 2 2 x y k traceCross % 4294967296 := by
  apply decode (by decide)
  decide

-- Removing one high bit from this decoder loses the top bit of a word.
example : ((2 * (2147483648 : Int)) % 4294967296) / 2 ≠
    (2147483648 : Int) % 4294967296 := by decide

end TensorFactor.SpectralLift
