/- Formal Max-Plus Hardware Pipeline Overlap Algebra (V2 Axis S).
   Models serial (`bufs = 1`) vs double-buffered (`bufs = 2`) 2-stage (DMA / Compute) and
   3-stage (Ascend MTE2 / Cube / Vector & Tenstorrent Reader / FPU / SFPU-Writer) K-loops.
   Verified in standalone Lean 4 with zero `sorry` and zero custom axioms. -/

namespace MaxPlusPipeline

/-- Exact serial execution time (`bufs = 1`): every K-step waits for DMA then Compute sequentially. -/
def serial2 (steps dma comp : Nat) : Nat :=
  steps * (dma + comp)

/-- Exact double-buffered 2-stage pipeline makespan (`bufs = 2`) over `steps` K-chunks,
    defined inductively via Max-Plus recurrence:
    - Step 1 finishes DMA at `dma`, Compute at `dma + comp`.
    - Each subsequent step `i+1` overlaps its DMA with step `i` Compute:
      `finish(i+1) = max(dma_ready, comp_prev) + comp`, yielding steady-state period `max dma comp`. -/
def overlap2 (steps dma comp : Nat) : Nat :=
  match steps with
  | 0     => 0
  | n + 1 => dma + n * max dma comp + comp

/-- Closed-form Max-Plus recurrence check for exact 2-stage pipeline simulation. -/
def sim2Aux (dma comp : Nat) : Nat → Nat × Nat
  | 0     => (0, 0)
  | 1     => (dma, dma + comp)
  | n + 1 =>
    let (dPrev, cPrev) := sim2Aux dma comp n
    let dCur := dPrev + dma
    let cCur := max dCur cPrev + comp
    (dCur, cCur)

/-- Equivalence theorem: the explicit Max-Plus state machine `(dCur, cCur)` has exact closed form
    `dCur = steps * dma` and `cCur = overlap2 steps dma comp` for all `steps ≥ 1`! -/
theorem sim2Aux_closed (dma comp : Nat) :
    ∀ n : Nat,
      (sim2Aux dma comp (n + 1)).1 = (n + 1) * dma ∧
      (sim2Aux dma comp (n + 1)).2 = overlap2 (n + 1) dma comp := by
  intro n
  induction n with
  | zero =>
    simp [sim2Aux, overlap2]
  | succ k ih =>
    rcases ih with ⟨hd, hc⟩
    -- Unfold sim2Aux (k + 2)
    have hstep :
        sim2Aux dma comp (k + 2) =
          let (dPrev, cPrev) := sim2Aux dma comp (k + 1)
          (dPrev + dma, max (dPrev + dma) cPrev + comp) := rfl
    rw [hstep]
    dsimp only
    rw [hd, hc]
    constructor
    · exact (Nat.succ_mul (k + 1) dma).symm
    · simp only [overlap2]
      by_cases hdc : dma ≤ comp
      · have hmax : max dma comp = comp := Nat.max_eq_right hdc
        rw [hmax]
        have h1 : (k + 1) * dma + dma ≤ dma + k * comp + comp := by
          have hk : k * dma ≤ k * comp := Nat.mul_le_mul_left k hdc
          rw [Nat.succ_mul]
          omega
        rw [Nat.max_eq_right h1, Nat.succ_mul]
        omega
      · have hcd : comp ≤ dma := by omega
        have hmax : max dma comp = dma := Nat.max_eq_left hcd
        rw [hmax]
        have h1 : dma + k * dma + comp ≤ (k + 1) * dma + dma := by
          rw [Nat.succ_mul]
          omega
        rw [Nat.max_eq_left h1, Nat.succ_mul]
        omega

/-- Double-buffering never performs worse than single-buffered serial execution. -/
theorem overlap2_le_serial2 (steps dma comp : Nat) :
    overlap2 steps dma comp ≤ serial2 steps dma comp := by
  cases steps with
  | zero => simp [overlap2, serial2]
  | succ n =>
    simp only [overlap2, serial2]
    have hmax : max dma comp ≤ dma + comp := by omega
    have hmul : n * max dma comp ≤ n * (dma + comp) := Nat.mul_le_mul_left n hmax
    rw [Nat.succ_mul]
    omega

/-- Exact latency saved by double-buffering: `(steps - 1) * min dma comp` cycles! -/
theorem overlap2_savings_exact (n dma comp : Nat) :
    overlap2 (n + 1) dma comp + n * min dma comp = serial2 (n + 1) dma comp := by
  simp only [overlap2, serial2]
  have hsum : max dma comp + min dma comp = dma + comp := by omega
  have hdist : n * max dma comp + n * min dma comp = n * (dma + comp) := by
    rw [← Nat.mul_add, hsum]
  rw [Nat.succ_mul]
  omega

/-- Whenever `steps ≥ 2` and both DMA and Compute are nonzero, double-buffering is STRICTLY faster. -/
theorem overlap2_strictly_faster (n dma comp : Nat) (hn : n ≥ 1) (hd : dma ≥ 1) (hc : comp ≥ 1) :
    overlap2 (n + 1) dma comp < serial2 (n + 1) dma comp := by
  have hsave := overlap2_savings_exact n dma comp
  have hmin : min dma comp ≥ 1 := by omega
  have hpos : n * min dma comp ≥ 1 := Nat.mul_pos (by omega) (by omega)
  omega

/-- Exact steady-state Roofline bottleneck identity:
    `overlap2 (n + 1) dma comp = min dma comp + (n + 1) * max dma comp`. -/
theorem overlap2_roofline_identity (n dma comp : Nat) :
    overlap2 (n + 1) dma comp = min dma comp + (n + 1) * max dma comp := by
  simp only [overlap2]
  rw [Nat.succ_mul]
  omega

/-- Admissible Max-Plus bottleneck lower bound (usable in A* / Branch-and-Bound):
    no 2-stage pipeline can beat `steps * max dma comp`. -/
theorem overlap2_ge_bottleneck (steps dma comp : Nat) :
    steps * max dma comp ≤ overlap2 steps dma comp := by
  cases steps with
  | zero => simp [overlap2]
  | succ n =>
    rw [overlap2_roofline_identity]
    omega

/-! ### 3-Stage Hardware Pipeline (Ascend MTE2 -> Cube -> Vector / Tenstorrent Reader -> FPU -> SFPU) -/

/-- Serial 3-stage execution time. -/
def serial3 (steps s1 s2 s3 : Nat) : Nat :=
  steps * (s1 + s2 + s3)

/-- Exact 3-stage overlapped pipeline makespan (steady-state period = `max s1 (max s2 s3)`). -/
def overlap3 (steps s1 s2 s3 : Nat) : Nat :=
  match steps with
  | 0     => 0
  | n + 1 => s1 + s2 + s3 + n * max s1 (max s2 s3)

/-- 3-stage overlapped pipeline never exceeds serial 3-stage execution. -/
theorem overlap3_le_serial3 (steps s1 s2 s3 : Nat) :
    overlap3 steps s1 s2 s3 ≤ serial3 steps s1 s2 s3 := by
  cases steps with
  | zero => simp [overlap3, serial3]
  | succ n =>
    simp only [overlap3, serial3]
    have hmax : max s1 (max s2 s3) ≤ s1 + s2 + s3 := by omega
    have hmul : n * max s1 (max s2 s3) ≤ n * (s1 + s2 + s3) := Nat.mul_le_mul_left n hmax
    rw [Nat.succ_mul]
    omega

/-- 3-stage pipeline bottleneck lower bound: `steps * max s1 (max s2 s3) ≤ overlap3 steps s1 s2 s3`. -/
theorem overlap3_ge_bottleneck (steps s1 s2 s3 : Nat) :
    steps * max s1 (max s2 s3) ≤ overlap3 steps s1 s2 s3 := by
  cases steps with
  | zero => simp [overlap3]
  | succ n =>
    simp only [overlap3]
    rw [Nat.succ_mul]
    omega

/-- Concrete proof: on a 16-step K-loop with balanced DMA=100, Compute=90 cycles,
    double-buffering (`1690` cycles) beats serial (`3040` cycles) by 1.80x (saves 1350 cycles)! -/
theorem concrete_doublebuf_beats_serial_16steps :
    overlap2 16 100 90 = 1690 ∧ serial2 16 100 90 = 3040 ∧ overlap2 16 100 90 < serial2 16 100 90 := by
  decide

end MaxPlusPipeline
