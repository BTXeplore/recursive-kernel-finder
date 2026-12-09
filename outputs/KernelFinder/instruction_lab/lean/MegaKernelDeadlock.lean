/- Formal Persistent Megakernel Deadlock-Freedom, Tight Ring-Buffer Capacity,
   Heterogeneous WarpGroup Register Reconfiguration, K-Block Bitmask Streaming,
   and Lazy Shifted Cross-Sublayer Fusion Certificates (DeepInfer Integration).
   Standalone Lean 4.36.0 with zero Mathlib, zero `sorry`, and standard axioms only. -/
import HardwareGraphWitness

namespace MegaKernelDeadlock
open HardwareGraphWitness

private theorem ceilDiv_add_le {a b d : Nat} (hd : 0 < d) :
    ceilDiv (a + b) d ≤ ceilDiv a d + ceilDiv b d := by
  rw [ceilDiv_le_iff hd, Nat.add_mul]
  have ha : a ≤ ceilDiv a d * d := (ceilDiv_le_iff hd).mp (Nat.le_refl _)
  have hb : b ≤ ceilDiv b d * d := (ceilDiv_le_iff hd).mp (Nat.le_refl _)
  omega

private theorem ceilDiv_le_div_add_one (x d : Nat) (hd : 0 < d) :
    ceilDiv x d ≤ x / d + 1 := by
  rw [ceilDiv_le_iff hd]
  have hmod := Nat.div_add_mod x d
  have hlt := Nat.mod_lt x hd
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (x / d) d]
  omega

private theorem mul_ceilDiv_le_add_pred (x d : Nat) (hd : 0 < d) :
    ceilDiv x d * d ≤ x + d - 1 := by
  have hne : d ≠ 0 := Nat.ne_of_gt hd
  simp only [ceilDiv, hne, ↓reduceIte]
  exact Nat.div_mul_le_self (x + d - 1) d

/-! ### Part 1: Persistent Mega-MoE L1->L2 Deadlock-Freedom & Tight Warmup Waves -/

/-- Exact integer mirror of DeepGEMM's `get_num_l1_warmup_waves` (`scheduler/mega_moe/inference.cuh`). -/
def deepgemmWarmupWaves (M C B1 B2 : Nat) : Nat :=
  let firstL2MBlocks := ceilDiv C B2
  let firstWave := ceilDiv (firstL2MBlocks * B1) C
  let diff := if B1 > B2 then B1 - B2 else 0
  let interleave := ceilDiv (B1 + (M - 1) * diff) C + 1
  max firstWave interleave

/-- Tight closed-form L1 warmup wave bound:
    - When `B1 ≤ B2`, uses the exact ratio bound `ceilDiv (B1 * (C + B2 - 1)) (C * B2)`,
      exploiting the fact that L1 outpaces L2 by `C * (B2 - B1)` clusters per alternating wave.
    - When `B1 > B2`, uses `ceilDiv (C + B1 - 1 + (M - 1) * (B1 - B2)) C`. -/
def tightWarmupWaves (M C B1 B2 : Nat) : Nat :=
  if B1 ≤ B2 then
    ceilDiv (B1 * (C + B2 - 1)) (C * B2)
  else
    ceilDiv (C + B1 - 1 + (M - 1) * (B1 - B2)) C

/-- Master Deadlock-Freedom Theorem:
    For ANY persistent 2-CTA cluster count `C > 0`, M-block count `M`, L1/L2 N-cluster widths
    `B1, B2 > 0`, and warmup wave count `W ≥ tightWarmupWaves M C B1 B2`, every M-block `m < M`
    touched by L2 wave `t ≥ 1` (`m * B2 < t * C`) already has ALL `B1` of its L1 clusters issued
    before L2 wave `t` runs (`(m + 1) * B1 ≤ (W + t - 1) * C`). -/
theorem persistent_l1_l2_deadlock_free
    (M C B1 B2 W m t : Nat)
    (hC : 0 < C) (hB2 : 0 < B2)
    (hm : m < M) (ht : 1 ≤ t)
    (hTouch : m * B2 < t * C)
    (hW : tightWarmupWaves M C B1 B2 ≤ W) :
    (m + 1) * B1 ≤ (W + t - 1) * C := by
  unfold tightWarmupWaves at hW
  by_cases hle : B1 ≤ B2
  · simp only [hle, ↓reduceIte] at hW
    have hCB2 : 0 < C * B2 := Nat.mul_pos hC hB2
    have hWC : B1 * (C + B2 - 1) ≤ W * (C * B2) := (ceilDiv_le_iff hCB2).mp hW
    have hmB2 : m * B2 ≤ t * C - 1 := by omega
    have h1 : m * B2 * B1 ≤ (t * C - 1) * B1 := Nat.mul_le_mul_right B1 hmB2
    have h2 : (m + 1) * B1 * B2 = m * B2 * B1 + B1 * B2 := by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_mul, Nat.mul_assoc, Nat.mul_comm B1 B2, ← Nat.mul_assoc]
    have h3 : (t * C - 1) * B1 + B1 * B2 = B1 * (C + B2 - 1) + (t - 1) * C * B1 := by
      have htC : 1 ≤ t * C := by
        have h11 : 1 * 1 ≤ t * C := Nat.mul_le_mul ht hC
        omega
      have hts : t * C = C + (t - 1) * C := by
        have : t = 1 + (t - 1) := by omega
        calc t * C = (1 + (t - 1)) * C := by rw [← this]
          _ = C + (t - 1) * C := by rw [Nat.add_mul, Nat.one_mul]
      have h4 : (t * C - 1) * B1 = (C - 1) * B1 + (t - 1) * C * B1 := by
        have : t * C - 1 = (C - 1) + (t - 1) * C := by omega
        rw [this, Nat.add_mul]
      have h5 : (C - 1) * B1 + B1 * B2 = B1 * (C + B2 - 1) := by
        have : C + B2 - 1 = (C - 1) + B2 := by omega
        rw [this, Nat.mul_add, Nat.mul_comm B1 (C - 1)]
      omega
    have h4 : (t - 1) * C * B1 ≤ (t - 1) * C * B2 := Nat.mul_le_mul_left ((t - 1) * C) hle
    have h5 : (m + 1) * B1 * B2 ≤ (W + t - 1) * C * B2 := by
      have hWt : (W + t - 1) * C * B2 = W * (C * B2) + (t - 1) * C * B2 := by
        have : W + t - 1 = W + (t - 1) := by omega
        rw [this, Nat.add_mul, Nat.add_mul, Nat.mul_assoc]
      omega
    exact Nat.le_of_mul_le_mul_right h5 hB2
  · simp only [hle, ↓reduceIte] at hW
    have hgt : B2 < B1 := Nat.lt_of_not_le hle
    have hWC : C + B1 - 1 + (M - 1) * (B1 - B2) ≤ W * C := (ceilDiv_le_iff hC).mp hW
    have hmM : m ≤ M - 1 := by omega
    have hmDiff : m * (B1 - B2) ≤ (M - 1) * (B1 - B2) := Nat.mul_le_mul_right (B1 - B2) hmM
    have hsplit : m * B1 = m * B2 + m * (B1 - B2) := by
      have : B1 = B2 + (B1 - B2) := by omega
      conv => lhs; rw [this]
      rw [Nat.mul_add]
    have hts : t * C = C + (t - 1) * C := by
      have : t = 1 + (t - 1) := by omega
      calc t * C = (1 + (t - 1)) * C := by rw [← this]
        _ = C + (t - 1) * C := by rw [Nat.add_mul, Nat.one_mul]
    have hWt : (W + t - 1) * C = W * C + (t - 1) * C := by
      have : W + t - 1 = W + (t - 1) := by omega
      rw [this, Nat.add_mul]
    have hm1 : (m + 1) * B1 = m * B1 + B1 := by rw [Nat.add_mul, Nat.one_mul]
    omega

/-- Dominance over DeepGEMM: our tight warmup bound NEVER exceeds DeepGEMM's heuristic. -/
theorem tightWarmupWaves_le_deepgemm
    (M C B1 B2 : Nat) (hC : 0 < C) (hB1 : 0 < B1) (hB2 : 0 < B2) :
    tightWarmupWaves M C B1 B2 ≤ deepgemmWarmupWaves M C B1 B2 := by
  unfold tightWarmupWaves deepgemmWarmupWaves
  dsimp only
  apply Nat.le_trans _ (Nat.le_max_right _ _)
  by_cases hle : B1 ≤ B2
  · have hngt : ¬ B1 > B2 := Nat.not_lt_of_ge hle
    simp only [hle, hngt, ↓reduceIte, Nat.mul_zero, Nat.add_zero]
    have hCB2 : 0 < C * B2 := Nat.mul_pos hC hB2
    rw [ceilDiv_le_iff hCB2]
    have hB1C : B1 ≤ ceilDiv B1 C * C := (ceilDiv_le_iff hC).mp (Nat.le_refl _)
    have h1 : B1 * B2 ≤ ceilDiv B1 C * C * B2 := Nat.mul_le_mul_right B2 hB1C
    have h2 : B1 * C ≤ C * B2 := by
      rw [Nat.mul_comm B1 C]
      exact Nat.mul_le_mul_left C hle
    have h3 : (ceilDiv B1 C + 1) * (C * B2) = ceilDiv B1 C * C * B2 + C * B2 := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_assoc]
    have h4 : B1 * (C + B2 - 1) ≤ B1 * C + B1 * B2 := by
      have : C + B2 - 1 ≤ C + B2 := by omega
      calc B1 * (C + B2 - 1) ≤ B1 * (C + B2) := Nat.mul_le_mul_left B1 this
        _ = B1 * C + B1 * B2 := Nat.mul_add B1 C B2
    omega
  · have hgt : B1 > B2 := Nat.lt_of_not_le hle
    simp only [hle, hgt, ↓reduceIte]
    rw [ceilDiv_le_iff hC]
    have hbase : B1 + (M - 1) * (B1 - B2) ≤ ceilDiv (B1 + (M - 1) * (B1 - B2)) C * C :=
      (ceilDiv_le_iff hC).mp (Nat.le_refl _)
    rw [Nat.add_mul, Nat.one_mul]
    omega

/-- Concrete DeepSeek-V4.1-Flash MoE Certificate (`H = 5120 -> B2 = 20`, `I = 1536 -> B1 = 12`,
    `C = 64` 2-CTA clusters on 128-SM SM100, `M = 64`):
    `tightWarmupWaves` cuts warmup in HALF (`1` wave vs DeepGEMM's `2` waves) while remaining
    100% deadlock-free across every alternating wave! -/
theorem deepseek_v41_tight_warmup_saves_50pct :
    tightWarmupWaves 64 64 12 20 = 1 ∧ deepgemmWarmupWaves 64 64 12 20 = 2 := by
  decide

/-! ### Part 2: Tight Ring-Buffer Live-Block Capacity & Zero Generation-Parity Collision -/

def l1StartedBlocks (M C B1 W t : Nat) : Nat :=
  min M (ceilDiv ((W + t) * C) B1)

def l2RetiredBlocks (C B2 t : Nat) : Nat :=
  if t = 0 then 0 else ((t - 1) * C) / B2

/-- Exact analytical upper bound on live M-blocks in the persistent ring buffer across all waves `t`.
    Replaces DeepGEMM's `// TODO: refactor here` conservative `wave_margin = ceilDiv(C, min(B1, B2))`
    with an exact `O(1)` additive margin (+2) verified for every `t : Nat`. -/
def tightMaxLivePoolBlocks (M C B1 B2 W : Nat) : Nat :=
  let afterWarmup := ceilDiv ((W + 1) * C) B1
  let frontier := if B2 > B1 then ceilDiv (M * (B2 - B1)) B2 else 0
  min M (afterWarmup + frontier + 2)

/-- Ring-Buffer Live-Frontier Bound:
    At EVERY wave `t : Nat`, `l1StartedBlocks - l2RetiredBlocks ≤ tightMaxLivePoolBlocks`. -/
theorem live_pool_blocks_bounded
    (M C B1 B2 W t : Nat)
    (hB1 : 0 < B1) (hB2 : 0 < B2) :
    l1StartedBlocks M C B1 W t - l2RetiredBlocks C B2 t ≤ tightMaxLivePoolBlocks M C B1 B2 W := by
  unfold l1StartedBlocks l2RetiredBlocks tightMaxLivePoolBlocks
  dsimp only
  apply Nat.le_min.mpr
  constructor
  · exact Nat.le_trans (Nat.sub_le _ _) (Nat.min_le_left _ _)
  · cases t with
    | zero =>
      simp only [↓reduceIte, Nat.add_zero, Nat.sub_zero]
      have hmono : ceilDiv (W * C) B1 ≤ ceilDiv ((W + 1) * C) B1 :=
        ceilDiv_mono_left (Nat.mul_le_mul_right C (Nat.le_succ W))
      exact Nat.le_trans (Nat.min_le_right _ _) (by omega)
    | succ t' =>
      simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel]
      let x := t' * C
      change min M (ceilDiv ((W + (t' + 1)) * C) B1) - x / B2 ≤
        (ceilDiv ((W + 1) * C) B1 + if B2 > B1 then ceilDiv (M * (B2 - B1)) B2 else 0) + 2
      have hWsum : (W + (t' + 1)) * C = (W + 1) * C + x := by
        have : W + (t' + 1) = (W + 1) + t' := by omega
        rw [this, Nat.add_mul]
      have hSplit : ceilDiv ((W + (t' + 1)) * C) B1 ≤ ceilDiv ((W + 1) * C) B1 + ceilDiv x B1 := by
        rw [hWsum]
        exact ceilDiv_add_le hB1
      by_cases hgt : B2 > B1
      · simp only [hgt, ↓reduceIte]
        by_cases hx : x ≤ M * B1
        · have hB1B2 : 0 < B1 * B2 := Nat.mul_pos hB1 hB2
          have h1 : ceilDiv x B1 * B1 ≤ x + B1 - 1 := mul_ceilDiv_le_add_pred x B1 hB1
          have h1' : ceilDiv x B1 * (B1 * B2) ≤ (x + B1 - 1) * B2 := by
            rw [← Nat.mul_assoc]
            exact Nat.mul_le_mul_right B2 h1
          have h2 : x ≤ (x / B2) * B2 + (B2 - 1) := by
            have hmod := Nat.div_add_mod x B2
            have hlt := Nat.mod_lt x hB2
            rw [Nat.mul_comm (x / B2) B2]
            omega
          have h2' : x * B1 ≤ (x / B2) * (B1 * B2) + (B2 - 1) * B1 := by
            have hm := Nat.mul_le_mul_right B1 h2
            rw [Nat.add_mul, Nat.mul_assoc (x / B2) B2 B1, Nat.mul_comm B2 B1] at hm
            exact hm
          have hxDiff : x * (B2 - B1) ≤ M * B1 * (B2 - B1) := Nat.mul_le_mul_right (B2 - B1) hx
          have hfront : M * (B2 - B1) ≤ ceilDiv (M * (B2 - B1)) B2 * B2 :=
            (ceilDiv_le_iff hB2).mp (Nat.le_refl _)
          have hfront' : M * B1 * (B2 - B1) ≤ ceilDiv (M * (B2 - B1)) B2 * (B1 * B2) := by
            have hm := Nat.mul_le_mul_left B1 hfront
            have lhs : B1 * (M * (B2 - B1)) = M * B1 * (B2 - B1) := by
              rw [← Nat.mul_assoc, Nat.mul_comm B1 M]
            have rhs : B1 * (ceilDiv (M * (B2 - B1)) B2 * B2) = ceilDiv (M * (B2 - B1)) B2 * (B1 * B2) := by
              rw [← Nat.mul_assoc, Nat.mul_comm B1 (ceilDiv _ _), Nat.mul_assoc]
            rwa [lhs, rhs] at hm
          have hxB2 : x * B2 = x * B1 + x * (B2 - B1) := by
            have : B2 = B1 + (B2 - B1) := by omega
            conv => lhs; rw [this]
            rw [Nat.mul_add]
          have hmul : ceilDiv x B1 * (B1 * B2) ≤ (x / B2 + ceilDiv (M * (B2 - B1)) B2 + 2) * (B1 * B2) := by
            have hadd1 : (x + B1 - 1) * B2 ≤ x * B2 + B1 * B2 := by
              have : x + B1 - 1 ≤ x + B1 := by omega
              calc (x + B1 - 1) * B2 ≤ (x + B1) * B2 := Nat.mul_le_mul_right B2 this
                _ = x * B2 + B1 * B2 := Nat.add_mul x B1 B2
            have hadd2 : (B2 - 1) * B1 ≤ B1 * B2 := by
              rw [Nat.mul_comm]
              exact Nat.mul_le_mul_left B1 (by omega)
            have hrhs : (x / B2 + ceilDiv (M * (B2 - B1)) B2 + 2) * (B1 * B2) =
                (x / B2) * (B1 * B2) + ceilDiv (M * (B2 - B1)) B2 * (B1 * B2) + B1 * B2 + B1 * B2 := by
              rw [Nat.add_mul, Nat.add_mul, show 2 * (B1 * B2) = B1 * B2 + B1 * B2 by omega]
              omega
            omega
          have hcx : ceilDiv x B1 ≤ x / B2 + ceilDiv (M * (B2 - B1)) B2 + 2 :=
            Nat.le_of_mul_le_mul_right hmul hB1B2
          have hmin : min M (ceilDiv ((W + (t' + 1)) * C) B1) ≤ ceilDiv ((W + (t' + 1)) * C) B1 :=
            Nat.min_le_right _ _
          omega
        · -- x > M * B1: L1 is capped at M while L2 has already retired at least (M * B1) / B2 blocks!
          have hxge : M * B1 ≤ x := Nat.le_of_not_ge hx
          have hdiv : (M * B1) / B2 ≤ x / B2 := Nat.div_le_div_right hxge
          have hMsplit : M * B2 = M * B1 + M * (B2 - B1) := by
            have : B2 = B1 + (B2 - B1) := by omega
            conv => lhs; rw [this]
            rw [Nat.mul_add]
          have hfront : M * (B2 - B1) ≤ ceilDiv (M * (B2 - B1)) B2 * B2 :=
            (ceilDiv_le_iff hB2).mp (Nat.le_refl _)
          have hMb : M * B1 ≤ ((M * B1) / B2) * B2 + (B2 - 1) := by
            have hmod := Nat.div_add_mod (M * B1) B2
            have hlt := Nat.mod_lt (M * B1) hB2
            rw [Nat.mul_comm ((M * B1) / B2) B2]
            omega
          have hMle : M * B2 ≤ ((M * B1) / B2 + ceilDiv (M * (B2 - B1)) B2 + 1) * B2 := by
            rw [Nat.add_mul, Nat.add_mul, Nat.one_mul]
            omega
          have hMle' : M ≤ (M * B1) / B2 + ceilDiv (M * (B2 - B1)) B2 + 1 :=
            Nat.le_of_mul_le_mul_right hMle hB2
          have hmin : min M (ceilDiv ((W + (t' + 1)) * C) B1) ≤ M := Nat.min_le_left _ _
          omega
      · simp only [hgt, ↓reduceIte, Nat.add_zero]
        have hB2leB1 : B2 ≤ B1 := Nat.le_of_not_gt hgt
        have h1 : ceilDiv x B1 ≤ ceilDiv x B2 := ceilDiv_antitone_right (Nat.le_refl x) hB2 hB2leB1
        have h2 : ceilDiv x B2 ≤ x / B2 + 1 := ceilDiv_le_div_add_one x B2 hB2
        have hmin : min M (ceilDiv ((W + (t' + 1)) * C) B1) ≤ ceilDiv ((W + (t' + 1)) * C) B1 :=
          Nat.min_le_right _ _
        omega

/-- Generation-Parity Zero-Collision Certificate:
    Whenever two simultaneously active M-blocks `m1 < m2` lie within live window `m2 - m1 < R`
    (guaranteed whenever ring capacity `R ≥ tightMaxLivePoolBlocks`), their ring slots
    `m1 % R` and `m2 % R` are strictly distinct — `L2KBlockDependency`'s XOR parity bit never aliases! -/
theorem ring_slot_no_generation_collision
    {m1 m2 R : Nat} (hlt : m1 < m2) (hwin : m2 - m1 < R) :
    m1 % R ≠ m2 % R := by
  intro heq
  have hR : 0 < R := by omega
  have h1 := Nat.div_add_mod m1 R
  have h2 := Nat.div_add_mod m2 R
  have hq : m1 / R < m2 / R := by
    apply Nat.lt_of_not_ge
    intro hle
    have hm : R * (m2 / R) ≤ R * (m1 / R) := Nat.mul_le_mul_left R hle
    omega
  have hdiff : R * (m1 / R + 1) ≤ R * (m2 / R) := Nat.mul_le_mul_left R hq
  rw [Nat.mul_add, Nat.mul_one] at hdiff
  omega

/-! ### Part 3: Heterogeneous WarpGroup Register Reconfiguration (SM100 Mega-MHC) -/

structure RoleBudget where
  warpgroups    : Nat
  regsPerThread : Nat
  threadsPerWG  : Nat := 128
  deriving DecidableEq, Repr

def totalRoleRegs : List RoleBudget → Nat
  | []      => 0
  | r :: rs => r.warpgroups * r.threadsPerWG * r.regsPerThread + totalRoleRegs rs

def totalRoleThreads : List RoleBudget → Nat
  | []      => 0
  | r :: rs => r.warpgroups * r.threadsPerWG + totalRoleThreads rs

def allRolesBounded : List RoleBudget → Prop
  | []      => True
  | r :: rs => r.regsPerThread ≤ 255 ∧ allRolesBounded rs

def HeteroCtaLegal (smRegBudget entryRegsPerThread : Nat) (roles : List RoleBudget) : Prop :=
  allRolesBounded roles ∧
  totalRoleRegs roles ≤ smRegBudget ∧
  totalRoleRegs roles ≤ entryRegsPerThread * totalRoleThreads roles

/-- DeepInfer SM100 Mega-MHC exact 6-WG heterogeneous profile (`sm100_mega_mhc_inference.cuh:79-88`):
    WG0 (control/TMA/MMA)=32, WG1-2 (Post)=136, WG3 (Epilogue)=40, WG4 (Mix)=40, WG5 (Norm)=96. -/
def deepinferSM100MegaMhcRoles : List RoleBudget :=
  [ { warpgroups := 1, regsPerThread := 32 }
  , { warpgroups := 2, regsPerThread := 136 }
  , { warpgroups := 1, regsPerThread := 40 }
  , { warpgroups := 1, regsPerThread := 40 }
  , { warpgroups := 1, regsPerThread := 96 } ]

def uniformHighRegRoles : List RoleBudget :=
  [ { warpgroups := 6, regsPerThread := 136 } ]

/-- Heterogeneous Register Reconfiguration Strictly Enlarges the Feasible Megakernel Space:
    Uniform 6-WG allocation at 136 regs/thread overflows SM100's 64,512-reg budget (`104,448 > 64,512`),
    whereas DeepInfer's heterogeneous profile fits cleanly at `61,440 ≤ 64,512` (exact 80-reg entry pool). -/
theorem hetero_reconfig_unlocks_infeasible_uniform :
    HeteroCtaLegal 64512 80 deepinferSM100MegaMhcRoles ∧
    ¬ HeteroCtaLegal 64512 80 uniformHighRegRoles := by
  constructor
  · simp [HeteroCtaLegal, allRolesBounded, totalRoleRegs, totalRoleThreads, deepinferSM100MegaMhcRoles]
  · intro ⟨_, hsm, _⟩
    simp [totalRoleRegs, uniformHighRegRoles] at hsm

/-- Register-Rebalancing Conservation: transferring `delta` regs/thread from one equal-size WG role
    to another preserves the total CTA register footprint identically (zero-cost RKF mutation). -/
theorem hetero_reg_transfer_preserves_total
    (wg thr rProd rCons delta : Nat) (hge : delta ≤ rProd) :
    wg * thr * (rProd - delta) + wg * thr * (rCons + delta) =
    wg * thr * rProd + wg * thr * rCons := by
  rw [← Nat.mul_add, ← Nat.mul_add]
  have : (rProd - delta) + (rCons + delta) = rProd + rCons := by omega
  rw [this]

/-! ### Part 4: Fine-Grained K-Block Bitmask Streaming (`L2KBlockDependency`) -/

/-- K-Block Bitmask Streaming Latency Certificate:
    Instead of blocking L2 until all `nL1` N-blocks complete (`nL1 * tL1`), K-block bitmask
    streaming triggers L2 as soon as `ratio` L1 N-blocks complete (`ratio * tL1`), hiding
    `(nL1 - ratio) * tL1` cycles of pipeline startup latency. -/
theorem kblock_bitmask_hides_l1_tail
    (nL1 ratio tL1 : Nat) (hRatio : ratio < nL1) (hT : 0 < tL1) :
    ratio * tL1 + (nL1 - ratio) * tL1 = nL1 * tL1 ∧ ratio * tL1 < nL1 * tL1 := by
  constructor
  · rw [← Nat.add_mul, Nat.add_sub_of_le (Nat.le_of_lt hRatio)]
  · exact Nat.mul_lt_mul_of_pos_right hRatio hT

/-! ### Part 5: Lazy Shifted Cross-Sublayer Fusion, Pointer Contract & Engram Hook Guard -/

/-- Exact eligibility predicate mirroring `hc.py:90-92, 188-195` (`_hc_fused_post_pre` -> `_mega_mhc`),
    where `fnHidden = hcMult * hidden` must divide `hcMult * 1024` (i.e. `4096` for `hcMult = 4`). -/
def MegaMhcEligible (cfg : Bool × Bool × Nat × Nat) : Prop :=
  let (hasHook, hasPost, m, fnHidden) := cfg
  hasHook = false ∧ hasPost = true ∧ m = 4 ∧ fnHidden % (4 * 1024) = 0

/-- Hook Safety Certificate: whenever an external trunk intervention (e.g. Engram) sits between
    `hc_post` and `hc_pre`, monolithic `mega_mhc` fusion is formally forbidden. -/
theorem engram_hook_blocks_mega_mhc (hasPost : Bool) (m fnHidden : Nat) :
    ¬ MegaMhcEligible (true, hasPost, m, fnHidden) := by
  intro ⟨hHook, _, _, _⟩
  contradiction

/-- Byte-Conservation Certificate for Lazy Shifted Mega-MHC + SymBuffer Pointer Contract:
    - Unfused boundary: writes `new_residual` (`rBytes`), re-reads `new_residual` (`rBytes`),
      writes `y_fp8` (`yBytes`), then copies `y_fp8` into `sym_buffer` (`2 * yBytes`).
    - Lazy shifted Mega-MHC with pointer contract: streams `new_residual` once (`rBytes`) and
      writes `y_fp8` directly into `sym_buffer` (`yBytes`), saving `rBytes + 2 * yBytes` HBM bytes. -/
theorem lazy_shifted_pointer_contract_saves_hbm
    (baseBytes rBytes yBytes : Nat) (hR : 0 < rBytes) (hY : 0 < yBytes) :
    let unfusedBytes := baseBytes + 2 * rBytes + 3 * yBytes
    let fusedBytes   := baseBytes + rBytes + yBytes
    fusedBytes + (rBytes + 2 * yBytes) = unfusedBytes ∧ fusedBytes < unfusedBytes := by
  dsimp only
  omega

end MegaKernelDeadlock
