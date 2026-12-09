/- Formal Hardware Dependency Graph Witness, SM89 Occupancy Step Monotonicity,
   Brent DAG Makespan Lower Bound, and Paradox-Safe Two-Tier Dominance (Hardware Feedback 2.0).
   Standalone Lean 4.36.0 with zero Mathlib, zero `sorry`, and standard axioms only. -/

namespace HardwareGraphWitness

def ceilDiv (n d : Nat) : Nat :=
  if d = 0 then 0 else (n + d - 1) / d

def ceilAlign (x g : Nat) : Nat :=
  if g = 0 then x else ceilDiv x g * g

theorem ceilDiv_le_iff {n d m : Nat} (hd : 0 < d) : ceilDiv n d ≤ m ↔ n ≤ m * d := by
  have hne : d ≠ 0 := Nat.ne_of_gt hd
  simp only [ceilDiv, hne, ↓reduceIte]
  rw [Nat.div_le_iff_le_mul_add_pred hd, Nat.mul_comm d m]
  omega

theorem ceilDiv_mono_left {a b d : Nat} (hab : a ≤ b) : ceilDiv a d ≤ ceilDiv b d := by
  by_cases hd : d = 0
  · simp [ceilDiv, hd]
  · simp only [ceilDiv, hd, ↓reduceIte]
    exact Nat.div_le_div_right (by omega)

theorem ceilDiv_antitone_right {a b d₁ d₂ : Nat} (hab : a ≤ b) (hd₂ : 0 < d₂) (hd : d₂ ≤ d₁) :
    ceilDiv a d₁ ≤ ceilDiv b d₂ := by
  have hd₁ : 0 < d₁ := Nat.lt_of_lt_of_le hd₂ hd
  rw [ceilDiv_le_iff hd₁]
  have hb : b ≤ ceilDiv b d₂ * d₂ := (ceilDiv_le_iff hd₂).mp (Nat.le_refl _)
  exact Nat.le_trans hab (Nat.le_trans hb (Nat.mul_le_mul_left _ hd))

theorem ceilAlign_mono {a b g : Nat} (hab : a ≤ b) : ceilAlign a g ≤ ceilAlign b g := by
  by_cases hg : g = 0
  · simp [ceilAlign, hg, hab]
  · simp only [ceilAlign, hg, ↓reduceIte]
    exact Nat.mul_le_mul_right g (ceilDiv_mono_left hab)

private theorem nat_div_antitone {a c₁ c₂ : Nat} (hc₁ : 0 < c₁) (hle : c₁ ≤ c₂) :
    a / c₂ ≤ a / c₁ := by
  have hc₂ : 0 < c₂ := Nat.lt_of_lt_of_le hc₁ hle
  rw [Nat.le_div_iff_mul_le hc₁]
  exact Nat.le_trans (Nat.mul_le_mul_left (a / c₂) hle) (by rw [Nat.mul_comm]; exact Nat.mul_div_le a c₂)

/-! ### Part 1: Unified Multi-Chip DSM Hardware Capabilities & Exact SM89 Occupancy -/

structure HwCap2 where
  maxRegsPerThread : Nat
  regFilePerUnit   : Nat
  numPartitions    : Nat
  regFilePerPart   : Nat
  maxWarpsPerPart  : Nat
  maxWarpsPerUnit  : Nat
  maxCtasPerUnit   : Nat
  warpSize         : Nat
  regGranularity   : Nat
  fastMemBytes     : Nat
  usableFastBytes  : Nat
  l2CacheBytes     : Nat
  vecAlignBytes    : Nat
  deriving DecidableEq, Repr

/-- RTX 4060 Laptop (AD107 SM89): 65,536 regs/SM (4x16,384), 48 max warps/SM, 24 MiB L2. -/
def rtx4060SM89 : HwCap2 :=
  { maxRegsPerThread := 255
    regFilePerUnit   := 65536
    numPartitions    := 4
    regFilePerPart   := 16384
    maxWarpsPerPart  := 12
    maxWarpsPerUnit  := 48
    maxCtasPerUnit   := 24
    warpSize         := 32
    regGranularity   := 8
    fastMemBytes     := 49152
    usableFastBytes  := 49152
    l2CacheBytes     := 25165824  -- exact 24 MiB AD107 L2
    vecAlignBytes    := 16 }

/-- Huawei Ascend 910B3 (DaVinci A2): 192 KiB physical AIV UB (~168 KiB usable), 192 MiB L2. -/
def ascend910B3 : HwCap2 :=
  { maxRegsPerThread := 256
    regFilePerUnit   := 65536
    numPartitions    := 1
    regFilePerPart   := 65536
    maxWarpsPerPart  := 64
    maxWarpsPerUnit  := 64
    maxCtasPerUnit   := 40
    warpSize         := 64
    regGranularity   := 8
    fastMemBytes     := 196608
    usableFastBytes  := 172032
    l2CacheBytes     := 201326592
    vecAlignBytes    := 32 }

/-- Tenstorrent Blackhole Tensix: 1.5 MiB physical L1 (~1.375 MiB usable after fw reserve). -/
def blackholeTensix : HwCap2 :=
  { maxRegsPerThread := 64
    regFilePerUnit   := 4096
    numPartitions    := 1
    regFilePerPart   := 4096
    maxWarpsPerPart  := 32
    maxWarpsPerUnit  := 32
    maxCtasPerUnit   := 120
    warpSize         := 32
    regGranularity   := 4
    fastMemBytes     := 1572864
    usableFastBytes  := 1441792
    l2CacheBytes     := 188743680
    vecAlignBytes    := 32 }

/-- Google TPU v6e (Trillium) Decoupled Scratchpad Machine: 32 MiB VMEM (~28 MiB usable). -/
def googleTpuV6e : HwCap2 :=
  { maxRegsPerThread := 256
    regFilePerUnit   := 32768
    numPartitions    := 1
    regFilePerPart   := 32768
    maxWarpsPerPart  := 128
    maxWarpsPerUnit  := 128
    maxCtasPerUnit   := 2
    warpSize         := 128
    regGranularity   := 8
    fastMemBytes     := 33554432
    usableFastBytes  := 29360128
    l2CacheBytes     := 33554432
    vecAlignBytes    := 128 }

def warpsPerCta (hw : HwCap2) (ctaThreads : Nat) : Nat :=
  ceilDiv ctaThreads hw.warpSize

def regsPerWarp (hw : HwCap2) (regs : Nat) : Nat :=
  ceilAlign regs hw.regGranularity * hw.warpSize

def activeWarps (hw : HwCap2) (regs ctaThreads fastBytes : Nat) : Nat :=
  let wpc := warpsPerCta hw ctaThreads
  if wpc = 0 then 0
  else
    let rpw := regsPerWarp hw regs
    let regWarpsPart :=
      if rpw = 0 then hw.maxWarpsPerPart
      else min hw.maxWarpsPerPart (hw.regFilePerPart / rpw)
    let regCtas  := (regWarpsPart * hw.numPartitions) / wpc
    let smemCtas := if fastBytes = 0 then hw.maxCtasPerUnit else hw.usableFastBytes / fastBytes
    min hw.maxCtasPerUnit (min regCtas smemCtas) * wpc

def occWeightedWork (hw : HwCap2) (work activeW : Nat) : Nat :=
  ceilDiv (work * hw.maxWarpsPerUnit) activeW

theorem activeWarps_antitone_regs (hw : HwCap2) {r₁ r₂ : Nat} (hr : r₁ ≤ r₂)
    (cta fast : Nat) :
    activeWarps hw r₂ cta fast ≤ activeWarps hw r₁ cta fast := by
  unfold activeWarps
  dsimp only
  split
  · exact Nat.le_refl 0
  · apply Nat.mul_le_mul_right
    have hrpw : regsPerWarp hw r₁ ≤ regsPerWarp hw r₂ :=
      Nat.mul_le_mul_right hw.warpSize (ceilAlign_mono hr)
    have hpart :
        (if regsPerWarp hw r₂ = 0 then hw.maxWarpsPerPart
         else min hw.maxWarpsPerPart (hw.regFilePerPart / regsPerWarp hw r₂)) ≤
        (if regsPerWarp hw r₁ = 0 then hw.maxWarpsPerPart
         else min hw.maxWarpsPerPart (hw.regFilePerPart / regsPerWarp hw r₁)) := by
      by_cases h1 : regsPerWarp hw r₁ = 0
      · simp only [h1, ↓reduceIte]
        by_cases h2 : regsPerWarp hw r₂ = 0
        · simp [h2]
        · simp only [h2, ↓reduceIte]
          exact Nat.min_le_left _ _
      · have hpos1 : 0 < regsPerWarp hw r₁ := Nat.pos_of_ne_zero h1
        have h2 : regsPerWarp hw r₂ ≠ 0 := Nat.ne_of_gt (Nat.lt_of_lt_of_le hpos1 hrpw)
        simp only [h1, h2, ↓reduceIte]
        have hdiv := nat_div_antitone (a := hw.regFilePerPart) hpos1 hrpw
        omega
    have hctas :
        (if regsPerWarp hw r₂ = 0 then hw.maxWarpsPerPart
         else min hw.maxWarpsPerPart (hw.regFilePerPart / regsPerWarp hw r₂)) * hw.numPartitions /
          warpsPerCta hw cta ≤
        (if regsPerWarp hw r₁ = 0 then hw.maxWarpsPerPart
         else min hw.maxWarpsPerPart (hw.regFilePerPart / regsPerWarp hw r₁)) * hw.numPartitions /
          warpsPerCta hw cta :=
      Nat.div_le_div_right (Nat.mul_le_mul_right hw.numPartitions hpart)
    omega

theorem occWeightedWork_mono_regs (hw : HwCap2) {r₁ r₂ w₁ w₂ : Nat}
    (hr : r₁ ≤ r₂) (hwork : w₁ ≤ w₂) (cta fast : Nat)
    (hpos : 0 < activeWarps hw r₂ cta fast) :
    occWeightedWork hw w₁ (activeWarps hw r₁ cta fast) ≤
    occWeightedWork hw w₂ (activeWarps hw r₂ cta fast) := by
  unfold occWeightedWork
  exact ceilDiv_antitone_right
    (Nat.mul_le_mul_right hw.maxWarpsPerUnit hwork)
    hpos
    (activeWarps_antitone_regs hw hr cta fast)

/-- Verified SM89 occupancy step check matching RTX 4060 `stage_0_5` (48 regs) vs `stage_4_5` (30 regs). -/
theorem sm89_stage45_higher_occupancy :
    activeWarps rtx4060SM89 48 256 0 = 40 ∧
    activeWarps rtx4060SM89 30 256 0 = 48 := by
  decide

/-! ### Part 2: Finite Sums & Brent / DAG Makespan Lower Bound -/

def sumFinNat : (n : Nat) → (Fin n → Nat) → Nat
  | 0, _     => 0
  | n + 1, f => sumFinNat n (fun i => f i.castSucc) + f (Fin.last n)

def sumRange : Nat → (Nat → Nat) → Nat
  | 0, _     => 0
  | n + 1, f => sumRange n f + f n

theorem sumFinNat_mono (n : Nat) {f g : Fin n → Nat} (h : ∀ i, f i ≤ g i) :
    sumFinNat n f ≤ sumFinNat n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ k ih =>
    simp only [sumFinNat]
    exact Nat.add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last k))

theorem sumRange_mono (T : Nat) {f g : Nat → Nat} (h : ∀ t < T, f t ≤ g t) :
    sumRange T f ≤ sumRange T g := by
  induction T with
  | zero => exact Nat.le_refl 0
  | succ k ih =>
    simp only [sumRange]
    exact Nat.add_le_add (ih (fun t ht => h t (by omega))) (h k (by omega))

theorem sumRange_const (T c : Nat) : sumRange T (fun _ => c) = T * c := by
  induction T with
  | zero => simp [sumRange]
  | succ k ih => simp [sumRange, ih, Nat.succ_mul]

theorem sumRange_add (T : Nat) (f g : Nat → Nat) :
    sumRange T (fun t => f t + g t) = sumRange T f + sumRange T g := by
  induction T with
  | zero => simp [sumRange]
  | succ k ih => simp only [sumRange, ih]; omega

theorem sumFinNat_sumRange_swap (n T : Nat) (f : Fin n → Nat → Nat) :
    sumFinNat n (fun u => sumRange T (f u)) = sumRange T (fun t => sumFinNat n (fun u => f u t)) := by
  induction n with
  | zero =>
    simp only [sumFinNat]
    induction T with
    | zero => rfl
    | succ k ih =>
      simp only [sumRange]
      rw [← ih, Nat.add_zero]
  | succ k ih =>
    simp only [sumFinNat]
    rw [ih (fun i => f i.castSucc), ← sumRange_add]

theorem sumRange_indicator (T s d : Nat) (h : s + d ≤ T) :
    sumRange T (fun t => if s ≤ t ∧ t < s + d then 1 else 0) = d := by
  induction T generalizing d with
  | zero =>
    have hd : d = 0 := by omega
    subst hd; rfl
  | succ k ih =>
    by_cases hlt : s + d ≤ k
    · have hout : ¬ (s ≤ k ∧ k < s + d) := by omega
      simp only [sumRange, hout, ↓reduceIte, Nat.add_zero]
      exact ih d hlt
    · cases d with
      | zero =>
        have hzero : ∀ m, sumRange m (fun t => if s ≤ t ∧ t < s then 1 else 0) = 0 := by
          intro m; induction m with
          | zero => rfl
          | succ m' ihm =>
            have hf : ¬ (s ≤ m' ∧ m' < s) := by omega
            change sumRange m' (fun t => if s ≤ t ∧ t < s then 1 else 0) +
                   (if s ≤ m' ∧ m' < s then 1 else 0) = 0
            simp only [hf, ↓reduceIte, Nat.add_zero]
            exact ihm
        simpa only [Nat.add_zero] using hzero (k + 1)
      | succ d' =>
        have hin : s ≤ k ∧ k < s + (d' + 1) := by omega
        have hstep : sumRange k (fun t => if s ≤ t ∧ t < s + (d' + 1) then 1 else 0) =
                     sumRange k (fun t => if s ≤ t ∧ t < s + d' then 1 else 0) := by
          have hcongr : ∀ m, m ≤ k →
              sumRange m (fun t => if s ≤ t ∧ t < s + (d' + 1) then 1 else 0) =
              sumRange m (fun t => if s ≤ t ∧ t < s + d' then 1 else 0) := by
            intro m hm
            induction m with
            | zero => rfl
            | succ m' ihm =>
              simp only [sumRange, ihm (by omega)]
              have hiff : (s ≤ m' ∧ m' < s + (d' + 1)) ↔ (s ≤ m' ∧ m' < s + d') := by omega
              simp only [hiff]
          exact hcongr k (Nat.le_refl k)
        change sumRange k (fun t => if s ≤ t ∧ t < s + (d' + 1) then 1 else 0) +
               (if s ≤ k ∧ k < s + (d' + 1) then 1 else 0) = d' + 1
        rw [hstep, ih d' (by omega)]
        simp [hin]

structure OpDag where
  numOps : Nat
  dur    : Fin numOps → Nat
  edge   : Fin numOps → Fin numOps → Prop

inductive PathWeight (dag : OpDag) : Fin dag.numOps → Nat → Prop
  | single (u) : PathWeight dag u (dag.dur u)
  | step {u v w} : PathWeight dag u w → dag.edge u v → PathWeight dag v (w + dag.dur v)

def dagWork (dag : OpDag) : Nat := sumFinNat dag.numOps dag.dur

def activeAt (dag : OpDag) (start : Fin dag.numOps → Nat) (t : Nat) : Nat :=
  sumFinNat dag.numOps (fun u => if start u ≤ t ∧ t < start u + dag.dur u then 1 else 0)

structure ValidSchedule (dag : OpDag) (width makespan : Nat) where
  start    : Fin dag.numOps → Nat
  finish   : ∀ u, start u + dag.dur u ≤ makespan
  precedes : ∀ u v, dag.edge u v → start u + dag.dur u ≤ start v
  cap      : ∀ t < makespan, activeAt dag start t ≤ width

/-- Exact Integer Brent / DAG Makespan Lower Bound:
    No valid width-bounded schedule can finish faster than `max (ceil(work / width)) critPath`. -/
theorem brent_dag_makespan_lb {dag : OpDag} {width makespan critPath : Nat}
    (hw : 0 < width)
    (sched : ValidSchedule dag width makespan)
    (hcrit : ∃ u, PathWeight dag u critPath) :
    max (ceilDiv (dagWork dag) width) critPath ≤ makespan := by
  have hpath : ∀ {u w}, PathWeight dag u w → w ≤ sched.start u + dag.dur u := by
    intro u w hp
    induction hp with
    | single u => omega
    | step _ hedge ih =>
      have hp' := sched.precedes _ _ hedge
      omega
  have hspan : critPath ≤ makespan := by
    obtain ⟨u, hu⟩ := hcrit
    exact Nat.le_trans (hpath hu) (sched.finish u)
  have hwork_eq : dagWork dag = sumRange makespan (activeAt dag sched.start) := by
    unfold dagWork activeAt
    rw [← sumFinNat_sumRange_swap]
    have hcongr : ∀ (n : Nat) (f g : Fin n → Nat), (∀ i, f i = g i) → sumFinNat n f = sumFinNat n g := by
      intro n f g hfg
      induction n with
      | zero => rfl
      | succ k ih => simp [sumFinNat, ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => hfg i.castSucc), hfg (Fin.last k)]
    exact hcongr dag.numOps _ _ (fun u => (sumRange_indicator makespan (sched.start u) (dag.dur u) (sched.finish u)).symm)
  have hwork_le : dagWork dag ≤ makespan * width := by
    rw [hwork_eq]
    calc sumRange makespan (activeAt dag sched.start)
      _ ≤ sumRange makespan (fun _ => width) := sumRange_mono makespan sched.cap
      _ = makespan * width := sumRange_const makespan width
  have hceil : ceilDiv (dagWork dag) width ≤ makespan := (ceilDiv_le_iff hw).mpr hwork_le
  exact Nat.max_le.mpr ⟨hceil, hspan⟩

/-! ### Part 3: Two-Tier Paradox-Safe `HardwareGraphWitness` -/

/-- Tier 1: Hard Feasibility (peak/max semantics; permanent pruning stays 100% sound). -/
structure FeasWitness where
  regsPerThread : Nat
  ctaThreads    : Nat
  fastBytes     : Nat
  frameBytes    : Nat
  spillOps      : Nat
  deriving DecidableEq, Repr

def FeasLegal (hw : HwCap2) (f : FeasWitness) : Prop :=
  f.regsPerThread ≤ hw.maxRegsPerThread ∧
  f.regsPerThread * f.ctaThreads ≤ hw.regFilePerUnit ∧
  f.fastBytes ≤ hw.usableFastBytes ∧
  f.frameBytes = 0 ∧
  f.spillOps = 0

/-- Tier 2: Dependency-Graph & L2-Residency Cost Bounds (fixes the static-dominance paradox). -/
structure CostWitness where
  work                  : Nat
  critPath              : Nat
  occWeightedWork       : Nat
  dramBytes             : Nat
  l2Bytes               : Nat
  peakStageWorkingBytes : Nat
  peakStage2DWrites     : Nat
  barInL2Stages         : Nat
  downstreamBarCp       : Nat
  errBound              : Nat
  deriving DecidableEq, Repr

structure HandoffCost where
  handoffLatency : Nat
  dramSpillBytes : Nat
  l2HandoffBytes : Nat
  deriving DecidableEq, Repr

structure HardwareGraphWitness where
  feas : FeasWitness
  cost : CostWitness
  deriving DecidableEq, Repr

def FeasWitness.composeSeq (a b : FeasWitness) : FeasWitness :=
  { regsPerThread := max a.regsPerThread b.regsPerThread
    ctaThreads    := max a.ctaThreads b.ctaThreads
    fastBytes     := max a.fastBytes b.fastBytes
    frameBytes    := a.frameBytes + b.frameBytes
    spillOps      := a.spillOps + b.spillOps }

def CostWitness.composeSeq (a b : CostWitness) (h : HandoffCost) : CostWitness :=
  { work                  := a.work + b.work
    critPath              := a.critPath + b.critPath + h.handoffLatency
    occWeightedWork       := a.occWeightedWork + b.occWeightedWork
    dramBytes             := a.dramBytes + b.dramBytes + h.dramSpillBytes
    l2Bytes               := a.l2Bytes + b.l2Bytes + h.l2HandoffBytes
    peakStageWorkingBytes := max a.peakStageWorkingBytes b.peakStageWorkingBytes
    peakStage2DWrites     := max a.peakStage2DWrites b.peakStage2DWrites
    barInL2Stages         := a.barInL2Stages + b.barInL2Stages
    downstreamBarCp       := a.downstreamBarCp + b.downstreamBarCp
    errBound              := a.errBound + b.errBound }

def composeSeq (a b : HardwareGraphWitness) (h : HandoffCost) : HardwareGraphWitness :=
  ⟨a.feas.composeSeq b.feas, a.cost.composeSeq b.cost h⟩

def FeasDominates (a b : FeasWitness) : Prop :=
  a.regsPerThread ≤ b.regsPerThread ∧
  a.ctaThreads    ≤ b.ctaThreads ∧
  a.fastBytes     ≤ b.fastBytes ∧
  a.frameBytes    ≤ b.frameBytes ∧
  a.spillOps      ≤ b.spillOps

def CostDominates (a b : CostWitness) : Prop :=
  a.work                  ≤ b.work ∧
  a.critPath              ≤ b.critPath ∧
  a.occWeightedWork       ≤ b.occWeightedWork ∧
  a.dramBytes             ≤ b.dramBytes ∧
  a.l2Bytes               ≤ b.l2Bytes ∧
  a.peakStageWorkingBytes ≤ b.peakStageWorkingBytes ∧
  a.peakStage2DWrites     ≤ b.peakStage2DWrites ∧
  a.barInL2Stages         ≤ b.barInL2Stages ∧
  a.downstreamBarCp       ≤ b.downstreamBarCp ∧
  a.errBound              ≤ b.errBound

def SafeDominates (a b : HardwareGraphWitness) : Prop :=
  FeasDominates a.feas b.feas ∧ CostDominates a.cost b.cost

theorem feasDominates_preserves_legal (hw : HwCap2) {a b : FeasWitness}
    (h : FeasDominates a b) (hb : FeasLegal hw b) : FeasLegal hw a := by
  rcases h with ⟨hR, hC, hF, hFr, hS⟩
  rcases hb with ⟨bR, bRF, bF, bFr, bS⟩
  refine ⟨Nat.le_trans hR bR, Nat.le_trans (Nat.mul_le_mul hR hC) bRF,
          Nat.le_trans hF bF, by omega, by omega⟩

theorem safeDominates_composeSeq_right {a b : HardwareGraphWitness}
    (suf : HardwareGraphWitness) (h : HandoffCost)
    (hdom : SafeDominates a b) :
    SafeDominates (composeSeq a suf h) (composeSeq b suf h) := by
  rcases hdom with ⟨⟨f1, f2, f3, f4, f5⟩, ⟨c1, c2, c3, c4, c5, c6, c7, c8, c9, c10⟩⟩
  refine ⟨?_, ?_⟩
  · simp only [FeasDominates, composeSeq, FeasWitness.composeSeq]; refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> omega
  · simp only [CostDominates, composeSeq, CostWitness.composeSeq]
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

theorem composeSeq_preserves_tail_occupancy (a suf : HardwareGraphWitness) (h : HandoffCost) :
    (composeSeq a suf h).cost.occWeightedWork =
    a.cost.occWeightedWork + suf.cost.occWeightedWork := rfl

/-- Paradox Immunity: `SafeDominates` NEVER prunes a plan that strictly improves L2 working set,
    2D write streams, DRAM bytes, L2-stage barriers, downstream barrier CP, occupancy work, or CP. -/
theorem safeDominates_never_prunes_better_l2_or_tail {a b : HardwareGraphWitness}
    (hwin : b.cost.peakStageWorkingBytes < a.cost.peakStageWorkingBytes ∨
            b.cost.peakStage2DWrites < a.cost.peakStage2DWrites ∨
            b.cost.dramBytes < a.cost.dramBytes ∨
            b.cost.barInL2Stages < a.cost.barInL2Stages ∨
            b.cost.downstreamBarCp < a.cost.downstreamBarCp ∨
            b.cost.occWeightedWork < a.cost.occWeightedWork ∨
            b.cost.critPath < a.cost.critPath) :
    ¬ SafeDominates a b := by
  intro ⟨_, _, hc, ho, hd, _, hws, hw2, hbl, hdb, _⟩
  omega

/-- Concrete RTX 4060 Gemma 724x3840 paradox witnesses:
    `stage_0_4/stage_4_5` (153.22 us) is NEVER pruned by either `stage_0_5` (178.18 us)
    or `stage_0_3/stage_3_5` (156.48 us)! -/
def gemma05 : HardwareGraphWitness :=
  ⟨⟨48, 256, 0, 0, 0⟩, ⟨258, 517, 310, 44482560, 44482560, 44482560, 2, 0, 0, 0⟩⟩

def gemma04_45 : HardwareGraphWitness :=
  ⟨⟨48, 256, 0, 0, 0⟩, ⟨289, 562, 332, 33361920, 55603200, 33361920, 1, 0, 0, 0⟩⟩

def gemma03_35 : HardwareGraphWitness :=
  ⟨⟨40, 256, 0, 0, 0⟩, ⟨286, 542, 286, 33361920, 55603200, 33361920, 1, 1, 269, 0⟩⟩

theorem gemma_winner_never_pruned_by_fused : ¬ SafeDominates gemma05 gemma04_45 :=
  safeDominates_never_prunes_better_l2_or_tail (Or.inl (by decide))

theorem gemma_winner_never_pruned_by_03_35 : ¬ SafeDominates gemma03_35 gemma04_45 :=
  safeDominates_never_prunes_better_l2_or_tail (Or.inr (Or.inr (Or.inr (Or.inl (by decide)))))

end HardwareGraphWitness
