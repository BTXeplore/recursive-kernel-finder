/- Formal reduction of static disassembly hardware witnesses into Lean 4.
   Covers:
   1. Cross-chip hardware capability bounds (NVIDIA SM89, Huawei Ascend 910C, Tenstorrent Blackhole).
   2. Compressed static disassembly witness (registers, fast on-chip SRAM/UB/L1, spills, static I/O).
   3. Decidable legality verifier with soundness/completeness proof.
   4. Loop-depth & sequential composition theorems enabling O(1) reuse of compressed witnesses.
   5. Permanent spill/capacity pruning certificates and monotone Pareto dominance congruence. -/

namespace HardwareWitness

/-- Static hardware capability limits for a single execution unit (SM / AIV / Tensix core). -/
structure HwCap where
  maxRegsPerThread : Nat
  regFilePerUnit   : Nat
  fastMemBytes     : Nat
  vecAlignBytes    : Nat
  deriving DecidableEq, Repr

def nvidiaSM89 : HwCap :=
  { maxRegsPerThread := 255
    regFilePerUnit   := 65536
    fastMemBytes     := 49152   -- 48 KiB static SMEM per block default
    vecAlignBytes    := 16 }    -- 128-bit LDG.E.128 / STG.E.128

def ascend910C : HwCap :=
  { maxRegsPerThread := 256
    regFilePerUnit   := 65536
    fastMemBytes     := 262144  -- 256 KiB AIV Unified Buffer (UB)
    vecAlignBytes    := 32 }    -- 256-bit vector alignment

def tenstorrentBlackhole : HwCap :=
  { maxRegsPerThread := 64
    regFilePerUnit   := 4096
    fastMemBytes     := 1572864 -- 1.5 MiB Tensix L1 SRAM (Circular Buffers)
    vecAlignBytes    := 32 }    -- 32x32 tile row alignment

/-- Compressed static disassembly witness extracted from nvdisasm / BiShengIR / TT-Metalium.
    All instruction counts are strictly static disassembly counts, distinct from dynamic counters. -/
structure DisasmWitness where
  regsPerThread : Nat
  ctaThreads    : Nat
  fastBytes     : Nat
  frameBytes    : Nat
  spillOps      : Nat   -- static LDL + STL spill instructions
  staticLdg     : Nat
  staticStg     : Nat
  staticVec128  : Nat   -- static LDG.128 + STG.128 instructions
  staticBar     : Nat
  totalInsns    : Nat
  errBound      : Nat   -- scaled discrete error envelope (0 for exact FP32, ready for PrecisionLattice)
  deriving DecidableEq, Repr

/-- Hardware legality predicate checked against static disassembly witness. -/
def WitnessLegal (hw : HwCap) (w : DisasmWitness) : Prop :=
  w.regsPerThread ≤ hw.maxRegsPerThread ∧
  w.regsPerThread * w.ctaThreads ≤ hw.regFilePerUnit ∧
  w.fastBytes ≤ hw.fastMemBytes ∧
  w.frameBytes = 0 ∧
  w.spillOps = 0

/-- Executable Boolean verifier usable both in Lean proofs (via `decide`) and mirrored in Python. -/
def witnessLegalBool (hw : HwCap) (w : DisasmWitness) : Bool :=
  decide (w.regsPerThread ≤ hw.maxRegsPerThread) &&
  decide (w.regsPerThread * w.ctaThreads ≤ hw.regFilePerUnit) &&
  decide (w.fastBytes ≤ hw.fastMemBytes) &&
  decide (w.frameBytes = 0) &&
  decide (w.spillOps = 0)

theorem witnessLegalBool_iff (hw : HwCap) (w : DisasmWitness) :
    witnessLegalBool hw w = true ↔ WitnessLegal hw w := by
  unfold witnessLegalBool WitnessLegal
  simp [Bool.and_eq_true]
  omega

/-- Static I/O instruction footprint of a witness (distinct from dynamic DRAM/L2 traffic). -/
def staticIO (w : DisasmWitness) : Nat :=
  w.staticLdg + w.staticStg

/-- Sequential composition of two stage witnesses (e.g., stage handoff or consecutive loop steps).
    On-chip memory and register pressure take the peak; static instructions, spills, and error bounds add. -/
def composeSeq (a b : DisasmWitness) : DisasmWitness :=
  { regsPerThread := max a.regsPerThread b.regsPerThread
    ctaThreads    := max a.ctaThreads b.ctaThreads
    fastBytes     := max a.fastBytes b.fastBytes
    frameBytes    := a.frameBytes + b.frameBytes
    spillOps      := a.spillOps + b.spillOps
    staticLdg     := a.staticLdg + b.staticLdg
    staticStg     := a.staticStg + b.staticStg
    staticVec128  := a.staticVec128 + b.staticVec128
    staticBar     := a.staticBar + b.staticBar
    totalInsns    := a.totalInsns + b.totalInsns
    errBound      := a.errBound + b.errBound }

/-- Co-resident fused composition (both stages share the same on-chip fast SRAM/UB/L1 simultaneously). -/
def composeCoResident (a b : DisasmWitness) : DisasmWitness :=
  { regsPerThread := max a.regsPerThread b.regsPerThread
    ctaThreads    := max a.ctaThreads b.ctaThreads
    fastBytes     := a.fastBytes + b.fastBytes
    frameBytes    := a.frameBytes + b.frameBytes
    spillOps      := a.spillOps + b.spillOps
    staticLdg     := a.staticLdg + b.staticLdg
    staticStg     := a.staticStg + b.staticStg
    staticVec128  := a.staticVec128 + b.staticVec128
    staticBar     := a.staticBar + b.staticBar
    totalInsns    := a.totalInsns + b.totalInsns
    errBound      := a.errBound + b.errBound }

/-- Empty identity witness for 0-iteration loop base case. -/
def emptyWitness : DisasmWitness :=
  { regsPerThread := 0
    ctaThreads    := 0
    fastBytes     := 0
    frameBytes    := 0
    spillOps      := 0
    staticLdg     := 0
    staticStg     := 0
    staticVec128  := 0
    staticBar     := 0
    totalInsns    := 0
    errBound      := 0 }

/-- Loop-level witness repetition: execute a verified loop body `L` times sequentially. -/
def loopRepeat : Nat → DisasmWitness → DisasmWitness
  | 0, _     => emptyWitness
  | n + 1, w => composeSeq (loopRepeat n w) w

theorem emptyWitness_legal (hw : HwCap) : WitnessLegal hw emptyWitness := by
  simp [WitnessLegal, emptyWitness]

/-- Reusable stage legality: if `a` and `b` are legal with identical CTA width, their sequential
    composition is guaranteed hardware-legal without re-verifying the merged binary. -/
theorem composeSeq_legal_same_cta (hw : HwCap) (a b : DisasmWitness)
    (hcta : a.ctaThreads = b.ctaThreads)
    (ha : WitnessLegal hw a) (hb : WitnessLegal hw b) :
    WitnessLegal hw (composeSeq a b) := by
  rcases ha with ⟨haR, haRF, haM, haF, haS⟩
  rcases hb with ⟨hbR, hbRF, hbM, hbF, hbS⟩
  simp only [WitnessLegal, composeSeq]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · omega
  · rw [← hcta, Nat.max_self]
    by_cases h : a.regsPerThread ≤ b.regsPerThread
    · rw [Nat.max_eq_right h, hcta]; exact hbRF
    · rw [Nat.max_eq_left (by omega)]; exact haRF
  · omega
  · omega
  · omega

/-- Loop-level reuse theorem: if a single loop-body witness `w` is hardware-legal, then ANY loop
    depth `L` (`loopRepeat L w`) is guaranteed hardware-legal. -/
theorem loopRepeat_legal (hw : HwCap) (w : DisasmWitness) (L : Nat)
    (hwl : WitnessLegal hw w) :
    WitnessLegal hw (loopRepeat L w) := by
  induction L with
  | zero =>
    exact emptyWitness_legal hw
  | succ n ih =>
    cases n with
    | zero =>
      rcases hwl with ⟨hR, hRF, hM, hF, hS⟩
      simp [loopRepeat, composeSeq, emptyWitness, WitnessLegal]
      exact ⟨hR, hRF, hM, hF, hS⟩
    | succ m =>
      have hcta : ∀ k, (loopRepeat (k + 1) w).ctaThreads = w.ctaThreads := by
        intro k
        induction k with
        | zero => simp [loopRepeat, composeSeq, emptyWitness]
        | succ k' ihk =>
          change max (loopRepeat (k' + 1) w).ctaThreads w.ctaThreads = w.ctaThreads
          rw [ihk, Nat.max_self]
      exact composeSeq_legal_same_cta hw (loopRepeat (m + 1) w) w (hcta m) ih hwl

/-- Exact linear scaling of static instruction count across loop depth `L`. -/
theorem loopRepeat_totalInsns (w : DisasmWitness) (L : Nat) :
    (loopRepeat L w).totalInsns = L * w.totalInsns := by
  induction L with
  | zero => simp [loopRepeat, emptyWitness]
  | succ n ih =>
    simp [loopRepeat, composeSeq, ih, Nat.succ_mul]

/-- Exact linear scaling of static I/O count across loop depth `L`. -/
theorem loopRepeat_staticIO (w : DisasmWitness) (L : Nat) :
    staticIO (loopRepeat L w) = L * staticIO w := by
  induction L with
  | zero => simp [loopRepeat, emptyWitness, staticIO]
  | succ n ih =>
    unfold staticIO at ih ⊢
    simp only [loopRepeat, composeSeq]
    rw [Nat.succ_mul]
    omega

/-! ### Permanent Pruning Certificates (Reusable Across Searches) -/

/-- If a stage witness already has register spills (`spillOps > 0`), NO sequential or co-resident
    composition containing it can ever be hardware-legal. Thus its prune certificate is permanent. -/
theorem spill_prunes_all_seq_extensions (hw : HwCap) (a b : DisasmWitness)
    (hspill : a.spillOps > 0) :
    ¬ WitnessLegal hw (composeSeq a b) := by
  intro hleg
  rcases hleg with ⟨_, _, _, _, hS⟩
  simp [composeSeq] at hS
  omega

theorem spill_prunes_all_coresident_extensions (hw : HwCap) (a b : DisasmWitness)
    (hspill : a.spillOps > 0) :
    ¬ WitnessLegal hw (composeCoResident a b) := by
  intro hleg
  rcases hleg with ⟨_, _, _, _, hS⟩
  simp [composeCoResident] at hS
  omega

/-- If a stage already overflows on-chip fast memory (SMEM / UB / L1), NO extension can ever fit. -/
theorem fastMem_overflow_prunes_seq (hw : HwCap) (a b : DisasmWitness)
    (hover : a.fastBytes > hw.fastMemBytes) :
    ¬ WitnessLegal hw (composeSeq a b) := by
  intro hleg
  rcases hleg with ⟨_, _, hM, _, _⟩
  simp [composeSeq] at hM
  omega

theorem fastMem_overflow_prunes_coresident (hw : HwCap) (a b : DisasmWitness)
    (hover : a.fastBytes > hw.fastMemBytes) :
    ¬ WitnessLegal hw (composeCoResident a b) := by
  intro hleg
  rcases hleg with ⟨_, _, hM, _, _⟩
  simp [composeCoResident] at hM
  omega

/-! ### Multi-Objective Pareto Dominance & Sound Pruning Congruence -/

/-- Witness `a` Pareto-dominates witness `b` if `a` is no worse on every static hardware axis
    AND on the discrete error envelope, with no more spills or frame usage. -/
def Dominates (a b : DisasmWitness) : Prop :=
  a.regsPerThread ≤ b.regsPerThread ∧
  a.ctaThreads    ≤ b.ctaThreads ∧
  a.fastBytes     ≤ b.fastBytes ∧
  a.frameBytes    ≤ b.frameBytes ∧
  a.spillOps      ≤ b.spillOps ∧
  staticIO a      ≤ staticIO b ∧
  a.staticBar     ≤ b.staticBar ∧
  a.totalInsns    ≤ b.totalInsns ∧
  a.errBound      ≤ b.errBound

theorem dominates_refl (a : DisasmWitness) : Dominates a a := by
  unfold Dominates
  exact ⟨Nat.le_refl _, Nat.le_refl _, Nat.le_refl _, Nat.le_refl _,
         Nat.le_refl _, Nat.le_refl _, Nat.le_refl _, Nat.le_refl _, Nat.le_refl _⟩

theorem dominates_trans {a b c : DisasmWitness}
    (hab : Dominates a b) (hbc : Dominates b c) : Dominates a c := by
  rcases hab with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩
  rcases hbc with ⟨g1, g2, g3, g4, g5, g6, g7, g8, g9⟩
  unfold Dominates
  exact ⟨Nat.le_trans h1 g1, Nat.le_trans h2 g2, Nat.le_trans h3 g3,
         Nat.le_trans h4 g4, Nat.le_trans h5 g5, Nat.le_trans h6 g6,
         Nat.le_trans h7 g7, Nat.le_trans h8 g8, Nat.le_trans h9 g9⟩

/-- Dominance preserves hardware legality: if `a` dominates `b` and `b` is legal, `a` is legal. -/
theorem dominates_preserves_legal (hw : HwCap) {a b : DisasmWitness}
    (hdom : Dominates a b) (hb : WitnessLegal hw b) :
    WitnessLegal hw a := by
  rcases hdom with ⟨hR, hC, hM, hF, hS, _, _, _, _⟩
  rcases hb with ⟨bR, bRF, bM, bF, bS⟩
  unfold WitnessLegal
  refine ⟨Nat.le_trans hR bR, ?_, Nat.le_trans hM bM, by omega, by omega⟩
  exact Nat.le_trans (Nat.mul_le_mul hR hC) bRF

/-- Sound Pareto prefix pruning congruence: if prefix `a` dominates prefix `b`, then for EVERY
    suffix `suf`, `composeSeq a suf` dominates `composeSeq b suf`.
    Hence pruning dominated prefixes in Bellman-DP never loses any Pareto-optimal full plan. -/
theorem dominates_composeSeq_right {a b : DisasmWitness} (suf : DisasmWitness)
    (hdom : Dominates a b) :
    Dominates (composeSeq a suf) (composeSeq b suf) := by
  rcases hdom with ⟨hR, hC, hM, hF, hS, hIO, hBar, hIns, hErr⟩
  simp only [staticIO] at hIO
  simp only [Dominates, composeSeq, staticIO]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

/-- Precision-capacity monotonicity lemma (bridge to PrecisionLattice):
    lowering tensor bit-width never increases on-chip buffer bytes, preserving fast-memory fit. -/
def packedBytes (elems bits : Nat) : Nat :=
  (elems * bits + 7) / 8

theorem lower_bits_preserves_fastMem_fit (elems bitsLow bitsHigh cap : Nat)
    (hbits : bitsLow ≤ bitsHigh)
    (hfit : packedBytes elems bitsHigh ≤ cap) :
    packedBytes elems bitsLow ≤ cap := by
  unfold packedBytes at hfit ⊢
  have hmul : elems * bitsLow ≤ elems * bitsHigh := Nat.mul_le_mul_left elems hbits
  have hdiv : (elems * bitsLow + 7) / 8 ≤ (elems * bitsHigh + 7) / 8 :=
    Nat.div_le_div_right (by omega)
  exact Nat.le_trans hdiv hfit

end HardwareWitness
