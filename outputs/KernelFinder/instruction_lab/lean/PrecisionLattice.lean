/- Formal Precision Lattice, On-Chip Capacity Phase Transitions, and 2D Pareto Joint DP Pruning.
   Bridges `FP4E2M1.lean` (exact 4-bit encoding) and `HardwareWitness.lean` (hardware legality)
   to formalize joint quantization + operator fusion co-search with zero `sorry`. -/

namespace PrecisionLattice

/-- Discrete tensor storage / boundary precision formats across NVIDIA, Ascend, and Tenstorrent. -/
inductive DType where
  | fp32
  | bf16
  | fp8_e4m3
  | bfp8
  | fp4_e2m1
  | bfp4
  deriving DecidableEq, Repr

/-- Target accelerator family for hardware-native decode instruction overhead. -/
inductive Arch where
  | nvidiaSM89
  | ascend910C
  | tenstorrentBlackhole
  deriving DecidableEq, Repr

/-- Bit-width per scalar element (mantissa/sign payload). -/
def bits : DType → Nat
  | .fp32     => 32
  | .bf16     => 16
  | .fp8_e4m3 => 8
  | .bfp8     => 8
  | .fp4_e2m1 => 4
  | .bfp4     => 4

/-- Shared block-exponent / block-scale group size (1 scale byte per group; 0 if ungrouped).
    - Tenstorrent BFP8 / BFP4 (`bfloat8_b` / `bfloat4_b`): 1 shared exponent byte per 16 values
      -> 32x32 tile = 1024 + 64 = 1088 B (BFP8) and 512 + 64 = 576 B (BFP4).
    - OCP MXFP4 (`fp4_e2m1`): 1 shared E8M0 scale byte per 32 values -> 544 B per 1024 values. -/
def scaleGroup : DType → Nat
  | .fp32     => 0
  | .bf16     => 0
  | .fp8_e4m3 => 0
  | .bfp8     => 16
  | .fp4_e2m1 => 32
  | .bfp4     => 16

/-- Conservative scaled unit quantization noise envelope (integer proxy for sigma^2 * 10^4).
    Strictly monotone against precision quality: lower bit-width incurs higher error unit. -/
def errUnit : DType → Nat
  | .fp32     => 0
  | .bf16     => 2
  | .fp8_e4m3 => 12
  | .bfp8     => 16
  | .fp4_e2m1 => 96
  | .bfp4     => 112

/-- Hardware-native decode cost per vector group (in abstract ALU instruction equivalents).
    Reflects SM89 zero-LUT `prmt.b32` (3 ops for FP4) and Tenstorrent native BFP8/BFP4 (0 ops). -/
def decodeOps : Arch → DType → Nat
  | .nvidiaSM89,           .fp32     => 0
  | .nvidiaSM89,           .bf16     => 1
  | .nvidiaSM89,           .fp8_e4m3 => 2
  | .nvidiaSM89,           .bfp8     => 3
  | .nvidiaSM89,           .fp4_e2m1 => 3
  | .nvidiaSM89,           .bfp4     => 4
  | .ascend910C,           .fp32     => 0
  | .ascend910C,           .bf16     => 0
  | .ascend910C,           .fp8_e4m3 => 2
  | .ascend910C,           .bfp8     => 3
  | .ascend910C,           .fp4_e2m1 => 4
  | .ascend910C,           .bfp4     => 4
  | .tenstorrentBlackhole, .fp32     => 0
  | .tenstorrentBlackhole, .bf16     => 0
  | .tenstorrentBlackhole, .fp8_e4m3 => 1
  | .tenstorrentBlackhole, .bfp8     => 0
  | .tenstorrentBlackhole, .fp4_e2m1 => 2
  | .tenstorrentBlackhole, .bfp4     => 0

/-- Calibrated byte footprint for `elems` elements stored in format `d`, including shared
    block exponents (Tenstorrent BFP8/BFP4: +1 B / 16 elems; OCP MXFP4: +1 B / 32 elems). -/
def packedBytes (elems : Nat) (d : DType) : Nat :=
  let payload := (elems * bits d + 7) / 8
  let scales :=
    if scaleGroup d = 0 then 0
    else (elems + scaleGroup d - 1) / scaleGroup d
  payload + scales

/-- Hardware format byte-count proofs matching official Tenstorrent & OCP MXFP4 specs. -/
theorem bfp4_tile32_is_576_bytes : packedBytes (32 * 32) .bfp4 = 576 := by decide
theorem bfp8_tile32_is_1088_bytes : packedBytes (32 * 32) .bfp8 = 1088 := by decide
theorem mxfp4_1024_is_544_bytes : packedBytes (32 * 32) .fp4_e2m1 = 544 := by decide

/-- Precision order: `a` uses no more calibrated bytes for any block (`n ≥ 2`) and no tighter error than `b`. -/
def CoarserEq (a b : DType) : Prop :=
  (∀ n, n ≥ 2 → packedBytes n a ≤ packedBytes n b) ∧ errUnit b ≤ errUnit a

theorem coarserEq_refl (a : DType) : CoarserEq a a :=
  ⟨fun _ _ => Nat.le_refl _, Nat.le_refl _⟩

theorem coarserEq_trans {a b c : DType}
    (hab : CoarserEq a b) (hbc : CoarserEq b c) : CoarserEq a c :=
  ⟨fun n hn => Nat.le_trans (hab.1 n hn) (hbc.1 n hn), Nat.le_trans hbc.2 hab.2⟩

/-- Core capacity monotonicity: choosing a coarser format never increases on-chip SRAM/UB/L1 bytes. -/
theorem coarser_packedBytes_le (elems : Nat) (he : elems ≥ 2) {dLow dHigh : DType}
    (h : CoarserEq dLow dHigh) :
    packedBytes elems dLow ≤ packedBytes elems dHigh :=
  h.1 elems he

/-- Phase-transition theorem: if a fused stage fits on-chip at `dHigh`, it also fits at any coarser `dLow`. -/
theorem coarser_preserves_onchip_fit (elems cap : Nat) (he : elems ≥ 2) {dLow dHigh : DType}
    (h : CoarserEq dLow dHigh)
    (hfit : packedBytes elems dHigh ≤ cap) :
    packedBytes elems dLow ≤ cap :=
  Nat.le_trans (coarser_packedBytes_le elems he h) hfit

/-- Concrete phase-transition proof (Ascend 910C 256 KiB UB, G42 20480-wide x 4 live rows = 81920 elems):
    In FP32 it overflows 256 KiB UB (327,680 B > 262,144 B), forcing a spill cut;
    in BF16 or FP4 it fits completely on-chip, unlocking deeper fusion! -/
theorem phase_transition_ascend910c_g42 :
    packedBytes (4 * 20480) .fp32 > 262144 ∧
    packedBytes (4 * 20480) .bf16 ≤ 262144 ∧
    packedBytes (4 * 20480) .fp4_e2m1 ≤ 262144 := by
  decide

/-- Concrete phase-transition proof (NVIDIA SM89 48 KiB SMEM, 3840-wide x 4 live buffers = 15360 elems):
    In FP32 it overflows 48 KiB SMEM (61,440 B > 49,152 B);
    in BF16/FP8/FP4 it fits completely inside SMEM! -/
theorem phase_transition_sm89_gemma3840 :
    packedBytes (4 * 3840) .fp32 > 49152 ∧
    packedBytes (4 * 3840) .bf16 ≤ 49152 ∧
    packedBytes (4 * 3840) .fp4_e2m1 ≤ 49152 := by
  decide

/-- Concrete capacity advantage (Tenstorrent Blackhole 1.5 MiB L1 SRAM, 20480-wide x 32 tile rows):
    In FP32 it overflows 1.5 MiB L1 (2,621,440 B > 1,572,864 B);
    in BF16/BFP8/BFP4 a full 32-row tile fits completely inside a single Tensix core's L1! -/
theorem phase_transition_blackhole_g42_tile32 :
    packedBytes (32 * 20480) .fp32 > 1572864 ∧
    packedBytes (32 * 20480) .bf16 ≤ 1572864 ∧
    packedBytes (32 * 20480) .bfp4 ≤ 1572864 := by
  decide

/-! ### Additive Hessian-Weighted Error & 2D Pareto Prefix Pruning -/

/-- Weighted quantization error contribution for an edge with discrete Hessian sensitivity `h`. -/
def weightedErr (hessian : Nat) (d : DType) : Nat :=
  hessian * errUnit d

theorem weightedErr_monotone (hessian : Nat) {dLow dHigh : DType}
    (h : CoarserEq dLow dHigh) :
    weightedErr hessian dHigh ≤ weightedErr hessian dLow :=
  Nat.mul_le_mul_left hessian h.2

/-- 2D joint search objective: `(hwCost, err)` where `hwCost` captures additive bytes/decode/launch cost
    and `err` captures additive Hessian-weighted quantization error. -/
structure JointScore where
  hwCost : Nat
  err    : Nat
  deriving DecidableEq, Repr

def JointScore.add (a b : JointScore) : JointScore :=
  { hwCost := a.hwCost + b.hwCost
    err    := a.err + b.err }

def ParetoDom (a b : JointScore) : Prop :=
  a.hwCost ≤ b.hwCost ∧ a.err ≤ b.err

def paretoDomBool (a b : JointScore) : Bool :=
  decide (a.hwCost ≤ b.hwCost) && decide (a.err ≤ b.err)

theorem paretoDomBool_iff (a b : JointScore) :
    paretoDomBool a b = true ↔ ParetoDom a b := by
  unfold paretoDomBool ParetoDom
  simp [Bool.and_eq_true]

theorem paretoDom_refl (a : JointScore) : ParetoDom a a :=
  ⟨Nat.le_refl _, Nat.le_refl _⟩

theorem paretoDom_trans {a b c : JointScore}
    (hab : ParetoDom a b) (hbc : ParetoDom b c) : ParetoDom a c :=
  ⟨Nat.le_trans hab.1 hbc.1, Nat.le_trans hab.2 hbc.2⟩

/-- 2D Pareto Prefix Pruning Congruence Theorem:
    If prefix `a` 2D-dominates prefix `b`, then for EVERY suffix `suf`,
    `a.add suf` STILL 2D-dominates `b.add suf`.
    Thus dropping dominated `(hwCost, err)` prefixes at any DP boundary is 100% sound. -/
theorem paretoDom_add_right {a b : JointScore} (suf : JointScore)
    (hdom : ParetoDom a b) :
    ParetoDom (a.add suf) (b.add suf) := by
  rcases hdom with ⟨hC, hE⟩
  simp only [ParetoDom, JointScore.add]
  exact ⟨Nat.add_le_add_right hC suf.hwCost, Nat.add_le_add_right hE suf.err⟩

/-- Lagrangian scalarization: `hwCost + lam * err` for nonnegative multiplier `lam`. -/
def lagrangian (lam : Nat) (s : JointScore) : Nat :=
  s.hwCost + lam * s.err

/-- Soundness of "brainless" lambda-sweep DP:
    Every Pareto-dominated state is worse under EVERY nonnegative Lagrangian multiplier `lam`. -/
theorem lagrangian_respects_paretoDom (lam : Nat) {a b : JointScore}
    (hdom : ParetoDom a b) :
    lagrangian lam a ≤ lagrangian lam b := by
  rcases hdom with ⟨hC, hE⟩
  unfold lagrangian
  have hmul : lam * a.err ≤ lam * b.err := Nat.mul_le_mul_left lam hE
  omega

/-- Exact additivity of Lagrangian scalarization across stage composition (enables exact Bellman DP). -/
theorem lagrangian_additive (lam : Nat) (a b : JointScore) :
    lagrangian lam (a.add b) = lagrangian lam a + lagrangian lam b := by
  simp only [lagrangian, JointScore.add, Nat.mul_add]
  omega

end PrecisionLattice
