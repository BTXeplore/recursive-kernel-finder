/- Formal Pipeline Backpressure, Neck Surgery Cut Theorem, Integer Little's Law Conservation,
   and 2D Bidirectional Torus / Dual-NoC Load-Balance Bounds (Hardware Feedback 2.0).
   Standalone Lean 4.36.0 with zero Mathlib, zero `sorry`, and standard axioms only. -/
import HardwareGraphWitness
import SpatialCommGeometry

namespace PipelineBackpressure
open HardwareGraphWitness SpatialCommGeometry

/-! ### Part 1: Neck Surgery (Poincaré-Inspired L2-Resident Cut-Width Speedup Certificates) -/

theorem ceilDiv_add_le_succ {a b d : Nat} (hd : 0 < d) :
    ceilDiv a d + ceilDiv b d ≤ ceilDiv (a + b) d + 1 := by
  have hne : d ≠ 0 := Nat.ne_of_gt hd
  have ha : ceilDiv a d * d ≤ a + d - 1 := by
    simp only [ceilDiv, hne, ↓reduceIte]; exact Nat.div_mul_le_self (a + d - 1) d
  have hb : ceilDiv b d * d ≤ b + d - 1 := by
    simp only [ceilDiv, hne, ↓reduceIte]; exact Nat.div_mul_le_self (b + d - 1) d
  have hab : a + b ≤ ceilDiv (a + b) d * d := (ceilDiv_le_iff hd).mp (Nat.le_refl _)
  have hlt : (ceilDiv a d + ceilDiv b d) * d < (ceilDiv (a + b) d + 2) * d := by
    rw [Nat.add_mul, Nat.add_mul]
    have h2 : 2 * d = d + d := by omega
    omega
  have hlt' : ceilDiv a d + ceilDiv b d < ceilDiv (a + b) d + 2 :=
    Nat.lt_of_mul_lt_mul_right hlt
  omega

/-- Capacity Neck Surgery: an overflowing fused live-set is permanently illegal,
    whereas splitting at an L2-resident neck preserves hard legality with zero extra DRAM. -/
theorem neck_surgery_rescues_capacity (hw : HwCap2)
    (fused head tail : FeasWitness) (neckBytes : Nat)
    (hOver : fused.fastBytes > hw.usableFastBytes ∨ fused.spillOps > 0)
    (hHead : FeasLegal hw head) (hTail : FeasLegal hw tail)
    (hCta  : head.ctaThreads = tail.ctaThreads)
    (hL2   : neckBytes ≤ hw.l2CacheBytes) :
    ¬ FeasLegal hw fused ∧ FeasLegal hw (head.composeSeq tail) ∧ neckBytes ≤ hw.l2CacheBytes := by
  refine ⟨?_, ?_, hL2⟩
  · intro ⟨_, _, hf, _, hs⟩; omega
  · rcases hHead with ⟨h1, h2, h3, h4, h5⟩
    rcases hTail with ⟨t1, t2, t3, t4, t5⟩
    simp only [FeasLegal, FeasWitness.composeSeq]
    refine ⟨by omega, ?_, by omega, by omega, by omega⟩
    rw [← hCta, Nat.max_self]
    by_cases h : head.regsPerThread ≤ tail.regsPerThread
    · rw [Nat.max_eq_right h, hCta]; exact t2
    · rw [Nat.max_eq_left (by omega)]; exact h2

/-- Occupancy-Cliff & Barrier Neck Surgery: exact sufficient integer speedup certificate
    for when cutting at an L2-resident neck strictly beats monolithic fusion. -/
theorem neck_surgery_beats_fusion
    (M occF occH occT wHead wTail wExtra bF bH bT dramCyc l2Handoff launchCyc : Nat)
    (hF : 0 < occF) (hH : occF ≤ occH) (hT : 0 < occT)
    (hCrit :
      ceilDiv (wTail * M) occF + bF >
      ceilDiv ((wTail + wExtra) * M) occT + bH + bT + l2Handoff + launchCyc + 1) :
    ceilDiv (wHead * M) occH + ceilDiv ((wTail + wExtra) * M) occT +
      bH + bT + l2Handoff + launchCyc + dramCyc
    < ceilDiv ((wHead + wTail) * M) occF + bF + dramCyc := by
  have hHeadLe : ceilDiv (wHead * M) occH ≤ ceilDiv (wHead * M) occF :=
    ceilDiv_antitone_right (Nat.le_refl _) hF hH
  have hSub := ceilDiv_add_le_succ (a := wHead * M) (b := wTail * M) hF
  have hDist : wHead * M + wTail * M = (wHead + wTail) * M := (Nat.add_mul wHead wTail M).symm
  rw [hDist] at hSub
  have _ := hT
  omega

/-! ### Part 2: Fluid Backpressure & Integer Little's Law Conservation -/

/-- Exact Integer Little's Law: if `N` requests each have latency `≥ L`, finish within `T` ticks,
    and at most `M` requests are simultaneously in flight at every tick, then `N * L ≤ M * T`. -/
theorem littles_law_conservation {N T L M : Nat}
    (issue lat : Fin N → Nat)
    (hLat : ∀ i, L ≤ lat i)
    (hFin : ∀ i, issue i + lat i ≤ T)
    (hCap : ∀ t < T,
      sumFinNat N (fun i => if issue i ≤ t ∧ t < issue i + lat i then 1 else 0) ≤ M) :
    N * L ≤ M * T := by
  have hNL : N * L ≤ sumFinNat N lat := by
    have hconst : ∀ (n : Nat), sumFinNat n (fun _ => L) = n * L := by
      intro n; induction n with
      | zero => simp [sumFinNat]
      | succ k ih => simp [sumFinNat, ih, Nat.succ_mul]
    rw [← hconst N]
    exact sumFinNat_mono N hLat
  have hsum : sumFinNat N lat =
      sumRange T (fun t => sumFinNat N (fun i => if issue i ≤ t ∧ t < issue i + lat i then 1 else 0)) := by
    rw [← sumFinNat_sumRange_swap]
    have hcongr : ∀ (n : Nat) (f g : Fin n → Nat), (∀ i, f i = g i) → sumFinNat n f = sumFinNat n g := by
      intro n f g hfg
      induction n with
      | zero => rfl
      | succ k ih =>
        simp [sumFinNat, ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => hfg i.castSucc),
              hfg (Fin.last k)]
    exact hcongr N _ _ (fun i => (sumRange_indicator T (issue i) (lat i) (hFin i)).symm)
  have hcapSum :
      sumRange T (fun t => sumFinNat N (fun i => if issue i ≤ t ∧ t < issue i + lat i then 1 else 0))
      ≤ T * M := by
    calc sumRange T (fun t => sumFinNat N (fun i => if issue i ≤ t ∧ t < issue i + lat i then 1 else 0))
      _ ≤ sumRange T (fun _ => M) := sumRange_mono T hCap
      _ = T * M := sumRange_const T M
  rw [Nat.mul_comm T M] at hcapSum
  exact Nat.le_trans hNL (hsum ▸ hcapSum)

/-- Bandwidth-Delay Product (BDP) MLP Stall Certificate:
    Whenever in-flight capacity `M * tileBytes < bw * L`, NO schedule obeying Little's Law
    can saturate peak bandwidth `bw` (strictly memory-latency starved). -/
theorem mlp_bdp_stall_certificate {N T L M tileBytes bw : Nat}
    (hLL  : N * L ≤ M * T)
    (hBDP : M * tileBytes < bw * L)
    (hT   : 0 < T) :
    (N * tileBytes) * L ≤ (M * tileBytes) * T ∧ N * tileBytes < bw * T := by
  have hLpos : 0 < L := by
    by_cases h0 : L = 0
    · simp [h0] at hBDP
    · exact Nat.pos_of_ne_zero h0
  have h1 : (N * tileBytes) * L ≤ (M * tileBytes) * T := by
    have hm := Nat.mul_le_mul_right tileBytes hLL
    have lhs : N * L * tileBytes = (N * tileBytes) * L := by
      rw [Nat.mul_assoc, Nat.mul_comm L tileBytes, ← Nat.mul_assoc]
    have rhs : M * T * tileBytes = (M * tileBytes) * T := by
      rw [Nat.mul_assoc, Nat.mul_comm T tileBytes, ← Nat.mul_assoc]
    rwa [lhs, rhs] at hm
  have h2 : (M * tileBytes) * T < (bw * T) * L := by
    have hm := Nat.mul_lt_mul_of_pos_right hBDP hT
    have rhs : bw * L * T = (bw * T) * L := by
      rw [Nat.mul_assoc, Nat.mul_comm L T, ← Nat.mul_assoc]
    rwa [rhs] at hm
  have h3 : (N * tileBytes) * L < (bw * T) * L := Nat.lt_of_le_of_lt h1 h2
  exact ⟨h1, Nat.lt_of_mul_lt_mul_right h3⟩

/-- Single-stage bounded-buffer backpressure conservation (CB / UB / VMEM slot throttle). -/
theorem queue_backpressure_conservation
    (A D : Nat → Nat) (cap t Δ : Nat)
    (hCausal : D t ≤ A t)
    (hBound  : A (t + Δ) ≤ D (t + Δ) + cap) :
    A (t + Δ) - A t ≤ (D (t + Δ) - D t) + cap := by
  omega

/-- Multi-stage telescoping backpressure chain: upstream arrivals over `Δ` are throttled by
    final-stage departures plus the sum of intermediate buffer capacities. -/
def sumCaps : List Nat → Nat
  | []      => 0
  | c :: cs => c + sumCaps cs

theorem chain_backpressure_conservation
    (flow : Nat → Nat → Nat) (caps : List Nat) (t Δ : Nat)
    (hCausal : ∀ i < caps.length, flow (i + 1) t ≤ flow i t)
    (hBound  : ∀ i < caps.length, flow i (t + Δ) ≤ flow (i + 1) (t + Δ) + caps[i]!) :
    flow 0 (t + Δ) - flow 0 t ≤ (flow caps.length (t + Δ) - flow caps.length t) + sumCaps caps := by
  induction caps generalizing flow with
  | nil => simp [sumCaps]
  | cons c cs ih =>
    have h0c : flow 1 t ≤ flow 0 t := hCausal 0 (by simp)
    have h0b : flow 0 (t + Δ) ≤ flow 1 (t + Δ) + c := by
      simpa using hBound 0 (by simp)
    have hstep : flow 0 (t + Δ) - flow 0 t ≤ (flow 1 (t + Δ) - flow 1 t) + c :=
      queue_backpressure_conservation (flow 0) (flow 1) c t Δ h0c h0b
    have htail := ih (fun i => flow (i + 1))
      (fun i hi => hCausal (i + 1) (by simp; omega))
      (fun i hi => by
        have hb := hBound (i + 1) (by simp; omega)
        simpa using hb)
    simp only [List.length_cons, sumCaps, Nat.zero_add] at htail ⊢
    omega

/-! ### Part 3: 2D Bidirectional Torus (Galaxy Blackhole & TPU v6e) & Dual-NoC Balance -/

def torus2DBidirSteps (R C : Nat) : Nat :=
  2 * (R / 2 + C / 2)

/-- Bidirectional 2D Torus strictly beats 1D Ring in synchronization hops for all `R ≥ 2, C ≥ 2`. -/
theorem torus2D_bidir_fewer_steps_than_ring (R C : Nat) (hR : R ≥ 2) (hC : C ≥ 2) :
    torus2DBidirSteps R C < ringLatencySteps (R * C) := by
  have hmesh := mesh2D_strictly_fewer_steps_than_ring R C hR hC
  unfold mesh2DLatencySteps at hmesh
  unfold torus2DBidirSteps
  omega

/-- Concrete Galaxy Blackhole `4x8` & Google TPU v6e `8x8` 2D Torus hop certificates. -/
theorem galaxy_and_tpu_v6e_torus_certs :
    torus2DBidirSteps 4 8 = 12 ∧ ringLatencySteps 32 = 62 ∧
    torus2DBidirSteps 4 8 * 5 < ringLatencySteps 32 ∧
    torus2DBidirSteps 8 8 = 16 ∧ ringLatencySteps 64 = 126 ∧
    torus2DBidirSteps 8 8 * 7 < ringLatencySteps 64 := by
  decide

/-- Dual-NoC (NoC0/NoC1) balanced splitting strictly reduces worst-link load whenever both flows > 0. -/
theorem dual_noc_split_reduces_peak (a b : Nat) (ha : 0 < a) (hb : 0 < b) :
    max a b < a + b := by
  omega

end PipelineBackpressure
