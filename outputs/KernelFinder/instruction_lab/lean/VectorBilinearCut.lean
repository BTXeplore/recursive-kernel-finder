/- Formal d-Dimensional Lossy Inner-Product / KV-Dot Spectral & Volume Lower Bounds.
   Extends `BilinearCut.lean` and `LossyBilinear.lean` from 1D scalar sums to `Fin d → Int`
   attention/contraction cuts, including a zero-Mathlib integer Cauchy-Schwarz proof
   and the exact `(K / s + 1)^d ≤ 2^bits` multi-probe communication volume lower bound.
   Standalone Lean 4.36.0 with zero Mathlib, zero `sorry`, and standard axioms only. -/
import BilinearCut
import HardwareGraphWitness

namespace VectorBilinearCut
open BilinearCut HardwareGraphWitness

def sumFinInt : (d : Nat) → (Fin d → Int) → Int
  | 0, _     => 0
  | n + 1, f => sumFinInt n (fun i => f i.castSucc) + f (Fin.last n)

def dot (d : Nat) (x q : Fin d → Int) : Int :=
  sumFinInt d (fun i => x i * q i)

def l1Norm (d : Nat) (q : Fin d → Int) : Nat :=
  sumFinNat d (fun i => Int.natAbs (q i))

def normSq (d : Nat) (x : Fin d → Int) : Int :=
  dot d x x

private theorem sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ (-x) * (-x) := Int.mul_nonneg (by omega) (by omega)
    grind

theorem normSq_nonneg (d : Nat) (x : Fin d → Int) : 0 ≤ normSq d x := by
  induction d with
  | zero => simp [normSq, dot, sumFinInt]
  | succ n ih =>
    have hprev := ih (fun i => x i.castSucc)
    have hsq : 0 ≤ x (Fin.last n) * x (Fin.last n) := sq_nonneg (x (Fin.last n))
    change 0 ≤ normSq n (fun i => x i.castSucc) + x (Fin.last n) * x (Fin.last n)
    omega

/-- Exact Integer Cauchy-Schwarz Inequality in pure Lean 4 (zero Mathlib). -/
theorem cauchy_schwarz_sq (d : Nat) (u v : Fin d → Int) :
    dot d u v * dot d u v ≤ normSq d u * normSq d v := by
  induction d with
  | zero => simp [dot, normSq, sumFinInt]
  | succ n ih =>
    let u' : Fin n → Int := fun i => u i.castSucc
    let v' : Fin n → Int := fun i => v i.castSucc
    let a := u (Fin.last n)
    let b := v (Fin.last n)
    have hih : dot n u' v' * dot n u' v' ≤ normSq n u' * normSq n v' := ih u' v'
    have hSu : 0 ≤ normSq n u' := normSq_nonneg n u'
    have hSv : 0 ≤ normSq n v' := normSq_nonneg n v'
    have ha2 : 0 ≤ a * a := sq_nonneg a
    change (dot n u' v' + a * b) * (dot n u' v' + a * b) ≤
           (normSq n u' + a * a) * (normSq n v' + b * b)
    by_cases hz : normSq n u' = 0
    · rw [hz] at hih ⊢
      have huv0 : dot n u' v' = 0 := by
        have hnn : 0 ≤ dot n u' v' * dot n u' v' := sq_nonneg (dot n u' v')
        have hzero : dot n u' v' * dot n u' v' = 0 := by omega
        rcases Int.mul_eq_zero.mp hzero with h | h <;> exact h
      rw [huv0]
      have hterm : 0 ≤ a * a * normSq n v' := Int.mul_nonneg ha2 hSv
      grind
    · have hpos : 0 < normSq n u' := by omega
      have hcross : 0 ≤ (normSq n u' * b - dot n u' v' * a) * (normSq n u' * b - dot n u' v' * a) :=
        sq_nonneg _
      have hscale : 0 ≤ (normSq n u' + a * a) * (normSq n u' * normSq n v' - dot n u' v' * dot n u' v') :=
        Int.mul_nonneg (by omega) (by omega)
      have hid :
          normSq n u' * ((normSq n u' + a * a) * (normSq n v' + b * b) -
                         (dot n u' v' + a * b) * (dot n u' v' + a * b)) =
          (normSq n u' + a * a) * (normSq n u' * normSq n v' - dot n u' v' * dot n u' v') +
          (normSq n u' * b - dot n u' v' * a) * (normSq n u' * b - dot n u' v' * a) := by
        grind
      have hprod : 0 ≤ normSq n u' * ((normSq n u' + a * a) * (normSq n v' + b * b) -
                                      (dot n u' v' + a * b) * (dot n u' v' + a * b)) := by
        omega
      by_cases hok : (dot n u' v' + a * b) * (dot n u' v' + a * b) ≤
                     (normSq n u' + a * a) * (normSq n v' + b * b)
      · exact hok
      · have hneg : (normSq n u' + a * a) * (normSq n v' + b * b) -
                    (dot n u' v' + a * b) * (dot n u' v' + a * b) < 0 := by omega
        have hbad : normSq n u' * ((normSq n u' + a * a) * (normSq n v' + b * b) -
                                   (dot n u' v' + a * b) * (dot n u' v' + a * b)) < 0 :=
          Int.mul_neg_of_pos_of_neg hpos hneg
        omega

private theorem dot_sub_left (d : Nat) (x y q : Fin d → Int) :
    dot d x q - dot d y q = dot d (fun i => x i - y i) q := by
  induction d with
  | zero => simp [dot, sumFinInt]
  | succ n ih =>
    simp only [dot, sumFinInt]
    have h := ih (fun i => x i.castSucc) (fun i => y i.castSucc) (fun i => q i.castSucc)
    simp only [dot] at h
    grind

private theorem natAbs_sumFinInt_le (d : Nat) (f : Fin d → Int) :
    Int.natAbs (sumFinInt d f) ≤ sumFinNat d (fun i => Int.natAbs (f i)) := by
  induction d with
  | zero => simp [sumFinInt, sumFinNat]
  | succ n ih =>
    simp only [sumFinInt, sumFinNat]
    have h := Int.natAbs_add_le (sumFinInt n (fun i => f i.castSucc)) (f (Fin.last n))
    have hi := ih (fun i => f i.castSucc)
    omega

/-- Upper Bound 1 (L∞/L1 Quantization): coordinate error ≤ δ and query L1 ≤ Q₁. -/
theorem kv_dot_err_linf_l1 (d δ Q₁ : Nat) (x xHat q : Fin d → Int)
    (hQuant : ∀ i, Int.natAbs (x i - xHat i) ≤ δ)
    (hProbe : l1Norm d q ≤ Q₁) :
    Int.natAbs (dot d x q - dot d xHat q) ≤ δ * Q₁ := by
  rw [dot_sub_left]
  unfold dot
  dsimp only
  have h1 := natAbs_sumFinInt_le d (fun i => (x i - xHat i) * q i)
  have h2 : sumFinNat d (fun i => Int.natAbs ((x i - xHat i) * q i)) ≤
            sumFinNat d (fun i => δ * Int.natAbs (q i)) := by
    apply sumFinNat_mono d
    intro i
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul_right _ (hQuant i)
  have h3 : ∀ (n : Nat) (g : Fin n → Nat), sumFinNat n (fun i => δ * g i) = δ * sumFinNat n g := by
    intro n g; induction n with
    | zero => simp [sumFinNat]
    | succ k ih =>
      simp only [sumFinNat, ih (fun i => g i.castSucc)]
      rw [Nat.mul_add]
  have h4 := h3 d (fun i => Int.natAbs (q i))
  have h5 : δ * l1Norm d q ≤ δ * Q₁ := Nat.mul_le_mul_left δ hProbe
  unfold l1Norm at h5
  omega

/-- Upper Bound 2 (L2 Spectral / Low-Rank Residual): residual energy ‖x - x̂‖₂² ≤ E₂ and ‖q‖₂² ≤ Q₂. -/
theorem kv_dot_err_l2_spectral (d : Nat) (E₂ Q₂ : Int) (x xHat q : Fin d → Int)
    (hRes   : normSq d (fun i => x i - xHat i) ≤ E₂)
    (hProbe : normSq d q ≤ Q₂) (hE : 0 ≤ E₂) :
    (dot d x q - dot d xHat q) * (dot d x q - dot d xHat q) ≤ E₂ * Q₂ := by
  rw [dot_sub_left]
  have hcs := cauchy_schwarz_sq d (fun i => x i - xHat i) q
  have hqnn : 0 ≤ normSq d q := normSq_nonneg d q
  have hstep1 : normSq d (fun i => x i - xHat i) * normSq d q ≤ E₂ * normSq d q :=
    Int.mul_le_mul_of_nonneg_right hRes hqnn
  have hstep2 : E₂ * normSq d q ≤ E₂ * Q₂ :=
    Int.mul_le_mul_of_nonneg_left hProbe hE
  exact Int.le_trans hcs (Int.le_trans hstep1 hstep2)

/-- Multi-Probe Packing Cut: extends `BilinearCut.packing_cut` to arbitrary vector probes `α`. -/
theorem multi_probe_packing_cut {α : Type} {n bits e : Nat}
    (enc : Nat → Nat) (recv : Nat → α → Int) (truth : Nat → α → Int)
    (width : ∀ i < n, enc i < 2^bits)
    (accurate : ∀ i < n, ∀ q : α, Int.natAbs (truth i q - recv (enc i) q) ≤ e)
    (separated : ∀ i < n, ∀ j < n, i ≠ j → ∃ q : α, 2 * e < Int.natAbs (truth i q - truth j q)) :
    n ≤ 2^bits := by
  apply distinct_codes_bound enc _ width
  intro i hi j hj he
  by_cases h : i = j
  · exact h
  · obtain ⟨q, hsep⟩ := separated i hi j hj h
    have ha := accurate i hi q
    have hb := accurate j hj q
    rw [he] at ha
    have htri : Int.natAbs (truth i q - truth j q) ≤
        Int.natAbs (truth i q - recv (enc j) q) + Int.natAbs (truth j q - recv (enc j) q) := by
      have hdecomp : truth i q - truth j q =
          (truth i q - recv (enc j) q) + -(truth j q - recv (enc j) q) := by omega
      rw [hdecomp]
      have hadd := Int.natAbs_add_le (truth i q - recv (enc j) q) (-(truth j q - recv (enc j) q))
      rw [Int.natAbs_neg] at hadd
      exact hadd
    omega

private theorem radix_distinct (d base : Nat) (_hb : 0 < base) :
    ∀ i j : Nat, i < base ^ d → j < base ^ d → i ≠ j →
      ∃ k : Fin d, (i / base ^ k.val) % base ≠ (j / base ^ k.val) % base := by
  induction d with
  | zero =>
    intro i j hi hj hne
    simp at hi hj; omega
  | succ n ih =>
    intro i j hi hj hne
    by_cases hmod : i % base ≠ j % base
    · exact ⟨⟨0, Nat.zero_lt_succ n⟩, by simpa using hmod⟩
    · have hmeq : i % base = j % base := by omega
      have hdivne : i / base ≠ j / base := by
        intro hdeq
        have h1 := Nat.div_add_mod i base
        have h2 := Nat.div_add_mod j base
        rw [hdeq, hmeq] at h1
        omega
      have hi' : i / base < base ^ n := by
        rw [Nat.pow_succ, Nat.mul_comm] at hi
        exact Nat.div_lt_of_lt_mul hi
      have hj' : j / base < base ^ n := by
        rw [Nat.pow_succ, Nat.mul_comm] at hj
        exact Nat.div_lt_of_lt_mul hj
      obtain ⟨k, hk⟩ := ih (i / base) (j / base) hi' hj' hdivne
      refine ⟨⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩, ?_⟩
      simpa [Nat.div_div_eq_div_mul, Nat.pow_succ, Nat.mul_comm] using hk

private theorem sumFinInt_single (d : Nat) (k : Fin d) (f : Fin d → Int)
    (hzero : ∀ i, i ≠ k → f i = 0) :
    sumFinInt d f = f k := by
  induction d with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    simp only [sumFinInt]
    by_cases hk : k = Fin.last n
    · subst hk
      have hleft : sumFinInt n (fun i => f i.castSucc) = 0 := by
        have hz : ∀ (m : Nat) (g : Fin m → Int), (∀ i, g i = 0) → sumFinInt m g = 0 := by
          intro m g hg; induction m with
          | zero => rfl
          | succ r ihr => simp [sumFinInt, ihr (fun i => g i.castSucc) (fun i => hg i.castSucc), hg (Fin.last r)]
        exact hz n _ (fun i => hzero i.castSucc (fun h => Nat.ne_of_lt i.isLt (congrArg Fin.val h)))
      rw [hleft, Int.zero_add]
    · have hlt : k.val < n := by
        have hklt := k.isLt
        have hne : k.val ≠ n := fun hv => hk (Fin.ext hv)
        omega
      let k' : Fin n := ⟨k.val, hlt⟩
      have hcast : k'.castSucc = k := Fin.ext rfl
      have hlast : f (Fin.last n) = 0 := hzero (Fin.last n) (Ne.symm hk)
      have hrec := ih k' (fun i => f i.castSucc) (fun i hi => hzero i.castSucc (fun h => hi (Fin.ext (by
        have := congrArg Fin.val h; exact this))))
      rw [hlast, Int.add_zero, hrec, hcast]

private theorem sumFinNat_single (d : Nat) (k : Fin d) (f : Fin d → Nat)
    (hzero : ∀ i, i ≠ k → f i = 0) :
    sumFinNat d f = f k := by
  induction d with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    simp only [sumFinNat]
    by_cases hk : k = Fin.last n
    · subst hk
      have hleft : sumFinNat n (fun i => f i.castSucc) = 0 := by
        have hz : ∀ (m : Nat) (g : Fin m → Nat), (∀ i, g i = 0) → sumFinNat m g = 0 := by
          intro m g hg; induction m with
          | zero => rfl
          | succ r ihr => simp [sumFinNat, ihr (fun i => g i.castSucc) (fun i => hg i.castSucc), hg (Fin.last r)]
        exact hz n _ (fun i => hzero i.castSucc (fun h => Nat.ne_of_lt i.isLt (congrArg Fin.val h)))
      rw [hleft, Nat.zero_add]
    · have hlt : k.val < n := by
        have hklt := k.isLt
        have hne : k.val ≠ n := fun hv => hk (Fin.ext hv)
        omega
      let k' : Fin n := ⟨k.val, hlt⟩
      have hcast : k'.castSucc = k := Fin.ext rfl
      have hlast : f (Fin.last n) = 0 := hzero (Fin.last n) (Ne.symm hk)
      have hrec := ih k' (fun i => f i.castSucc) (fun i hi => hzero i.castSucc (fun h => hi (Fin.ext (by
        have := congrArg Fin.val h; exact this))))
      rw [hlast, Nat.add_zero, hrec, hcast]

/-- Exact d-Dimensional KV-Dot Communication Volume Lower Bound:
    For keys `x ∈ [0, K]^d` and query probes `‖q‖₁ ≤ Q`, any deterministic one-way protocol
    achieving worst-case inner-product error `≤ e` requires at least `(K / s + 1)^d ≤ 2^bits`
    whenever `2 * e < s * Q`. -/
theorem kv_dot_volume_lower_bound {d K Q s e bits : Nat}
    (hs : 0 < s) (hSep : 2 * e < s * Q)
    (enc : (Fin d → Int) → Nat)
    (recv : Nat → (Fin d → Int) → Int)
    (width : ∀ x, (∀ k, 0 ≤ x k ∧ x k ≤ (K : Int)) → enc x < 2^bits)
    (accurate : ∀ x q, (∀ k, 0 ≤ x k ∧ x k ≤ (K : Int)) → l1Norm d q ≤ Q →
      Int.natAbs (dot d x q - recv (enc x) q) ≤ e) :
    (K / s + 1) ^ d ≤ 2 ^ bits := by
  have _ := hs
  let base := K / s + 1
  have hbase : 0 < base := Nat.succ_pos _
  let gridVec : Nat → Fin d → Int := fun idx k =>
    (((idx / base ^ k.val) % base) * s : Nat)
  have hgridRange : ∀ idx k, 0 ≤ gridVec idx k ∧ gridVec idx k ≤ (K : Int) := by
    intro idx k
    have hmod : (idx / base ^ k.val) % base < base := Nat.mod_lt _ hbase
    have hle : (idx / base ^ k.val) % base ≤ K / s := by omega
    have hmul : ((idx / base ^ k.val) % base) * s ≤ (K / s) * s := Nat.mul_le_mul_right s hle
    have hks : (K / s) * s ≤ K := Nat.div_mul_le_self K s
    have hnat : ((idx / base ^ k.val) % base) * s ≤ K := Nat.le_trans hmul hks
    exact ⟨Int.natCast_nonneg _, Int.ofNat_le.mpr hnat⟩
  let probeOf : Fin d → Fin d → Int := fun k m => if m = k then (Q : Int) else 0
  have hprobeL1 : ∀ k : Fin d, l1Norm d (probeOf k) ≤ Q := by
    intro k
    unfold l1Norm
    rw [sumFinNat_single d k (fun i => Int.natAbs (probeOf k i)) (fun i hi => by simp [probeOf, hi])]
    simp [probeOf]
  have hdotProbe : ∀ idx (k : Fin d), dot d (gridVec idx) (probeOf k) = gridVec idx k * (Q : Int) := by
    intro idx k
    unfold dot
    rw [sumFinInt_single d k (fun i => gridVec idx i * probeOf k i) (fun i hi => by simp [probeOf, hi])]
    simp [probeOf]
  apply multi_probe_packing_cut (α := Fin d) (n := base ^ d) (bits := bits) (e := e)
    (fun idx => enc (gridVec idx))
    (fun code k => recv code (probeOf k))
    (fun idx k => dot d (gridVec idx) (probeOf k))
  · intro idx _
    exact width (gridVec idx) (hgridRange idx)
  · intro idx _ k
    exact accurate (gridVec idx) (probeOf k) (hgridRange idx) (hprobeL1 k)
  · intro i hi j hj hne
    obtain ⟨k, hk⟩ := radix_distinct d base hbase i j hi hj hne
    refine ⟨k, ?_⟩
    rw [hdotProbe i k, hdotProbe j k]
    dsimp [gridVec]
    let di := (i / base ^ k.val) % base
    let dj := (j / base ^ k.val) % base
    change 2 * e < Int.natAbs (((di * s : Nat) : Int) * (Q : Int) - ((dj * s : Nat) : Int) * (Q : Int))
    rw [← Int.natCast_mul, ← Int.natCast_mul]
    by_cases hle : di ≤ dj
    · have hge : s * Q ≤ (dj - di) * (s * Q) := by
        have := Nat.mul_le_mul_right (s * Q) (show 1 ≤ dj - di by omega)
        simpa using this
      have hnat : di * s * Q + (dj - di) * (s * Q) = dj * s * Q := by
        have hd : di + (dj - di) = dj := Nat.add_sub_of_le hle
        rw [← Nat.mul_assoc, ← Nat.add_mul, ← Nat.add_mul, hd]
      have heq : ((di * s * Q : Nat) : Int) - ((dj * s * Q : Nat) : Int) =
                 -(((dj - di) * (s * Q) : Nat) : Int) := by
        have hcast : ((di * s * Q : Nat) : Int) + (((dj - di) * (s * Q) : Nat) : Int) =
                     ((dj * s * Q : Nat) : Int) := by
          rw [← Int.natCast_add, hnat]
        omega
      rw [heq, Int.natAbs_neg, Int.natAbs_natCast]
      omega
    · have hge : s * Q ≤ (di - dj) * (s * Q) := by
        have := Nat.mul_le_mul_right (s * Q) (show 1 ≤ di - dj by omega)
        simpa using this
      have hnat : dj * s * Q + (di - dj) * (s * Q) = di * s * Q := by
        have hd : dj + (di - dj) = di := Nat.add_sub_of_le (by omega)
        rw [← Nat.mul_assoc, ← Nat.add_mul, ← Nat.add_mul, hd]
      have heq : ((di * s * Q : Nat) : Int) - ((dj * s * Q : Nat) : Int) =
                 (((di - dj) * (s * Q) : Nat) : Int) := by
        have hcast : ((dj * s * Q : Nat) : Int) + (((di - dj) * (s * Q) : Nat) : Int) =
                     ((di * s * Q : Nat) : Int) := by
          rw [← Int.natCast_add, hnat]
        omega
      rw [heq, Int.natAbs_natCast]
      omega

end VectorBilinearCut
