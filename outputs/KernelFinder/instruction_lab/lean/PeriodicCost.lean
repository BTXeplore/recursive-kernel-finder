import Init
import Init.Data.Nat.Lcm

/- Two fixed plans charge one entry of a periodic integer table per iteration.
   The setup cost is charged once, including at horizon zero. -/
namespace PeriodicCost

structure Plan where
  period : Nat
  positive : 0 < period
  increments : Fin period → Int
  setup : Int

def step (P : Plan) (n : Nat) : Int :=
  P.increments ⟨n % P.period, Nat.mod_lt n P.positive⟩

def prefixCost (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => prefixCost f n + f n

def cost (P : Plan) (n : Nat) : Int := P.setup + prefixCost (step P) n

def gap (A B : Plan) (n : Nat) : Int := cost A n - cost B n

def period (A B : Plan) : Nat := Nat.lcm A.period B.period

def drift (A B : Plan) : Int :=
  prefixCost (step A) (period A B) - prefixCost (step B) (period A B)

theorem periodic_step (P : Plan) {L : Nat} (common : P.period ∣ L) (n : Nat) :
    step P (L+n) = step P n := by
  obtain ⟨k, rfl⟩ := common
  unfold step
  congr 1
  apply Fin.ext
  exact (Nat.add_comm (P.period*k) n ▸ Nat.add_mul_mod_self_left n P.period k)

theorem prefix_phase (f : Nat → Int) (L : Nat) (h : ∀ n, f (L+n) = f n) (r : Nat) :
    prefixCost f (L+r) = prefixCost f L + prefixCost f r := by
  induction r with
  | zero => simp [prefixCost]
  | succ r ih =>
    rw [Nat.add_succ, prefixCost, ih, h, prefixCost]
    omega

theorem prefix_blocks (f : Nat → Int) (L : Nat) (h : ∀ n, f (L+n) = f n) (q r : Nat) :
    prefixCost f (q*L+r) = (q : Int) * prefixCost f L + prefixCost f r := by
  induction q with
  | zero => simp
  | succ q ih =>
    rw [Nat.succ_mul, Nat.add_right_comm, Nat.add_comm (q*L+r) L, prefix_phase f L h, ih]
    simp [Int.add_mul]
    omega

theorem gap_affine (A B : Plan) (q r : Nat) :
    gap A B (q * period A B + r) = gap A B r + (q : Int) * drift A B := by
  unfold gap cost drift
  rw [prefix_blocks (step A) (period A B) (periodic_step A (Nat.dvd_lcm_left A.period B.period)) q r,
      prefix_blocks (step B) (period A B) (periodic_step B (Nat.dvd_lcm_right A.period B.period)) q r,
      Int.mul_sub]
  omega

/-- A sharper link to the Skolem setting than periodicity of the zero set alone:
    the sequence satisfies a constant-coefficient LRS killed by (E-1)(E^L-1). -/
theorem gap_block (A B : Plan) (n : Nat) :
    gap A B (n+period A B) = gap A B n + drift A B := by
  simpa [Nat.add_comm] using gap_affine A B 1 n

theorem gap_lrs (A B : Plan) (n : Nat) :
    gap A B (n+period A B+1) - gap A B (n+period A B) =
    gap A B (n+1) - gap A B n := by
  rw [Nat.add_right_comm n (period A B) 1, gap_block, gap_block]
  omega

/-- The multiplier is a natural number even though the drift, target and setup can be signed. -/
def hitCriterion (base slope target : Int) : Prop :=
  (slope = 0 ∧ base = target) ∨
  ((0 < slope ∧ base ≤ target) ∨ (slope < 0 ∧ target ≤ base)) ∧ slope ∣ target-base

instance (base slope target : Int) : Decidable (hitCriterion base slope target) := by
  unfold hitCriterion
  infer_instance

theorem affine_hit (b d u : Int) :
    (∃ q : Nat, b + (q : Int)*d = u) ↔ hitCriterion b d u := by
  constructor
  · rintro ⟨q,h⟩
    by_cases z : d = 0
    · subst d
      simp at h
      exact Or.inl ⟨rfl,h⟩
    · right
      refine ⟨?_, (q : Int), ?_⟩
      · by_cases hpos : 0 < d
        · have prod := Int.mul_nonneg (Int.natCast_nonneg q) (Int.le_of_lt hpos)
          exact Or.inl ⟨hpos,by omega⟩
        · have hn : d < 0 := by omega
          have prod := Int.mul_nonpos_of_nonneg_of_nonpos (Int.natCast_nonneg q) (Int.le_of_lt hn)
          exact Or.inr ⟨hn,by omega⟩
      · rw [Int.mul_comm d]
        omega
  · intro h
    rcases h with ⟨rfl,rfl⟩ | ⟨orient,k,hk⟩
    · exact ⟨0,by simp⟩
    · have nonneg : 0 ≤ k := by
        apply Int.le_of_not_gt
        intro neg
        rcases orient with ⟨pos,le⟩ | ⟨negd,le⟩
        · have := Int.mul_neg_of_pos_of_neg pos neg
          omega
        · have := Int.mul_pos_of_neg_of_neg negd neg
          omega
      refine ⟨k.toNat, ?_⟩
      rw [Int.toNat_of_nonneg nonneg, Int.mul_comm k d]
      omega

theorem phase_unique {b d u : Int} (hd : d ≠ 0) {p q : Nat}
    (hp : b+(p:Int)*d = u) (hq : b+(q:Int)*d = u) : p = q := by
  have h := Int.eq_of_mul_eq_mul_right hd (show (p:Int)*d=(q:Int)*d by omega)
  omega

theorem hit_quotient {b d u : Int} (hd : d ≠ 0) {q : Nat}
    (hit : b + (q:Int)*d = u) : (q:Int) = (u-b)/d := by
  have delta : u-b = d*(q:Int) := by rw [Int.mul_comm d]; omega
  rw [delta, Int.mul_ediv_cancel_left _ hd]

theorem flat_phase (A B : Plan) {r : Nat} (hd : drift A B = 0) (q : Nat) :
    gap A B (q*period A B+r) = gap A B r := by simp [gap_affine, hd]

theorem hits_iff (A B : Plan) (u : Int) :
    (∃ n : Nat, gap A B n = u) ↔
      ∃ r : Fin (period A B), hitCriterion (gap A B r.val) (drift A B) u := by
  constructor
  · rintro ⟨n, hn⟩
    have hp : 0 < period A B := Nat.lcm_pos A.positive B.positive
    let r : Fin (period A B) := ⟨n % period A B, Nat.mod_lt n hp⟩
    refine ⟨r,(affine_hit ..).mp ⟨n / period A B,?_⟩⟩
    rw [← gap_affine]
    change gap A B (n / period A B * period A B + n % period A B) = u
    rw [Nat.div_add_mod']
    exact hn
  · rintro ⟨r,hr⟩
    obtain ⟨q,hq⟩ := (affine_hit ..).mpr hr
    exact ⟨q*period A B+r.val, (gap_affine ..).trans hq⟩

def hits (A B : Plan) (target : Int) : Bool :=
  decide (∃ r : Fin (period A B), hitCriterion (gap A B r.val) (drift A B) target)

theorem hits_spec (A B : Plan) (u : Int) :
    hits A B u = true ↔ ∃ n : Nat, gap A B n = u := by
  rw [hits_iff]
  simp [hits]

#print axioms gap_affine
#print axioms affine_hit
#print axioms phase_unique
#print axioms hits_spec
#print axioms gap_lrs
#print axioms hit_quotient
#print axioms flat_phase

end PeriodicCost
