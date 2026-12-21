import Subsets

/-!
An arithmetic consequence of the finite two-marker bound in stronger.md.
The finite inequality is an explicit hypothesis.  For k ≥ 11 the eventual
inequalities below mean that s k / binom k 9 is eventually at least
p / (2*p+1) for each positive p.  These thresholds increase to 1/2.
-/
namespace RKFLimit

private theorem half_cancel {T L E M s p : Nat} (ht : 0 < T)
    (h : T*M ≤ L*M + (2*T+E)*s) (hl : 2*(2*p+1)*L ≤ T)
    (he : 2*p*E ≤ T) : M*p ≤ (2*p+1)*s := by
  have a : (4*p+1)*T*M ≤ 2*(2*p+1)*(2*T+E)*s := by
    apply Nat.le_of_add_le_add_left (a := T*M)
    calc
      T*M + (4*p+1)*T*M = 2*(2*p+1)*(T*M) := by
        rw [show 2*(2*p+1) = 1+(4*p+1) by omega,
          Nat.add_mul 1 (4*p+1) (T*M), Nat.one_mul, Nat.mul_assoc (4*p+1) T M]
      _ ≤ 2*(2*p+1)*(L*M + (2*T+E)*s) := Nat.mul_le_mul_left _ h
      _ = 2*(2*p+1)*L*M + 2*(2*p+1)*(2*T+E)*s := by
        rw [Nat.mul_add, ← Nat.mul_assoc, ← Nat.mul_assoc _ (2*T+E)]
      _ ≤ _ := Nat.add_le_add_right (Nat.mul_le_mul_right M hl) _
  have b : 2*p*(2*T+E) ≤ (4*p+1)*T := by
    rw [Nat.mul_add, Nat.add_mul (4*p) 1 T, Nat.one_mul]
    have e : 2*p*(2*T) = 4*p*T := by
      rw [show 4 = 2*2 by decide]
      ac_rfl
    rw [e]
    exact Nat.add_le_add_left he _
  apply Nat.le_of_mul_le_mul_left _ (Nat.mul_pos (show 0 < 4*p+1 by omega) ht)
  calc
    (4*p+1)*T*(M*p) = (4*p+1)*T*M*p := by ac_rfl
    _ ≤ 2*(2*p+1)*(2*T+E)*s*p := Nat.mul_le_mul_right _ a
    _ = 2*p*(2*T+E)*((2*p+1)*s) := by ac_rfl
    _ ≤ _ := Nat.mul_le_mul_right _ b

/-- Sufficient sizes for both error terms, with arbitrary M. -/
theorem half_explicit {k m C M s p : Nat}
    (hm : 28*(2*p+1) ≤ m+1) (hk : 72*m*(2*p+1) ≤ k)
    (he : 40*p*C*m*m ≤ k-m) (hkm : m < k)
    (h : (m+1)*k*(k-m)*M ≤ (18*m*(m+1)+7*k)*(k-m)*M +
      (m+1)*k*(2*(k-m)+20*C*m*m)*s) :
    M*p ≤ (2*p+1)*s := by
  have ha : 4*(2*p+1)*(18*m*(m+1)) ≤ (m+1)*k := by
    calc
      _ = (m+1)*(72*m*(2*p+1)) := by
        rw [show 72 = 4*18 by decide]
        ac_rfl
      _ ≤ _ := Nat.mul_le_mul_left _ hk
  have hb : 4*(2*p+1)*(7*k) ≤ (m+1)*k := by
    calc
      _ = 28*(2*p+1)*k := by
        rw [show 28 = 4*7 by decide]
        ac_rfl
      _ ≤ _ := Nat.mul_le_mul_right _ hm
  have hl : 2*(2*p+1)*(18*m*(m+1)+7*k) ≤ (m+1)*k := by
    have hh := Nat.add_le_add ha hb
    rw [← Nat.mul_add, show 4 = 2*2 by decide,
        Nat.mul_assoc 2 2, Nat.mul_assoc 2] at hh
    omega
  have ht : 0 < (m+1)*k*(k-m) :=
    Nat.mul_pos (Nat.mul_pos (by omega) (by omega)) (Nat.sub_pos_of_lt hkm)
  have herr : 2*p*((m+1)*k*(20*C*m*m)) ≤ (m+1)*k*(k-m) := by
    calc
      _ = (m+1)*k*(40*p*C*m*m) := by
        rw [show 40 = 2*20 by decide]
        ac_rfl
      _ ≤ _ := Nat.mul_le_mul_left _ he
  have loss : 2*(2*p+1)*((18*m*(m+1)+7*k)*(k-m)) ≤ (m+1)*k*(k-m) := by
    rw [← Nat.mul_assoc]
    exact Nat.mul_le_mul_right _ hl
  rw [Nat.mul_add ((m+1)*k) (2*(k-m)), Nat.mul_left_comm _ 2 (k-m)] at h
  exact half_cancel ht h loss herr

def halfCutoff (C p : Nat) : Nat :=
  let m := 28*(2*p+1)
  11 + 2*m + 72*m*(2*p+1) + 40*p*C*m*m

/-- The natural-number formulation of liminf s(k)/binom(k,9) ≥ 1/2. -/
theorem half_limit (C : Nat) (s : Nat → Nat)
    (h : ∀ k m : Nat, 11 ≤ k → 1 ≤ m → 2*m+9 ≤ k →
      (m+1)*k*(k-m)*binom k 9 ≤ (18*m*(m+1)+7*k)*(k-m)*binom k 9 +
        (m+1)*k*(2*(k-m)+20*C*m*m)*s k)
    (p : Nat) (hp : 0 < p) :
    ∃ K : Nat, ∀ k : Nat, K ≤ k → binom k 9 * p ≤ (2*p+1)*s k := by
  let m := 28*(2*p+1)
  refine ⟨halfCutoff C p, ?_⟩
  intro k hk
  change 11 + 2*m + 72*m*(2*p+1) + 40*p*C*m*m ≤ k at hk
  exact half_explicit (m:=m) (C:=C) (k:=k) (by omega) (by omega) (by omega) (by omega)
    (h k m (by omega) (by omega) (by omega))

#print axioms half_explicit
#print axioms half_limit
end RKFLimit
