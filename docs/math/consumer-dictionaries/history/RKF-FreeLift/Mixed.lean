import Std

namespace RKF.FreeLift

theorem three_bits (a b c : Bool) (h : a ≠ b) (k : b ≠ c) : a = c := by
  cases a <;> cases b <;> cases c <;> simp_all

theorem star_obstruction (a b c b' c' : Bool)
    (hb : b = b') (hc : c = c')
    (hab : a ≠ b') (hac : a ≠ c') (hbc : b ≠ c') : False := by
  subst b'
  subst c'
  exact hac (three_bits a b c hab hbc)

variable {I S : Type}

-- A zero stack of (A + D_ij)v reveals v(s) if two orientations disagree.
theorem recover (A : (S → Bool) → S → Bool) (v : S → Bool)
    (d : I → I → S → Bool) (j : I) (s : S)
    (h : ∀ i, i ≠ j → (A v s ^^ (d i j s && v s)) = false)
    (seen : ∃ a b, a ≠ j ∧ b ≠ j ∧ d a j s ≠ d b j s) : v s = false := by
  obtain ⟨a, b, ha, hb, hn⟩ := seen
  have eq : ∀ x y z w : Bool, (x ^^ (y && w)) = false →
      (x ^^ (z && w)) = false → y ≠ z → w = false := by decide
  exact eq _ _ _ _ (h a ha) (h b hb) hn

def visible (I₀ : List I) (d : I → I → S → Bool) (j : I) (s : S) : Prop :=
  ∃ a ∈ I₀, ∃ b ∈ I₀, a ≠ j ∧ b ≠ j ∧ d a j s ≠ d b j s

theorem miss_three (L : List I) (d : I → I → S → Bool)
    (orient : ∀ i j s, i ≠ j → d i j s ≠ d j i s)
    (s : S) (a b c : I) (ha : a ∈ L) (hb : b ∈ L) (hc : c ∈ L)
    (ab : a ≠ b) (bc : b ≠ c) (ca : c ≠ a)
    (ma : ¬ visible L d a s) (mb : ¬ visible L d b s)
    (mc : ¬ visible L d c s) : False := by
  have ea : d b a s = d c a s := by
    exact Classical.byContradiction fun h => ma ⟨b,hb,c,hc,Ne.symm ab,ca,h⟩
  have eb : d a b s = d c b s := by
    exact Classical.byContradiction fun h => mb ⟨a,ha,c,hc,ab,Ne.symm bc,h⟩
  have ec : d a c s = d b c s := by
    exact Classical.byContradiction fun h => mc ⟨a,ha,b,hb,Ne.symm ca,bc,h⟩
  have h₁ := orient a b s ab
  have h₂ := orient b c s bc
  have h₃ := orient c a s ca
  rw [← eb, ← ec] at h₂
  rw [← ea] at h₃
  exact h₂ (three_bits _ _ _ (Ne.symm h₃) (Ne.symm h₁))

theorem at_most_two (L : List I) (nd : L.Nodup) (d : I → I → S → Bool)
    (orient : ∀ i j s, i ≠ j → d i j s ≠ d j i s)
    (s : S) (bad : I → Bool) (hm : ∀ j, bad j = true → ¬ visible L d j s) :
    (L.filter bad).length ≤ 2 := by
  have hn := nd.filter bad
  have hm' : ∀ j ∈ L.filter bad, j ∈ L ∧ ¬ visible L d j s := by
    intro j h
    obtain ⟨hj, hmj⟩ := List.mem_filter.mp h
    exact ⟨hj, hm j hmj⟩
  generalize L.filter bad = D at hn hm' ⊢
  revert hn hm'
  match D with
  | [] | [_] | [_, _] => simp
  | a :: b :: c :: t =>
    intro hn hm'
    have ha := hm' a (by simp)
    have hb := hm' b (by simp)
    have hc := hm' c (by simp)
    change (a :: b :: c :: t).Nodup at hn
    simp only [List.nodup_cons, List.mem_cons, not_or] at hn
    exact False.elim (miss_three L d orient s a b c ha.1 hb.1 hc.1
       hn.1.1 hn.2.1.1 (Ne.symm hn.1.2.1) ha.2 hb.2 hc.2)

end RKF.FreeLift

#print axioms RKF.FreeLift.star_obstruction
#print axioms RKF.FreeLift.recover
#print axioms RKF.FreeLift.miss_three
#print axioms RKF.FreeLift.at_most_two
