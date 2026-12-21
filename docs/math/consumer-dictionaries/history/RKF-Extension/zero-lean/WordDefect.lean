import MaskedLift
import Main

/-!
# Defect in the actual lift supplied by a word algorithm

The empty-slice minors stay nonsingular after arbitrary integral multiples
of 2^32 are added. The common block is always measured over ℚ in the
particular normalized decomposition, without reducing its entries.
-/
namespace RKFLimit.ZeroBlock
open Restrict
open LocalBlocks (lam Local Residue)
variable {α V : Type} {vs : List V}

private theorem scaled_residue {w : Nat} (hw : w ≤ 10) (e f : Int) :
    Residue ((((-8 : Int)^(10-w) : Int) : Rat) / 2^30 *
      (((e * (-8)^w : Int) : Rat) + lam * (f : Rat))) e := by
  let a := (-8 : Int)^(10-w)
  have hp : a * (-8)^w = 2^30 := by
    unfold a
    rw [← Int.pow_add, Nat.sub_add_cancel hw]
    decide
  have hc : (a : Rat) * (((-8 : Int)^w : Int) : Rat) = 2^30 := by
    rw [← Rat.intCast_mul,hp,Rat.intCast_pow,Rat.intCast_ofNat]
  have hd : (1 / (2:Rat)^30) * 2^30 = 1 := Rat.div_mul_cancel (by grind)
  refine ⟨2 * (a : Rat) * (f : Rat),?_,?_⟩
  · exact ((show Local 2 by simpa using Local.intCast 2).mul (.intCast a)).mul (.intCast f)
  · rw [Rat.intCast_mul]
    unfold lam
    simp only [Rat.div_def] at *
    grind

/-- A principal minor of an arbitrarily perturbed empty slice. -/
theorem perturbed_minor [DecidableEq α] {n : Nat} (L : List α) (hd : L.Nodup)
    (p : α → Bool) (w : α → Nat) (hw : ∀ i, w i ≤ 10) (M : Mat α α)
    (h : ∀ i j, ∃ f : Int, M i j = ((if i=j then (-8)^(w i) else 0 : Int) : Rat)
      + lam * (f : Rat))
    (hc : Cost n (fun i j : Selected p => M i.val j.val)) : L.countP p ≤ n := by
  let u := fun i : Selected p => (((-8 : Int)^(10 - w i.val) : Int) : Rat) / 2^30
  rw [← selected_length]
  apply parityRank _ (selected_unique hd p) (hc.select id id u (fun _ => 1))
  intro i _ j _
  obtain ⟨f,hf⟩ := h i.val j.val
  simp only [id_eq,Rat.mul_one,hf]
  have he : (if i.val=j.val then (-8)^(w i.val) else 0 : Int) =
      (if i=j then 1 else 0 : Int) * (-8)^(w i.val) := by
    by_cases e : i=j
    · simp [e]
    · have hne : i.val ≠ j.val := fun h' => e (Subtype.ext h')
      simp [e,hne]
  rw [he]
  exact scaled_residue (hw i.val) _ f

#print axioms perturbed_minor

section
variable [DecidableEq V]

/-- The exact tensor on the Boolean ball after the three changes of basis. -/
def projected (vs : List V) (l : List (Term (List V) (List V) (List V)))
    (x y z : Ball vs 10) : Rat :=
  triple vs x.val y.val z.val (tensor l)

private theorem empty_left (hd : vs.Nodup) (i j : Ball vs 10) :
    bitEntry vs [] i.val j.val = (domain vs hd).D i j := by
  apply Eq.trans _ (empty_entry vs hd i j)
  unfold bitEntry
  apply congrArg List.prod
  apply List.map_congr_left
  intro a _
  simp only [List.not_mem_nil,decide_false]
  cases decide (a ∈ i.val) <;> cases decide (a ∈ j.val) <;> rfl

/-- The masks can depend arbitrarily on the subset, and the errors need
not satisfy any support, symmetry or rank restrictions. -/
theorem lift_defect {t : Nat} (hd : vs.Nodup)
    (l : List (Term (List V) (List V) (List V))) (E : List V → List V → List V → Int)
    (h : ∀ i j k, tensor l i j k = (raw vs i j k : Rat) + lam * (E i j k : Rat))
    (H Z : Ball vs 10 → Bool)
    (b : Cost t (maskedBlock (projected vs l) H Z)) :
    (enumSets true vs 10).countP H + (enumSets true vs 10).countP Z ≤ l.length + t := by
  let a := fun i : Selected H => axis vs i.val.val
  let z := fun i : Selected Z => axis vs i.val.val
  let e := axis vs []
  obtain ⟨u,v,huv,hu,hv⟩ := split_forms (t:=t) l a a e e z z b
  let L := enumSets true vs 10
  let w := fun i : Ball vs 10 => i.val.length
  have hw : ∀ i, w i ≤ 10 := fun i => i.property.2
  have hl := enumSets_unique true hd 10
  have hu' : L.countP H ≤ u := by
    apply perturbed_minor L hl H w hw (fun i j => projected vs l i j (empty vs 10)) _ hu
    intro i j
    obtain ⟨f,hf⟩ := triple_lift vs hd i.val j.val [] l E h
    rw [empty_entry vs hd i j] at hf
    exact ⟨f,hf⟩
  have hv' : L.countP Z ≤ v := by
    apply perturbed_minor L hl Z w hw (fun i j => projected vs l (empty vs 10) i j) _ hv
    intro i j
    obtain ⟨f,hf⟩ := triple_lift vs hd [] i.val j.val l E h
    rw [empty_left hd i j] at hf
    exact ⟨f,hf⟩
  exact Nat.le_trans (Nat.add_le_add hu' hv') huv

#print axioms lift_defect
end

variable {k : Nat}

abbrev bitsBall (k : Nat) := Ball (List.finRange k) 10

/-- Normalize the actual integer products and pull back along bit masks. -/
def normalized (d : Nat) (l : List (IntegerTerm (Bits k))) :=
  (l.map pull).map (IntegerTerm.scaleOutput (1 / (2:Rat)^d))

def wordLift (d : Nat) (l : List (IntegerTerm (Bits k))) :=
  projected (List.finRange k) (normalized d l)

private theorem normalized_eq (d : Nat) (l : List (IntegerTerm (Bits k)))
    (h : ∀ x y z, ((2:Int)^(32+d)) ∣ (integerTensor l x y z - 2^d * xorTarget x y z)) :
    ∃ E : List (Fin k) → List (Fin k) → List (Fin k) → Int, ∀ i j a,
      tensor (normalized d l) i j a =
        (raw (List.finRange k) i j a : Rat) + lam * (E i j a : Rat) := by
  let T := raw (List.finRange k)
  let E := fun i j a => (integerTensor (l.map pull) i j a - 2^d * T i j a) / 2^(32+d)
  refine ⟨E,?_⟩
  intro i j a
  have hd : ((2:Int)^(32+d)) ∣ (integerTensor (l.map pull) i j a - 2^d * T i j a) := by
    unfold T
    rw [pull_eq,raw_eq]
    exact h _ _ _
  have e : (2:Int)^(32+d) * E i j a =
      integerTensor (l.map pull) i j a - 2^d * T i j a := Int.mul_ediv_cancel' hd
  rw [Int.pow_add] at e
  have he := congrArg (fun b : Int => (b : Rat)) e
  simp only [Rat.intCast_sub, Rat.intCast_mul, Rat.intCast_pow, Rat.intCast_ofNat] at he
  have hp : 0 < (2:Rat)^d := Rat.pow_pos (by grind)
  have hc : 1 / (2:Rat)^d * 2^d = 1 := Rat.div_mul_cancel (by grind)
  unfold normalized lam
  rw [scale_tensor]
  unfold T at he
  grind

/-- From the original coefficientwise congruences to the rational block
defect inequality, for one common shift of arbitrary size. -/
theorem word_defect {t : Nat} (d : Nat) (l : List (IntegerTerm (Bits k)))
    (h : ∀ x y z, ((2:Int)^(32+d)) ∣ (integerTensor l x y z - 2^d * xorTarget x y z))
    (H Z : bitsBall k → Bool) (b : Cost t (maskedBlock (wordLift d l) H Z)) :
    (enumSets true (List.finRange k) 10).countP H +
      (enumSets true (List.finRange k) 10).countP Z ≤ l.length + t := by
  obtain ⟨E,he⟩ := normalized_eq d l h
  have hb := lift_defect (t:=t) (List.nodup_finRange k) (normalized d l) E he H Z b
  simpa only [normalized,List.length_map] using hb

/-- In particular a legal word algorithm with few products forces a large
rational rank on the top-two-layer versus top-six-layer unfolding. -/
theorem word_layers {t : Nat} (d : Nat) (l : List (IntegerTerm (Bits k)))
    (h : ∀ x y z, ((2:Int)^(32+d)) ∣ (integerTensor l x y z - 2^d * xorTarget x y z))
    (b : Cost t (maskedBlock (wordLift d l) (above 8) (above 4))) :
    2 * ways true k 10 - ways true k 8 - ways true k 4 ≤ l.length + t := by
  have hb := word_defect d l h (above 8) (above 4) b
  have hc := count_above (List.nodup_finRange k) (show 8 ≤ 10 by decide)
  have he := count_above (List.nodup_finRange k) (show 4 ≤ 10 by decide)
  rw [List.length_finRange] at hc he
  omega

#print axioms word_defect
#print axioms word_layers

private theorem local_weight (x y z : Bool) :
    (2:Int)^(2*(if x then 1 else 0)+(if y then 1 else 0)+(if z then 1 else 0) : Nat)
      ∣ localBit x y z := by
  cases x <;> cases y <;> cases z <;> decide

section
variable [DecidableEq V]

private def wt (vs s : List V) := vs.countP fun a => decide (a ∈ s)

private theorem wt_eq (hd : vs.Nodup) (s : Ball vs 10) : wt vs s.val = s.val.length := by
  unfold wt
  rw [List.countP_eq_length_filter,Concrete.filter_unique s.property.1 hd _ (by intros; simp)]

private theorem bit_weight (vs x y z : List V) :
    (2:Int)^(2 * wt vs x + wt vs y + wt vs z) ∣ bitEntry vs x y z := by
  induction vs with
  | nil => exact Int.dvd_refl 1
  | cons a vs ih =>
    have h := Int.mul_dvd_mul
      (local_weight (decide (a ∈ x)) (decide (a ∈ y)) (decide (a ∈ z))) ih
    rw [← Int.pow_add] at h
    apply Int.dvd_trans _ h
    refine ⟨1,?_⟩
    rw [Int.mul_one]
    congr 1
    simp only [wt,List.countP_cons]
    omega

/-- A sufficient support test for vanishing modulo 2^32. -/
theorem high_dvd (hd : vs.Nodup) (x y z : Ball vs 10)
    (hs : 32 ≤ 2 * x.val.length + y.val.length + z.val.length) :
    (2:Int)^32 ∣ bitEntry vs x.val y.val z.val := by
  have h := bit_weight vs x.val y.val z.val
  rw [wt_eq hd x,wt_eq hd y,wt_eq hd z] at h
  apply Int.dvd_trans _ h
  obtain ⟨a,ha⟩ := Nat.exists_eq_add_of_le hs
  rw [ha, Int.pow_add]
  exact Int.dvd_mul_of_dvd_left (Int.dvd_refl _)
end

#print axioms high_dvd

private theorem scale_cost {A B : Type} {n : Nat} {M : Mat A B} (c : Rat) (h : Cost n M) :
    Cost n (fun i j => c * M i j) := by
  induction h with
  | nil => simpa using (@Cost.nil A B)
  | more u v _ ih =>
    apply Cost.eqOf (Cost.more (fun i => c * u i) v ih)
    funext i j
    grind

/-- Divide the actual block by the modulus. No representatives are chosen. -/
def quotient (d : Nat) (l : List (IntegerTerm (Bits k))) (H Z : bitsBall k → Bool) :
    Mat (Selected H × Selected H) (Selected Z) :=
  fun ij a => maskedBlock (wordLift d l) H Z ij a / lam

theorem quotient_integral (d : Nat) (l : List (IntegerTerm (Bits k)))
    (h : ∀ x y z, ((2:Int)^(32+d)) ∣ (integerTensor l x y z - 2^d * xorTarget x y z))
    (H Z : bitsBall k → Bool)
    (hs : ∀ x y z : bitsBall k, H x → H y → Z z →
      32 ≤ 2*x.val.length + y.val.length + z.val.length)
    (ij : Selected H × Selected H) (a : Selected Z) :
    ∃ f : Int, quotient d l H Z ij a = (f : Rat) := by
  obtain ⟨E,he⟩ := normalized_eq d l h
  let x := ij.1.val
  let y := ij.2.val
  let z := a.val
  have hw := hs x y z ij.1.property ij.2.property a.property
  have hd := List.nodup_finRange k
  obtain ⟨u,hu⟩ := high_dvd hd x y z hw
  obtain ⟨v,hv⟩ := triple_lift _ hd x.val y.val z.val (normalized d l) E he
  rw [hu,Rat.intCast_mul,Rat.intCast_pow,Rat.intCast_ofNat] at hv
  refine ⟨u+v,?_⟩
  change triple _ x.val y.val z.val (tensor (normalized d l)) / lam = _
  rw [hv,Rat.intCast_add]
  have hl : lam ≠ 0 := by unfold lam; grind
  have hc : 1 / lam * lam = 1 := Rat.div_mul_cancel hl
  change (lam * (u : Rat) + lam * (v : Rat)) / lam = _
  simp only [Rat.div_def] at *
  grind

/-- For layers 9–10 against layers 5–10, every entry of the normalized
block is an integer. Its *rational* rank must cover the deficit. -/
theorem word_quotient (d : Nat) (l : List (IntegerTerm (Bits k)))
    (h : ∀ x y z, ((2:Int)^(32+d)) ∣ (integerTensor l x y z - 2^d * xorTarget x y z)) :
    (∀ ij a, ∃ f : Int, quotient d l (above 8) (above 4) ij a = (f : Rat)) ∧
    (∀ t, Cost t (quotient d l (above 8) (above 4)) →
      2 * ways true k 10 - ways true k 8 - ways true k 4 ≤ l.length + t) := by
  constructor
  · apply quotient_integral d l h
    intro i j a hi hj ha
    simp only [above,decide_eq_true_eq] at hi hj ha
    omega
  · intro t ht
    apply word_layers d l h
    apply Cost.eqOf (scale_cost lam ht)
    funext ij a
    unfold quotient
    rw [Rat.mul_comm,Rat.div_mul_cancel (by unfold lam; grind)]

#print axioms quotient_integral
#print axioms word_quotient

end RKFLimit.ZeroBlock
