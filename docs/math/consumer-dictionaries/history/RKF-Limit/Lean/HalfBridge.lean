import PolyRank
import MarkerClean
import HalfLoss

namespace RKFLimit.Marker
open LocalBlocks (Residue)
open Average
variable {α Row V β : Type} [DecidableEq V]

def cross (a b : List V) := a.flatMap fun i => b.map fun j => (i,j)

omit [DecidableEq V] in
theorem mem_cross {a b : List V} {i j : V} :
    (i,j) ∈ cross a b ↔ i ∈ a ∧ j ∈ b := by
  simp [cross]

theorem idx_eq {a : List V} {x y : V} (hx : x ∈ a) (hy : y ∈ a)
    (he : a.idxOf x = a.idxOf y) : x = y := by
  have h := List.getElem_idxOf (List.idxOf_lt_length_iff.mpr hx)
  rw [← h]
  have g := List.getElem_idxOf (List.idxOf_lt_length_iff.mpr hy)
  have u := congrArg (fun n => a[n]?) he
  change a[a.idxOf x]? = a[a.idxOf y]? at u
  rw [List.getElem?_eq_getElem (List.idxOf_lt_length_iff.mpr hx),
    List.getElem?_eq_getElem (List.idxOf_lt_length_iff.mpr hy), g] at u
  exact Option.some.inj u

theorem distinct_weights (a b : List V) (ha : a.Nodup) (hb : b.Nodup) :
    ((cross a b).map fun e => a.idxOf e.1 * b.length + b.idxOf e.2).Nodup := by
  unfold List.Nodup cross
  apply List.pairwise_map.mpr
  apply List.pairwise_flatMap.mpr
  constructor
  · intro i _
    apply List.pairwise_map.mpr
    apply List.Pairwise.imp_of_mem _ hb
    intro j l hj hl hjl h
    exact hjl (idx_eq hj hl (Nat.add_left_cancel h))
  · apply List.Pairwise.imp_of_mem _ ha
    intro i j hi hj hij x hx y hy
    rcases List.mem_map.mp hx with ⟨u,hu,rfl⟩
    rcases List.mem_map.mp hy with ⟨v,hv,rfl⟩
    change a.idxOf i * b.length + b.idxOf u ≠ a.idxOf j * b.length + b.idxOf v
    have ub := List.idxOf_lt_length_iff.mpr hu
    have vb := List.idxOf_lt_length_iff.mpr hv
    have pos : 0 < b.length := by omega
    intro h
    have w := congrArg (fun n => n / b.length) h
    rw [Nat.add_comm _ (b.idxOf u), Nat.add_comm _ (b.idxOf v),
      Nat.mul_comm (a.idxOf i), Nat.mul_comm (a.idxOf j),
      Nat.add_mul_div_left _ _ pos, Nat.add_mul_div_left _ _ pos,
      Nat.div_eq_of_lt ub, Nat.div_eq_of_lt vb] at w
    exact hij (idx_eq hi hj (Nat.add_left_cancel w))

variable [DecidableEq α] [DecidableEq Row]
variable {K : Family α Row V} {r : Nat} (d : Lift K r)

/-- Distinct exponent sums read every active row in one specialization.
The forms are fixed before introducing the free parameter. -/
theorem Lift.read_all (A B : List V) (ha : A.Nodup) (hb : B.Nodup)
    (rows : List β) (hr : rows.Nodup) (x y : β → Form α)
    (bits : ∀ i ∈ rows, ∀ a ∈ A, ∀ b ∈ B, ∃ z, Residue (d.coeff (x i) (y i) a b) z)
    (hit : ∀ i ∈ rows, ∃ a ∈ A, ∃ b ∈ B, Residue (d.coeff (x i) (y i) a b) 1)
    (off : ∀ i ∈ rows, ∀ j ∈ rows, i ≠ j → ∀ a ∈ A, ∀ b ∈ B,
      Residue (d.coeff (x i) (y j) a b) 0) :
    rows.length ≤ 2*(r-K.enum.length) := by
  let wt : V × V → Nat := fun e => A.idxOf e.1 * B.length + B.idxOf e.2
  let c : β → β → V × V → Rat := fun i j e => d.coeff (x i) (y j) e.1 e.2
  let T := fun t i j => Poly.weighted (cross A B) wt (c i j) t
  apply Poly.diag_rank rows hr T
  · exact fun t => d.flatCost (cross A B) A B rfl
      (fun a => A.idxOf a * B.length) (fun b => B.idxOf b) t x y
  · intro i hi
    have H : ∀ e ∈ cross A B, Residue (c i i e) 0 ∨ Residue (c i i e) 1 := by
      rintro ⟨a,b⟩ he
      obtain ⟨l,g⟩ := mem_cross.mp he
      obtain ⟨z,hz⟩ := bits i hi a l b g
      by_cases h : z % 2 = 0
      · exact Or.inl (hz.change (by omega))
      · exact Or.inr (hz.change (by omega))
    obtain ⟨a,l,b,g,h⟩ := hit i hi
    obtain ⟨e,_,o⟩ := Poly.weighted_hit (cross A B) wt (c i i)
      (distinct_weights A B ha hb) H ⟨(a,b),mem_cross.mpr ⟨l,g⟩,h⟩
    exact ⟨wt e,o⟩
  · intro i hi j hj ne
    apply Poly.weighted_even (cross A B) wt (c i j)
    rintro ⟨a,b⟩ he
    obtain ⟨l,g⟩ := mem_cross.mp he
    exact off i hi j hj ne a l b g


/-- A checkable trial. The expansion can depend on the edge, but both
contracted forms have to agree on every edge. No rank assumption. -/
structure Frame (D : V → α → Int) (A B : List V) (β : Type) where
  ha : A.Nodup
  hb : B.Nodup
  apart : ∀ a ∈ A, ∀ b ∈ B, a ≠ b
  keep : List β
  hd : keep.Nodup
  x : β → Form α
  y : β → Form α
  label : V → V → β → Row
  inj : ∀ a ∈ A, ∀ b ∈ B, ∀ i ∈ keep, ∀ j ∈ keep,
    label a b i = label a b j → i=j
  cell : ∀ a ∈ A, ∀ b ∈ B, ∀ i ∈ keep, ∀ j ∈ keep,
    CleanCell K d.G D a b (x i) (y j) (label a b i) (label a b j)
  active : ∀ i ∈ keep, ∃ a ∈ A, ∃ b ∈ B,
    D a (K.erase a (label a b i)) % 2 = D b (K.erase b (label a b i)) % 2

variable {d} {D : V → α → Int} {A B : List V}
theorem Frame.rank (z : Frame d D A B β) : z.keep.length ≤ 2*(r-K.enum.length) := by
  classical
  have entry (i) (hi : i ∈ z.keep) (j) (hj : j ∈ z.keep)
      (a) (ha : a ∈ A) (b) (hb : b ∈ B) :=
    d.cleanEntry D (z.apart a ha b hb) (x := z.x) (y := z.y) (z.label a b) i j
      (z.inj a ha b hb i hi j hj) (z.cell a ha b hb i hi j hj)
  apply d.read_all A B z.ha z.hb z.keep z.hd z.x z.y
  · intro i hi a ha b hb
    exact ⟨_,entry i hi i hi a ha b hb⟩
  · intro i hi
    obtain ⟨a,ha,b,hb,e⟩ := z.active i hi
    have h := entry i hi i hi a ha b hb
    rw [ite_eq_left rfl] at h
    exact ⟨a,ha,b,hb,h.change (by omega)⟩
  · intro i hi j hj ne a ha b hb
    simpa only [ite_eq_right ne] using entry i hi j hj a ha b hb

abbrev standard (k : Nat) := domain (List.finRange k) (List.nodup_finRange k)

theorem standard_size (k : Nat) : (standard k).enum.length = Powers.base k := by
  have h : (standard k).enum.length = Powers.base (List.finRange k).length :=
    (enumSets_length true (List.finRange k) 10).trans (sameLayers _ _)
  simpa using h


variable {k m C : Nat}
open Concrete

/-- Finite combinatorial and kernel witnesses. The same extracted lift is
used on all trials. Side losses are certified by pivot hits, not postulated
expectation inequalities. -/
structure Sampling (m C : Nat) (z : Lift (standard k) r) where
  D : Fin k → Small (List.finRange k) → Int
  Trial : Type
  trials : List Trial
  positive : 0 < trials.length
  A : Trial → List (Fin k)
  B : Trial → List (Fin k)
  sizeA : ∀ t ∈ trials, (A t).length = m
  sizeB : ∀ t ∈ trials, (B t).length = m
  hit : Trial → List (Fin k) → Bool
  x : Trial → Nat
  y : Trial → Nat
  left : SideLoss k m C (r-Powers.base k) trials x
  right : SideLoss k m C (r-Powers.base k) trials y
  frames : ∀ t ∈ trials, ∃ f : Frame z D (A t) (B t) (List (Fin k)),
    hitRows (List.finRange k) (A t ++ B t) (hit t) ≤ f.keep.length + (x t + y t)
  batches : CrossBatches m
    (trials.map fun t => missedRows (List.finRange k) (A t ++ B t) (hit t)).sum
    (trials.length * binom k 9)

def Sampling.markers {z : Lift (standard k) r} (q : Sampling m C z) :
    Markers k m C (r-Powers.base k) where
  vs := List.finRange k
  hd := List.nodup_finRange k
  size := by simp
  Trial := q.Trial
  trials := q.trials
  positive := q.positive
  marks := fun t => q.A t ++ q.B t
  limited := by
    intro t ht
    rw [List.length_append,q.sizeA t ht,q.sizeB t ht]; omega
  hit := q.hit
  x := q.x
  y := q.y
  left := q.left
  right := q.right
  rank := by
    intro t ht
    obtain ⟨f,h⟩ := q.frames t ht
    have g := f.rank
    rw [standard_size] at g
    omega
  batches := q.batches

/-- Conditional on constructing the finite kernel and sampling witnesses.
No rank bound on the trials is assumed. -/
theorem half_with_kernels (C : Nat) (w : Nat → Nat)
    (l : ∀ k, List (IntegerTerm (Bits k)))
    (legal : ∀ k x y z, ((2:Int)^(32+w k)) ∣
      (integerTensor (l k) x y z - 2^(w k) * xorTarget x y z))
    (samples : ∀ k m, 11 ≤ k → 1 ≤ m → 2*m+9 ≤ k →
      ∀ z : Lift (standard k) (l k).length, Nonempty (Sampling m C z))
    (p : Nat) (hp : 0 < p) :
    ∃ N, ∀ k : Nat, N ≤ k →
      binom k 9 * p ≤ (2*p+1)*((l k).length-Powers.base k) := by
  apply half_of_markers C (fun k => (l k).length-Powers.base k) _ p hp
  intro k m hk hm hkm
  obtain ⟨z⟩ := from_integer (w k) (l k) (legal k)
  obtain ⟨q⟩ := samples k m hk hm hkm z
  exact ⟨q.markers⟩

#print axioms Lift.read_all
#print axioms Frame.rank
#print axioms half_with_kernels
end RKFLimit.Marker
