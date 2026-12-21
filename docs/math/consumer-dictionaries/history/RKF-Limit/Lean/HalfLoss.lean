import HalfAverage

/-! Loss on a fixed space of pivot coordinates, averaged over markers.
No independence between markers, or between the two sides, is assumed. -/
namespace RKFLimit.Average

variable {T V W : Type}

private theorem count_union (xs : List T) (f g : T → Bool) :
    (xs.countP fun x => f x || g x) ≤ xs.countP f + xs.countP g := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.countP_cons]
    cases f x <;> cases g x <;> simp <;> omega

/-- For one pivot coordinate, union bound over all points it contains. -/
theorem coordinate_hits (trials : List T) (selected : T → V → Bool)
    (coord : List V) (D m : Nat)
    (freq : ∀ i ∈ coord, D * (trials.countP fun t => selected t i) ≤ m*trials.length) :
    D * (trials.countP fun t => coord.any (selected t)) ≤
      coord.length * (m*trials.length) := by
  induction coord with
  | nil => simp
  | cons i l ih =>
    have a := freq i (by simp)
    have b := ih (fun j hj => freq j (by simp [hj]))
    have c := Nat.mul_le_mul_left D (count_union trials (fun t => selected t i)
      (fun t => l.any (selected t)))
    rw [Nat.mul_add] at c
    simp only [List.any_cons,List.length_cons,Nat.succ_mul l.length]
    exact Nat.le_trans c (by rw [Nat.add_comm]; exact Nat.add_le_add b a)

private theorem count_sum (xs : List T) (p : T → Bool) :
    (xs.map fun x => if p x then 1 else 0).sum = xs.countP p := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.map_cons,List.sum_cons,List.countP_cons,ih,Nat.add_comm]

private theorem sum_add (xs : List T) (f g : T → Nat) :
    (xs.map (fun x => f x + g x)).sum = (xs.map f).sum + (xs.map g).sum := by
  induction xs with
  | nil => rfl
  | cons a xs ih => simp only [List.map_cons,List.sum_cons,ih]; omega

private theorem sum_le (xs : List T) (f g : T → Nat) (h : ∀ t ∈ xs, f t ≤ g t) :
    (xs.map f).sum ≤ (xs.map g).sum := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons a xs ih =>
    rw [List.map_cons,List.sum_cons,List.map_cons,List.sum_cons]
    exact Nat.add_le_add (h a (by simp)) (ih (fun x hx => h x (by simp [hx])))

private theorem perm_sum {xs ys : List Nat} (e : xs.Perm ys) : xs.sum = ys.sum := by
  induction e with
  | nil => rfl
  | cons _ _ ih => simp only [List.sum_cons,ih]
  | swap a b l => simp only [List.sum_cons]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

/-- A binary vector supported on the hit coordinates is distinguished by
the hit pivots alone. This proves the codimension bound by counting vectors. -/
theorem pivot_injection (pivots : List (List V)) (selected : V → Bool)
    (vectors : List W) (value : W → List V → Bool) (loss : Nat)
    (unique : vectors.Nodup) (many : 2^loss ≤ vectors.length)
    (separate : ∀ u ∈ vectors, ∀ v ∈ vectors,
       (∀ p ∈ pivots, value u p = value v p) → u = v)
    (supp : ∀ u ∈ vectors, ∀ p ∈ pivots, p.any selected = false → value u p = false) :
    loss ≤ pivots.countP (fun p => p.any selected) := by
  let coords := pivots.filter fun p => p.any selected
  have size : vectors.length ≤ 2^coords.length := by
    apply coded_size vectors (fun w => coords.map (value w)) coords.length unique
      (fun _ => List.length_map _)
    intro u hu v hv eq
    apply separate u hu v hv
    intro p hp
    cases hit : p.any selected with
    | false => rw [supp u hu p hp hit,supp v hv p hp hit]
    | true => exact List.map_inj_left.mp eq p (List.mem_filter.mpr ⟨hp,hit⟩)
  rw [List.countP_eq_length_filter]
  change loss ≤ coords.length
  apply Nat.le_of_not_lt
  intro bad
  exact Nat.not_lt_of_ge (Nat.le_trans many size) (Nat.pow_lt_pow_right (by decide) bad)

/-- All coordinates in this list are fixed before the random trial is drawn. -/
theorem pivot_hits (trials : List T) (selected : T → V → Bool)
    (pivots : List (List V)) (D m : Nat)
    (ten : ∀ p ∈ pivots, p.length ≤ 10)
    (freq : ∀ p ∈ pivots, ∀ i ∈ p,
      D * (trials.countP fun t => selected t i) ≤ m*trials.length) :
    D * (trials.map fun t => pivots.countP (fun p => p.any (selected t))).sum ≤
      pivots.length * (10*(m*trials.length)) := by
  induction pivots with
  | nil =>
    have hz : (trials.map fun _ => (0 : Nat)).sum = 0 := by
      clear freq
      induction trials <;> simp_all
    simp [hz]
  | cons p ps ih =>
    have hp := ten p (by simp)
    have a := Nat.le_trans (coordinate_hits trials selected p D m (freq p (by simp)))
      (Nat.mul_le_mul_right (m*trials.length) hp)
    have b := ih (fun q hq => ten q (by simp [hq])) (fun q hq => freq q (by simp [hq]))
    simp only [List.countP_cons,List.length_cons]
    rw [sum_add, count_sum, Nat.mul_add, Nat.succ_mul ps.length]
    exact Nat.add_le_add b a

theorem block_loss (k m C s : Nat) (trials : List T) (selected : T → V → Bool)
    (pivots : List (List V)) (loss : T → Nat)
    (rank : pivots.length ≤ m*C*s) (ten : ∀ p ∈ pivots, p.length ≤ 10)
    (freq : ∀ p ∈ pivots, ∀ i ∈ p,
      (k-m) * (trials.countP fun t => selected t i) ≤ m*trials.length)
    (project : ∀ t ∈ trials, loss t ≤ pivots.countP (fun p => p.any (selected t))) :
    (k-m)*(trials.map loss).sum ≤ 10*C*m*m*(trials.length*s) := by
  calc
    _ ≤ (k-m)*(trials.map fun t => pivots.countP (fun p => p.any (selected t))).sum :=
      Nat.mul_le_mul_left _ (sum_le trials _ _ project)
    _ ≤ pivots.length*(10*(m*trials.length)) := pivot_hits trials selected pivots _ _ ten freq
    _ ≤ m*C*s*(10*(m*trials.length)) := Nat.mul_le_mul_right _ rank
    _ = _ := by ac_rfl

/-- The block index fixes the other group of markers. A block has one
common pivot list. The witnesses encode at least 2^loss vectors in the
intersection with the subspace supported on the coordinates hit in a trial. -/
structure SideLoss (k m C s : Nat) (trials : List T) (loss : T → Nat) where
  Block : Type
  Vertex : Type
  Vector : Type
  blocks : List Block
  group : Block → List T
  partition : trials.Perm (blocks.flatMap group)
  selected : T → Vertex → Bool
  pivots : Block → List (List Vertex)
  ten : ∀ b ∈ blocks, ∀ p ∈ pivots b, p.length ≤ 10
  rank : ∀ b ∈ blocks, (pivots b).length ≤ m*C*s
  freq : ∀ b ∈ blocks, ∀ p ∈ pivots b, ∀ i ∈ p,
    (k-m) * ((group b).countP fun t => selected t i) ≤ m*(group b).length
  vectors : Block → T → List Vector
  value : Block → Vector → List Vertex → Bool
  unique : ∀ b ∈ blocks, ∀ t ∈ group b, (vectors b t).Nodup
  many : ∀ b ∈ blocks, ∀ t ∈ group b, 2^(loss t) ≤ (vectors b t).length
  separate : ∀ b ∈ blocks, ∀ t ∈ group b, ∀ u ∈ vectors b t, ∀ v ∈ vectors b t,
    (∀ p ∈ pivots b, value b u p = value b v p) → u = v
  supp : ∀ b ∈ blocks, ∀ t ∈ group b, ∀ u ∈ vectors b t, ∀ p ∈ pivots b,
    p.any (selected t) = false → value b u p = false

theorem SideLoss.bound {k m C s : Nat} {trials : List T} {loss : T → Nat}
    (e : SideLoss k m C s trials loss) :
    (k-m)*(trials.map loss).sum ≤ 10*C*m*m*(trials.length*s) := by
  have block (b : e.Block) (hb : b ∈ e.blocks) :
      (k-m)*((e.group b).map loss).sum ≤ 10*C*m*m*((e.group b).length*s) := by
    apply block_loss k m C s _ e.selected (e.pivots b) _ (e.rank b hb)
      (e.ten b hb) (e.freq b hb)
    intro t ht
    exact pivot_injection (e.pivots b) (e.selected t) (e.vectors b t) (e.value b)
      (loss t) (e.unique b hb t ht) (e.many b hb t ht)
      (e.separate b hb t ht) (e.supp b hb t ht)
  have allBlocks (bs : List e.Block) (sub : bs ⊆ e.blocks) :
      (k-m)*((bs.flatMap e.group).map loss).sum ≤ 10*C*m*m*((bs.flatMap e.group).length*s) := by
    induction bs with
    | nil => simp
    | cons b bs ih =>
      have a := block b (sub (by simp))
      have h := ih (fun {x} hx => sub (by simp [hx]))
      rw [List.flatMap_cons,List.map_append,List.sum_append,List.length_append,
        Nat.mul_add,Nat.add_mul,Nat.mul_add (10*C*m*m)]
      exact Nat.add_le_add a h
  rw [perm_sum (e.partition.map loss), e.partition.length_eq]
  exact allBlocks _ (by simp)

/-- The two partitions can be different. Only their full trial list is shared. -/
theorem shared_loss {k m C s : Nat} {trials : List T} {f g : T → Nat}
    (a : SideLoss k m C s trials f) (b : SideLoss k m C s trials g) :
    (k-m)*(trials.map fun t => f t + g t).sum ≤ 20*C*m*m*(trials.length*s) := by
  rw [sum_add,Nat.mul_add]
  have h := Nat.add_le_add a.bound b.bound
  refine Nat.le_trans h (Nat.le_of_eq ?_)
  rw [← Nat.two_mul,show 20 = 2*10 by decide]
  ac_rfl

/-! Single-coordinate frequency for the actual subset enumerator. -/

private theorem pointed_count (n d : Nat) :
    (d+1) * binom (n+1) (d+1) = (n+1) * binom n d := by
  induction n generalizing d with
  | zero => cases d <;> simp [binom,ways]
  | succ n ih =>
    cases d with
    | zero =>
      have h := ih 0
      simp only [binom,ways,Nat.mul_one] at h ⊢
      omega
    | succ d =>
      have a := ih (d+1)
      have b := ih d
      have e : binom (n+1) (d+1) = binom n (d+1) + binom n d := by
        unfold binom; rw [ways]
      change (d+1+1)*(binom (n+1) (d+1+1) + binom (n+1) (d+1)) =
        (n+1+1)*binom (n+1) (d+1)
      rw [Nat.mul_add,a,Nat.succ_mul (d+1),b,Nat.succ_mul (n+1),e,Nat.mul_add]
      omega

private theorem count_member [DecidableEq V] (vs : List V) (hd : vs.Nodup)
    (i : V) (hi : i ∈ vs) (d : Nat) :
    ((sets false vs (d+1)).countP fun s => decide (i ∈ s)) = binom (vs.length-1) d := by
  induction vs generalizing d with
  | nil => simp at hi
  | cons a l ih =>
    obtain ⟨ha,hn⟩ := List.nodup_cons.mp hd
    rw [sets,List.countP_append,List.length_cons,Nat.add_sub_cancel]
    by_cases h : i = a
    · subst a
      have h₀ : ((sets false l (d+1)).countP fun s => decide (i ∈ s)) = 0 := by
        apply List.countP_eq_zero.mpr
        intro s hs e
        exact ha (((sets_mem false l _ s).mp hs).1.subset (of_decide_eq_true e))
      rw [h₀, Nat.zero_add, List.countP_map, List.countP_eq_length.mpr (by simp),sets_length]
    · have hil := (List.mem_cons.mp hi).resolve_left h
      rw [ih hn hil d,List.countP_map]
      have e : (fun s : List V => decide (i ∈ s)) ∘ (a :: ·) =
          (fun s : List V => decide (i ∈ s)) := by
        funext s
        simp [h]
      rw [e]
      cases d with
      | zero => simp [sets,binom,ways]
      | succ d =>
        rw [ih hn hil d]
        have ht := List.length_pos_of_mem hil
        have hh : l.length = (l.length-1)+1 := by omega
        conv => rhs; rw [hh]
        unfold binom
        rw [ways]

theorem subset_frequency [DecidableEq V] (vs : List V) (hd : vs.Nodup) (i : V) (m : Nat) :
    vs.length * ((sets false vs m).countP fun r => decide (i ∈ r)) ≤
      m * (sets false vs m).length := by
  by_cases hi : i ∈ vs
  · cases m with
    | zero => simp [sets]
    | succ d =>
      rw [count_member vs hd i hi d,sets_length]
      have h := pointed_count (vs.length-1) d
      have ht := List.length_pos_of_mem hi
      rw [show vs.length-1+1 = vs.length by omega] at h
      exact Nat.le_of_eq h.symm
  · have h₀ : ((sets false vs m).countP fun s => decide (i ∈ s)) = 0 := by
      apply List.countP_eq_zero.mpr
      intro s hs e
      exact hi (((sets_mem false vs _ s).mp hs).1.subset (of_decide_eq_true e))
    rw [h₀,Nat.mul_zero]
    exact Nat.zero_le _

/-- A group containing each m-subset once in arbitrary order satisfies
the frequency premise of SideLoss. Points outside the pool have zero count. -/
theorem group_frequency [DecidableEq V] (ts : List T) (marks : T → List V)
    (pool : List V) (hd : pool.Nodup) (m : Nat)
    (uniform : (ts.map marks).Perm (sets false pool m)) (i : V) :
    pool.length * (ts.countP fun t => decide (i ∈ marks t)) ≤ m * ts.length := by
  have h := subset_frequency pool hd i m
  rw [← uniform.countP_eq (fun r => decide (i ∈ r)), ← uniform.length_eq,
    List.length_map, List.countP_map] at h
  exact h

def collision [DecidableEq V] (vs marks : List V) : Nat :=
  (sets false vs 9).countP fun r => marks.any fun i => decide (i ∈ r)

theorem one_collision [DecidableEq V] (vs marks : List V) (hd : vs.Nodup)
    (m : Nat) (hm : marks.length ≤ 2*m) :
    vs.length * collision vs marks ≤ 18*m*binom vs.length 9 := by
  have h := coordinate_hits (sets false vs 9)
    (fun r i => decide (i ∈ r)) marks vs.length 9 (fun i _ => subset_frequency vs hd i 9)
  rw [sets_length] at h
  refine Nat.le_trans h (Nat.le_trans (Nat.mul_le_mul_right _ hm) (Nat.le_of_eq ?_))
  change 2*m*(9*binom vs.length 9) = _
  rw [show 18 = 2*9 by decide]
  ac_rfl

theorem collision_total [DecidableEq V] (vs : List V) (hd : vs.Nodup) (m : Nat)
    (trials : List T) (marks : T → List V) (size : ∀ t ∈ trials, (marks t).length ≤ 2*m) :
    vs.length * (trials.map fun t => collision vs (marks t)).sum ≤
      18*m*(trials.length*binom vs.length 9) := by
  induction trials with
  | nil => simp
  | cons t ts ih =>
    have a := one_collision vs (marks t) hd m (size t (by simp))
    have b := ih (fun u hu => size u (by simp [hu]))
    rw [List.map_cons,List.sum_cons,Nat.mul_add,List.length_cons,
      Nat.succ_mul ts.length,Nat.mul_add (18*m),Nat.add_comm (18*m*_)]
    exact Nat.add_le_add a b

/-! The actual nine-subsets are partitioned by contact with the two marker
lists and, when disjoint, by the indicator of a hit. -/
def hitRows [DecidableEq V] (vs marks : List V) (hit : List V → Bool) : Nat :=
  (sets false vs 9).countP fun r =>
    !(marks.any fun i => decide (i ∈ r)) && hit r

def missedRows [DecidableEq V] (vs marks : List V) (hit : List V → Bool) : Nat :=
  (sets false vs 9).countP fun r =>
    !(marks.any fun i => decide (i ∈ r)) && !(hit r)

theorem row_partition [DecidableEq V] (vs marks : List V) (hit : List V → Bool) :
    binom vs.length 9 =
      hitRows vs marks hit + collision vs marks + missedRows vs marks hit := by
  change ways false vs.length 9 = _
  rw [← sets_length false vs 9]
  unfold hitRows collision missedRows
  generalize sets false vs 9 = rows
  induction rows with
  | nil => rfl
  | cons r rows ih =>
    simp only [List.length_cons,List.countP_cons]
    cases marks.any (fun i => decide (i ∈ r)) <;> cases hit r <;> simp <;> omega

/-- Native counting interface. The list of marked points can be A ++ B.
Only the rank estimate on hit rows and the distribution of missed rows
are external to the two pivot certificates and the marker lists here. -/
theorem marker_bound [DecidableEq V] {m C s : Nat} (vs : List V) (hd : vs.Nodup)
    (trials : List T) (positive : 0 < trials.length)
    (marks : T → List V) (size : ∀ t ∈ trials, (marks t).length ≤ 2*m)
    (hit : T → List V → Bool) (x y : T → Nat)
    (left : SideLoss vs.length m C s trials x)
    (right : SideLoss vs.length m C s trials y)
    (rank : ∀ t ∈ trials, hitRows vs (marks t) (hit t) ≤ 2*s + (x t + y t))
    (uncovered : (m+1) * (trials.map fun t => missedRows vs (marks t) (hit t)).sum ≤
      6*(trials.length * binom vs.length 9)) :
    (m+1)*vs.length*(vs.length-m)*binom vs.length 9 ≤
      (18*m*(m+1)+7*vs.length)*(vs.length-m)*binom vs.length 9 +
      (m+1)*vs.length*(2*(vs.length-m)+20*C*m*m)*s :=
  average_bound vs.length m C (binom vs.length 9) s trials
    (fun t => hitRows vs (marks t) (hit t))
    (fun t => collision vs (marks t))
    (fun t => missedRows vs (marks t) (hit t))
    (fun t => x t + y t) positive
    (fun t _ => Nat.le_of_eq (row_partition vs (marks t) (hit t))) rank
    (collision_total vs hd m trials marks size) uncovered (shared_loss left right)

/-- The batch certificate asks only for a count-preserving transfer or
inequality. Distinct binary assignments are counted directly by vertices. -/
structure CrossBatches (m misses mass : Nat) where
  Batch : Type
  Vertex : Type
  Choice : Type
  batches : List Batch
  centres : Batch → List Vertex
  distinct : ∀ b ∈ batches, (centres b).Nodup
  size : ∀ b ∈ batches, (centres b).length = m+1
  failed : Batch → Vertex → List Choice
  colour : Batch → Vertex → Choice → Vertex → Bool
  unique : ∀ b ∈ batches, ∀ x ∈ centres b, (failed b x).Nodup
  sep : ∀ b ∈ batches, ∀ x ∈ centres b, ∀ a ∈ failed b x, ∀ a' ∈ failed b x,
    (∀ i ∈ centres b, i ≠ x → colour b x a i = colour b x a' i) → a = a'
  triple : ∀ b ∈ batches, ∀ x ∈ centres b, ∀ y ∈ centres b, ∀ z ∈ centres b,
    x ≠ y → x ≠ z → y ≠ z → ∃ u v w : Bool,
      (v = w → ∀ t ∈ failed b x, colour b x t y = colour b x t z) ∧
      (u = w → ∀ t ∈ failed b y, colour b y t x = colour b y t z) ∧
      (u = v → ∀ t ∈ failed b z, colour b z t x = colour b z t y)
  transfer : misses ≤
    (batches.map fun b => ((centres b).map fun x => (failed b x).length).sum).sum
  total : (m+1)*(batches.length*2^m) ≤ mass

theorem CrossBatches.bound {m misses mass : Nat} (a : CrossBatches m misses mass) :
    (m+1)*misses ≤ 6*mass := by
  classical
  let f := fun b => ((a.centres b).map fun x => (a.failed b x).length).sum
  have localCount (b : a.Batch) (hb : b ∈ a.batches) : f b ≤ 6*2^m := by
    apply crossing_misses (a.centres b) m (a.failed b) (a.colour b)
      (a.distinct b hb) (a.size b hb) (a.unique b hb) _ (a.triple b hb)
    intro x hx i hi j hj e
    apply a.sep b hb x hx i hi j hj
    intro y hy ne
    exact e y ((a.distinct b hb).mem_erase_iff.mpr ⟨ne,hy⟩)
  have allCount (bs : List a.Batch) (sub : bs ⊆ a.batches) :
      (bs.map f).sum ≤ bs.length*(6*2^m) := by
    induction bs with
    | nil => simp
    | cons b bs ih =>
      have h := localCount b (sub (by simp))
      have g := ih (fun {x} hx => sub (by simp [hx]))
      rw [List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul bs.length]
      omega
  calc
    _ ≤ (m+1)*(a.batches.length*(6*2^m)) :=
      Nat.mul_le_mul_left _ (Nat.le_trans a.transfer (allCount a.batches (by simp)))
    _ = 6*((m+1)*(a.batches.length*2^m)) := by ac_rfl
    _ ≤ _ := Nat.mul_le_mul_left 6 a.total

/-- All arithmetical premises stated on actual rows and pivot witnesses. -/
structure Markers (k m C s : Nat) where
  vs : List (Fin k)
  hd : vs.Nodup
  size : vs.length = k
  Trial : Type
  trials : List Trial
  positive : 0 < trials.length
  marks : Trial → List (Fin k)
  limited : ∀ t ∈ trials, (marks t).length ≤ 2*m
  hit : Trial → List (Fin k) → Bool
  x : Trial → Nat
  y : Trial → Nat
  left : SideLoss k m C s trials x
  right : SideLoss k m C s trials y
  rank : ∀ t ∈ trials, hitRows vs (marks t) (hit t) ≤ 2*s + (x t + y t)
  batches : CrossBatches m (trials.map fun t => missedRows vs (marks t) (hit t)).sum
    (trials.length * binom k 9)

theorem Markers.finite {k m C s : Nat} (a : Markers k m C s) :
    (m+1)*k*(k-m)*binom k 9 ≤ (18*m*(m+1)+7*k)*(k-m)*binom k 9 +
      (m+1)*k*(2*(k-m)+20*C*m*m)*s := by
  have h := marker_bound (m:=m) (C:=C) (s:=s) a.vs a.hd a.trials a.positive
    a.marks a.limited a.hit a.x a.y
  rw [a.size] at h
  exact h a.left a.right a.rank a.batches.bound

theorem half_of_markers (C : Nat) (s : Nat → Nat)
    (h : ∀ k m : Nat, 11 ≤ k → 1 ≤ m → 2*m+9 ≤ k → Nonempty (Markers k m C (s k)))
    (p : Nat) (hp : 0 < p) :
    ∃ K : Nat, ∀ k : Nat, K ≤ k → binom k 9 * p ≤ (2*p+1)*s k := by
  apply half_limit C s _ p hp
  intro k m hk hm hkm
  obtain ⟨a⟩ := h k m hk hm hkm
  exact a.finite

#print axioms pivot_injection
#print axioms block_loss
#print axioms shared_loss
#print axioms group_frequency
#print axioms collision_total
#print axioms marker_bound
#print axioms half_of_markers
end RKFLimit.Average
