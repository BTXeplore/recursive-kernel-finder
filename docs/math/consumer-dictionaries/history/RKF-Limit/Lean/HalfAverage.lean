import Std
import HalfLimit

/-! Finite counting and averaging for the two groups of marked points.
All sums count lists with multiplicity.  No division by probabilities is used. -/
namespace RKFLimit.Average

variable {V : Type}

/-- At least one of three pairs has matching colours. -/
theorem two_colours (x y z : Bool) : y = z ∨ x = z ∨ x = y := by
  cases x <;> cases y <;> cases z <;> decide

/-- Each three-element set has a centre whose other two points are
non-isolated in the graph attached to the centre. -/
def Triangle (xs : List V) (active : V → List V) : Prop :=
  ∀ x ∈ xs, ∀ y ∈ xs, ∀ z ∈ xs, x ≠ y → x ≠ z → y ≠ z →
    (y ∈ active x ∧ z ∈ active x) ∨
    (x ∈ active y ∧ z ∈ active y) ∨
    (x ∈ active z ∧ y ∈ active z)

theorem triangle_of_colours (xs : List V) (active : V → List V)
    (h : ∀ x ∈ xs, ∀ y ∈ xs, ∀ z ∈ xs, x ≠ y → x ≠ z → y ≠ z →
      ∃ a b c : Bool, (b = c → y ∈ active x ∧ z ∈ active x) ∧
        (a = c → x ∈ active y ∧ z ∈ active y) ∧
        (a = b → x ∈ active z ∧ y ∈ active z)) : Triangle xs active := by
  intro x hx y hy z hz hxy hxz hyz
  obtain ⟨a,b,c,ha,hb,hc⟩ := h x hx y hy z hz hxy hxz hyz
  rcases two_colours a b c with e|e|e
  · exact .inl (ha e)
  · exact .inr (.inl (hb e))
  · exact .inr (.inr (hc e))

private theorem pair_either (l : List V) (y z : V) (hy : y ∈ l) (hz : z ∈ l)
    (hne : y ≠ z) : (y,z) ∈ pairs l ∨ (z,y) ∈ pairs l := by
  induction l with
  | nil => simp at hy
  | cons a l ih =>
    simp only [List.mem_cons] at hy hz
    simp only [pairs,List.mem_append,List.mem_map,Prod.mk.injEq]
    grind

private theorem filter_exact (l s : List V) (hd : l.Nodup) (hs : s.Sublist l)
    (p : V → Bool) (h : ∀ b, p b = true ↔ b ∈ s) : l.filter p = s := by
  have sub := hs.filter p
  rw [List.filter_eq_self.mpr (fun b hb => (h b).mpr hb)] at sub
  have back : l.filter p ⊆ s := fun {b} hb => (h b).mp (List.mem_filter.mp hb).2
  have hn : (l.filter p).Nodup := hd.sublist List.filter_sublist
  exact (sub.eq_of_length (Nat.le_antisymm sub.length_le (hn.length_le_of_subset back))).symm

private def witnesses [DecidableEq V] (l : List V) (active : V → List V) :=
  l.flatMap fun x => (pairs (active x)).map fun yz =>
    l.filter fun b => decide (b = x ∨ b = yz.1 ∨ b = yz.2)

private theorem witness_mem [DecidableEq V] (l : List V) (active : V → List V)
    (hd : l.Nodup) (s : List V) (hs : s.Sublist l)
    (x y z : V) (hx : x ∈ l) (hy : y ∈ active x) (hz : z ∈ active x)
    (hne : y ≠ z) (he : ∀ b, b ∈ s ↔ b = x ∨ b = y ∨ b = z) :
    s ∈ witnesses l active := by
  apply List.mem_flatMap.mpr
  refine ⟨x,hx,List.mem_map.mpr ?_⟩
  rcases pair_either _ y z hy hz hne with h|h
  · exact ⟨(y,z),h,filter_exact l s hd hs _ (by intro b; simp [he])⟩
  · refine ⟨(z,y),h,filter_exact l s hd hs _ ?_⟩
    intro b
    simp [he, or_comm]

private theorem cover_triples [DecidableEq V] (l : List V) (active : V → List V)
    (hd : l.Nodup) (ht : Triangle l active) :
    sets false l 3 ⊆ witnesses l active := by
  intro s hs
  have ⟨sub,len⟩ := (sets_mem false l 3 s).mp hs
  change s.length = 3 at len
  obtain ⟨x,y,z,rfl⟩ : ∃ x y z, s = [x,y,z] := by
    cases s with
    | nil => simp at len
    | cons x s =>
      cases s with
      | nil => simp at len
      | cons y s =>
        cases s with
        | nil => simp at len
        | cons z s => exact ⟨x,y,z,by simp at len; rw [len]⟩
  have hn := hd.sublist sub
  simp at hn
  have hx : x ∈ l := sub.subset (by simp)
  have hy : y ∈ l := sub.subset (by simp)
  have hz : z ∈ l := sub.subset (by simp)
  rcases ht x hx y hy z hz hn.1.1 hn.1.2 hn.2 with h|h|h
  · exact witness_mem l active hd _ sub x y z hx h.1 h.2 hn.2 (by simp)
  · exact witness_mem l active hd _ sub y x z hy h.1 h.2 hn.1.2 (by simp; grind)
  · exact witness_mem l active hd _ sub z x y hz h.1 h.2 hn.1.1 (by simp; grind)

private theorem one_count (n : Nat) : binom n 1 = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change binom n 1 + binom n 0 = _
    simp [ih,show binom n 0 = 1 by simp [binom, ways]]

private theorem two_count (n : Nat) : 2 * binom (n+1) 2 = (n+1)*n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change 2 * (binom (n+1) 2 + binom (n+1) 1) = _
    rw [Nat.mul_add, ih, one_count]
    grind

private theorem three_count (n : Nat) : 6 * binom (n+2) 3 = (n+2)*((n+1)*n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change 6 * (binom (n+2) 3 + binom (n+2) 2) = _
    rw [Nat.mul_add, ih]
    have h := two_count (n+1)
    grind

private theorem flat_size {W : Type} (l : List V) (f : V → List W) (c : Nat)
    (h : ∀ x ∈ l, 2 * (f x).length ≤ c) : 2 * (l.flatMap f).length ≤ l.length*c := by
  induction l with
  | nil => simp
  | cons a l ih =>
    have h₀ := h a (by simp)
    have h₁ := ih (fun x hx => h x (by simp [hx]))
    rw [List.flatMap_cons,List.length_append,Nat.mul_add,List.length_cons,Nat.succ_mul l.length c]
    omega

private theorem witnesses_size [DecidableEq V] (l : List V) (active : V → List V)
    (t : Nat) (ha : ∀ x ∈ l, (active x).length ≤ 2*t) :
    2 * (witnesses l active).length ≤ l.length * (2*t)*(2*t) := by
  have bound (x : V) (hx : x ∈ l) : 2 * (pairs (active x)).length ≤ (2*t)*(2*t) := by
    rw [pairs_length]
    have h := ha x hx
    cases e : (active x).length with
    | zero => exact Nat.zero_le _
    | succ n =>
      rw [two_count]
      exact Nat.mul_le_mul (by omega) (by omega)
  rw [Nat.mul_assoc l.length]
  apply flat_size
  intro x hx
  rw [List.length_map]
  exact bound x hx

theorem triangle_count (l : List V) (active : V → List V)
    (hd : l.Nodup) (ht : Triangle l active) (t : Nat)
    (ha : ∀ x ∈ l, (active x).length ≤ 2*t) :
    l.length ≤ 2+4*t := by
  classical
  have h := (sets_unique false hd 3).length_le_of_subset (cover_triples l active hd ht)
  rw [sets_length] at h
  have h' := Nat.le_trans (Nat.mul_le_mul_left 2 h) (witnesses_size l active t ha)
  change 2 * binom l.length 3 ≤ _ at h'
  by_cases small : l.length < 2
  · omega
  obtain ⟨n,he⟩ : ∃ n, l.length = n+2 := ⟨l.length-2, by omega⟩
  rw [he] at h' ⊢
  have hn : (n+1)*n ≤ 3*((2*t)*(2*t)) := by
    apply Nat.le_of_mul_le_mul_left _ (show 0 < n+2 by omega)
    rw [← three_count]
    calc
      _ = 3 * (2 * binom (n+2) 3) := by omega
      _ ≤ 3 * ((n+2)*(2*t)*(2*t)) := Nat.mul_le_mul_left _ h'
      _ = _ := by ac_rfl
  apply Classical.byContradiction
  intro bad
  have hh := Nat.mul_le_mul (show 4*t+1 ≤ n+1 by omega) (show 4*t+1 ≤ n by omega)
  have hbad : 3*((2*t)*(2*t)) < (4*t+1)*(4*t+1) := by grind
  omega

def height (active : V → List V) (x : V) : Nat := ((active x).length+1) / 2

private def countAt (xs : List V) (h : V → Nat) (t : Nat) : Nat :=
  xs.countP fun x => decide (h x ≤ t)

private theorem count_bound (xs : List V) (active : V → List V)
    (hd : xs.Nodup) (ht : Triangle xs active) (t : Nat) :
    countAt xs (height active) t ≤ 2+4*t := by
  unfold countAt
  rw [List.countP_eq_length_filter]
  apply triangle_count _ active (hd.sublist List.filter_sublist)
  · intro x hx y hy z hz
    exact ht x (List.mem_filter.mp hx).1 y (List.mem_filter.mp hy).1 z (List.mem_filter.mp hz).1
  · intro x hx
    have h := of_decide_eq_true (List.mem_filter.mp hx).2
    unfold height at h
    omega

/- Sum the integer weights 2^(t-h) on h ≤ t.  On increasing t by one,
all old weights double and only the new points need to be added. -/
private def credits (xs : List V) (h : V → Nat) (t : Nat) : Nat :=
  (xs.map fun x => if h x ≤ t then 2^(t-h x) else 0).sum

private theorem credits_zero (xs : List V) (h : V → Nat) :
    credits xs h 0 = countAt xs h 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [credits,countAt,List.map_cons,List.sum_cons,List.countP_cons,
      decide_eq_true_eq] at ih ⊢
    rw [ih]
    simp [Nat.add_comm]

private theorem credits_step (xs : List V) (h : V → Nat) (t : Nat) :
    credits xs h (t+1) + countAt xs h t =
      2*credits xs h t + countAt xs h (t+1) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [credits,countAt,List.map_cons,List.sum_cons,List.countP_cons,
      decide_eq_true_eq] at ih ⊢
    by_cases he : h x ≤ t
    · have hn : h x ≤ t+1 := by omega
      rw [ite_eq_left hn, ite_eq_left he, ite_eq_left he, ite_eq_left hn,
        show t+1-h x = (t-h x)+1 by omega, Nat.pow_succ]
      omega
    · by_cases hn : h x ≤ t+1
      · simp only [ite_eq_left hn,ite_eq_right he,show t+1-h x = 0 by omega,Nat.pow_zero]
        omega
      · simp only [ite_eq_right he,ite_eq_right hn]
        omega

private theorem credits_bound (xs : List V) (h : V → Nat)
    (low : ∀ t, countAt xs h t ≤ 2+4*t) (t : Nat) :
    credits xs h t + (4*t+6) ≤ 6*2^t + countAt xs h t := by
  induction t with
  | zero => rw [credits_zero]; omega
  | succ t ih =>
    have a := credits_step xs h t
    have b := low t
    rw [Nat.pow_succ]
    omega

private theorem compare_credits (xs : List V) (h miss : V → Nat) (scale t : Nat)
    (high : ∀ x ∈ xs, h x ≤ t) (point : ∀ x ∈ xs, miss x * 2^(h x) ≤ scale) :
    (xs.map miss).sum * 2^t ≤ credits xs h t * scale := by
  induction xs with
  | nil => simp [credits]
  | cons x xs ih =>
    have hx := high x (by simp)
    have h₁ : miss x * 2^t ≤ 2^(t-h x)*scale := by
      calc
        _ = miss x * 2^(h x + (t-h x)) := by rw [Nat.add_sub_of_le hx]
        _ = 2^(t-h x)*(miss x * 2^(h x)) := by rw [Nat.pow_add]; ac_rfl
        _ ≤ _ := Nat.mul_le_mul_left _ (point x (by simp))
    have h₂ := ih (fun a ha => high a (by simp [ha])) (fun a ha => point a (by simp [ha]))
    change (miss x + (xs.map miss).sum)*2^t ≤
      ((if h x ≤ t then 2^(t-h x) else 0)+credits xs h t)*scale
    rw [ite_eq_left hx,Nat.add_mul,Nat.add_mul]
    exact Nat.add_le_add h₁ h₂

private theorem height_bound (xs : List V) (h : V → Nat) :
    ∃ t : Nat, ∀ x ∈ xs, h x ≤ t := by
  induction xs with
  | nil => exact ⟨0, by simp⟩
  | cons x xs ih =>
    obtain ⟨t,ht⟩ := ih
    refine ⟨h x + t, ?_⟩
    intro a ha
    rcases List.mem_cons.mp ha with rfl|hm
    · omega
    · have := ht a hm
      omega

/-- Total misses ≤ 6 times the sample size for one centre.  Dividing by
the number m+1 of equally likely centres gives the bound 6/(m+1). -/
theorem miss_sum (xs : List V) (active : V → List V) (miss : V → Nat) (scale : Nat)
    (hd : xs.Nodup) (ht : Triangle xs active)
    (point : ∀ x ∈ xs, miss x * 2^(height active x) ≤ scale) :
    (xs.map miss).sum ≤ 6*scale := by
  obtain ⟨t,high⟩ := height_bound xs (height active)
  have h := count_bound xs active hd ht
  have h₀ := credits_bound xs _ h t
  have h₁ := h t
  have h₂ : credits xs (height active) t ≤ 6*2^t := by omega
  apply Nat.le_of_mul_le_mul_left _ (show 0 < 2^t from Nat.pow_pos (by decide))
  calc
    _ = (xs.map miss).sum * 2^t := Nat.mul_comm _ _
    _ ≤ _ := compare_credits xs _ miss scale t high point
    _ ≤ 6*2^t * scale := Nat.mul_le_mul_right _ h₂
    _ = _ := by ac_rfl

/-- Non-singleton components contribute at least half of their vertices
to the exponent saved when a binary labelling is constant on components. -/
private def nonisolated (sizes : List Nat) : Nat :=
  (sizes.map fun a => if 2 ≤ a then a else 0).sum

private theorem component_count (sizes : List Nat) (hp : ∀ a ∈ sizes, 0 < a) :
    2*sizes.length + nonisolated sizes ≤ 2*sizes.sum := by
  induction sizes with
  | nil => exact Nat.le_refl _
  | cons a sizes ih =>
    have ha := hp a (by simp)
    have hs := ih (fun b hb => hp b (by simp [hb]))
    change 2*(sizes.length+1) + ((if 2 ≤ a then a else 0)+nonisolated sizes) ≤
      2*(a+sizes.sum)
    split <;> omega

theorem component_misses (sizes : List Nat) (miss d m : Nat)
    (hp : ∀ a ∈ sizes, 0 < a) (hm : sizes.sum = m)
    (hd : d ≤ (sizes.map fun a => if 2 ≤ a then a else 0).sum)
    (hc : miss ≤ 2^sizes.length) : miss * 2^((d+1)/2) ≤ 2^m := by
  have h := component_count sizes hp
  unfold nonisolated at h
  calc
    _ ≤ 2^sizes.length * 2^((d+1)/2) := Nat.mul_le_mul_right _ hc
    _ = 2^(sizes.length + (d+1)/2) := (Nat.pow_add _ _ _).symm
    _ ≤ _ := Nat.pow_le_pow_right (by decide) (by omega)

variable {T B : Type}

private theorem split_count (xs : List V) (p : V → Bool) :
    (xs.filter p).length + (xs.filter fun x => !(p x)).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih => cases e : p x <;> simp [e] <;> omega

/- A key is the list of a point's colours across *all* the failed
assignments. Every non-isolated point has a second point with the same key.
Keep one representative per key, without choosing connected components. -/
private theorem representatives (vertices active : List V) (key : V → List Bool)
    (ha : active.Nodup) (hs : active ⊆ vertices)
    (twin : ∀ x ∈ active, ∃ y ∈ vertices, x ≠ y ∧ key x = key y) :
    ∃ reps : List V, 2*reps.length + active.length ≤ 2*vertices.length ∧
      ∀ x ∈ vertices, ∃ y ∈ reps, key x = key y := by
  induction hn : vertices.length using Nat.strongRecOn generalizing vertices active with
  | ind n ih =>
    cases vertices with
    | nil =>
      have e : active = [] := by simpa using hs
      exact ⟨[],by simp [e],by simp⟩
    | cons a l =>
      let p := fun v => decide (key v = key a)
      let keep := fun v => !(p v)
      let rest := (a::l).filter keep
      let live := active.filter keep
      have splitV : ((a::l).filter p).length + rest.length = (a::l).length :=
        split_count _ p
      have splitA : (active.filter p).length + live.length = active.length :=
        split_count _ p
      have nonempty : 0 < ((a::l).filter p).length :=
        List.length_pos_of_mem (a:=a) (by simp [p])
      have hl : live.Nodup := ha.sublist List.filter_sublist
      have sub : live ⊆ rest := by
        intro x hx
        obtain ⟨hx₀,hx₁⟩ := List.mem_filter.mp hx
        exact List.mem_filter.mpr ⟨hs hx₀,hx₁⟩
      have hh : ∀ x ∈ live, ∃ y ∈ rest, x ≠ y ∧ key x = key y := by
        intro x hx
        obtain ⟨hx₀,hx₁⟩ := List.mem_filter.mp hx
        obtain ⟨y,hy,ne,e⟩ := twin x hx₀
        have hy' : keep y = true := by simpa [keep,p,e] using hx₁
        exact ⟨y,List.mem_filter.mpr ⟨hy,hy'⟩,ne,e⟩
      obtain ⟨reps,hr,hrep⟩ := ih rest.length (by omega) rest live hl sub hh rfl
      have hsize : 2+(active.filter p).length ≤ 2*((a::l).filter p).length := by
        by_cases e : active.filter p = []
        · simp [e]; omega
        obtain ⟨x,xs,ex⟩ := List.ne_nil_iff_exists_cons.mp e
        have hx : x ∈ active.filter p := by simp [ex]
        obtain ⟨hx₀,hx₁⟩ := List.mem_filter.mp hx
        obtain ⟨y,hy,ne,eq⟩ := twin x hx₀
        have hy' : p y = true := by simpa [p,eq] using hx₁
        have pair : [x,y] ⊆ (a::l).filter p := by
          intro t ht
          simp only [List.mem_cons,List.not_mem_nil,or_false] at ht
          rcases ht with rfl|rfl
          · exact List.mem_filter.mpr ⟨hs hx₀,hx₁⟩
          · exact List.mem_filter.mpr ⟨hy,hy'⟩
        have h₂ : 2 ≤ ((a::l).filter p).length :=
          (show [x,y].Nodup by simp [ne]).length_le_of_subset pair
        have aa : (active.filter p).Nodup := ha.sublist List.filter_sublist
        have h₀ : active.filter p ⊆ (a::l).filter p := by
          intro t ht
          obtain ⟨ht₀,ht₁⟩ := List.mem_filter.mp ht
          exact List.mem_filter.mpr ⟨hs ht₀,ht₁⟩
        have h₁ := aa.length_le_of_subset h₀
        omega
      refine ⟨a::reps, by rw [List.length_cons]; omega, ?_⟩
      intro x hx
      by_cases e : key x = key a
      · exact ⟨a,by simp,e⟩
      have hx' : x ∈ rest := List.mem_filter.mpr ⟨hx,by simp [keep,p,e]⟩
      obtain ⟨y,hy,he⟩ := hrep x hx'
      exact ⟨y,by simp [hy],he⟩

private def labels : Nat → List (List Bool)
  | 0 => [[]]
  | n+1 => (labels n).map (false :: ·) ++ (labels n).map (true :: ·)

private theorem labels_size (n : Nat) : (labels n).length = 2^n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [labels,List.length_append,List.length_map,List.length_map,ih,Nat.pow_succ]
    omega

private theorem label_member (bs : List Bool) : bs ∈ labels bs.length := by
  induction bs with
  | nil => simp [labels]
  | cons b bs ih =>
    rw [List.length_cons,labels]
    cases b
    · exact List.mem_append_left _ (List.mem_map.mpr ⟨bs,ih,rfl⟩)
    · exact List.mem_append_right _ (List.mem_map.mpr ⟨bs,ih,rfl⟩)

theorem coded_size (xs : List T) (code : T → List Bool) (n : Nat)
    (hd : xs.Nodup) (len : ∀ t, (code t).length = n)
    (inj : ∀ a ∈ xs, ∀ b ∈ xs, code a = code b → a = b) :
    xs.length ≤ 2^n := by
  have nd : (xs.map code).Nodup := by
    induction xs with
    | nil => simp
    | cons a xs ih =>
      have ⟨hn,ht⟩ := List.nodup_cons.mp hd
      apply List.nodup_cons.mpr
      refine ⟨?_,ih ht (fun b hb c hc => inj b (by simp [hb]) c (by simp [hc]))⟩
      intro h
      obtain ⟨b,hb,e⟩ := List.mem_map.mp h
      have he := inj b (by simp [hb]) a (by simp) e
      exact hn (by rw [← he]; exact hb)
  have sub : xs.map code ⊆ labels n := by
    intro b hb
    obtain ⟨t,_,rfl⟩ := List.mem_map.mp hb
    simpa only [len] using label_member (code t)
  simpa only [List.length_map,labels_size] using nd.length_le_of_subset sub

/-- The list failed has one entry per distinct unsuccessful binary labelling.
The partner assumption follows whenever failure forbids a crossing edge
and active lists non-isolated vertices. No independence of edges is needed. -/
theorem colouring_misses (vertices active : List V) (failed : List T)
    (colour : T → V → Bool) (ha : active.Nodup) (hs : active ⊆ vertices)
    (hd : failed.Nodup)
    (sep : ∀ a ∈ failed, ∀ b ∈ failed, (∀ x ∈ vertices, colour a x = colour b x) → a = b)
    (partner : ∀ x ∈ active, ∃ y ∈ vertices, x ≠ y ∧
      ∀ a ∈ failed, colour a x = colour a y) :
    failed.length * 2^((active.length+1)/2) ≤ 2^vertices.length := by
  let key := fun x => failed.map fun a => colour a x
  have twin : ∀ x ∈ active, ∃ y ∈ vertices, x ≠ y ∧ key x = key y := by
    intro x hx
    obtain ⟨y,hy,ne,h⟩ := partner x hx
    exact ⟨y,hy,ne,List.map_inj_left.mpr h⟩
  obtain ⟨reps,hr,hrep⟩ := representatives vertices active key ha hs twin
  have hcode : failed.length ≤ 2^reps.length := by
    apply coded_size failed (fun t => reps.map (colour t)) reps.length hd
      (fun _ => List.length_map _)
    intro a ha' b hb e
    apply sep a ha' b hb
    intro x hx
    obtain ⟨y,hy,eq⟩ := hrep x hx
    have e₁ := List.map_inj_left.mp eq a ha'
    have e₂ := List.map_inj_left.mp eq b hb
    exact e₁.trans ((List.map_inj_left.mp e y hy).trans e₂.symm)
  calc
    _ ≤ 2^reps.length * 2^((active.length+1)/2) := Nat.mul_le_mul_right _ hcode
    _ = 2^(reps.length+(active.length+1)/2) := (Nat.pow_add _ _ _).symm
    _ ≤ _ := Nat.pow_le_pow_right (by decide) (by omega)

/-- Directly from three local colours to the count over all m+1 centres.
The last hypothesis says that a pair of equal local colours must stay
in the same group in every unsuccessful labelling for the opposite centre. -/
theorem crossing_misses [DecidableEq V] (xs : List V) (m : Nat)
    (failed : V → List T) (colour : V → T → V → Bool)
    (hd : xs.Nodup) (hl : xs.length = m+1)
    (unique : ∀ x ∈ xs, (failed x).Nodup)
    (sep : ∀ x ∈ xs, ∀ a ∈ failed x, ∀ b ∈ failed x,
      (∀ i ∈ xs.erase x, colour x a i = colour x b i) → a = b)
    (triple : ∀ x ∈ xs, ∀ y ∈ xs, ∀ z ∈ xs, x ≠ y → x ≠ z → y ≠ z →
      ∃ a b c : Bool,
        (b = c → ∀ t ∈ failed x, colour x t y = colour x t z) ∧
        (a = c → ∀ t ∈ failed y, colour y t x = colour y t z) ∧
        (a = b → ∀ t ∈ failed z, colour z t x = colour z t y)) :
    (xs.map fun x => (failed x).length).sum ≤ 6*2^m := by
  classical
  let linked := fun x y => ∃ z ∈ xs.erase x, y ≠ z ∧
    ∀ t ∈ failed x, colour x t y = colour x t z
  let active := fun x => (xs.erase x).filter fun y => decide (linked x y)
  have both (x y z : V) (hy : y ∈ xs) (hz : z ∈ xs)
      (hxy : x ≠ y) (hxz : x ≠ z) (hyz : y ≠ z)
      (e : ∀ t ∈ failed x, colour x t y = colour x t z) :
      y ∈ active x ∧ z ∈ active x := by
    have hym := hd.mem_erase_iff.mpr ⟨Ne.symm hxy,hy⟩
    have hzm := hd.mem_erase_iff.mpr ⟨Ne.symm hxz,hz⟩
    have h₁ : linked x y := ⟨z,hzm,hyz,e⟩
    have h₂ : linked x z := ⟨y,hym,Ne.symm hyz,fun t ht => (e t ht).symm⟩
    exact ⟨List.mem_filter.mpr ⟨hym,decide_eq_true h₁⟩,
      List.mem_filter.mpr ⟨hzm,decide_eq_true h₂⟩⟩
  have ht : Triangle xs active := by
    apply triangle_of_colours
    intro x hx y hy z hz hxy hxz hyz
    obtain ⟨a,b,c,ha,hb,hc⟩ := triple x hx y hy z hz hxy hxz hyz
    exact ⟨a,b,c,
      fun e => both x y z hy hz hxy hxz hyz (ha e),
      fun e => both y x z hx hz (Ne.symm hxy) hyz hxz (hb e),
      fun e => both z x y hx hy (Ne.symm hxz) (Ne.symm hyz) hxy (hc e)⟩
  apply miss_sum xs active _ _ hd ht
  intro x hx
  have h := colouring_misses (xs.erase x) (active x) (failed x) (colour x)
    ((hd.erase x).sublist List.filter_sublist) List.filter_sublist.subset
    (unique x hx) (sep x hx)
    (fun y hy => of_decide_eq_true (List.mem_filter.mp hy).2)
  rw [List.length_erase_of_mem hx,hl,Nat.add_sub_cancel] at h
  exact h

/-- A batch describes the m+1 choices of the extra point, with a common
number of binary label assignments (including any uniform repetitions).
The list of batches can include repetitions. -/
theorem batch_misses (batches : List B) (centres : B → List V)
    (active : B → V → List V) (fail : B → V → Nat) (scale : B → Nat)
    (m allMiss mass : Nat)
    (hd : ∀ b ∈ batches, (centres b).Nodup)
    (ht : ∀ b ∈ batches, Triangle (centres b) (active b))
    (point : ∀ b ∈ batches, ∀ x ∈ centres b,
      fail b x * 2^(height (active b) x) ≤ scale b)
    (transfer : allMiss ≤ (batches.map fun b => ((centres b).map (fail b)).sum).sum)
    (total : (m+1) * (batches.map scale).sum ≤ mass) :
    (m+1) * allMiss ≤ 6*mass := by
  have count (bs : List B) (hs : bs ⊆ batches) :
      (bs.map fun b => ((centres b).map (fail b)).sum).sum ≤ 6*(bs.map scale).sum := by
    induction bs with
    | nil => simp
    | cons b bs ih =>
      have hb : b ∈ batches := hs (by simp)
      have hh := miss_sum (centres b) (active b) (fail b) (scale b) (hd b hb)
        (ht b hb) (point b hb)
      have h' := ih (fun {a} ha => hs (by simp [ha]))
      simp only [List.map_cons,List.sum_cons,Nat.mul_add]
      exact Nat.add_le_add hh h'
  calc
    _ ≤ (m+1)*(6*(batches.map scale).sum) :=
      Nat.mul_le_mul_left _ (Nat.le_trans transfer (count batches (by simp)))
    _ = 6*((m+1)*(batches.map scale).sum) := by ac_rfl
    _ ≤ _ := Nat.mul_le_mul_left 6 total

private theorem sum_cover (trials : List T) (hit collision miss loss : T → Nat)
    (M s : Nat)
    (cover : ∀ t ∈ trials, M ≤ hit t + collision t + miss t)
    (rank : ∀ t ∈ trials, hit t ≤ 2*s + loss t) :
    trials.length*M ≤ (trials.map collision).sum + (trials.map miss).sum +
      (2*(trials.length*s) + (trials.map loss).sum) := by
  induction trials with
  | nil => simp
  | cons t ts ih =>
    have h := ih (fun u hu => cover u (by simp [hu])) (fun u hu => rank u (by simp [hu]))
    have h₀ := cover t (by simp)
    have h₁ := rank t (by simp)
    simp only [List.length_cons,List.map_cons,List.sum_cons]
    rw [Nat.succ_mul ts.length M, Nat.succ_mul ts.length s]
    omega

private theorem combine {u v w k m C M s : Nat}
    (count : M ≤ u+v+(2*s+w))
    (coll : k*u ≤ 18*m*M) (fail : (m+1)*v ≤ 6*M)
    (loss : (k-m)*w ≤ 20*C*m*m*s) :
    (m+1)*k*(k-m)*M ≤ (18*m*(m+1)+7*k)*(k-m)*M +
      (m+1)*k*(2*(k-m)+20*C*m*m)*s := by
  let d := (m+1)*k*(k-m)
  have a : d*u ≤ 18*m*(m+1)*(k-m)*M := by
    calc
      _ = (m+1)*(k-m)*(k*u) := by unfold d; ac_rfl
      _ ≤ (m+1)*(k-m)*(18*m*M) := Nat.mul_le_mul_left _ coll
      _ = _ := by ac_rfl
  have b : d*v ≤ 7*k*(k-m)*M := by
    calc
      _ = k*(k-m)*((m+1)*v) := by unfold d; ac_rfl
      _ ≤ k*(k-m)*(7*M) := Nat.mul_le_mul_left _ (by omega)
      _ = _ := by ac_rfl
  have c : d*(2*s+w) ≤ (m+1)*k*(2*(k-m)+20*C*m*m)*s := by
    calc
      _ = (m+1)*k*(2*(k-m)*s+(k-m)*w) := by
        unfold d
        rw [Nat.mul_add, Nat.mul_add]
        ac_rfl
      _ ≤ (m+1)*k*(2*(k-m)*s+20*C*m*m*s) :=
        Nat.mul_le_mul_left _ (Nat.add_le_add_left loss _)
      _ = _ := by rw [← Nat.add_mul]; ac_rfl
  calc
    _ ≤ d*(u+v+(2*s+w)) := Nat.mul_le_mul_left d count
    _ = d*u+d*v+d*(2*s+w) := by rw [Nat.mul_add, Nat.mul_add]
    _ ≤ 18*m*(m+1)*(k-m)*M+7*k*(k-m)*M+(m+1)*k*(2*(k-m)+20*C*m*m)*s :=
      Nat.add_le_add (Nat.add_le_add a b) c
    _ = _ := by rw [Nat.add_mul _ _ (k-m),Nat.add_mul _ _ M]

/-- Arithmetic assembly of the finite bound.  The assumptions are counts
over a common nonempty list, not independence assumptions. -/
theorem average_bound (k m C M s : Nat)
    (trials : List T) (hit collision miss loss : T → Nat)
    (hpos : 0 < trials.length)
    (cover : ∀ t ∈ trials, M ≤ hit t + collision t + miss t)
    (rank : ∀ t ∈ trials, hit t ≤ 2*s + loss t)
    (coll : k * (trials.map collision).sum ≤ 18*m*(trials.length*M))
    (fail : (m+1) * (trials.map miss).sum ≤ 6*(trials.length*M))
    (err : (k-m) * (trials.map loss).sum ≤ 20*C*m*m*(trials.length*s)) :
    (m+1)*k*(k-m)*M ≤ (18*m*(m+1)+7*k)*(k-m)*M +
      (m+1)*k*(2*(k-m)+20*C*m*m)*s := by
  have h := combine (sum_cover trials hit collision miss loss M s cover rank) coll fail err
  apply Nat.le_of_mul_le_mul_left _ hpos
  rw [Nat.mul_add trials.length]
  calc
    _ = (m+1)*k*(k-m)*(trials.length*M) := by ac_rfl
    _ ≤ _ := h
    _ = _ := by ac_rfl

/-- Inputs still required of the sampling and linear algebra arguments.
Repeated trials and repeated batches can clear differing denominators.
The two transfer inequalities suffice in place of equality of distributions. -/
structure Evidence (k m C M s : Nat) where
  Trial : Type
  trials : List Trial
  nonempty : 0 < trials.length
  hit : Trial → Nat
  collision : Trial → Nat
  miss : Trial → Nat
  loss : Trial → Nat
  cover : ∀ t ∈ trials, M ≤ hit t + collision t + miss t
  rank : ∀ t ∈ trials, hit t ≤ 2*s + loss t
  coll : k * (trials.map collision).sum ≤ 18*m*(trials.length*M)
  err : (k-m) * (trials.map loss).sum ≤ 20*C*m*m*(trials.length*s)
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
  transfer : (trials.map miss).sum ≤
    (batches.map fun b => ((centres b).map fun x => (failed b x).length).sum).sum
  mass : (m+1)*(batches.length*2^m) ≤ trials.length*M

theorem Evidence.finite {k m C M s : Nat} (a : Evidence k m C M s) :
    (m+1)*k*(k-m)*M ≤ (18*m*(m+1)+7*k)*(k-m)*M +
      (m+1)*k*(2*(k-m)+20*C*m*m)*s := by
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
  apply average_bound k m C M s a.trials a.hit a.collision a.miss a.loss
    a.nonempty a.cover a.rank a.coll _ a.err
  calc
    _ ≤ (m+1)*(a.batches.length*(6*2^m)) :=
      Nat.mul_le_mul_left _ (Nat.le_trans a.transfer (allCount a.batches (by simp)))
    _ = 6*((m+1)*(a.batches.length*2^m)) := by ac_rfl
    _ ≤ _ := Nat.mul_le_mul_left 6 a.mass

theorem half_of_evidence (C : Nat) (s : Nat → Nat)
    (h : ∀ k m : Nat, 11 ≤ k → 1 ≤ m → 2*m+9 ≤ k →
      Nonempty (Evidence k m C (binom k 9) (s k))) (p : Nat) (hp : 0 < p) :
    ∃ K : Nat, ∀ k : Nat, K ≤ k → binom k 9 * p ≤ (2*p+1)*s k := by
  apply half_limit C s _ p hp
  intro k m hk hm hkm
  obtain ⟨a⟩ := h k m hk hm hkm
  exact a.finite

#print axioms triangle_count
#print axioms component_misses
#print axioms colouring_misses
#print axioms crossing_misses
#print axioms miss_sum
#print axioms batch_misses
#print axioms average_bound
#print axioms Evidence.finite
#print axioms half_of_evidence
end RKFLimit.Average
