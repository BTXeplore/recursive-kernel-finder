import HalfLoss

/-!
Exact finite sampling in one fibre with the background eight points fixed.
Slots consist of an extra point, m left markers and m right markers.
A labelling swaps the two occupants of each chosen marker pair.  The
entire sample space is enumerated, so exchangeability is proved by counting.
-/
namespace RKFLimit.Average.Shuffle
open RKFLimit.Average

variable {m : Nat} {V T : Type}

abbrev Centre (m : Nat) := Fin (m+1)
abbrev Slot (m : Nat) := Centre m ⊕ Fin m
abbrev Frame (m : Nat) (V : Type) := Slot m → V
abbrev Label (m : Nat) := Fin m → Bool

private def cons {n : Nat} (a : V) (f : Fin n → V) : Fin (n+1) → V :=
  Fin.cases a f

private theorem cons_inj {n : Nat} {x y : V} {f g : Fin n → V}
    (e : cons x f = cons y g) : x = y ∧ f = g := by
  constructor
  · simpa [cons] using congrFun e 0
  · funext i
    simpa [cons] using congrFun e i.succ

private theorem inj_map (l : List T) (f : T → V) (hi : Function.Injective f)
    (hd : l.Nodup) : (l.map f).Nodup := by
  apply List.pairwise_map.mpr
  exact List.Pairwise.imp (fun h e => h (hi e)) hd

private def words (pool : List V) : (n : Nat) → List (Fin n → V)
  | 0 => [Fin.elim0]
  | n+1 => pool.flatMap fun a => (words pool n).map (cons a)

private theorem word_member {n : Nat} (pool : List V) (f : Fin n → V) :
    f ∈ words pool n ↔ ∀ i, f i ∈ pool := by
  induction n with
  | zero =>
    have e : f = Fin.elim0 := by funext i; exact Fin.elim0 i
    exact ⟨fun _ i => Fin.elim0 i,fun _ => by simp [words,e]⟩
  | succ n ih =>
    rw [words,List.mem_flatMap]
    constructor
    · rintro ⟨a,ha,h⟩ i
      obtain ⟨g,hg,rfl⟩ := List.mem_map.mp h
      cases i using Fin.cases with
      | zero => exact ha
      | succ i => exact (ih g).mp hg i
    · intro h
      refine ⟨f 0,h 0,List.mem_map.mpr ⟨fun i => f i.succ,
        (ih _).mpr (fun i => h i.succ),?_⟩⟩
      funext i
      cases i using Fin.cases <;> simp [cons]

private def bits : (n : Nat) → List (Label n)
  | 0 => [Fin.elim0]
  | n+1 => (bits n).map (cons false) ++ (bits n).map (cons true)

private theorem bits_size (n : Nat) : (bits n).length = 2^n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [bits,List.length_append,List.length_map,List.length_map,ih,Nat.pow_succ]
    omega

private theorem bits_unique (n : Nat) : (bits n).Nodup := by
  induction n with
  | zero => simp [bits]
  | succ n ih =>
    rw [bits,List.nodup_append]
    have inject (b : Bool) : Function.Injective (@cons Bool n b) :=
      fun _ _ h => (cons_inj h).2
    refine ⟨inj_map _ _ (inject false) ih,inj_map _ _ (inject true) ih,?_⟩
    intro x hx y hy he
    obtain ⟨f,_,rfl⟩ := List.mem_map.mp hx
    obtain ⟨g,_,rfl⟩ := List.mem_map.mp hy
    exact Bool.false_ne_true (cons_inj he).1

private def distinct [DecidableEq T] : List T → List T
  | [] => []
  | a::l => if a ∈ l then distinct l else a::distinct l

private theorem mem_distinct [DecidableEq T] (a : T) (l : List T) :
    a ∈ distinct l ↔ a ∈ l := by
  induction l with
  | nil => rfl
  | cons b l ih =>
    rw [distinct]
    split <;> simp only [List.mem_cons,ih] <;> grind

private theorem unique_distinct [DecidableEq T] (l : List T) : (distinct l).Nodup := by
  induction l with
  | nil => simp [distinct]
  | cons b l ih =>
    rw [distinct]
    split
    · exact ih
    · exact List.nodup_cons.mpr ⟨by rw [mem_distinct]; assumption,ih⟩

private def allFrames (m : Nat) (pool : List V) : List (Frame m V) :=
  (words pool (m+1)).flatMap fun a =>
    (words pool m).map fun b => Sum.elim a b

private theorem allFrames_mem (pool : List V) (f : Frame m V) :
    f ∈ allFrames m pool ↔ ∀ i, f i ∈ pool := by
  unfold allFrames
  rw [List.mem_flatMap]
  constructor
  · rintro ⟨a,ha,h⟩ i
    obtain ⟨b,hb,rfl⟩ := List.mem_map.mp h
    cases i with
    | inl i => exact (word_member pool a).mp ha i
    | inr i => exact (word_member pool b).mp hb i
  · intro h
    refine ⟨fun i => f (.inl i), (word_member _ _).mpr (fun i => h _),
      List.mem_map.mpr ⟨fun i => f (.inr i), (word_member _ _).mpr (fun i => h _),?_⟩⟩
    funext i
    cases i <;> rfl

/-- Every possible filling of the 2m+1 slots by distinct points, exactly once. -/
noncomputable def frames (m : Nat) (pool : List V) : List (Frame m V) := by
  classical
  exact distinct ((allFrames m pool).filter fun f => decide (Function.Injective f))

theorem frames_unique (m : Nat) (pool : List V) : (frames m pool).Nodup := by
  classical
  unfold frames
  exact unique_distinct _

theorem frames_mem (pool : List V) (f : Frame m V) :
    f ∈ frames m pool ↔ (∀ i, f i ∈ pool) ∧ Function.Injective f := by
  classical
  unfold frames
  rw [mem_distinct, List.mem_filter, allFrames_mem, decide_eq_true_eq]

private def swapZero (x i : Centre m) : Centre m :=
  if i = 0 then x else if i = x then 0 else i

private theorem swap_twice (x i : Centre m) : swapZero x (swapZero x i) = i := by
  unfold swapZero
  split <;> split <;> grind

private def swap (x : Centre m) : Slot m → Slot m
  | .inl i => .inl (swapZero x i)
  | .inr i => .inr i

private theorem swap_invol (x : Centre m) (i : Slot m) : swap x (swap x i) = i := by
  cases i <;> simp [swap,swap_twice]

private def toggle (c : Label m) : Slot m → Slot m
  | .inl i => Fin.cases (.inl 0) (fun j => if c j then .inr j else .inl j.succ) i
  | .inr j => if c j then .inl j.succ else .inr j

private theorem toggle_invol (c : Label m) (i : Slot m) : toggle c (toggle c i) = i := by
  cases i with
  | inl i =>
    cases i using Fin.cases with
    | zero => rfl
    | succ j => cases e : c j <;> simp [toggle,e]
  | inr j => cases e : c j <;> simp [toggle,e]

def shuffle (x : Centre m) (c : Label m) (f : Frame m V) : Frame m V :=
  fun i => f (swap x (toggle c i))

private def undo (x : Centre m) (c : Label m) (f : Frame m V) : Frame m V :=
  fun i => f (toggle c (swap x i))

private theorem roundtrip (x : Centre m) (c : Label m) (f : Frame m V) :
    shuffle x c (undo x c f) = f ∧ undo x c (shuffle x c f) = f := by
  constructor <;> funext i <;> simp [shuffle,undo,swap_invol,toggle_invol]

private theorem precompose (pool : List V) (f : Frame m V) (hf : f ∈ frames m pool)
    (g h : Slot m → Slot m) (inv : ∀ i, h (g i) = i) : (fun i => f (g i)) ∈ frames m pool := by
  obtain ⟨p,inj⟩ := (frames_mem pool f).mp hf
  apply (frames_mem _ _).mpr
  refine ⟨fun _ => p _, ?_⟩
  intro i j e
  exact (inv i).symm.trans ((congrArg h (inj e)).trans (inv j))

theorem shuffle_mem (pool : List V) (f : Frame m V) (hf : f ∈ frames m pool)
    (x : Centre m) (c : Label m) : shuffle x c f ∈ frames m pool :=
  precompose pool f hf (fun i => swap x (toggle c i)) (fun i => toggle c (swap x i))
    (by intro i; simp [swap_invol,toggle_invol])

private theorem undo_mem (pool : List V) (f : Frame m V) (hf : f ∈ frames m pool)
    (x : Centre m) (c : Label m) : undo x c f ∈ frames m pool :=
  precompose pool f hf (fun i => toggle c (swap x i)) (fun i => swap x (toggle c i))
    (by intro i; simp [swap_invol,toggle_invol])

private theorem count_map_le (xs : List T) (hd : xs.Nodup) (f : T → T)
    (inject : Function.Injective f) (closed : ∀ x ∈ xs, f x ∈ xs)
    (p q : T → Bool) (keep : ∀ x, p x = true → q (f x) = true) :
    xs.countP p ≤ xs.countP q := by
  have sub : (xs.filter p).map f ⊆ xs.filter q := by
    intro y hy
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hy
    obtain ⟨hx,e⟩ := List.mem_filter.mp hx
    exact List.mem_filter.mpr ⟨closed x hx,keep x e⟩
  have nd : (xs.filter p).Nodup := hd.sublist List.filter_sublist
  have h := (inj_map _ f inject nd).length_le_of_subset sub
  simpa only [List.countP_eq_length_filter,List.length_map] using h

theorem shuffle_count (pool : List V) (x : Centre m) (c : Label m)
    (miss : Frame m V → Bool) :
    ((frames m pool).countP fun f => miss (shuffle x c f)) =
      (frames m pool).countP miss := by
  apply Nat.le_antisymm
  · apply count_map_le _ (frames_unique m pool) (shuffle x c) _
      (fun f hf => shuffle_mem pool f hf x c) _ _ (fun _ e => e)
    intro f g h
    exact (roundtrip x c f).2.symm.trans ((congrArg (undo x c) h).trans (roundtrip x c g).2)
  · apply count_map_le _ (frames_unique m pool) (undo x c) _
      (fun f hf => undo_mem pool f hf x c)
    · intro f h
      simpa only [(roundtrip x c f).1] using h
    · intro f g h
      exact (roundtrip x c f).1.symm.trans ((congrArg (shuffle x c) h).trans (roundtrip x c g).1)

private def colour (x : Centre m) (c : Label m) (y : Centre m) : Bool :=
  Fin.cases false c (swapZero x y)

private theorem slot_ne (x : Centre m) (i : Fin m) : swapZero x i.succ ≠ x := by
  intro h
  have e := swap_twice x i.succ
  rw [h,show swapZero x x = 0 by unfold swapZero; split <;> grind] at e
  exact Fin.succ_ne_zero i e.symm

private theorem get_slot (x y : Centre m) (h : y ≠ x) :
    ∃ i : Fin m, swapZero x i.succ = y := by
  have e : swapZero x y ≠ 0 := by
    intro e
    have t := swap_twice x y
    rw [e,show swapZero x 0 = x by simp [swapZero]] at t
    exact h t.symm
  exact ⟨(swapZero x y).pred e,by rw [Fin.succ_pred,swap_twice]⟩

private theorem distinguish (x : Centre m) (a b : Label m)
    (h : ∀ i ∈ List.finRange (m+1), i ≠ x → colour x a i = colour x b i) : a = b := by
  funext j
  simpa only [colour,swap_twice,Fin.cases_succ] using
    h (swapZero x j.succ) (List.mem_finRange _) (slot_ne x j)

def extra (f : Frame m V) := f (.inl 0)
def left (f : Frame m V) (i : Fin m) := f (.inl i.succ)
def right (f : Frame m V) (i : Fin m) := f (.inr i)

def Cross (f : Frame m V) (y z : V) :=
  (∃ i j : Fin m, left f i = y ∧ right f j = z) ∨
  (∃ i j : Fin m, left f i = z ∧ right f j = y)

theorem extra_shuffle (f : Frame m V) (x : Centre m) (c : Label m) :
    extra (shuffle x c f) = f (.inl x) := by
  simp [extra,shuffle,toggle,swap,swapZero]

theorem crosses (f : Frame m V) (x y z : Centre m) (c : Label m)
    (hxy : x ≠ y) (hxz : x ≠ z) (ne : colour x c y ≠ colour x c z) :
    Cross (shuffle x c f) (f (.inl y)) (f (.inl z)) := by
  obtain ⟨i,rfl⟩ := get_slot x y (Ne.symm hxy)
  obtain ⟨j,rfl⟩ := get_slot x z (Ne.symm hxz)
  simp only [colour,swap_twice,Fin.cases_succ] at ne
  cases hi : c i with
  | false =>
    have hj : c j = true := by cases e : c j <;> grind
    exact .inl ⟨i,j,by simp [left,shuffle,toggle,swap,hi],by simp [right,shuffle,toggle,swap,hj]⟩
  | true =>
    have hj : c j = false := by cases e : c j <;> grind
    exact .inr ⟨j,i,by simp [left,shuffle,toggle,swap,hj],by simp [right,shuffle,toggle,swap,hi]⟩

private def failed (miss : Frame m V → Bool) (f : Frame m V) (x : Centre m) :=
  (bits m).filter fun c => miss (shuffle x c f)

private theorem sum_add (l : List T) (f g : T → Nat) :
    (l.map fun t => f t + g t).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons,List.sum_cons,ih]; omega

private theorem exchange (l : List T) (r : List V) (f : T → V → Nat) :
    (l.map fun x => (r.map (f x)).sum).sum =
      (r.map fun y => (l.map fun x => f x y).sum).sum := by
  induction l with
  | nil =>
    have hz : (r.map fun _ => (0:Nat)).sum = 0 := by induction r <;> simp_all
    simp [hz]
  | cons a l ih =>
    simp only [List.map_cons,List.sum_cons,ih]
    rw [sum_add]

private theorem sum_constant (l : List T) (f : T → Nat) (c : Nat) (he : ∀ x, f x = c) :
    (l.map f).sum = l.length*c := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.map_cons,List.sum_cons,he,ih,List.length_cons,Nat.succ_mul l.length,Nat.add_comm]

private theorem count_indicator (l : List T) (p : T → Bool) :
    (l.map fun x => if p x then 1 else 0).sum = l.countP p := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.map_cons,List.sum_cons,ih,List.countP_cons,Nat.add_comm]

/-- The exact multiplicity of each failed frame is (m+1)·2^m. -/
theorem failure_count (pool : List V) (miss : Frame m V → Bool) :
    ((frames m pool).map fun f =>
      ((List.finRange (m+1)).map fun x => (failed miss f x).length).sum).sum =
      (m+1)*2^m*(frames m pool).countP miss := by
  have fixed (x : Centre m) :
      ((frames m pool).map fun f => (failed miss f x).length).sum =
        2^m * (frames m pool).countP miss := by
    let g := fun f c => if miss (shuffle x c f) then 1 else 0
    have e (f : Frame m V) : (failed miss f x).length = ((bits m).map (g f)).sum := by
      unfold failed g
      rw [count_indicator,List.countP_eq_length_filter]
    simp only [e]
    rw [exchange (frames m pool) (bits m) g]
    apply Eq.trans (sum_constant _ _ ((frames m pool).countP miss) ?_)
    · rw [bits_size]
    · intro c
      unfold g
      rw [count_indicator,shuffle_count]
  rw [exchange (frames m pool) (List.finRange (m+1)) (fun f x => (failed miss f x).length)]
  rw [sum_constant _ _ _ fixed,List.length_finRange,Nat.mul_assoc]

/-- A colouring of each triple, at this fixed eight-point background.
Equal colours force the edge at the opposite extra point to be good. -/
def Triple (pool : List V) (good : V → V → V → Prop) :=
  ∀ x ∈ pool, ∀ y ∈ pool, ∀ z ∈ pool, x ≠ y → x ≠ z → y ≠ z →
    ∃ a b c : Bool, (b = c → good x y z) ∧
      (a = c → good y x z) ∧ (a = b → good z x y)

def NoCross (pool : List V) (good : V → V → V → Prop) (miss : Frame m V → Bool) :=
  ∀ f ∈ frames m pool, miss f = true → ∀ y z, good (extra f) y z → ¬ Cross f y z

noncomputable def batches (pool : List V) (good : V → V → V → Prop)
    (miss : Frame m V → Bool) (ht : Triple pool good) (hn : NoCross pool good miss) :
    CrossBatches m ((m+1)*2^m*(frames m pool).countP miss)
      ((m+1)*2^m*(frames m pool).length) where
  Batch := Frame m V
  Vertex := Centre m
  Choice := Label m
  batches := frames m pool
  centres _ := List.finRange (m+1)
  distinct _ _ := List.nodup_finRange _
  size _ _ := List.length_finRange
  failed := failed miss
  colour _ := colour
  unique _ _ _ _ := (bits_unique m).sublist List.filter_sublist
  sep _ _ x _ a _ b _ := distinguish x a b
  triple := by
    intro f hf x _ y _ z _ hxy hxz hyz
    obtain ⟨mem,inj⟩ := (frames_mem pool f).mp hf
    have ne (i j : Centre m) (e : i ≠ j) : f (.inl i) ≠ f (.inl j) :=
      fun he => e (Sum.inl.inj (inj he))
    obtain ⟨a,b,c,ha,hb,hc⟩ := ht _ (mem (.inl x)) _ (mem (.inl y)) _ (mem (.inl z))
      (ne x y hxy) (ne x z hxz) (ne y z hyz)
    have eq (i j k : Centre m) (hij : i ≠ j) (hik : i ≠ k)
        (g : good (f (.inl i)) (f (.inl j)) (f (.inl k))) :
        ∀ t ∈ failed miss f i, colour i t j = colour i t k := by
      intro t ht
      have miss' := (List.mem_filter.mp ht).2
      have g' : good (extra (shuffle i t f)) (f (.inl j)) (f (.inl k)) := by
        rw [extra_shuffle]
        exact g
      exact Classical.byContradiction fun neq =>
        hn _ (shuffle_mem pool f hf i t) miss' _ _ g' (crosses f i j k t hij hik neq)
    exact ⟨a,b,c,fun e => eq x y z hxy hxz (ha e),
      fun e => eq y x z (Ne.symm hxy) hyz (hb e),
      fun e => eq z x y (Ne.symm hxz) (Ne.symm hyz) (hc e)⟩
  transfer := Nat.le_of_eq (failure_count pool miss).symm
  total := Nat.le_of_eq (by ac_rfl)

theorem shuffle_bound (pool : List V) (good : V → V → V → Prop)
    (miss : Frame m V → Bool) (ht : Triple pool good) (hn : NoCross pool good miss) :
    (m+1)*(frames m pool).countP miss ≤ 6*(frames m pool).length := by
  apply Nat.le_of_mul_le_mul_left _ (show 0 < (m+1)*2^m from
    Nat.mul_pos (by omega) (Nat.pow_pos (by decide)))
  calc
    _ = (m+1)*((m+1)*2^m*(frames m pool).countP miss) := by ac_rfl
    _ ≤ _ := (batches pool good miss ht hn).bound
    _ = _ := by ac_rfl

#print axioms shuffle_count
#print axioms failure_count
#print axioms shuffle_bound

/-! Removing the choice of an extra point.  The canonical order of the
background and nine-set is the order inherited from the ground list. -/

def setSum (vs : List V) (j : Nat) (H : List V → Nat) :=
  ((sets false vs j).map H).sum

private theorem set_cons (a : V) (vs : List V) (j : Nat) (H : List V → Nat) :
    setSum (a::vs) (j+1) H =
      setSum vs (j+1) H + setSum vs j (fun R => H (a::R)) := by
  unfold setSum
  rw [sets,List.map_append,List.sum_append,List.map_map]
  rfl

private theorem zero_size (vs : List V) (H : List V → Nat) : setSum vs 0 H = H [] := by
  simp [setSum,sets]

variable [DecidableEq V]

def outside (vs R : List V) := vs.filter fun i => decide (i ∉ R)

def insertPoint (vs R : List V) (x : V) :=
  vs.filter fun i => decide (i = x ∨ i ∈ R)

private theorem recover (vs R : List V) (hd : vs.Nodup) (sub : R.Sublist vs)
    (x : V) (hx : x ∉ vs) : insertPoint vs R x = R := by
  let p := fun i => decide (i = x ∨ i ∈ R)
  have little := sub.filter p
  rw [List.filter_eq_self.mpr (fun b hb => by simp [p,hb])] at little
  have nd : (vs.filter p).Nodup := hd.sublist List.filter_sublist
  have back : vs.filter p ⊆ R := by
    intro b hb
    obtain ⟨hm,hs⟩ := List.mem_filter.mp hb
    exact (of_decide_eq_true hs).resolve_left (fun h => hx (h ▸ hm))
  exact (little.eq_of_length (Nat.le_antisymm little.length_le (nd.length_le_of_subset back))).symm

def pointed (vs : List V) (H : List V → Nat) (R : List V) :=
  ((outside vs R).map fun x => H (insertPoint vs R x)).sum

private theorem point_out (a : V) (vs R : List V) (H : List V → Nat)
    (ha : a ∉ vs) (hd : vs.Nodup) (sub : R.Sublist vs) :
    pointed (a::vs) H R = H (a::R) + pointed vs H R := by
  have h : a ∉ R := fun he => ha (sub.subset he)
  have e : outside (a::vs) R = a::outside vs R := by simp [outside,h]
  have i : insertPoint (a::vs) R a = a::R := by
    have b := recover vs R hd sub a ha
    unfold insertPoint at *
    rw [List.filter_cons,ite_eq_left (by simp),b]
  have m : ((outside vs R).map fun x => H (insertPoint (a::vs) R x)) =
      ((outside vs R).map fun x => H (insertPoint vs R x)) := by
    apply List.map_congr_left
    intro x hx
    have hax : a ≠ x := fun e => ha (e.symm ▸ (List.mem_filter.mp hx).1)
    simp [insertPoint,h,hax]
  unfold pointed
  rw [e,List.map_cons,List.sum_cons,i,m]

private theorem point_in (a : V) (vs R : List V) (H : List V → Nat) (ha : a ∉ vs) :
    pointed (a::vs) H (a::R) = pointed vs (fun s => H (a::s)) R := by
  have e : outside (a::vs) (a::R) = outside vs R := by
    unfold outside
    rw [List.filter_cons,ite_eq_right (by simp)]
    apply List.filter_congr
    intro x hx
    have hxa : x ≠ a := fun h => ha (h ▸ hx)
    simp [hxa]
  have ei (x : V) : insertPoint (a::vs) (a::R) x = a::insertPoint vs R x := by
    unfold insertPoint
    rw [List.filter_cons,ite_eq_left (by simp)]
    congr 1
    apply List.filter_congr
    intro b hb
    have hba : b ≠ a := fun h => ha (h ▸ hb)
    simp [hba]
  simp only [pointed,e,ei]

/-- Each (j+1)-set is counted once for each of its j+1 possible roots. -/
theorem pointed_sum (vs : List V) (hd : vs.Nodup) (j : Nat) (H : List V → Nat) :
    setSum vs j (pointed vs H) = (j+1) * setSum vs (j+1) H := by
  induction vs generalizing j H with
  | nil => cases j <;> simp [setSum,sets,pointed,outside]
  | cons a l ih =>
    obtain ⟨ha,hn⟩ := List.nodup_cons.mp hd
    have out (d : Nat) :
        setSum l d (pointed (a::l) H) = setSum l d (fun s => H (a::s)) +
          (d+1)*setSum l (d+1) H := by
      have e : (sets false l d).map (pointed (a::l) H) =
          (sets false l d).map (fun R => H (a::R) + pointed l H R) :=
        List.map_congr_left fun R h => point_out a l R H ha hn ((sets_mem _ _ _ _).mp h).1
      rw [← ih hn d H]
      unfold setSum
      rw [e,sum_add]
    cases j with
    | zero =>
      rw [zero_size,set_cons,zero_size,point_out a l [] H ha hn (by simp)]
      have e := ih hn 0 H
      rw [zero_size] at e
      omega
    | succ j =>
      have inside :
          setSum l j (fun s => pointed (a::l) H (a::s)) =
          setSum l j (pointed l (fun s => H (a::s))) := by simp only [point_in a l _ H ha]
      rw [set_cons,set_cons,out,inside,ih hn j (fun s => H (a::s)),Nat.mul_add]
      rw [Nat.succ_mul (j+1) (setSum l (j+1) (fun s => H (a::s)))]
      omega

#print axioms pointed_sum

/-! The common trial list consists of the two ordered groups with the
extra point forgotten. The list is independent of the background. -/
abbrev Team (m : Nat) (V : Type) := Fin m → V × V

def project (f : Frame m V) : Team m V := fun i => (left f i,right f i)

def marks (q : Team m V) : List V :=
  List.ofFn (fun i => (q i).1) ++ List.ofFn (fun i => (q i).2)

omit [DecidableEq V] in
theorem marks_size (q : Team m V) : (marks q).length = 2*m := by
  simp [marks]; omega

noncomputable def teams (m : Nat) (vs : List V) : List (Team m V) := by
  classical
  exact distinct ((frames m vs).map project)

omit [DecidableEq V] in
theorem teams_mem (vs : List V) (q : Team m V) :
    q ∈ teams m vs ↔ ∃ f ∈ frames m vs, project f = q := by
  classical
  unfold teams
  rw [mem_distinct,List.mem_map]

omit [DecidableEq V] in
theorem teams_unique (m : Nat) (vs : List V) : (teams m vs).Nodup := by
  classical
  unfold teams
  exact unique_distinct _

omit [DecidableEq V] in
theorem teams_positive (m : Nat) (vs : List V) (hd : vs.Nodup) (hk : 2*m+1 ≤ vs.length) :
    0 < (teams m vs).length := by
  let index : Slot m → Nat := Sum.elim Fin.val (fun j => (m+1)+j.val)
  have small (i : Slot m) : index i < vs.length := by
    cases i <;> simp only [index,Sum.elim_inl,Sum.elim_inr] <;> omega
  have inject : Function.Injective index := by
    intro i j e
    cases i <;> cases j <;> simp only [index,Sum.elim_inl,Sum.elim_inr] at e
    · exact congrArg Sum.inl (Fin.ext e)
    · omega
    · omega
    · exact congrArg Sum.inr (Fin.ext (by omega))
  let f : Frame m V := fun i => vs[index i]'(small i)
  have hf : f ∈ frames m vs := by
    apply (frames_mem _ _).mpr
    refine ⟨fun i => List.getElem_mem (small i),?_⟩
    intro i j e
    have sep := List.pairwise_iff_getElem.mp hd
    have h₁ : ¬ index i < index j := fun lt => sep _ _ (small i) (small j) lt e
    have h₂ : ¬ index j < index i := fun lt => sep _ _ (small j) (small i) lt e.symm
    exact inject (by omega)
  exact List.length_pos_of_mem ((teams_mem vs (project f)).mpr ⟨f,hf,rfl⟩)

private def fill (q : Team m V) (x : V) : Frame m V
  | .inl i => Fin.cases x (fun j => (q j).1) i
  | .inr i => (q i).2

omit [DecidableEq V] in
private theorem fill_q (q : Team m V) (x : V) : project (fill q x) = q := by
  funext i
  simp [project,left,right,fill]

omit [DecidableEq V] in
private theorem fill_f (f : Frame m V) : fill (project f) (extra f) = f := by
  funext i
  cases i with
  | inr i => rfl
  | inl i => cases i using Fin.cases <;> simp [fill,project,left,extra]

private noncomputable def table (m : Nat) (vs R : List V) :=
  (teams m vs).flatMap fun q => (outside vs R).map (fill q)

private theorem table_mem (vs R : List V) (f : Frame m V) :
    f ∈ table m vs R ↔ project f ∈ teams m vs ∧ extra f ∈ outside vs R := by
  rw [table,List.mem_flatMap]
  constructor
  · rintro ⟨q,hq,h⟩
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp h
    rw [fill_q]
    exact ⟨hq,hx⟩
  · rintro ⟨hq,hx⟩
    exact ⟨project f,hq,List.mem_map.mpr ⟨extra f,hx,fill_f f⟩⟩

private theorem table_unique (m : Nat) (vs R : List V) (hd : vs.Nodup) :
    (table m vs R).Nodup := by
  have nd : (outside vs R).Nodup := hd.sublist List.filter_sublist
  unfold table
  have hl := teams_unique m vs
  generalize teams m vs = qs at hl ⊢
  induction qs with
  | nil => simp
  | cons q qs ih =>
    obtain ⟨hne,hq⟩ := List.nodup_cons.mp hl
    have inj : Function.Injective (fill q) := fun x y e => congrArg extra e
    rw [List.flatMap_cons,List.nodup_append]
    refine ⟨inj_map _ _ inj nd,ih hq,?_⟩
    intro f hf g hg eq
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp hf
    obtain ⟨p,hp,h⟩ := List.mem_flatMap.mp hg
    obtain ⟨y,_,rfl⟩ := List.mem_map.mp h
    have u := congrArg project eq
    rw [fill_q,fill_q] at u
    exact hne (u.symm ▸ hp)

private theorem table_contains (m : Nat) (vs R : List V) :
    frames m (outside vs R) ⊆ table m vs R := by
  intro f hf
  obtain ⟨hm,hi⟩ := (frames_mem _ _).mp hf
  apply (table_mem _ _ _).mpr
  refine ⟨(teams_mem vs _).mpr ⟨f,(frames_mem _ _).mpr ⟨?_,hi⟩,rfl⟩, hm _⟩
  exact fun i => (List.mem_filter.mp (hm i)).1

omit [DecidableEq V] in
private theorem other_mark (f : Frame m V) (i : Slot m) (e : i ≠ .inl 0) :
    f i ∈ marks (project f) := by
  rw [marks,List.mem_append,List.mem_ofFn,List.mem_ofFn]
  cases i with
  | inr i => exact .inr ⟨i,rfl⟩
  | inl i =>
    cases i using Fin.cases with
    | zero => exact False.elim (e rfl)
    | succ j => exact .inl ⟨j,rfl⟩

omit [DecidableEq V] in
private theorem other_eq (f g : Frame m V) (eq : project f = project g)
    (i : Slot m) (e : i ≠ .inl 0) : f i = g i := by
  cases i with
  | inr i => exact congrArg Prod.snd (congrFun eq i)
  | inl i =>
    cases i using Fin.cases with
    | zero => exact False.elim (e rfl)
    | succ j => exact congrArg Prod.fst (congrFun eq j)

def failRow (hit : Team m V → List V → Bool) (q : Team m V) (s : List V) : Bool :=
  !((marks q).any fun i => decide (i ∈ s)) && !(hit q s)

def missFrame (vs R : List V) (hit : Team m V → List V → Bool) (f : Frame m V) : Bool :=
  failRow hit (project f) (insertPoint vs R (extra f))

private theorem table_failed (vs R : List V) (hit : Team m V → List V → Bool)
    (f : Frame m V) (hf : f ∈ table m vs R) (hm : missFrame vs R hit f = true) :
    f ∈ frames m (outside vs R) := by
  obtain ⟨hq,hx⟩ := (table_mem vs R f).mp hf
  obtain ⟨g,hg,e⟩ := (teams_mem vs _).mp hq
  obtain ⟨mem,inj⟩ := (frames_mem vs g).mp hg
  have hfree : ∀ u ∈ marks (project f), u ∉ insertPoint vs R (extra f) := by
    simp only [missFrame,failRow,Bool.and_eq_true,Bool.not_eq_true',
      List.any_eq_false,decide_eq_true_eq] at hm
    exact hm.1
  have hmark (i : Slot m) (hi : i ≠ .inl 0) :
      f i ∈ outside vs R ∧ f i ≠ extra f := by
    have h₀ : f i ∈ vs := by rw [← other_eq g f e i hi]; exact mem i
    have h₁ := hfree _ (other_mark f i hi)
    have h₂ : ¬ (f i = extra f ∨ f i ∈ R) :=
      fun h => h₁ (List.mem_filter.mpr ⟨h₀,decide_eq_true h⟩)
    exact ⟨List.mem_filter.mpr ⟨h₀,decide_eq_true (fun h => h₂ (.inr h))⟩,
      fun h => h₂ (.inl h)⟩
  apply (frames_mem _ _).mpr
  constructor
  · intro i
    by_cases hi : i = .inl 0
    · subst i; exact hx
    · exact (hmark i hi).1
  · intro i j eq
    by_cases hi : i = .inl 0
    · subst i
      by_cases hj : j = .inl 0
      · exact hj.symm
      · exact False.elim ((hmark j hj).2 eq.symm)
    by_cases hj : j = .inl 0
    · subst j; exact False.elim ((hmark i hi).2 eq)
    exact inj ((other_eq g f e i hi).trans (eq.trans (other_eq g f e j hj).symm))

private theorem failure_same (vs R : List V) (hd : vs.Nodup)
    (hit : Team m V → List V → Bool) :
    (table m vs R).countP (missFrame vs R hit) =
      (frames m (outside vs R)).countP (missFrame vs R hit) := by
  let test := missFrame vs R hit
  rw [List.countP_eq_length_filter,List.countP_eq_length_filter]
  have a : ((table m vs R).filter test).Nodup :=
    (table_unique m vs R hd).sublist List.filter_sublist
  have b : ((frames m (outside vs R)).filter test).Nodup :=
    (frames_unique _ _).sublist List.filter_sublist
  apply Nat.le_antisymm
  · apply a.length_le_of_subset
    intro f hf
    obtain ⟨e,t⟩ := List.mem_filter.mp hf
    exact List.mem_filter.mpr ⟨table_failed vs R hit f e t,t⟩
  · apply b.length_le_of_subset
    intro f hf
    obtain ⟨e,t⟩ := List.mem_filter.mp hf
    exact List.mem_filter.mpr ⟨table_contains m vs R e,t⟩

private theorem map_scale (l : List T) (h : T → Nat) (a : Nat) :
    (l.map fun x => a*h x).sum = a*(l.map h).sum := by
  induction l with
  | nil => simp
  | cons x l ih => rw [List.map_cons,List.sum_cons,List.map_cons,List.sum_cons,ih,Nat.mul_add]

private def rowWeight (hit : Team m V → List V → Bool) (q : Team m V) (s : List V) : Nat :=
  if failRow hit q s then 1 else 0

private theorem table_count (vs R : List V) (hit : Team m V → List V → Bool) :
    (table m vs R).countP (missFrame vs R hit) =
      ((teams m vs).map fun q => pointed vs (rowWeight hit q) R).sum := by
  rw [table,List.countP_flatMap]
  congr 1
  apply List.map_congr_left
  intro q _
  simp only [Function.comp_apply,List.countP_map,pointed,rowWeight]
  rw [count_indicator]
  apply List.countP_congr
  intro x _
  simp only [Function.comp_apply,missFrame,fill_q]
  rfl

private theorem table_size (m : Nat) (vs R : List V) :
    (table m vs R).length =
      (teams m vs).length * pointed vs (fun _ => 1) R := by
  rw [table,List.length_flatMap]
  refine sum_constant _ _ _ ?_
  intro q
  rw [List.length_map,pointed,sum_constant _ _ 1 (fun _ => rfl),Nat.mul_one]

/-- A missed nine-set for a given ordered marker pair occurs once for
each of its nine choices of the extra point, with no further multiplicity. -/
theorem root_count (vs : List V) (hd : vs.Nodup) (hit : Team m V → List V → Bool) :
    setSum vs 8 (fun R =>
      (frames m (outside vs R)).countP (missFrame vs R hit)) =
      9*((teams m vs).map fun q => missedRows vs (marks q) (hit q)).sum := by
  simp only [← failure_same vs _ hd,table_count]
  unfold setSum
  rw [exchange (sets false vs 8) (teams m vs)
    (fun R q => pointed vs (rowWeight hit q) R),← map_scale]
  congr 1
  apply List.map_congr_left
  intro q _
  have h := pointed_sum vs hd 8 (rowWeight hit q)
  unfold setSum at h
  rw [h]
  unfold rowWeight
  rw [count_indicator]
  rfl

theorem root_mass (m : Nat) (vs : List V) (hd : vs.Nodup) :
    setSum vs 8 (fun R => (frames m (outside vs R)).length) ≤
      9*((teams m vs).length * binom vs.length 9) := by
  have first (rs : List (List V)) :
      (rs.map fun R => (frames m (outside vs R)).length).sum ≤
      (rs.map fun R => (table m vs R).length).sum := by
    induction rs with
    | nil => exact Nat.le_refl _
    | cons R rs ih =>
      simp only [List.map_cons,List.sum_cons]
      exact Nat.add_le_add ((frames_unique m _).length_le_of_subset (table_contains m vs R)) ih
  refine Nat.le_trans (first (sets false vs 8)) (Nat.le_of_eq ?_)
  simp only [table_size]
  rw [map_scale]
  have h := pointed_sum vs hd 8 (fun _ => 1)
  unfold setSum at h
  rw [h, sum_constant _ _ 1 (fun _ => rfl), Nat.mul_one,sets_length]
  change (teams m vs).length * (9*binom vs.length 9) = _
  ac_rfl

private theorem sum_bound (l : List T) (f g : T → Nat) (a b : Nat)
    (h : ∀ x ∈ l, a*f x ≤ b*g x) : a*(l.map f).sum ≤ b*(l.map g).sum := by
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons,List.sum_cons,Nat.mul_add]
    exact Nat.add_le_add (h x (by simp)) (ih (fun y hy => h y (by simp [hy])))

/-- The two inputs are pointwise combinatorial facts. The probability and
all distribution changes have been eliminated. This is precisely the last
hypothesis of marker_bound on the canonical ordered marker list. -/
theorem marker_misses (vs : List V) (hd : vs.Nodup)
    (hit : Team m V → List V → Bool) (good : List V → V → V → V → Prop)
    (tri : ∀ R ∈ sets false vs 8, Triple (outside vs R) (good R))
    (cross : ∀ R ∈ sets false vs 8,
      NoCross (outside vs R) (good R) (missFrame vs R hit)) :
    (m+1)*((teams m vs).map fun q => missedRows vs (marks q) (hit q)).sum ≤
      6*((teams m vs).length * binom vs.length 9) := by
  have localBound (R : List V) (hR : R ∈ sets false vs 8) :=
    shuffle_bound (outside vs R) (good R) (missFrame vs R hit) (tri R hR) (cross R hR)
  have total := sum_bound (sets false vs 8)
    (fun R => (frames m (outside vs R)).countP (missFrame vs R hit))
    (fun R => (frames m (outside vs R)).length) (m+1) 6 localBound
  apply Nat.le_of_mul_le_mul_left _ (show 0 < 9 by decide)
  rw [Nat.mul_left_comm 9 (m+1), ← root_count vs hd hit,
      Nat.mul_left_comm 9 6]
  exact Nat.le_trans total (Nat.mul_le_mul_left _ (root_mass m vs hd))

theorem shuffled_bound {C s : Nat} (vs : List V) (hd : vs.Nodup)
    (positive : 0 < (teams m vs).length)
    (hit : Team m V → List V → Bool) (good : List V → V → V → V → Prop)
    (tri : ∀ R ∈ sets false vs 8, Triple (outside vs R) (good R))
    (cross : ∀ R ∈ sets false vs 8,
      NoCross (outside vs R) (good R) (missFrame vs R hit))
    (x y : Team m V → Nat)
    (L : SideLoss vs.length m C s (teams m vs) x)
    (R : SideLoss vs.length m C s (teams m vs) y)
    (rank : ∀ t ∈ teams m vs, hitRows vs (marks t) (hit t) ≤ 2*s + (x t + y t)) :
    (m+1)*vs.length*(vs.length-m)*binom vs.length 9 ≤
      (18*m*(m+1)+7*vs.length)*(vs.length-m)*binom vs.length 9 +
      (m+1)*vs.length*(2*(vs.length-m)+20*C*m*m)*s :=
  marker_bound vs hd _ positive marks (fun t _ => Nat.le_of_eq (marks_size t))
    hit x y L R rank (marker_misses vs hd hit good tri cross)

#print axioms root_count
#print axioms teams_positive
#print axioms root_mass
#print axioms marker_misses
#print axioms shuffled_bound
end RKFLimit.Average.Shuffle
