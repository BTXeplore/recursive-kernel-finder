import MarkerClean

/-!
One set of lifted vectors for all pairs of marks. The map T adds two
marks to a background S. Only the explicitly validated indices are used.
-/
namespace RKFLimit.Marker
open LocalBlocks (Integral Residue)
variable {α Row V β : Type}

section Common
variable {I : Type}

def push (f : I → α) (u : Combination I) : Combination α :=
  u.map (fun t => (t.1,f t.2))

def expansion (A : List V) (P : V → I → α) (u : Combination I) : Combination α :=
  A.flatMap fun a => push (P a) u

def sumQ (l : Combination α) (v : α → Rat) : Rat :=
  (l.map fun t => (t.1 : Rat) * v t.2).sum

theorem sumQ_push (f : I → α) (u : Combination I) (v : α → Rat) :
    sumQ (push f u) v = sumQ u (fun i => v (f i)) := by
  simp only [sumQ,push,List.map_map,Function.comp_def]

theorem sumZ_push (f : I → α) (u : Combination I) (v : α → Int) :
    sumZ (push f u) v = sumZ u (fun i => v (f i)) := by
  simp only [sumZ,push,List.map_map,Function.comp_def]

theorem sumQ_add (l : Combination α) (f g : α → Rat) :
    sumQ l (fun i => f i + g i) = sumQ l f + sumQ l g := by
  induction l <;> simp only [sumQ,List.map_cons,List.sum_cons,List.map_nil,List.sum_nil] at * <;>
    grind

theorem sumQ_append (l r : Combination α) (v : α → Rat) :
    sumQ (l ++ r) v = sumQ l v + sumQ r v := by
  induction l with
  | nil => simp [sumQ,Rat.zero_add]
  | cons a l ih =>
    simp only [sumQ,List.cons_append,List.map_cons,List.sum_cons] at *
    grind

theorem sumZ_append (l r : Combination α) (v : α → Int) :
    sumZ (l ++ r) v = sumZ l v + sumZ r v := by
  simp only [sumZ,List.map_append,List.sum_append]

theorem sumQ_expansion [DecidableEq V] {A : List V} {a : V}
    (ha : a ∈ A) (P : V → I → α) (u : Combination I) (f : α → Rat) :
    sumQ (expansion A P u) f =
      sumQ u (fun i => f (P a i)) + sumQ (expansion (A.erase a) P u) f := by
  induction A with
  | nil => contradiction
  | cons b A ih =>
    by_cases e : b=a
    · subst b
      rw [List.erase_cons_head]
      exact (sumQ_append _ _ _).trans (congrArg (fun n => n + sumQ (expansion A P u) f)
        (sumQ_push (P a) u f))
    · have hm : a ∈ A := (List.mem_cons.mp ha).resolve_left (Ne.symm e)
      rw [List.erase_cons_tail (by simp [e])]
      change sumQ (push (P b) u ++ expansion A P u) f =
        _ + sumQ (push (P b) u ++ expansion (A.erase a) P u) f
      rw [sumQ_append,sumQ_append,ih hm]
      grind

theorem sumZ_expansion [DecidableEq V] {A : List V} {a : V}
    (ha : a ∈ A) (P : V → I → α) (u : Combination I) (f : α → Int) :
    sumZ (expansion A P u) f =
      sumZ u (fun i => f (P a i)) + sumZ (expansion (A.erase a) P u) f := by
  induction A with
  | nil => contradiction
  | cons b A ih =>
    by_cases e : b=a
    · subst b
      rw [List.erase_cons_head]
      exact (sumZ_append _ _ _).trans (congrArg (fun n => n + sumZ (expansion A P u) f)
        (sumZ_push (P a) u f))
    · have hm : a ∈ A := (List.mem_cons.mp ha).resolve_left (Ne.symm e)
      rw [List.erase_cons_tail (by simp [e])]
      change sumZ (push (P b) u ++ expansion A P u) f =
        _ + sumZ (push (P b) u ++ expansion (A.erase a) P u) f
      rw [sumZ_append,sumZ_append,ih hm]
      grind

theorem push_cross (ρ : I → Row) (hinj : ∀ i j, ρ i = ρ j → i=j)
    {i j : I} {u v : Combination I} (hc : CrossFree i j u v) :
    CrossFree (ρ i) (ρ j) (push ρ u) (push ρ v) := by
  constructor
  · intro t ht
    obtain ⟨t,ht,rfl⟩ := List.mem_map.mp ht
    exact fun e => hc.1 t (by assumption) (hinj _ _ e)
  · intro s hs
    obtain ⟨s,hs,rfl⟩ := List.mem_map.mp hs
    refine ⟨fun e => (hc.2 s (by assumption)).1 (hinj _ _ e),?_⟩
    intro t ht
    obtain ⟨t,ht,rfl⟩ := List.mem_map.mp ht
    exact fun e => (hc.2 s (by assumption)).2 t (by assumption) (hinj _ _ e)

/-- X or Y before a particular edge has been chosen. The same coefficients
multiply every marker copy of the base row, and twice the base row itself. -/
def commonForm (S : I → α) (P : V → I → α) (A : List V) (u : Combination I)
    (L : Combination α) : Form α where
  act v := sumQ u (fun i => 2 * v (S i)) + sumQ (expansion A P u ++ L) v
  lin := by
    intro c f g
    have aux (l : Combination α) :
        sumQ l (fun i => c * f i + g i) = c * sumQ l f + sumQ l g := by
      induction l <;> simp only [sumQ,List.map_cons,List.sum_cons,List.map_nil,List.sum_nil] at * <;>
        grind
    have aux' : sumQ u (fun i => 2 * (c * f (S i) + g (S i))) =
        c * sumQ u (fun i => 2 * f (S i)) + sumQ u (fun i => 2 * g (S i)) := by
      induction u <;> simp only [sumQ,List.map_cons,List.sum_cons,List.map_nil,List.sum_nil] at * <;>
        grind
    rw [aux,aux']
    grind



theorem sumQ_congr {l : Combination α} {f g : α → Rat}
    (h : ∀ i ∈ l, f i.2 = g i.2) : sumQ l f = sumQ l g := by
  apply congrArg List.sum
  apply List.map_congr_left
  intro t ht
  rw [h t ht]

variable [DecidableEq α] [DecidableEq Row] [DecidableEq V]

structure Geometry (K : Family α Row V) (A B : List V) (I : Type) where
  S : I → α
  P : V → I → α
  T : V → V → I → Row
  valid : I → Prop
  nodupA : A.Nodup
  nodupB : B.Nodup
  separate : ∀ a ∈ A, ∀ b ∈ B, a ≠ b
  injective : ∀ i j, valid i → valid j → S i = S j → i=j
  mark : ∀ a ∈ A, ∀ b ∈ B, ∀ i, valid i →
    K.inc (T a b i) a ∧ K.inc (T a b i) b ∧
    K.erase b (T a b i) = P a i ∧ K.erase a (T a b i) = P b i ∧
    K.del a (P a i) = S i

namespace Geometry
variable {K : Family α Row V} {A B : List V}
variable (g : Geometry K A B I)

def Good (u : Combination I) := ∀ i ∈ u, g.valid i.2

def Free (K : Family α Row V) (A B : List V) (l : Combination α) := ∀ z ∈ l,
  K.weight z.2 = 10 ∧ (∀ a ∈ A, K.has z.2 a = false) ∧ (∀ b ∈ B, K.has z.2 b = false)

def x (u : Combination I) (L : Combination α) := commonForm g.S g.P A u L
def y (v : Combination I) (R : Combination α) := commonForm g.S g.P B v R

variable {a b : V} {u v : Combination I} {L R : Combination α}

theorem t_inj (ha : a ∈ A) (hb : b ∈ B) {i j : I} (hi : g.valid i) (hj : g.valid j)
    (e : g.T a b i = g.T a b j) : i=j := by
  obtain ⟨_,_,pi,_,si⟩ := g.mark a ha b hb i hi
  obtain ⟨_,_,pj,_,sj⟩ := g.mark a ha b hb j hj
  apply g.injective i j hi hj
  rw [← si,← sj,← pi,← pj,e]

theorem support (ha : a ∈ A) (hb : b ∈ B) (hu : g.Good u) :
    SupportedRows K a b (push (g.T a b) u) := by
  intro r hr
  obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hr
  obtain ⟨e,f,_⟩ := g.mark a ha b hb i.2 (hu i hi)
  exact ⟨e,f⟩

theorem base_free (ha : a ∈ A) (hb : b ∈ B) {i : I} (hi : g.valid i) :
    K.has (g.S i) a = false ∧ K.has (g.S i) b = false := by
  obtain ⟨sa,sb,ep,_,es⟩ := g.mark a ha b hb i hi
  have hp : K.has (g.P a i) a := by
    rw [← ep]; exact K.hitP (g.separate a ha b hb) sa sb
  have hp' : K.has (g.P a i) b = false := by
    rw [← ep]; simp [K.hasErase sb]
  rw [← es,K.hasDel hp,K.hasDel hp]
  simp [hp']

theorem otherA (ha : a ∈ A) (hb : b ∈ B) {i : I} (hi : g.valid i)
    {c : V} (hc : c ∈ A.erase a) : Outside K a b (g.P c i) := by
  obtain ⟨ne,cm⟩ := g.nodupA.mem_erase_iff.mp hc
  obtain ⟨sc,sb,ep,_,es⟩ := g.mark c cm b hb i hi
  have hp : K.has (g.P c i) c := by
    rw [← ep]; exact K.hitP (g.separate c cm b hb) sc sb
  have e := (g.base_free ha hb hi).1
  rw [← es,K.hasDel hp,ite_eq_right (Ne.symm ne)] at e
  refine ⟨?_,e,?_⟩
  · rw [← ep]; exact K.wtErase sb
  · rw [← ep]; simp [K.hasErase sb]

theorem otherB (ha : a ∈ A) (hb : b ∈ B) {i : I} (hi : g.valid i)
    {c : V} (hc : c ∈ B.erase b) : Outside K a b (g.P c i) := by
  obtain ⟨ne,cm⟩ := g.nodupB.mem_erase_iff.mp hc
  obtain ⟨sa,sc,ep,eq,es⟩ := g.mark a ha c cm i hi
  have hq : K.has (g.P c i) c := by
    rw [← eq]; exact K.hitQ (g.separate a ha c cm) sa sc
  have ec : K.del c (g.P c i) = g.S i := by
    rw [← es,← ep,← eq]
    exact (K.erase_both (g.separate a ha c cm) sa sc).symm
  have e := (g.base_free ha hb hi).2
  rw [← ec,K.hasDel hq,ite_eq_right (Ne.symm ne)] at e
  refine ⟨?_,?_,e⟩
  · rw [← eq]; exact K.wtErase sa
  · rw [← eq]; simp [K.hasErase sa]


theorem suppA (ha : a ∈ A) (hb : b ∈ B) (hu : g.Good u) (hL : Free K A B L) :
    SupportedZ K a b (expansion (A.erase a) g.P u ++ L) := by
  intro z hz
  rcases List.mem_append.mp hz with hz|hz
  · obtain ⟨c,hc,hz'⟩ := List.mem_flatMap.mp hz
    obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hz'
    exact g.otherA ha hb (hu i hi) hc
  · obtain ⟨hw,h₁,h₂⟩ := hL z hz
    exact ⟨hw,h₁ a ha,h₂ b hb⟩

theorem suppB (ha : a ∈ A) (hb : b ∈ B) (hv : g.Good v) (hR : Free K A B R) :
    SupportedZ K a b (expansion (B.erase b) g.P v ++ R) := by
  intro z hz
  rcases List.mem_append.mp hz with hz|hz
  · obtain ⟨c,hc,hz'⟩ := List.mem_flatMap.mp hz
    obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hz'
    exact g.otherB ha hb (hv i hi) hc
  · obtain ⟨hw,h₁,h₂⟩ := hR z hz
    exact ⟨hw,h₁ a ha,h₂ b hb⟩

theorem splitX (ha : a ∈ A) (hb : b ∈ B) (hu : g.Good u) (L : Combination α) :
    g.x u L = liftedLeft K a b (push (g.T a b) u) (expansion (A.erase a) g.P u ++ L) := by
  apply form_ext
  intro f
  rw [liftedLeft,augment_act,superpose_act]
  change sumQ u (fun i => 2 * f (g.S i)) + sumQ (expansion A g.P u ++ L) f =
    sumQ (push (g.T a b) u) (fun s => (left K a b s).act f) +
      sumQ (expansion (A.erase a) g.P u ++ L) f
  have e : sumQ u (fun i => (left K a b (g.T a b i)).act f) =
      sumQ u (fun i => f (g.P a i) + 2 * f (g.S i)) := by
    apply sumQ_congr
    intro i hi
    obtain ⟨_,_,ep,_,es⟩ := g.mark a ha b hb i.2 (hu i hi)
    rw [left_act,ep,es]
  rw [sumQ_push,e,sumQ_add,sumQ_append,sumQ_append,sumQ_expansion ha]
  grind

theorem splitY (ha : a ∈ A) (hb : b ∈ B) (hv : g.Good v) (R : Combination α) :
    g.y v R = liftedRight K a b (push (g.T a b) v) (expansion (B.erase b) g.P v ++ R) := by
  apply form_ext
  intro f
  rw [liftedRight,augment_act,superpose_act]
  change sumQ v (fun i => 2 * f (g.S i)) + sumQ (expansion B g.P v ++ R) f =
    sumQ (push (g.T a b) v) (fun s => (right K a b s).act f) +
      sumQ (expansion (B.erase b) g.P v ++ R) f
  have e : sumQ v (fun i => (right K a b (g.T a b i)).act f) =
      sumQ v (fun i => f (g.P b i) + 2 * f (g.S i)) := by
    apply sumQ_congr
    intro i hi
    obtain ⟨_,_,ep,eq,es⟩ := g.mark a ha b hb i.2 (hv i hi)
    rw [right_act,ep,eq,es]
  rw [sumQ_push,e,sumQ_add,sumQ_append,sumQ_append,sumQ_expansion hb]
  grind

/-- Each kernel condition is common to the entire opposite marker group.
Only rows of the indicated ten-set layer are tested. -/
def KernelX (E : V → Integral α) (u : Combination I) (L : Combination α) :=
  ∀ b ∈ B, ∀ t, K.weight t = 10 → K.has t b = false →
    (2:Int) ∣ sumZ (expansion A g.P u ++ L) (fun z => E b z t)

def KernelY (E : V → Integral α) (v : Combination I) (R : Combination α) :=
  ∀ a ∈ A, ∀ s, K.weight s = 10 → K.has s a = false →
    (2:Int) ∣ sumZ (expansion B g.P v ++ R) (fun z => E a s z)

theorem useX {E : V → Integral α} (ha : a ∈ A) (hb : b ∈ B)
    (hu : g.Good u) (hx : g.KernelX E u L) {t : Row} (ht : K.inc t b) :
    (2:Int) ∣ leftPair K E b (push (g.T a b) u) (expansion (A.erase a) g.P u ++ L) t := by
  have h := hx b hb (K.erase b t) (K.wtErase ht) (by simp [K.hasErase ht])
  have e : sumZ u (fun i => E b (K.erase b (g.T a b i)) (K.erase b t)) =
      sumZ u (fun i => E b (g.P a i) (K.erase b t)) := by
    apply sumZ_congr
    intro i hi
    rw [(g.mark a ha b hb i.2 (hu i hi)).2.2.1]
  rw [sumZ_append,sumZ_expansion ha,Int.add_assoc] at h
  rw [leftPair,sumZ_push,e,sumZ_append]
  exact h

theorem useY {E : V → Integral α} (ha : a ∈ A) (hb : b ∈ B)
    (hv : g.Good v) (hy : g.KernelY E v R) {s : Row} (hs : K.inc s a) :
    (2:Int) ∣ rightPair K E a (push (g.T a b) v) (expansion (B.erase b) g.P v ++ R) s := by
  have h := hy a ha (K.erase a s) (K.wtErase hs) (by simp [K.hasErase hs])
  have e : sumZ v (fun j => E a (K.erase a s) (K.erase a (g.T a b j))) =
      sumZ v (fun j => E a (K.erase a s) (g.P b j)) := by
    apply sumZ_congr
    intro j hj
    rw [(g.mark a ha b hb j.2 (hv j hj)).2.2.2.1]
  rw [sumZ_append,sumZ_expansion hb,Int.add_assoc] at h
  rw [rightPair,sumZ_push,e,sumZ_append]
  exact h


theorem cross (ha : a ∈ A) (hb : b ∈ B) {i j : I}
    (hu : g.Good ((1,i)::u)) (hv : g.Good ((1,j)::v)) (hc : CrossFree i j u v) :
    CrossFree (g.T a b i) (g.T a b j) (push (g.T a b) u) (push (g.T a b) v) := by
  have hi : g.valid i := hu (1,i) (by simp)
  have hj : g.valid j := hv (1,j) (by simp)
  have h₁ (s : Int × I) (hs : s ∈ u) := hu s (by simp [hs])
  have h₂ (t : Int × I) (ht : t ∈ v) := hv t (by simp [ht])
  constructor
  · intro t ht
    obtain ⟨y,hy,rfl⟩ := List.mem_map.mp ht
    exact fun e => hc.1 y hy (g.t_inj ha hb hi (h₂ y hy) e)
  · intro s hs
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hs
    refine ⟨fun e => (hc.2 x hx).1 (g.t_inj ha hb (h₁ x hx) hj e),?_⟩
    intro t ht
    obtain ⟨y,hy,rfl⟩ := List.mem_map.mp ht
    exact fun e => (hc.2 x hx).2 y hy (g.t_inj ha hb (h₁ x hx) (h₂ y hy) e)

def cell {G : V → Integral α} {D : V → α → Int} (ha : a ∈ A) (hb : b ∈ B) {i j : I}
    (hu : g.Good ((1,i)::u)) (hv : g.Good ((1,j)::v))
    (hL : Free K A B L) (hR : Free K A B R) (hc : CrossFree i j u v)
    (hx : g.KernelX (err G D) ((1,i)::u) L)
    (hy : g.KernelY (err G D) ((1,j)::v) R) :
    CleanCell K G D a b (g.x ((1,i)::u) L) (g.y ((1,j)::v) R)
      (g.T a b i) (g.T a b j) where
  u := push (g.T a b) u
  v := push (g.T a b) v
  L := expansion (A.erase a) g.P ((1,i)::u) ++ L
  R := expansion (B.erase b) g.P ((1,j)::v) ++ R
  hu := g.support ha hb hu
  hv := g.support ha hb hv
  hL := g.suppA ha hb hu hL
  hR := g.suppB ha hb hv hR
  left_eq := g.splitX ha hb hu L
  right_eq := g.splitY ha hb hv R
  cross := g.cross ha hb hu hv hc
  right_even := fun z hz => g.useY ha hb hv hy ((g.support ha hb hu) z hz).1
  left_even := fun z hz => g.useX ha hb hu hx ((g.support ha hb hv) z hz).2

end Geometry

namespace Lift
variable {K : Family α Row V} {A B : List V} {r : Nat} (d : Lift K r)

theorem cleanGeometry [DecidableEq I] (g : Geometry K A B I)
    (D : V → α → Int) {a b : V} (ha : a ∈ A) (hb : b ∈ B)
    {i j : I} {u v : Combination I} {L R : Combination α}
    (hu : g.Good ((1,i)::u)) (hv : g.Good ((1,j)::v))
    (hL : Geometry.Free K A B L) (hR : Geometry.Free K A B R) (hc : CrossFree i j u v)
    (hx : g.KernelX (err d.G D) ((1,i)::u) L)
    (hy : g.KernelY (err d.G D) ((1,j)::v) R) :
    Residue (d.coeff (g.x ((1,i)::u) L) (g.y ((1,j)::v) R) a b)
      (if i=j then 1 + D a (g.P b i) + D b (g.P a i) else 0) := by
  have hi : g.valid i := hu (1,i) (by simp)
  have hj : g.valid j := hv (1,j) (by simp)
  have h := d.cleanCoeff D (g.separate a ha b hb) (g.cell ha hb hu hv hL hR hc hx hy)
  have eq : g.T a b i = g.T a b j ↔ i=j :=
    ⟨g.t_inj ha hb hi hj,congrArg (g.T a b)⟩
  obtain ⟨_,_,ep,eq',_⟩ := g.mark a ha b hb i hi
  simpa only [eq,ep,eq'] using h

end Lift
end Common
#print axioms Geometry.cell
#print axioms Lift.cleanGeometry
end RKFLimit.Marker
