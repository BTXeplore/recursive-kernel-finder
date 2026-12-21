import ParityRank

/-! A univariate, division-free rank test over Z_(2).
We substitute distinct powers of an indeterminate for the two sets of
coordinates. A finite-field nonzero polynomial is not identified with
its function on the two points of F₂. -/
namespace RKFLimit.Poly
open LocalBlocks

abbrev Fn := Rat → Rat

inductive Reg : Fn → Prop
  | c {r : Rat} (h : Local r) : Reg (fun _ => r)
  | x : Reg (fun x => x)
  | add {p q : Fn} : Reg p → Reg q → Reg (fun x => p x + q x)
  | sub {p q : Fn} : Reg p → Reg q → Reg (fun x => p x - q x)
  | mul {p q : Fn} : Reg p → Reg q → Reg (fun x => p x * q x)

variable {p q : Fn} {i j : Nat}

theorem Reg.zero : Reg (fun _ => 0) := .c .zero
theorem Reg.one : Reg (fun _ => 1) := .c .one
theorem Reg.two : Reg (fun _ => 2) := .c (by simpa using Local.intCast 2)

theorem Reg.xpow (n : Nat) : Reg (fun x => x^n) := by
  induction n with
  | zero => simpa using Reg.one
  | succ n ih => simp only [Rat.pow_succ]; exact ih.mul .x

theorem Reg.atLocal (hp : Reg p) {x : Rat} (hx : Local x) : Local (p x) := by
  induction hp with
  | c h => exact h
  | x => exact hx
  | add _ _ h g => exact h.add g
  | sub _ _ h g => exact h.sub g
  | mul _ _ h g => exact h.mul g

theorem Reg.tail (hp : Reg p) : ∃ r, Reg r ∧ ∀ t, p t = p 0 + t * r t := by
  induction hp with
  | c _ => exact ⟨_, .zero, by intro; grind⟩
  | x => exact ⟨_, .one, by intro; grind⟩
  | add _ _ a b =>
    obtain ⟨u,hu,eu⟩ := a
    obtain ⟨v,hv,ev⟩ := b
    exact ⟨_,hu.add hv,by intro t; have := eu t; have := ev t; grind⟩
  | sub _ _ a b =>
    obtain ⟨u,hu,eu⟩ := a
    obtain ⟨v,hv,ev⟩ := b
    exact ⟨_,hu.sub hv,by intro t; have := eu t; have := ev t; grind⟩
  | mul ha hb a b =>
    obtain ⟨u,hu,eu⟩ := a
    obtain ⟨v,hv,ev⟩ := b
    exact ⟨_,(hu.mul hb).add ((Reg.c (ha.atLocal .zero)).mul hv),
      by intro t; have := eu t; have := ev t; grind⟩

theorem headZero {c : Rat} (hc : Local c) (hp : Reg p)
    (h : ∀ x : Rat, x ≠ 0 → c + x*p x = 0) : c = 0 := by
  apply Classical.byContradiction
  intro hn
  have nz : 2*c ≠ 0 := by grind
  have a := h _ nz
  have b : 1 + 2*p (2*c) = 0 := by
    have : c*(1 + 2*p (2*c)) = 0 := by grind
    exact (Rat.mul_eq_zero.mp this).resolve_left hn
  have hz : Residue 0 1 := ⟨_,hp.atLocal ((show Local 2 by simpa using Local.intCast 2).mul hc),by grind⟩
  exact unitNZ hz rfl

def EvenP (p : Fn) := ∃ r, Reg r ∧ ∀ x, p x = 2*r x

/-- The least odd coefficient is in degree i. -/
def Ord (i : Nat) (p : Fn) :=
  ∃ a b, Reg a ∧ Reg b ∧ ∀ x, p x = x^i * (1+x*a x) + 2*b x

theorem EvenP.zero : EvenP (fun _ => 0) := ⟨_,.zero,by intro; grind⟩

theorem Ord.reg (h : Ord i p) : Reg p := by
  obtain ⟨a,b,ha,hb,e⟩ := h
  rw [funext e]
  exact ((Reg.xpow i).mul (Reg.one.add (Reg.x.mul ha))).add (Reg.two.mul hb)

theorem EvenP.reg (h : EvenP p) : Reg p := by
  obtain ⟨a,ha,e⟩ := h
  rw [funext e]
  exact Reg.two.mul ha

theorem EvenP.sub (h : EvenP p) (g : EvenP q) : EvenP (fun t => p t - q t) := by
  obtain ⟨a,ha,e⟩ := h
  obtain ⟨b,hb,f⟩ := g
  exact ⟨_,ha.sub hb, by intro x; dsimp only; rw [e,f]; grind⟩

theorem EvenP.mulR (h : EvenP p) (g : Reg q) : EvenP (fun t => p t * q t) := by
  obtain ⟨a,ha,e⟩ := h
  exact ⟨_,ha.mul g, by intro x; dsimp only; rw [e]; grind⟩

theorem EvenP.mulL (h : EvenP p) (g : Reg q) : EvenP (fun t => q t * p t) := by
  simpa only [Rat.mul_comm] using h.mulR g

theorem Ord.sub (h : Ord i p) (g : EvenP q) : Ord i (fun t => p t - q t) := by
  obtain ⟨a,b,ha,hb,e⟩ := h
  obtain ⟨c,hc,f⟩ := g
  exact ⟨_,_,ha,hb.sub hc,by intro t; dsimp only; rw [e,f]; grind⟩

theorem powSum (a : Rat) (m n : Nat) : a^(m+n) = a^m * a^n := by
  induction n with
  | zero => simp
  | succ n ih => rw [← Nat.add_assoc,Rat.pow_succ,ih,Rat.pow_succ]; grind

theorem Ord.mul (h : Ord i p) (g : Ord j q) : Ord (i+j) (fun t => p t*q t) := by
  have hq := g.reg
  obtain ⟨a,b,ha,hb,e⟩ := h
  obtain ⟨c,d,hc,hd,f⟩ := g
  refine ⟨_,_,(ha.add hc).add (Reg.x.mul (ha.mul hc)),
    (hb.mul hq).add (((Reg.xpow i).mul (Reg.one.add (Reg.x.mul ha))).mul hd),?_⟩
  intro t
  simp only [e,f,powSum]
  grind

theorem Ord.nz (h : Ord i p) (e : ∀ t, t ≠ 0 → p t = 0) : False := by
  induction i generalizing p with
  | zero =>
    have a := h.reg
    obtain ⟨b,hb,f⟩ := a.tail
    have hz := headZero (a.atLocal .zero) hb (fun t ht => (f t).symm.trans (e t ht))
    obtain ⟨u,v,hu,hv,hp⟩ := h
    have one : Residue (p 0) 1 := ⟨_,hv.atLocal .zero,by have := hp 0; simp at this; grind⟩
    exact unitNZ one hz
  | succ i ih =>
    obtain ⟨a,b,ha,hb,h⟩ := h
    obtain ⟨u,hu,hu'⟩ := hb.tail
    let q : Fn := fun t => t^i*(1+t*a t)+2*u t
    have hq : Ord i q := ⟨_,_,ha,hu,by intro; rfl⟩
    have r (t : Rat) : p t = 2*b 0 + t*q t := by
      rw [h,Rat.pow_succ,hu' t]
      unfold q
      grind
    have bz := headZero ((show Local 2 by simpa using Local.intCast 2).mul (hb.atLocal .zero))
      hq.reg (fun t ht => (r t).symm.trans (e t ht))
    apply ih hq
    intro t ht
    have a := e t ht
    rw [r,bz,Rat.zero_add] at a
    exact (Rat.mul_eq_zero.mp a).resolve_left ht

variable {α : Type}

/-- Fraction-free pivoting works for all evaluations. Even at a zero pivot
the new matrix is a single outer product, or zero when n=0. -/
theorem fractionFree {n : Nat} {T : Mat α α} (h : Cost (n+1) T) (a : α) :
    Cost n (fun i j => T a a * T i j - T i a*T a j) := by
  by_cases hn : T a a = 0
  · cases n with
    | zero =>
      cases h with
      | more u v h =>
        cases h
        apply Cost.eqOf Cost.nil
        funext i j
        grind
    | succ d =>
      apply Cost.eqOf (Cost.more (fun i => -T i a) (T a) (Cost.zero d))
      funext i j
      grind
  · obtain ⟨m,hm,hs⟩ := h.pivot a a hn
    have e : m = n := by omega
    subst m
    apply Cost.eqOf (hs.select id id (fun _ => T a a) (fun _ => 1))
    funext i j
    have eq := Rat.div_mul_cancel hn (a:=T i a)
    simp only [id,schur]
    grind

theorem diag_rank (l : List α) (hd : l.Nodup) {n : Nat} (T : Rat → Mat α α)
    (cost : ∀ x, Cost n (T x))
    (diag : ∀ i ∈ l, ∃ d, Ord d (fun x => T x i i))
    (off : ∀ i ∈ l, ∀ j ∈ l, i ≠ j → EvenP (fun x => T x i j)) :
    l.length ≤ n := by
  induction l generalizing n T with
  | nil => simp
  | cons a l ih =>
    obtain ⟨ha,hl⟩ := List.nodup_cons.mp hd
    obtain ⟨m,hm⟩ := diag a (by simp)
    cases n with
    | zero =>
      exfalso
      apply hm.nz
      intro t _
      have eq : ∀ {S : Mat α α}, Cost 0 S → S a a = 0 := by
        intro S h; cases h; rfl
      exact eq (cost t)
    | succ n =>
      apply Nat.succ_le_succ
      have c (i) (hi : i ∈ l) := List.mem_cons_of_mem a hi
      have d (i) (hi : i ∈ l) : i ≠ a := by intro e; rw [e] at hi; contradiction
      apply ih hl _ (fun x => fractionFree (cost x) a)
      · intro i hi
        obtain ⟨k,hk⟩ := diag i (c i hi)
        exact ⟨_,(hm.mul hk).sub ((off i (c i hi) a (by simp) (d i hi)).mulR
          (off a (by simp) i (c i hi) (Ne.symm (d i hi))).reg)⟩
      · intro i hi j hj h
        exact ((off i (c i hi) j (c j hj) h).mulL hm.reg).sub
          ((off i (c i hi) a (by simp) (d i hi)).mulR
            (off a (by simp) j (c j hj) (Ne.symm (d j hj))).reg)

#print axioms diag_rank
theorem EvenP.add (h : EvenP p) (g : EvenP q) : EvenP (fun t => p t + q t) := by
  obtain ⟨a,ha,e⟩ := h
  obtain ⟨b,hb,f⟩ := g
  exact ⟨_,ha.add hb, by intro x; dsimp only; rw [e,f]; grind⟩

theorem Ord.addEven (h : Ord i p) (g : EvenP q) : Ord i (fun t => p t + q t) := by
  obtain ⟨a,b,ha,hb,e⟩ := h
  obtain ⟨c,hc,f⟩ := g
  exact ⟨_,_,ha,hb.add hc,by intro t; dsimp only; rw [e,f]; grind⟩

theorem Ord.plus (h : Ord i p) (g : Ord j q) (lt : i < j) :
    Ord i (fun t => p t + q t) := by
  obtain ⟨a,b,ha,hb,e⟩ := h
  obtain ⟨c,d,hc,hd,f⟩ := g
  obtain ⟨m,hm⟩ : ∃ m : Nat, j = i + (m+1) := ⟨j-i-1,by omega⟩
  subst j
  refine ⟨_,_,ha.add ((Reg.xpow m).mul (Reg.one.add (Reg.x.mul hc))),hb.add hd,?_⟩
  intro t
  simp only [e,f,powSum]
  simp only [Rat.pow_one]
  grind

theorem EvenP.monom {x : Rat} (h : Residue x 0) (m : Nat) :
    EvenP (fun t => t^m*x) := by
  obtain ⟨a,ha,he⟩ := h
  exact ⟨_,(Reg.xpow m).mul (.c ha),by intro; grind⟩

theorem Ord.monom {x : Rat} (h : Residue x 1) (m : Nat) :
    Ord m (fun t => t^m*x) := by
  obtain ⟨a,ha,he⟩ := h
  exact ⟨_,_,.zero,(Reg.xpow m).mul (.c ha),by intro; grind⟩

def weighted (l : List α) (d : α → Nat) (c : α → Rat) (t : Rat) :=
  (l.map fun e => t^(d e)*c e).sum

theorem weighted_even (l : List α) (d : α → Nat) (c : α → Rat)
    (h : ∀ e ∈ l, Residue (c e) 0) : EvenP (weighted l d c) := by
  induction l with
  | nil => exact EvenP.zero
  | cons a l ih =>
    exact (EvenP.monom (h a (by simp)) _).add (ih (fun e he => h e (by simp [he])))

theorem weighted_hit (l : List α) (d : α → Nat) (c : α → Rat)
    (ne : (l.map d).Nodup)
    (h : ∀ e ∈ l, Residue (c e) 0 ∨ Residue (c e) 1)
    (hit : ∃ e ∈ l, Residue (c e) 1) :
    ∃ a ∈ l, Ord (d a) (weighted l d c) := by
  classical
  induction l with
  | nil => simp at hit
  | cons a l ih =>
    rw [List.map_cons,List.nodup_cons] at ne
    have ht (e) (he : e ∈ l) := h e (by simp [he])
    have flip (t : Rat) : weighted (a::l) d c t = weighted l d c t + t^(d a)*c a := by
      simp [weighted, Rat.add_comm]
    by_cases b : ∃ e ∈ l, Residue (c e) 1
    · obtain ⟨u,hu,hw⟩ := ih ne.2 ht b
      rcases h a (by simp) with he | he
      · exact ⟨u,by simp [hu],by rw [funext flip]; exact hw.addEven (EvenP.monom he _)⟩
      · have ha := Ord.monom he (d a)
        by_cases lt : d a < d u
        · exact ⟨a,by simp,ha.plus hw lt⟩
        · have hne : d u ≠ d a := fun e => ne.1 (List.mem_map.mpr ⟨u,hu,e⟩)
          exact ⟨u,by simp [hu],by rw [funext flip]; exact hw.plus ha (by omega)⟩
    · have ha : Residue (c a) 1 := by
        obtain ⟨e,he,ho⟩ := hit
        rcases List.mem_cons.mp he with eq|mem
        · exact eq ▸ ho
        · exact False.elim (b ⟨e,mem,ho⟩)
      have hx := weighted_even l d c (fun e he => (ht e he).resolve_right (fun hr => b ⟨e,he,hr⟩))
      exact ⟨a,by simp,(Ord.monom ha _).addEven hx⟩

#print axioms weighted_hit
end RKFLimit.Poly
