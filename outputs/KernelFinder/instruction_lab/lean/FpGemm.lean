import GemmCerts

namespace FpGemm
open GemmModel
open TensorFactor (sumN)

/-- Integers below represent multiples of 2^(-scale). A format has p significant bits,
    least subnormal 2^(-sub), and largest finite value (2^p-1)*2^top. -/
structure Format where
  p : Nat
  sub : Nat
  top : Nat

def single : Format := ⟨24,149,104⟩
def double : Format := ⟨53,1074,971⟩
def limit (f : Format) (s : Nat) := (2^f.p-1)*2^(f.top+s)
def stride (f : Format) (s m : Nat) := 2 ^ max (m.log2+1-f.p) (s-f.sub)

theorem stride_mono (f : Format) (s : Nat) {a b : Nat} (h : a ≤ b) :
    stride f s a ≤ stride f s b := by
  have hl : a.log2 ≤ b.log2 := by
    by_cases ha : a = 0
    · simp [ha]
    · exact (Nat.le_log2 (by omega : b ≠ 0)).mpr (Nat.le_trans (Nat.log2_self_le ha) h)
  apply Nat.pow_le_pow_right (by decide)
  omega

/-- Round to neighbouring multiples, resolving a halfway case to the even quotient. -/
def nearest (h : Nat) (z : Int) : Int :=
  let r := z % (h : Int)
  if 2*r < h ∨ (2*r = h ∧ (z/(h:Int))%2 = 0) then z-r else z+((h:Int)-r)

theorem abs_le (z : Int) (n : Nat) :
    z.natAbs ≤ n ↔ -(n:Int) ≤ z ∧ z ≤ (n:Int) := by cases z <;> simp <;> omega

theorem nearest_error (z : Int) {h : Nat} (pos : 0 < h) :
    (nearest h z - z).natAbs ≤ h/2 := by
  have hp : (0:Int) < h := by omega
  have hr := Int.emod_nonneg z (Int.ne_of_gt hp)
  have ht := Int.emod_lt_of_pos z hp
  rw [abs_le]
  unfold nearest
  dsimp only
  split <;> omega

def rn (f : Format) (scale : Nat) (z : Int) := nearest (stride f scale z.natAbs) z

theorem round_bound (f : Format) (s : Nat) (x : Int) {m : Nat} (hx : x.natAbs ≤ m) :
    (rn f s x-x).natAbs ≤ stride f s m / 2 :=
  Nat.le_trans (nearest_error x (Nat.pow_pos (by decide))) (Nat.div_le_div_right (stride_mono f s hx))

structure Box where
  scale : Nat
  mag : Nat
  err : Nat
  ok : Bool := true
  deriving DecidableEq, Repr

structure Value where
  box : Box
  exact : Int
  value : Int

def Sound (a : Value) : Prop := a.exact.natAbs ≤ a.box.mag ∧ (a.value-a.exact).natAbs ≤ a.box.err

def roundBox (f : Format) (b : Box) : Box :=
  let e := b.err + stride f b.scale (b.mag+b.err)/2
  ⟨b.scale,b.mag,e,b.ok && decide (b.mag+e ≤ limit f b.scale)⟩

def roundVal (f : Format) (a : Value) : Value :=
  ⟨roundBox f a.box, a.exact, rn f a.box.scale a.value⟩

theorem value_mag {a : Value} (h : Sound a) : a.value.natAbs ≤ a.box.mag+a.box.err := by
  have t := Int.natAbs_add_le a.exact (a.value-a.exact)
  have eq : a.exact+(a.value-a.exact) = a.value := by omega
  rw [eq] at t
  exact Nat.le_trans t (Nat.add_le_add h.1 h.2)

theorem round_sound (f : Format) {a : Value} (ha : Sound a) : Sound (roundVal f a) := by
  refine ⟨ha.1,?_⟩
  have h := round_bound f a.box.scale a.value (value_mag ha)
  have t := Int.natAbs_add_le (a.value-a.exact) (rn f a.box.scale a.value-a.value)
  rw [show a.value-a.exact+(rn f a.box.scale a.value-a.value) = rn f a.box.scale a.value-a.exact by omega] at t
  exact Nat.le_trans t (Nat.add_le_add ha.2 h)

theorem finite_round (f : Format) {a : Value} (ha : Sound a) (ok : (roundBox f a.box).ok = true) :
    (roundVal f a).value.natAbs ≤ limit f a.box.scale := by
  exact Nat.le_trans (value_mag (round_sound f ha)) (of_decide_eq_true (Bool.and_eq_true_iff.mp ok).2)

def negVal (a : Value) : Value := ⟨a.box,-a.exact,-a.value⟩
def addRaw (a b : Value) : Value :=
  ⟨⟨a.box.scale,a.box.mag+b.box.mag,a.box.err+b.box.err,a.box.ok && b.box.ok && a.box.scale == b.box.scale⟩,
   a.exact+b.exact,a.value+b.value⟩
def mulRaw (a b : Value) : Value :=
  ⟨⟨a.box.scale+b.box.scale,a.box.mag*b.box.mag,
    a.box.mag*b.box.err+b.box.mag*a.box.err+a.box.err*b.box.err,a.box.ok && b.box.ok⟩,
   a.exact*b.exact,a.value*b.value⟩

theorem neg_sound {a : Value} (h : Sound a) : Sound (negVal a) := by
  simpa [Sound, negVal, show -a.value - -a.exact = -(a.value-a.exact) by omega] using h

theorem add_sound {a b : Value} (ha : Sound a) (hb : Sound b) : Sound (addRaw a b) := by
  refine ⟨Nat.le_trans (Int.natAbs_add_le ..) (Nat.add_le_add ha.1 hb.1),?_⟩
  change (a.value+b.value-(a.exact+b.exact)).natAbs ≤ _
  rw [show a.value+b.value-(a.exact+b.exact) = (a.value-a.exact)+(b.value-b.exact) by omega]
  exact Nat.le_trans (Int.natAbs_add_le ..) (Nat.add_le_add ha.2 hb.2)

theorem mul_sound {a b : Value} (ha : Sound a) (hb : Sound b) : Sound (mulRaw a b) := by
  constructor
  · simpa [mulRaw, Int.natAbs_mul] using Nat.mul_le_mul ha.1 hb.1
  · let da := a.value-a.exact
    let db := b.value-b.exact
    have ident : a.value*b.value-a.exact*b.exact = a.exact*db+b.exact*da+da*db := by dsimp [da,db]; grind
    change (a.value*b.value-a.exact*b.exact).natAbs ≤ _
    rw [ident]
    have h₁ := Int.natAbs_add_le (a.exact*db) (b.exact*da)
    have h₂ := Int.natAbs_add_le (a.exact*db+b.exact*da) (da*db)
    simp only [Int.natAbs_mul] at h₁ h₂
    exact Nat.le_trans h₂ (Nat.add_le_add (Nat.le_trans h₁ (Nat.add_le_add
      (Nat.mul_le_mul ha.1 hb.2) (Nat.mul_le_mul hb.1 ha.2))) (Nat.mul_le_mul ha.2 hb.2))

def eval (f : Format) (x : Nat → Value) : Expr → Value
  | .leaf i => x i
  | .neg a => negVal (eval f x a)
  | .add a b => roundVal f (addRaw (eval f x a) (eval f x b))
  | .mul a b => roundVal f (mulRaw (eval f x a) (eval f x b))

theorem eval_sound (e : Expr) (f : Format) {x : Nat → Value} (h : ∀ i, Sound (x i)) :
    Sound (eval f x e) := by
  induction e with
  | leaf i => exact h i
  | neg _ ih => exact neg_sound ih
  | add _ _ ha hb => exact round_sound f (add_sound ha hb)
  | mul _ _ ha hb => exact round_sound f (mul_sound ha hb)

theorem eval_exact (e : Expr) (f : Format) (x : Nat → Value) :
    (eval f x e).exact = e.eval (fun i => (x i).exact) := by
  induction e <;> simp_all [eval, Expr.eval, roundVal, negVal, addRaw, mulRaw]

/-- The precondition at a leaf and finite range of every rounded node actually read.
    In a late mix each leaf can itself stand for a (previously checked) summed product. -/
def FiniteExpr (f : Format) (x : Nat → Value) (leaf : Nat → Prop) : Expr → Prop
  | .leaf i => leaf i
  | .neg a => FiniteExpr f x leaf a
  | .add a b => FiniteExpr f x leaf a ∧ FiniteExpr f x leaf b ∧
      (eval f x (.add a b)).value.natAbs ≤ limit f (eval f x (.add a b)).box.scale
  | .mul a b => FiniteExpr f x leaf a ∧ FiniteExpr f x leaf b ∧
      (eval f x (.mul a b)).value.natAbs ≤ limit f (eval f x (.mul a b)).box.scale

theorem eval_finite (e : Expr) (f : Format) {x : Nat → Value} {leaf : Nat → Prop}
    (hs : ∀ j, Sound (x j)) (hl : ∀ j, (x j).box.ok = true → leaf j)
    (ok : (eval f x e).box.ok = true) : FiniteExpr f x leaf e := by
  induction e with
  | leaf i => exact hl i ok
  | neg _ ih => exact ih ok
  | add a b ha hb =>
    have raw := (Bool.and_eq_true_iff.mp ok).1
    obtain ⟨aa,bb⟩ := Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp raw).1
    exact ⟨ha aa, hb bb, finite_round f (add_sound (eval_sound a f hs) (eval_sound b f hs)) ok⟩
  | mul a b ha hb =>
    obtain ⟨aa,bb⟩ := Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).1
    exact ⟨ha aa, hb bb, finite_round f (mul_sound (eval_sound a f hs) (eval_sound b f hs)) ok⟩

def accum (f : Format) (scale : Nat) (a : Nat → Value) : Nat → Value
  | 0 => ⟨⟨scale,0,0,true⟩,0,0⟩
  | n+1 => roundVal f (addRaw (accum f scale a n) (a n))

theorem accum_sound (f : Format) (s n : Nat) {a : Nat → Value} (h : ∀ t, Sound (a t)) :
    Sound (accum f s a n) := by
  induction n with
  | zero => exact ⟨Nat.le_refl 0, Nat.le_refl 0⟩
  | succ n ih => exact round_sound f (add_sound ih (h n))

theorem accum_exact (f : Format) (s n : Nat) (a : Nat → Value) :
    (accum f s a n).exact = sumN n (fun t => (a t).exact) := by
  induction n with
  | zero => rfl
  | succ n ih => change (accum f s a n).exact + _ = sumN n _ + _; rw [ih]

def FiniteAccum (f : Format) (s : Nat) (a : Nat → Value) (term : Nat → Prop) : Nat → Prop
  | 0 => True
  | n+1 => FiniteAccum f s a term n ∧ term n ∧
      (accum f s a (n+1)).value.natAbs ≤ limit f s

theorem accum_scale (f : Format) (s n : Nat) (a : Nat → Value) : (accum f s a n).box.scale = s := by
  induction n with
  | zero => rfl
  | succ n ih => exact ih

theorem accum_finite (f : Format) (s n : Nat) {a : Nat → Value} {term : Nat → Prop}
    (hs : ∀ t, Sound (a t)) (ht : ∀ t, (a t).box.ok = true → term t)
    (ok : (accum f s a n).box.ok = true) : FiniteAccum f s a term n := by
  induction n with
  | zero => trivial
  | succ n ih =>
    obtain ⟨aa,bb⟩ := Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).1).1
    have hf := finite_round f (add_sound (accum_sound f s n hs) (hs n)) ok
    change (accum f s a (n+1)).value.natAbs ≤ limit f (accum f s a n).box.scale at hf
    rw [accum_scale] at hf
    exact ⟨ih aa, ht n bb, hf⟩

def store (wide : Bool) (x : Value) := if wide then roundVal single x else x
theorem store_sound (wide : Bool) {x : Value} (h : Sound x) : Sound (store wide x) := by
  cases wide
  · exact h
  · exact round_sound single h
theorem store_exact (w : Bool) (x : Value) : (store w x).exact = x.exact := by cases w <;> rfl

def early (e : Expr) (f : Format) (w : Bool) (s n : Nat) (x : Nat → Nat → Value) :=
  store w (accum f s (fun t => eval f (x t) e) n)
def late (p : Nat → Expr) (mix : Expr) (f : Format) (w : Bool) (s n : Nat) (x : Nat → Nat → Value) :=
  store w (eval f (fun j => accum f s (fun t => eval f (x t) (p j)) n) mix)

theorem early_gemm (e : Expr) (i : Entry) (exact : ∀ z, e.eval z = target z i)
    (f : Format) (w : Bool) (s n : Nat) (x : Nat → Nat → Value) (h : ∀ t j, Sound (x t j)) :
    let y := early e f w s n x
    (y.value - sumN n (fun t => target (fun j => (x t j).exact) i)).natAbs ≤ y.box.err := by
  have hs := (store_sound w (accum_sound f s n (fun t => eval_sound e f (h t)))).2
  simpa only [early, store_exact, accum_exact, eval_exact, exact] using hs

theorem late_gemm (p : Nat → Expr) (mix : Expr) (lin : mix.linear = true) (i : Entry)
    (exact : ∀ z, mix.eval (fun j => (p j).eval z) = target z i)
    (f : Format) (w : Bool) (s n : Nat) (x : Nat → Nat → Value) (h : ∀ t j, Sound (x t j)) :
    let y := late p mix f w s n x
    (y.value - sumN n (fun t => target (fun j => (x t j).exact) i)).natAbs ≤ y.box.err := by
  have hs := (store_sound w (eval_sound mix f (fun j => accum_sound f s n
    (fun t => eval_sound (p j) f (h t))))).2
  simpa only [late, store_exact, eval_exact, accum_exact, linear_accumulation _ lin, exact] using hs

end FpGemm
