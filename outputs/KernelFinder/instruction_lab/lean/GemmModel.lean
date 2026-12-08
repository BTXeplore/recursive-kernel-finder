import TensorFactorSpec

namespace GemmModel
open TensorFactor (sumN)

inductive Expr where
  | leaf (i : Nat)
  | neg (a : Expr)
  | add (a b : Expr)
  | mul (a b : Expr)
  deriving DecidableEq

def Expr.eval (x : Nat → Int) : Expr → Int
  | .leaf i => x i
  | .neg a => -(a.eval x)
  | .add a b => a.eval x + b.eval x
  | .mul a b => a.eval x * b.eval x

/-- Reduction after every scalar operation, including loads and unary signs. -/
def Expr.wrapped (m : Int) (x : Nat → Int) : Expr → Int
  | .leaf i => x i % m
  | .neg a => -(a.wrapped m x) % m
  | .add a b => (a.wrapped m x + b.wrapped m x) % m
  | .mul a b => (a.wrapped m x * b.wrapped m x) % m

theorem wrapped_correct (e : Expr) (m : Int) (x : Nat → Int) :
    e.wrapped m x = e.eval x % m := by
  induction e with
  | leaf => rfl
  | neg a ih =>
    simp only [Expr.wrapped, Expr.eval, ih]
    simpa using (Int.sub_emod 0 (a.eval x) m).symm
  | add a b ha hb => rw [Expr.wrapped, Expr.eval, ha, hb, ← Int.add_emod]
  | mul a b ha hb => rw [Expr.wrapped, Expr.eval, ha, hb, ← Int.mul_emod]

def Expr.linear : Expr → Bool
  | .leaf _ => true
  | .neg a => a.linear
  | .add a b => a.linear && b.linear
  | .mul _ _ => false

theorem sum_add (n : Nat) (a b : Nat → Int) :
    sumN n (fun t => a t + b t) = sumN n a + sumN n b := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumN, ih]; omega

theorem sum_neg (n : Nat) (a : Nat → Int) :
    sumN n (fun t => -a t) = -sumN n a := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumN, ih]; omega

/-- Late output mixing commutes with any number of contracted terms for signed linear outputs. -/
theorem linear_accumulation (e : Expr) (ok : e.linear = true) (n : Nat) (x : Nat → Nat → Int) :
    e.eval (fun j => sumN n (fun t => x t j)) = sumN n (fun t => e.eval (x t)) := by
  induction e with
  | leaf => rfl
  | neg a ih =>
    simp only [Expr.eval, ih ok, sum_neg]
  | add a b ha hb =>
    obtain ⟨aa,bb⟩ := Bool.and_eq_true_iff.mp ok
    simp only [Expr.eval, ha aa, hb bb, sum_add]
  | mul => contradiction

theorem wrapped_congr (e : Expr) (m : Int) {x y : Nat → Int}
    (h : ∀ j, x j % m = y j % m) : e.wrapped m x = e.wrapped m y := by
  induction e with
  | leaf i => exact h i
  | neg a ih => simp only [Expr.wrapped, ih]
  | add a b ha hb => simp only [Expr.wrapped, ha, hb]
  | mul a b ha hb => simp only [Expr.wrapped, ha, hb]

def accumulate (m : Int) : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n+1, f => (accumulate m n f + (f n)%m)%m

theorem accumulate_correct (m : Int) (n : Nat) (f : Nat → Int) :
    accumulate m n f = sumN n f % m := by
  induction n with
  | zero => simp [accumulate, sumN]
  | succ n ih => rw [accumulate, sumN, ih, ← Int.add_emod]

theorem accumulate_congr (m : Int) (n : Nat) {a b : Nat → Int}
    (h : ∀ t, a t % m = b t % m) : accumulate m n a = accumulate m n b := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [accumulate, ih, h]

def deviceLate (m : Int) (products : Nat → Expr) (mix : Expr) (n : Nat) (x : Nat → Nat → Int) :=
  mix.wrapped m (fun j => accumulate m n (fun t => (products j).wrapped m (x t)))

theorem late_wrapped (m : Int) (products : Nat → Expr) (mix : Expr) (ok : mix.linear = true)
    (n : Nat) (x : Nat → Nat → Int) :
    deviceLate m products mix n x = (sumN n (fun t => mix.eval (fun j => (products j).eval (x t)))) % m := by
  have h j : accumulate m n (fun t => (products j).wrapped m (x t)) =
      sumN n (fun t => (products j).eval (x t)) % m := by
    apply Eq.trans (accumulate_congr m n (b := fun t => (products j).eval (x t)) ?_)
      (accumulate_correct ..)
    intro t
    rw [wrapped_correct, Int.emod_emod]
  unfold deviceLate
  rw [wrapped_congr mix m (y := fun j => sumN n (fun t => (products j).eval (x t))) (by
    intro j; rw [h, Int.emod_emod]), wrapped_correct, linear_accumulation _ ok]

theorem sum_shift (d n : Nat) (f : Nat → Int) :
    sumN (d+n) f = sumN d f + sumN n (fun t => f (d+t)) := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
    change sumN (d+n) f + f (d+n) = sumN d f + (sumN n (fun t => f (d+t)) + f (d+n))
    rw [ih, Int.add_assoc]

theorem even_inner (d : Nat) (f : Nat → Int) :
    sumN d (fun t => f t + f (d+t)) = sumN (d+d) f := by rw [sum_add, sum_shift]

theorem truncate (n : Nat) (f : Nat → Int) :
    sumN n (fun t => if t < n then f t else 0) = sumN n f := by
  have go (k : Nat) (hk : k ≤ n) : sumN k (fun t => if t < n then f t else 0) = sumN k f := by
    induction k with
    | zero => rfl
    | succ k ih => simp [sumN, ih (by omega), show k < n by omega]
  exact go n (Nat.le_refl _)

theorem odd_inner (d : Nat) (f : Nat → Int) :
    sumN (d+1) (fun t => f t + (if t < d then f ((d+1)+t) else 0)) =
      sumN ((d+1)+d) f := by
  rw [sum_add, sum_shift (d+1) d]
  simp only [sumN, Nat.lt_irrefl, ↓reduceIte, Int.add_zero]
  rw [truncate]

inductive Entry where | aa | ab | ba | bb
  deriving DecidableEq

def target (x : Nat → Int) (i : Entry) : Int :=
  let a : BilinearCut.Mat := ⟨x 0,x 1,x 2,x 3⟩
  let b : BilinearCut.Mat := ⟨x 4,x 5,x 6,x 7⟩
  match i with
  | .aa => (a.mul b).a | .ab => (a.mul b).b
  | .ba => (a.mul b).c | .bb => (a.mul b).d

/-- Independent interval sweep. Operands have been read before the result is assigned. -/
structure Use where
  id : Nat
  a : Nat
  b : Nat
  multiply : Bool

structure IntervalCode where
  initial : List Nat
  steps : List Use
  outputs : List Nat
  slot : Nat → Nat

def IntervalCode.live (p : IntervalCode) (t : Nat) : List Nat :=
  let defined := p.initial ++ (p.steps.take t).map Use.id
  let wanted := (p.steps.drop t).flatMap (fun s => [s.a,s.b]) ++ p.outputs
  defined.filter (fun v => wanted.any (fun i => i == v))

def IntervalCode.states (p : IntervalCode) :=
  (List.range (p.steps.length+1)).map (fun t => (p.live t).map p.slot)

def IntervalCode.counts (p : IntervalCode) : Nat × Nat :=
  (p.steps.countP Use.multiply, p.steps.countP (fun s => !s.multiply))

def validAllocation (p : IntervalCode) (peak : Nat) : Bool :=
  p.states.all (fun slots => decide slots.Nodup && slots.all (· < peak)) &&
  (match (p.states.map List.length).max? with | some n => n == peak | none => false)

theorem valid_slots {p : IntervalCode} {peak : Nat} (h : validAllocation p peak = true)
    (slots : List Nat) (hs : slots ∈ p.states) : slots.Nodup ∧ ∀ s ∈ slots, s < peak := by
  have h' := List.all_eq_true.mp (Bool.and_eq_true_iff.mp h).1 slots hs
  simpa using h'

/-- Costs, physical register counts, and residency are supplied observations for a fixed shape. -/
structure Candidate where
  formula : Nat
  fusion : Nat
  bits : Nat
  tile : Nat
  schedule : Nat
  layout : Nat
  comm : Nat
  slots : Nat
  regs : Nat
  blocks : Nat
  ticks : Nat
  deriving DecidableEq

structure Limits where
  bits : Nat
  layout : Nat
  slots : Nat
  regs : Nat
  minBlocks : Nat

def eligible (h : Limits) (p : Candidate) : Bool :=
  p.bits == h.bits && p.layout == h.layout && p.slots ≤ h.slots &&
  p.regs ≤ h.regs && h.minBlocks ≤ p.blocks

def costs (h : Limits) (xs : List Candidate) := ((xs.filter (eligible h)).map Candidate.ticks)

theorem finite_minimum (h : Limits) (xs : List Candidate) (n : Nat) :
    (costs h xs).min? = some n ↔
    (∃ p ∈ xs, eligible h p = true ∧ p.ticks = n) ∧
      (∀ p ∈ xs, eligible h p = true → n ≤ p.ticks) := by
  rw [List.min?_eq_some_iff]
  simp [costs, List.mem_map, List.mem_filter, and_assoc]
  grind

end GemmModel
