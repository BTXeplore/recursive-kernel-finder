import FpGemm

namespace FpGemm
open GemmModel
open TensorFactor (sumN)

def blank (b : Box) : Value := ⟨b,0,0⟩
def plusBox (f : Format) (a b : Box) := roundBox f (addRaw (blank a) (blank b)).box
def timesBox (f : Format) (a b : Box) := roundBox f (mulRaw (blank a) (blank b)).box
def evalBox (f : Format) (x : Nat → Box) : Expr → Box
  | .leaf i => x i
  | .neg a => evalBox f x a
  | .add a b => plusBox f (evalBox f x a) (evalBox f x b)
  | .mul a b => timesBox f (evalBox f x a) (evalBox f x b)

theorem eval_box (e : Expr) (f : Format) {x : Nat → Value} {inputs : Nat → Box}
    (h : ∀ j, (x j).box = inputs j) : (eval f x e).box = evalBox f inputs e := by
  induction e with
  | leaf i => exact h i
  | neg _ ih => exact ih
  | add a b ha hb =>
    change plusBox f (eval f x a).box (eval f x b).box = _
    rw [ha,hb]; rfl
  | mul a b ha hb =>
    change timesBox f (eval f x a).box (eval f x b).box = _
    rw [ha,hb]; rfl

def sumBox (f : Format) (s : Nat) (term : Box) : Nat → Box
  | 0 => ⟨s,0,0,true⟩
  | n+1 => plusBox f (sumBox f s term n) term

theorem accum_box (f : Format) (s n : Nat) {term : Box} {a : Nat → Value}
    (h : ∀ t, (a t).box = term) : (accum f s a n).box = sumBox f s term n := by
  induction n with
  | zero => rfl
  | succ n ih => change plusBox f (accum f s a n).box (a n).box = _; rw [ih,h]; rfl

def storeBox (wide : Bool) (b : Box) := if wide then roundBox single b else b
theorem store_box (w : Bool) (v : Value) : (store w v).box = storeBox w v.box := by cases w <;> rfl

structure Scheme where
  whole : Entry → Expr
  products : Nat → Expr
  mix : Entry → Expr
  wholeOk : ∀ z i, (whole i).eval z = target z i
  splitOk : ∀ z i, (mix i).eval (fun j => (products j).eval z) = target z i
  linear : ∀ i, (mix i).linear = true

def schemes : List Scheme := [
  ⟨GemmCerts.ordinary_level_early,GemmCerts.ordinary_level_products,GemmCerts.ordinary_level_mix,
   GemmCerts.ordinary_level_early_exact,GemmCerts.ordinary_level_split_exact,GemmCerts.ordinary_level_mix_linear⟩,
  ⟨GemmCerts.ordinary_depth_early,GemmCerts.ordinary_depth_products,GemmCerts.ordinary_depth_mix,
   GemmCerts.ordinary_depth_early_exact,GemmCerts.ordinary_depth_split_exact,GemmCerts.ordinary_depth_mix_linear⟩,
  ⟨GemmCerts.seven_plain_level_early,GemmCerts.seven_plain_level_products,GemmCerts.seven_plain_level_mix,
   GemmCerts.seven_plain_level_early_exact,GemmCerts.seven_plain_level_split_exact,GemmCerts.seven_plain_level_mix_linear⟩,
  ⟨GemmCerts.seven_plain_depth_early,GemmCerts.seven_plain_depth_products,GemmCerts.seven_plain_depth_mix,
   GemmCerts.seven_plain_depth_early_exact,GemmCerts.seven_plain_depth_split_exact,GemmCerts.seven_plain_depth_mix_linear⟩,
  ⟨GemmCerts.seven_cse_level_early,GemmCerts.seven_cse_level_products,GemmCerts.seven_cse_level_mix,
   GemmCerts.seven_cse_level_early_exact,GemmCerts.seven_cse_level_split_exact,GemmCerts.seven_cse_level_mix_linear⟩,
  ⟨GemmCerts.seven_cse_depth_early,GemmCerts.seven_cse_depth_products,GemmCerts.seven_cse_depth_mix,
   GemmCerts.seven_cse_depth_early_exact,GemmCerts.seven_cse_depth_split_exact,GemmCerts.seven_cse_depth_mix_linear⟩]

structure Contract where
  aCap : Nat
  aScale : Nat
  bCap : Nat
  bScale : Nat
def Contract.inputs (d : Contract) (i : Nat) : Box :=
  if i < 4 then ⟨d.aScale,d.aCap,0,true⟩ else ⟨d.bScale,d.bCap,0,true⟩

def planBox (alg : Scheme) (d : Contract) (lateMix wide : Bool) (n : Nat) (i : Entry) : Box :=
  let f := if wide then double else single
  let s := d.aScale+d.bScale
  let summed := fun e => sumBox f s (evalBox f d.inputs e) n
  storeBox wide (if lateMix then evalBox f (fun j => summed (alg.products j)) (alg.mix i)
                 else summed (alg.whole i))

def simulate (alg : Scheme) (d : Contract) (lateMix wide : Bool) (n : Nat)
    (x : Nat → Nat → Value) (i : Entry) : Value :=
  let f := if wide then double else single
  let s := d.aScale+d.bScale
  if lateMix then late alg.products (alg.mix i) f wide s n x else early (alg.whole i) f wide s n x

theorem computed_box (alg : Scheme) (d : Contract) (lateMix wide : Bool) (n : Nat)
    (x : Nat → Nat → Value) (hx : ∀ t j, (x t j).box = d.inputs j) (i : Entry) :
    (simulate alg d lateMix wide n x i).box = planBox alg d lateMix wide n i := by
  cases lateMix
  · simp only [simulate, Bool.false_eq_true, ↓reduceIte, early, store_box, planBox]
    rw [accum_box _ _ _ (fun t => eval_box _ _ (hx t))]
  · simp only [simulate, ↓reduceIte, late, store_box, planBox]
    rw [eval_box _ _ (inputs := fun j => sumBox _ _ (evalBox _ d.inputs (alg.products j)) n) (by
      intro j; exact accum_box _ _ _ (fun t => eval_box _ _ (hx t)))]

/-- Absolute error in units of 2^(-(d.aScale+d.bScale)). All six programs prove the AB premise.
    The boolean is a sufficient finite-intermediate check for interpreting the model on hardware. -/
theorem plan_budget (alg : Scheme) (d : Contract) (later wide : Bool) (n budget : Nat)
    (x : Nat → Nat → Value) (hx : ∀ t j, (x t j).box = d.inputs j)
    (hs : ∀ t j, Sound (x t j)) (i : Entry)
    (cap : (planBox alg d later wide n i).err ≤ budget) :
    ((simulate alg d later wide n x i).value -
      sumN n (fun t => target (fun j => (x t j).exact) i)).natAbs ≤ budget := by
  rw [← computed_box alg d later wide n x hx i] at cap
  apply Nat.le_trans _ cap
  cases later
  · exact early_gemm _ _ (fun z => alg.wholeOk z i) _ _ _ _ _ hs
  · exact late_gemm _ _ (alg.linear i) _ (fun z => alg.splitOk z i) _ _ _ _ _ hs

def entries : List Entry := [.aa,.ab,.ba,.bb]
def worst (a : Scheme) (d : Contract) (lateMix wide : Bool) (n : Nat) : Option Nat :=
  let boxes := entries.map (planBox a d lateMix wide n)
  if boxes.all (fun b => b.ok && b.scale == d.aScale + d.bScale)
  then (boxes.map Box.err).max? else none

theorem worst_sound {a : Scheme} {d : Contract} {later wide : Bool} {n cap : Nat}
    (h : worst a d later wide n = some cap) (i : Entry) :
    (planBox a d later wide n i).ok = true ∧
    (planBox a d later wide n i).scale = d.aScale + d.bScale ∧
    (planBox a d later wide n i).err ≤ cap := by
  have hi : i ∈ entries := by cases i <;> decide
  have hm := List.mem_map_of_mem (f := planBox a d later wide n) hi
  unfold worst at h
  dsimp only at h
  split at h
  · rename_i ha
    have both := Bool.and_eq_true_iff.mp (List.all_eq_true.mp ha _ hm)
    exact ⟨both.1, beq_iff_eq.mp both.2, (List.max?_eq_some_iff.mp h).2 _ (List.mem_map_of_mem hm)⟩
  · contradiction

/-- A family/layout slice of the seven-axis catalogue. cap is computed by worst.
    Time and physical registers are observations on the selected binary. -/
structure TimedPlan where
  cap : Option Nat
  regs : Nat
  ticks : Nat
  nameRank : Nat

def TimedPlan.fits (budget registers : Nat) (p : TimedPlan) : Bool :=
  match p.cap with
  | none => false
  | some n => decide (n ≤ budget ∧ p.regs ≤ registers)

def TimedPlan.score (radix : Nat) (p : TimedPlan) := radix*p.ticks+p.nameRank
def minimum (budget registers radix : Nat) (xs : List TimedPlan) :=
  ((xs.filter (TimedPlan.fits budget registers)).map (TimedPlan.score radix)).min?

theorem minimum_spec (budget registers radix : Nat) (xs : List TimedPlan) (v : Nat) :
    minimum budget registers radix xs = some v ↔
    (∃ p ∈ xs, p.fits budget registers = true ∧ p.score radix = v) ∧
    (∀ p ∈ xs, p.fits budget registers = true → v ≤ p.score radix) := by
  rw [minimum, List.min?_eq_some_iff]
  simp [List.mem_map, List.mem_filter, and_assoc]
  grind

theorem no_certified_plan (budget registers radix : Nat) (xs : List TimedPlan) :
    minimum budget registers radix xs = none ↔ ∀ p ∈ xs, p.fits budget registers = false := by
  simp [minimum]

theorem score_order (radix : Nat) (a b : TimedPlan) (ha : a.nameRank < radix) (hb : b.nameRank < radix) :
    a.score radix < b.score radix ↔ a.ticks < b.ticks ∨ (a.ticks = b.ticks ∧ a.nameRank < b.nameRank) := by
  have step (x y z : Nat) (hlt : x < y) (hz : z < radix) : radix*x+z < radix*y := by
    have h := Nat.mul_le_mul_left radix (Nat.succ_le_of_lt hlt)
    rw [Nat.mul_succ] at h
    omega
  unfold TimedPlan.score
  rcases Nat.lt_trichotomy a.ticks b.ticks with h | h | h
  · have := step _ _ _ h ha; omega
  · rw [h]; omega
  · have := step _ _ _ h hb; omega

/-- The acceptance rule bounds every output in common input-product units. -/
theorem accepted_budget (a : Scheme) (d : Contract) (later wide : Bool) (n cap budget : Nat)
    (h : worst a d later wide n = some cap) (fits : cap ≤ budget) (x : Nat → Nat → Value)
    (hx : ∀ t j, (x t j).box = d.inputs j) (hs : ∀ t j, Sound (x t j)) (i : Entry) :
    ((simulate a d later wide n x i).value -
      sumN n (fun t => target (fun j => (x t j).exact) i)).natAbs ≤ budget :=
  plan_budget a d later wide n budget x hx hs i (Nat.le_trans (worst_sound h i).2.2 fits)

theorem sum_zeros (n : Nat) : sumN n (fun _ => (0:Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumN, ih]

theorem padded_sum (d extra : Nat) (f : Nat → Int) :
    sumN (d+extra) (fun t => if t < d then f t else 0) = sumN d f := by
  rw [sum_shift, truncate]
  simp only [show ∀ t, ¬ d+t < d by omega, ↓reduceIte, sum_zeros, Int.add_zero]

/-- Two halves (of possibly different lengths), followed by a zero-padded CUDA tile. -/
theorem padded_inner (d r extra : Nat) (hr : r ≤ d) (f : Nat → Int) :
    sumN (d+extra) (fun t => if t < d then f t + (if t < r then f (d+t) else 0) else 0)
      = sumN (d+r) f := by
  rw [padded_sum, sum_add, sum_shift d r f]
  have hz := padded_sum r (d-r) (fun t => f (d+t))
  rw [show r+(d-r) = d by omega] at hz
  rw [hz]

/-- Apply the accepted budget to one full row/column dot product. The read premise
    gives the two quadrant indices and the actual zero padding of that output. -/
theorem accepted_dot (a : Scheme) (c : Contract) (later wide : Bool) (d r extra cap budget : Nat)
    (hr : r ≤ d) (h : worst a c later wide (d+extra) = some cap) (fits : cap ≤ budget)
    (x : Nat → Nat → Value) (hx : ∀ t j, (x t j).box = c.inputs j)
    (hs : ∀ t j, Sound (x t j)) (i : Entry) (f : Nat → Int)
    (read : ∀ t, target (fun j => (x t j).exact) i =
      if t < d then f t + (if t < r then f (d+t) else 0) else 0) :
    ((simulate a c later wide (d+extra) x i).value - sumN (d+r) f).natAbs ≤ budget := by
  have safe := accepted_budget a c later wide (d+extra) cap budget h fits x hx hs i
  simp only [read, padded_inner d r extra hr f] at safe
  exact safe

def witness (i : Nat) : Value :=
  let nums : List Int := [0,0,1,16777216,1,0,0,1]
  let z := nums[i]?.getD 0
  ⟨⟨0,z.natAbs,0,true⟩,z,z⟩

theorem cancellation_counterexample :
    (eval single witness (GemmCerts.ordinary_level_early .ba)).value = 1 ∧
    (eval single witness (GemmCerts.seven_cse_level_early .ba)).value = 0 ∧
    (eval double witness (GemmCerts.seven_cse_level_early .ba)).value = 1 := by decide +kernel

def unitWitness (i : Nat) : Value :=
  let v := witness i
  ⟨{ v.box with scale := if i < 4 then 24 else 0 },v.exact,v.value⟩

theorem unit_cancellation_counterexample :
    (eval single unitWitness (GemmCerts.ordinary_level_early .ba)).value = 1 ∧
    (eval single unitWitness (GemmCerts.seven_cse_level_early .ba)).value = 0 ∧
    (eval double unitWitness (GemmCerts.seven_cse_level_early .ba)).value = 1 := by decide +kernel

theorem ties_and_subnormals :
    rn single 0 (2^24+1) = 2^24 ∧ rn single 0 (2^24+3) = 2^24+4 ∧
    rn single 150 1 = 0 ∧ rn single 150 3 = 4 ∧ rn single 150 (-3) = -4 := by decide +kernel

/-- Stored operands 1 and 2^-24 are representable, but their dot with [1,1]
    lands halfway between 1 and its binary32 successor. -/
theorem final_store_counterexample :
    rn single 24 (2^24) = 2^24 ∧ rn single 24 1 = 1 ∧
    rn single 24 ((2^24 : Int)+1) = 2^24 ∧ rn single 24 ((2^24 : Int)+1) ≠ (2^24 : Int)+1 := by
  decide +kernel

end FpGemm
