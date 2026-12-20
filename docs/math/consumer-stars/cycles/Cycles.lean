import Std

/-!
# Local lemmas for the graph-consumer construction

Booleans encode F₂, with xor for addition and conjunction for multiplication.
The path, column, and Gram computations below are exact, with no asymptotics.
The dimension inequality explicitly assumes the rank statements proved on paper.
This file does not formalize the full tensor construction or its optimality.
-/

namespace RKF.Cycles

variable {V I : Type}

/-! ## 1. A path generates the sum of its endpoints. -/

def edge [DecidableEq V] (u v : V) : V → Bool :=
  fun i => decide (i = u) ^^ decide (i = v)

inductive Walk (adj : V → V → Prop) (u : V) : V → Prop where
  | start : Walk adj u u
  | step {v w : V} : Walk adj u v → adj v w → Walk adj u w

inductive EdgeSpan [DecidableEq V] (adj : V → V → Prop) : (V → Bool) → Prop where
  | zero : EdgeSpan adj (fun _ => false)
  | single {u v : V} : adj u v → EdgeSpan adj (edge u v)
  | add {x y : V → Bool} : EdgeSpan adj x → EdgeSpan adj y →
      EdgeSpan adj (fun i => x i ^^ y i)

theorem endpointSum [DecidableEq V] {adj : V → V → Prop} {u v : V}
    (walk : Walk adj u v) : EdgeSpan adj (edge u v) := by
  induction walk with
  | start =>
      have h : edge u u = (fun _ => false) := by funext i; simp [edge]
      rw [h]
      exact .zero
  | @step v w _ last ih =>
      have h : edge u w = (fun i => edge u v i ^^ edge v w i) := by
        funext i
        unfold edge
        rw [Bool.xor_assoc, ← Bool.xor_assoc (decide (i = v)) (decide (i = v))]
        simp
      rw [h]
      exact .add ih (.single last)

/-! ## 2. Column identities.

For an incidence entry F[S,T]=1, the point added to T is not already in T.
The raw column and the wedge column differ by a multiple of F[:,T].
-/

theorem incidenceVsWedge (inc ti tj ai aj : Bool)
    (hi : (ti && ai) = false) (hj : (tj && aj) = false) :
    (inc && ((ti || ai) ^^ (tj || aj))) =
      ((inc && (ai ^^ aj)) ^^ (inc && (ti ^^ tj))) := by
  cases inc <;> cases ti <;> cases tj <;> cases ai <;> cases aj <;>
    first | rfl | contradiction

def xorSum (xs : List I) (f : I → Bool) : Bool :=
  match xs with
  | [] => false
  | i :: rest => f i ^^ xorSum rest f

theorem xorLinear (xs : List I) (f g : I → Bool) :
    xorSum xs (fun i => f i ^^ g i) = (xorSum xs f ^^ xorSum xs g) := by
  induction xs with
  | nil => rfl
  | cons i xs ih =>
      simp only [xorSum, ih]
      generalize f i = a
      generalize g i = b
      generalize xorSum xs f = c
      generalize xorSum xs g = d
      cases a <;> cases b <;> cases c <;> cases d <;> rfl

theorem xorScale (xs : List I) (f : I → Bool) (c : Bool) :
    xorSum xs (fun i => f i && c) = (xorSum xs f && c) := by
  induction xs with
  | nil => rfl
  | cons i xs ih =>
      simp only [xorSum, ih]
      generalize f i = a
      generalize xorSum xs f = b
      cases a <;> cases b <;> cases c <;> rfl

/-- For fixed T, indices i enumerate retained S = T ∪ {i}.
    x i is one output coordinate of x_S, a i the ith edge coefficient,
    q the sum of coefficients on T, and y the input t_T.
    The second term on the right is one common correction per T. -/
theorem oneCorrectionPerColumn (xs : List I) (x a : I → Bool) (q y : Bool) :
    xorSum xs (fun i => x i && ((a i ^^ q) && y)) =
      (xorSum xs (fun i => x i && (a i && y)) ^^ (xorSum xs x && (q && y))) := by
  have h : (fun i => x i && ((a i ^^ q) && y)) =
      (fun i => (x i && (a i && y)) ^^ (x i && (q && y))) := by
    funext i
    generalize x i = u
    generalize a i = v
    cases u <;> cases v <;> cases q <;> cases y <;> rfl
  rw [h, xorLinear xs (fun i => x i && (a i && y)) (fun i => x i && (q && y)),
      xorScale]

/-- If S has a support point, only one face of S can avoid the support.
    Applied to the integer outer product this removes off-diagonal entries
    on the block of rows and columns avoiding the edge support. -/
theorem uniqueCleanFace {S : List I} {support : I → Prop} {i j : I}
    (hit : ∃ p ∈ S, support p)
    (cleanI : ∀ p ∈ S, p ≠ i → ¬ support p)
    (cleanJ : ∀ p ∈ S, p ≠ j → ¬ support p) : i = j := by
  obtain ⟨p, hp, hs⟩ := hit
  have hi : p = i := by
    by_cases h : p = i
    · exact h
    · exact (cleanI p hp h hs).elim
  have hj : p = j := by
    by_cases h : p = j
    · exact h
    · exact (cleanJ p hp h hs).elim
  exact hi.symm.trans hj

/-! ## 3. Gram matrix of the component map.

Each original column of Q is indexed by a component selection or by a
distinguished zero label. Row i is the indicator of the fiber over i.
Use only nonzero row labels when applying this to the matrix Q.
-/

def gram [DecidableEq I] (labels : List I) (i j : I) : Bool :=
  xorSum labels (fun x => decide (x = i) && decide (x = j))

theorem offDiagonal [DecidableEq I] (labels : List I) {i j : I} (h : i ≠ j) :
    gram labels i j = false := by
  unfold gram
  induction labels with
  | nil => rfl
  | cons x xs ih =>
      have hz : (decide (x = i) && decide (x = j)) = false := by
        by_cases hi : x = i
        · simp [hi, h]
        · simp [hi]
      simp only [xorSum, ih, hz, Bool.false_xor]

theorem diagonal [DecidableEq I] (labels : List I) (i : I) :
    gram labels i i = true ↔ (labels.count i) % 2 = 1 := by
  unfold gram
  induction labels with
  | nil => simp [xorSum]
  | cons x xs ih =>
      rw [List.count_cons]
      by_cases h : x = i
      · subst x
        simp [xorSum]
        cases hb : xorSum xs (fun z => decide (z = i)) <;>
          simp [hb] at ih ⊢ <;> omega
      · simpa [xorSum, h] using ih

/-- Enumerate all ways of choosing one point in each listed component. -/
def choices (parts : List (List V)) : List (List V) :=
  match parts with
  | [] => [[]]
  | block :: rest => block.flatMap (fun v => (choices rest).map (v :: ·))

theorem choiceCount (parts : List (List V)) :
    (choices parts).length = (parts.map List.length).prod := by
  induction parts with
  | nil => rfl
  | cons block rest ih =>
      simp only [choices, List.map_cons, List.prod_cons, ← ih]
      induction block with
      | nil => simp
      | cons v vs step =>
          simp only [List.flatMap_cons, List.length_append, List.length_map, step,
            List.length_cons, Nat.succ_mul]
          omega

theorem productOdd (ns : List Nat) :
    ns.prod % 2 = 1 ↔ ∀ n ∈ ns, n % 2 = 1 := by
  induction ns with
  | nil => simp
  | cons n ns ih =>
      rw [List.prod_cons, Nat.mul_mod, List.forall_mem_cons, ← ih]
      have hn : n % 2 = 0 ∨ n % 2 = 1 := by omega
      have hp : ns.prod % 2 = 0 ∨ ns.prod % 2 = 1 := by omega
      rcases hn with h | h <;> rcases hp with p | p <;> simp [h, p]

/-- The diagonal survives precisely for a selection of all odd components.
    The fiber identification is a hypothesis. The product and parity follow. -/
theorem componentGram [DecidableEq I] (labels : List I) (i : I)
    (parts : List (List V)) (fiber : labels.count i = (choices parts).length) :
    gram labels i i = true ↔ ∀ part ∈ parts, part.length % 2 = 1 := by
  rw [diagonal, fiber, choiceCount, productOdd]
  simp

/-! ## 4. Orthogonality and the count of paid directions. -/

theorem xorAppend (xs ys : List I) (f : I → Bool) :
    xorSum (xs ++ ys) f = (xorSum xs f ^^ xorSum ys f) := by
  induction xs with
  | nil => simp [xorSum]
  | cons x xs ih => simp [xorSum, ih]

/-- The row products of [Uᵀ I] vanish when Uᵀ U = I. -/
theorem shearIsotropic (large small : List I) (x y : I → Bool)
    (orthogonal : xorSum large (fun i => x i && y i) =
      xorSum small (fun i => x i && y i)) :
    xorSum (large ++ small) (fun i => x i && y i) = false := by
  rw [xorAppend, orthogonal, Bool.xor_self]

/-- M is the size of the ninth layer, C the number of component selections
    and O the number of all-odd selections. The first two hypotheses are
    the dimension formula and Gram rank bound. The last one charges a loss
    for omitted rows or columns. No subtraction of natural numbers is used. -/
theorem templateCost (M C O image projected repairs loss : Nat)
    (dimension : image + C = M / 2 + projected)
    (gramRank : O ≤ 2 * projected)
    (paid : image ≤ repairs + loss) :
    M + (O + 1) / 2 ≤ (M + 1) / 2 + repairs + C + loss := by
  omega

end RKF.Cycles

#print axioms RKF.Cycles.endpointSum
#print axioms RKF.Cycles.incidenceVsWedge
#print axioms RKF.Cycles.xorLinear
#print axioms RKF.Cycles.xorScale
#print axioms RKF.Cycles.oneCorrectionPerColumn
#print axioms RKF.Cycles.uniqueCleanFace
#print axioms RKF.Cycles.offDiagonal
#print axioms RKF.Cycles.diagonal
#print axioms RKF.Cycles.choiceCount
#print axioms RKF.Cycles.productOdd
#print axioms RKF.Cycles.componentGram
#print axioms RKF.Cycles.xorAppend
#print axioms RKF.Cycles.shearIsotropic
#print axioms RKF.Cycles.templateCost
