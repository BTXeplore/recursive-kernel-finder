/- Compositional replay for pure port SSA. A port includes its producer and output index.
   The scalar type may itself be a typed tensor carrying layout and precision. -/
namespace RecursiveFuser.FusionRule

abbrev Port := Nat × Nat
abbrev Env (α : Type) := Port → α

structure Instr (α : Type) where
  read : List Port
  write : Port
  apply : List α → α

def step (i : Instr α) (s : Env α) : Env α :=
  fun p => if p = i.write then i.apply (i.read.map s) else s p

def run : List (Instr α) → Env α → Env α
  | [], s => s
  | i :: rest, s => run rest (step i s)

def needs : List (Instr α) → List Port → List Port
  | [], outputs => outputs
  | i :: rest, outputs => i.read ++ (needs rest outputs).filter (· != i.write)

def Agree (ports : List Port) (a b : Env α) : Prop := ∀ p ∈ ports, a p = b p

theorem run_append (left right : List (Instr α)) (s : Env α) :
    run (left ++ right) s = run right (run left s) := by
  induction left generalizing s with
  | nil => rfl
  | cons i tail ih => exact ih (step i s)

theorem replay (code : List (Instr α)) (obs : List Port) (a b : Env α)
    (h : Agree (needs code obs) a b) : Agree obs (run code a) (run code b) := by
  induction code generalizing a b with
  | nil => exact h
  | cons i tail ih =>
    apply ih
    intro p hp
    by_cases heq : p = i.write
    · have hargs : i.read.map a = i.read.map b := by
        apply List.map_congr_left
        intro q hq
        exact h q (List.mem_append_left _ hq)
      simp [step, heq, hargs]
    · have hn : p ∈ (needs tail obs).filter (· != i.write) := by simp [hp, heq]
      simpa [step, heq] using h p (List.mem_append_right _ hn)

/-- A physical stage may change storage or implementation. Every port needed by the
    residual program is an explicit obligation, including intermediate fan-out. -/
theorem substitute (before after : List (Instr α)) (stage : Env α → Env α)
    (s : Env α) (obs : List Port)
    (exports : Agree (needs after obs) (stage s) (run before s)) :
    Agree obs (run after (stage s)) (run (before ++ after) s) := by
  rw [run_append]
  exact replay after obs _ _ exports

/-- A source-to-ABI port map is valid for opaque independent port values exactly
    when the mapped index list agrees in order. Quantized data and scale stay distinct. -/
theorem port_map_iff (source abi : List Port) :
    (∀ readPort : Port → Port, source.map readPort = abi.map readPort) ↔ source = abi := by
  constructor
  · intro h
    simpa using h id
  · intro h
    subst abi
    intro _
    rfl

/-- A view can cross a bias operation if the source and destination select the same
    feature at every output coordinate, with exactly the same scalar addition. -/
theorem view_bias_commutes {Src Dst Feature α : Type} (view : Dst → Src)
    (sourceFeature : Src → Feature) (destFeature : Dst → Feature)
    (preserve : ∀ i, sourceFeature (view i) = destFeature i)
    (matrix : Src → α) (bias : Feature → α) (addAtPrecision : α → α → α) :
    (fun i => addAtPrecision (matrix (view i)) (bias (destFeature i))) =
    (fun i => (fun j => addAtPrecision (matrix j) (bias (sourceFeature j))) (view i)) := by
  funext i
  change addAtPrecision (matrix (view i)) (bias (destFeature i)) =
    addAtPrecision (matrix (view i)) (bias (sourceFeature (view i)))
  rw [preserve i]

/-- Moving a residual to the front of an arbitrarily long ordered fold requires
    algebraic laws for the *chosen* addition, including its rounding semantics. -/
theorem residual_fold (op : α → α → α)
    (assoc : ∀ a b c, op (op a b) c = op a (op b c))
    (comm : ∀ a b, op a b = op b a) (tail : List α) (first residual : α) :
    op (tail.foldl op first) residual = tail.foldl op (op first residual) := by
  induction tail generalizing first with
  | nil => rfl
  | cons h t ih =>
    simp only [List.foldl_cons]
    rw [ih, assoc first h residual, comm h residual, ← assoc first residual h]

/-- Quantizing complete rows before or after reindexing their outer axes preserves
    each row's quantized payload and scale for any identical row implementation. -/
theorem view_complete_rows {I J Row Q Scale : Type} (view : J → I)
    (rows : I → Row) (quantize : Row → Q × Scale) :
    (fun j => quantize (rows (view j))) = (fun j => (fun i => quantize (rows i)) (view j)) := rfl

/-- Binary16 nearest-even at the exact midpoint between 2048 and 2050.
    Even significand 1024 maps 2049 back to 2048. Each integer here is exact in binary32. -/
def evenGrid2 (n : Nat) : Nat :=
  if n % 2 = 0 then n else if (n / 2) % 2 = 0 then n - 1 else n + 1

theorem narrowed_add_counterexample :
    (Int.ofNat (evenGrid2 (2048 + 1)) - 2048) ≠ ((2048 : Int) - 2048 + 1) := by decide

end RecursiveFuser.FusionRule
