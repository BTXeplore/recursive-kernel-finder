import RecursiveFuser.FusionRule

namespace RecursiveFuser.FusionCheck
open FusionRule

/-- Dense, row-major storage. An observable contains the descriptor as well as its elements. -/
structure Tensor where
  dtype : String
  shape : List Nat
  layout : String
  deriving DecidableEq, Repr, Inhabited

/-- An ordered operation on flattened buffers. Ordinary operations retain their complete
    signature. Bias and row quantization have an explicit feature width instead of outer axes. -/
structure Signature where
  op : String
  operands : List Tensor
  results : List Tensor
  epsilonBits : Option Nat
  port : Nat
  deriving DecidableEq, Repr, Inhabited

inductive Equation where
  | copy (write read : Port)
  | call (write : Port) (op : Signature) (reads : List Port)
  deriving Repr

def Equation.destination : Equation → Port
  | .copy w _ | .call w _ _ => w

mutual
inductive Term where
  | input (port : Port)
  | call (op : Signature) (args : Args)
  deriving DecidableEq, Repr
inductive Args where
  | nil
  | cons (value : Term) (rest : Args)
  deriving DecidableEq, Repr
end

def arguments (ts : List Term) : Args := ts.foldr .cons .nil

mutual
def Term.eval (input : Env α) (op : Signature → List α → α) : Term → α
  | .input p => input p
  | .call k a => op k (a.eval input op)
def Args.eval (input : Env α) (op : Signature → List α → α) : Args → List α
  | .nil => []
  | .cons t a => t.eval input op :: a.eval input op
end

private theorem eval_arguments (ts : List Term) :
    (arguments ts).eval input op = ts.map (Term.eval input op) := by
  induction ts with
  | nil => rfl
  | cons x xs ih => simp [arguments, List.foldr, Args.eval, ← ih]

def symbolic (s : Signature) (xs : List Term) := Term.call s (arguments xs)

def instruction (op : Signature → List α → α) (zero : α) : Equation → Instr α
  | .copy w r => ⟨[r], w, fun xs => xs.headD zero⟩
  | .call w k rs => ⟨rs, w, op k⟩

def program (eqs : List Equation) (op : Signature → List α → α) (zero : α) :=
  eqs.map (instruction op zero)

/-- Eagerly store each SSA result once; afterwards a lookup never replays its dependencies. -/
def execute (op : Signature → List α → α) : List Equation → Env α → Env α
  | [], env => env
  | .copy w r :: tail, env =>
    let value := env r
    execute op tail (fun p => if p = w then value else env p)
  | .call w k rs :: tail, env =>
    let value := op k (rs.map env)
    execute op tail (fun p => if p = w then value else env p)

theorem execute_is_run (eqs : List Equation) (env : Env α) (op : Signature → List α → α) (zero : α) :
    execute op eqs env = run (program eqs op zero) env := by
  induction eqs generalizing env with
  | nil => rfl
  | cons e tail ih => cases e <;> apply ih

theorem execute_untouched (eqs : List Equation) (env : Env α) (op : Signature → List α → α) (p : Port)
    (h : ∀ e ∈ eqs, p ≠ e.destination) : execute op eqs env p = env p := by
  induction eqs generalizing env with
  | nil => rfl
  | cons e tail ih =>
    have htail : ∀ e' ∈ tail, p ≠ Equation.destination e' :=
      fun e' he => h e' (List.mem_cons_of_mem _ he)
    have hd := h e (List.mem_cons_self ..)
    cases e <;> simp only [execute, ih _ htail] <;> exact ite_eq_right hd

theorem reflect_execution (eqs : List Equation) (s : Env Term) (input : Env α)
    (op : Signature → List α → α) :
    Term.eval input op ∘ execute symbolic eqs s = execute op eqs (Term.eval input op ∘ s) := by
  induction eqs generalizing s with
  | nil => rfl
  | cons e tail ih =>
    cases e with
    | copy w r =>
      simp only [execute]
      rw [ih]
      congr 1
      funext p
      by_cases h : p = w <;> simp [h]
    | call w k rs =>
      simp only [execute]
      rw [ih]
      congr 1
      funext p
      by_cases h : p = w <;> simp [Function.comp_def, h, symbolic, Term.eval, eval_arguments, List.map_map]

def checkPorts (lhs rhs : List Equation) (ports : List Port) : Bool :=
  let l := execute symbolic lhs Term.input
  let r := execute symbolic rhs Term.input
  ports.all (fun p => decide (l p = r p))

/-- Successful symbolic replay is valid for every input and every interpretation of the
    chosen primitives, including non-associative additions and differing quantizer ports. -/
theorem checkPorts_sound (lhs rhs : List Equation) (ports : List Port)
    (ok : checkPorts lhs rhs ports = true) (input : Env α) (op : Signature → List α → α) :
    Agree ports (execute op lhs input) (execute op rhs input) := by
  intro p hp
  have eq := of_decide_eq_true (List.all_eq_true.mp ok p hp)
  have mapped := congrArg (Term.eval input op) eq
  have l := congrFun (reflect_execution lhs Term.input input op) p
  have r := congrFun (reflect_execution rhs Term.input input op) p
  simpa [Function.comp_def, Term.eval] using l.symm.trans (mapped.trans r)

/-- Reuse the RKF cut theorem to substitute a checked stage before an arbitrary pure suffix. -/
theorem checkPorts_in_context (lhs rhs : List Equation) (tail : List (Instr α)) (obs : List Port)
    (ok : checkPorts lhs rhs (needs tail obs) = true) (input : Env α) (op : Signature → List α → α) :
    Agree obs (run tail (execute op lhs input)) (run tail (execute op rhs input)) :=
  replay tail obs _ _ (checkPorts_sound lhs rhs _ ok input op)

/-- In a dense view the flattened address i is unchanged. Preserving the trailing width
    therefore preserves the selected bias value even if the outer ranks are different. -/
theorem dense_bias_view {α : Type} (matrix bias : Nat → α) (add : α → α → α) (srcWidth dstWidth : Nat)
    (guard : srcWidth = dstWidth) :
    (fun i => add (matrix i) (bias (i % dstWidth))) = (fun i => add (matrix i) (bias (i % srcWidth))) :=
  view_bias_commutes id (fun i => i % srcWidth) (fun i => i % dstWidth)
    (fun _ => by simp [guard]) matrix bias add

/-- Both quantized data and scale use the same feature slice after a dense outer reshape. -/
theorem dense_quant_view (buffer : Nat → α) (rowOp : List α → β × γ) (srcWidth dstWidth : Nat)
    (guard : srcWidth = dstWidth) (row : Nat) :
    rowOp ((List.range dstWidth).map (fun j => buffer (row * dstWidth + j))) =
    rowOp ((List.range srcWidth).map (fun j => buffer (row * srcWidth + j))) := by rw [guard]

end RecursiveFuser.FusionCheck
