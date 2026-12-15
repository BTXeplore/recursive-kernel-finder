/- Schedule equivalence at the attention-to-FFN boundary in decode.py.
   Each operation denotes the same pure function in both schedules. Bit strings
   can be used as values. This does not verify device arithmetic or memory races. -/
namespace JointConsumers

inductive Axis where
  | row | col
  deriving DecidableEq

inductive Route where
  | scores | topK | weights
  deriving DecidableEq

-- Start after softmax and the initial epsilon addition. Each normalization
-- includes the reduction, epsilon addition and division along that axis.
def pairs (n : Nat) : List Axis := (List.replicate n [Axis.row, Axis.col]).flatten
def axes := Axis.col :: pairs 19
def routing := [Route.scores, Route.topK, Route.weights]

theorem exact_39 : axes.length = 39 ∧
    axes = (List.range 39).map (fun i => if i % 2 = 0 then .col else .row) := by
  decide

variable {C R : Type} (norm : C → Axis → C) (rate : R → Route → R)

-- Reference loop with both dependencies explicit. Row and column need
-- neither commute nor be idempotent.
def loop : Nat → C → C
  | 0, c => c
  | n+1, c => loop n (norm (norm c .row) .col)

theorem fold_pairs (n : Nat) (c : C) :
    (pairs n).foldl norm c = loop norm n c := by
  induction n generalizing c with
  | zero => rfl
  | succ n ih =>
    have h : pairs (n+1) = .row :: .col :: pairs n := by
      simp [pairs, List.replicate_succ]
    rw [h, List.foldl_cons, List.foldl_cons, loop, ih]

abbrev Event := Sum Axis Route

def mixOp : Event → Option Axis
  | .inl a => some a
  | .inr _ => none

def routeOp : Event → Option Route
  | .inl _ => none
  | .inr op => some op

def legal (plan : List Event) : Prop :=
  plan.filterMap mixOp = axes ∧ plan.filterMap routeOp = routing

-- An example that finishes routing during the first row/column pair.
theorem interleaved : legal
    ([.inr .scores, .inl .col, .inr .topK, .inl .row, .inr .weights, .inl .col] ++
      (pairs 18).map Sum.inl) := by
  unfold legal
  decide

def step (s : C × R) : Event → C × R
  | .inl a => (norm s.1 a, s.2)
  | .inr op => (s.1, rate s.2 op)

-- Projection works for every trace, including unfinished prefixes.
theorem project (plan : List Event) (c : C) (r : R) :
    plan.foldl (step norm rate) (c, r) =
      ((plan.filterMap mixOp).foldl norm c, (plan.filterMap routeOp).foldl rate r) := by
  induction plan generalizing c r with
  | nil => rfl
  | cons op rest ih =>
    cases op with
    | inl a => exact ih (norm c a) r
    | inr b => exact ih c (rate r b)

private theorem record_ops {A : Type} (ops acc : List A) :
    ops.foldl (fun xs x => xs ++ [x]) acc = acc ++ ops := by
  induction ops generalizing acc with
  | nil => simp
  | cons x xs ih => simp only [List.foldl_cons, ih, List.append_assoc, List.cons_append,
      List.nil_append]

-- Necessity is for arbitrary pure operations. A particular numeric input
-- can hide a dropped or reordered operation. Recording each event cannot.
theorem legal_iff (plan : List Event) : legal plan ↔
    ∀ (M T : Type) (f : M → Axis → M) (g : T → Route → T) (m : M) (t : T),
      plan.foldl (step f g) (m, t) = (axes.foldl f m, routing.foldl g t) := by
  constructor
  · intro ok M T f g m t
    rw [project, ok.1, ok.2]
  · intro same
    have logs := same (List Axis) (List Route) (fun xs x => xs ++ [x])
      (fun xs x => xs ++ [x]) [] []
    simpa only [project, record_ops, List.nil_append, Prod.mk.injEq, legal] using logs

-- The mix projection reads y. The router reads h. Its private state R can
-- carry unbiased scores across top-k. read returns ordered IDs and weights.
theorem joined_consumers {Y H Post Pre Ids Weights : Type}
    (mix : Y → Post × C × Pre) (init : H → R) (read : R → Ids × Weights)
    (plan : List Event) (ok : legal plan) (y : Y) (h : H) :
    let (post, c, pre) := mix y
    let r := init h
    let (comb, routed) := plan.foldl (step norm rate) (c, r)
    (y, h, post, comb, pre, read routed) =
      (y, h, post, loop norm 19 (norm c .col), pre,
        read (rate (rate (rate r .scores) .topK) .weights)) := by
  simp only [project, ok.1, ok.2, axes, routing, List.foldl_cons, fold_pairs, List.foldl_nil]

-- State includes the token history and caches. Observation can contain the
-- token, logits and layer trace. Equal complete steps preserve early exit.
def decode {S O : Type} (next : S → O × S) (stop : O → Bool) : Nat → S → List O × S
  | 0, s => ([], s)
  | n+1, s =>
    let (o, s') := next s
    if stop o then ([o], s') else
      let (tail, final) := decode next stop n s'
      (o :: tail, final)

-- Agreement is needed only on a domain closed under continuing steps.
theorem token_trace {S O : Type} (f g : S → O × S) (stop : O → Bool)
    (valid : S → Prop) (same : ∀ s, valid s → f s = g s)
    (advance : ∀ s, valid s → stop (f s).1 = false → valid (f s).2)
    (n : Nat) (s : S) (hs : valid s) :
    decode f stop n s = decode g stop n s := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    simp only [decode, ← same s hs]
    cases h : stop (f s).1 with
    | true => rfl
    | false => rw [ih _ (advance s hs h)]

-- Columns of the six measured cells are eager, graph and graph with tail.
-- Average over the three observed paths after multiplying through by three.
-- Signed deltas permit regressions and order-dependent effects.
theorem attribution (a b c d e f : Int) :
    let bridge := (a - d) + (b - e) + (c - f)
    let graph := (d - e) + 2 * (a - b)
    let tail := 2 * (e - f) + (b - c)
    bridge + graph + tail = 3 * (a - f) := by
  dsimp
  omega

-- Translate any boundary estimate (in common integer ticks) to a request
-- break-even condition. The residual is unknown before measuring delivery.
theorem break_even (baseline actual saving : Int) :
    let residual := actual - (baseline - saving)
    actual < baseline ↔ residual < saving := by
  dsimp
  omega

end JointConsumers
