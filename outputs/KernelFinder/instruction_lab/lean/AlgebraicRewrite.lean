/- Formal Algebraic Rewrite & Reflective E-Graph Proof-Trace Verifier (V2 Axis R).
   Untrusted external proposers (e.g., E-Graph equality saturation) discover equivalent tensor
   expressions that unlock better fusion or scale absorption, and emit a compact rewrite trace.
   Lean 4 verifies every single rewrite step inside the kernel via `verifyTrace_sound`,
   keeping the entire E-Graph engine outside the Trusted Computing Base (TCB). -/

namespace AlgebraicRewrite

/-- Tensor / scalar algebraic expression AST supporting elementwise ops and K-axis reductions.
    Evaluated over exact integer-indexed vectors (`Nat → Int`) representing fixed-point / ring semantics. -/
inductive Expr where
  | var  (id : Nat)                -- k-dependent tensor slice x[k]
  | inv  (id : Nat)                -- k-invariant scalar/row value s (constant along reduction axis)
  | lit  (c : Int)                 -- integer constant
  | add  (a b : Expr)
  | mul  (a b : Expr)
  | rsum (len : Nat) (body : Expr) -- sum_{k=0}^{len-1} body(k)
  deriving DecidableEq, Repr

/-- Exact semantic evaluation at reduction index `k` under variable environment `(vEnv, iEnv)`. -/
def eval (vEnv : Nat → Nat → Int) (iEnv : Nat → Int) : Expr → Nat → Int
  | .var id, k     => vEnv id k
  | .inv id, _     => iEnv id
  | .lit c, _      => c
  | .add a b, k    => eval vEnv iEnv a k + eval vEnv iEnv b k
  | .mul a b, k    => eval vEnv iEnv a k * eval vEnv iEnv b k
  | .rsum len b, _ =>
    let rec go : Nat → Int
      | 0     => 0
      | n + 1 => go n + eval vEnv iEnv b n
    go len

/-- Syntactic check that an expression does not depend on the reduction axis `k`. -/
def isInvariant : Expr → Bool
  | .var _      => false
  | .inv _      => true
  | .lit _      => true
  | .add a b    => isInvariant a && isInvariant b
  | .mul a b    => isInvariant a && isInvariant b
  | .rsum _ _   => true

theorem isInvariant_sound (vEnv : Nat → Nat → Int) (iEnv : Nat → Int) :
    ∀ (e : Expr), isInvariant e = true → ∀ k₁ k₂ : Nat, eval vEnv iEnv e k₁ = eval vEnv iEnv e k₂ := by
  intro e
  induction e with
  | var _ => intro h; cases h
  | inv _ => intro _ _ _; simp [eval]
  | lit _ => intro _ _ _; simp [eval]
  | add a b iha ihb =>
    intro h k₁ k₂
    simp only [isInvariant, Bool.and_eq_true] at h
    simp only [eval, iha h.1 k₁ k₂, ihb h.2 k₁ k₂]
  | mul a b iha ihb =>
    intro h k₁ k₂
    simp only [isInvariant, Bool.and_eq_true] at h
    simp only [eval, iha h.1 k₁ k₂, ihb h.2 k₁ k₂]
  | rsum len body _ =>
    intro _ _ _; simp [eval]

/-- Helper: `rsum` distributes over addition (fusing two parallel contractions/reductions). -/
theorem rsum_add_go (vEnv : Nat → Nat → Int) (iEnv : Nat → Int) (a b : Expr) (len : Nat) :
    eval.go vEnv iEnv (.add a b) len =
    eval.go vEnv iEnv a len + eval.go vEnv iEnv b len := by
  induction len with
  | zero => simp [eval.go]
  | succ n ih =>
    simp only [eval.go, eval, ih]
    omega

/-- Helper: hoisting a k-invariant factor out of a reduction sum (e.g., G42 / RMSNorm scale hoisting!). -/
theorem rsum_mul_inv_left_go (vEnv : Nat → Nat → Int) (iEnv : Nat → Int) (s b : Expr)
    (hs : isInvariant s = true) (len : Nat) :
    eval.go vEnv iEnv (.mul s b) len =
    eval vEnv iEnv s 0 * eval.go vEnv iEnv b len := by
  induction len with
  | zero => simp [eval.go]
  | succ n ih =>
    simp only [eval.go, eval, ih]
    rw [isInvariant_sound vEnv iEnv s hs n 0]
    rw [Int.mul_add]

/-- Certified atomic rewrite rules (bidirectional algebraic & reduction-fusion identities). -/
inductive Rule where
  | addComm          -- a + b -> b + a
  | addAssocR        -- (a + b) + c -> a + (b + c)
  | addAssocL        -- a + (b + c) -> (a + b) + c
  | mulComm          -- a * b -> b * a
  | mulAssocR        -- (a * b) * c -> a * (b * c)
  | mulAssocL        -- a * (b * c) -> (a * b) * c
  | distribL         -- a * (b + c) -> a * b + a * c
  | factorL          -- a * b + a * c -> a * (b + c)
  | hoistScaleOut    -- rsum len (s * b) -> s * rsum len b       (when isInvariant s)
  | pushScaleIn      -- s * rsum len b -> rsum len (s * b)       (when isInvariant s)
  | fuseSumAdd       -- rsum len a + rsum len b -> rsum len (a + b)
  | splitSumAdd      -- rsum len (a + b) -> rsum len a + rsum len b
  | mulZeroR         -- a * 0 -> 0
  | addZeroR         -- a + 0 -> a
  | mulOneR          -- a * 1 -> a
  deriving DecidableEq, Repr

/-- Apply a single atomic rewrite rule at the root of an expression. -/
def applyRoot : Rule → Expr → Option Expr
  | .addComm,       .add a b => some (.add b a)
  | .addAssocR,     .add (.add a b) c => some (.add a (.add b c))
  | .addAssocL,     .add a (.add b c) => some (.add (.add a b) c)
  | .mulComm,       .mul a b => some (.mul b a)
  | .mulAssocR,     .mul (.mul a b) c => some (.mul a (.mul b c))
  | .mulAssocL,     .mul a (.mul b c) => some (.mul (.mul a b) c)
  | .distribL,      .mul a (.add b c) => some (.add (.mul a b) (.mul a c))
  | .factorL,       .add (.mul a₁ b) (.mul a₂ c) => if a₁ == a₂ then some (.mul a₁ (.add b c)) else none
  | .hoistScaleOut, .rsum len (.mul s b) => if isInvariant s then some (.mul s (.rsum len b)) else none
  | .pushScaleIn,   .mul s (.rsum len b) => if isInvariant s then some (.rsum len (.mul s b)) else none
  | .fuseSumAdd,    .add (.rsum l₁ a) (.rsum l₂ b) => if l₁ == l₂ then some (.rsum l₁ (.add a b)) else none
  | .splitSumAdd,   .rsum len (.add a b) => some (.add (.rsum len a) (.rsum len b))
  | .mulZeroR,      .mul _ (.lit c) => if c == 0 then some (.lit 0) else none
  | .addZeroR,      .add a (.lit c) => if c == 0 then some a else none
  | .mulOneR,       .mul a (.lit c) => if c == 1 then some a else none
  | _,              _ => none

/-- Path addressing a subexpression inside an AST (0 = left/body, 1 = right). -/
inductive Dir where
  | left
  | right
  | body
  deriving DecidableEq, Repr

/-- Apply rule `r` at subexpression path `path`. -/
def applyAt : List Dir → Rule → Expr → Option Expr
  | [], r, e => applyRoot r e
  | .left :: ds, r, .add a b  => (applyAt ds r a).map fun a' => .add a' b
  | .right :: ds, r, .add a b => (applyAt ds r b).map fun b' => .add a b'
  | .left :: ds, r, .mul a b  => (applyAt ds r a).map fun a' => .mul a' b
  | .right :: ds, r, .mul a b => (applyAt ds r b).map fun b' => .mul a b'
  | .body :: ds, r, .rsum l b => (applyAt ds r b).map fun b' => .rsum l b'
  | _, _, _ => none

/-- Soundness of every atomic root rewrite rule. -/
theorem applyRoot_sound (vEnv : Nat → Nat → Int) (iEnv : Nat → Int)
    (r : Rule) (e e' : Expr) (h : applyRoot r e = some e') :
    ∀ k, eval vEnv iEnv e k = eval vEnv iEnv e' k := by
  intro k
  cases r <;> cases e <;> simp [applyRoot] at h
  case addComm a b => subst h; simp [eval]; omega
  case addAssocR a c =>
    cases a <;> simp at h
    subst h; simp [eval]; omega
  case addAssocL a bc =>
    cases bc <;> simp at h
    subst h; simp [eval]; omega
  case mulComm a b => subst h; simp [eval, Int.mul_comm]
  case mulAssocR ab c =>
    cases ab <;> simp at h
    subst h; simp [eval, Int.mul_assoc]
  case mulAssocL a bc =>
    cases bc <;> simp at h
    subst h; simp [eval, Int.mul_assoc]
  case distribL a bc =>
    cases bc <;> simp at h
    subst h; simp [eval, Int.mul_add]
  case factorL ab ac =>
    cases ab <;> cases ac <;> simp at h
    obtain ⟨heq, rfl⟩ := h
    subst heq; simp [eval, Int.mul_add]
  case hoistScaleOut len body =>
    cases body <;> simp at h
    case mul s b =>
      obtain ⟨hinv, rfl⟩ := h
      simp only [eval]
      rw [rsum_mul_inv_left_go vEnv iEnv s b hinv len]
      rw [isInvariant_sound vEnv iEnv s hinv k 0]
  case pushScaleIn s r =>
    cases r <;> simp at h
    case rsum len b =>
      obtain ⟨hinv, rfl⟩ := h
      simp only [eval]
      rw [rsum_mul_inv_left_go vEnv iEnv s b hinv len]
      rw [isInvariant_sound vEnv iEnv s hinv k 0]
  case fuseSumAdd s1 s2 =>
    cases s1 <;> cases s2 <;> simp at h
    obtain ⟨hlen, rfl⟩ := h
    subst hlen
    simp only [eval]
    exact (rsum_add_go vEnv iEnv _ _ _).symm
  case splitSumAdd len body =>
    cases body <;> simp at h
    subst h
    simp only [eval]
    exact rsum_add_go vEnv iEnv _ _ _
  case mulZeroR a b =>
    cases b <;> simp at h
    obtain ⟨hc, rfl⟩ := h
    subst hc; simp [eval]
  case addZeroR a b =>
    cases b <;> simp at h
    obtain ⟨hc, rfl⟩ := h
    subst hc; simp [eval]
  case mulOneR a b =>
    cases b <;> simp at h
    obtain ⟨hc, rfl⟩ := h
    subst hc; simp [eval]

/-- Congruence soundness of rewriting at any subexpression path (including inside `rsum`!). -/
theorem applyAt_sound (vEnv : Nat → Nat → Int) (iEnv : Nat → Int) :
    ∀ (path : List Dir) (r : Rule) (e e' : Expr),
      applyAt path r e = some e' →
      ∀ k, eval vEnv iEnv e k = eval vEnv iEnv e' k := by
  intro path
  induction path with
  | nil =>
    intro r e e' h
    exact applyRoot_sound vEnv iEnv r e e' h
  | cons d ds ih =>
    intro r e e' h k
    cases d <;> cases e <;> simp [applyAt] at h
    case left.add a b =>
      obtain ⟨a', ha, rfl⟩ := h
      simp only [eval, ih r a a' ha k]
    case right.add a b =>
      obtain ⟨b', hb, rfl⟩ := h
      simp only [eval, ih r b b' hb k]
    case left.mul a b =>
      obtain ⟨a', ha, rfl⟩ := h
      simp only [eval, ih r a a' ha k]
    case right.mul a b =>
      obtain ⟨b', hb, rfl⟩ := h
      simp only [eval, ih r b b' hb k]
    case body.rsum len b =>
      obtain ⟨b', hb, rfl⟩ := h
      simp only [eval]
      have hgo : ∀ m, eval.go vEnv iEnv b m = eval.go vEnv iEnv b' m := by
        intro m
        induction m with
        | zero => simp [eval.go]
        | succ n ihn => simp only [eval.go, ihn, ih r b b' hb n]
      exact hgo len

/-- A single rewrite step emitted by an untrusted external E-Graph engine. -/
structure RewriteStep where
  path : List Dir
  rule : Rule
  deriving DecidableEq, Repr

/-- Replay a full rewrite trace from `start` to `target`. -/
def replayTrace : Expr → List RewriteStep → Option Expr
  | e, [] => some e
  | e, step :: rest =>
    match applyAt step.path step.rule e with
    | some e' => replayTrace e' rest
    | none    => none

def verifyTrace (start : Expr) (trace : List RewriteStep) (target : Expr) : Bool :=
  replayTrace start trace == some target

/-- Master Reflective Verification Theorem (Zero-TCB E-Graph Soundness!):
    If `verifyTrace start trace target = true` checks in Lean, then `start` and `target`
    are semantically IDENTICAL for ALL inputs `(vEnv, iEnv)` and ALL indices `k`. -/
theorem verifyTrace_sound (start target : Expr) (trace : List RewriteStep)
    (h : verifyTrace start trace target = true) :
    ∀ vEnv iEnv k, eval vEnv iEnv start k = eval vEnv iEnv target k := by
  unfold verifyTrace at h
  simp only [beq_iff_eq] at h
  intro vEnv iEnv
  induction trace generalizing start with
  | nil =>
    simp [replayTrace] at h
    subst h
    intro _; rfl
  | cons step rest ih =>
    simp only [replayTrace] at h
    cases ha : applyAt step.path step.rule start with
    | none => simp [ha] at h
    | some mid =>
      simp only [ha] at h
      intro k
      exact Eq.trans (applyAt_sound vEnv iEnv step.path step.rule start mid ha k) (ih mid h k)

/-- Concrete Kernel-Checked Example (G42 / RMSNorm+Linear Scale Hoisting + Fusion):
    `sum_k ((x_k * inv_rms) * w_k) + sum_k ((x_k * inv_rms) * v_k)`
    rewrites via E-Graph trace to:
    `inv_rms * sum_k (x_k * (w_k + v_k))`
    cutting TWO K-reductions and TWO scale multiplications down to ONE fused K-reduction + ONE scalar scale! -/
def g42DualBefore : Expr :=
  .add (.rsum 20480 (.mul (.mul (.var 0) (.inv 0)) (.var 1)))
       (.rsum 20480 (.mul (.mul (.var 0) (.inv 0)) (.var 2)))

def g42DualAfter : Expr :=
  .mul (.inv 0) (.rsum 20480 (.mul (.var 0) (.add (.var 1) (.var 2))))

def g42DualTrace : List RewriteStep := [
  ⟨[], .fuseSumAdd⟩,
  ⟨[.body], .factorL⟩,
  ⟨[.body, .left], .mulComm⟩,
  ⟨[.body], .mulAssocR⟩,
  ⟨[], .hoistScaleOut⟩
]

theorem g42_dual_scale_hoist_fusion_exact :
    ∀ vEnv iEnv k, eval vEnv iEnv g42DualBefore k = eval vEnv iEnv g42DualAfter k :=
  verifyTrace_sound g42DualBefore g42DualAfter g42DualTrace (by decide)

end AlgebraicRewrite
