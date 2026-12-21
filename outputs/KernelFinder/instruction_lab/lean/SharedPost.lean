/- Exact coordinate identities for the four-stream post contraction before casting.
   The specialization uses freely chosen coefficients. It makes no assertion that
   learned weights attain them, or that a floating-point rewrite preserves rounding.
   Rank and subspace dimension formulas are outside this coordinate proof. -/
namespace SharedPost

structure Four (α : Type) where
  c0 : α
  c1 : α
  c2 : α
  c3 : α

abbrev Vec4 := Four Int
abbrev Mat4 := Four Vec4
abbrev Pair := Int × Int

def transpose (c : Mat4) : Mat4 :=
  ⟨⟨c.c0.c0, c.c1.c0, c.c2.c0, c.c3.c0⟩,
   ⟨c.c0.c1, c.c1.c1, c.c2.c1, c.c3.c1⟩,
   ⟨c.c0.c2, c.c1.c2, c.c2.c2, c.c3.c2⟩,
   ⟨c.c0.c3, c.c1.c3, c.c2.c3, c.c3.c3⟩⟩

def dot4 (r v : Vec4) : Int :=
  r.c0 * v.c0 + r.c1 * v.c1 + r.c2 * v.c2 + r.c3 * v.c3

/-- Each output s reads p[s] * x and column s of C against the four inputs. -/
def post (p : Vec4) (x : Int) (c : Mat4) (r : Vec4) : Vec4 :=
  let ct := transpose c
  ⟨p.c0 * x + dot4 ct.c0 r, p.c1 * x + dot4 ct.c1 r,
   p.c2 * x + dot4 ct.c2 r, p.c3 * x + dot4 ct.c3 r⟩

def zero4 : Vec4 := ⟨0, 0, 0, 0⟩

def rotationC (a b : Int) : Mat4 :=
  ⟨⟨a, b, 0, 0⟩, ⟨-b, a, 0, 0⟩, ⟨0, 0, a, 0⟩, ⟨0, 0, 0, a⟩⟩

theorem rotation_transpose (a b : Int) :
    transpose (rotationC a b) =
      ⟨⟨a, -b, 0, 0⟩, ⟨b, a, 0, 0⟩, ⟨0, 0, a, 0⟩, ⟨0, 0, 0, a⟩⟩ := rfl

theorem post_rotation (a b x u v p0 p1 : Int) :
    post zero4 x (rotationC a b) ⟨u, v, p0, p1⟩ =
      ⟨a*u - b*v, b*u + a*v, a*p0, a*p1⟩ := by
  simp [post, zero4, rotation_transpose, dot4, Int.sub_eq_add_neg, Int.neg_mul]

def K (h : Pair) : Pair := (-h.2, h.1)

theorem K_squared (h : Pair) : K (K h) = (-h.1, -h.2) := by
  simp [K]

def core (k : Pair → Pair) (a b : Int) (h : Pair) : Pair :=
  (a * h.1 + b * (k h).1, a * h.2 + b * (k h).2)

theorem K_core (a b u v : Int) :
    core K a b (u, v) = (a*u - b*v, b*u + a*v) := by
  simp only [core, K, Prod.mk.injEq]
  grind

/-- A row can mix all n hidden pairs. Only coordinates below n are used. -/
abbrev Bank := Nat → Pair

def dot (p h : Pair) : Int := p.1 * h.1 + p.2 * h.2

def read (p h : Bank) : Nat → Int
  | 0 => 0
  | n + 1 => read p h n + dot (p n) (h n)

def shared (k : Pair → Pair) (a b : Int) (h : Bank) : Bank :=
  fun i => core k a b (h i)

/-- The last two inputs need not be functions of the current pair alone. -/
theorem post_rotation_bank (a b x : Int) (h p0 p1 : Bank) (n i : Nat) :
    post zero4 x (rotationC a b)
      ⟨(h i).1, (h i).2, read p0 h n, read p1 h n⟩ =
      ⟨(shared K a b h i).1, (shared K a b h i).2,
       a * read p0 h n, a * read p1 h n⟩ := by
  rw [post_rotation]
  simp only [shared, core, K]
  congr 1 <;> grind

def rowK (v : Pair) : Pair := (v.2, -v.1)
def residualK (u v : Pair) : Pair := (u.1 + v.2, u.2 - v.1)

theorem rowK_action (v h : Pair) : dot (rowK v) h = dot v (K h) := by
  simp only [dot, rowK, K]
  grind

theorem residualK_action (u v h : Pair) :
    dot (residualK u v) h = dot u h + dot v (K h) := by
  simp only [dot, residualK, K]
  grind

/-- For each output row A,B add BK applied to the observed core.
    The b term cancels and the remaining row is P = A + BK. -/
theorem eliminate_b (a b : Int) (A B h : Bank) (n : Nat) :
    a * read A h n + b * read B h n +
      read (fun i => rowK (B i)) (shared K a b h) n =
      a * read (fun i => residualK (A i) (B i)) h n := by
  induction n with
  | zero => simp [read]
  | succ n ih =>
    have step : a * dot (A n) (h n) + b * dot (B n) (h n) +
        dot (rowK (B n)) (shared K a b h n) =
        a * dot (residualK (A n) (B n)) (h n) := by
      simp only [dot, rowK, shared, core, K, residualK]
      grind
    simp only [read, Int.mul_add]
    omega

theorem restore_output (a b : Int) (A B h : Bank) (n : Nat) :
    a * read A h n + b * read B h n =
      a * read (fun i => residualK (A i) (B i)) h n -
        read (fun i => rowK (B i)) (shared K a b h) n := by
  have eq := eliminate_b a b A B h n
  omega

/-- The independent-block core J = [[0,1],[1,1]] is a different specialization. -/
def J (h : Pair) : Pair := (h.2, h.1 + h.2)
def Jinv (h : Pair) : Pair := (h.2 - h.1, h.1)

theorem J_inverse (h : Pair) : Jinv (J h) = h ∧ J (Jinv h) = h := by
  cases h
  simp only [Jinv, J, Prod.mk.injEq]
  grind

def independentC (a b : Int) : Mat4 :=
  ⟨⟨a, b, 0, 0⟩, ⟨b, a+b, 0, 0⟩, ⟨0, 0, a, 0⟩, ⟨0, 0, 0, a⟩⟩

theorem post_J (a b x u v p0 p1 : Int) :
    post zero4 x (independentC a b) ⟨u, v, p0, p1⟩ =
      ⟨a*u + b*v, b*u + (a+b)*v, a*p0, a*p1⟩ := by
  simp [post, transpose, zero4, independentC, dot4]

theorem J_core (a b u v : Int) :
    core J a b (u, v) = (a*u + b*v, b*u + (a+b)*v) := by
  simp only [core, J, Prod.mk.injEq]
  grind

def rowJinv (v : Pair) : Pair := (v.2 - v.1, v.1)
def residualJ (u v : Pair) : Pair := (u.1 + v.1 - v.2, u.2 - v.1)

theorem eliminate_b_J (a b : Int) (A B h : Bank) (n : Nat) :
    a * read A h n + b * read B h n -
      read (fun i => rowJinv (B i)) (shared J a b h) n =
      a * read (fun i => residualJ (A i) (B i)) h n := by
  induction n with
  | zero => simp [read]
  | succ n ih =>
    have step : a * dot (A n) (h n) + b * dot (B n) (h n) -
        dot (rowJinv (B n)) (shared J a b h n) =
        a * dot (residualJ (A n) (B n)) (h n) := by
      simp only [dot, rowJinv, shared, core, J, residualJ]
      grind
    simp only [read, Int.mul_add]
    omega

/-- Conditional arithmetic only. Here d = dim W = dim WK, spanDim = dim(W + WK),
    interDim = dim(W ∩ WK). The two dimension identities are explicit hypotheses. -/
theorem price_arithmetic (n d q spanDim interDim : Nat)
    (twice : spanDim = 2*q) (dimension : spanDim + interDim = d+d) :
    q ≤ d ∧ interDim = 2*(d-q) ∧ interDim % 2 = 0 ∧
      3*n + d - q = 3*n + interDim / 2 := by
  omega

theorem count_three_and_four (n d q : Nat) (lo : q ≤ d) (hi : d-q ≤ n) :
    4*(d-q) + 3*(n-(d-q)) = 3*n + d - q := by
  omega

end SharedPost
