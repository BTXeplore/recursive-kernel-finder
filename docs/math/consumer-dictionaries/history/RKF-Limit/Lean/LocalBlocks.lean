import LocalRing

/-!
Three compressed blocks for the degree-nine lower bound, over the rationals.
An arbitrary pair of remaining nine-sets indexes the row and column frames.
The fourth slot on the column side denotes an arbitrary remaining ten-set.
No symmetry is required of F, Gi, Gj. Matrix products use explicit finite sums.
-/
namespace LocalBlocks

def lam : Rat := 2 ^ 32
def scale : Rat := 2 * lam

/-- δ is the indicator of equality of the remaining nine-sets. -/
inductive Slot where
  | r | p | q | z
  deriving DecidableEq

structure Coeff where
  r : Int
  p : Int
  q : Int
  z : Int

def P : Coeff := ⟨0,1,0,0⟩
def X : Coeff := ⟨2,1,0,0⟩
def Y : Coeff := ⟨2,0,1,0⟩
def Z : Coeff := ⟨0,0,0,1⟩

/-- The two actions on the truncated boundary. -/
def ai (a : Coeff) : Coeff := ⟨-8*a.p, a.r - 6*a.p, 0, 0⟩
def aj (a : Coeff) : Coeff := ⟨-8*a.q, 0, a.r - 6*a.q, 0⟩

theorem actions :
    ai X = ⟨-8,-4,0,0⟩ ∧ aj X = ⟨0,0,2,0⟩ ∧
    ai Y = ⟨0,2,0,0⟩ ∧ aj Y = ⟨-8,0,-4,0⟩ ∧
    ai Z = ⟨0,0,0,0⟩ ∧ aj Z = ⟨0,0,0,0⟩ ∧
    ai P = ⟨-8,-6,0,0⟩ ∧ aj P = ⟨0,0,0,0⟩ := by
  repeat' first | constructor | rfl

abbrev Patch := Slot → Slot → Int

def lin (a : Coeff) (f : Slot → Int) : Int :=
  a.r * f .r + a.p * f .p + a.q * f .q + a.z * f .z

def pair (a : Coeff) (M : Patch) (b : Coeff) : Int :=
  lin a fun i => lin b fun j => M i j

/-- The z,z entry is irrelevant because both images have zero z coordinate. -/
def diag (δ ζ : Int) : Patch
  | .r, .r => (-8)^9 * δ
  | .p, .p | .q, .q => (-8)^10 * δ
  | .z, .z => ζ
  | _, _ => 0

def constantPart (D : Patch) (a b : Coeff) : Int :=
  pair (ai a) D (aj b) - pair (aj a) D (ai b)

def linearPart (F Gi Gj : Patch) (a b : Coeff) : Int :=
  (pair a Gi (aj b) + pair (ai a) Gj b - pair (ai a) F (aj b)) -
  (pair a Gj (ai b) + pair (aj a) Gi b - pair (aj a) F (ai b))

theorem constants (δ ζ : Int) :
    constantPart (diag δ ζ) X Y = (-8)^11 * δ ∧
    constantPart (diag δ ζ) X Z = 0 ∧ constantPart (diag δ ζ) P Z = 0 := by
  simp [constantPart, pair, lin, ai, aj, X, Y, Z, P, diag]
  omega

theorem corrections (F Gi Gj : Patch) :
    (4 : Int) ∣ linearPart F Gi Gj X Y + 2 * (Gj .p .p + Gi .q .q) ∧
    (4 : Int) ∣ linearPart F Gi Gj X Z + 2 * Gi .q .z ∧
    (4 : Int) ∣ linearPart F Gi Gj P Z + 6 * Gj .p .z := by
  simp [linearPart, pair, lin, ai, aj, X, Y, Z, P]
  omega

/-- Remainder bound in ℤ_(2), stated without any division. -/
def Expansion (v : Rat) (c e : Int) : Prop :=
  ∃ w : Rat, Local w ∧ v = (c : Rat) + lam * (e : Rat) + 4 * lam * w

theorem Expansion.scaled {v : Rat} {c e t : Int} (hv : Expansion v c e)
    (h : (4 * 2^32 : Int) ∣ c + 2^32 * e - 2 * 2^32 * t) :
    Residue (v / scale) t := by
  obtain ⟨w,hw,rfl⟩ := hv
  obtain ⟨m,hm⟩ := h
  have eq := congrArg (fun n : Int => (n : Rat)) hm
  simp only [Rat.intCast_add, Rat.intCast_sub, Rat.intCast_mul, Rat.intCast_pow,
    Rat.intCast_ofNat] at eq
  refine ⟨(m : Rat) + w, (.add (.intCast m) hw), ?_⟩
  suffices h' : (c : Rat) + lam * (e : Rat) + 4 * lam * w =
      ((t : Rat) + 2 * ((m : Rat) + w)) * scale by
    rw [h', Rat.mul_div_cancel (show scale ≠ 0 by unfold scale lam; grind)]
  unfold scale lam
  grind


theorem scaled_blocks {vxy vxz vpz : Rat} {δ ζ : Int} {F Gi Gj : Patch}
    (xy : Expansion vxy (constantPart (diag δ ζ) X Y) (linearPart F Gi Gj X Y))
    (xz : Expansion vxz (constantPart (diag δ ζ) X Z) (linearPart F Gi Gj X Z))
    (pz : Expansion vpz (constantPart (diag δ ζ) P Z) (linearPart F Gi Gj P Z)) :
    Residue (vxy / scale) (δ + Gi .q .q + Gj .p .p) ∧
    Residue (vxz / scale) (Gi .q .z) ∧ Residue (vpz / scale) (Gj .p .z) := by
  obtain ⟨cxy,cxz,cpz⟩ := constants δ ζ
  obtain ⟨exy,exz,epz⟩ := corrections F Gi Gj
  refine ⟨xy.scaled ?_, xz.scaled ?_, pz.scaled ?_⟩ <;> omega

theorem divisible {v : Rat} {t : Int} (h : Residue (v / scale) t) :
    ∃ a : Rat, Local a ∧ v = scale * a := by
  refine ⟨v / scale, h.localRat, ?_⟩
  rw [Rat.mul_comm, Rat.div_mul_cancel (show scale ≠ 0 by unfold scale lam; grind)]


section Matrix
variable {α : Type}

abbrev Square (α : Type) := α → α → Rat
abbrev Frame (α : Type) := Slot → α

def total (L : List α) (v : α → Rat) : Rat := (L.map v).sum

theorem total_add (L : List α) (a b : α → Rat) :
    total L (fun i => a i + b i) = total L a + total L b := by
  induction L <;> simp only [total, List.map_cons, List.sum_cons, List.map_nil, List.sum_nil] at * <;> grind

theorem total_mul (L : List α) (c : Rat) (a : α → Rat) :
    total L (fun i => c * a i) = c * total L a := by
  induction L <;> simp only [total, List.map_cons, List.sum_cons, List.map_nil, List.sum_nil] at * <;> grind

theorem total_zero (L : List α) : total L (fun _ => 0) = 0 := by
  induction L <;> simp only [total, List.map_cons, List.sum_cons, List.map_nil, List.sum_nil] at * <;> grind

theorem total_swap (L K : List α) (f : α → α → Rat) :
    total L (fun i => total K (f i)) = total K (fun j => total L fun i => f i j) := by
  induction L with
  | nil => exact (total_zero K).symm
  | cons i l ih =>
    change total K (f i) + total l (fun a => total K (f a)) =
      total K (fun j => f i j + total l fun a => f a j)
    rw [total_add, ih]

theorem total_ite [DecidableEq α] (L : List α) (hn : L.Nodup) (a : α)
    (v : α → Rat) : total L (fun i => if i = a then v i else 0) =
    if a ∈ L then v a else 0 := by
  induction L with
  | nil => simp [total]
  | cons b l ih =>
    obtain ⟨hb,hl⟩ := List.nodup_cons.mp hn
    change (if b = a then v b else 0) + total l (fun i => if i = a then v i else 0) = _
    rw [ih hl]
    simp only [List.mem_cons]
    split <;> grind

theorem total_local (L : List α) {v : α → Rat} (h : ∀ i, Local (v i)) :
    Local (total L v) := by
  induction L with
  | nil => exact Local.zero
  | cons i _ ih => exact (h i).add ih

/-- A row times a matrix times a column, indexed by L on both axes. -/
def tri (L : List α) (u : α → Rat) (B : Square α) (v : α → Rat) : Rat :=
  total L fun i => u i * total L fun j => B i j * v j

theorem tri_swap (L : List α) (u : α → Rat) (B : Square α) (v : α → Rat) :
    tri L u B v = total L fun j => v j * total L fun i => u i * B i j := by
  unfold tri
  simp only [← total_mul]
  rw [total_swap L L (fun i j => u i * (B i j * v j))]
  congr 1
  funext j
  congr 1
  funext i
  grind

def Inverse (L : List α) (D B : Square α) : Prop :=
  (∀ i v, tri L (D i) B v = v i) ∧
  (∀ j u, tri L u B (fun i => D i j) = u j)

theorem inverse_of_products [DecidableEq α] {L : List α} {D B : Square α}
    (hn : L.Nodup) (hall : ∀ i, i ∈ L)
    (hl : ∀ i j, total L (fun k => D i k * B k j) = if j = i then 1 else 0)
    (hr : ∀ i j, total L (fun k => B i k * D k j) = if i = j then 1 else 0) :
    Inverse L D B := by
  constructor
  · intro i v
    rw [tri_swap]
    simp only [hl]
    have eq : (fun j => v j * (if j = i then 1 else 0)) =
        (fun j => if j = i then v j else 0) := by funext j; split <;> grind
    rw [eq,total_ite L hn i v, ite_eq_left (hall i)]
  · intro j u
    unfold tri
    simp only [hr]
    have eq : (fun i => u i * (if i = j then 1 else 0)) =
        (fun i => if i = j then u i else 0) := by funext i; split <;> grind
    rw [eq,total_ite L hn j u, ite_eq_left (hall j)]


theorem tri_add_left (L : List α) (u w : α → Rat) (B : Square α) (v : α → Rat) :
    tri L (fun i => u i + w i) B v = tri L u B v + tri L w B v := by
  simp only [tri, Rat.add_mul, total_add]

theorem tri_add_right (L : List α) (u : α → Rat) (B : Square α) (v w : α → Rat) :
    tri L u B (fun i => v i + w i) = tri L u B v + tri L u B w := by
  simp only [tri_swap, Rat.add_mul, total_add]

theorem tri_scale_left (L : List α) (c : Rat) (u : α → Rat) (B : Square α) (v : α → Rat) :
    tri L (fun i => c * u i) B v = c * tri L u B v := by
  simp only [tri, Rat.mul_assoc, total_mul]

theorem tri_scale_right (L : List α) (c : Rat) (u : α → Rat) (B : Square α) (v : α → Rat) :
    tri L u B (fun i => c * v i) = c * tri L u B v := by
  simp only [tri_swap, Rat.mul_assoc, total_mul]

theorem tri_local {L : List α} {u v : α → Rat} {B : Square α} {c : Rat}
    (hu : ∀ i, Local (u i)) (hv : ∀ i, Local (v i)) (hB : ∀ i j, Local (c * B i j)) :
    Local (c * tri L u B v) := by
  unfold tri
  rw [← total_mul]
  apply total_local
  intro i
  rw [← Rat.mul_assoc, Rat.mul_comm c, Rat.mul_assoc, ← total_mul]
  apply (hu i).mul
  apply total_local
  intro j
  rw [← Rat.mul_assoc]
  exact (hB i j).mul (hv j)

def linQ (a : Coeff) (v : Slot → Rat) : Rat :=
  ↑a.r * v .r + ↑a.p * v .p + ↑a.q * v .q + ↑a.z * v .z

def row (f : Frame α) (a : Coeff) (M : Square α) : α → Rat :=
  fun i => linQ a fun s => M (f s) i

def col (g : Frame α) (b : Coeff) (M : Square α) : α → Rat :=
  fun i => linQ b fun t => M i (g t)

theorem row_inv {L : List α} {D B : Square α} (hI : Inverse L D B)
    (f : Frame α) (a : Coeff) (v : α → Rat) :
    tri L (row f a D) B v = linQ a (fun s => v (f s)) := by
  unfold row linQ
  simp only [tri_add_left, tri_scale_left, hI.1]

theorem col_inv {L : List α} {D B : Square α} (hI : Inverse L D B)
    (g : Frame α) (b : Coeff) (u : α → Rat) :
    tri L u B (col g b D) = linQ b (fun t => u (g t)) := by
  unfold col linQ
  simp only [tri_add_right, tri_scale_right, hI.2]


abbrev Integral (α : Type) := α → α → Int
def lift (M : Integral α) : Square α := fun i j => (M i j : Rat)
def pert (D F : Integral α) : Square α :=
  fun i j => (D i j : Rat) + lam * (F i j : Rat)

def patch (f g : Frame α) (M : Integral α) : Patch := fun s t => M (f s) (g t)

def errorRow (f : Frame α) (a a' : Coeff) (G F : Integral α) : α → Rat :=
  fun i => row f a (lift G) i - row f a' (lift F) i

def errorCol (g : Frame α) (b b' : Coeff) (H F : Integral α) : α → Rat :=
  fun i => col g b (lift H) i - col g b' (lift F) i

theorem linQ_sub (a : Coeff) (h k : Slot → Rat) :
    linQ a (fun i => h i - k i) = linQ a h - linQ a k := by
  unfold linQ
  grind

theorem linQ_add_mul (a : Coeff) (c : Rat) (h k : Slot → Rat) :
    linQ a (fun i => h i + c * k i) = linQ a h + c * linQ a k := by
  unfold linQ
  grind

theorem linQ_local (a : Coeff) (v : Slot → Int) : Local (linQ a (fun i => ↑(v i))) := by
  have e : linQ a (fun i => ↑(v i)) = (lin a v : Rat) := by
    simp only [linQ, lin, Rat.intCast_add, Rat.intCast_mul]
  rw [e]
  exact Local.intCast _

theorem linQ_col (f g : Frame α) (a b : Coeff) (M : Integral α) :
    linQ a (fun s => col g b (lift M) (f s)) = (pair a (patch f g M) b : Rat) := by
  simp only [linQ, col, pair, patch, lift, lin, Rat.intCast_add, Rat.intCast_mul]

theorem linQ_row (f g : Frame α) (a b : Coeff) (M : Integral α) :
    linQ b (fun t => row f a (lift M) (g t)) = (pair a (patch f g M) b : Rat) := by
  simp only [linQ, row, pair, patch, lift, lin, Rat.intCast_add, Rat.intCast_mul]
  grind

theorem row_pert (f : Frame α) (a : Coeff) (M G : Integral α) (i : α) :
    row f a (pert M G) i = row f a (lift M) i + lam * row f a (lift G) i := by
  unfold row pert lift
  rw [linQ_add_mul]

theorem col_pert (g : Frame α) (b : Coeff) (N H : Integral α) (i : α) :
    col g b (pert N H) i = col g b (lift N) i + lam * col g b (lift H) i := by
  unfold col pert lift
  rw [linQ_add_mul]

theorem row_split {f : Frame α} {a a' : Coeff} {M D : Integral α} (G F : Integral α)
    (h : row f a (lift M) = row f a' (lift D)) :
    row f a (pert M G) = fun i =>
      row f a' (pert D F) i + lam * errorRow f a a' G F i := by
  funext i
  rw [row_pert, row_pert, h]
  unfold errorRow
  grind

theorem col_split {g : Frame α} {b b' : Coeff} {N D : Integral α} (H F : Integral α)
    (h : col g b (lift N) = col g b' (lift D)) :
    col g b (pert N H) = fun i =>
      col g b' (pert D F) i + lam * errorCol g b b' H F i := by
  funext i
  rw [col_pert, col_pert, h]
  unfold errorCol
  grind

theorem tri_split (L : List α) (u e : α → Rat) (B : Square α) (v d : α → Rat) :
    tri L (fun i => u i + lam * e i) B (fun j => v j + lam * d j) =
      tri L u B v + lam * (tri L u B d + tri L e B v) + lam ^ 2 * tri L e B d := by
  simp only [tri_add_left, tri_add_right, tri_scale_left, tri_scale_right]
  grind


/-- The complete ordered identity. In particular the remainder is quadratic,
even for nonsymmetric perturbations. -/
theorem ordered_exact {L : List α} {f g : Frame α} {a b a' b' : Coeff}
    {D M N F : Integral α} {B : Square α}
    (G H : Integral α) (hI : Inverse L (pert D F) B)
    (hM : row f a (lift M) = row f a' (lift D))
    (hN : col g b (lift N) = col g b' (lift D)) :
    tri L (row f a (pert M G)) B (col g b (pert N H)) =
      (pair a' (patch f g D) b' : Rat) +
      lam * ((pair a (patch f g G) b' + pair a' (patch f g H) b -
          pair a' (patch f g F) b' : Int) : Rat) +
      lam ^ 2 * tri L (errorRow f a a' G F) B (errorCol g b b' H F) := by
  rw [row_split G F hM, col_split H F hN, tri_split, row_inv hI, row_inv hI, col_inv hI]
  unfold errorRow errorCol
  simp only [col_pert, linQ_add_mul, linQ_sub, linQ_col, linQ_row,
    Rat.intCast_sub, Rat.intCast_add]
  grind

/-- If 2^30 B has odd-denominator entries, the full remainder lies in
4λ ℤ_(2) since λ² = 4λ · 2^30. -/
theorem ordered_expansion {L : List α} {f g : Frame α} {a b a' b' : Coeff}
    {D M N F : Integral α} {B : Square α}
    (G H : Integral α) (hI : Inverse L (pert D F) B)
    (hB : ∀ i j, Local (2^30 * B i j))
    (hM : row f a (lift M) = row f a' (lift D))
    (hN : col g b (lift N) = col g b' (lift D)) :
    Expansion (tri L (row f a (pert M G)) B (col g b (pert N H)))
      (pair a' (patch f g D) b')
      (pair a (patch f g G) b' + pair a' (patch f g H) b - pair a' (patch f g F) b') := by
  refine ⟨2^30 * tri L (errorRow f a a' G F) B (errorCol g b b' H F), ?_, ?_⟩
  · apply tri_local _ _ hB
    · intro i
      exact (linQ_local a (fun s => G (f s) i)).sub (linQ_local a' fun s => F (f s) i)
    · intro i
      exact (linQ_local b (fun t => H i (g t))).sub (linQ_local b' fun t => F i (g t))
  · rw [ordered_exact G H hI hM hN]
    unfold lam
    grind

theorem Expansion.sub {v w : Rat} {c d e h : Int} (x : Expansion v c e)
    (y : Expansion w d h) : Expansion (v-w) (c-d) (e-h) := by
  obtain ⟨u,hu,rfl⟩ := x
  obtain ⟨z,hz,rfl⟩ := y
  refine ⟨u-z, hu.sub hz, ?_⟩
  rw [Rat.intCast_sub, Rat.intCast_sub]
  grind


/-- M B N - N B M on the original index set. -/
def comm (L : List α) (M B N : Square α) : Square α := fun i j =>
  tri L (M i) B (fun k => N k j) - tri L (N i) B (fun k => M k j)

/-- Bilinear contraction of an actual matrix entry over the two frames. -/
def block (f g : Frame α) (a b : Coeff) (C : Square α) : Rat :=
  linQ a fun s => linQ b fun t => C (f s) (g t)

theorem block_comm (L : List α) (f g : Frame α) (a b : Coeff) (M B N : Square α) :
    block f g a b (comm L M B N) =
      tri L (row f a M) B (col g b N) - tri L (row f a N) B (col g b M) := by
  unfold block comm
  simp only [linQ_sub]
  unfold row col linQ
  simp only [tri_add_left, tri_scale_left]
  simp only [tri_add_right, tri_scale_right]

theorem block_expansion {L : List α} {f g : Frame α} {a b : Coeff}
    {D Mi Mj F : Integral α} {B : Square α} {δ ζ : Int}
    (Gi Gj : Integral α) (hI : Inverse L (pert D F) B)
    (hB : ∀ i j, Local (2^30 * B i j)) (hD : patch f g D = diag δ ζ)
    (hi : row f a (lift Mi) = row f (ai a) (lift D))
    (hj : row f a (lift Mj) = row f (aj a) (lift D))
    (ki : col g b (lift Mi) = col g (ai b) (lift D))
    (kj : col g b (lift Mj) = col g (aj b) (lift D)) :
    Expansion (block f g a b (comm L (pert Mi Gi) B (pert Mj Gj)))
      (constantPart (diag δ ζ) a b)
      (linearPart (patch f g F) (patch f g Gi) (patch f g Gj) a b) := by
  rw [block_comm, ← hD]
  exact (ordered_expansion Gi Gj hI hB hi kj).sub (ordered_expansion Gj Gi hI hB hj ki)

/-- Main local theorem. The input identities concern D, Mi, Mj only.
Each perturbation is an arbitrary integral matrix. -/
theorem three_blocks {L : List α} {f g : Frame α}
    {D Mi Mj F : Integral α} {B : Square α} {δ ζ : Int}
    (Gi Gj : Integral α) (hI : Inverse L (pert D F) B)
    (hB : ∀ i j, Local (2^30 * B i j)) (hD : patch f g D = diag δ ζ)
    (hi : ∀ a, row f a (lift Mi) = row f (ai a) (lift D))
    (hj : ∀ a, row f a (lift Mj) = row f (aj a) (lift D))
    (ki : ∀ b, col g b (lift Mi) = col g (ai b) (lift D))
    (kj : ∀ b, col g b (lift Mj) = col g (aj b) (lift D)) :
    let C := comm L (pert Mi Gi) B (pert Mj Gj)
    Residue (block f g X Y C / scale)
      (δ + Gi (f .q) (g .q) + Gj (f .p) (g .p)) ∧
    Residue (block f g X Z C / scale) (Gi (f .q) (g .z)) ∧
    Residue (block f g P Z C / scale) (Gj (f .p) (g .z)) := by
  exact scaled_blocks
    (block_expansion Gi Gj hI hB hD (hi X) (hj X) (ki Y) (kj Y))
    (block_expansion Gi Gj hI hB hD (hi X) (hj X) (ki Z) (kj Z))
    (block_expansion Gi Gj hI hB hD (hi P) (hj P) (ki Z) (kj Z))


/-- Entrywise versions of the two truncated actions on either axis. -/
def AtI (r : Frame α) (D M : Integral α) : Prop :=
  (∀ k, M (r .r) k = D (r .p) k) ∧
  (∀ k, M (r .p) k = -8 * D (r .r) k - 6 * D (r .p) k) ∧
  (∀ k, M (r .q) k = 0) ∧ (∀ k, M (r .z) k = 0)

def AtJ (r : Frame α) (D M : Integral α) : Prop :=
  (∀ k, M (r .r) k = D (r .q) k) ∧
  (∀ k, M (r .q) k = -8 * D (r .r) k - 6 * D (r .q) k) ∧
  (∀ k, M (r .p) k = 0) ∧ (∀ k, M (r .z) k = 0)

theorem AtI.row_action {f : Frame α} {D M : Integral α} (h : AtI f D M)
    (a : Coeff) : row f a (lift M) = row f (ai a) (lift D) := by
  obtain ⟨hr,hp,hq,hz⟩ := h
  funext k
  simp only [row, linQ, ai, lift, hr, hp, hq, hz, Rat.intCast_sub,
    Rat.intCast_mul, Rat.intCast_neg, Rat.intCast_ofNat]
  grind

theorem AtJ.row_action {f : Frame α} {D M : Integral α} (h : AtJ f D M)
    (a : Coeff) : row f a (lift M) = row f (aj a) (lift D) := by
  obtain ⟨hr,hq,hp,hz⟩ := h
  funext k
  simp only [row, linQ, aj, lift, hr, hp, hq, hz, Rat.intCast_sub,
    Rat.intCast_mul, Rat.intCast_neg, Rat.intCast_ofNat]
  grind

theorem AtI.col_action {g : Frame α} {D M : Integral α}
    (h : AtI g (fun j i => D i j) (fun j i => M i j))
    (b : Coeff) : col g b (lift M) = col g (ai b) (lift D) := h.row_action b

theorem AtJ.col_action {g : Frame α} {D M : Integral α}
    (h : AtJ g (fun j i => D i j) (fun j i => M i j))
    (b : Coeff) : col g b (lift M) = col g (aj b) (lift D) := h.row_action b

end Matrix
#print axioms three_blocks
end LocalBlocks
