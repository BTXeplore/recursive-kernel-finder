import LocalBlocks

/-!
The two levels of subsets needed for the compressed blocks. Deletions are
total functions, with laws imposed only when the coordinate is present.
The weights can be represented as ordinary counts of true membership bits.
-/
open LocalBlocks (Integral Square Slot Coeff X Y P Z ai aj row col lift patch diag)
namespace RKFLimit

structure Family (α Row V : Type) [DecidableEq α] [DecidableEq Row] [DecidableEq V] where
  enum : List α
  unique : enum.Nodup
  complete : ∀ i, i ∈ enum
  has : α → V → Bool
  inc : Row → V → Bool
  del : V → α → α
  erase : V → Row → α
  weight : α → Nat
  small : ∀ i, weight i ≤ 10
  ext : ∀ {i j}, (∀ v, has i v = has j v) → i = j
  extRow : ∀ {i j}, (∀ v, inc i v = inc j v) → i = j
  hasDel : ∀ {i a}, has i a → ∀ v, has (del a i) v = if v=a then false else has i v
  hasErase : ∀ {i a}, inc i a → ∀ v, has (erase a i) v = if v=a then false else inc i v
  wtDel : ∀ {i a}, has i a → weight i = weight (del a i) + 1
  wtErase : ∀ {i a}, inc i a → weight (erase a i) = 10

namespace Family
variable {α Row V : Type} [DecidableEq α] [DecidableEq Row] [DecidableEq V]
variable (K : Family α Row V)

def D : Integral α := fun i j => if i=j then (-8)^(K.weight i) else 0

def down (a : V) (i j : α) : Int :=
  if K.has i a ∧ K.del a i = j then (-8)^(K.weight i) else 0

/-- Singleton output matrix on the truncated basis. -/
def M (a : V) : Integral α := fun i j =>
  K.down a i j + K.down a j i +
    (if i=j ∧ K.has i a then -6 * (-8)^(K.weight i) else 0)

/-- A single matrix for each vertex, independent of the other endpoint. -/
def E (G : V → Integral α) (a : V) (i j : Row) : Int :=
  if K.inc i a ∧ K.inc j a then G a (K.erase a i) (K.erase a j) else 0

theorem Dsym (i j : α) : K.D i j = K.D j i := by
  unfold D
  by_cases h : i=j <;> grind

theorem Msym (a : V) (i j : α) : K.M a i j = K.M a j i := by
  unfold M
  by_cases h : i=j <;> grind

theorem del_inj {i j : α} {a : V} (hi : K.has i a) (hj : K.has j a)
    (e : K.del a i = K.del a j) : i=j := by
  apply K.ext
  intro v
  by_cases he : v=a
  · subst v
    exact hi.trans hj.symm
  · have eq := congrArg (fun x => K.has x v) e
    simpa [K.hasDel hi, K.hasDel hj, he] using eq

theorem erase_inj {i j : Row} {a : V} (hi : K.inc i a) (hj : K.inc j a)
    (e : K.erase a i = K.erase a j) : i=j := by
  apply K.extRow
  intro v
  by_cases he : v=a
  · subst v
    exact hi.trans hj.symm
  · have eq := congrArg (fun x => K.has x v) e
    simpa [K.hasErase hi, K.hasErase hj, he] using eq

theorem present {i : α} {a : V} (hi : K.has i a) (j : α) :
    K.M a i j = -8 * K.D (K.del a i) j - 6 * K.D i j := by
  have h : ¬ (K.has j a ∧ K.del a j = i) := by
    rintro ⟨hj,h⟩
    have e := K.hasDel hj a
    rw [h,hi] at e
    simp at e
  have q : (-8 : Int)^(K.weight i) = -8 * (-8)^(K.weight (K.del a i)) := by
    rw [K.wtDel hi, Int.pow_succ, Int.mul_comm]
  simp only [M, down, D, h, hi, q]
  split <;> split <;> grind

theorem missing {i : α} {a : V} (hi : K.has i a) (j : α) :
    K.M a (K.del a i) j = K.D i j := by
  have hn : K.has (K.del a i) a = false := by simp [K.hasDel hi]
  by_cases e : i=j
  · subst j
    simp [M,down,D,hi,hn]
  · have h : ¬ (K.has j a ∧ K.del a j = K.del a i) := by
      rintro ⟨hj,h⟩
      exact e (K.del_inj hi hj h.symm)
    simp [M,down,D,e,hn,h]

theorem capped {i : α} {a : V} (hi : K.has i a = false)
    (hw : K.weight i = 10) (j : α) : K.M a i j = 0 := by
  have h : ¬ (K.has j a ∧ K.del a j = i) := by
    rintro ⟨hj,h⟩
    have e := K.wtDel hj
    rw [h,hw] at e
    have := K.small j
    omega
  simp [M,down,h,hi]


/-- For a both-endpoint row these are R, P, Q. For a one-endpoint column
only z is used, obtained by erasing its unique selected endpoint. -/
def basis (a b : V) (i : Row) : LocalBlocks.Frame α
  | .r => K.del a (K.erase b i)
  | .p => K.erase b i
  | .q => K.erase a i
  | .z => if K.inc i a then K.erase a i else K.erase b i

variable {a b : V} {i j : Row}

theorem hitP (hne : a ≠ b) (ha : K.inc i a) (hb : K.inc i b) :
    K.has (K.basis a b i .p) a := by
  simp [basis,K.hasErase hb,hne,ha]

theorem hitQ (hne : a ≠ b) (ha : K.inc i a) (hb : K.inc i b) :
    K.has (K.basis a b i .q) b := by
  simp [basis,K.hasErase ha,hne.symm,hb]

theorem erase_both (hne : a ≠ b) (ha : K.inc i a) (hb : K.inc i b) :
    K.basis a b i .r = K.del b (K.basis a b i .q) := by
  have hp := K.hitP hne ha hb
  have hq := K.hitQ hne ha hb
  apply K.ext
  intro v
  change K.has (K.del a (K.basis a b i .p)) v = _
  rw [K.hasDel hp,K.hasDel hq]
  simp only [basis,K.hasErase ha,K.hasErase hb]
  split <;> split <;> grind

theorem capP (a : V) (hb : K.inc i b) (j : α) :
    K.M b (K.basis a b i .p) j = 0 := by
  apply K.capped _ (K.wtErase hb)
  simp [K.hasErase hb]

theorem capQ (b : V) (ha : K.inc i a) (j : α) :
    K.M a (K.basis a b i .q) j = 0 := by
  apply K.capped _ (K.wtErase ha)
  simp [K.hasErase ha]

theorem rowsXP (hne : a ≠ b) (ha : K.inc i a) (hb : K.inc i b) :
    let f := K.basis a b i
    row f X (lift (K.M a)) = row f (ai X) (lift K.D) ∧
    row f X (lift (K.M b)) = row f (aj X) (lift K.D) ∧
    row f P (lift (K.M a)) = row f (ai P) (lift K.D) ∧
    row f P (lift (K.M b)) = row f (aj P) (lift K.D) := by
  let f := K.basis a b i
  have h₁ (k : α) : K.M a (f .r) k = K.D (f .p) k := K.missing (K.hitP hne ha hb) k
  have h₂ (k : α) : K.M b (f .r) k = K.D (f .q) k := by
    rw [show f .r = K.del b (f .q) from K.erase_both hne ha hb]
    exact K.missing (K.hitQ hne ha hb) k
  have h₃ (k : α) : K.M a (f .p) k = -8 * K.D (f .r) k - 6 * K.D (f .p) k :=
    K.present (K.hitP hne ha hb) k
  have h₄ (k : α) : K.M b (f .p) k = 0 := K.capP a hb k
  dsimp only
  refine ⟨?_,?_,?_,?_⟩ <;> funext k <;>
    simp only [row, LocalBlocks.linQ, X, P, ai, aj, lift, ← show f = K.basis a b i from rfl,
      h₁, h₂, h₃, h₄, Rat.intCast_sub, Rat.intCast_neg, Rat.intCast_mul,
      Rat.intCast_ofNat] <;> grind


theorem colsY (hne : a ≠ b) (ha : K.inc j a) (hb : K.inc j b) :
    let g := K.basis a b j
    col g Y (lift (K.M a)) = col g (ai Y) (lift K.D) ∧
    col g Y (lift (K.M b)) = col g (aj Y) (lift K.D) := by
  let g := K.basis a b j
  have h₁ (k : α) : K.M a k (g .r) = K.D k (g .p) := by
    rw [K.Msym, K.Dsym]
    exact K.missing (K.hitP hne ha hb) k
  have h₂ (k : α) : K.M b k (g .r) = K.D k (g .q) := by
    rw [K.Msym, K.Dsym, show g .r = K.del b (g .q) from K.erase_both hne ha hb]
    exact K.missing (K.hitQ hne ha hb) k
  have h₃ (k : α) : K.M b k (g .q) = -8 * K.D k (g .r) - 6 * K.D k (g .q) := by
    rw [K.Msym, K.Dsym k, K.Dsym k, show g .r = K.del b (g .q) from K.erase_both hne ha hb]
    exact K.present (K.hitQ hne ha hb) k
  have h₄ (k : α) : K.M a k (g .q) = 0 := by
    rw [K.Msym]
    exact K.capQ b ha k
  dsimp only
  refine ⟨?_,?_⟩ <;> funext k <;>
    simp only [col, LocalBlocks.linQ, Y, ai, aj, lift, ← show g = K.basis a b j from rfl,
      h₁, h₂, h₃, h₄, Rat.intCast_sub, Rat.intCast_neg, Rat.intCast_mul,
      Rat.intCast_ofNat] <;> grind

theorem colsZ (h : (K.inc j a ∧ K.inc j b = false) ∨ (K.inc j a = false ∧ K.inc j b)) :
    let g := K.basis a b j
    col g Z (lift (K.M a)) = col g (ai Z) (lift K.D) ∧
    col g Z (lift (K.M b)) = col g (aj Z) (lift K.D) := by
  let g := K.basis a b j
  have h₀ : K.has (g .z) a = false ∧ K.has (g .z) b = false ∧ K.weight (g .z) = 10 := by
    rcases h with ⟨ha,hb⟩ | ⟨ha,hb⟩
    · simp [g,basis,ha,K.hasErase ha,hb,K.wtErase ha]
    · simp [g,basis,ha,K.hasErase hb,K.wtErase hb]
  have h₁ (k : α) : K.M a k (g .z) = 0 := by
    rw [K.Msym]
    exact K.capped h₀.1 h₀.2.2 k
  have h₂ (k : α) : K.M b k (g .z) = 0 := by
    rw [K.Msym]
    exact K.capped h₀.2.1 h₀.2.2 k
  dsimp only
  refine ⟨?_,?_⟩ <;> funext k <;>
    simp only [col, LocalBlocks.linQ, Z, ai, aj, lift, ← show g = K.basis a b j from rfl,
      h₁, h₂, Rat.intCast_sub, Rat.intCast_mul, Rat.intCast_ofNat] <;> grind


/-- The only nonzero pairing contributing to the constant XY block is RR.
The row and column nine-sets agree exactly when the eleven-sets agree. -/
theorem coreXY (hne : a ≠ b) (ha : K.inc i a) (hb : K.inc i b)
    (ka : K.inc j a) (kb : K.inc j b) :
    LocalBlocks.constantPart (patch (K.basis a b i) (K.basis a b j) K.D) X Y =
    LocalBlocks.constantPart (diag (if i=j then 1 else 0) 0) X Y := by
  let f := K.basis a b i
  let g := K.basis a b j
  have fp : K.has (f .p) a := K.hitP hne ha hb
  have fq : K.has (f .q) a = false := by simp [f,basis,K.hasErase ha]
  have fr : K.has (f .r) b = false := by
    rw [show f .r = K.del b (f .q) from K.erase_both hne ha hb]
    exact (K.hasDel (K.hitQ hne ha hb) b).trans (ite_eq_left rfl)
  have gp : K.has (g .p) a := K.hitP hne ka kb
  have gq : K.has (g .q) b := K.hitQ hne ka kb
  have gqa : K.has (g .q) a = false := by simp [g,basis,K.hasErase ka]
  have gr : K.has (g .r) a = false := (K.hasDel gp a).trans (ite_eq_left rfl)
  have r9 : K.weight (f .r) = 9 := by
    have e : K.weight (f .p) = K.weight (f .r) + 1 := K.wtDel fp
    have e' : K.weight (f .p) = 10 := K.wtErase hb
    omega
  have equal : f .r = g .r ↔ i = j := by
    constructor
    · intro e
      exact K.erase_inj hb kb (K.del_inj fp gp e)
    · intro e
      subst j
      rfl
  have rr : K.D (f .r) (g .r) = (-8)^9 * (if i=j then 1 else 0) := by
    simp [D,equal,r9]
    split <;> decide
  have rq : K.D (f .r) (g .q) = 0 := by
    have ne : f .r ≠ g .q := by grind
    simp [D,ne]
  have pr : K.D (f .p) (g .r) = 0 := by
    have ne : f .p ≠ g .r := by grind
    simp [D,ne]
  have pq : K.D (f .p) (g .q) = 0 := by
    have ne : f .p ≠ g .q := by grind
    simp [D,ne]
  have qp : K.D (f .q) (g .p) = 0 := by
    have ne : f .q ≠ g .p := by grind
    simp [D,ne]
  simp [LocalBlocks.constantPart, LocalBlocks.pair, LocalBlocks.lin,
    X, Y, ai, aj, patch, diag, ← show f = K.basis a b i from rfl,
    ← show g = K.basis a b j from rfl, rr,rq,pr,pq,qp]

#print axioms coreXY
end Family
end RKFLimit
