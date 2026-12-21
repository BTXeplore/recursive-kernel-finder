import Glue

/-!
A single list of rank-one products represents the empty and all singleton
slices at once. Projection to any pair preserves the list length, including
terms whose coefficient on the empty slice vanishes.
-/
open LocalBlocks (Square Integral pert)
namespace RKFLimit

structure Product (α V : Type) where
  u : α → Rat
  v : α → Rat
  d : Rat
  w : V → Rat

variable {α Row V : Type}

noncomputable def liftSlice (c : Product α V → Rat) (l : List (Product α V)) : Square α :=
  fun i j => (l.map fun p => c p * p.v j * p.u i).sum

def Product.project (b c : Product α V → Rat) (p : Product α V) : SharedTerm α :=
  ⟨p.u,p.v,p.d,b p,c p⟩

theorem projected (b c : Product α V → Rat) (l : List (Product α V)) :
    let r := l.map (Product.project b c)
    sharedSlice SharedTerm.a r = liftSlice Product.d l ∧
    sharedSlice SharedTerm.b r = liftSlice b l ∧
    sharedSlice SharedTerm.c r = liftSlice c l := by
  refine ⟨?_,?_,?_⟩ <;> funext i j <;>
    simp [sharedSlice,liftSlice,Function.comp_def,Product.project]

namespace Family
variable [DecidableEq α] [DecidableEq Row] [DecidableEq V]
variable (K : Family α Row V)

/-- The empty slice suffices for this bound, even for an empty vertex type. -/
theorem lengthAll (F : Integral α) (l : List (Product α V))
    (hD : liftSlice Product.d l = pert K.D F) : K.enum.length ≤ l.length := by
  obtain ⟨B,hI,_⟩ := LocalBlocks.perturbed_inverse K.unique K.complete
    K.weight K.small (D:=K.D) (fun _ _ => rfl) F
  obtain ⟨hd,hb,hc⟩ := projected Product.d Product.d l
  have h := sharedLength K.unique hI _ (hd.trans hD) hb hc
  rw [List.length_map] at h
  exact h

theorem glueAll (F : Integral α) (G : V → Integral α)
    (l : List (Product α V)) {s : Nat} (hc : l.length = K.enum.length + s)
    (hD : liftSlice Product.d l = pert K.D F)
    (hM : ∀ a, liftSlice (fun p => p.w a) l = pert (K.M a) (G a))
    (a b : V) (hne : a ≠ b) :
    ∃ f : Frame α Row, Cost (2*s) f.comm ∧
      ∀ i j, K.inc i a → K.inc i b →
        Nonempty (f.Cell i j ((if i=j then 1 else 0) + K.E G a i j + K.E G b i j)) := by
  obtain ⟨hd,hi,hj⟩ := projected (fun p => p.w a) (fun p => p.w b) l
  exact K.glue a b hne F G _ (by rw [List.length_map,hc])
    (hd.trans hD) (hi.trans (hM a)) (hj.trans (hM b))

end Family
#print axioms Family.lengthAll
#print axioms Family.glueAll


/-! Restriction of all three tensor axes by arbitrary linear functionals. -/
namespace Restrict

structure Term (A B C : Type) where
  u : A → Rat
  v : B → Rat
  w : C → Rat

variable {A B C : Type}

def tensor (l : List (Term A B C)) (x : A) (y : B) (z : C) : Rat :=
  (l.map fun t => t.w z * t.v y * t.u x).sum

def slice (U : α → Form A) (W : α → Form B) (e : Form C)
    (T : A → B → C → Rat) : Square α :=
  fun i j => (U i).act fun x => (W j).act fun y => e.act (T x y)

def product (U : α → Form A) (W : α → Form B) (d : Form C) (w : V → Form C)
    (t : Term A B C) : Product α V :=
  ⟨fun i => (U i).act t.u, fun j => (W j).act t.v, d.act t.w, fun a => (w a).act t.w⟩

theorem linear_end (f : Form A) (u v : A → Rat) (a b : Rat) :
    f.act (fun x => u x * a * b + v x) = f.act u * a * b + f.act v := by
  have eq : (fun x => u x * a * b + v x) = (fun x => (a*b) * u x + v x) := by
    funext x
    grind
  rw [eq,f.lin]
  grind

theorem linear_mid (f : Form A) (u v : A → Rat) (a b : Rat) :
    f.act (fun x => a * u x * b + v x) = a * f.act u * b + f.act v := by
  have eq : (fun x => a * u x * b + v x) = (fun x => (a*b) * u x + v x) := by
    funext x
    grind
  rw [eq,f.lin]
  grind

theorem slice_cons (U : α → Form A) (W : α → Form B) (e : Form C)
    (t : Term A B C) (l : List (Term A B C)) (i j : α) :
    slice U W e (tensor (t::l)) i j =
      e.act t.w * (W j).act t.v * (U i).act t.u + slice U W e (tensor l) i j := by
  have eq : tensor (t::l) = (fun x y z => t.w z * t.v y * t.u x + tensor l x y z) := rfl
  rw [eq]
  simp only [slice, linear_end, linear_mid, Form.lin]

/-- Apply any input and output linear maps termwise. There is exactly one
resulting simultaneous product per original product. -/
theorem slices (U : α → Form A) (W : α → Form B) (d : Form C) (w : V → Form C)
    (l : List (Term A B C)) :
    let r := l.map (product U W d w)
    r.length = l.length ∧
    liftSlice Product.d r = slice U W d (tensor l) ∧
    ∀ a, liftSlice (fun p => p.w a) r = slice U W (w a) (tensor l) := by
  have nil : tensor ([] : List (Term A B C)) = (fun _ _ _ => 0) := rfl
  refine ⟨List.length_map _, ?_, ?_⟩
  · funext i j
    induction l with
    | nil => simp [liftSlice,slice,nil,Form.zero]
    | cons t l ih => rw [slice_cons, ← ih]; rfl
  · intro a
    funext i j
    induction l with
    | nil => simp [liftSlice,slice,nil,Form.zero]
    | cons t l ih => rw [slice_cons, ← ih]; rfl

theorem simultaneous (U : α → Form A) (W : α → Form B) (d : Form C) (w : V → Form C)
    (l : List (Term A B C)) {T : A → B → C → Rat} (h : tensor l = T) :
    ∃ r : List (Product α V), r.length = l.length ∧
      liftSlice Product.d r = slice U W d T ∧
      ∀ a, liftSlice (fun p => p.w a) r = slice U W (w a) T := by
  subst T
  exact ⟨_,slices U W d w l⟩

#print axioms simultaneous
end Restrict
end RKFLimit
