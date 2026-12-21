import Main
import FullPatch

/-!
Local algebra for two groups of marked coordinates. A row containing a,b
represents the nine-set obtained by deleting those two marks. The two
correction vectors have arbitrary integer coefficients and independent
supports on ten-sets avoiding a,b. No symmetry is used for the errors.
-/
namespace RKFLimit.Marker
open LocalBlocks (Integral Square X Y Z ai aj row col lift diag constantPart
  pert comm scale Inverse Local Residue full_scaled)

variable {α Row V : Type}

/-- An integer linear combination. Repeated indices and signed coefficients
are allowed. -/
abbrev Combination (α : Type) := List (Int × α)

def sumZ (l : Combination α) (v : α → Int) : Int :=
  (l.map fun t => t.1 * v t.2).sum

def unit (z : α) : Form α := localForm (fun _ => z) Z

theorem unit_act (z : α) (v : α → Rat) : (unit z).act v = v z := by
  simp [unit,localForm,LocalBlocks.linQ,Z,Rat.zero_add,Rat.add_zero]

def addTerm (m : Int) (z : α) (x : Form α) : Form α where
  act v := (m : Rat) * (unit z).act v + x.act v
  lin := by
    intro c f g
    rw [Form.lin,Form.lin]
    grind

def augment (x : Form α) : Combination α → Form α
  | [] => x
  | (m,z) :: t => addTerm m z (augment x t)

theorem augment_act (x : Form α) (l : Combination α) (v : α → Rat) :
    (augment x l).act v = x.act v + (l.map fun t => (t.1 : Rat) * v t.2).sum := by
  induction l with
  | nil => simp [augment,Rat.add_zero]
  | cons t l ih =>
    obtain ⟨m,z⟩ := t
    simp only [augment,addTerm,unit_act,ih,List.map_cons,List.sum_cons]
    grind

theorem sumZ_zero (l : Combination α) : sumZ l (fun _ => 0) = 0 := by
  induction l with
  | nil => rfl
  | cons t l ih => simpa [sumZ] using ih

theorem extend_left (C : Square α) (x y : Form α) (l : Combination α)
    (e : Int) (v : α → Int)
    (h : Residue (Form.contract C x y / scale) e)
    (hz : ∀ t ∈ l, Residue (Form.contract C (unit t.2) y / scale) (v t.2)) :
    Residue (Form.contract C (augment x l) y / scale) (e + sumZ l v) := by
  induction l with
  | nil => simpa [sumZ,augment] using h
  | cons t l ih =>
    obtain ⟨m,z⟩ := t
    have h₁ := (Residue.ofInt m).mul (hz (m,z) (by simp))
    have h₂ := ih (fun t ht => hz t (by simp [ht]))
    have eq : Form.contract C (augment x ((m,z)::l)) y / scale =
        (m : Rat) * (Form.contract C (unit z) y / scale) +
        Form.contract C (augment x l) y / scale := by
      simp only [augment,addTerm,Form.contract,Rat.div_def]
      grind
    rw [eq,show e + sumZ ((m,z)::l) v = m * v z + (e + sumZ l v) by
      simp only [sumZ,List.map_cons,List.sum_cons]; grind]
    exact h₁.add h₂

theorem extend_right (C : Square α) (x y : Form α) (l : Combination α)
    (e : Int) (v : α → Int)
    (h : Residue (Form.contract C x y / scale) e)
    (hz : ∀ t ∈ l, Residue (Form.contract C x (unit t.2) / scale) (v t.2)) :
    Residue (Form.contract C x (augment y l) / scale) (e + sumZ l v) := by
  induction l with
  | nil => simpa [sumZ,augment] using h
  | cons t l ih =>
    obtain ⟨m,z⟩ := t
    have h₁ := (Residue.ofInt m).mul (hz (m,z) (by simp))
    have h₂ := ih (fun t ht => hz t (by simp [ht]))
    have eq : Form.contract C x (augment y ((m,z)::l)) / scale =
        (m : Rat) * (Form.contract C x (unit z) / scale) +
        Form.contract C x (augment y l) / scale := by
      simp only [augment,addTerm,Form.contract,Form.lin,Rat.div_def]
      grind
    rw [eq,show e + sumZ ((m,z)::l) v = m * v z + (e + sumZ l v) by
      simp only [sumZ,List.map_cons,List.sum_cons]; grind]
    exact h₁.add h₂


section
variable [DecidableEq α] [DecidableEq Row] [DecidableEq V]
variable (K : Family α Row V)

/-- A correction coordinate is a ten-set avoiding both selected marks. -/
def Outside (a b : V) (z : α) : Prop :=
  K.weight z = 10 ∧ K.has z a = false ∧ K.has z b = false

def SupportedZ (a b : V) (l : Combination α) : Prop :=
  ∀ t ∈ l, Outside K a b t.2

def left (a b : V) (s : Row) := localForm (K.basis a b s) X
def right (a b : V) (t : Row) := localForm (K.basis a b t) Y

theorem left_act (a b : V) (s : Row) (v : α → Rat) :
    (left K a b s).act v = v (K.erase b s) + 2 * v (K.del a (K.erase b s)) := by
  simp only [left,localForm,LocalBlocks.linQ,X,Family.basis]
  grind

theorem right_act (a b : V) (t : Row) (v : α → Rat) :
    (right K a b t).act v = v (K.erase a t) + 2 * v (K.del a (K.erase b t)) := by
  simp only [right,localForm,LocalBlocks.linQ,Y,Family.basis]
  grind

def pairComm (G : V → Integral α) (B : Square α) (a b : V) : Square α :=
  comm K.enum (pert (K.M a) (G a)) B (pert (K.M b) (G b))

variable {a b : V} {s t : Row}

private theorem outside_rows {z : α} (hz : Outside K a b z) :
    let f : LocalBlocks.Frame α := fun _ => z
    row f Z (lift (K.M a)) = row f (ai Z) (lift K.D) ∧
    row f Z (lift (K.M b)) = row f (aj Z) (lift K.D) := by
  have hi := K.capped hz.2.1 hz.1
  have hj := K.capped hz.2.2 hz.1
  dsimp only
  constructor <;> funext k <;>
    simp only [row,LocalBlocks.linQ,Z,ai,aj,lift,hi,hj] <;> grind

private theorem outside_cols {z : α} (hz : Outside K a b z) :
    let g : LocalBlocks.Frame α := fun _ => z
    col g Z (lift (K.M a)) = col g (ai Z) (lift K.D) ∧
    col g Z (lift (K.M b)) = col g (aj Z) (lift K.D) := by
  have hi (k : α) : K.M a k z = 0 := (K.Msym a k z).trans (K.capped hz.2.1 hz.1 k)
  have hj (k : α) : K.M b k z = 0 := (K.Msym b k z).trans (K.capped hz.2.2 hz.1 k)
  dsimp only
  constructor <;> funext k <;>
    simp only [col,LocalBlocks.linQ,Z,ai,aj,lift,hi,hj] <;> grind

/-- All four needed pairings, including the two different orientations of
the one-sided error terms. -/
theorem elementary {F : Integral α} (G : V → Integral α) {B : Square α}
    (hI : Inverse K.enum (pert K.D F) B) (hne : a ≠ b)
    (sa : K.inc s a) (sb : K.inc s b) (ta : K.inc t a) (tb : K.inc t b) :
    let C := pairComm K G B a b
    let x := left K a b s
    let y := right K a b t
    Residue (Form.contract C x y / scale)
      ((if s=t then 1 else 0) + G a (K.erase a s) (K.erase a t) +
        G b (K.erase b s) (K.erase b t)) ∧
    (∀ z, Outside K a b z → Residue (Form.contract C x (unit z) / scale)
      (G a (K.erase a s) z)) ∧
    (∀ z, Outside K a b z → Residue (Form.contract C (unit z) y / scale)
      (G b z (K.erase b t))) ∧
    (∀ z w, Outside K a b z → Outside K a b w →
      Residue (Form.contract C (unit z) (unit w) / scale) 0) := by
  have hB := hI.scaled_local K.unique K.complete K.weight K.small (fun _ _ => rfl)
  obtain ⟨hi,hj,_⟩ := K.rowsXP hne sa sb
  obtain ⟨ki,kj⟩ := K.colsY hne ta tb
  refine ⟨?_,?_,?_,?_⟩
  · exact full_scaled .x .y (cell_expansion (G a) (G b) hI hB
      (K.coreXY hne sa sb ta tb) hi hj ki kj)
  · intro z hz
    obtain ⟨li,lj⟩ := outside_cols K hz
    exact full_scaled .x .z (cell_expansion (δ:=0) (G a) (G b) hI hB
      (by simp [constantPart,LocalBlocks.pair,LocalBlocks.lin,LocalBlocks.Axis.vec,Z,ai,aj]) hi hj li lj)
  · intro z hz
    obtain ⟨li,lj⟩ := outside_rows K hz
    exact full_scaled .z .y (cell_expansion (δ:=0) (G a) (G b) hI hB
      (by simp [constantPart,LocalBlocks.pair,LocalBlocks.lin,LocalBlocks.Axis.vec,Z,ai,aj]) li lj ki kj)
  · intro z w hz hw
    obtain ⟨li,lj⟩ := outside_rows K hz
    obtain ⟨mi,mj⟩ := outside_cols K hw
    exact full_scaled .z .z (cell_expansion (δ:=0) (G a) (G b) hI hB
      (by simp [constantPart,LocalBlocks.pair,LocalBlocks.lin,Z,ai,aj]) li lj mi mj)


/-- The lifted right correction is read by G_a on the Q side. The lifted
left correction is read by G_b on the P side. -/
def target (G : V → Integral α) (a b : V) (s t : Row)
    (L R : Combination α) : Int :=
  (if s=t then 1 else 0) +
    (G a (K.erase a s) (K.erase a t) + sumZ R (G a (K.erase a s))) +
    (G b (K.erase b s) (K.erase b t) + sumZ L (fun z => G b z (K.erase b t)))

theorem patch {F : Integral α} (G : V → Integral α) {B : Square α}
    (hI : Inverse K.enum (pert K.D F) B) (hne : a ≠ b)
    (sa : K.inc s a) (sb : K.inc s b) (ta : K.inc t a) (tb : K.inc t b)
    {L R : Combination α} (hL : SupportedZ K a b L) (hR : SupportedZ K a b R) :
    Residue (Form.contract (pairComm K G B a b)
        (augment (left K a b s) L) (augment (right K a b t) R) / scale)
      (target K G a b s t L R) := by
  obtain ⟨hxy,hxz,hzy,hzz⟩ := elementary K G hI hne sa sb ta tb
  let C := pairComm K G B a b
  let x := left K a b s
  let y := right K a b t
  have hxr := extend_right C x y R _ (G a (K.erase a s)) hxy
    (fun z hz => hxz z.2 (hR z hz))
  have hzr (z : Int × α) (hz : z ∈ L) :
      Residue (Form.contract C (unit z.2) (augment y R) / scale) (G b z.2 (K.erase b t)) := by
    have e := extend_right C (unit z.2) y R _ (fun _ => 0) (hzy z.2 (hL z hz))
      (fun w hw => hzz z.2 w.2 (hL z hz) (hR w hw))
    rw [sumZ_zero,Int.add_zero] at e
    exact e
  have result := extend_left C x (augment y R) L _
    (fun z => G b z (K.erase b t)) hxr hzr
  exact result.change (by unfold target; omega)

end
#print axioms patch


/-- All marks use one and the same lifted decomposition, inverse and family
of perturbations. The two slice identities are exact over the rationals. -/
structure Lift [DecidableEq α] [DecidableEq Row] [DecidableEq V]
    (K : Family α Row V) (r : Nat) where
  F : Integral α
  G : V → Integral α
  B : Square α
  terms : List (Product α V)
  count : terms.length = r
  inv : Inverse K.enum (pert K.D F) B
  empty : liftSlice Product.d terms = pert K.D F
  single : ∀ a, liftSlice (fun p => p.w a) terms = pert (K.M a) (G a)

namespace Lift
variable [DecidableEq α] [DecidableEq Row] [DecidableEq V]
variable {K : Family α Row V} {r : Nat} (d : Lift K r)

include d in
theorem lower : K.enum.length ≤ r := d.count ▸ K.lengthAll d.F d.terms d.empty

theorem cost (a b : V) : Cost (2*(r-K.enum.length)) (pairComm K d.G d.B a b) := by
  obtain ⟨h₀,h₁,h₂⟩ := projected (fun p => p.w a) (fun p => p.w b) d.terms
  have e := sharedSurplus K.unique d.inv _ (h₀.trans d.empty)
    (h₁.trans (d.single a)) (h₂.trans (d.single b))
  rw [List.length_map,d.count] at e
  exact e.2

theorem patch {a b : V} {s t : Row} (hne : a ≠ b)
    (sa : K.inc s a) (sb : K.inc s b) (ta : K.inc t a) (tb : K.inc t b)
    {L R : Combination α} (hL : SupportedZ K a b L) (hR : SupportedZ K a b R) :
    Residue (Form.contract (pairComm K d.G d.B a b)
        (augment (left K a b s) L) (augment (right K a b t) R) / scale)
      (target K d.G a b s t L R) :=
  Marker.patch K d.G d.inv hne sa sb ta tb hL hR
end Lift

open Concrete

theorem from_lists [DecidableEq V] (vs : List V) (hd : vs.Nodup)
    (hall : ∀ a : V, a ∈ vs) (l : List (Restrict.Term (List V) (List V) (List V)))
    (E : List V → List V → List V → Int)
    (h : ∀ i j k, Restrict.tensor l i j k =
      (raw vs i j k : Rat) + LocalBlocks.lam * (E i j k : Rat)) :
    Nonempty (Lift (domain vs hd) l.length) := by
  let K := domain vs hd
  let U := fun i : Small vs => axis vs i.val
  let W := fun a => axis vs [a]
  obtain ⟨terms,hc,h₀,h₁⟩ := Restrict.simultaneous U U (axis vs []) W l rfl
  have t (z : List V) (i j : Small vs) := triple_lift vs hd i.val j.val z l E h
  let err : List V → Integral (Small vs) := fun z i j => (t z i j).choose
  obtain ⟨B,hI,_⟩ := LocalBlocks.perturbed_inverse K.unique K.complete
    K.weight K.small (D:=K.D) (fun _ _ => rfl) (err [])
  refine ⟨⟨err [],fun a => err [a],B,terms,hc,hI,?_,?_⟩⟩
  · rw [h₀]
    funext i j
    have eq := (t [] i j).choose_spec
    exact eq.trans (congrArg (fun z : Int => (z : Rat) + LocalBlocks.lam * (err [] i j : Rat))
      (empty_entry vs hd i j))
  · intro a
    rw [h₁]
    funext i j
    have eq := (t [a] i j).choose_spec
    exact eq.trans (congrArg (fun z : Int => (z : Rat) + LocalBlocks.lam * (err [a] i j : Rat))
      (single_entry vs hd i j a (hall a)))

/-- Works for every guard width, without a lower bound on k. -/
theorem from_integer {k : Nat} (d : Nat) (l : List (IntegerTerm (Bits k)))
    (h : ∀ x y z, ((2:Int)^(32+d)) ∣
      (integerTensor l x y z - 2^d * xorTarget x y z)) :
    Nonempty (Lift (domain (List.finRange k) (List.nodup_finRange k)) l.length) := by
  have hc (x y z : List (Fin k)) :
      ((2:Int)^(32+d)) ∣
        (integerTensor (l.map pull) x y z - 2^d * raw (List.finRange k) x y z) := by
    rw [pull_eq,raw_eq]
    exact h _ _ _
  obtain ⟨r,hr,E,he⟩ := normalize d (raw (List.finRange k)) (l.map pull) hc
  have e := from_lists (List.finRange k) (List.nodup_finRange k) List.mem_finRange r E he
  rw [hr, List.length_map] at e
  exact e

#print axioms Lift.cost
#print axioms Lift.patch
#print axioms from_integer


section Linear

/-- Any rational linear functional on the family of singleton slices. -/
def combine (T : V → Square α) (f : Form V) : Square α :=
  fun i j => f.act (fun a => T a i j)

theorem combine_terms (l : List (Product α V)) (f : Form V) :
    liftSlice (fun p => f.act p.w) l =
      combine (fun a => liftSlice (fun p => p.w a) l) f := by
  funext i j
  induction l with
  | nil => simp [combine,liftSlice,Form.zero]
  | cons p l ih =>
    change f.act p.w * p.v j * p.u i + liftSlice (fun q => f.act q.w) l i j =
      f.act (fun a => p.w a * p.v j * p.u i + liftSlice (fun q => q.w a) l i j)
    rw [Restrict.linear_end, ih]
    rfl

namespace Lift
variable [DecidableEq α] [DecidableEq Row] [DecidableEq V]
variable {K : Family α Row V} {r : Nat} (d : Lift K r)

def mixedSlice (f : Form V) : Square α :=
  combine (fun a => pert (K.M a) (d.G a)) f

def mixedComm (f g : Form V) : Square α :=
  comm K.enum (d.mixedSlice f) d.B (d.mixedSlice g)

theorem slice_eq (f : Form V) :
    liftSlice (fun p => f.act p.w) d.terms = d.mixedSlice f := by
  rw [combine_terms]
  simp only [d.single,mixedSlice]

/-- Both coefficient groups may be chosen after the shared lift is fixed.
The bound holds over the rationals for arbitrary linear combinations. -/
theorem costAny (f g : Form V) : Cost (2*(r-K.enum.length)) (d.mixedComm f g) := by
  obtain ⟨h₀,h₁,h₂⟩ := projected (fun p => f.act p.w) (fun p => g.act p.w) d.terms
  have e := sharedSurplus K.unique d.inv _ (h₀.trans d.empty)
    (h₁.trans (d.slice_eq f)) (h₂.trans (d.slice_eq g))
  rw [List.length_map,d.count] at e
  exact e.2

theorem contractedCost {β : Type} (f g : Form V) (x y : β → Form α) :
    Cost (2*(r-K.enum.length))
      (fun i j => Form.contract (d.mixedComm f g) (x i) (y j) / scale) := by
  have hc := (d.costAny f g).contract x y
  apply Cost.eqOf (hc.select id id (fun _ => 1) (fun _ => scale⁻¹))
  funext i j
  simp only [id,Rat.div_def]
  grind

end Lift
end Linear

#print axioms Lift.costAny
#print axioms Lift.contractedCost


/-- Explicit integer coefficients on the mark set. -/
def weights (l : Combination V) : Form V := augment (.off V) l

private theorem mixed_nil (U : V → Square α) :
    combine U (weights []) = (fun _ _ => 0) := rfl

private theorem mixed_cons (U : V → Square α) (m : Int) (i : V) (l : Combination V) :
    combine U (weights ((m,i)::l)) =
      fun x y => (m:Rat) * U i x y + combine U (weights l) x y := by
  funext x y
  simp only [combine,weights,augment,addTerm,unit_act]

private theorem comm_left (L : List α) (c : Rat) (M N B W : Square α) :
    comm L (fun x y => c * M x y + N x y) B W =
      fun x y => c * comm L M B W x y + comm L N B W x y := by
  funext i j
  simp only [comm,LocalBlocks.tri_add_left,LocalBlocks.tri_add_right,
    LocalBlocks.tri_scale_left,LocalBlocks.tri_scale_right]
  grind

private theorem comm_right (L : List α) (c : Rat) (M N B W : Square α) :
    comm L W B (fun x y => c * M x y + N x y) =
      fun x y => c * comm L W B M x y + comm L W B N x y := by
  funext i j
  simp only [comm,LocalBlocks.tri_add_left,LocalBlocks.tri_add_right,
    LocalBlocks.tri_scale_left,LocalBlocks.tri_scale_right]
  grind

private theorem contract_add (x y : Form α) (c : Rat) (M N : Square α) :
    Form.contract (fun i j => c * M i j + N i j) x y / scale =
      c * (Form.contract M x y / scale) + Form.contract N x y / scale := by
  simp only [Form.contract,Form.lin,Rat.div_def]
  grind

private theorem contract_zero (x y : Form α) :
    Form.contract (fun _ _ => 0) x y / scale = 0 := by
  simp [Form.contract,Form.zero,Rat.div_def]

private theorem zero_left (L : List α) (B W : Square α) :
    comm L (fun _ _ => 0) B W = (fun _ _ => 0) := by
  funext i j
  simp [comm,LocalBlocks.tri,LocalBlocks.total_zero]
  grind

private theorem zero_right (L : List α) (B W : Square α) :
    comm L W B (fun _ _ => 0) = (fun _ _ => 0) := by
  funext i j
  simp [comm,LocalBlocks.tri,LocalBlocks.total_zero]
  grind

private theorem mix_right (L : List α) (U : V → Square α) (B W : Square α)
    (x y : Form α) (l : Combination V) (e : V → Int)
    (h : ∀ t ∈ l, Residue (Form.contract (comm L W B (U t.2)) x y / scale) (e t.2)) :
    Residue (Form.contract (comm L W B (combine U (weights l))) x y / scale)
      (sumZ l e) := by
  induction l with
  | nil =>
    rw [mixed_nil,zero_right,contract_zero]
    exact Residue.zero
  | cons t l ih =>
    obtain ⟨m,i⟩ := t
    rw [mixed_cons,comm_right,contract_add]
    exact ((Residue.ofInt m).mul (h (m,i) (by simp))).add
      (ih (fun z hz => h z (by simp [hz])))

private theorem mix_left (L : List α) (U : V → Square α) (B W : Square α)
    (x y : Form α) (l : Combination V) (e : V → Int)
    (h : ∀ t ∈ l, Residue (Form.contract (comm L (U t.2) B W) x y / scale) (e t.2)) :
    Residue (Form.contract (comm L (combine U (weights l)) B W) x y / scale)
      (sumZ l e) := by
  induction l with
  | nil =>
    rw [mixed_nil,zero_left,contract_zero]
    exact Residue.zero
  | cons t l ih =>
    obtain ⟨m,i⟩ := t
    rw [mixed_cons,comm_left,contract_add]
    exact ((Residue.ofInt m).mul (h (m,i) (by simp))).add
      (ih (fun z hz => h z (by simp [hz])))

namespace Lift
variable [DecidableEq α] [DecidableEq Row] [DecidableEq V]
variable {K : Family α Row V} {r : Nat} (d : Lift K r)

/-- Bilinear summation of pairwise residues is valid before reduction as
soon as both compression forms are the same for all pairs. -/
theorem mixedResidue (A B : Combination V) (x y : Form α) (e : V → V → Int)
    (h : ∀ i ∈ A, ∀ j ∈ B,
      Residue (Form.contract (pairComm K d.G d.B i.2 j.2) x y / scale) (e i.2 j.2)) :
    Residue (Form.contract (d.mixedComm (weights A) (weights B)) x y / scale)
      (sumZ A fun a => sumZ B (e a)) := by
  let U := fun a => pert (K.M a) (d.G a)
  apply mix_left K.enum U d.B (combine U (weights B)) x y A
  intro i hi
  exact mix_right K.enum U d.B (U i.2) x y B (e i.2) (h i hi)
end Lift


/-- Extend a family of forms by integer linearity. The same multiplicity
and coefficient are used for the P term and for the 2R term. -/
def superpose {β : Type} (f : β → Form α) (l : Combination β) : Form α where
  act v := (weights l).act fun i => (f i).act v
  lin := by
    intro a u v
    simp only [Form.lin]

theorem superpose_act {β : Type} (f : β → Form α) (l : Combination β) (v : α → Rat) :
    (superpose f l).act v = (l.map fun t => (t.1 : Rat) * (f t.2).act v).sum := by
  simp only [superpose,weights,augment_act,Form.off,Rat.zero_add]

theorem superpose_left {β : Type} (C : Square α) (f : β → Form α) (y : Form α)
    (l : Combination β) (e : β → Int)
    (h : ∀ i ∈ l, Residue (Form.contract C (f i.2) y / scale) (e i.2)) :
    Residue (Form.contract C (superpose f l) y / scale) (sumZ l e) := by
  induction l with
  | nil =>
    have eq : Form.contract C (superpose f []) y / scale = 0 := by
      simp [Form.contract,superpose_act,Rat.div_def]
    rw [eq]
    exact Residue.zero
  | cons t l ih =>
    obtain ⟨m,i⟩ := t
    have eq : Form.contract C (superpose f ((m,i)::l)) y / scale =
        (m:Rat) * (Form.contract C (f i) y / scale) +
        Form.contract C (superpose f l) y / scale := by
      simp only [Form.contract,superpose_act,List.map_cons,List.sum_cons,Rat.div_def]
      grind
    rw [eq]
    exact ((Residue.ofInt m).mul (h (m,i) (by simp))).add
      (ih (fun z hz => h z (by simp [hz])))

theorem superpose_right {β : Type} (C : Square α) (x : Form α) (f : β → Form α)
    (l : Combination β) (e : β → Int)
    (h : ∀ i ∈ l, Residue (Form.contract C x (f i.2) / scale) (e i.2)) :
    Residue (Form.contract C x (superpose f l) / scale) (sumZ l e) := by
  induction l with
  | nil =>
    have eq : Form.contract C x (superpose f []) / scale = 0 := by
      simp [Form.contract,superpose_act,Rat.div_def,Form.zero]
    rw [eq]
    exact Residue.zero
  | cons t l ih =>
    obtain ⟨m,i⟩ := t
    have eq : Form.contract C x (superpose f ((m,i)::l)) / scale =
        (m:Rat) * (Form.contract C x (f i) / scale) +
        Form.contract C x (superpose f l) / scale := by
      simp only [Form.contract,superpose_act,List.map_cons,List.sum_cons,Form.lin,Rat.div_def]
      grind
    rw [eq]
    exact ((Residue.ofInt m).mul (h (m,i) (by simp))).add
      (ih (fun z hz => h z (by simp [hz])))

section
variable [DecidableEq α] [DecidableEq Row] [DecidableEq V]
variable (K : Family α Row V)

def SupportedRows (a b : V) (u : Combination Row) : Prop :=
  ∀ s ∈ u, K.inc s.2 a ∧ K.inc s.2 b

def liftedLeft (a b : V) (u : Combination Row) (L : Combination α) :=
  augment (superpose (left K a b) u) L

def liftedRight (a b : V) (v : Combination Row) (R : Combination α) :=
  augment (superpose (right K a b) v) R

def liftedTarget (G : V → Integral α) (a b : V) (u v : Combination Row)
    (L R : Combination α) : Int :=
  (sumZ u fun s =>
    (sumZ v fun t => (if s=t then 1 else 0) + G a (K.erase a s) (K.erase a t) +
      G b (K.erase b s) (K.erase b t)) + sumZ R (G a (K.erase a s))) +
  (sumZ L fun z => sumZ v (fun t => G b z (K.erase b t)))

/-- Arbitrary integer lifts of both subspace vectors, together with the
two independent correction vectors. Empty combinations are permitted. -/
theorem liftPatch {F : Integral α} (G : V → Integral α) {B : Square α}
    (hI : Inverse K.enum (pert K.D F) B) {a b : V} (hne : a ≠ b)
    {u v : Combination Row} (hu : SupportedRows K a b u) (hv : SupportedRows K a b v)
    {L R : Combination α} (hL : SupportedZ K a b L) (hR : SupportedZ K a b R) :
    Residue (Form.contract (pairComm K G B a b)
        (liftedLeft K a b u L) (liftedRight K a b v R) / scale)
      (liftedTarget K G a b u v L R) := by
  let C := pairComm K G B a b
  let x := left K a b
  let y := right K a b
  apply extend_left C (superpose x u) (liftedRight K a b v R) L
    (sumZ u fun s => (sumZ v fun t =>
      (if s=t then 1 else 0) + G a (K.erase a s) (K.erase a t) +
        G b (K.erase b s) (K.erase b t)) + sumZ R (G a (K.erase a s)))
    (fun z => sumZ v fun t => G b z (K.erase b t))
  · apply superpose_left
    intro i hi
    obtain ⟨sa,sb⟩ := hu i hi
    apply extend_right C (x i.2) (superpose y v) R _
      (G a (K.erase a i.2))
    · apply superpose_right C _ y v (fun t => (if i.2=t then 1 else 0) +
        G a (K.erase a i.2) (K.erase a t) + G b (K.erase b i.2) (K.erase b t))
      intro j hj
      obtain ⟨ta,tb⟩ := hv j hj
      exact (elementary K G hI hne sa sb ta tb).1
    · intro w hw
      exact (elementary K G hI hne sa sb sa sb).2.1 w.2 (hR w hw)
  · intro z hz
    have e : Residue (Form.contract C (unit z.2) (superpose y v) / scale)
        (sumZ v fun t => G b z.2 (K.erase b t)) := by
      apply superpose_right
      intro j hj
      obtain ⟨ta,tb⟩ := hv j hj
      exact (elementary K G hI hne ta tb ta tb).2.2.1 z.2 (hL z hz)
    have e' (w : Int × α) (hw : w ∈ R) :
        Residue (Form.contract C (unit z.2) (unit w.2) / scale) 0 := by
      obtain ⟨hi,hj⟩ := outside_rows K (hL z hz)
      obtain ⟨ki,kj⟩ := outside_cols K (hR w hw)
      have hB := hI.scaled_local K.unique K.complete K.weight K.small (fun _ _ => rfl)
      exact full_scaled .z .z (cell_expansion (δ:=0) (G a) (G b) hI hB
        (by simp [constantPart,LocalBlocks.pair,LocalBlocks.lin,Z,ai,aj]) hi hj ki kj)
    have res := extend_right C (unit z.2) (superpose y v) R _ (fun _ => 0) e e'
    rw [sumZ_zero,Int.add_zero] at res
    exact res

end
#print axioms liftPatch
#print axioms Lift.mixedResidue


/-- Explicit rational weights. This includes specialization of both
coefficient vectors to powers of a common rational parameter. -/
def weighted (S : List V) (p : V → Rat) : Form V where
  act v := (S.map fun a => p a * v a).sum
  lin := by
    intro c u v
    induction S with
    | nil => simp [Rat.zero_add]
    | cons a S ih =>
      simp only [List.map_cons,List.sum_cons]
      grind

private theorem combine_cons (S : List V) (a : V) (p : V → Rat) (U : V → Square α) :
    combine U (weighted (a::S) p) =
      fun i j => p a * U a i j + combine U (weighted S p) i j := rfl

private theorem weighted_right (L : List α) (U : V → Square α) (B W : Square α)
    (x y : Form α) (S : List V) (p : V → Rat) :
    Form.contract (comm L W B (combine U (weighted S p))) x y / scale =
      (S.map fun a => p a * (Form.contract (comm L W B (U a)) x y / scale)).sum := by
  induction S with
  | nil =>
    change Form.contract (comm L W B (fun _ _ => 0)) x y / scale = 0
    rw [zero_right,contract_zero]
  | cons a S ih => rw [combine_cons,comm_right,contract_add,ih]; rfl

private theorem weighted_left (L : List α) (U : V → Square α) (B W : Square α)
    (x y : Form α) (S : List V) (p : V → Rat) :
    Form.contract (comm L (combine U (weighted S p)) B W) x y / scale =
      (S.map fun a => p a * (Form.contract (comm L (U a) B W) x y / scale)).sum := by
  induction S with
  | nil =>
    change Form.contract (comm L (fun _ _ => 0) B W) x y / scale = 0
    rw [zero_left,contract_zero]
  | cons a S ih => rw [combine_cons,comm_left,contract_add,ih]; rfl

namespace Lift
variable [DecidableEq α] [DecidableEq Row] [DecidableEq V]
variable {K : Family α Row V} {r : Nat} (d : Lift K r)

def coeff (x y : Form α) (a b : V) : Rat :=
  Form.contract (pairComm K d.G d.B a b) x y / scale

theorem evaluate (A B : List V) (p q : V → Rat) (x y : Form α) :
    Form.contract (d.mixedComm (weighted A p) (weighted B q)) x y / scale =
      (A.map fun a => p a * (B.map fun b => q b * d.coeff x y a b).sum).sum := by
  unfold mixedComm mixedSlice
  rw [weighted_left]
  simp only [weighted_right]
  rfl

theorem weightedCost {β : Type} (A B : List V) (p q : V → Rat) (x y : β → Form α) :
    Cost (2*(r-K.enum.length)) (fun i j =>
      (A.map fun a => p a * (B.map fun b => q b * d.coeff (x i) (y j) a b).sum).sum) := by
  apply Cost.eqOf (d.contractedCost (weighted A p) (weighted B q) x y)
  funext i j
  exact (d.evaluate A B p q (x i) (y j)).symm

end Lift
#print axioms Lift.weightedCost


section Diagonal

theorem sumZ_congr {l : Combination α} {f g : α → Int}
    (h : ∀ t ∈ l, f t.2 = g t.2) : sumZ l f = sumZ l g := by
  unfold sumZ
  apply congrArg List.sum
  apply List.map_congr_left
  intro t ht
  rw [h t ht]

theorem sumZ_add (l : Combination α) (f g : α → Int) :
    sumZ l (fun i => f i + g i) = sumZ l f + sumZ l g := by
  induction l <;> simp only [sumZ,List.map_cons,List.sum_cons,List.map_nil,List.sum_nil] at * <;>
    grind

theorem sumZ_mul (l : Combination α) (a : Int) (f : α → Int) :
    sumZ l (fun i => a * f i) = a * sumZ l f := by
  induction l <;> simp only [sumZ,List.map_cons,List.sum_cons,List.map_nil,List.sum_nil] at * <;>
    grind

theorem sumZ_swap {β : Type} (l : Combination α) (r : Combination β) (f : α → β → Int) :
    sumZ l (fun i => sumZ r (f i)) = sumZ r fun j => sumZ l fun i => f i j := by
  induction l with
  | nil => exact (sumZ_zero r).symm
  | cons t l ih =>
    change t.1 * sumZ r (f t.2) + sumZ l (fun i => sumZ r (f i)) =
      sumZ r (fun j => t.1 * f t.2 j + sumZ l (fun i => f i j))
    rw [sumZ_add,sumZ_mul,ih]

theorem sumZ_even {l : Combination α} {f : α → Int}
    (h : ∀ t ∈ l, (2:Int) ∣ f t.2) : (2:Int) ∣ sumZ l f := by
  induction l with
  | nil => exact ⟨0,rfl⟩
  | cons t l ih =>
    obtain ⟨a,ha⟩ := h t (by simp)
    obtain ⟨b,hb⟩ := ih (fun i hi => h i (by simp [hi]))
    refine ⟨t.1 * a + b,?_⟩
    change t.1 * f t.2 + sumZ l f = _
    rw [ha,hb]
    grind

variable [DecidableEq α] [DecidableEq Row] [DecidableEq V]
variable (K : Family α Row V)

/-- Off the selected diagonal this is just G. Only the entries supported
on ten-sets avoiding the relevant mark are queried by the two kernels. -/
def err (G : V → Integral α) (D : V → α → Int) (a : V) (x y : α) : Int :=
  G a x y - if x=y then D a x else 0

def rightPair (G : V → Integral α) (a : V) (v : Combination Row)
    (R : Combination α) (s : Row) : Int :=
  (sumZ v fun t => G a (K.erase a s) (K.erase a t)) +
    sumZ R (G a (K.erase a s))

def leftPair (G : V → Integral α) (b : V) (u : Combination Row)
    (L : Combination α) (t : Row) : Int :=
  (sumZ u fun s => G b (K.erase b s) (K.erase b t)) +
    sumZ L (fun z => G b z (K.erase b t))

def diagonal (D : V → α → Int) (a b : V) (s t : Row) : Int :=
  if s=t then 1 + D a (K.erase a s) + D b (K.erase b s) else 0

private theorem outside_ne {a b : V} {s : Row} (hne : a ≠ b)
    (ha : K.inc s a) (hb : K.inc s b) {z : α} (hz : Outside K a b z) :
    K.erase a s ≠ z ∧ z ≠ K.erase b s := by
  have hq : K.has (K.erase a s) b := K.hitQ hne ha hb
  have hp : K.has (K.erase b s) a := K.hitP hne ha hb
  obtain ⟨_,hz₁,hz₂⟩ := hz
  grind

private theorem base_split {a b : V} {s t : Row} (G : V → Integral α) (D : V → α → Int)
    (sa : K.inc s a) (sb : K.inc s b) (ta : K.inc t a) (tb : K.inc t b) :
    (if s=t then 1 else 0) + G a (K.erase a s) (K.erase a t) +
      G b (K.erase b s) (K.erase b t) =
    diagonal K D a b s t + err G D a (K.erase a s) (K.erase a t) +
      err G D b (K.erase b s) (K.erase b t) := by
  by_cases e : s=t
  · subst t
    simp [diagonal,err]
    grind
  · have ea : K.erase a s ≠ K.erase a t := fun p => e (K.erase_inj sa ta p)
    have eb : K.erase b s ≠ K.erase b t := fun p => e (K.erase_inj sb tb p)
    simp [diagonal,err,e,ea,eb]


/-- Exact integer decomposition of the residue representative. Only the
right action of the a-error and the left action of the b-error survive. -/
theorem split_target (G : V → Integral α) (D : V → α → Int)
    {a b : V} (hne : a ≠ b)
    {u v : Combination Row} (hu : SupportedRows K a b u) (hv : SupportedRows K a b v)
    {L R : Combination α} (hL : SupportedZ K a b L) (hR : SupportedZ K a b R) :
    liftedTarget K G a b u v L R =
      (sumZ u fun s => sumZ v (diagonal K D a b s)) +
      sumZ u (rightPair K (err G D) a v R) + sumZ v (leftPair K (err G D) b u L) := by
  let ea := fun s t => err G D a (K.erase a s) (K.erase a t)
  let eb := fun s t => err G D b (K.erase b s) (K.erase b t)
  let ebZ := fun z t => err G D b z (K.erase b t)
  let orig := fun s t => (if s=t then 1 else 0) + G a (K.erase a s) (K.erase a t) +
    G b (K.erase b s) (K.erase b t)
  have e₁ : (sumZ u fun s => sumZ v (orig s) + sumZ R (G a (K.erase a s))) =
      (sumZ u fun s => sumZ v (diagonal K D a b s) +
        rightPair K (err G D) a v R s + sumZ v (eb s)) := by
    apply sumZ_congr
    intro i hi
    obtain ⟨sa,sb⟩ := hu i hi
    have eR : sumZ R (G a (K.erase a i.2)) = sumZ R (err G D a (K.erase a i.2)) := by
      apply sumZ_congr
      intro z hz
      simp [err,(outside_ne K hne sa sb (hR z hz)).1]
    have e : sumZ v (orig i.2) = sumZ v (fun t =>
        diagonal K D a b i.2 t + ea i.2 t + eb i.2 t) := by
      apply sumZ_congr
      intro j hj
      exact base_split K G D sa sb (hv j hj).1 (hv j hj).2
    rw [e,eR,sumZ_add,sumZ_add]
    unfold rightPair ea
    grind
  have e₂ : (sumZ L fun z => sumZ v (fun t => G b z (K.erase b t))) =
      sumZ L (fun z => sumZ v (ebZ z)) := by
    apply sumZ_congr
    intro z hz
    apply sumZ_congr
    intro j hj
    simp [ebZ,err,(outside_ne K hne (hv j hj).1 (hv j hj).2 (hL z hz)).2]
  change (sumZ u fun s => sumZ v (orig s) + sumZ R (G a (K.erase a s))) + _ = _
  rw [e₁,e₂,sumZ_add,sumZ_add,sumZ_swap u v eb,sumZ_swap L v ebZ,Int.add_assoc
    ((sumZ u fun s => sumZ v (diagonal K D a b s)) + _)]
  rw [← sumZ_add v]
  rfl

/-- When the two error kernels vanish modulo two the bilinear form is
diagonal on the background indices, with no transpose of either error. -/
theorem clean_patch {F : Integral α} (G : V → Integral α) {B : Square α}
    (hI : Inverse K.enum (pert K.D F) B) (D : V → α → Int)
    {a b : V} (hne : a ≠ b)
    {u v : Combination Row} (hu : SupportedRows K a b u) (hv : SupportedRows K a b v)
    {L R : Combination α} (hL : SupportedZ K a b L) (hR : SupportedZ K a b R)
    (hr : ∀ i ∈ u, (2:Int) ∣ rightPair K (err G D) a v R i.2)
    (hl : ∀ j ∈ v, (2:Int) ∣ leftPair K (err G D) b u L j.2) :
    Residue (Form.contract (pairComm K G B a b)
        (liftedLeft K a b u L) (liftedRight K a b v R) / scale)
      (sumZ u fun s => sumZ v (diagonal K D a b s)) := by
  have h := liftPatch K G hI hne hu hv hL hR
  rw [split_target K G D hne hu hv hL hR] at h
  have er := sumZ_even hr
  have el := sumZ_even hl
  exact h.change (by omega)

end Diagonal

#print axioms split_target
#print axioms clean_patch


private theorem pow_sum (t : Rat) (i j : Nat) : t^(i+j) = t^i * t^j := by
  induction j with
  | zero => simp
  | succ j ih =>
    rw [← Nat.add_assoc,Rat.pow_succ,ih,Rat.pow_succ]
    grind

private theorem flat_inner (B : List V) (i : Nat) (q : V → Nat) (t : Rat)
    (f : V → Rat) :
    (B.map fun b => t^(i+q b) * f b).sum = t^i * (B.map fun b => t^(q b) * f b).sum := by
  induction B with
  | nil => simp
  | cons b B ih =>
    rw [List.map_cons,List.sum_cons,ih,List.map_cons,List.sum_cons,pow_sum]
    grind

theorem flat_sum (A B : List V) (p q : V → Nat) (t : Rat) (f : V → V → Rat) :
    ((A.flatMap fun a => B.map fun b => (a,b)).map fun e =>
      t^(p e.1 + q e.2) * f e.1 e.2).sum =
      (A.map fun a => t^(p a) * (B.map fun b => t^(q b) * f a b).sum).sum := by
  induction A with
  | nil => rfl
  | cons a A ih =>
    rw [List.flatMap_cons,List.map_append,List.sum_append,ih,List.map_cons,List.sum_cons]
    simp only [List.map_map,Function.comp_def,flat_inner]

namespace Lift
variable [DecidableEq α] [DecidableEq Row] [DecidableEq V]
variable {K : Family α Row V} {r : Nat} (d : Lift K r)

/-- The univariate specialization uses the sum of both exponents on each
edge. This bound holds for every rational parameter t. -/
theorem flatCost {β : Type} (edges : List (V × V)) (A B : List V)
    (he : edges = A.flatMap fun a => B.map fun b => (a,b))
    (p q : V → Nat) (t : Rat) (x y : β → Form α) :
    Cost (2*(r-K.enum.length)) (fun i j =>
      (edges.map fun e => t^(p e.1 + q e.2) * d.coeff (x i) (y j) e.1 e.2).sum) := by
  subst edges
  apply Cost.eqOf (d.weightedCost A B (fun a => t^(p a)) (fun b => t^(q b)) x y)
  funext i j
  exact flat_sum A B p q t (d.coeff (x i) (y j))

end Lift

#print axioms Lift.flatCost
end RKFLimit.Marker
