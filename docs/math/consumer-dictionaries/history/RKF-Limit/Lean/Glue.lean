import Family
import JoinBlocks
import Construct
import LocalInverse

/-!
Realize a pair of coordinates as a row-masked frame on the eleven-sets.
The two endpoint errors are defined once for all pairs by Family.E.
-/
open LocalBlocks (Integral Square Slot Coeff X Y Z P ai aj lift row col patch
  diag constantPart linearPart block pert comm Inverse Local Expansion ordered_expansion)
namespace RKFLimit

variable {α Row V : Type}

def localForm (f : LocalBlocks.Frame α) (p : Coeff) : Form α where
  act x := LocalBlocks.linQ p (fun s => x (f s))
  lin := by
    intro c x y
    unfold LocalBlocks.linQ
    grind

theorem cell_expansion {L : List α} {f g : LocalBlocks.Frame α} {p q : Coeff}
    {D U W F : Integral α} {B : Square α} {δ : Int}
    (G H : Integral α) (hI : Inverse L (pert D F) B)
    (hB : ∀ i j, Local (2^30 * B i j))
    (hD : constantPart (patch f g D) p q = constantPart (diag δ 0) p q)
    (hi : row f p (lift U) = row f (ai p) (lift D))
    (hj : row f p (lift W) = row f (aj p) (lift D))
    (ki : col g q (lift U) = col g (ai q) (lift D))
    (kj : col g q (lift W) = col g (aj q) (lift D)) :
    Expansion (Form.contract (comm L (pert U G) B (pert W H))
      (localForm f p) (localForm g q))
      (constantPart (diag δ 0) p q)
      (linearPart (patch f g F) (patch f g G) (patch f g H) p q) := by
  change Expansion (block _ _ _ _ _) _ _
  rw [LocalBlocks.block_comm, ← hD]
  exact (ordered_expansion G H hI hB hi kj).sub (ordered_expansion H G hI hB hj ki)

namespace Family
variable [DecidableEq α] [DecidableEq Row] [DecidableEq V]
variable (K : Family α Row V)

def classify (a b : V) (j : Row) : Col :=
  match K.inc j a, K.inc j b with
  | true, true => .both
  | true, false => .first
  | false, true => .second
  | false, false => .neither

def frame (a b : V) (C : Square α) : Frame α Row where
  comm := C
  x i := localForm (K.basis a b i) X
  y i := localForm (K.basis a b i) Y
  p i := localForm (K.basis a b i) P
  z i := localForm (K.basis a b i) Z
  col := K.classify a b

def target (G : V → Integral α) (a b : V) (i j : Row) : Int :=
  (if i=j then 1 else 0) + K.E G a i j + K.E G b i j

theorem label {a b : V} {i : Row} (ha : K.inc i a) (hb : K.inc i b)
    (G : V → Integral α) (j : Row) :
    K.target G a b i j = match K.classify a b j with
      | .both => (if i=j then 1 else 0) +
          patch (K.basis a b i) (K.basis a b j) (G a) .q .q +
          patch (K.basis a b i) (K.basis a b j) (G b) .p .p
      | .first => patch (K.basis a b i) (K.basis a b j) (G a) .q .z
      | .second => patch (K.basis a b i) (K.basis a b j) (G b) .p .z
      | .neither => 0 := by
  cases hj : K.inc j a <;> cases hk : K.inc j b
  · have ne : i ≠ j := by grind
    simp [classify,target,E,hj,hk,ne]
  · have ne : i ≠ j := by grind
    simp [classify,target,E,hj,hk,ne,hb,patch,basis]
  · have ne : i ≠ j := by grind
    simp [classify,target,E,hj,hk,ne,ha,patch,basis]
  · simp [classify,target,E,hj,hk,ha,hb,patch,basis]


theorem both_iff {a b : V} {j : Row} :
    K.classify a b j = .both ↔ K.inc j a ∧ K.inc j b := by
  cases h : K.inc j a <;> cases k : K.inc j b <;> simp [classify,h,k]

theorem first_iff {a b : V} {j : Row} :
    K.classify a b j = .first ↔ K.inc j a ∧ K.inc j b = false := by
  cases h : K.inc j a <;> cases k : K.inc j b <;> simp [classify,h,k]

theorem second_iff {a b : V} {j : Row} :
    K.classify a b j = .second ↔ K.inc j a = false ∧ K.inc j b := by
  cases h : K.inc j a <;> cases k : K.inc j b <;> simp [classify,h,k]

/-- For one valid row the certificate works on every column, including
columns that contain only one endpoint, and even if the Z class is empty. -/
def cell {a b : V} (hne : a ≠ b) (F : Integral α) (G : V → Integral α)
    {B : Square α} (hI : Inverse K.enum (pert K.D F) B)
    (hB : ∀ i j, Local (2^30 * B i j))
    (i j : Row) (ha : K.inc i a) (hb : K.inc i b) :
    (K.frame a b (comm K.enum (pert (K.M a) (G a)) B (pert (K.M b) (G b)))).Cell i j
      (K.target G a b i j) where
  delta := if i=j then 1 else 0
  zz := 0
  F := patch (K.basis a b i) (K.basis a b j) F
  Gi := patch (K.basis a b i) (K.basis a b j) (G a)
  Gj := patch (K.basis a b i) (K.basis a b j) (G b)
  xy := by
    intro h
    obtain ⟨ka,kb⟩ := K.both_iff.mp (show K.classify a b j = .both from h)
    obtain ⟨hi,hj,_⟩ := K.rowsXP hne ha hb
    obtain ⟨ki,kj⟩ := K.colsY hne ka kb
    exact cell_expansion (G a) (G b) hI hB (K.coreXY hne ha hb ka kb) hi hj ki kj
  xz := by
    intro h
    have hcol := K.first_iff.mp (show K.classify a b j = .first from h)
    obtain ⟨hi,hj,_⟩ := K.rowsXP hne ha hb
    obtain ⟨ki,kj⟩ := K.colsZ (Or.inl hcol)
    apply cell_expansion (G a) (G b) hI hB _ hi hj ki kj
    simp [constantPart,LocalBlocks.pair,LocalBlocks.lin,Z,ai,aj]
  pz := by
    intro h
    have hcol := K.second_iff.mp (show K.classify a b j = .second from h)
    obtain ⟨_,_,hi,hj⟩ := K.rowsXP hne ha hb
    obtain ⟨ki,kj⟩ := K.colsZ (Or.inr hcol)
    apply cell_expansion (G a) (G b) hI hB _ hi hj ki kj
    simp [constantPart,LocalBlocks.pair,LocalBlocks.lin,Z,ai,aj]
  labels := K.label ha hb G j

/-- One edge of the global argument. All inputs are common slice
decompositions and the elementary membership/deletion laws of Family. -/
theorem glue (a b : V) (hne : a ≠ b) (F : Integral α) (G : V → Integral α)
    (l : List (SharedTerm α)) {s : Nat} (hc : l.length = K.enum.length + s)
    (hD : sharedSlice SharedTerm.a l = pert K.D F)
    (hi : sharedSlice SharedTerm.b l = pert (K.M a) (G a))
    (hj : sharedSlice SharedTerm.c l = pert (K.M b) (G b)) :
    ∃ f : Frame α Row, Cost (2*s) f.comm ∧
      ∀ i j, K.inc i a → K.inc i b →
        Nonempty (f.Cell i j ((if i=j then 1 else 0) + K.E G a i j + K.E G b i j)) := by
  obtain ⟨B,hI,hB⟩ := LocalBlocks.perturbed_inverse K.unique K.complete
    K.weight K.small (D:=K.D) (fun _ _ => rfl) F
  let C := comm K.enum (pert (K.M a) (G a)) B (pert (K.M b) (G b))
  refine ⟨K.frame a b C, sharedCommCost K.unique hI l hc hD hi hj, ?_⟩
  intro i j ha hb
  exact ⟨K.cell hne F G hI hB i j ha hb⟩

#print axioms glue
end Family
end RKFLimit
