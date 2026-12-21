import LocalBlocks

/-!
The complete compressed matrix on X, Y, Z, including the reverse blocks.
Ordered entries of Gi and Gj remain independent throughout.
-/
namespace LocalBlocks

inductive Axis where
  | x | y | z
  deriving DecidableEq

def Axis.vec : Axis → Coeff
  | .x => X
  | .y => Y
  | .z => Z

/-- Integer representatives for the nine residues. Both off-diagonal
blocks use the same ordered arguments of the perturbation matrices. -/
def reducedEntry (δ : Int) (Gi Gj : Patch) : Axis → Axis → Int
  | .x, .x => Gi .p .q - Gi .q .p
  | .y, .y => Gj .p .q - Gj .q .p
  | .x, .y | .y, .x => δ + Gi .q .q + Gj .p .p
  | .x, .z => Gi .q .z
  | .y, .z => Gj .p .z
  | .z, .x => Gi .z .q
  | .z, .y => Gj .z .p
  | .z, .z => 0

theorem full_scaled {v : Rat} {δ ζ : Int} {F Gi Gj : Patch} (r c : Axis)
    (h : Expansion v (constantPart (diag δ ζ) r.vec c.vec)
      (linearPart F Gi Gj r.vec c.vec)) :
    Residue (v / scale) (reducedEntry δ Gi Gj r c) := by
  apply h.scaled
  clear h
  cases r <;> cases c <;>
    simp [constantPart, linearPart, pair, lin, ai, aj, Axis.vec, X, Y, Z, diag, reducedEntry] <;>
    omega

theorem all_nine {α : Type} {L : List α} {f g : Frame α}
    {D Mi Mj F : Integral α} {B : Square α} {δ ζ : Int}
    (Gi Gj : Integral α) (hI : Inverse L (pert D F) B)
    (hB : ∀ i j, Local (2^30 * B i j)) (hD : patch f g D = diag δ ζ)
    (hi : AtI f D Mi) (hj : AtJ f D Mj)
    (ki : AtI g (fun j i => D i j) (fun j i => Mi i j))
    (kj : AtJ g (fun j i => D i j) (fun j i => Mj i j)) (r c : Axis) :
    let C := comm L (pert Mi Gi) B (pert Mj Gj)
    Residue (block f g r.vec c.vec C / scale)
      (reducedEntry δ (patch f g Gi) (patch f g Gj) r c) := by
  exact full_scaled r c (block_expansion Gi Gj hI hB hD
    (hi.row_action _) (hj.row_action _) (ki.col_action _) (kj.col_action _))

#print axioms all_nine
end LocalBlocks
