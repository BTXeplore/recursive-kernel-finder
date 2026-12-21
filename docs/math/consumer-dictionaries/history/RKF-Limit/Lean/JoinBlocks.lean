import ParityRank
import SliceRank
import LocalBlocks

open LocalBlocks
namespace RKFLimit
variable {α β γ : Type} {n s : Nat}

/-- A row or column functional. -/
structure Form (α : Type) where
  act : (α → Rat) → Rat
  lin : ∀ (a : Rat) (f g : α → Rat),
    act (fun i => a * f i + g i) = a * act f + act g

def Form.pair (i j : α) (u v : Rat) : Form α where
  act f := u * f i + v * f j
  lin := by intros; grind

def Form.off (α : Type) : Form α where
  act _ := 0
  lin := by intros; grind

def Form.contract (T : Mat α α) (x y : Form α) : Rat :=
  x.act fun i => y.act fun j => T i j

theorem Form.zero (x : Form α) : x.act (fun _ => 0) = 0 := by
  have e := x.lin 1 (fun _ => 0) (fun _ => 0)
  have h : (fun _ : α => (1:Rat)*0+0) = (fun _ => 0) := by funext; grind
  rw [h] at e
  grind

theorem Form.offRight (T : Mat α α) (x : Form α) :
    Form.contract T x (.off α) = 0 := x.zero

theorem Cost.contract {T : Mat α α} (ht : Cost n T) (x y : β → Form α) :
    Cost n (fun i j => Form.contract T (x i) (y j)) := by
  induction ht with
  | nil =>
    apply Cost.eqOf (@Cost.nil β β)
    funext i j
    simp [Form.contract, Form.zero]
  | @more m T a b h ih =>
    apply Cost.eqOf (Cost.more (fun i => (x i).act a) (fun j => (y j).act b) ih)
    funext i j
    unfold Form.contract
    have he : (fun r => (y j).act fun c => a r*b c + T r c) =
        fun r => (y j).act b * a r + (y j).act (T r) := by
      funext r
      rw [(y j).lin (a r) b (T r),Rat.mul_comm]
    rw [he,(x i).lin, Rat.mul_comm]

inductive Col
  | both | first | second | neither

/-- Every column remains in the ambient space. Only the row set is masked. -/
structure Frame (α β : Type) where
  comm : Mat α α
  x : β → Form α
  y : β → Form α
  p : β → Form α
  z : β → Form α
  col : β → Col

namespace Frame
variable (f : Frame α β)

def y1 (j : β) : Form α :=
  match f.col j with
  | .both => f.y j
  | .first => f.z j
  | _ => .off α

def y2 (j : β) : Form α :=
  match f.col j with
  | .second => f.z j
  | _ => .off α

def entry (i j : β) : Rat :=
  (Form.contract f.comm (f.x i) (f.y1 j) +
   Form.contract f.comm (f.p i) (f.y2 j)) / scale

theorem bound (hc : Cost (2*s) f.comm) : Cost (4*s) f.entry := by
  have h := (hc.contract f.x f.y1).add (hc.contract f.p f.y2)
  rw [show 2*s + 2*s = 4*s by omega] at h
  apply Cost.eqOf (h.select id id (fun _ => 1) (fun _ => scale⁻¹))
  funext i j
  simp only [entry,id,Rat.div_def]
  grind

/-- Per-cell certificate: the inverse expansion with its local remainder,
and the reindexing of its three possible output blocks. -/
structure Cell (i j : β) (goal : Int) where
  delta : Int
  zz : Int
  F : Patch
  Gi : Patch
  Gj : Patch
  xy : f.col j = .both → Expansion (Form.contract f.comm (f.x i) (f.y j))
      (constantPart (diag delta zz) X Y) (linearPart F Gi Gj X Y)
  xz : f.col j = .first → Expansion (Form.contract f.comm (f.x i) (f.z j))
      (constantPart (diag delta zz) X Z) (linearPart F Gi Gj X Z)
  pz : f.col j = .second → Expansion (Form.contract f.comm (f.p i) (f.z j))
      (constantPart (diag delta zz) P Z) (linearPart F Gi Gj P Z)
  labels : goal = match f.col j with
    | .both => delta + Gi .q .q + Gj .p .p
    | .first => Gi .q .z
    | .second => Gj .p .z
    | .neither => 0

theorem reduce {i j : β} {w : Int} (cert : f.Cell i j w) : Residue (f.entry i j) w := by
  obtain ⟨cxy,cxz,cpz⟩ := constants cert.delta cert.zz
  obtain ⟨exy,exz,epz⟩ := corrections cert.F cert.Gi cert.Gj
  rw [cert.labels]
  cases h : f.col j <;>
    simp [entry,y1,y2,h,Form.offRight,Rat.add_zero,Rat.zero_add]
  · apply (cert.xy h).scaled; omega
  · apply (cert.xz h).scaled; omega
  · apply (cert.pz h).scaled; omega
  · rw [Rat.div_def,Rat.zero_mul]; exact Residue.zero

end Frame
#print axioms Frame.reduce
#print axioms Frame.bound
end RKFLimit
