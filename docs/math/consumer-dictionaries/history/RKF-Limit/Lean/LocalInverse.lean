import LocalBlocks
import ParityRank

/-!
Elimination over ℤ_(2) and construction of the perturbed inverse.
The inverse has the required common power-of-two denominator bound.
-/
namespace LocalBlocks
open RKFLimit (unitNZ unitInv pivotEven)

variable {α : Type}

theorem total_congr {L : List α} {u v : α → Rat} (h : ∀ i ∈ L, u i = v i) :
    total L u = total L v := by
  exact congrArg List.sum (List.map_congr_left h)

theorem total_local_on {L : List α} {v : α → Rat} (h : ∀ i ∈ L, Local (v i)) :
    Local (total L v) := by
  induction L with
  | nil => exact Local.zero
  | cons i l ih => exact (h i (by simp)).add (ih (by intro j hj; exact h j (by simp [hj])))

variable [DecidableEq α]

def UnitModTwo (L : List α) (A : Square α) : Prop :=
  ∀ i ∈ L, ∀ j ∈ L, Residue (A i j) (if i=j then 1 else 0)

/-- Solve an integral-at-two system whose matrix reduces to the identity.
The conclusion concerns the listed indices only. -/
theorem UnitModTwo.solve {L : List α} (hn : L.Nodup)
    {A : Square α} (h : UnitModTwo L A)
    {b : α → Rat} (hb : ∀ i ∈ L, Local (b i)) :
    ∃ x : α → Rat, (∀ i ∈ L, Local (x i)) ∧
      ∀ i ∈ L, total L (fun j => A i j * x j) = b i := by
  induction L generalizing A b with
  | nil => exact ⟨fun _ => 0, by simp, by simp⟩
  | cons a l ih =>
    obtain ⟨ha,hl⟩ := List.nodup_cons.mp hn
    have hp : Residue (A a a) 1 := by simpa using h a (by simp) a (by simp)
    have hu : ∀ i ∈ l, Residue (A i a) 0 := by
      intro i hi
      have ne : i ≠ a := by intro e; rw [e] at hi; contradiction
      simpa [ne] using h i (by simp [hi]) a (by simp)
    let c := fun i => A i a / A a a
    let S := fun i j => A i j - c i * A a j
    let d := fun i => b i - c i * b a
    have hs : UnitModTwo l S := by
      intro i hi j hj
      have q := h i (by simp [hi]) j (by simp [hj])
      have z := h a (by simp) j (by simp [hj])
      have q' := q.sub (pivotEven (hu i hi) hp z.localRat)
      rw [Int.sub_zero] at q'
      exact q'
    have hd : ∀ i ∈ l, Local (d i) := by
      intro i hi
      exact (hb i (by simp [hi])).sub (pivotEven (hu i hi) hp (hb a (by simp))).localRat
    obtain ⟨v,hv,he⟩ := ih hl hs hd
    let t := total l fun j => A a j * v j
    have ht : Local t := total_local_on fun j hj =>
      (h a (by simp) j (by simp [hj])).localRat.mul (hv j hj)
    let y := (b a - t) * (1 / A a a)
    let x := fun i => if i=a then y else v i
    have hy : Local y := ((hb a (by simp)).sub ht).mul (unitInv hp)
    have hx : ∀ i ∈ l, x i = v i := by
      intro i hi
      have ne : i ≠ a := by intro e; rw [e] at hi; contradiction
      exact ite_eq_right ne
    have htail (i : α) : total l (fun j => A i j * x j) =
        total l (fun j => A i j * v j) := by
      apply total_congr
      intro j hj
      rw [hx j hj]
    refine ⟨x, ?_, ?_⟩
    · intro i hi
      rcases List.mem_cons.mp hi with rfl|hi
      · simpa [x] using hy
      · rw [hx i hi]
        exact hv i hi
    · intro i hi
      have nz := unitNZ hp
      have eq : A a a * y + t = b a := by
        have cancel : 1 / A a a * A a a = 1 := Rat.div_mul_cancel nz
        unfold y
        grind
      change A i a * x a + total l (fun j => A i j * x j) = b i
      rw [htail, show x a = y by simp [x]]
      rcases List.mem_cons.mp hi with rfl|hi
      · exact eq
      · have back : total l (fun j => A i j * v j) = d i + c i * t := by
          rw [← he i hi]
          unfold t
          rw [← total_mul, ← total_add]
          apply total_congr
          intro j _
          unfold S
          grind
        rw [back]
        have ci : c i * A a a = A i a := Rat.div_mul_cancel nz
        unfold d
        grind

theorem UnitModTwo.right {L : List α} {A : Square α}
    (h : UnitModTwo L A) (hn : L.Nodup) (ha : ∀ i, i ∈ L) :
    ∃ C : Square α, (∀ i j, Local (C i j)) ∧
      ∀ i j, total L (fun k => A i k * C k j) = if i=j then 1 else 0 := by
  let v := fun j i : α => if i = j then (1:Rat) else 0
  have hv : ∀ j i, i ∈ L → Local (v j i) := by
    intro j i _
    unfold v
    split
    · exact Local.one
    · exact Local.zero
  let s := fun j => h.solve hn (hv j)
  refine ⟨fun i j => (s j).choose i, ?_, ?_⟩
  · intro i j
    exact (s j).choose_spec.1 i (ha i)
  · intro i j
    exact (s j).choose_spec.2 i (ha i)

theorem UnitModTwo.both {L : List α} {A : Square α}
    (h : UnitModTwo L A) (hn : L.Nodup) (ha : ∀ i, i ∈ L) :
    ∃ C : Square α, (∀ i j, Local (C i j)) ∧
      (∀ i j, total L (fun k => A i k * C k j) = if i=j then 1 else 0) ∧
      (∀ i j, total L (fun k => C i k * A k j) = if i=j then 1 else 0) := by
  obtain ⟨C,hC,hR⟩ := h.right hn ha
  have hT : UnitModTwo L (fun i j => A j i) := by
    intro i hi j hj
    simp only [eq_comm (a:=i) (b:=j)]
    exact h j hj i hi
  obtain ⟨E,_,hL⟩ := hT.right hn ha
  have hl : ∀ i j, total L (fun k => E k i * A k j) = if i=j then 1 else 0 := by
    intro i j
    simp only [eq_comm (a:=i) (b:=j)]
    rw [← hL j i]
    apply total_congr
    intro k _
    exact Rat.mul_comm _ _
  have he : ∀ i j, C i j = E j i := by
    intro i j
    have w := tri_swap L (fun k => E k i) A (fun k => C k j)
    unfold tri at w
    simp only [hR,hl] at w
    have eq1 : (fun k => E k i * (if k=j then 1 else 0)) =
        (fun k => if k=j then E k i else 0) := by funext; split <;> grind
    have eq2 : (fun k => C k j * (if i=k then 1 else 0)) =
        (fun k => if k=i then C k j else 0) := by funext; split <;> grind
    rw [eq1,eq2,total_ite L hn j (fun k => E k i),total_ite L hn i (fun k => C k j),
      ite_eq_left (ha j),ite_eq_left (ha i)] at w
    exact w.symm
  refine ⟨C,hC,hR,?_⟩
  intro i j
  simp only [he,hl]


/-- Lift an inverse after clearing a common denominator by column scaling. -/
theorem scaled_inverse {L : List α} (hn : L.Nodup) (ha : ∀ i, i ∈ L)
    (A D : Square α) (d m : α → Rat)
    (hu : UnitModTwo L A) (hd : ∀ i j, D i j = d i * A i j)
    (hm : ∀ i, Local (m i)) (hprod : ∀ i, d i * m i = 2^30) :
    ∃ B : Square α, Inverse L D B ∧ ∀ i j, Local (2^30 * B i j) := by
  obtain ⟨C,hC,hR,hL⟩ := hu.both hn ha
  let c : Rat := 1 / 2^30
  have hc : c * 2^30 = 1 := Rat.div_mul_cancel (by grind)
  let B : Square α := fun i j => C i j * m j * c
  refine ⟨B, inverse_of_products hn ha ?_ ?_, ?_⟩
  · intro i j
    have eq : (fun k => D i k * B k j) =
        (fun k => (d i * m j * c) * (A i k * C k j)) := by
      funext k
      rw [hd]
      unfold B
      grind
    rw [eq,total_mul,hR]
    by_cases e : i=j
    · subst j
      rw [hprod]
      simp only [ite_true]
      grind
    · grind
  · intro i j
    have eq : (fun k => B i k * D k j) = (fun k => C i k * A k j) := by
      funext k
      rw [hd]
      unfold B
      have hk := hprod k
      grind
    rw [eq,hL]
  · intro i j
    have eq : 2^30 * B i j = C i j * m j := by
      unfold B
      grind
    rw [eq]
    exact (hC i j).mul (hm j)

/-- D is diagonal with entries (-8)^w. No symmetry or sparsity condition on F. -/
theorem perturbed_inverse {L : List α} (hn : L.Nodup) (ha : ∀ i, i ∈ L)
    (w : α → Nat) (hw : ∀ i, w i ≤ 10) {D : Integral α}
    (hD : ∀ i j, D i j = if i=j then (-8)^(w i) else 0)
    (F : Integral α) :
    ∃ B : Square α, Inverse L (pert D F) B ∧ ∀ i j, Local (2^30 * B i j) := by
  let d := fun i => (-8 : Int)^(w i)
  let m := fun i => (-8 : Int)^(10 - w i)
  have eq (i : α) : d i * m i = 2^30 := by
    unfold d m
    rw [← Int.pow_add, Nat.add_sub_of_le (hw i)]
    decide
  have prod (i : α) : (d i : Rat) * (m i : Rat) = 2^30 := by
    rw [← Rat.intCast_mul, eq, Rat.intCast_pow, Rat.intCast_ofNat]
  let A : Square α := fun i j => ((if i=j then 1 else 0 : Int) : Rat) +
      4 * (m i : Rat) * (F i j : Rat)
  apply scaled_inverse hn ha A (pert D F) (fun i => ↑(d i)) (fun i => ↑(m i))
    _ _ (fun i => Local.intCast _) prod
  · intro i _ j _
    refine ⟨2 * (m i : Rat) * (F i j : Rat), ?_, ?_⟩
    · exact (((show Local 2 by simpa using Local.intCast 2).mul
        (Local.intCast _)).mul (Local.intCast _))
    · unfold A
      grind
  · intro i j
    have eqD : D i j = (if i=j then 1 else 0) * d i := by
      rw [hD]
      unfold d
      split <;> grind
    unfold pert A lam
    rw [eqD, Rat.intCast_mul]
    have hi := prod i
    grind


omit [DecidableEq α] in
theorem three_expansions {L : List α} {f g : Frame α}
    {D Mi Mj F : Integral α} {B : Square α} {δ ζ : Int}
    (Gi Gj : Integral α) (hI : Inverse L (pert D F) B)
    (hB : ∀ i j, Local (2^30 * B i j)) (hD : patch f g D = diag δ ζ)
    (hi : AtI f D Mi) (hj : AtJ f D Mj)
    (ki : AtI g (fun j i => D i j) (fun j i => Mi i j))
    (kj : AtJ g (fun j i => D i j) (fun j i => Mj i j)) :
    let C := comm L (pert Mi Gi) B (pert Mj Gj)
    let pF := patch f g F
    let pGi := patch f g Gi
    let pGj := patch f g Gj
    Expansion (block f g X Y C) (constantPart (diag δ ζ) X Y) (linearPart pF pGi pGj X Y) ∧
    Expansion (block f g X Z C) (constantPart (diag δ ζ) X Z) (linearPart pF pGi pGj X Z) ∧
    Expansion (block f g P Z C) (constantPart (diag δ ζ) P Z) (linearPart pF pGi pGj P Z) := by
  exact ⟨block_expansion Gi Gj hI hB hD (hi.row_action X) (hj.row_action X)
      (ki.col_action Y) (kj.col_action Y),
    block_expansion Gi Gj hI hB hD (hi.row_action X) (hj.row_action X)
      (ki.col_action Z) (kj.col_action Z),
    block_expansion Gi Gj hI hB hD (hi.row_action P) (hj.row_action P)
      (ki.col_action Z) (kj.col_action Z)⟩

#print axioms perturbed_inverse
#print axioms three_expansions


/-- Extract a single matrix product by using an indicator on one side. -/
def point (i : α) : α → Rat := fun j => if j=i then 1 else 0

theorem total_point {L : List α} (hn : L.Nodup) (ha : ∀ i, i ∈ L)
    (a : α) (v : α → Rat) : total L (fun j => point a j * v j) = v a := by
  have e : (fun j => point a j * v j) = (fun j => if j=a then v j else 0) := by
    funext j
    unfold point
    split <;> grind
  rw [e, total_ite L hn a v, ite_eq_left (ha a)]

theorem Inverse.products {L : List α} (hn : L.Nodup) (ha : ∀ i, i ∈ L)
    {D B : Square α} (h : Inverse L D B) :
    (∀ i j, total L (fun k => D i k * B k j) = point j i) ∧
    (∀ i j, total L (fun k => B i k * D k j) = point i j) := by
  constructor
  · intro i j
    have e := h.1 i (point j)
    rw [tri_swap, total_point hn ha] at e
    exact e
  · intro i j
    have e := h.2 j (point i)
    unfold tri at e
    rw [total_point hn ha] at e
    exact e

theorem Inverse.unique {L : List α} (hn : L.Nodup) (ha : ∀ i, i ∈ L)
    {D B C : Square α} (h : Inverse L D B) (k : Inverse L D C) : B = C := by
  funext i j
  have e := tri_swap L (C i) D (fun r => B r j)
  unfold tri at e
  simp only [(h.products hn ha).1,(k.products hn ha).2] at e
  have e₁ : (fun r => C i r * point j r) = (fun r => point j r * C i r) := by
    funext r
    exact Rat.mul_comm _ _
  have e₂ : (fun r => B r j * point i r) = (fun r => point i r * B r j) := by
    funext r
    exact Rat.mul_comm _ _
  rw [e₁,e₂,total_point hn ha,total_point hn ha] at e
  exact e.symm

theorem Inverse.scaled_local {L : List α} (hn : L.Nodup) (ha : ∀ i, i ∈ L)
    (w : α → Nat) (hw : ∀ i, w i ≤ 10) {D F : Integral α}
    (hD : ∀ i j, D i j = if i=j then (-8)^(w i) else 0)
    {B : Square α} (hI : Inverse L (pert D F) B) : ∀ i j, Local (2^30 * B i j) := by
  obtain ⟨C,hC,hc⟩ := perturbed_inverse hn ha w hw hD F
  rw [hI.unique hn ha hC]
  exact hc


/-- Remove the fourth slot. This handles k = 11, where there is no
ten-set avoiding the two distinguished positions. -/
def dropZ (M : Patch) : Patch
  | .z, _ | _, .z => 0
  | s, t => M s t

theorem dropZ_xy (D F Gi Gj : Patch) :
    constantPart (dropZ D) X Y = constantPart D X Y ∧
    linearPart (dropZ F) (dropZ Gi) (dropZ Gj) X Y = linearPart F Gi Gj X Y := by
  simp [constantPart, linearPart, pair, lin, ai, aj, X, Y, dropZ]

theorem dropZ_zero (D F Gi Gj : Patch) :
    Expansion 0 (constantPart D X Z)
      (linearPart (dropZ F) (dropZ Gi) (dropZ Gj) X Z) ∧
    Expansion 0 (constantPart D P Z)
      (linearPart (dropZ F) (dropZ Gi) (dropZ Gj) P Z) := by
  have e0 : Expansion 0 0 0 := ⟨0,Local.zero,by grind⟩
  simp [constantPart, linearPart, pair, lin, ai, aj, X, P, Z, dropZ, e0]

omit [DecidableEq α] in
/-- If no genuine z-column exists, its functional is zero. All three
expansions hold with zero-padded patches, without any z-action hypothesis. -/
theorem expansions_no_z {L : List α} {f g : Frame α}
    {D Mi Mj F : Integral α} {B : Square α} {δ : Int}
    (Gi Gj : Integral α) (hI : Inverse L (pert D F) B)
    (hB : ∀ i j, Local (2^30 * B i j)) (hD : dropZ (patch f g D) = diag δ 0)
    (hi : row f X (lift Mi) = row f (ai X) (lift D))
    (hj : row f X (lift Mj) = row f (aj X) (lift D))
    (ki : col g Y (lift Mi) = col g (ai Y) (lift D))
    (kj : col g Y (lift Mj) = col g (aj Y) (lift D)) :
    let C := comm L (pert Mi Gi) B (pert Mj Gj)
    let pF := dropZ (patch f g F)
    let pGi := dropZ (patch f g Gi)
    let pGj := dropZ (patch f g Gj)
    Expansion (block f g X Y C) (constantPart (diag δ 0) X Y) (linearPart pF pGi pGj X Y) ∧
    Expansion 0 (constantPart (diag δ 0) X Z) (linearPart pF pGi pGj X Z) ∧
    Expansion 0 (constantPart (diag δ 0) P Z) (linearPart pF pGi pGj P Z) := by
  refine ⟨?_, dropZ_zero _ _ _ _⟩
  obtain ⟨ec,el⟩ := dropZ_xy (patch f g D) (patch f g F) (patch f g Gi) (patch f g Gj)
  simp only [← hD, ec, el, block_comm]
  exact (ordered_expansion Gi Gj hI hB hi kj).sub (ordered_expansion Gj Gi hI hB hj ki)

#print axioms Inverse.scaled_local
#print axioms expansions_no_z
end LocalBlocks
