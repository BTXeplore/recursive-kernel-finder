import Init

namespace RecursiveFuser.FusionBudget

structure Score where
  traffic : Nat
  peak : Nat
  deriving DecidableEq, Repr

def Score.extend (x y : Score) : Score := ⟨x.traffic+y.traffic, max x.peak y.peak⟩
def Dom (x y : Score) : Prop := x.traffic ≤ y.traffic ∧ x.peak ≤ y.peak
instance (x y : Score) : Decidable (Dom x y) := inferInstanceAs (Decidable (_ ∧ _))

theorem extend_dom {x y : Score} (p : Score) (h : Dom x y) : Dom (p.extend x) (p.extend y) := by
  obtain ⟨hc,hp⟩ := h
  constructor <;> dsimp [Score.extend] <;> omega

structure Edge (ι : Type) where
  dst : ι
  weight : Score
  deriving DecidableEq, Repr

/-- An interface names the cut and the complete resident-port/layout map of that graph. -/
inductive Runs {ι : Type} (edges : ι → List (Edge ι)) (terminal : ι) : ι → Score → Prop where
  | done : Runs edges terminal terminal ⟨0,0⟩
  | step {s e v} : e ∈ edges s → Runs edges terminal e.dst v → Runs edges terminal s (e.weight.extend v)

structure Exact {ι : Type} (g : ι → List (Edge ι)) (t s : ι) (points : List Score) : Prop where
  real : ∀ v ∈ points, Runs g t s v
  cover : ∀ v, Runs g t s v → ∃ w ∈ points, Dom w v

def reduction (raw kept : List Score) : Bool :=
  kept.all (fun x => raw.contains x) && raw.all (fun y => kept.any (fun x => decide (Dom x y)))

def candidates {ι : Type} (es : List (Edge ι)) (f : ι → List Score) : List Score :=
  es.flatMap fun e => (f e.dst).map e.weight.extend

theorem terminal_exact {ι : Type} {g : ι → List (Edge ι)} {t : ι} (empty : g t = []) :
    Exact g t t [⟨0,0⟩] := by
  constructor
  · intro v hv
    simp at hv
    subst v
    exact .done
  · intro v h
    cases h with
    | done => exact ⟨_, .head _, Nat.le_refl _, Nat.le_refl _⟩
    | step he _ => simp [empty] at he

theorem fold_exact {ι : Type} {g : ι → List (Edge ι)} {t s : ι} {f : ι → List Score}
    (ne : s ≠ t) (child : ∀ e ∈ g s, Exact g t e.dst (f e.dst))
    (checked : reduction (candidates (g s) f) (f s) = true) : Exact g t s (f s) := by
  simp only [reduction, Bool.and_eq_true] at checked
  obtain ⟨real, cover⟩ := checked
  constructor
  · intro v hv
    obtain ⟨e, he, h⟩ := List.mem_flatMap.mp (List.mem_of_elem_eq_true (List.all_eq_true.mp real v hv))
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp h
    exact .step he ((child e he).real _ hx)
  · intro v path
    cases path with
    | done => contradiction
    | @step _ e x he hx =>
      obtain ⟨z, hz, hd⟩ := (child e he).cover _ hx
      have hm : e.weight.extend z ∈ candidates (g s) f :=
        List.mem_flatMap.mpr ⟨e, he, List.mem_map.mpr ⟨z, hz, rfl⟩⟩
      obtain ⟨w, hw, ok⟩ := List.any_eq_true.mp (List.all_eq_true.mp cover _ hm)
      have dw : Dom w (e.weight.extend z) := of_decide_eq_true ok
      have dx := extend_dom e.weight hd
      exact ⟨w, hw, Nat.le_trans dw.1 dx.1, Nat.le_trans dw.2 dx.2⟩

/-- A finite per-interface table certificate for every path and every capacity. -/
theorem certify {ι : Type} {g : ι → List (Edge ι)} {f : ι → List Score} {t : ι}
    (rank : ι → Nat) (terminal : g t = [] ∧ f t = [⟨0,0⟩])
    (rows : ∀ s, s ≠ t → (g s).all (fun e => decide (rank e.dst < rank s)) = true ∧
      reduction (candidates (g s) f) (f s) = true) (s : ι) : Exact g t s (f s) := by
  induction hr : rank s using Nat.strongRecOn generalizing s with
  | ind n ih =>
    by_cases eq : s = t
    · subst s
      rw [terminal.2]
      exact terminal_exact terminal.1
    · obtain ⟨dec, red⟩ := rows s eq
      apply fold_exact eq _ red
      intro e he
      have lt : rank e.dst < rank s := of_decide_eq_true (List.all_eq_true.mp dec e he)
      exact ih (rank e.dst) (by omega) e.dst rfl

theorem query_iff {ι : Type} {g : ι → List (Edge ι)} {t s : ι} {points}
    (h : Exact g t s points) (cap cost : Nat) :
    (∃ v, Runs g t s v ∧ v.peak ≤ cap ∧ v.traffic ≤ cost) ↔
    ∃ x ∈ points, x.peak ≤ cap ∧ x.traffic ≤ cost := by
  constructor
  · rintro ⟨v,hv,hp,hc⟩
    obtain ⟨x,hx,dc,dp⟩ := h.cover v hv
    exact ⟨x,hx,Nat.le_trans dp hp,Nat.le_trans dc hc⟩
  · rintro ⟨x,hx,hp,hc⟩
    exact ⟨x,h.real x hx,hp,hc⟩

def within (points : List Score) (cap cost : Nat) : Bool :=
  points.any fun x => decide (x.peak ≤ cap ∧ x.traffic ≤ cost)

theorem checked_query {ι : Type} {g : ι → List (Edge ι)} {t s : ι} {points}
    (h : Exact g t s points) (cap cost : Nat) :
    within points cap cost = true ↔ ∃ v, Runs g t s v ∧ v.peak ≤ cap ∧ v.traffic ≤ cost := by
  rw [query_iff h]
  simp only [within, List.any_eq_true, decide_eq_true_eq]

def pitch32 (width : Nat) : Nat := ((width+31)/32)*32

theorem pitch32_covers (width : Nat) : width ≤ pitch32 width := by
  unfold pitch32
  omega

theorem pitch32_least (width blocks : Nat) (fits : width ≤ 32*blocks) :
    pitch32 width ≤ 32*blocks := by
  unfold pitch32
  omega

/-- The environment for one row includes its live SSA values, weights and scale. Each
    primitive can perform its full fixed-order floating-point reduction inside that row. -/
theorem row_program {α : Type} (steps : List (α → α)) (rows : List α) :
    steps.foldl (fun xs op => xs.map op) rows =
      rows.map (fun row => steps.foldl (fun x op => op x) row) := by
  induction steps generalizing rows with
  | nil => simp
  | cons step rest ih =>
    simp only [List.foldl_cons]
    rw [ih, List.map_map]
    rfl

/-- A dense logical row fits inside its padded row without changing its byte index. -/
theorem pitch_injective {pitch width r s i j : Nat} (fits : width ≤ pitch) (hi : i < width)
    (hj : j < width) (eq : r*pitch+i = s*pitch+j) : r = s ∧ i = j := by
  have separated (a b k l : Nat) (lt : a < b) (hk : k < pitch) : a*pitch+k < b*pitch+l := by
    have h := Nat.mul_le_mul_right pitch (Nat.succ_le_of_lt lt)
    rw [Nat.succ_mul] at h
    omega
  by_cases h : r = s
  · subst s
    exact ⟨rfl, by omega⟩
  · rcases Nat.lt_or_gt_of_ne h with h | h
    · have := separated r s i j h (by omega)
      omega
    · have := separated s r j i h (by omega)
      omega

end RecursiveFuser.FusionBudget
