import Std

/-!
The two-star minor, after dividing the slices by q^10.
ι indexes nine-subsets avoiding both centres. κ indexes auxiliary eight-subsets.
The selected ten-subsets are (centre, background). In the middle layer an
index either has no centre, or is tagged by the one centre it contains.
Other indices have zero incidence and can be omitted modulo 64.
-/
namespace RKF.Star

variable {ι κ : Type}
abbrev Row (ι : Type) := Bool × ι
abbrev Mid (ι κ : Type) := ι ⊕ (Bool × κ)

def flip (r : Row ι) : Row ι := (!r.1, r.2)

@[simp] theorem flip_flip (r : Row ι) : flip (flip r) = r := by
  simp [flip]

-- For a top intermediate index, a,b,c,d are diagonal entries or zeros.
-- Their products agree since the two diagonal matrices commute pointwise.
theorem top (a b c d u v w z : Int) (h : a*b = c*d) :
    ((4*a+16*u)*(4*b+16*v) - (4*c+16*w)*(4*d+16*z)) % 64 = 0 := by
  have e : (4*a+16*u)*(4*b+16*v) - (4*c+16*w)*(4*d+16*z) =
      0 + 64*(a*v+u*b-c*z-w*d+4*(u*v-w*z)) := by grind
  rw [e, Int.add_mul_emod_self_left]
  decide

theorem nine (a b c d u v w z : Int) :
    (-8*((-6*a+4*u)*(-6*b+4*v) - (-6*c+4*w)*(-6*d+4*z))) % 64 =
      (32*(a*b-c*d)) % 64 := by
  have e : -8*((-6*a+4*u)*(-6*b+4*v) - (-6*c+4*w)*(-6*d+4*z)) =
      32*(a*b-c*d) + 64*(-5*(a*b-c*d)+3*(a*v+u*b-c*z-w*d)-2*(u*v-w*z)) := by
    grind
  rw [e, Int.add_mul_emod_self_left]

variable [DecidableEq ι] [DecidableEq κ]

-- Deleting the centre has coefficient nine. Other deletions retain the
-- centre; their actual coefficients will not be needed.
def incidence (aux : ι → κ → Int) (x : Bool) (r : Row ι) (m : Mid ι κ) : Int :=
  if r.1 = x then
    match m with
    | .inl i => if i = r.2 then 9 else 0
    | .inr (y, j) => if x = y then aux r.2 j else 0
  else 0

def path (aux : ι → κ → Int) (r c : Row ι) (m : Mid ι κ)
    (u v w z : Int) : Int :=
  -8*((-6*incidence aux false r m+4*u)*(-6*incidence aux true c m+4*v)
    - (-6*incidence aux true r m+4*w)*(-6*incidence aux false c m+4*z))

theorem path_mod (aux : ι → κ → Int) (r c : Row ι) (m : Mid ι κ)
    (u v w z : Int) :
    path aux r c m u v w z % 64 =
      if m = .inl r.2 then (if c = flip r then 32 else 0) else 0 := by
  unfold path
  rw [nine]
  obtain ⟨x,i⟩ := r
  obtain ⟨y,j⟩ := c
  rcases m with t | ⟨b,t⟩
  · cases x <;> cases y <;> by_cases h : t = i <;> by_cases g : t = j <;>
      simp_all [incidence, flip] <;> grind
  · cases b <;> cases x <;> cases y <;> simp [incidence]

private theorem delta_sum {α : Type} [DecidableEq α] (l : List α) (f : α → Int)
    (t : α) (p w : Int) (hw : w % p = w)
    (hf : ∀ i, f i % p = if i = t then w else 0) (hn : l.Nodup) :
    (l.map f).sum % p = if t ∈ l then w else 0 := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨ha, hl⟩ := List.nodup_cons.mp hn
    rw [List.map_cons, List.sum_cons, Int.add_emod, hf, ih hl]
    by_cases e : a = t
    · subst a; simp [ha, hw]
    · simp [e, Ne.symm e]; split <;> simp [hw]

-- All lower layers contribute multiples of q² = 64. The top terms use
-- 'top' above. The four error functions need not respect transposition.
theorem reduced (aux : ι → κ → Int) (r c : Row ι) (l : List (Mid ι κ))
    (hn : l.Nodup) (hc : Sum.inl r.2 ∈ l)
    (u v w z : Mid ι κ → Int) (other : Int) :
    (((l.map fun m => path aux r c m (u m) (v m) (w m) (z m)).sum +
      64 * other) / 32) % 2 = if c = flip r then 1 else 0 := by
  have h := delta_sum l (fun m => path aux r c m (u m) (v m) (w m) (z m))
    (.inl r.2) 64 (if c = flip r then 32 else 0)
    (by split <;> decide) (fun m => path_mod aux r c m _ _ _ _) hn
  rw [ite_eq_left hc] at h
  split <;> split at h <;> first | contradiction | omega

-- Matrix multiplication over F₂. The reduced square block is its own inverse.
theorem inverse (l : List (Row ι)) (hn : l.Nodup) (hc : ∀ j, j ∈ l)
    (B : Row ι → Row ι → Int) (hB : ∀ r c, B r c = if c = flip r then 1 else 0)
    (r c : Row ι) :
    (l.map fun j => B r j * B j c).sum % 2 = if c = r then 1 else 0 := by
  have h := delta_sum l (fun j => B r j * B j c) (flip r) 2
    (if c = r then 1 else 0) (by split <;> decide) (by
      intro j
      by_cases e : j = flip r
      · subst j; simp [hB]; split <;> decide
      · simp [hB, e]) hn
  rwa [ite_eq_left (hc _)] at h

end RKF.Star
