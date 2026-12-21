import Std

/-! Elementary arithmetic of odd-denominator rationals and reduction modulo 2. -/
namespace LocalBlocks

/-- Membership of ℤ_(2), exhibited by an odd denominator. -/
def Local (x : Rat) : Prop := ∃ n d : Int, d % 2 = 1 ∧ x * (d : Rat) = (n : Rat)

/-- Agreement with the integer t after reduction modulo 2 in ℤ_(2). -/
def Residue (x : Rat) (t : Int) : Prop := ∃ z : Rat, Local z ∧ x = (t : Rat) + 2 * z

variable {x y : Rat} {t u : Int}

theorem Local.intCast (n : Int) : Local n := by
  exact ⟨n, 1, by decide, by simp⟩

theorem Local.zero : Local 0 := by simpa using intCast 0
theorem Local.one : Local 1 := by simpa using intCast 1

theorem Local.add (hx : Local x) (hy : Local y) : Local (x + y) := by
  obtain ⟨m,d,hd,hx⟩ := hx
  obtain ⟨n,e,he,hy⟩ := hy
  refine ⟨m * e + d * n, d * e, by rw [Int.mul_emod, hd, he]; decide, ?_⟩
  rw [Rat.intCast_add, Rat.intCast_mul, Rat.intCast_mul, Rat.intCast_mul, ← hx, ← hy]
  grind

theorem Local.neg (hx : Local x) : Local (-x) := by
  obtain ⟨m,d,hd,hx⟩ := hx
  refine ⟨-m,d,hd,?_⟩
  rw [Rat.intCast_neg, ← hx]
  grind

theorem Local.sub (hx : Local x) (hy : Local y) : Local (x - y) := by
  rw [Rat.sub_eq_add_neg]
  exact hx.add hy.neg

theorem Local.mul (hx : Local x) (hy : Local y) : Local (x * y) := by
  obtain ⟨m,d,hd,hx⟩ := hx
  obtain ⟨n,e,he,hy⟩ := hy
  refine ⟨m * n, d * e, by rw [Int.mul_emod, hd, he]; decide, ?_⟩
  rw [Rat.intCast_mul, Rat.intCast_mul, ← hx, ← hy]
  grind

theorem Residue.ofInt (n : Int) : Residue n n := ⟨0, Local.zero, by grind⟩
theorem Residue.zero : Residue 0 0 := by simpa using ofInt 0
theorem Residue.one : Residue 1 1 := by simpa using ofInt 1

theorem Residue.add (hx : Residue x t) (hy : Residue y u) :
    Residue (x + y) (t + u) := by
  obtain ⟨z,hz,rfl⟩ := hx
  obtain ⟨w,hw,rfl⟩ := hy
  exact ⟨z + w, hz.add hw, by rw [Rat.intCast_add]; grind⟩

theorem Residue.sub (hx : Residue x t) (hy : Residue y u) :
    Residue (x - y) (t - u) := by
  obtain ⟨z,hz,rfl⟩ := hx
  obtain ⟨w,hw,rfl⟩ := hy
  exact ⟨z - w, hz.sub hw, by rw [Rat.intCast_sub]; grind⟩

theorem Residue.mul (hx : Residue x t) (hy : Residue y u) :
    Residue (x * y) (t * u) := by
  obtain ⟨z,hz,rfl⟩ := hx
  obtain ⟨w,hw,rfl⟩ := hy
  refine ⟨z * ↑u + ↑t * w + 2 * z * w, ?_, by rw [Rat.intCast_mul]; grind⟩
  exact ((hz.mul (.intCast u)).add ((Local.intCast t).mul hw)).add
    (((show Local 2 by simpa using Local.intCast 2).mul hz).mul hw)

theorem Residue.localRat (hx : Residue x t) : Local x := by
  obtain ⟨z,hz,rfl⟩ := hx
  exact (Local.intCast t).add ((show Local 2 by simpa using Local.intCast 2).mul hz)

theorem Residue.change (hx : Residue x t) (h : t % 2 = u % 2) : Residue x u := by
  obtain ⟨z,hz,rfl⟩ := hx
  have eq : t = u + 2 * ((t - u) / 2) := by omega
  refine ⟨↑((t-u)/2) + z, (Local.intCast _).add hz, ?_⟩
  have e := congrArg (fun n : Int => (n : Rat)) eq
  simp only [Rat.intCast_add, Rat.intCast_mul, Rat.intCast_ofNat] at e
  grind

theorem Residue.unique (hx : Residue x t) (hy : Residue x u) : t % 2 = u % 2 := by
  obtain ⟨z,⟨n,d,hd,he⟩,hz⟩ := hx.sub hy
  have eq : (t - u) * d + 2 * n = 0 := by
    apply Rat.intCast_inj.mp
    simp only [Rat.intCast_add, Rat.intCast_mul, Rat.intCast_ofNat]
    rw [← he]
    grind
  have e := congrArg (fun a : Int => a % 2) eq
  change ((t - u) * d + 2 * n) % 2 = 0 % 2 at e
  rw [Int.add_emod, Int.mul_emod, hd] at e
  omega


end LocalBlocks
