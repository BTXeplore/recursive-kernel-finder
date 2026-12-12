import TensorFactorCheck

/- Integer lower bounds. A two-term program with independent outputs must split
   its matrix pencil along two different singular directions modulo p. -/
namespace TensorFactor.Consumer

abbrev Box := Fin 2 → Fin 2 → Fin 2 → Int
def observed (t : Tensor) : Box := fun i j k => t i j k
abbrev Same (fs : List Factor) (t : Tensor) :=
  ∀ (x y : Nat → Int) (k : Fin 2), evaluate 2 2 x y k fs = contract 2 2 x y k t

private theorem basis2 (t : Tensor) (i j k : Fin 2) :
    contract 2 2 (fun n => if n = i.val then 1 else 0)
      (fun n => if n = j.val then 1 else 0) k t = t i j k := by
  have cases2 (a : Fin 2) : a = 0 ∨ a = 1 := by omega
  rcases cases2 i with h | h <;> rcases cases2 j with q | q <;>
    subst i <;> subst j <;> simp [contract, sumN]

theorem matching {fs : List Factor} {t : Tensor} (same : Same fs t) :
    observed (coefficient fs) = observed t := by
  funext i j k
  have h := same (fun n => if n = i.val then 1 else 0)
    (fun n => if n = j.val then 1 else 0) k
  rw [evaluate_coefficients, basis2, basis2] at h
  exact h

def cross (t : Box) (i j u v : Fin 2) : Int :=
  t i j 0 * t u v 1 - t i j 1 * t u v 0

def mix (t : Box) (a b : Int) (i j : Fin 2) : Int := a*t i j 0 + b*t i j 1

def det (t : Box) (a b : Int) : Int :=
  mix t a b 0 0 * mix t a b 1 1 - mix t a b 0 1 * mix t a b 1 0

theorem one {t : Tensor} (i j k : Fin 2) (ne : observed t i j k ≠ 0)
    (fs : List Factor) (same : Same fs t) : 1 ≤ fs.length := by
  rw [← matching same] at ne
  cases fs with
  | nil => exact False.elim (ne rfl)
  | cons f l => simp

theorem two {t : Tensor} (i j u v : Fin 2) (a b : Int)
    (ne : cross (observed t) i j u v ≠ 0 ∨ det (observed t) a b ≠ 0)
    (fs : List Factor) (same : Same fs t) : 2 ≤ fs.length := by
  rw [← matching same] at ne
  match fs with
  | [] => simp [cross, det, mix, observed, coefficient] at ne
  | [f] =>
    have h : cross (observed (coefficient [f])) i j u v = 0 := by
      simp [cross, observed, coefficient]; grind
    have q : det (observed (coefficient [f])) a b = 0 := by
      simp [det, mix, observed, coefficient]; grind
    exact False.elim (ne.elim (fun w => w h) (fun w => w q))
  | _ :: _ :: _ => simp

abbrev SingularDirections (t : Box) (p : Nat) :=
  ∀ a b c d : Fin p,
    det t a.val b.val % (p : Int) = 0 → det t c.val d.val % (p : Int) = 0 →
    ((a.val : Int)*d.val - (b.val : Int)*c.val) % (p : Int) = 0

private theorem mod_det (t : Box) (a b p : Int) :
    det t (a % p) (b % p) % p = det t a b % p := by
  have h (i j : Fin 2) : mix t (a % p) (b % p) i j % p = mix t a b i j % p := by
    unfold mix
    rw [Int.add_emod, Int.add_emod (a * _), Int.mul_emod, Int.mul_emod (b % p),
        Int.emod_emod, Int.emod_emod, ← Int.mul_emod, ← Int.mul_emod]
  unfold det
  rw [Int.sub_emod, Int.mul_emod, Int.mul_emod (mix _ _ _ 0 1),
      h, h, h, h, ← Int.mul_emod, ← Int.mul_emod, ← Int.sub_emod]

private theorem singular {t : Box} {p : Nat} (hp : 0 < p) (check : SingularDirections t p)
    (a b c d : Int) (x : det t a b = 0) (y : det t c d = 0) :
    (a*d-b*c) % (p:Int) = 0 := by
  have pos : 0 < (p:Int) := by omega
  have nn (n : Int) := Int.emod_nonneg n (show (p:Int) ≠ 0 by omega)
  let r (n : Int) : Fin p := ⟨(n % (p:Int)).toNat, by
    have := Int.emod_lt_of_pos n pos
    omega⟩
  have eq (n : Int) : ((r n).val : Int) = n % (p:Int) := by dsimp [r]; exact Int.toNat_of_nonneg (nn n)
  have h := check (r a) (r b) (r c) (r d)
  simp only [eq, mod_det, x, y, Int.zero_emod] at h
  rw [Int.sub_emod, Int.mul_emod, Int.mul_emod b]
  exact (Int.sub_emod _ _ _).symm.trans (h trivial trivial)

theorem three {t : Tensor} (p : Nat) (hp : 0 < p) (i j u v : Fin 2)
    (ne : cross (observed t) i j u v % (p:Int) ≠ 0)
    (check : SingularDirections (observed t) p) (fs : List Factor) (same : Same fs t) :
    3 ≤ fs.length := by
  have bound := two i j u v 0 0 (Or.inl (by
    intro h
    rw [h, Int.zero_emod] at ne
    contradiction)) fs same
  rw [← matching same] at ne check
  match fs with
  | [] => simp at bound
  | [_] => simp at bound
  | [f,g] =>
    let a := atIndex f.output 0
    let b := atIndex f.output 1
    let c := atIndex g.output 0
    let d := atIndex g.output 1
    let s := observed (coefficient [f,g])
    have h : det s b (-a) = 0 := by simp [s, det, mix, observed, coefficient, a, b]; grind
    have k : det s d (-c) = 0 := by simp [s, det, mix, observed, coefficient, c, d]; grind
    have m := singular hp check b (-a) d (-c) h k
    let pos (f : Factor) (i j : Fin 2) := atIndex f.left i * atIndex f.right j
    have factor : cross s i j u v =
        (b*(-c) - (-a)*d) * (pos f i j * pos g u v - pos g i j * pos f u v) := by
      simp [s, cross, observed, coefficient, pos, a, b, c, d]; grind
    apply False.elim
    apply ne
    change cross s i j u v % (p:Int) = 0
    rw [factor, Int.mul_emod, m, Int.zero_mul, Int.zero_emod]
  | _ :: _ :: _ :: _ => simp

end TensorFactor.Consumer
