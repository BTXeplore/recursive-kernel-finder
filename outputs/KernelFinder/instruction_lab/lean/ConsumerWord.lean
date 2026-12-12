import ConsumerBound

/- Lower bounds for the same grammar over the ring of 32-bit words. -/
namespace TensorFactor.Consumer.Word

abbrev modulus : Int := 4294967296
abbrev SameWord (fs : List Factor) (t : Tensor) :=
  ∀ (x y : Nat → Int) (k : Fin 2),
    evaluate 2 2 x y k fs % modulus = contract 2 2 x y k t % modulus

theorem allWords {fs : List Factor} {t : Tensor}
    (h : ∀ i j k : Fin 2, coefficient fs i j k % modulus = t i j k % modulus)
    (n : Nat) (x y : Nat → Nat → Int) (k : Fin 2) :
    sumN n (fun r => evaluate 2 2 (x r) (y r) k fs) % modulus =
    sumN n (fun r => contract 2 2 (x r) (y r) k t) % modulus := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumN]
    rw [Int.add_emod, ih, check_sound h, ← Int.add_emod]

abbrev EqW (x y : Int) := x % modulus = y % modulus
abbrev Agree (s t : Box) := ∀ i j k, EqW (s i j k) (t i j k)
private theorem agree {fs : List Factor} {t : Tensor} (same : SameWord fs t) :
    Agree (observed (coefficient fs)) (observed t) := by
  intro i j k
  have h := same (fun n => if n = i.val then 1 else 0)
    (fun n => if n = j.val then 1 else 0) k
  rw [evaluate_coefficients] at h
  have cases2 (a : Fin 2) : a = 0 ∨ a = 1 := by omega
  rcases cases2 i with r | r <;> rcases cases2 j with q | q <;>
    subst i <;> subst j <;> simpa [contract, sumN, EqW, observed] using h

private theorem subW {a b c d : Int} (e : EqW a b) (f : EqW c d) : EqW (a-c) (b-d) := by
  unfold EqW; rw [Int.sub_emod, e, f, ← Int.sub_emod]
private theorem mulW {a b c d : Int} (e : EqW a b) (f : EqW c d) : EqW (a*c) (b*d) := by
  unfold EqW; rw [Int.mul_emod, e, f, ← Int.mul_emod]
private theorem addW {a b c d : Int} (e : EqW a b) (f : EqW c d) : EqW (a+c) (b+d) := by
  unfold EqW; rw [Int.add_emod, e, f, ← Int.add_emod]

structure Cut where
  i : Fin 2
  j : Fin 2
  u : Fin 2
  v : Fin 2

def left (s : Box) (p : Cut) :=
  s 0 p.i p.j * s 1 p.u p.v - s 1 p.i p.j * s 0 p.u p.v
def right (s : Box) (p : Cut) :=
  s p.i 0 p.j * s p.u 1 p.v - s p.i 1 p.j * s p.u 0 p.v
def out (s : Box) (p : Cut) := cross s p.i p.j p.u p.v
def area (s : Box) (x y z : Cut) := left s x * right s y * out s z
def disc (s : Box) :=
  let b := det s 1 1 - det s 1 0 - det s 0 1
  b*b - 4*det s 1 0*det s 0 1

private theorem cuts {s t : Box} (h : Agree s t) (x y z : Cut) :
    EqW (left s x) (left t x) ∧ EqW (right s y) (right t y) ∧ EqW (out s z) (out t z) := by
  unfold left right out cross
  constructor
  · exact subW (mulW (h ..) (h ..)) (mulW (h ..) (h ..))
  constructor <;> exact subW (mulW (h ..) (h ..)) (mulW (h ..) (h ..))

private theorem disc_congr {s t : Box} (h : Agree s t) : EqW (disc s) (disc t) := by
  have d (a b : Int) : EqW (det s a b) (det t a b) := by
    have m (i j : Fin 2) : EqW (mix s a b i j) (mix t a b i j) :=
      addW (mulW rfl (h ..)) (mulW rfl (h ..))
    exact subW (mulW (m ..) (m ..)) (mulW (m ..) (m ..))
  have b := subW (subW (d 1 1) (d 1 0)) (d 0 1)
  exact subW (mulW b b) (mulW (mulW rfl (d ..)) (d ..))

private def wedge (u v : List Int) :=
  atIndex u 0 * atIndex v 1 - atIndex u 1 * atIndex v 0

private theorem rank_two (f g : Factor) (x y z : Cut) :
    let s := observed (coefficient [f,g])
    ∃ k w : Int, disc s = k*k ∧ area s x y z = k*w := by
  intro s
  let a := atIndex f.output 0
  let b := atIndex f.output 1
  let c := atIndex g.output 0
  let d := atIndex g.output 1
  let u := wedge f.left g.left
  let v := wedge f.right g.right
  let q := wedge f.output g.output
  have determinant (i j : Int) :
      det s i j = u*v*(i*a+j*b)*(i*c+j*d) := by
    simp [det, mix, s, observed, coefficient, u, v, wedge, a, b, c, d]; grind
  let minor (p : Cut) (l r m n : List Int) :=
    atIndex l p.i * atIndex r p.j * (atIndex m p.u * atIndex n p.v) -
    atIndex m p.i * atIndex n p.j * (atIndex l p.u * atIndex r p.v)
  let e := minor x f.right f.output g.right g.output
  let h := minor y f.left f.output g.left g.output
  let l := minor z f.left f.right g.left g.right
  have lx : left s x = u*e := by
    simp [left, s, observed, coefficient, u, wedge, e, minor]; grind
  have ry : right s y = v*h := by
    simp [right, s, observed, coefficient, v, wedge, h, minor]; grind
  have oz : out s z = q*l := by
    simp [out, cross, s, observed, coefficient, q, wedge, l, minor]; grind
  refine ⟨u*v*q, e*h*l, ?_, ?_⟩
  · have qeq : q = a*d-b*c := rfl
    unfold disc
    rw [determinant, determinant, determinant, qeq]
    grind
  · unfold area
    rw [lx, ry, oz]
    grind

theorem one {t : Tensor} (i j k : Fin 2) (h : t i j k % modulus ≠ 0)
    (fs : List Factor) (same : SameWord fs t) : 1 ≤ fs.length := by
  have m := agree same i j k
  match fs with
  | [] => exact False.elim (h (m.symm.trans rfl))
  | _ :: _ => simp

theorem two {t : Tensor} (p : Cut)
    (h : left (observed t) p % modulus ≠ 0 ∨ right (observed t) p % modulus ≠ 0 ∨
      out (observed t) p % modulus ≠ 0)
    (fs : List Factor) (same : SameWord fs t) : 2 ≤ fs.length := by
  obtain ⟨l,r,q⟩ := cuts (agree same) p p p
  unfold EqW at l r q
  rw [← l, ← r, ← q] at h
  match fs with
  | [] => simp [left, right, out, cross, observed, coefficient] at h
  | [f] =>
    have a : left (observed (coefficient [f])) p = 0 := by
      simp [left, observed, coefficient]; grind
    have b : right (observed (coefficient [f])) p = 0 := by
      simp [right, observed, coefficient]; grind
    have c : out (observed (coefficient [f])) p = 0 := by
      simp [out, cross, observed, coefficient]; grind
    simp [a,b,c] at h
  | _ :: _ :: _ => simp

/-- Any length-0 or length-1 list can be padded to two factors. -/
private theorem pad {fs : List Factor} (h : fs.length < 3) :
    ∃ f g : Factor, coefficient fs = coefficient [f,g] := by
  let o : Factor := ⟨[],[],[]⟩
  match fs with
  | [] => exact ⟨o,o,by funext i j k; simp [coefficient,o,atIndex]⟩
  | [f] => exact ⟨f,o,by funext i j k; simp [coefficient,o,atIndex]⟩
  | [f,g] => exact ⟨f,g,rfl⟩
  | _ :: _ :: _ :: _ => simp at h; omega

def NonSquare (d : Int) : Prop :=
  ∀ x : Fin 64, (x.val:Int) * x.val % 64 ≠ d % 64

instance (d : Int) : Decidable (NonSquare d) := by unfold NonSquare; infer_instance

private theorem excludes_square {d k : Int} (h : NonSquare d) (e : EqW (k*k) d) : False := by
  let x : Fin 64 := ⟨(k % 64).toNat, by omega⟩
  have hx : (x.val:Int) = k % 64 := by dsimp [x]; omega
  apply h x
  rw [hx, ← Int.mul_emod]
  unfold EqW modulus at e
  omega

private theorem divides {d a k w : Int} (x : EqW (k*k) d) (y : EqW (k*w) a)
    (p : Int) (hp : p = 2 ∨ p = 8) (hd : d % p = 0) : a*a % p = 0 := by
  unfold EqW modulus at x y
  have hk : k*k % p = 0 := by rcases hp with rfl | rfl <;> omega
  have hw : a % p = k*w % p := by rcases hp with rfl | rfl <;> omega
  have reorder : k*w*(k*w) = k*k*(w*w) := by grind
  rw [Int.mul_emod, hw, ← Int.mul_emod, reorder, Int.mul_emod, hk, Int.zero_mul, Int.zero_emod]

theorem three {t : Tensor} (x y z : Cut)
    (h : let d := disc (observed t)
         let w := area (observed t) x y z
         (d % 2 = 0 ∧ w*w % 2 ≠ 0) ∨ (d % 8 = 0 ∧ w*w % 8 ≠ 0) ∨ NonSquare d)
    (fs : List Factor) (same : SameWord fs t) : 3 ≤ fs.length := by
  apply Nat.le_of_not_gt
  intro short
  obtain ⟨f,g,eq⟩ := pad short
  have a := agree same
  rw [eq] at a
  have d := disc_congr a
  obtain ⟨l,r,o⟩ := cuts a x y z
  have v : EqW (area (observed (coefficient [f,g])) x y z) (area (observed t) x y z) :=
    mulW (mulW l r) o
  obtain ⟨k,w,dk,vk⟩ := rank_two f g x y z
  rw [dk] at d
  rw [vk] at v
  rcases h with ⟨e,n⟩ | ⟨e,n⟩ | bad
  · exact n (divides d v 2 (Or.inl rfl) e)
  · exact n (divides d v 8 (Or.inr rfl) e)
  · exact excludes_square bad d

end TensorFactor.Consumer.Word
