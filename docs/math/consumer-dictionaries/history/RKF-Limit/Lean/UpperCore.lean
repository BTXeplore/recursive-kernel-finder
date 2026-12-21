import Guard

/-! Exact integer decompositions and the product rule for three factors. -/
namespace RKFLimit.High

abbrev Cube (X : Type) := X → X → X → Int
abbrev Vec (X : Type) := X → Int

variable {X : Type}

def pure3 (u v w : Vec X) : Cube X := fun x y z => u x * v y * w z
def mul (f g : Cube X) : Cube X := fun x y z => f x y z * g x y z
def plus (f g : Cube X) : Cube X := fun x y z => f x y z + g x y z
def minus (f g : Cube X) : Cube X := fun x y z => f x y z - g x y z

def Budget (n : Nat) (f : Cube X) :=
  ∃ l : List (IntegerTerm X), l.length ≤ n ∧ integerTensor l = f

def tan3 (u v w a b c : Vec X) : Cube X :=
  plus (plus (pure3 a v w) (pure3 u b w)) (pure3 u v c)

variable {f g : Cube X} {m n : Nat}

theorem Budget.eqOf (hf : Budget m f) (he : g = f) : Budget m g :=
  he.symm ▸ hf

theorem Budget.weaken (hf : Budget m f) (hle : m ≤ n) : Budget n f := by
  obtain ⟨l,h,e⟩ := hf
  exact ⟨l,Nat.le_trans h hle,e⟩

theorem Budget.zero : Budget 0 (fun _ _ _ : X => 0) := ⟨[],Nat.le_refl 0,rfl⟩

theorem Budget.pure (u v w : Vec X) : Budget 1 (pure3 u v w) := by
  refine ⟨[⟨u,v,w⟩],Nat.le_refl 1,?_⟩
  funext x y z
  simp [integerTensor, pure3]
  ac_rfl

private theorem tensor_append (l r : List (IntegerTerm X)) (x y z : X) :
    integerTensor (l ++ r) x y z = integerTensor l x y z + integerTensor r x y z := by
  simp [integerTensor, List.sum_append]

theorem Budget.add (hf : Budget m f) (hg : Budget n g) : Budget (m+n) (plus f g) := by
  obtain ⟨l,hl,rfl⟩ := hf
  obtain ⟨r,hr,rfl⟩ := hg
  exact ⟨l ++ r, by rw [List.length_append]; exact Nat.add_le_add hl hr,
    by funext x y z; exact tensor_append l r x y z⟩

private def termMul (p q : IntegerTerm X) : IntegerTerm X :=
  ⟨fun x => p.u x * q.u x, fun y => p.v y * q.v y, fun z => p.w z * q.w z⟩

private theorem tensor_map (p : IntegerTerm X) (l : List (IntegerTerm X)) (x y z : X) :
    integerTensor (l.map (termMul p)) x y z =
    p.w z * p.v y * p.u x * integerTensor l x y z := by
  induction l with
  | nil => simp [integerTensor]
  | cons q l ih =>
    change (p.w z * q.w z) * (p.v y * q.v y) * (p.u x * q.u x) +
      integerTensor (l.map (termMul p)) x y z =
      p.w z * p.v y * p.u x * (q.w z * q.v y * q.u x + integerTensor l x y z)
    rw [ih, Int.mul_add]
    ac_rfl

private def cross (l r : List (IntegerTerm X)) :=
  l.flatMap fun p => r.map (termMul p)

private theorem cross_len (l r : List (IntegerTerm X)) :
    (cross l r).length = l.length * r.length := by
  induction l with
  | nil => simp [cross]
  | cons p l ih =>
    change (r.map (termMul p) ++ cross l r).length = (l.length+1) * r.length
    rw [List.length_append,List.length_map,ih,Nat.succ_mul,Nat.add_comm]

private theorem cross_tensor (l r : List (IntegerTerm X)) :
    integerTensor (cross l r) = mul (integerTensor l) (integerTensor r) := by
  funext x y z
  induction l with
  | nil => simp [cross, mul, integerTensor]
  | cons p l ih =>
    change integerTensor (r.map (termMul p) ++ cross l r) x y z =
      (p.w z * p.v y * p.u x + integerTensor l x y z) * integerTensor r x y z
    rw [tensor_append, tensor_map, ih, Int.add_mul]
    rfl

theorem Budget.mul (hf : Budget m f) (hg : Budget n g) :
    Budget (m*n) (High.mul f g) := by
  obtain ⟨l,hl,rfl⟩ := hf
  obtain ⟨r,hr,rfl⟩ := hg
  exact ⟨cross l r, by rw [cross_len]; exact Nat.mul_le_mul hl hr, cross_tensor l r⟩

theorem Budget.tangent (u v w a b c : Vec X) : Budget 3 (tan3 u v w a b c) :=
  ((Budget.pure a v w).add (Budget.pure u b w)).add (Budget.pure u v c)

theorem tangent_next (u v w a b c p q r d e f : Vec X) :
    ∃ U V W A B C : Vec X,
      mul (pure3 u v w) (pure3 p q r) = pure3 U V W ∧
      plus (mul (pure3 u v w) (tan3 p q r d e f))
        (mul (tan3 u v w a b c) (pure3 p q r)) = tan3 U V W A B C := by
  refine ⟨fun x => u x * p x, fun y => v y * q y, fun z => w z * r z,
    fun x => u x * d x + a x * p x, fun y => v y * e y + b y * q y,
    fun z => w z * f z + c z * r z, ?_, ?_⟩
  · funext x y z
    simp only [mul,pure3]
    ac_rfl
  · funext x y z
    simp only [plus,mul,tan3,pure3,Int.add_mul,Int.mul_add]
    ac_rfl

end RKFLimit.High
