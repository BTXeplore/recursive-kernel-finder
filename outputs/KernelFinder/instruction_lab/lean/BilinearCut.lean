/- Exact two-site bilinear forms, fixed-width messages and bounded truncation.
   Arithmetic is over unbounded integers or naturals as specified in each section. -/
namespace BilinearCut

structure Mat where
  a : Int
  b : Int
  c : Int
  d : Int
  deriving DecidableEq, Repr

def Mat.det (m : Mat) := m.a*m.d - m.b*m.c
def Mat.mul (l r : Mat) : Mat :=
  ⟨l.a*r.a+l.b*r.c, l.a*r.b+l.b*r.d, l.c*r.a+l.d*r.c, l.c*r.b+l.d*r.d⟩
def Mat.tr (m : Mat) : Mat := ⟨m.a, m.c, m.b, m.d⟩
def Mat.gram (u : Mat) := u.tr.mul u
def Mat.form (m : Mat) (x y z w : Int) := x*(m.a*z+m.b*w) + y*(m.c*z+m.d*w)
def outer (x y z w : Int) : Mat := ⟨x*z, x*w, y*z, y*w⟩
def zero : Mat := ⟨0,0,0,0⟩
def price (m : Mat) : Nat := if m = zero then 0 else if m.det = 0 then 1 else 2

theorem det_mul (l r : Mat) : (l.mul r).det = l.det * r.det := by
  simp only [Mat.det, Mat.mul]; grind

theorem det_gram (u : Mat) : u.gram.det = u.det * u.det := by
  rw [Mat.gram, det_mul]
  simp only [Mat.tr, Mat.det]; grind

/-- Integer local linear maps on the two sites cannot increase this flattening rank over Q. -/
theorem price_restrict (l m r : Mat) : price ((l.mul m).mul r) ≤ price m := by
  by_cases hz : m = zero
  · subst m; simp [price, zero, Mat.mul]
  · by_cases hd : m.det = 0
    · have h : ((l.mul m).mul r).det = 0 := by simp [det_mul, hd]
      simp [price, hz, hd, h]; split <;> decide
    · simp [price, hz, hd]; split <;> (try split) <;> decide

def add (u v : Mat) : Mat := ⟨u.a+v.a, u.b+v.b, u.c+v.c, u.d+v.d⟩
abbrev Term := Int × Int × Int × Int
def expand : List Term → Mat
  | [] => zero
  | (x,y,z,w) :: ts => add (outer x y z w) (expand ts)

/-- A certificate against any sum of fewer separated scalar products. -/
theorem price_le_products (ts : List Term) : price (expand ts) ≤ ts.length := by
  match ts with
  | [] => decide
  | [(x,y,z,w)] =>
    have h : (expand [(x,y,z,w)]).det = 0 := by simp [expand, add, outer, zero, Mat.det]; grind
    simp [price, h]; split <;> decide
  | _ :: _ :: _ =>
    simp only [price, List.length_cons]; split <;> (try split) <;> omega

/-- Exact diagonalization of the symmetric exchange kernel in sum/difference coordinates.
    Multiplication by two avoids division and includes singular matrices. -/
theorem exchange_spectrum (a b x y z w : Int) :
    2 * (Mat.form ⟨a,b,b,a⟩ x y z w) =
      (a+b)*(x+y)*(z+w) + (a-b)*(x-y)*(z-w) := by
  simp only [Mat.form]; grind

theorem gram_sum (x y z w : Int) :
    (Mat.gram ⟨1,1,0,0⟩).form x y z w = (x+y)*(z+w) := by
  simp [Mat.gram, Mat.tr, Mat.mul, Mat.form]; grind

/-- For the exchange family the sum alone is sufficient exactly when the difference mode vanishes. -/
theorem sum_sufficient_iff (a b : Int) : (∃ g : Int → Int → Int, ∀ x y z w : Int,
    (Mat.form ⟨a,b,b,a⟩ x y z w) = g (x+y) (z+w)) ↔ a = b := by
  constructor
  · rintro ⟨g, h⟩
    have u := h 1 0 1 0
    have v := h 0 1 1 0
    simp [Mat.form] at u v
    exact u.trans v.symm
  · rintro rfl
    exact ⟨fun s t => a*s*t, by intros; simp only [Mat.form]; grind⟩

/- Fixed-length, one-way, deterministic communication. The receiver can distinguish all
   the indicated labels with a probe. Capacity counts messages; units are bits. -/
theorem distinct_labels_bound {n capacity : Nat} (enc : Nat → Nat)
    (inj : ∀ i < n, ∀ j < n, enc i = enc j → i = j)
    (width : ∀ i < n, enc i < capacity) : n ≤ capacity := by
  have mapNodup : ∀ xs : List Nat, xs.Nodup → (∀ i ∈ xs, i < n) → (xs.map enc).Nodup := by
    intro xs; induction xs with
    | nil => simp
    | cons i is ih =>
      intro hd hb
      obtain ⟨hnot, htail⟩ := List.nodup_cons.mp hd
      apply List.nodup_cons.mpr
      constructor
      · intro hm
        obtain ⟨j, hj, he⟩ := List.mem_map.mp hm
        have eq := inj j (hb j (by simp [hj])) i (hb i (by simp)) he
        exact hnot (eq ▸ hj)
      · exact ih htail (fun j hj => hb j (by simp [hj]))
  have h := mapNodup (List.range n) List.nodup_range (fun _ hi => List.mem_range.mp hi)
  have hsub : (List.range n).map enc ⊆ List.range capacity := by
    intro v hv
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hv
    exact List.mem_range.mpr (width i (List.mem_range.mp hi))
  simpa using h.length_le_of_subset hsub

theorem distinct_codes_bound {n bits : Nat} (enc : Nat → Nat)
    (inj : ∀ i < n, ∀ j < n, enc i = enc j → i = j)
    (width : ∀ i < n, enc i < 2^bits) : n ≤ 2^bits :=
  distinct_labels_bound enc inj width

/-- All sums 0..2K occur, and the receiver (1,0) distinguishes them. -/
theorem one_way_sum_bound {K bits : Nat} (positive : 0 < K)
    (send : Nat → Nat → Nat) (recv : Nat → Nat → Nat → Nat)
    (width : ∀ a ≤ K, ∀ b ≤ K, send a b < 2^bits)
    (exactCode : ∀ a ≤ K, ∀ b ≤ K, ∀ c ≤ K, ∀ d ≤ K, recv (send a b) c d = (a+b)*(c+d)) :
    2*K+1 ≤ 2^bits := by
  let enc := fun i => send (min i K) (i - min i K)
  have splitSum (i : Nat) : min i K + (i - min i K) = i := by omega
  have probe (i : Nat) (hi : i < 2*K+1) : recv (enc i) 1 0 = i := by
    simpa [enc, splitSum] using exactCode (min i K) (by omega) (i-min i K) (by omega) 1 (by omega) 0 (by omega)
  apply distinct_codes_bound enc
  · intro i hi j hj he
    rw [← probe i hi, ← probe j hj, he]
  · intro i hi; exact width _ (by omega) _ (by omega)

/-- On diagonal equality tensors, independent sites multiply their equality entries.
    Disjoint alphabets form a direct sum (off-diagonal blocks are zero). -/
def delta [DecidableEq α] (x y : α) : Nat := if x = y then 1 else 0
theorem delta_product [DecidableEq α] [DecidableEq β] (x y : α) (z w : β) :
    delta (x,z) (y,w) = delta x y * delta z w := by
  by_cases h : x = y <;> by_cases g : z = w <;> simp [delta,h,g]
theorem delta_sum [DecidableEq α] [DecidableEq β] (x y : Sum α β) :
    delta x y = match x,y with
      | .inl a,.inl b => delta a b | .inr a,.inr b => delta a b | _,_ => 0 := by
  cases x <;> cases y <;> simp [delta]

def LabelEmbedding (n m : Nat) : Prop := ∃ f : Nat → Nat,
  (∀ i < n, f i < m) ∧ (∀ i < n, ∀ j < n, f i = f j → i = j)

/-- Exact order on diagonal equality tensors for the restriction model of local injective relabeling. -/
theorem label_embedding_iff (n m : Nat) : LabelEmbedding n m ↔ n ≤ m := by
  constructor
  · rintro ⟨f, range, inj⟩; exact distinct_labels_bound f inj range
  · intro h; exact ⟨id, fun _ hi => Nat.lt_of_lt_of_le hi h, fun _ _ _ _ eq => eq⟩

theorem embedding_power (n m k : Nat) (pos : k ≠ 0) :
    LabelEmbedding (n^k) (m^k) ↔ LabelEmbedding n m := by
  simp only [label_embedding_iff]
  constructor
  · intro h
    by_cases ok : n ≤ m
    · exact ok
    · have strict := Nat.pow_lt_pow_left (show m < n by omega) pos
      omega
  · exact fun h => Nat.pow_le_pow_left h k

/-- An equality tensor on n^k labels (k independent radix-n digits).
    Even if all digits share an encoder, every label must have its own message. -/
theorem diagonal_power_cut (n k bits : Nat) (enc : Nat → Nat) (recv : Nat → Nat → Nat)
    (width : ∀ i < n^k, enc i < 2^bits)
    (correct : ∀ i < n^k, ∀ j < n^k, recv (enc i) j = delta i j) : n^k ≤ 2^bits := by
  apply distinct_codes_bound enc _ width
  intro i hi j hj he
  by_cases h : i = j
  · exact h
  · have a := correct i hi j hj
    have b := correct j hj j hj
    simp [delta,h,he] at a b; omega

/-- A one-probe packing lower bound for worst-case absolute error e, even for lossy protocols. -/
theorem packing_cut {n bits e : Nat} (enc recv truth : Nat → Nat)
    (width : ∀ i < n, enc i < 2^bits)
    (accurate : ∀ i < n, truth i ≤ recv (enc i) + e ∧ recv (enc i) ≤ truth i + e)
    (separated : ∀ i < n, ∀ j < n, i < j → truth i + 2*e < truth j) : n ≤ 2^bits := by
  apply distinct_codes_bound enc _ width
  intro i hi j hj he
  have a := accurate i hi; have b := accurate j hj
  rw [he] at a
  by_cases h : i < j
  · have := separated i hi j hj h; omega
  · by_cases g : j < i
    · have := separated j hj i hi g; omega
    · omega

inductive Precision where | exact | step2 | step4 deriving DecidableEq, Repr
def Precision.step : Precision → Nat | .exact => 1 | .step2 => 2 | .step4 => 4
def Precision.wordBits : Precision → Nat | .exact => 3 | .step2 => 2 | .step4 => 1
def Precision.sumBits : Precision → Nat | .exact => 4 | .step2 => 3 | .step4 => 2
def Precision.keep (p : Precision) (a : Nat) := p.step * (a / p.step)
def Precision.loss (p : Precision) := 14*14 - (2*p.keep 7)*(2*p.keep 7)

theorem sum_code_tight (p : Precision) :
    2^(p.sumBits-1) < 2*(7/p.step)+1 ∧ 2*(7/p.step)+1 ≤ 2^p.sumBits := by
  cases p <;> decide

/-- Any fixed-width encoder for the exact quantized function needs at least sumBits. -/
theorem protocol_min_width (p : Precision) (bits : Nat)
    (enc : Nat → Nat → Nat) (recv : Nat → Nat → Nat → Nat)
    (width : ∀ a ≤ 7/p.step, ∀ b ≤ 7/p.step, enc a b < 2^bits)
    (correct : ∀ a ≤ 7/p.step, ∀ b ≤ 7/p.step, ∀ c ≤ 7/p.step, ∀ d ≤ 7/p.step,
      recv (enc a b) c d = (a+b)*(c+d)) : p.sumBits ≤ bits := by
  have positive : 0 < 7/p.step := by cases p <;> decide
  have capacity := one_way_sum_bound positive enc recv width correct
  by_cases h : p.sumBits ≤ bits
  · exact h
  · have small : bits ≤ p.sumBits-1 := by omega
    have mono := Nat.pow_le_pow_right (by decide : 0 < 2) small
    have tight := (sum_code_tight p).1
    omega

/-- Unclipped natural multiplication, with explicit cross term in the product error. -/
theorem product_loss (a b da db : Nat) :
    (a+da)*(b+db) - a*b = a*db + da*b + da*db := by
  simp only [Nat.add_mul, Nat.mul_add]; omega

private theorem keep_bounds (p : Precision) : ∀ x : Fin 8,
    p.keep x ≤ x.val ∧ p.keep x ≤ p.keep 7 ∧ x.val - p.keep x ≤ 7 - p.keep 7 := by
  cases p <;> decide +kernel

/-- Exact worst-case error on four inputs in 0..7, quantizing components before either formula. -/
theorem tight_loss (p : Precision) (x y z w : Fin 8) :
    (x.val+y.val)*(z.val+w.val) -
      (p.keep x + p.keep y)*(p.keep z + p.keep w) ≤ p.loss := by
  let a := p.keep x + p.keep y
  let b := p.keep z + p.keep w
  let top := 2 * p.keep 7
  have hx := keep_bounds p x; have hy := keep_bounds p y
  have hz := keep_bounds p z; have hw := keep_bounds p w
  have ht := (keep_bounds p 7).1
  have ha : a ≤ top := by dsimp [a, top]; omega
  have hb : b ≤ top := by dsimp [b, top]; omega
  have hda : x.val+y.val-a ≤ 14-top := by dsimp [a, top]; omega
  have hdb : z.val+w.val-b ≤ 14-top := by dsimp [b, top]; omega
  have e1 := product_loss a b (x.val+y.val-a) (z.val+w.val-b)
  have e2 := product_loss top top (14-top) (14-top)
  rw [show a + (x.val+y.val-a) = x.val+y.val by dsimp [a]; omega,
      show b + (z.val+w.val-b) = z.val+w.val by dsimp [b]; omega] at e1
  rw [show top + (14-top) = 14 by dsimp [top]; change p.keep 7 ≤ 7 at ht; omega] at e2
  change (x.val+y.val)*(z.val+w.val)-a*b ≤ 14*14-top*top
  rw [e1,e2]
  exact Nat.add_le_add (Nat.add_le_add (Nat.mul_le_mul ha hdb) (Nat.mul_le_mul hda hb)) (Nat.mul_le_mul hda hdb)

theorem loss_attained (p : Precision) : (7+7)*(7+7) -
    (p.keep 7 + p.keep 7)*(p.keep 7 + p.keep 7) = p.loss := by cases p <;> decide

end BilinearCut
