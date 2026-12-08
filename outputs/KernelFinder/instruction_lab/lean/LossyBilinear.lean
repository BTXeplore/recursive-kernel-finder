import BilinearCut

namespace LossyBilinear

inductive Width where | zero | one | two | three | four deriving DecidableEq
def Width.bits : Width → Nat | .zero => 0 | .one => 1 | .two => 2 | .three => 3 | .four => 4
/-- Maximum difference of two sender sums in one consecutive bucket. -/
def Width.span : Width → Nat | .zero => 14 | .one => 7 | .two => 3 | .three => 1 | .four => 0
def Width.radius (w : Width) := 7*w.span

def InWidth (w : Width) (enc : Nat → Nat → Nat) :=
  ∀ x y : Fin 8, enc x y < 2^w.bits
def Accurate (e : Nat) (enc : Nat → Nat → Nat) (recv : Nat → Nat → Nat → Nat) :=
  ∀ x y z t : Fin 8, (x.val+y.val)*(z.val+t.val) ≤ recv (enc x y) z t + e ∧
                      recv (enc x y) z t ≤ (x.val+y.val)*(z.val+t.val) + e

def bucket (w : Width) (s : Nat) := s/(w.span+1)
def midpoint (w : Width) (token t : Nat) :=
  let lo := token*(w.span+1)
  let hi := min 14 (lo + w.span)
  ((lo+hi)*t)/2
def encoder (w : Width) (x y : Nat) := bucket w (x+y)
def decoder (w : Width) (token z t : Nat) := midpoint w token (z+t)

private def total (x y : Fin 8) : Fin 15 := ⟨x.val+y.val, by have := x.isLt; have := y.isLt; omega⟩

/-- A realizable upper bound for every row, including odd midpoint rounding and the last partial bucket. -/
theorem midpoint_upper (w : Width) : InWidth w (encoder w) ∧ Accurate w.radius (encoder w) (decoder w) := by
  have tab : ∀ s t : Fin 15, bucket w s < 2^w.bits ∧
      s.val*t.val ≤ midpoint w (bucket w s) t + w.radius ∧
      midpoint w (bucket w s) t ≤ s.val*t.val + w.radius := by
    cases w <;> decide +kernel
  exact ⟨fun x y => (tab (total x y) 0).1, fun x y z t => (tab (total x y) (total z t)).2⟩

/-- Against the receiver (7,7), M+1 sender sums separated by span defeat any M codes at smaller error. -/
theorem packing_lower (w : Width) {e : Nat} {enc : Nat → Nat → Nat} {recv : Nat → Nat → Nat → Nat}
    (width : InWidth w enc) (acc : Accurate e enc recv) : w.radius ≤ e := by
  by_cases ok : w.radius ≤ e
  · exact ok
  · let a := fun i => min (i*w.span) 7
    let b := fun i => i*w.span - a i
    have range (i : Nat) (hi : i < 2^w.bits+1) : i*w.span < 15 := by
      cases w <;> simp [Width.bits, Width.span] at hi ⊢ <;> omega
    have ha (i : Nat) : a i < 8 := by dsimp [a]; omega
    have hb (i : Nat) (hi : i < 2^w.bits+1) : b i < 8 := by
      have := range i hi; dsimp [a,b]; omega
    have hsum (i : Nat) : a i + b i = i*w.span := by dsimp [a,b]; omega
    have capacity := BilinearCut.packing_cut (n := 2^w.bits+1) (bits := w.bits) (e := e)
      (fun i => enc (a i) (b i)) (fun code => recv code 7 7) (fun i => i*w.span*14)
      (fun i hi => width ⟨a i, ha i⟩ ⟨b i, hb i hi⟩)
      (fun i hi => by
        have h := acc ⟨a i, ha i⟩ ⟨b i, hb i hi⟩ 7 7
        change (a i + b i)*14 ≤ _ ∧ _ ≤ (a i + b i)*14 + e at h
        rwa [hsum] at h)
      (fun i _ j _ hij => by
        cases w <;> simp [Width.radius,Width.span] at ok ⊢ <;> omega)
    omega

/-- The minimum possible worst-case absolute error among all deterministic fixed-width one-way protocols. -/
theorem exact_radius (w : Width) (e : Nat) :
    (∃ enc recv, InWidth w enc ∧ Accurate e enc recv) ↔ w.radius ≤ e := by
  constructor
  · rintro ⟨_,_,h,a⟩; exact packing_lower w h a
  · intro he
    obtain ⟨hw,ha⟩ := midpoint_upper w
    refine ⟨encoder w, decoder w, hw, fun x y z t => ?_⟩
    obtain ⟨h1,h2⟩ := ha x y z t
    exact ⟨Nat.le_trans h1 (Nat.add_le_add_left he _), Nat.le_trans h2 (Nat.add_le_add_left he _)⟩

end LossyBilinear
