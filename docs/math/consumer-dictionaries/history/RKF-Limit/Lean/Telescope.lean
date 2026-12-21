import Layers
import UpperBits

namespace RKFLimit.High
variable {k : Nat}

def Packet {X : Type} (g e : Cube X) :=
  ∃ u v w a b c : Vec X, g = pure3 u v w ∧ e = tan3 u v w a b c

theorem packet_step {g e : Cube (Bits k)} (h : Packet g e) (i : Fin k) :
    Packet (mul g (P i)) (plus (mul g (E i)) (mul e (P i))) := by
  obtain ⟨U,V,W,a,b,d,rfl,rfl⟩ := h
  exact tangent_next U V W a b d (p i) (p i) (p i)
    (fun x => -c * (p i x - 6 * v i x)) (fun x => 6 * c * v i x) (fun x => 6 * c * v i x)

theorem P_cost (i : Fin k) : Budget 1 (P i) := Budget.pure _ _ _
theorem R_cost (i : Fin k) : Budget 1 (R i) := Budget.pure _ _ _

def packetError (l : List (Fin k)) (j : Nat) (g e : Cube (Bits k)) :=
  plus (mul g (minus (layer P A l (j+1)) (layer P R l (j+1)))) (mul e (layer P A l j))

theorem packet_zero (i : Fin k) (l : List (Fin k)) (g e : Cube (Bits k)) :
    packetError (i::l) 0 g e =
      packetError l 0 (mul g (P i)) (plus (mul g (E i)) (mul e (P i))) := by
  funext x y z
  simp only [packetError,layer,mul,plus,minus,first_layer P A R l]
  rw [show A i x y z = R i x y z + E i x y z by rfl]
  grind

theorem packet_succ (i : Fin k) (l : List (Fin k)) (j : Nat) (g e : Cube (Bits k)) :
    packetError (i::l) (j+1) g e = plus
      (packetError l (j+1) (mul g (P i)) (plus (mul g (E i)) (mul e (P i))))
      (plus
        (mul (mul g (R i)) (minus (layer P A l (j+1)) (layer P R l (j+1))))
        (mul (mul e (A i)) (layer P A l j))) := by
  funext x y z
  simp only [packetError,layer,mul,plus,minus]
  rw [show A i x y z = R i x y z + E i x y z by rfl]
  grind

theorem default_packet (X : Type) : Packet (fun _ _ _ : X => 1) (fun _ _ _ => 0) := by
  refine ⟨fun _ => 1,fun _ => 1,fun _ => 1,fun _ => 0,fun _ => 0,fun _ => 0,?_,?_⟩
  · funext; simp [pure3]
  · funext; simp [tan3,pure3,plus]

theorem remove_packet (l : List (Fin k)) (j : Nat) :
    minus (layer P A l (j+1)) (layer P R l (j+1)) =
    packetError l j (fun _ _ _ => 1) (fun _ _ _ => 0) := by
  funext; simp [packetError,plus,mul]

theorem packet_cost (l : List (Fin k)) (j : Nat) (g e : Cube (Bits k)) (hp : Packet g e) :
    Budget (3*5^j * binom l.length j) (packetError l j g e) := by
  induction l generalizing j g e with
  | nil =>
    cases j with
    | zero =>
      obtain ⟨U,V,W,a,b,d,rfl,rfl⟩ := hp
      apply (Budget.tangent U V W a b d).eqOf
      funext; simp [packetError,plus,mul,minus,layer]
    | succ j =>
      rw [List.length_nil,show binom 0 (j+1) = 0 by rfl,Nat.mul_zero]
      apply Budget.zero.eqOf
      funext; simp [packetError,plus,mul,minus,layer]
  | cons i l ih =>
    have next (d : Nat) := ih d _ _ (packet_step hp i)
    cases j with
    | zero =>
      rw [packet_zero]
      simpa [binom,ways] using (next 0)
    | succ j =>
      rw [packet_succ]
      have hg : Budget 1 g ∧ Budget 3 e := by
        obtain ⟨U,V,W,a,b,d,rfl,rfl⟩ := hp
        exact ⟨Budget.pure _ _ _,Budget.tangent _ _ _ _ _ _⟩
      have h₁ := ((hg.1.mul (R_cost i)).mul
        ((ih j _ _ (default_packet _)).eqOf (remove_packet l j)))
      have h₂ := ((hg.2.mul (A_cost i)).mul (layer_cost P A P_cost A_cost l j))
      apply ((next (j+1)).add (h₁.add h₂)).weaken
      rw [List.length_cons, show binom (l.length+1) (j+1) =
        binom l.length (j+1) + binom l.length j by rfl,Nat.mul_add]
      apply Nat.add_le_add_left
      have a : 4^j * binom l.length j ≤ 5^j * binom l.length j :=
        Nat.mul_le_mul_right _ (Nat.pow_le_pow_left (by decide) j)
      rw [Nat.pow_succ]
      simp only [Nat.mul_assoc, Nat.one_mul]
      rw [Nat.mul_left_comm (5^j) 5]
      omega

#print axioms packet_cost
end RKFLimit.High
