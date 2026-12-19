import Std

/- Local identities used in construction.md and threshold.md.
   All indices represent integer counts. No finite-precision division is used. -/
namespace RKF.Stars

def moment (t i : Int) (p m : Nat) : Int :=
  (1-2*t)*(-4)^(p+m) + 2*((-4)^p*(-2-4*i)^m+(t-1-i)*(-4)^(p+m))

theorem constant (t : Int) : (1-2*t)+2*t=1 := by omega

theorem once (t i : Int) : moment t i 0 1 = 0 := by
  unfold moment
  grind

theorem different (t i : Int) : moment t i 1 1 = 0 := by
  unfold moment
  grind

theorem repeated (t i : Int) : moment t i 0 2 = -8+32*i^2 := by
  unfold moment
  grind

theorem uniqueMax (t i : Int) : moment t i 2 1 = 0 := by
  unfold moment
  grind

theorem twoMax (t i : Int) : moment t i 1 2 = 32*(1-4*i^2) := by
  unfold moment
  grind

theorem allSame (t i : Int) :
    moment t i 0 3 = 48+32*(i-6*i^2-4*i^3) := by
  unfold moment
  grind

theorem boundary9 (x y : Int) :
    (2^32 : Int) ∣ ((2^27)*x)*(32*y) := by
  exact ⟨x*y, by grind⟩

theorem boundary10 (x y : Int) :
    (2^32 : Int) ∣ ((2^30)*x)*(4*y) := by
  exact ⟨x*y, by grind⟩

-- Entry with one consumer. The extended column equals x on high slots.
theorem shared (x y z : Int) : 2*x*y*z = x*y*(2*z) := by grind

-- Six ordered placements. Scalar entries may come from different slots.
theorem polar (a b c x y z p q r : Int) :
    (a+x+p)*(b+y+q)*(c+z+r) - (a+x)*(b+y)*(c+z) -
    (a+p)*(b+q)*(c+r) - (x+p)*(y+q)*(z+r) +
    a*b*c + x*y*z + p*q*r =
    a*y*r + a*q*z + x*b*r + x*q*c + p*b*z + p*y*c := by grind

theorem shear (x : Int) : 2*(2*x)^2=8*x^2 := by grind

-- Clearing local odd denominators in the two-column moment recurrence.
theorem recurrence (p u w v : Int) :
    w*p^2+v*u^2=(p+u)*(w*p+v*u)-p*u*(w+v) ∧
    w*p^3+v*u^3=(p+u)*(w*p^2+v*u^2)-p*u*(w*p+v*u) := by grind

end RKF.Stars

#print axioms RKF.Stars.constant
#print axioms RKF.Stars.once
#print axioms RKF.Stars.different
#print axioms RKF.Stars.repeated
#print axioms RKF.Stars.uniqueMax
#print axioms RKF.Stars.twoMax
#print axioms RKF.Stars.allSame
#print axioms RKF.Stars.boundary9
#print axioms RKF.Stars.boundary10
#print axioms RKF.Stars.shared
#print axioms RKF.Stars.polar
#print axioms RKF.Stars.shear
#print axioms RKF.Stars.recurrence
