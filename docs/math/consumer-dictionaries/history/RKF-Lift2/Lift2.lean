import Std
namespace RKF.Lift2
open Lean.Grind
variable {K : Type} [CommRing K]

-- New minus old main squares, after clearing the common factor 1/2.
theorem square (u e x y p q : K) :
 (u+2*e)*(x+2*p)*(y+2*q) - 2*u*(x+p)*(y+q) + (u-2*e)*x*y =
 2*(u*p*q+e*(2*p*y+2*q*x+4*p*q)) := by grind

-- A signed pair uses two rows instead of the base row. Clear denominator 4.
theorem signed_pair (a t x y w v : K) :
 (a-2*t)*(x+2*w)*(y+2*v) + (a+2*t)*(x-2*w)*(y-2*v) =
 2*a*x*y + 8*a*w*v - 8*t*(x*v+w*y) := by grind

theorem paired_cube (x y z w v s : K) :
 (x+2*w)*(y+2*v)*(z+2*s) + (x-2*w)*(y-2*v)*(z-2*s) =
 2*x*y*z+8*(x*v*s+w*y*s+w*v*z) := by grind

-- a = omega, b = 2 eta. This is twice the cubic discrepancy.
theorem cube_shift (a b x y z p q r : K) :
 (2*a+b)*(x+2*p)*(y+2*q)*(z+2*r)-2*a*(x+p)*(y+q)*(z+r)-b*x*y*z =
 2*((a+b)*(p*y*z+x*q*z+x*y*r) +
 (3*a+2*b)*(p*q*z+p*y*r+x*q*r)+(7*a+4*b)*p*q*r) := by grind

theorem cube_pair (a b x p v s : K) :
 2*(2*a+b)*(x+2*p)*v*s - 2*b*x*v*s =
 4*(a*x+(2*a+b)*p)*v*s := by grind

-- The cancellation occurs before division by two. b = 2 eta.
theorem extra_even (r c : K) : (1+2*r)+(-1+4*c) = 2*(r+2*c) := by grind

theorem cross_shift (x y p q w v t : K) :
 -2*t*((x+2*p)*v+w*(y+2*q))+2*t*(x*v+w*y) =
 -4*t*(p*v+w*q) := by grind

theorem double_shear (x : K) : 2*(2*x)^2=8*x^2 := by grind

-- Twice the 2 by 2 model block, multiplied by twice the adjugate of the pivot.
theorem block_inverse (u v g h : K) :
    u*(4*v) + (-4*g)*(4*h) = 4*(u*v-4*g*h) ∧
    u*(4*h) + (-4*g)*v = 4*(u*h-g*v) ∧
    (-4*g)*(4*v)+(4*u)*(4*h) = 16*(u*h-g*v) ∧
    (-4*g)*(4*h)+(4*u)*v = 4*(u*v-4*g*h) := by grind

-- Commutation of the two normalized blocks (absorb the sign in b and d).
theorem block_comm (a b c d : K) :
    a*c+b*(4*d)=c*a+d*(4*b) ∧ a*d+b*c=c*b+d*a ∧
    (4*b)*c+a*(4*d)=(4*d)*a+c*(4*b) ∧ (4*b)*d+a*c=(4*d)*b+c*a := by grind

-- Modulo four comparison after clearing the two unit denominators.
theorem block_unit (u v g h : K) :
    (u*v-4*g*h)*v-u*(v*v-4*h*h)=4*(u*h*h-g*h*v) := by grind

-- One-bit moment table of the exact signed evaluation.
theorem moments : -(1:Int)+2=1 ∧ -(-2:Int)+2*(-1)=0 ∧
    -((-2:Int)^2)+2*(-1)^2= -2 ∧ -((-2:Int)^3)+2*(-1)^3=6 := by decide

end RKF.Lift2

#print axioms RKF.Lift2.square
#print axioms RKF.Lift2.signed_pair
#print axioms RKF.Lift2.paired_cube
#print axioms RKF.Lift2.cube_shift
#print axioms RKF.Lift2.cube_pair
#print axioms RKF.Lift2.extra_even
#print axioms RKF.Lift2.cross_shift
#print axioms RKF.Lift2.double_shear
#print axioms RKF.Lift2.block_inverse
#print axioms RKF.Lift2.block_comm
#print axioms RKF.Lift2.block_unit
#print axioms RKF.Lift2.moments
