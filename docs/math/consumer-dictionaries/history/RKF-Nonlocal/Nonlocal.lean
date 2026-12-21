import Std
namespace RKF.Nonlocal
open Lean.Grind
variable {K : Type} [CommRing K] [IsCharP K 2]

theorem orbit (a b c p q r : K) :
    a*q*r + p*b*r + p*q*c = b*p*r + q*a*r + q*p*c := by grind

theorem factor (x y a b s t p g : K)
    (hx : x*g = a*g) (hy : y*g = b*g) :
    x*(y*p+p*b+g*t)+y*(x*p+p*a+g*s) =
      (x*p+p*a+g*s)*b + (y*p+p*b+g*t)*a := by grind

-- One leakage row after the subset transform.
theorem leak (p q x y u v a b : K) :
   ((a+x)*p)*((b+v)*q)+((b+y)*p)*((a+u)*q) =
     p*q*(x*v+y*u+(x+u)*b+(y+v)*a) := by grind

-- The R correction is absorbed in the constant bilinear form.
theorem correction (x y u v r s : K) :
   (x+u)*(y*r+v*s)+(y+v)*(x*r+u*s) = (x*v+y*u)*(r+s) := by grind

-- The two rows and one paired column in identity (5).
theorem outer_pair (x y u v a b s t p q g h : K)
    (hx : x*g = a*g) (hy : y*g = b*g)
    (hu : u*h = a*h) (hv : v*h = b*h) :
    (x*p+p*a+g*s)*(v*q+q*b+h*t) +
    (y*p+p*b+g*t)*(u*q+q*a+h*s) =
    (x*v+y*u)*p*q+
    (x+u)*(p*b*q+p*t*h+g*t*q)+
    (y+v)*(p*a*q+p*s*h+g*s*q) := by grind

-- The three paired terms have a common alternating middle matrix.
theorem cyclic (x y z a b c i j k u v w : K)
    (hyz : y*w+z*v = v*c+w*b)
    (hxz : x*w+z*u = u*c+w*a)
    (hxy : x*v+y*u = u*b+v*a) :
    (i*v+j*u)*z+(i*w+k*u)*y+(j*w+k*v)*x =
      i*(v*c+w*b) + j*(u*c+w*a) + k*(u*b+v*a) := by grind

theorem kernel (a b c : K) :
    c*b+b*c=0 ∧ c*a+a*c=0 ∧ b*a+a*b=0 := by grind

end RKF.Nonlocal

#print axioms RKF.Nonlocal.orbit
#print axioms RKF.Nonlocal.factor
#print axioms RKF.Nonlocal.leak
#print axioms RKF.Nonlocal.correction
#print axioms RKF.Nonlocal.outer_pair
#print axioms RKF.Nonlocal.cyclic
#print axioms RKF.Nonlocal.kernel
