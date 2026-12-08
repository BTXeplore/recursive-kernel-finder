import BilinearCut

/- Public semantics. This module is independent of the checker and all imported factor data. -/
namespace TensorFactor

structure Factor where
  left : List Int
  right : List Int
  output : List Int
  deriving DecidableEq, Repr

def sumN : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n+1, f => sumN n f + f n

def atIndex (xs : List Int) (i : Nat) := xs[i]?.getD 0
def dot (n : Nat) (x : Nat → Int) (v : List Int) := sumN n (fun i => x i * atIndex v i)
def evaluate (m n : Nat) (x y : Nat → Int) (k : Nat) : List Factor → Int
  | [] => 0
  | f :: fs => dot m x f.left * dot n y f.right * atIndex f.output k + evaluate m n x y k fs

def entry (a : BilinearCut.Mat) : Nat → Int
  | 0 => a.a | 1 => a.b | 2 => a.c | 3 => a.d | _ => 0

/-- Row-major AB for all integer inputs. Modulus 0 gives ordinary integer equality;
    modulus 2 gives equality in F₂. The reference multiplication predates this checker. -/
def MatMulClaim (modulus : Int) (fs : List Factor) : Prop :=
  ∀ (a b : BilinearCut.Mat) (k : Fin 4),
    evaluate 4 4 (entry a) (entry b) k fs % modulus = entry (a.mul b) k % modulus

/-- Add/subtract counts for separate signed-unit linear forms with free signs, copies and zeros. -/
def additions (fs : List Factor) (outputs : Nat) : Nat :=
  let formAdds (v : List Int) := (v.filter (· != 0)).length - 1
  let inputAdds := (fs.map fun f => formAdds f.left + formAdds f.right).sum
  inputAdds + ((List.range outputs).map fun k => (fs.filter (atIndex ·.output k != 0)).length - 1).sum

end TensorFactor
