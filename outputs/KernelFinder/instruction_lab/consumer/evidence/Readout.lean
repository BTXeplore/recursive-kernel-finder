import ConsumerWord

open TensorFactor TensorFactor.Consumer
namespace RKFConsumer

set_option maxRecDepth 4096
set_option maxHeartbeats 3000000

def coefficients : List Int := [1, 0, -1, -1, 1, 1, 1, 1]
def proposed : List Factor := [⟨[1, 0], [2, 1], [1, 0]⟩, ⟨[1, 1], [1, 1], [-1, 1]⟩]
def target (i j k : Nat) : Int := atIndex coefficients (4*k + 2*i + j)

theorem exactReadout (x y : Nat → Int) (k : Fin 2) :
    evaluate 2 2 x y k proposed = contract 2 2 x y k target := by
  have checked : ∀ i j k : Fin 2, coefficient proposed i j k % (0 : Int) =
      target i j k % (0 : Int) := by decide +kernel
  simpa using check_sound checked x y k

theorem allDepths (n : Nat) (x y : Nat → Nat → Int) (k : Fin 2) :
    sumN n (fun h => evaluate 2 2 (x h) (y h) k proposed) =
    sumN n (fun h => contract 2 2 (x h) (y h) k target) := by
  simp only [exactReadout]

theorem modulo (n : Nat) (x y : Nat → Nat → Int) (k : Fin 2) (d : Int) :
    sumN n (fun h => evaluate 2 2 (x h) (y h) k proposed) % d =
    sumN n (fun h => contract 2 2 (x h) (y h) k target) % d := by
  rw [allDepths]

theorem shortest (fs : List Factor) (same : Same fs target) :
    proposed.length ≤ fs.length := by
  exact two (t:=target) 0 0 0 0 1 0 (by decide +kernel) fs same

#print axioms shortest
#print axioms modulo

def wordProgram : List Factor := [⟨[1, 0], [2, 1], [1, 0]⟩, ⟨[1, 1], [1, 1], [-1, 1]⟩]

theorem wordReadout (n : Nat) (x y : Nat → Nat → Int) (k : Fin 2) :
    sumN n (fun h => evaluate 2 2 (x h) (y h) k wordProgram) % Word.modulus =
    sumN n (fun h => contract 2 2 (x h) (y h) k target) % Word.modulus := by
  apply Word.allWords
  decide +kernel

theorem wordShortest (fs : List Factor) (same : Word.SameWord fs target) :
    wordProgram.length ≤ fs.length := by
  exact Word.two (t:=target) ⟨0,0,1,0⟩ (by decide +kernel) fs same

#print axioms wordShortest
#print axioms wordReadout
end RKFConsumer
