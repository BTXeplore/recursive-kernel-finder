import Consumer
import RawXor

open LocalBlocks (Integral pert lam)
namespace RKFLimit
open Concrete
variable {V : Type} [DecidableEq V]

def triple (vs x y z : List V) (T : List V → List V → List V → Rat) : Rat :=
  (axis vs x).act fun i => (axis vs y).act fun j => (axis vs z).act (T i j)

theorem triple_int (vs x y z : List V) (E : List V → List V → List V → Int) :
    ∃ b : Int, triple vs x y z (fun i j k => (E i j k : Rat)) = (b : Rat) := by
  classical
  have a (i j : List V) := axis_int vs z (E i j)
  let F := fun i j => Classical.choose (a i j)
  have b (i : List V) := axis_int vs y (F i)
  let G := fun i => Classical.choose (b i)
  obtain ⟨n,hn⟩ := axis_int vs x G
  refine ⟨n,?_⟩
  have e (i j) : (axis vs z).act (fun k => (E i j k : Rat)) = (F i j : Rat) :=
    Classical.choose_spec (a i j)
  have e' (i) : (axis vs y).act (fun j => (F i j : Rat)) = (G i : Rat) :=
    Classical.choose_spec (b i)
  simp only [triple, e, e', hn]

theorem triple_lift (vs : List V) (hd : vs.Nodup) (x y z : List V)
    (l : List (Restrict.Term (List V) (List V) (List V)))
    (E : List V → List V → List V → Int)
    (h : ∀ i j k, Restrict.tensor l i j k = (raw vs i j k : Rat) + lam * (E i j k : Rat)) :
    ∃ b : Int, triple vs x y z (Restrict.tensor l) =
      (bitEntry vs x y z : Rat) + lam * (b : Rat) := by
  obtain ⟨b,hb⟩ := triple_int vs x y z E
  refine ⟨b,?_⟩
  have tt : Restrict.tensor l = fun i j k => lam * (E i j k : Rat) + (raw vs i j k : Rat) := by
    funext i j k
    rw [h, Rat.add_comm]
  rw [tt, ← hb, ← transform vs hd x y z]
  simp only [triple, Form.lin]
  exact Rat.add_comm _ _

theorem xor_lower (vs : List V) (hd : vs.Nodup) (hall : ∀ a : V, a ∈ vs)
    (hk : 2 ≤ vs.length) (l : List (Restrict.Term (List V) (List V) (List V)))
    (E : List V → List V → List V → Int)
    (h : ∀ i j k, Restrict.tensor l i j k = (raw vs i j k : Rat) + lam * (E i j k : Rat)) :
    Powers.base vs.length ≤ l.length ∧
    binom (vs.length-2) 9 ≤ 220*(l.length - Powers.base vs.length) ∧
    (vs.length-10)^9 ≤ (220*362880)*(l.length - Powers.base vs.length) := by
  classical
  let U := fun i : Small vs => axis vs i.val
  let w := fun a => axis vs [a]
  have t (z : List V) (i j : Small vs) := triple_lift vs hd i.val j.val z l E h
  let err := fun z i j => Classical.choose (t z i j)
  apply consumer_ninth vs hd hk l U U (axis vs []) w (err []) (fun a => err [a])
  · funext i j
    have e := Classical.choose_spec (t [] i j)
    exact e.trans (congrArg (fun z : Int => (z : Rat) + lam * (err [] i j : Rat)) (empty_entry vs hd i j))
  · intro a
    funext i j
    have e := Classical.choose_spec (t [a] i j)
    exact e.trans (congrArg (fun z : Int => (z : Rat) + lam * (err [a] i j : Rat)) (single_entry vs hd i j a (hall a)))

#print axioms xor_lower
end RKFLimit
