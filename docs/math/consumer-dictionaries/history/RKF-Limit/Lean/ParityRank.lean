import OuterRank
import LocalRing

open LocalBlocks
namespace RKFLimit
variable {α β : Type} {n : Nat}

theorem unitNZ {x : Rat} (hx : Residue x 1) : x ≠ 0 := by
  intro h
  rw [h] at hx
  have := hx.unique Residue.zero
  omega

theorem unitInv {x : Rat} (hx : Residue x 1) : Local (1 / x) := by
  have hn := unitNZ hx
  obtain ⟨z,⟨m,d,hd,hm⟩,e⟩ := hx
  refine ⟨d,d+2*m,by omega,?_⟩
  have eq : ((d+2*m:Int):Rat) = x*d := by
    rw [Rat.intCast_add, Rat.intCast_mul, ← hm]
    grind
  rw [eq]
  have h1 : 1 / x * x = 1 := Rat.div_mul_cancel hn
  grind

theorem pivotEven {x y z : Rat} (hx : Residue x 0) (hy : Residue y 1)
    (hz : Local z) : Residue (x / y * z) 0 := by
  obtain ⟨a,ha,he⟩ := hx
  refine ⟨a * (1 / y) * z, (ha.mul (unitInv hy)).mul hz, ?_⟩
  simp only [Rat.div_def]
  grind

/-- A matrix that reduces to the identity on a list of distinct indices needs at
least that many rational rank-one terms. No assumption on the rest of the matrix. -/
theorem parityRank [DecidableEq α] (ix : List α) (hd : ix.Nodup)
    {T : Mat α α} (h : Cost n T)
    (he : ∀ i ∈ ix, ∀ j ∈ ix, Residue (T i j) (if i = j then 1 else 0)) :
    ix.length ≤ n := by
  induction ix generalizing n T with
  | nil => simp
  | cons a l ih =>
    obtain ⟨ha,hl⟩ := List.nodup_cons.mp hd
    have hu := he a (by simp) a (by simp)
    simp at hu
    obtain ⟨m,hm,hs⟩ := h.pivot a a (unitNZ hu)
    have e : l.length ≤ m := by
      apply ih hl hs
      intro i hi j hj
      have hi' : i ≠ a := by intro e; rw [e] at hi; contradiction
      have hia := he i (by simp [hi]) a (by simp)
      simp [hi'] at hia
      have haj := he a (by simp) j (by simp [hj])
      have hij := he i (by simp [hi]) j (by simp [hj])
      have t := hij.sub (pivotEven hia hu haj.localRat)
      rw [Int.sub_zero] at t
      exact t
    simp [hm,e]

/-- A two-term linear combination on each axis preserves the rank budget.
This includes rectangular column concatenation and row masks. -/
def combine (T : Mat α α) (a b c d : β → α) (u v w z : β → Rat) : Mat β β :=
  fun i j => u i * (w j * T (a i) (c j) + z j * T (a i) (d j))
           + v i * (w j * T (b i) (c j) + z j * T (b i) (d j))

theorem Cost.combineRank {T : Mat α α} (h : Cost n T)
    (a b c d : β → α) (u v w z : β → Rat) :
    Cost n (combine T a b c d u v w z) := by
  induction h with
  | nil =>
    apply Cost.eqOf (@Cost.nil β β)
    funext i j
    unfold combine
    grind
  | @more n T r s hr ih =>
    apply Cost.eqOf (Cost.more (fun i => u i*r (a i)+v i*r (b i))
      (fun j => w j*s (c j)+z j*s (d j)) ih)
    funext i j
    unfold combine
    grind

#print axioms parityRank
end RKFLimit
