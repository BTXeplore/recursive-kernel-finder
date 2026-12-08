import RecursiveFuser.BudgetWitness
import RecursiveFuser.MultiAddBudgetEvidence

namespace MultiAddPolicyEvidence
open MultiAddBudgetEvidence RecursiveFuser.FusionBudget BudgetPolicy

def checkClaim (cap : Nat) (claim : Option (Score × List Nat)) : Bool :=
  acceptsCanonical graph 0 root points cap claim

/-- Every natural budget has exactly one accepted answer on the pinned MultiAdd graph,
    including an explicit infeasibility answer when no complete path fits. -/
theorem exactly_one (cap : Nat) :
    ∃ claim, checkClaim cap claim = true ∧ ∀ other, checkClaim cap other = true → other = claim := by
  have decreasing : ∀ a : I, (graph a).all (fun e => decide (e.dst.val < a.val)) = true := by
    decide +kernel
  obtain ⟨claim, ok⟩ := acceptsCanonical_exists (s := root) (fun a : I => a.val)
    (by decide +kernel : graph 0 = []) (fun a e hm => of_decide_eq_true (List.all_eq_true.mp (decreasing a) e hm))
    cover cap
  exact ⟨claim, ok, fun _ ho => acceptsCanonical_unique ho ok⟩

end MultiAddPolicyEvidence
