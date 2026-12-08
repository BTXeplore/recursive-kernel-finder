import RecursiveFuser.MultiAddCutTables

open RecursiveFuser.FusionBudget MultiAddBudgetEvidence MultiAddCutTables

namespace MultiAddCutEvidence

set_option maxRecDepth 16000
set_option maxHeartbeats 3000000

/-- Check stage destination, traffic and peak against the original edges,
    expanding the actual shared tables of this fixture. -/
theorem rows_exact (s : I) : sameEdges (graph s) (expanded (choices s) direct) = true := by
  exact (by decide +kernel : ∀ i : I, sameEdges (graph i) (expanded (choices i) direct) = true) s

theorem same_runs (s : I) (v : Score) :
    Runs graph 0 s v ↔ FactoredRuns choices direct 0 s v :=
  runs_iff_factored rows_exact

/-- Check the entire Pareto table returned by the optimizer at every interface.
    This includes feasibility and optimal traffic for any natural capacity. -/
theorem returned_exact (s : I) : Exact graph 0 s (returned s) := by
  have eq := (by decide +kernel : ∀ i : I, returned i = points i) s
  rw [eq]
  exact cover s

theorem every_budget (s : I) (cap cost : Nat) :
    within (returned s) cap cost = true ↔
      ∃ v, FactoredRuns choices direct 0 s v ∧ v.peak ≤ cap ∧ v.traffic ≤ cost := by
  rw [checked_query (returned_exact s)]
  simp only [same_runs]

/-- On this graph, equal answers to *all* suffix-budget queries distinguish
    every pair of different physical interfaces at the same cut. -/
theorem at_cut_equivalent_iff {a b : I} (sameCut : cut a = cut b) :
    (∀ cap cost, Attains graph 0 a cap cost ↔ Attains graph 0 b cap cost) ↔ a = b := by
  constructor
  · intro eq
    have ab := (covers_iff (cover a) (cover b)).mpr (fun p c => (eq p c).mpr)
    have ba := (covers_iff (cover b) (cover a)).mpr (fun p c => (eq p c).mp)
    have distinct : ∀ i j : I, cut i = cut j →
        covers (points i) (points j) = true → covers (points j) (points i) = true → i = j := by
      decide +kernel
    exact distinct a b sameCut ab ba
  · rintro rfl _ _
    exact Iff.rfl

/-- With identical resident SSA port n1.0, layout ordering reverses between
    these budgets; both observations concern only the suffix after the first Add. -/
theorem layout_reversal :
    Attains graph 0 rows32AfterFirstAdd 448 1672 ∧ ¬ Attains graph 0 denseAfterFirstAdd 448 1672 ∧
    Attains graph 0 denseAfterFirstAdd 734 992 ∧ ¬ Attains graph 0 rows32AfterFirstAdd 734 992 := by
  unfold Attains
  simp only [← checked_query (cover _)]
  decide +kernel

#print axioms covers_iff
#print axioms evicted_bytes
#print axioms charge_reduction
#print axioms two_level_reduction
#print axioms runs_iff_factored
#print axioms rows_exact
#print axioms same_runs
#print axioms returned_exact
#print axioms every_budget
#print axioms at_cut_equivalent_iff
#print axioms layout_reversal
end MultiAddCutEvidence
