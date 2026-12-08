import Init

namespace SelectionSummary

/-- On independently sorted shards use the same stable total order, including
    the global ID tie key. Rows carry complete scores before this operation. -/
def prefixMerge {α : Type} (le : α → α → Bool) : Nat → List α → List α → List α
  | 0, _, _ => []
  | k+1, [], ys => ys.take (k+1)
  | k+1, xs, [] => xs.take (k+1)
  | k+1, x :: xs, y :: ys =>
    if le x y then x :: prefixMerge le k xs (y :: ys)
    else y :: prefixMerge le k (x :: xs) ys

theorem prefix_merge_spec {α : Type} (le : α → α → Bool) (k : Nat) (xs ys : List α) :
    prefixMerge le k xs ys = ((xs.merge ys le).take k) := by
  induction k generalizing xs ys with
  | zero => simp [prefixMerge]
  | succ k ih =>
    cases xs with
    | nil => simp [prefixMerge]
    | cons x xs =>
      cases ys with
      | nil => simp [prefixMerge]
      | cons y ys =>
        by_cases h : le x y = true <;> simp [prefixMerge, h, ih]

theorem prefix_inputs {α : Type} (le : α → α → Bool) (k m n : Nat) (xs ys : List α)
    (hm : k ≤ m) (hn : k ≤ n) :
    prefixMerge le k (xs.take m) (ys.take n) = prefixMerge le k xs ys := by
  induction k generalizing m n xs ys with
  | zero => simp [prefixMerge]
  | succ k ih =>
    cases m with
    | zero => omega
    | succ m =>
      cases n with
      | zero => omega
      | succ n =>
        cases xs with
        | nil => simp [prefixMerge, List.take_take, Nat.min_eq_left hn]
        | cons x xs =>
          cases ys with
          | nil =>
            rw [prefix_merge_spec, prefix_merge_spec]
            simp [List.take_take]
            omega
          | cons y ys =>
            by_cases h : le x y = true
            · simpa [prefixMerge, h] using congrArg (List.cons x)
                (ih m (n+1) xs (y::ys) (by omega) (by omega))
            · simpa [prefixMerge, h] using congrArg (List.cons y)
                (ih (m+1) n (x::xs) ys (by omega) (by omega))

theorem merge_summaries {α : Type} (le : α → α → Bool) (k : Nat) (xs ys : List α) :
    (((xs.take k).merge (ys.take k) le).take k) = ((xs.merge ys le).take k) := by
  simpa only [prefix_merge_spec] using prefix_inputs le k k k xs ys (by omega) (by omega)

/-- The same row-local immutable decoding function may be applied after
    gathering. Duplicate IDs and their observable order are preserved. -/
theorem gather_decode {I A B : Type} (ids : List I) (row : I → A) (decode : A → B) :
    (ids.map row).map decode = ids.map (decode ∘ row) := List.map_map

/-- Neither local rank winner is the global winner when scores are partial sums. -/
theorem partial_scores_counterexample :
    (5 : Nat) < 6 ∧ 0 < 6 ∧ 6 + 0 < 5 + 5 ∧ 0 + 6 < 5 + 5 := by decide

end SelectionSummary
