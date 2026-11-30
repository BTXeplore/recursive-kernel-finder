import RecursiveFuser

/-!
第一期独立复核。所有命题都使用原项目导出的定义与引理。
在该项目的根目录运行 `lake env lean <本文件的完整路径>` 即可复核。
文末的 `#eval` 单独回放四动作求解结果。
-/

namespace Phase1Review
open RecursiveFuser

/-- 四动作候选集外的可行初解。 -/
def outsideSeed : PlanResult (H0 0 0) :=
  ⟨indepVar 0, [], 0⟩

def outsideRun : PlanResult (H0 0 0) :=
  searchAllVariants (H0 0 0) (fun _ => 0) (fun _ _ => 0) [fourActVar] outsideSeed

theorem candidate_set_witness :
    ValidResult (H0 0 0) outsideSeed ∧
    ValidResult (H0 0 0) outsideRun ∧
    (∀ v ∈ [fourActVar], ValidVarLB (H0 0 0) v 0 ∧ ValidRemLB (H0 0 0) v (fun _ => 0)) ∧
    outsideRun.variant ∉ [fourActVar] ∧ outsideRun.cost = 0 ∧
    LegalPlan (H0 0 0) fourActVar fourActOptTrace ∧ deltaTime fourActOptTrace = 4 ∧
    (∀ t, LegalPlan (H0 0 0) fourActVar t → 4 ≤ deltaTime t) := by
  have hs : ValidResult (H0 0 0) outsideSeed := ⟨legalPlan_of_check (by decide), rfl⟩
  refine ⟨hs, hs, ?_, ?_, rfl, four_action_tight.1, four_action_tight.2.1, ?_⟩
  · intro v _
    exact ⟨fun _ _ => Nat.zero_le _, fun _ _ _ _ => Nat.zero_le _⟩
  · intro hmem
    have heq : outsideRun.variant = fourActVar := List.mem_singleton.mp hmem
    have hnum := congrArg (fun (v : Variant (H0 0 0)) => v.numActs) heq
    change 0 = 4 at hnum
    cases hnum
  · intro t ht
    exact (four_action_tight.2.2 t ht).2.2

/-- 搜索结果只能来自初解或已列的变体。这个来源性质不要求下界有效。 -/
theorem search_result_origin (h : Hardware)
    (varLB : Variant h → Nat) (remLB : (v : Variant h) → State → Nat)
    (vs : List (Variant h)) (seed : PlanResult h) (hseed : ValidResult h seed) :
    (searchAllVariants h varLB remLB vs seed).variant = seed.variant ∨
    (searchAllVariants h varLB remLB vs seed).variant ∈ vs := by
  induction vs generalizing seed with
  | nil => exact Or.inl rfl
  | cons v vs ih =>
    let next := if varLB v >= seed.cost then seed
      else searchVariant h v seed.cost (remLB v) (initState v) [] seed
    have hn : ValidResult h next ∧ (next.variant = v ∨ next.variant = seed.variant) := by
      dsimp only [next]
      split
      · exact ⟨hseed, Or.inr rfl⟩
      · have hv := searchVariant_valid h v seed.cost (remLB v) (initState v) [] seed rfl hseed
        exact ⟨hv.1, hv.2.2⟩
    change (searchAllVariants h varLB remLB vs next).variant = seed.variant ∨
      (searchAllVariants h varLB remLB vs next).variant ∈ v :: vs
    rcases ih next hn.1 with he | hm
    · rcases hn.2 with hn' | hn'
      · exact Or.inr (List.mem_cons.mpr (Or.inl (he.trans hn')))
      · exact Or.inl (he.trans hn')
    · exact Or.inr (List.mem_cons_of_mem v hm)

/-- 带候选成员资格的最优性。初解属于同一候选族时，返回值是族内实际达到的最小值。 -/
theorem search_optimal_in_family (h : Hardware)
    (varLB : Variant h → Nat) (remLB : (v : Variant h) → State → Nat)
    (vs : List (Variant h)) (seed : PlanResult h) (hseed : ValidResult h seed)
    (hin : seed.variant ∈ vs) (hvar : ∀ v ∈ vs, ValidVarLB h v (varLB v))
    (hrem : ∀ v ∈ vs, ValidRemLB h v (remLB v)) :
    let result := searchAllVariants h varLB remLB vs seed
    result.variant ∈ vs ∧ ValidResult h result ∧
      ∀ v ∈ vs, ∀ t, LegalPlan h v t → result.cost ≤ deltaTime t := by
  dsimp only
  have hopt := searchAllVariants_optimal h varLB remLB vs seed hseed hvar hrem
  refine ⟨?_, hopt.1, hopt.2.2⟩
  rcases search_result_origin h varLB remLB vs seed hseed with he | hm
  · exact he ▸ hin
  · exact hm

/-- 流水变体每个 tile 有一次必做的 DMA。此下界覆盖它的所有合法排程。 -/
theorem pipeline_dma_work (n d : Nat) (hd : 0 < d) (t : List Cmd)
    (ht : LegalPlan (H0 0 (4 * n)) (pipelinedVariant n d hd) t) :
    n * d ≤ deltaTime t := by
  let v := pipelinedVariant n d hd
  let ids := (List.range n).map (fun i => 3 * i + 1)
  have hnd : ids.Nodup :=
    List.Pairwise.map (fun i : Nat => 3 * i + 1) (fun a b hn he => hn (by omega)) List.nodup_range
  have hdma : ∀ a ∈ ids, ∃ ha : a < v.numActs,
      (v.acts ⟨a, ha⟩).eng = .dma ∧ (v.acts ⟨a, ha⟩).dur = d := by
    intro a ha
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ha
    have hi' := List.mem_range.mp hi
    have hm : (3 * i + 1) % 3 = 1 := by omega
    have hlt : 3 * i + 1 < v.numActs := by change 3 * i + 1 < 3 * n; omega
    exact ⟨hlt, by simp [v, pipelinedVariant, hm]⟩
  have hwork := work_bound (v := v) .dma ids hnd (fun a ha => by
    obtain ⟨h, heng, _⟩ := hdma a ha
    exact ⟨h, heng⟩) t ht
  have heq : totalDur v ids = n * d := by
    unfold totalDur
    have hmap : ids.map (fun a => if ha : a < v.numActs then (v.acts ⟨a, ha⟩).dur else 0) =
        List.replicate ids.length d := by
      apply List.map_eq_replicate_iff.mpr
      intro a ha
      obtain ⟨hlt, _, hdur⟩ := hdma a ha
      simpa [hlt] using hdur
    rw [hmap, List.sum_replicate_nat]
    simp [ids]
  rw [← heq]
  change totalDur v ids ≤ 1 * deltaTime t at hwork
  simpa only [Nat.one_mul] using hwork

/-- 慢 DMA 下，一条已知合法的本地排程击败每一条合法流水排程。 -/
theorem slow_dma_no_reversal (n : Nat) (hn : 0 < n) :
    LegalPlan (H0 0 (4 * n)) (localVariant n) (localTrace n) ∧
    ∀ t, LegalPlan (H0 0 (4 * n)) (pipelinedVariant n 7 (by decide)) t →
      deltaTime (localTrace n) < deltaTime t := by
  refine ⟨localTrace_legal n, ?_⟩
  intro t ht
  have hwork := pipeline_dma_work n 7 (by decide) t ht
  rw [deltaTime_localTrace]
  omega

/-- DMA 为两拍时，胜者分别击败对方变体的所有合法排程。 -/
theorem fast_dma_crossover :
    (LegalPlan (H0 0 4) (localVariant 1) (localTrace 1) ∧
      ∀ t, LegalPlan (H0 0 4) (pipelinedVariant 1 2 (by decide)) t →
        deltaTime (localTrace 1) < deltaTime t) ∧
    (LegalPlan (H0 0 8) (pipelinedVariant 2 2 (by decide)) (pipelinedTrace 2 2) ∧
      ∀ t, LegalPlan (H0 0 8) (localVariant 2) t →
        deltaTime (pipelinedTrace 2 2) < deltaTime t) := by
  refine ⟨⟨localTrace_legal 1, ?_⟩, ⟨legalPlan_of_check (by decide), ?_⟩⟩
  · intro t ht
    have hc : IsChain (pipelinedVariant 1 2 (by decide)) [0, 1, 2] :=
      .cons 0 1 [2] (by decide) (by decide) (by decide)
        (.cons 1 2 [] (by decide) (by decide) (by decide) (.single 2 (by decide)))
    have hbound := chain_bound hc t ht
    change 8 ≤ deltaTime t at hbound
    change 6 < deltaTime t
    omega
  · intro t ht
    have hbound := remWorkLB_valid (H0 0 8) (localVariant 2) _ t (wf_initState _) ht
    change 12 ≤ deltaTime t at hbound
    change 11 < deltaTime t
    omega

/-- 容量为零的连续空间中预置一个长度为一的输入，且有一个真正读取它的动作。 -/
def misplacedInput : LiveCopy := ⟨.init 0, 7, ⟨0, 0, 1⟩⟩

def badInputVariant : Variant (H0 0 0) where
  numActs := 1
  acts := fun _ => {
    eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := []
    inputs := [(7, 0)], outputs := [], scratch := []
  }
  initCopies := [misplacedInput]
  requiredOutputs := [(7, 0)]

theorem input_admission_witness :
    misplacedInput.reg.fitsBool (H0 0 0) = false ∧
    WFState badInputVariant (initState badInputVariant) ∧
    LegalPlan (H0 0 0) badInputVariant [.launch 0 [.init 0] [] [], .tick1] :=
  ⟨by decide, wf_initState _, legalPlan_of_check (by decide)⟩

/-- 同一 CopyId 可以绑定到两个不同值，一次 free 会同时删除二者。 -/
def duplicateVariant : Variant (H0 2 0) where
  numActs := 1
  acts := fun _ => {
    eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := []
    inputs := [(7, 0), (8, 0)], outputs := [], scratch := []
  }
  initCopies := [⟨.init 0, 7, ⟨0, 0, 1⟩⟩, ⟨.init 0, 8, ⟨0, 1, 1⟩⟩]
  requiredOutputs := []

theorem duplicate_id_witness :
    LegalPlan (H0 2 0) duplicateVariant
      [.launch 0 [.init 0, .init 0] [] [], .tick1, .free (.init 0)] ∧
    ((step (H0 2 0) duplicateVariant (initState duplicateVariant) (.free (.init 0))).map
      (fun s => s.liveCopies.length)) = some 0 :=
  ⟨legalPlan_of_check (by decide), by decide⟩

/-- 两个动作从空内存开始。第二个动作必须同时保留第一个动作的输出并预留自身输出。 -/
def fragReachVar : Variant (H0 4 0) where
  numActs := 2
  acts := fun i => {
    eng := .vec, dur := 1, dur_pos := by decide
    ctrlPreds := if i.val = 0 then [] else [0]
    inputs := if i.val = 0 then [] else [(0, 0)]
    outputs := [(i.val, 0, 2)], scratch := []
  }
  initCopies := []
  requiredOutputs := [(1, 0)]

def fragPrefix (base : Nat) : List Cmd :=
  [.launch 0 [] [⟨0, base, 2⟩] [], .tick1]

def fragState (base : Nat) : State :=
  ⟨1, [0], [⟨.prod 0 0, 0, ⟨0, base, 2⟩⟩], []⟩

/-- 同一变体的两个可达前缀用量相同。固定一个后缀，在一侧达成目标，在另一侧无法执行。 -/
theorem reachable_fragmentation :
    let h := H0 4 0
    let suffix : List Cmd := [.launch 1 [.prod 0 0] [⟨0, 2, 2⟩] [], .tick1]
    exec h fragReachVar (initState fragReachVar) (fragPrefix 0) = some (fragState 0) ∧
    exec h fragReachVar (initState fragReachVar) (fragPrefix 1) = some (fragState 1) ∧
    spaceUsed (occupiedRegions (fragState 0)) 0 = spaceUsed (occupiedRegions (fragState 1)) 0 ∧
    (observe h fragReachVar (fragState 0) suffix).reachesGoal = true ∧
    (observe h fragReachVar (fragState 1) suffix).legal = false := by
  decide

/-- 长度为零的半开区间位于另一个区间内部时，现有布尔判定返回 false。 -/
theorem empty_region_witness : Region.disjointBool ⟨0, 1, 0⟩ ⟨0, 0, 2⟩ = false := by decide

-- 从合法初解 6 开始，运行公开的四动作求解器并回放返回的命令。
#eval
  let h := H0 0 0
  let seed : PlanResult h := ⟨fourActVar, fourActSuboptTrace, 6⟩
  let r := searchVariant h fourActVar 6 (remWorkLB h fourActVar) (initState fourActVar) [] seed
  (r.cost, checkLegalPlan h r.variant r.trace, r.trace)

end Phase1Review


#print axioms Phase1Review.candidate_set_witness
#print axioms Phase1Review.search_result_origin
#print axioms Phase1Review.search_optimal_in_family
#print axioms Phase1Review.pipeline_dma_work
#print axioms Phase1Review.slow_dma_no_reversal
#print axioms Phase1Review.fast_dma_crossover
#print axioms Phase1Review.input_admission_witness
#print axioms Phase1Review.duplicate_id_witness
#print axioms Phase1Review.reachable_fragmentation
#print axioms Phase1Review.empty_region_witness
