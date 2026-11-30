import RecursiveFuser

/-!
桥 1 规格的独立反例，全部使用第一期的状态机。
在含已构建 RecursiveFuser 的项目根目录运行 `lake env lean <本文件的路径>`。
-/

namespace BridgeSpecWitnesses
open RecursiveFuser

/-- 第一期的变体准入和给定变体下的命令回放分别检查。 -/
theorem admission_and_raw_replay :
    ¬ ValidVariant badInputVariant ∧
    checkLegalPlan (H0 0 0) badInputVariant [.launch 0 [.init 0] [] [], .tick1] = true :=
  ⟨validVariant_rejects_misplaced, by decide⟩

private def page : Region := ⟨1, 0, 1⟩

/-- 左侧动作 0 的两个输出槽给出同一值的两个分页副本。左侧动作 1 和右侧动作 2 构成传递屏障。 -/
def pagedBarrier : Variant (H0 0 2) where
  numActs := 3
  acts := fun
    | ⟨0, _⟩ => {
      eng := .mat, dur := 1, dur_pos := by decide, ctrlPreds := []
      inputs := [], outputs := [(7, 1, 1), (7, 1, 1)], scratch := [] }
    | ⟨1, _⟩ => {
      eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0]
      inputs := [], outputs := [], scratch := [] }
    | ⟨2, _⟩ => {
      eng := .dma, dur := 1, dur_pos := by decide, ctrlPreds := [1]
      inputs := [(7, 1)], outputs := [], scratch := [] }
  initCopies := []
  requiredOutputs := []

private def cutPrefix (dropSlot : Nat) : List Cmd :=
  [.launch 0 [] [page, page] [], .tick1, .free (.prod 0 dropSlot), .launch 1 [] [] [], .tick1]

private def cutState (keptSlot : Nat) : State :=
  ⟨2, [1, 0], [⟨.prod 0 keptSlot, 7, page⟩], []⟩

private def right (slot : Nat) : List Cmd := [.launch 2 [.prod 0 slot] [] [], .tick1]

/-- 两个前缀都能完成，逻辑接口相同。右侧显式绑定槽 0 的后缀只在一边可用。 -/
theorem one_producer_two_paged_interfaces :
    let h := H0 0 2
    ValidVariant pagedBarrier ∧
    exec h pagedBarrier (initState pagedBarrier) (cutPrefix 1) = some (cutState 0) ∧
    exec h pagedBarrier (initState pagedBarrier) (cutPrefix 0) = some (cutState 1) ∧
    (cutState 0).liveCopies.map (fun c => (c.val, c.reg.space)) =
      (cutState 1).liveCopies.map (fun c => (c.val, c.reg.space)) ∧
    (observe h pagedBarrier (cutState 0) (right 0)).reachesGoal = true ∧
    (observe h pagedBarrier (cutState 1) (right 1)).reachesGoal = true ∧
    (observe h pagedBarrier (cutState 1) (right 0)).legal = false := by
  exact ⟨validVariant_of_check (by decide), by decide, by decide, rfl, by decide, by decide, by decide⟩

/-- 单 tile，两级、两引擎。末级结果可选或必交。 -/
def twoStages (keepFinal : Bool) : Variant (H0 0 2) where
  numActs := 2
  acts := fun
    | ⟨0, _⟩ => {
      eng := .mat, dur := 1, dur_pos := by decide, ctrlPreds := []
      inputs := [], outputs := [(7, 1, 1)], scratch := [] }
    | ⟨1, _⟩ => {
      eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0]
      inputs := [(7, 1)], outputs := [(8, 1, 1)], scratch := [] }
  initCopies := []
  requiredOutputs := if keepFinal then [(8,1)] else []

private def untilCompletion : List Cmd :=
  [.launch 0 [] [page] [], .tick1, .launch 1 [.prod 0 0] [page] [], .tick1]
private def releaseInput := Cmd.free (.prod 0 0)
private def releaseFinal := Cmd.free (.prod 1 0)
private def finished (copies : List LiveCopy) : State := ⟨2, [1, 0], copies, []⟩
private def inputCopy : LiveCopy := ⟨.prod 0 0, 7, page⟩
private def finalCopy : LiveCopy := ⟨.prod 1 0, 8, page⟩

/-- 全部动作均已完成，两个状态时钟相同、没有在途动作。及时 free 的前后有不同的合法后缀。 -/
theorem eager_free_has_two_distinct_microstates :
    let h := H0 0 2
    let v := twoStages true
    let before := finished [finalCopy, inputCopy]
    let after := finished [finalCopy]
    ValidVariant v ∧ LegalPlan h v (untilCompletion ++ [releaseInput]) ∧
    exec h v (initState v) untilCompletion = some before ∧
    step h v before releaseInput = some after ∧
    before.clock = after.clock ∧ before.done = after.done ∧ before.inFlight = after.inFlight ∧
    spaceUsed (occupiedRegions before) 1 = 2 ∧ spaceUsed (occupiedRegions after) 1 = 1 ∧
    (observe h v before [releaseInput]).legal = true ∧
    (observe h v after [releaseInput]).legal = false := by
  exact ⟨validVariant_of_check (by decide), legalPlan_of_check (by decide), by decide,
    by decide, rfl, rfl, rfl, by decide, by decide, by decide, by decide⟩

/-- 若末级没有交付义务，只规范中间副本回收仍允许两种不同的末级状态。 -/
theorem optional_terminal_needs_a_policy :
    let h := H0 0 2
    let v := twoStages false
    let clean := untilCompletion ++ [releaseInput]
    ValidVariant v ∧ LegalPlan h v clean ∧ LegalPlan h v (clean ++ [releaseFinal]) ∧
    exec h v (initState v) clean = some (finished [finalCopy]) ∧
    exec h v (initState v) (clean ++ [releaseFinal]) = some (finished []) ∧
    (observe h v (finished [finalCopy]) [releaseFinal]).legal = true ∧
    (observe h v (finished []) [releaseFinal]).legal = false := by
  exact ⟨validVariant_of_check (by decide), legalPlan_of_check (by decide),
    legalPlan_of_check (by decide), by decide, by decide, by decide, by decide⟩

/-- 第一期原有的单 tile 流水轨迹耗时 8，终态仍保留两个中间副本。 -/
theorem original_pipeline_keeps_intermediates :
    let v := pipelinedVariant 1 2 (by decide)
    let t := pipelinedTrace 1 2
    LegalPlan (H0 0 4) v t ∧ deltaTime t = 8 ∧
    ((exec (H0 0 4) v (initState v) t).map (fun s => spaceUsed (occupiedRegions s) 1)) =
      some 2 ∧
    t.all (fun c => match c with | .free _ => false | _ => true) = true := by
  exact ⟨pipelinedTrace_legal 1 2 (by decide) (by decide), rfl, by decide, by decide⟩

end BridgeSpecWitnesses

#print axioms BridgeSpecWitnesses.admission_and_raw_replay
#print axioms BridgeSpecWitnesses.one_producer_two_paged_interfaces
#print axioms BridgeSpecWitnesses.eager_free_has_two_distinct_microstates
#print axioms BridgeSpecWitnesses.optional_terminal_needs_a_policy
#print axioms BridgeSpecWitnesses.original_pipeline_keeps_intermediates