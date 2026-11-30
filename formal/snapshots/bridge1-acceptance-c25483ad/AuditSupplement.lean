import RecursiveFuser

/-!
桥 1 的独立验收推论与边界见证。仅使用已交付模块的公开定义与定理。
在已构建的项目根目录运行 `lake env lean <此文件的完整路径>`。
-/

namespace Bridge1Acceptance
open RecursiveFuser

/-! ## 物理切口上的最小成本。none 表示不存在合法计划。 -/

def IsMinimum (C : Nat → Prop) (m : Nat) : Prop :=
  C m ∧ ∀ k, C k → m ≤ k

private theorem existsMinimum (C : Nat → Prop) (h : ∃ k, C k) : ∃ m, IsMinimum C m := by
  classical
  obtain ⟨n, hn⟩ := h
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases hs : ∃ j, j < n ∧ C j
    · obtain ⟨j, hj, hc⟩ := hs
      exact ih j hj hc
    · refine ⟨n, hn, ?_⟩
      intro j hj
      by_cases he : n ≤ j
      · exact he
      · exact False.elim (hs ⟨j, by omega, hj⟩)

noncomputable def minimumCost (C : Nat → Prop) : Option Nat := by
  classical
  exact if h : ∃ k, C k then some (Classical.choose (existsMinimum C h)) else none

private theorem minimumCost_some (C : Nat → Prop) (m : Nat) :
    minimumCost C = some m ↔ IsMinimum C m := by
  classical
  by_cases h : ∃ k, C k
  · let z := Classical.choose (existsMinimum C h)
    have hz : IsMinimum C z := Classical.choose_spec (existsMinimum C h)
    have hv : minimumCost C = some z := by simp [minimumCost, h, z]
    rw [hv, Option.some.injEq]
    exact ⟨fun he => he ▸ hz, fun hm => Nat.le_antisymm (hz.2 m hm.1) (hm.2 z hz.1)⟩
  · have hv : minimumCost C = none := by simp [minimumCost, h]
    constructor
    · intro he
      rw [hv] at he
      cases he
    · intro hm
      exact False.elim (h ⟨m, hm.1⟩)

private theorem minimumCost_none (C : Nat → Prop) :
    minimumCost C = none ↔ ¬ ∃ k, C k := by
  classical
  by_cases h : ∃ k, C k <;> simp [minimumCost, h]

def planCost {h : Hardware} (v : Variant h) (k : Nat) : Prop :=
  ∃ t, LegalPlan h v t ∧ deltaTime t = k

def leftCost {h : Hardware} (v : Variant h) (cut : BarrierCut v) (L : List LiveCopy) (k : Nat) : Prop :=
  ∃ p s, exec h v (initState v) p = some s ∧
    StatePermEq s (reconstructBarrierState v cut L) ∧ deltaTime p = k

def rightCost {h : Hardware} (v : Variant h) (cut : BarrierCut v) (L : List LiveCopy) (k : Nat) : Prop :=
  ∃ q, CompletesFrom h v (reconstructBarrierState v cut L) q ∧ deltaTime q = k

def plusCost : Option Nat → Option Nat → Option Nat
  | some a, some b => some (a + b)
  | _, _ => none

private theorem join_cost {h : Hardware} {v : Variant h} (hv : ValidVariant v) (cut : BarrierCut v)
    (L : List LiveCopy) {a b : Nat} (hl : leftCost v cut L a) (hr : rightCost v cut L b) :
    planCost v (a + b) := by
  obtain ⟨p, s, hp, hs, rfl⟩ := hl
  obtain ⟨q, hq, rfl⟩ := hr
  exact ⟨p ++ q, (barrier_bellman_decomposition hv cut).1 L p q s hp hs hq⟩

private theorem sameMinimum (A B : Nat → Prop) (hs : ∀ k, B k → A k)
    (hc : ∀ k, A k → ∃ j, B j ∧ j ≤ k) : minimumCost A = minimumCost B := by
  classical
  by_cases ha : ∃ k, A k
  · obtain ⟨m, hm⟩ := existsMinimum A ha
    obtain ⟨j, hj, hle⟩ := hc m hm.1
    have he : j = m := Nat.le_antisymm hle (hm.2 j (hs j hj))
    subst j
    have hb : IsMinimum B m := ⟨hj, fun k hk => hm.2 k (hs k hk)⟩
    exact ((minimumCost_some A m).2 hm).trans ((minimumCost_some B m).2 hb).symm
  · have hb : ¬∃ k, B k := fun ⟨k, hk⟩ => ha ⟨k, hs k hk⟩
    exact ((minimumCost_none A).2 ha).trans ((minimumCost_none B).2 hb).symm

/-- 一般物理接口 Bellman 值等式。两个子问题对同一物理接口分别取最小值。 -/
theorem physical_bellman_value {h : Hardware} {v : Variant h} (hv : ValidVariant v) (cut : BarrierCut v) :
    minimumCost (planCost v) =
      minimumCost (fun k => ∃ L : List LiveCopy,
        (∀ c ∈ L, inCutInterface v cut c.val c.reg.space = true) ∧
        plusCost (minimumCost (leftCost v cut L)) (minimumCost (rightCost v cut L)) = some k) := by
  apply sameMinimum
  · intro k ⟨L, _, hc⟩
    cases la : minimumCost (leftCost v cut L) with
    | none => simp [la, plusCost] at hc
    | some a =>
      cases rb : minimumCost (rightCost v cut L) with
      | none => simp [la, rb, plusCost] at hc
      | some b =>
        have he : a + b = k := by simpa [la, rb, plusCost] using hc
        rw [← he]
        exact join_cost hv cut L ((minimumCost_some _ _).1 la).1 ((minimumCost_some _ _).1 rb).1
  · intro k ⟨t, ht, hdt⟩
    obtain ⟨L, p, q, s, hL, hp, hs, hq, hsum⟩ := (barrier_bellman_decomposition hv cut).2 t ht
    have ha : leftCost v cut L (deltaTime p) := ⟨p, s, hp, hs, rfl⟩
    have hb : rightCost v cut L (deltaTime q) := ⟨q, hq, rfl⟩
    obtain ⟨a, hma⟩ := existsMinimum _ ⟨_, ha⟩
    obtain ⟨b, hmb⟩ := existsMinimum _ ⟨_, hb⟩
    have hle := Nat.add_le_add (hma.2 _ ha) (hmb.2 _ hb)
    refine ⟨a + b, ⟨L, hL, ?_⟩, (hsum.trans hdt) ▸ hle⟩
    rw [(minimumCost_some _ _).2 hma, (minimumCost_some _ _).2 hmb]
    rfl

/-- 唯一物理接口的标量加法，包含前缀或后缀不可行的情形。 -/
theorem singleton_bellman_value {h : Hardware} {v : Variant h} (hv : ValidVariant v)
    (cut : BarrierCut v) (spec : UniquePagedCutSpec v cut) :
    minimumCost (planCost v) =
      plusCost (minimumCost (leftCost v cut spec.canonicalCopies))
        (minimumCost (rightCost v cut spec.canonicalCopies)) := by
  let L := spec.canonicalCopies
  have factor : ∀ k, planCost v k →
      ∃ a b, leftCost v cut L a ∧ rightCost v cut L b ∧ a + b = k := by
    intro k ⟨t, ht, hdt⟩
    obtain ⟨p, f, q, hnorm, _, _, htime⟩ := barrier_cut_normalization hv cut t ht
    obtain ⟨s, hp, hs, hq⟩ := barrier_unique_interface_bellman hv cut spec p f q hnorm
    refine ⟨deltaTime (p ++ f), deltaTime q, ⟨p ++ f, s, hp, hs, rfl⟩, ⟨q, hq, rfl⟩, ?_⟩
    rw [← deltaTime_append]
    exact htime.trans hdt
  change minimumCost (planCost v) = plusCost (minimumCost (leftCost v cut L)) (minimumCost (rightCost v cut L))
  cases hl : minimumCost (leftCost v cut L) with
  | none =>
    apply (minimumCost_none _).2
    rintro ⟨k, hk⟩
    obtain ⟨a, _, ha, _, _⟩ := factor k hk
    exact (minimumCost_none _).1 hl ⟨a, ha⟩
  | some a =>
    cases hr : minimumCost (rightCost v cut L) with
    | none =>
      apply (minimumCost_none _).2
      rintro ⟨k, hk⟩
      obtain ⟨_, b, _, hb, _⟩ := factor k hk
      exact (minimumCost_none _).1 hr ⟨b, hb⟩
    | some b =>
      apply (minimumCost_some (planCost v) (a + b)).2
      have ha := (minimumCost_some _ _).1 hl
      have hb := (minimumCost_some _ _).1 hr
      refine ⟨join_cost hv cut L ha.1 hb.1, ?_⟩
      intro k hk
      obtain ⟨i, j, hi, hj, rfl⟩ := factor k hk
      exact Nat.add_le_add (ha.2 i hi) (hb.2 j hj)

/-! ## 有界枚举与可达性。两个一拍工序都要为自己的输出预留一个分页单位。 -/

def twoStagePool (cap : Nat) : PipeSpec (H0 0 cap) where
  K := 2
  hK := by decide
  n := 1
  pool := ⟨1, by change 1 < 2; decide⟩
  poolCap := cap
  pool_kind := rfl
  eng := fun r => if r.val = 0 then .mat else .vec
  eng_inj := by decide
  eng_cap1 := fun _ => rfl
  dur := fun _ => 1
  dur_pos := fun _ => by decide
  outSize := fun _ => 1
  hasFinalOut := true
  keepFinal := false
  keepFinal_implies_has := by decide
  noFinalOut_zero := by decide

private abbrev tight := twoStagePool 1
private def page : Region := ⟨1, 0, 1⟩

private def node : Fin 3 → State
  | ⟨0, _⟩ => initState tight.toVariant
  | ⟨1, _⟩ => ⟨0, [], [], [⟨0, 1, [], [(0, page)], []⟩]⟩
  | ⟨2, _⟩ => ⟨0, [0], [⟨.prod 0 0, 0, page⟩], []⟩

private def inNodes (s : State) : Bool :=
  (List.finRange 3).any (fun i => decide (summary s = summary (node i)))

private theorem inNodes_iff (s : State) :
    inNodes s = true ↔ ∃ i : Fin 3, summary s = summary (node i) := by
  simp [inNodes, List.any_eq_true]

private def closedOut : Option State → Bool
  | none => true
  | some s => inNodes s

private theorem node_step (i : Fin 3) (op : MacroOp) :
    closedOut (tight.macroStep (node i) op) = true := by
  cases op with
  | tickAndClean =>
    exact (by decide : ∀ j : Fin 3, closedOut (tight.macroStep (node j) .tickAndClean) = true) i
  | launch a =>
    by_cases ha : a < 2
    · exact (by decide : ∀ (j : Fin 3) (b : Fin 2),
          closedOut (tight.macroStep (node j) (.launch b.val)) = true) i ⟨a, ha⟩
    · have hn : ¬ a < tight.toVariant.numActs := ha
      simp [PipeSpec.macroStep, PipeSpec.expandMacroOp, exec, step, hn, closedOut]

private theorem step_inNodes {s s' : State} {op : MacroOp}
    (hs : inNodes s = true) (hs' : tight.macroStep s op = some s') : inNodes s' = true := by
  obtain ⟨i, hi⟩ := (inNodes_iff s).1 hs
  have hinf : s.inFlight = (node i).inFlight := congrArg Summary.inFlight hi
  have hargs : tight.expandMacroOp s op = tight.expandMacroOp (node i) op := by
    cases op <;> simp [PipeSpec.expandMacroOp, hinf]
  have he := exec_congruence (H0 0 1) tight.toVariant (tight.expandMacroOp (node i) op) s (node i) hi
  change exec _ _ s (tight.expandMacroOp s op) = some s' at hs'
  rw [hargs] at hs'
  rw [hs'] at he
  cases hr : tight.macroStep (node i) op with
  | none =>
    change exec _ _ (node i) (tight.expandMacroOp (node i) op) = none at hr
    simp [hr] at he
  | some r =>
    have hb := node_step i op
    rw [hr] at hb
    obtain ⟨j, hj⟩ := (inNodes_iff r).1 hb
    change exec _ _ (node i) (tight.expandMacroOp (node i) op) = some r at hr
    have heq : summary s' = summary r := by simpa only [hr, Option.map_some, Option.some.injEq] using he
    exact (inNodes_iff s').2 ⟨j, heq.trans hj⟩

private theorem trace_inNodes (ops : List MacroOp) {s e : State} {cs : List Cmd}
    (hs : inNodes s = true) (hex : tight.expandMacroTrace s ops = some (cs, e)) : inNodes e = true := by
  induction ops generalizing s cs e with
  | nil =>
    simp only [PipeSpec.expandMacroTrace, Option.some.injEq, Prod.mk.injEq] at hex
    exact hex.2 ▸ hs
  | cons op rest ih =>
    simp only [PipeSpec.expandMacroTrace] at hex
    cases hx : exec (H0 0 1) tight.toVariant s (tight.expandMacroOp s op) with
    | none => simp [hx] at hex
    | some q =>
      cases hy : tight.expandMacroTrace q rest with
      | none => simp [hx, hy] at hex
      | some p =>
        obtain ⟨qs, fin⟩ := p
        simp only [hx, hy, Option.some.injEq, Prod.mk.injEq] at hex
        exact hex.2 ▸ ih (step_inNodes hs hx) hy

def allDone : PipeFrontier tight := ⟨fun _ => 1, fun _ => none⟩

/-- 一单位池的终态通过局部前沿检验并满足目标，任意原始轨迹均无法完成。
多给一个单位后，显式两拍计划即可完成。 -/
theorem locally_valid_goal_is_unreachable :
    ValidFrontier tight allDone ∧ IsGoal tight.toVariant (reconstructPipeState tight allDone) ∧
    (∀ t, ¬ LegalPlan (H0 0 1) tight.toVariant t) ∧
    LegalPlan (H0 0 2) (twoStagePool 2).toVariant
      [.launch 0 [] [page] [], .tick1, .launch 1 [.prod 0 0] [page] [], .tick1] := by
  refine ⟨?_, ?_, ?_, legalPlan_of_check (by decide)⟩
  · refine ⟨fun _ => Nat.le_refl 1, fun _ _ => Nat.le_refl 1, ?_, ?_, ?_⟩
    · intro r rem he
      cases he
    · intro r hr he
      exact False.elim (he rfl)
    · decide
  · change isGoalBool tight.toVariant (reconstructPipeState tight allDone) = true
    decide
  intro t hleg
  obtain ⟨ops, cs, e, hex, hlegal, _, _⟩ := pipe_eager_free_normalize tight t hleg
  have hnodes := trace_inNodes ops (by decide : inNodes (initState tight.toVariant) = true) hex
  obtain ⟨i, hi⟩ := (inNodes_iff e).1 hnodes
  obtain ⟨q, hq, hg⟩ := hlegal
  have he := (expandMacroTrace_exec tight ops _ _ _ hex).1
  have heq := Option.some.inj (he.symm.trans hq)
  subst q
  have hfalse := (by decide : ∀ j : Fin 3, isGoalBool tight.toVariant (node j) = false) i
  change isGoalBool tight.toVariant e = true at hg
  rw [isGoal_congruence tight.toVariant e (node i) hi, hfalse] at hg
  cases hg

private theorem two_stage_counts (c : Nat) (lags : Fin (tight.K - 1) → Nat) :
    @doneCntFromLags tight.K c lags = fun r =>
      if r.val = 0 then c else c - lags ⟨0, by decide⟩ := by
  funext ⟨r, hr⟩
  change r < 2 at hr
  match r, hr with
  | 0, _ => exact doneCntFromLags.eq_1 (K := 2) c lags (by decide)
  | 1, _ =>
    exact (doneCntFromLags.eq_2 (K := 2) c lags 0 (by decide)).trans
      (congrArg (fun v => v - lags ⟨0, by decide⟩) (doneCntFromLags.eq_1 (K := 2) c lags (by decide)))

/-- 参数乘积数的是枚举列表的条目。这个小例中初始空闲前沿出现两次。 -/
theorem frontier_enumeration_has_repetitions :
    (enumFrontierTuples tight).length = 16 ∧
    ((enumFrontierTuples tight).filter (fun F =>
      (List.finRange tight.K).all (fun r => F.doneCnt r == 0 && F.inFlightRem r == none))).length = 2 := by
  simp only [enumFrontierTuples, two_stage_counts]
  decide

/-! ## 屏障比较与逻辑接口的小实例 -/

private def sequentialTiles (n d : Nat) (hd : 0 < d) : List Cmd :=
  let P := pipelinedPipeSpec n d (4 * n) hd
  (List.range (3 * n)).flatMap (fun a =>
    [.launch a (P.actInBindings a) (P.actOutRegs a) []] ++
    List.replicate (P.dur (P.stageOf a)) .tick1)

/-- 两 tile 慢侧的下界可以达到，与已知合法的 11 拍流水直接比较。 -/
theorem both_sides_of_tile_barrier_comparison :
    let P := pipelinedPipeSpec 2 2 8 (by decide)
    let slow := barrieredPipeVariant 2 2 (by decide)
    ∃ fast, LegalPlan (H0 0 8) P.toVariant fast ∧ deltaTime fast = 11 ∧
      LegalPlan (H0 0 8) slow (sequentialTiles 2 2 (by decide)) ∧
      deltaTime (sequentialTiles 2 2 (by decide)) = 16 ∧
      ∀ t, LegalPlan (H0 0 8) slow t → 16 ≤ deltaTime t := by
  obtain ⟨_, t, _, _, _, hleg, _, _, hdt, hbar⟩ := counterexample_barrier_loses_pipelining_d2 2 (by decide)
  exact ⟨t, hleg, hdt, legalPlan_of_check (by decide), by decide, fun s hs => (hbar s hs).1⟩

private abbrev singleTile := pipelinedPipeSpec 1 2 4 (by decide)
private def afterFirst : BarrierCut singleTile.toVariant where
  isLeft := fun a => a.val == 0
  barrier := by
    intro a b ha hb
    have ha0 : a.val = 0 := by simpa using ha
    have hb0 : b.val ≠ 0 := by simpa using hb
    have hlt : b.val < 3 := b.isLt
    have d01 : CtrlReach singleTile.toVariant 0 1 :=
      .step 0 1 (by decide) (by decide)
    have d12 : CtrlReach singleTile.toVariant 1 2 :=
      .step 1 2 (by decide) (by decide)
    rw [ha0]
    rcases (show b.val = 1 ∨ b.val = 2 by omega) with h | h
    · exact h ▸ d01
    · exact h ▸ CtrlReach.trans _ _ _ d01 d12

/-- 单 tile 三个动作。切在动作 0 后，值 1 由右侧的动作 1 产生，由右侧的动作 2 读取。 -/
theorem right_local_value_passes_interface_test :
    inCutInterface singleTile.toVariant afterFirst 1 1 = true ∧
    singleTile.toVariant.initCopies = [] ∧
    (∀ a : Fin singleTile.toVariant.numActs, afterFirst.isLeft a = true →
      (1, 1, 1) ∉ (singleTile.toVariant.acts a).outputs) ∧
    (1, 1, 1) ∈ (singleTile.toVariant.acts ⟨1, by decide⟩).outputs ∧
    (1, 1) ∈ (singleTile.toVariant.acts ⟨2, by decide⟩).inputs := by
  decide

/-- 在独立四机模型中，给出的 12 拍排程还达到全体排程的最小值。 -/
theorem four_machine_minimum_attained :
    ValidFlowShop4 nonPermSt4 ∧ makespan4 nonPermSt4 = 12 ∧
    ∀ st, ValidFlowShop4 st → 12 ≤ makespan4 st := by
  refine ⟨counterexample_4machine_nonperm.2.1, counterexample_4machine_nonperm.2.2, ?_⟩
  intro st ⟨hprec, hmachine⟩
  have ha := hprec ⟨0, by decide⟩
  have hb := hprec ⟨1, by decide⟩
  have h0 := hmachine ⟨0, by decide⟩
  have h1 := hmachine ⟨1, by decide⟩
  have h2 := hmachine ⟨2, by decide⟩
  have h3 := hmachine ⟨3, by decide⟩
  dsimp only [proc4, makespan4] at ha hb h0 h1 h2 h3 ⊢
  omega

/-! ## 三阶段空闲前沿的有限交叉核对。一般计数的推导见验收记录。 -/

private def replayIdleTriple (n m j k : Nat) : Bool :=
  let P := pipelinedPipeSpec n 2 (4 * n) (by decide)
  let r0 : Fin P.K := ⟨0, by change 0 < 3; decide⟩
  let r1 : Fin P.K := ⟨1, by change 1 < 3; decide⟩
  let r2 : Fin P.K := ⟨2, by change 2 < 3; decide⟩
  let p := runStageRangeOps P r0 0 m ++ runStageRangeOps P r1 0 j ++ runStageRangeOps P r2 0 k
  let q := runStageRangeOps P r0 m (n - m) ++ runStageRangeOps P r1 j (n - j) ++
    runStageRangeOps P r2 k (n - k)
  match P.expandMacroTrace (initState P.toVariant) p with
  | none => false
  | some (_, s) =>
    let F := extractFrontier P s
    s.inFlight.isEmpty && F.doneCnt r0 == m && F.doneCnt r1 == j && F.doneCnt r2 == k &&
      (match P.expandMacroTrace s q with
       | some (_, e) => isGoalBool P.toVariant e
       | none => false)

private def countIdleTriples (n : Nat) : Nat :=
  let answers := (List.range (n + 1)).flatMap (fun m =>
    (List.range (m + 1)).flatMap (fun j => (List.range (j + 1)).map (fun k => replayIdleTriple n m j k)))
  (answers.filter id).length

-- 前两列为 tile 数与逐一回放成功的空闲前沿数。这是有限执行检查。
#eval [1, 2, 3, 4, 5].map (fun n => (n, countIdleTriples n))

end Bridge1Acceptance

#print axioms Bridge1Acceptance.physical_bellman_value
#print axioms Bridge1Acceptance.singleton_bellman_value
#print axioms Bridge1Acceptance.locally_valid_goal_is_unreachable
#print axioms Bridge1Acceptance.frontier_enumeration_has_repetitions
#print axioms Bridge1Acceptance.both_sides_of_tile_barrier_comparison
#print axioms Bridge1Acceptance.right_local_value_passes_interface_test
#print axioms Bridge1Acceptance.four_machine_minimum_attained