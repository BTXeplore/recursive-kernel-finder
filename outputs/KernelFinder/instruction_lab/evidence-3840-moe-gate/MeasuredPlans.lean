import RecursiveFuser.ExecModel

open RecursiveFuser

set_option maxRecDepth 4096
set_option maxHeartbeats 3000000

-- One paged memory space. Durations are model ticks, not GPU timings.
def device : Hardware where
  cap := fun _ => 1
  cap_pos := fun _ => by decide
  numSpaces := 1
  memKind := fun _ => .paged 25030568

def initial : List LiveCopy :=
  [⟨.init 0, 0, ⟨0, 0, 2780160⟩⟩, ⟨.init 1, 1, ⟨0, 0, 2780160⟩⟩, ⟨.init 2, 2, ⟨0, 0, 2780160⟩⟩, ⟨.init 3, 3, ⟨0, 0, 3840⟩⟩, ⟨.init 4, 4, ⟨0, 0, 3840⟩⟩]

def makeVariant (actions : Array ActSpec) : Variant device where
  numActs := actions.size
  acts := fun i => actions[i]
  initCopies := initial
  requiredOutputs := [(7, 0), (12, 0)]

-- Value IDs: x=0, skip=1, gate_in=2, w1=3, w2=4, s1=5, u1=6, r=7, s2=8, h=9, g=10, m=11, y=12

-- stage_0_8
def variant0 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0), (3, 0), (1, 0), (4, 0), (2, 0)], outputs := [(7, 0, 2780160), (12, 0, 2780160)], scratch := [] }]
def trace0 : List Cmd := [.launch 0 [.init 0, .init 3, .init 1, .init 4, .init 2] [⟨0, 0, 2780160⟩, ⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant0 trace0 = true := by decide
theorem plan0_legal : LegalPlan device variant0 trace0 :=
  legalPlan_of_check (by decide)

-- stage_0_3/stage_3_8
def variant1 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0), (3, 0), (1, 0)], outputs := [(7, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(7, 0), (4, 0), (2, 0)], outputs := [(12, 0, 2780160)], scratch := [] }]
def trace1 : List Cmd := [.launch 0 [.init 0, .init 3, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .launch 1 [.prod 0 0, .init 4, .init 2] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant1 trace1 = true := by decide
theorem plan1_legal : LegalPlan device variant1 trace1 :=
  legalPlan_of_check (by decide)

-- stage_0_1/stage_1_3/stage_3_8
def variant2 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0)], outputs := [(5, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0), (5, 0), (3, 0), (1, 0)], outputs := [(7, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [1], inputs := [(7, 0), (4, 0), (2, 0)], outputs := [(12, 0, 2780160)], scratch := [] }]
def trace2 : List Cmd := [.launch 0 [.init 0] [⟨0, 0, 724⟩] [], .tick1, .launch 1 [.init 0, .prod 0 0, .init 3, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .launch 2 [.prod 1 0, .init 4, .init 2] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant2 trace2 = true := by decide
theorem plan2_legal : LegalPlan device variant2 trace2 :=
  legalPlan_of_check (by decide)

-- stage_0_1/stage_1_3/stage_3_4/stage_4_8
def variant3 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0)], outputs := [(5, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0), (5, 0), (3, 0), (1, 0)], outputs := [(7, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [1], inputs := [(7, 0)], outputs := [(8, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [2], inputs := [(7, 0), (8, 0), (4, 0), (2, 0)], outputs := [(12, 0, 2780160)], scratch := [] }]
def trace3 : List Cmd := [.launch 0 [.init 0] [⟨0, 0, 724⟩] [], .tick1, .launch 1 [.init 0, .prod 0 0, .init 3, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .launch 2 [.prod 1 0] [⟨0, 0, 724⟩] [], .tick1, .launch 3 [.prod 1 0, .prod 2 0, .init 4, .init 2] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant3 trace3 = true := by decide
theorem plan3_legal : LegalPlan device variant3 trace3 :=
  legalPlan_of_check (by decide)

-- stage_0_1/stage_1_2/stage_2_3/stage_3_4/stage_4_8
def variant4 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0)], outputs := [(5, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0), (5, 0), (3, 0)], outputs := [(6, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [1], inputs := [(6, 0), (1, 0)], outputs := [(7, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [2], inputs := [(7, 0)], outputs := [(8, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [3], inputs := [(7, 0), (8, 0), (4, 0), (2, 0)], outputs := [(12, 0, 2780160)], scratch := [] }]
def trace4 : List Cmd := [.launch 0 [.init 0] [⟨0, 0, 724⟩] [], .tick1, .launch 1 [.init 0, .prod 0 0, .init 3] [⟨0, 0, 2780160⟩] [], .tick1, .launch 2 [.prod 1 0, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .launch 3 [.prod 2 0] [⟨0, 0, 724⟩] [], .tick1, .launch 4 [.prod 2 0, .prod 3 0, .init 4, .init 2] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant4 trace4 = true := by decide
theorem plan4_legal : LegalPlan device variant4 trace4 :=
  legalPlan_of_check (by decide)

-- stage_0_1/stage_1_2/stage_2_3/stage_3_4/stage_4_5/stage_5_8
def variant5 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0)], outputs := [(5, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0), (5, 0), (3, 0)], outputs := [(6, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [1], inputs := [(6, 0), (1, 0)], outputs := [(7, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [2], inputs := [(7, 0)], outputs := [(8, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [3], inputs := [(7, 0), (8, 0), (4, 0)], outputs := [(9, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [4], inputs := [(2, 0), (9, 0)], outputs := [(12, 0, 2780160)], scratch := [] }]
def trace5 : List Cmd := [.launch 0 [.init 0] [⟨0, 0, 724⟩] [], .tick1, .launch 1 [.init 0, .prod 0 0, .init 3] [⟨0, 0, 2780160⟩] [], .tick1, .launch 2 [.prod 1 0, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .launch 3 [.prod 2 0] [⟨0, 0, 724⟩] [], .tick1, .launch 4 [.prod 2 0, .prod 3 0, .init 4] [⟨0, 0, 2780160⟩] [], .tick1, .launch 5 [.init 2, .prod 4 0] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant5 trace5 = true := by decide
theorem plan5_legal : LegalPlan device variant5 trace5 :=
  legalPlan_of_check (by decide)

-- stage_0_1/stage_1_2/stage_2_3/stage_3_4/stage_4_5/stage_5_6/stage_6_8
def variant6 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0)], outputs := [(5, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0), (5, 0), (3, 0)], outputs := [(6, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [1], inputs := [(6, 0), (1, 0)], outputs := [(7, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [2], inputs := [(7, 0)], outputs := [(8, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [3], inputs := [(7, 0), (8, 0), (4, 0)], outputs := [(9, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [4], inputs := [(2, 0)], outputs := [(10, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [5], inputs := [(9, 0), (10, 0)], outputs := [(12, 0, 2780160)], scratch := [] }]
def trace6 : List Cmd := [.launch 0 [.init 0] [⟨0, 0, 724⟩] [], .tick1, .launch 1 [.init 0, .prod 0 0, .init 3] [⟨0, 0, 2780160⟩] [], .tick1, .launch 2 [.prod 1 0, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .launch 3 [.prod 2 0] [⟨0, 0, 724⟩] [], .tick1, .launch 4 [.prod 2 0, .prod 3 0, .init 4] [⟨0, 0, 2780160⟩] [], .tick1, .launch 5 [.init 2] [⟨0, 0, 2780160⟩] [], .tick1, .launch 6 [.prod 4 0, .prod 5 0] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant6 trace6 = true := by decide
theorem plan6_legal : LegalPlan device variant6 trace6 :=
  legalPlan_of_check (by decide)

-- stage_0_1/stage_1_2/stage_2_3/stage_3_4/stage_4_5/stage_5_6/stage_6_7/stage_7_8
def variant7 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0)], outputs := [(5, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0), (5, 0), (3, 0)], outputs := [(6, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [1], inputs := [(6, 0), (1, 0)], outputs := [(7, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [2], inputs := [(7, 0)], outputs := [(8, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [3], inputs := [(7, 0), (8, 0), (4, 0)], outputs := [(9, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [4], inputs := [(2, 0)], outputs := [(10, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [5], inputs := [(9, 0), (10, 0)], outputs := [(11, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [6], inputs := [(11, 0)], outputs := [(12, 0, 2780160)], scratch := [] }]
def trace7 : List Cmd := [.launch 0 [.init 0] [⟨0, 0, 724⟩] [], .tick1, .launch 1 [.init 0, .prod 0 0, .init 3] [⟨0, 0, 2780160⟩] [], .tick1, .launch 2 [.prod 1 0, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .launch 3 [.prod 2 0] [⟨0, 0, 724⟩] [], .tick1, .launch 4 [.prod 2 0, .prod 3 0, .init 4] [⟨0, 0, 2780160⟩] [], .tick1, .launch 5 [.init 2] [⟨0, 0, 2780160⟩] [], .tick1, .launch 6 [.prod 4 0, .prod 5 0] [⟨0, 0, 2780160⟩] [], .tick1, .launch 7 [.prod 6 0] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant7 trace7 = true := by decide
theorem plan7_legal : LegalPlan device variant7 trace7 :=
  legalPlan_of_check (by decide)

-- stage_0_1/stage_1_8
def variant8 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0)], outputs := [(5, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0), (5, 0), (3, 0), (1, 0), (4, 0), (2, 0)], outputs := [(7, 0, 2780160), (12, 0, 2780160)], scratch := [] }]
def trace8 : List Cmd := [.launch 0 [.init 0] [⟨0, 0, 724⟩] [], .tick1, .launch 1 [.init 0, .prod 0 0, .init 3, .init 1, .init 4, .init 2] [⟨0, 0, 2780160⟩, ⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant8 trace8 = true := by decide
theorem plan8_legal : LegalPlan device variant8 trace8 :=
  legalPlan_of_check (by decide)

-- stage_0_4/stage_4_8
def variant9 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0), (3, 0), (1, 0)], outputs := [(7, 0, 2780160), (8, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(7, 0), (8, 0), (4, 0), (2, 0)], outputs := [(12, 0, 2780160)], scratch := [] }]
def trace9 : List Cmd := [.launch 0 [.init 0, .init 3, .init 1] [⟨0, 0, 2780160⟩, ⟨0, 0, 724⟩] [], .tick1, .launch 1 [.prod 0 0, .prod 0 1, .init 4, .init 2] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant9 trace9 = true := by decide
theorem plan9_legal : LegalPlan device variant9 trace9 :=
  legalPlan_of_check (by decide)

-- stage_0_2/stage_2_8
def variant10 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0), (3, 0)], outputs := [(6, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(6, 0), (1, 0), (4, 0), (2, 0)], outputs := [(7, 0, 2780160), (12, 0, 2780160)], scratch := [] }]
def trace10 : List Cmd := [.launch 0 [.init 0, .init 3] [⟨0, 0, 2780160⟩] [], .tick1, .launch 1 [.prod 0 0, .init 1, .init 4, .init 2] [⟨0, 0, 2780160⟩, ⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant10 trace10 = true := by decide
theorem plan10_legal : LegalPlan device variant10 trace10 :=
  legalPlan_of_check (by decide)

-- stage_0_3/stage_3_4/stage_4_8
def variant11 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0), (3, 0), (1, 0)], outputs := [(7, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(7, 0)], outputs := [(8, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [1], inputs := [(7, 0), (8, 0), (4, 0), (2, 0)], outputs := [(12, 0, 2780160)], scratch := [] }]
def trace11 : List Cmd := [.launch 0 [.init 0, .init 3, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .launch 1 [.prod 0 0] [⟨0, 0, 724⟩] [], .tick1, .launch 2 [.prod 0 0, .prod 1 0, .init 4, .init 2] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant11 trace11 = true := by decide
theorem plan11_legal : LegalPlan device variant11 trace11 :=
  legalPlan_of_check (by decide)

-- stage_0_1/stage_1_4/stage_4_8
def variant12 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0)], outputs := [(5, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0), (5, 0), (3, 0), (1, 0)], outputs := [(7, 0, 2780160), (8, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [1], inputs := [(7, 0), (8, 0), (4, 0), (2, 0)], outputs := [(12, 0, 2780160)], scratch := [] }]
def trace12 : List Cmd := [.launch 0 [.init 0] [⟨0, 0, 724⟩] [], .tick1, .launch 1 [.init 0, .prod 0 0, .init 3, .init 1] [⟨0, 0, 2780160⟩, ⟨0, 0, 724⟩] [], .tick1, .launch 2 [.prod 1 0, .prod 1 1, .init 4, .init 2] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant12 trace12 = true := by decide
theorem plan12_legal : LegalPlan device variant12 trace12 :=
  legalPlan_of_check (by decide)

-- stage_0_2/stage_2_3/stage_3_8
def variant13 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0), (3, 0)], outputs := [(6, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(6, 0), (1, 0)], outputs := [(7, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [1], inputs := [(7, 0), (4, 0), (2, 0)], outputs := [(12, 0, 2780160)], scratch := [] }]
def trace13 : List Cmd := [.launch 0 [.init 0, .init 3] [⟨0, 0, 2780160⟩] [], .tick1, .launch 1 [.prod 0 0, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .launch 2 [.prod 1 0, .init 4, .init 2] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant13 trace13 = true := by decide
theorem plan13_legal : LegalPlan device variant13 trace13 :=
  legalPlan_of_check (by decide)

-- stage_0_1/stage_1_2/stage_2_3/stage_3_8
def variant14 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0)], outputs := [(5, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0), (5, 0), (3, 0)], outputs := [(6, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [1], inputs := [(6, 0), (1, 0)], outputs := [(7, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [2], inputs := [(7, 0), (4, 0), (2, 0)], outputs := [(12, 0, 2780160)], scratch := [] }]
def trace14 : List Cmd := [.launch 0 [.init 0] [⟨0, 0, 724⟩] [], .tick1, .launch 1 [.init 0, .prod 0 0, .init 3] [⟨0, 0, 2780160⟩] [], .tick1, .launch 2 [.prod 1 0, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .launch 3 [.prod 2 0, .init 4, .init 2] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant14 trace14 = true := by decide
theorem plan14_legal : LegalPlan device variant14 trace14 :=
  legalPlan_of_check (by decide)

-- stage_0_1/stage_1_3/stage_3_5/stage_5_8
def variant15 : Variant device := makeVariant #[
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [], inputs := [(0, 0)], outputs := [(5, 0, 724)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0), (5, 0), (3, 0), (1, 0)], outputs := [(7, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [1], inputs := [(7, 0), (4, 0)], outputs := [(9, 0, 2780160)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [2], inputs := [(2, 0), (9, 0)], outputs := [(12, 0, 2780160)], scratch := [] }]
def trace15 : List Cmd := [.launch 0 [.init 0] [⟨0, 0, 724⟩] [], .tick1, .launch 1 [.init 0, .prod 0 0, .init 3, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .launch 2 [.prod 1 0, .init 4] [⟨0, 0, 2780160⟩] [], .tick1, .launch 3 [.init 2, .prod 2 0] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant15 trace15 = true := by decide
theorem plan15_legal : LegalPlan device variant15 trace15 :=
  legalPlan_of_check (by decide)

def before_publish : List Cmd := [.launch 0 [.init 0, .init 3, .init 1] [⟨0, 0, 2780160⟩] [], .launch 1 [.prod 0 0, .init 4, .init 2] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant1 before_publish = false := by decide

def free_before_consumer : List Cmd := [.launch 0 [.init 0, .init 3, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .free (.prod 0 0), .launch 1 [.prod 0 0, .init 4, .init 2] [⟨0, 0, 2780160⟩] [], .tick1]
example : checkLegalPlan device variant1 free_before_consumer = false := by decide

def free_while_pinned : List Cmd := [.launch 0 [.init 0, .init 3, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .launch 1 [.prod 0 0, .init 4, .init 2] [⟨0, 0, 2780160⟩] [], .free (.prod 0 0), .tick1]
example : checkLegalPlan device variant1 free_while_pinned = false := by decide

def discard_required_r : List Cmd := [.launch 0 [.init 0, .init 3, .init 1] [⟨0, 0, 2780160⟩] [], .tick1, .launch 1 [.prod 0 0, .init 4, .init 2] [⟨0, 0, 2780160⟩] [], .tick1, .free (.prod 0 0)]
example : checkLegalPlan device variant1 discard_required_r = false := by decide
