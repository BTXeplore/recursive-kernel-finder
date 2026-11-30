import RecursiveFuser.ExecModel

open RecursiveFuser

set_option maxRecDepth 4096
set_option maxHeartbeats 3000000

-- Concrete schedules with one Cube and two Vector lanes.
-- Both readers pin the same physical slot. A tick is a model unit.
def hardware (capacity : Nat) : Hardware where
  cap := fun | .vec => 2 | _ => 1
  cap_pos := by intro e; cases e <;> decide
  numSpaces := 1
  memKind := fun _ => .contiguous capacity

def makeVariant (capacity : Nat) (actions : Array ActSpec)
    (outputs : List (Nat × Nat)) : Variant (hardware capacity) where
  numActs := actions.size
  acts := fun i => actions[i]
  initCopies := []
  requiredOutputs := outputs

def variant1 := makeVariant 13 #[
  { eng := .mat, dur := 2, dur_pos := by decide, ctrlPreds := [], inputs := [], outputs := [(0, 0, 1)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0)], outputs := [(1, 0, 1)], scratch := [] },
  { eng := .vec, dur := 2, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0)], outputs := [(2, 0, 1)], scratch := [] },
  { eng := .mat, dur := 2, dur_pos := by decide, ctrlPreds := [], inputs := [], outputs := [(3, 0, 1)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [3], inputs := [(3, 0)], outputs := [(4, 0, 1)], scratch := [] },
  { eng := .vec, dur := 2, dur_pos := by decide, ctrlPreds := [3], inputs := [(3, 0)], outputs := [(5, 0, 1)], scratch := [] },
  { eng := .mat, dur := 2, dur_pos := by decide, ctrlPreds := [], inputs := [], outputs := [(6, 0, 1)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [6], inputs := [(6, 0)], outputs := [(7, 0, 1)], scratch := [] },
  { eng := .vec, dur := 2, dur_pos := by decide, ctrlPreds := [6], inputs := [(6, 0)], outputs := [(8, 0, 1)], scratch := [] },
  { eng := .mat, dur := 2, dur_pos := by decide, ctrlPreds := [], inputs := [], outputs := [(9, 0, 1)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [9], inputs := [(9, 0)], outputs := [(10, 0, 1)], scratch := [] },
  { eng := .vec, dur := 2, dur_pos := by decide, ctrlPreds := [9], inputs := [(9, 0)], outputs := [(11, 0, 1)], scratch := [] },
  { eng := .mat, dur := 2, dur_pos := by decide, ctrlPreds := [], inputs := [], outputs := [(12, 0, 1)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [12], inputs := [(12, 0)], outputs := [(13, 0, 1)], scratch := [] },
  { eng := .vec, dur := 2, dur_pos := by decide, ctrlPreds := [12], inputs := [(12, 0)], outputs := [(14, 0, 1)], scratch := [] },
  { eng := .mat, dur := 2, dur_pos := by decide, ctrlPreds := [], inputs := [], outputs := [(15, 0, 1)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [15], inputs := [(15, 0)], outputs := [(16, 0, 1)], scratch := [] },
  { eng := .vec, dur := 2, dur_pos := by decide, ctrlPreds := [15], inputs := [(15, 0)], outputs := [(17, 0, 1)], scratch := [] }] [(1, 0), (2, 0), (4, 0), (5, 0), (7, 0), (8, 0), (10, 0), (11, 0), (13, 0), (14, 0), (16, 0), (17, 0)]
def trace1 : List Cmd := [.launch 0 [] [⟨0, 0, 1⟩] [], .tick1, .tick1, .launch 1 [.prod 0 0] [⟨0, 1, 1⟩] [], .launch 2 [.prod 0 0] [⟨0, 2, 1⟩] [], .tick1, .tick1, .free (.prod 0 0), .launch 3 [] [⟨0, 0, 1⟩] [], .tick1, .tick1, .launch 4 [.prod 3 0] [⟨0, 3, 1⟩] [], .launch 5 [.prod 3 0] [⟨0, 4, 1⟩] [], .tick1, .tick1, .free (.prod 3 0), .launch 6 [] [⟨0, 0, 1⟩] [], .tick1, .tick1, .launch 7 [.prod 6 0] [⟨0, 5, 1⟩] [], .launch 8 [.prod 6 0] [⟨0, 6, 1⟩] [], .tick1, .tick1, .free (.prod 6 0), .launch 9 [] [⟨0, 0, 1⟩] [], .tick1, .tick1, .launch 10 [.prod 9 0] [⟨0, 7, 1⟩] [], .launch 11 [.prod 9 0] [⟨0, 8, 1⟩] [], .tick1, .tick1, .free (.prod 9 0), .launch 12 [] [⟨0, 0, 1⟩] [], .tick1, .tick1, .launch 13 [.prod 12 0] [⟨0, 9, 1⟩] [], .launch 14 [.prod 12 0] [⟨0, 10, 1⟩] [], .tick1, .tick1, .free (.prod 12 0), .launch 15 [] [⟨0, 0, 1⟩] [], .tick1, .tick1, .launch 16 [.prod 15 0] [⟨0, 11, 1⟩] [], .launch 17 [.prod 15 0] [⟨0, 12, 1⟩] [], .tick1, .tick1, .free (.prod 15 0)]
example : checkLegalPlan (hardware 13) variant1 trace1 = true := by decide
example : deltaTime trace1 = 24 := by decide

def variant2 := makeVariant 14 #[
  { eng := .mat, dur := 2, dur_pos := by decide, ctrlPreds := [], inputs := [], outputs := [(0, 0, 1)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0)], outputs := [(1, 0, 1)], scratch := [] },
  { eng := .vec, dur := 2, dur_pos := by decide, ctrlPreds := [0], inputs := [(0, 0)], outputs := [(2, 0, 1)], scratch := [] },
  { eng := .mat, dur := 2, dur_pos := by decide, ctrlPreds := [], inputs := [], outputs := [(3, 0, 1)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [3], inputs := [(3, 0)], outputs := [(4, 0, 1)], scratch := [] },
  { eng := .vec, dur := 2, dur_pos := by decide, ctrlPreds := [3], inputs := [(3, 0)], outputs := [(5, 0, 1)], scratch := [] },
  { eng := .mat, dur := 2, dur_pos := by decide, ctrlPreds := [], inputs := [], outputs := [(6, 0, 1)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [6], inputs := [(6, 0)], outputs := [(7, 0, 1)], scratch := [] },
  { eng := .vec, dur := 2, dur_pos := by decide, ctrlPreds := [6], inputs := [(6, 0)], outputs := [(8, 0, 1)], scratch := [] },
  { eng := .mat, dur := 2, dur_pos := by decide, ctrlPreds := [], inputs := [], outputs := [(9, 0, 1)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [9], inputs := [(9, 0)], outputs := [(10, 0, 1)], scratch := [] },
  { eng := .vec, dur := 2, dur_pos := by decide, ctrlPreds := [9], inputs := [(9, 0)], outputs := [(11, 0, 1)], scratch := [] },
  { eng := .mat, dur := 2, dur_pos := by decide, ctrlPreds := [], inputs := [], outputs := [(12, 0, 1)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [12], inputs := [(12, 0)], outputs := [(13, 0, 1)], scratch := [] },
  { eng := .vec, dur := 2, dur_pos := by decide, ctrlPreds := [12], inputs := [(12, 0)], outputs := [(14, 0, 1)], scratch := [] },
  { eng := .mat, dur := 2, dur_pos := by decide, ctrlPreds := [], inputs := [], outputs := [(15, 0, 1)], scratch := [] },
  { eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [15], inputs := [(15, 0)], outputs := [(16, 0, 1)], scratch := [] },
  { eng := .vec, dur := 2, dur_pos := by decide, ctrlPreds := [15], inputs := [(15, 0)], outputs := [(17, 0, 1)], scratch := [] }] [(1, 0), (2, 0), (4, 0), (5, 0), (7, 0), (8, 0), (10, 0), (11, 0), (13, 0), (14, 0), (16, 0), (17, 0)]
def trace2 : List Cmd := [.launch 0 [] [⟨0, 0, 1⟩] [], .tick1, .tick1, .launch 3 [] [⟨0, 1, 1⟩] [], .launch 1 [.prod 0 0] [⟨0, 2, 1⟩] [], .launch 2 [.prod 0 0] [⟨0, 3, 1⟩] [], .tick1, .tick1, .free (.prod 0 0), .launch 6 [] [⟨0, 0, 1⟩] [], .launch 4 [.prod 3 0] [⟨0, 4, 1⟩] [], .launch 5 [.prod 3 0] [⟨0, 5, 1⟩] [], .tick1, .tick1, .free (.prod 3 0), .launch 9 [] [⟨0, 1, 1⟩] [], .launch 7 [.prod 6 0] [⟨0, 6, 1⟩] [], .launch 8 [.prod 6 0] [⟨0, 7, 1⟩] [], .tick1, .tick1, .free (.prod 6 0), .launch 12 [] [⟨0, 0, 1⟩] [], .launch 10 [.prod 9 0] [⟨0, 8, 1⟩] [], .launch 11 [.prod 9 0] [⟨0, 9, 1⟩] [], .tick1, .tick1, .free (.prod 9 0), .launch 15 [] [⟨0, 1, 1⟩] [], .launch 13 [.prod 12 0] [⟨0, 10, 1⟩] [], .launch 14 [.prod 12 0] [⟨0, 11, 1⟩] [], .tick1, .tick1, .free (.prod 12 0), .launch 16 [.prod 15 0] [⟨0, 12, 1⟩] [], .launch 17 [.prod 15 0] [⟨0, 13, 1⟩] [], .tick1, .tick1, .free (.prod 15 0)]
example : checkLegalPlan (hardware 14) variant2 trace2 = true := by decide
example : deltaTime trace2 = 14 := by decide

-- After AIV 0 finishes, the other AIV still pins the copy.
def release_after_only_aiv0 : List Cmd :=
  [.launch 0 [] [⟨0, 0, 1⟩] [], .tick1, .tick1,
   .launch 1 [.prod 0 0] [⟨0, 1, 1⟩] [], .launch 2 [.prod 0 0] [⟨0, 2, 1⟩] [],
   .tick1, .free (.prod 0 0)]
example : exec (hardware 13) variant1 (initState variant1)
    release_after_only_aiv0 = none := by decide

-- Publishing a new tile to the same physical slot is illegal until reuse.
def overwrite_live_slot : List Cmd :=
  [.launch 0 [] [⟨0, 0, 1⟩] [], .tick1, .tick1, .launch 3 [] [⟨0, 0, 1⟩] []]
example : exec (hardware 13) variant1 (initState variant1)
    overwrite_live_slot = none := by decide
