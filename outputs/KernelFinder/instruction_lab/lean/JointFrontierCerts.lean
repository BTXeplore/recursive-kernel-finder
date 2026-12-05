/- Auto-generated Lean 4 certificate for Joint Quantization + Fusion Co-Search.
   Machine-checked against `PrecisionLattice.lean` with zero `sorry`. -/
import PrecisionLattice

namespace JointFrontierCerts
open PrecisionLattice

-- Frontier #0: stage_0_5:fp4_e2m1 (kernels=1)
def f_0 : JointScore := { hwCost := 13910400, err := 7392 }
theorem f_0_s0_fits_onchip : 19200 ≤ 49152 := by decide

-- Frontier #1: stage_0_5:fp8_e4m3 (kernels=1)
def f_1 : JointScore := { hwCost := 16692480, err := 924 }
theorem f_1_s0_fits_onchip : 38400 ≤ 49152 := by decide

-- Frontier #2: stage_0_3:fp8_e4m3/stage_3_5:bf16 (kernels=2)
def f_2 : JointScore := { hwCost := 25044032, err := 804 }
theorem f_2_s0_fits_onchip : 30720 ≤ 49152 := by decide
theorem f_2_s1_fits_onchip : 46080 ≤ 49152 := by decide

-- Frontier #3: stage_0_2:bf16/stage_2_5:fp8_e4m3 (kernels=2)
def f_3 : JointScore := { hwCost := 29214272, err := 694 }
theorem f_3_s0_fits_onchip : 46080 ≤ 49152 := by decide
theorem f_3_s1_fits_onchip : 30720 ≤ 49152 := by decide

-- Frontier #4: stage_0_2:fp8_e4m3/stage_2_3:bf16/stage_3_5:fp8_e4m3 (kernels=3)
def f_4 : JointScore := { hwCost := 35474944, err := 504 }
theorem f_4_s0_fits_onchip : 23040 ≤ 49152 := by decide
theorem f_4_s1_fits_onchip : 46080 ≤ 49152 := by decide
theorem f_4_s2_fits_onchip : 23040 ≤ 49152 := by decide

-- Frontier #5: stage_0_2:bf16/stage_2_3:bf16/stage_3_5:fp8_e4m3 (kernels=3)
def f_5 : JointScore := { hwCost := 39648064, err := 274 }
theorem f_5_s0_fits_onchip : 46080 ≤ 49152 := by decide
theorem f_5_s1_fits_onchip : 46080 ≤ 49152 := by decide
theorem f_5_s2_fits_onchip : 23040 ≤ 49152 := by decide

-- Frontier #6: stage_0_2:bf16/stage_2_3:bf16/stage_3_5:bf16 (kernels=3)
def f_6 : JointScore := { hwCost := 43821184, err := 154 }
theorem f_6_s0_fits_onchip : 46080 ≤ 49152 := by decide
theorem f_6_s1_fits_onchip : 46080 ≤ 49152 := by decide
theorem f_6_s2_fits_onchip : 46080 ≤ 49152 := by decide

theorem frontier_tradeoff_0 : f_0.hwCost ≤ f_1.hwCost ∧ f_1.err < f_0.err := by decide
theorem frontier_tradeoff_1 : f_1.hwCost ≤ f_2.hwCost ∧ f_2.err < f_1.err := by decide
theorem frontier_tradeoff_2 : f_2.hwCost ≤ f_3.hwCost ∧ f_3.err < f_2.err := by decide
theorem frontier_tradeoff_3 : f_3.hwCost ≤ f_4.hwCost ∧ f_4.err < f_3.err := by decide
theorem frontier_tradeoff_4 : f_4.hwCost ≤ f_5.hwCost ∧ f_5.err < f_4.err := by decide
theorem frontier_tradeoff_5 : f_5.hwCost ≤ f_6.hwCost ∧ f_6.err < f_5.err := by decide

def dom_0 : JointScore := { hwCost := 3478096, err := 0 }
def bad_0 : JointScore := { hwCost := 4173136, err := 0 }
theorem pruned_0_sound : ParetoDom dom_0 bad_0 := (paretoDomBool_iff dom_0 bad_0).mp (by decide)
theorem pruned_0_suffix (suf : JointScore) : ParetoDom (dom_0.add suf) (bad_0.add suf) := paretoDom_add_right suf pruned_0_sound
theorem pruned_0_lagrangian (lam : Nat) : lagrangian lam dom_0 ≤ lagrangian lam bad_0 := lagrangian_respects_paretoDom lam pruned_0_sound

def dom_1 : JointScore := { hwCost := 3478096, err := 0 }
def bad_1 : JointScore := { hwCost := 6258256, err := 0 }
theorem pruned_1_sound : ParetoDom dom_1 bad_1 := (paretoDomBool_iff dom_1 bad_1).mp (by decide)
theorem pruned_1_suffix (suf : JointScore) : ParetoDom (dom_1.add suf) (bad_1.add suf) := paretoDom_add_right suf pruned_1_sound
theorem pruned_1_lagrangian (lam : Nat) : lagrangian lam dom_1 ≤ lagrangian lam bad_1 := lagrangian_respects_paretoDom lam pruned_1_sound

def dom_2 : JointScore := { hwCost := 3478096, err := 0 }
def bad_2 : JointScore := { hwCost := 11123536, err := 0 }
theorem pruned_2_sound : ParetoDom dom_2 bad_2 := (paretoDomBool_iff dom_2 bad_2).mp (by decide)
theorem pruned_2_suffix (suf : JointScore) : ParetoDom (dom_2.add suf) (bad_2.add suf) := paretoDom_add_right suf pruned_2_sound
theorem pruned_2_lagrangian (lam : Nat) : lagrangian lam dom_2 ≤ lagrangian lam bad_2 := lagrangian_respects_paretoDom lam pruned_2_sound

def dom_3 : JointScore := { hwCost := 16005664, err := 780 }
def bad_3 : JointScore := { hwCost := 17388992, err := 6240 }
theorem pruned_3_sound : ParetoDom dom_3 bad_3 := (paretoDomBool_iff dom_3 bad_3).mp (by decide)
theorem pruned_3_suffix (suf : JointScore) : ParetoDom (dom_3.add suf) (bad_3.add suf) := paretoDom_add_right suf pruned_3_sound
theorem pruned_3_lagrangian (lam : Nat) : lagrangian lam dom_3 ≤ lagrangian lam bad_3 := lagrangian_respects_paretoDom lam pruned_3_sound

def dom_4 : JointScore := { hwCost := 16005664, err := 780 }
def bad_4 : JointScore := { hwCost := 18780032, err := 4308 }
theorem pruned_4_sound : ParetoDom dom_4 bad_4 := (paretoDomBool_iff dom_4 bad_4).mp (by decide)
theorem pruned_4_suffix (suf : JointScore) : ParetoDom (dom_4.add suf) (bad_4.add suf) := paretoDom_add_right suf pruned_4_sound
theorem pruned_4_lagrangian (lam : Nat) : lagrangian lam dom_4 ≤ lagrangian lam bad_4 := lagrangian_respects_paretoDom lam pruned_4_sound

def dom_5 : JointScore := { hwCost := 16005664, err := 780 }
def bad_5 : JointScore := { hwCost := 19474112, err := 2712 }
theorem pruned_5_sound : ParetoDom dom_5 bad_5 := (paretoDomBool_iff dom_5 bad_5).mp (by decide)
theorem pruned_5_suffix (suf : JointScore) : ParetoDom (dom_5.add suf) (bad_5.add suf) := paretoDom_add_right suf pruned_5_sound
theorem pruned_5_lagrangian (lam : Nat) : lagrangian lam dom_5 ≤ lagrangian lam bad_5 := lagrangian_respects_paretoDom lam pruned_5_sound

end JointFrontierCerts
