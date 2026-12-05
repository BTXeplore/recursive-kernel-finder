/- Auto-generated Lean 4 certificate module from compressed static disassembly witnesses.
   Every theorem below is machine-checked against `HardwareWitness.lean` with zero `sorry`. -/
import HardwareWitness

namespace MeasuredWitnessCerts
open HardwareWitness

-- nvidia_sm89|stage_0_5|scalar_b128|cta128|b32 (src=kernels.sass.txt, sha=6a6225ee293642d5)
def w_0 : DisasmWitness := { regsPerThread := 168, ctaThreads := 128, fastBytes := 0, frameBytes := 0, spillOps := 0, staticLdg := 120, staticStg := 60, staticVec128 := 0, staticBar := 3, totalInsns := 850, errBound := 0 }
theorem w_0_legal : WitnessLegal nvidiaSM89 w_0 := (witnessLegalBool_iff nvidiaSM89 w_0).mp (by decide)

-- nvidia_sm89|stage_0_5|scalar_b256|cta256|b32 (src=kernels.sass.txt, sha=f315c5706e89cac9)
def w_1 : DisasmWitness := { regsPerThread := 94, ctaThreads := 256, fastBytes := 0, frameBytes := 0, spillOps := 0, staticLdg := 60, staticStg := 30, staticVec128 := 0, staticBar := 3, totalInsns := 460, errBound := 0 }
theorem w_1_legal : WitnessLegal nvidiaSM89 w_1 := (witnessLegalBool_iff nvidiaSM89 w_1).mp (by decide)

-- nvidia_sm89|stage_0_5|vec4_b128|cta128|b32 (src=kernels.sass.txt, sha=35053a66cebfdf1e)
def w_2 : DisasmWitness := { regsPerThread := 96, ctaThreads := 128, fastBytes := 0, frameBytes := 0, spillOps := 0, staticLdg := 32, staticStg := 16, staticVec128 := 48, staticBar := 3, totalInsns := 489, errBound := 0 }
theorem w_2_legal : WitnessLegal nvidiaSM89 w_2 := (witnessLegalBool_iff nvidiaSM89 w_2).mp (by decide)

-- nvidia_sm89|stage_0_5|vec4_b256|cta256|b32 (src=kernels.sass.txt, sha=acceb1d84cbde0b8)
def w_3 : DisasmWitness := { regsPerThread := 48, ctaThreads := 256, fastBytes := 0, frameBytes := 0, spillOps := 0, staticLdg := 16, staticStg := 8, staticVec128 := 24, staticBar := 3, totalInsns := 289, errBound := 0 }
theorem w_3_legal : WitnessLegal nvidiaSM89 w_3 := (witnessLegalBool_iff nvidiaSM89 w_3).mp (by decide)

-- nvidia_sm89|stage_0_5|vec4_fma_b128|cta128|b32 (src=kernels.sass.txt, sha=00ccfcf7e5fc35b3)
def w_4 : DisasmWitness := { regsPerThread := 88, ctaThreads := 128, fastBytes := 0, frameBytes := 0, spillOps := 0, staticLdg := 32, staticStg := 16, staticVec128 := 48, staticBar := 3, totalInsns := 427, errBound := 0 }
theorem w_4_legal : WitnessLegal nvidiaSM89 w_4 := (witnessLegalBool_iff nvidiaSM89 w_4).mp (by decide)

-- nvidia_sm89|stage_0_5|vec4_fma_b256|cta256|b32 (src=kernels.sass.txt, sha=0919011f6e431de8)
def w_5 : DisasmWitness := { regsPerThread := 48, ctaThreads := 256, fastBytes := 0, frameBytes := 0, spillOps := 0, staticLdg := 16, staticStg := 8, staticVec128 := 24, staticBar := 3, totalInsns := 259, errBound := 0 }
theorem w_5_legal : WitnessLegal nvidiaSM89 w_5 := (witnessLegalBool_iff nvidiaSM89 w_5).mp (by decide)

-- Reusable Pareto prune: nvidia_sm89|stage_0_5|vec4_b128|cta128|b32 dominates nvidia_sm89|stage_0_5|scalar_b128|cta128|b32
theorem pareto_prune_0 : Dominates w_2 w_0 := by unfold Dominates staticIO w_2 w_0; decide
theorem pareto_prune_0_seq (suf : DisasmWitness) : Dominates (composeSeq w_2 suf) (composeSeq w_0 suf) := dominates_composeSeq_right suf pareto_prune_0

-- Reusable Pareto prune: nvidia_sm89|stage_0_5|vec4_b256|cta256|b32 dominates nvidia_sm89|stage_0_5|scalar_b256|cta256|b32
theorem pareto_prune_1 : Dominates w_3 w_1 := by unfold Dominates staticIO w_3 w_1; decide
theorem pareto_prune_1_seq (suf : DisasmWitness) : Dominates (composeSeq w_3 suf) (composeSeq w_1 suf) := dominates_composeSeq_right suf pareto_prune_1

-- Reusable Pareto prune: nvidia_sm89|stage_0_5|vec4_fma_b128|cta128|b32 dominates nvidia_sm89|stage_0_5|vec4_b128|cta128|b32
theorem pareto_prune_2 : Dominates w_4 w_2 := by unfold Dominates staticIO w_4 w_2; decide
theorem pareto_prune_2_seq (suf : DisasmWitness) : Dominates (composeSeq w_4 suf) (composeSeq w_2 suf) := dominates_composeSeq_right suf pareto_prune_2

-- Reusable Pareto prune: nvidia_sm89|stage_0_5|vec4_fma_b256|cta256|b32 dominates nvidia_sm89|stage_0_5|vec4_b256|cta256|b32
theorem pareto_prune_3 : Dominates w_5 w_3 := by unfold Dominates staticIO w_5 w_3; decide
theorem pareto_prune_3_seq (suf : DisasmWitness) : Dominates (composeSeq w_5 suf) (composeSeq w_3 suf) := dominates_composeSeq_right suf pareto_prune_3

theorem w_4_loop2_legal : WitnessLegal nvidiaSM89 (loopRepeat 2 w_4) := loopRepeat_legal nvidiaSM89 w_4 2 w_4_legal
theorem w_4_loop4_legal : WitnessLegal nvidiaSM89 (loopRepeat 4 w_4) := loopRepeat_legal nvidiaSM89 w_4 4 w_4_legal
theorem w_4_loop8_legal : WitnessLegal nvidiaSM89 (loopRepeat 8 w_4) := loopRepeat_legal nvidiaSM89 w_4 8 w_4_legal

end MeasuredWitnessCerts
