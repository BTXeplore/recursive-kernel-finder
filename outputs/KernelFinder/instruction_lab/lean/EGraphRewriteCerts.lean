/- Auto-generated Lean 4 equivalence certificates from untrusted E-Graph saturation.
   Zero TCB: Lean replays every rewrite trace inside the kernel via `verifyTrace_sound`. -/
import AlgebraicRewrite

namespace EGraphRewriteCerts
open AlgebraicRewrite

-- g42_dual_scale_hoist: cost 2200 -> 1053 (-52.14%)
def g42_dual_scale_hoist_before : Expr := (.add (.rsum 20480 (.mul (.mul (.var 0) (.inv 0)) (.var 1))) (.rsum 20480 (.mul (.mul (.var 0) (.inv 0)) (.var 2))))
def g42_dual_scale_hoist_after  : Expr := (.mul (.inv 0) (.rsum 20480 (.mul (.var 0) (.add (.var 1) (.var 2)))))
def g42_dual_scale_hoist_trace  : List RewriteStep := [
  ⟨[], .fuseSumAdd⟩,
  ⟨[.body], .factorL⟩,
  ⟨[.body, .left], .mulComm⟩,
  ⟨[.body], .mulAssocR⟩,
  ⟨[], .hoistScaleOut⟩
]
theorem g42_dual_scale_hoist_equiv : ∀ vEnv iEnv k, eval vEnv iEnv g42_dual_scale_hoist_before k = eval vEnv iEnv g42_dual_scale_hoist_after k :=
  verifyTrace_sound g42_dual_scale_hoist_before g42_dual_scale_hoist_after g42_dual_scale_hoist_trace (by decide)

-- quant_double_scale_hoist: cost 1165 -> 1041 (-10.64%)
def quant_double_scale_hoist_before : Expr := (.rsum 3840 (.mul (.mul (.var 0) (.inv 0)) (.mul (.inv 1) (.var 1))))
def quant_double_scale_hoist_after  : Expr := (.mul (.mul (.inv 0) (.inv 1)) (.rsum 3840 (.mul (.var 1) (.var 0))))
def quant_double_scale_hoist_trace  : List RewriteStep := [
  ⟨[.body], .mulAssocR⟩,
  ⟨[.body], .mulComm⟩,
  ⟨[.body, .left], .mulAssocL⟩,
  ⟨[.body], .mulAssocR⟩,
  ⟨[], .hoistScaleOut⟩
]
theorem quant_double_scale_hoist_equiv : ∀ vEnv iEnv k, eval vEnv iEnv quant_double_scale_hoist_before k = eval vEnv iEnv quant_double_scale_hoist_after k :=
  verifyTrace_sound quant_double_scale_hoist_before quant_double_scale_hoist_after quant_double_scale_hoist_trace (by decide)

-- shared_input_contraction_fuse: cost 2068 -> 1049 (-49.27%)
def shared_input_contraction_fuse_before : Expr := (.add (.rsum 3840 (.mul (.var 0) (.var 1))) (.rsum 3840 (.mul (.var 0) (.var 2))))
def shared_input_contraction_fuse_after  : Expr := (.rsum 3840 (.mul (.var 0) (.add (.var 1) (.var 2))))
def shared_input_contraction_fuse_trace  : List RewriteStep := [
  ⟨[], .fuseSumAdd⟩,
  ⟨[.body], .factorL⟩
]
theorem shared_input_contraction_fuse_equiv : ∀ vEnv iEnv k, eval vEnv iEnv shared_input_contraction_fuse_before k = eval vEnv iEnv shared_input_contraction_fuse_after k :=
  verifyTrace_sound shared_input_contraction_fuse_before shared_input_contraction_fuse_after shared_input_contraction_fuse_trace (by decide)

end EGraphRewriteCerts
