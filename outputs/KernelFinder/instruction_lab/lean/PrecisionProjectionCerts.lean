import PrecisionProjection
import AtlasPipelineCerts

open ContractionPipeline PrecisionLattice PipelineBounds

theorem atlas_precision_grid_ok : ∀ g ∈ AtlasPipelineCerts.layer, StripRealizable g := by
  intro g hg
  simp only [AtlasPipelineCerts.layer, List.mem_cons, List.not_mem_nil, or_false] at hg
  rcases hg with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals constructor
  all_goals first | exact ⟨64, by decide, by decide⟩ | decide

theorem atlas_precision_projection (d : Device) (bytes error : Nat) :
    (∃ s, Attains (Offers d) AtlasPipelineCerts.layer s ∧ s.hwCost ≤ bytes ∧ s.err ≤ error) ↔
    ∃ s, Attains Listed (AtlasPipelineCerts.layer.map (Grid.options d)) s ∧
      s.hwCost ≤ bytes ∧ s.err ≤ error :=
  precision_projection_iff atlas_precision_grid_ok bytes error

private def toyDevice : Device := ⟨128,[.fp32,.bf16,.fp8_e4m3],1⟩
private def toyGrid : Grid := ⟨1,1,1,32,1,2,[1],[1],[1],[1]⟩
private def separate : List PrecisionStage :=
  [⟨toyGrid,[.fp32],[.fp8_e4m3]⟩, ⟨toyGrid,[.bf16],[.fp32]⟩]

example : separate.map (PrecisionStage.options toyDevice) = [[⟨9,24⟩],[⟨10,2⟩]] := by decide

theorem fixed_masks (bytes error : Nat) :
    (∃ s, Attains (PrecisionStage.offers toyDevice) separate s ∧ s.hwCost ≤ bytes ∧ s.err ≤ error) ↔
    19 ≤ bytes ∧ 26 ≤ error := by
  have hg : StripRealizable toyGrid :=
    ⟨by decide, by decide, ⟨1, by decide, by decide⟩, by decide⟩
  have valid : ∀ p ∈ separate, StripRealizable p.grid := by
    intro p hp
    simp only [separate, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl <;> exact hg
  rw [restricted_precision_projection_iff valid,
    show separate.map (PrecisionStage.options toyDevice) = [[⟨9,24⟩],[⟨10,2⟩]] by decide]
  constructor
  · rintro ⟨_, h, hc, he⟩
    cases h with
    | cons ha ht =>
      obtain rfl := List.mem_singleton.mp ha
      cases ht with
      | cons hb hz =>
        obtain rfl := List.mem_singleton.mp hb
        cases hz
        exact ⟨hc,he⟩
  · rintro ⟨hc, he⟩
    exact ⟨_, .cons (List.mem_singleton_self _) (.cons (List.mem_singleton_self _) .nil), hc, he⟩

#print axioms ContractionPipeline.precision_pair_minimum
#print axioms ContractionPipeline.precision_projection_iff
#print axioms atlas_precision_projection
#print axioms ContractionPipeline.restricted_precision_projection_iff
#print axioms fixed_masks
