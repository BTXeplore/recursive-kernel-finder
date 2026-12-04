/- Generalized coordinate transformation, tail-guard safety, and 16-byte alignment
   for multi-warp 128-bit PTX vector I/O across arbitrary block sizes and widths (4 * vecCols). -/

namespace GeneralizedVectorLayout

def vecCol (block tid g k : Nat) : Nat :=
  4 * (g * block + tid) + k

def tidOf (block col : Nat) : Nat :=
  (col / 4) % block

def groupOf (block col : Nat) : Nat :=
  (col / 4) / block

def lane4Of (col : Nat) : Nat :=
  col % 4

theorem div4_vecCol (block tid g k : Nat) (hk : k < 4) :
    vecCol block tid g k / 4 = g * block + tid := by
  unfold vecCol
  omega

theorem lane4Of_vecCol (block tid g k : Nat) (hk : k < 4) :
    lane4Of (vecCol block tid g k) = k := by
  unfold lane4Of vecCol
  omega

theorem tidOf_vecCol (block tid g k : Nat) (htid : tid < block) (hk : k < 4) :
    tidOf block (vecCol block tid g k) = tid := by
  unfold tidOf
  rw [div4_vecCol block tid g k hk]
  rw [Nat.mul_comm g block, Nat.mul_add_mod, Nat.mod_eq_of_lt htid]

theorem groupOf_vecCol (block tid g k : Nat) (htid : tid < block) (hk : k < 4) :
    groupOf block (vecCol block tid g k) = g := by
  unfold groupOf
  rw [div4_vecCol block tid g k hk]
  have hpos : 0 < block := Nat.lt_of_le_of_lt (Nat.zero_le tid) htid
  rw [Nat.mul_comm g block, Nat.mul_add_div hpos, Nat.div_eq_of_lt htid, Nat.add_zero]

theorem vecCol_inverse (block col : Nat) :
    vecCol block (tidOf block col) (groupOf block col) (lane4Of col) = col := by
  unfold vecCol tidOf groupOf lane4Of
  have h1 : (col / 4) / block * block + (col / 4) % block = col / 4 := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod (col / 4) block
  rw [h1]
  omega

/-- Guarded tail predicate `g * block + tid < vecCols` guarantees every lane `k < 4` is in-bounds. -/
theorem vecCol_in_bounds (block tid g k vecCols : Nat)
    (hguard : g * block + tid < vecCols) (hk : k < 4) :
    vecCol block tid g k < 4 * vecCols := by
  unfold vecCol
  omega

/-- Every 128-bit vector load/store starts at a 16-byte aligned offset relative to an aligned row base. -/
theorem vecStart_byte_aligned_16 (row vecCols block tid g : Nat) :
    ((row * (4 * vecCols) + vecCol block tid g 0) * 4) % 16 = 0 := by
  unfold vecCol
  have h : (row * (4 * vecCols) + (4 * (g * block + tid) + 0)) * 4 =
      16 * (row * vecCols + (g * block + tid)) := by
    rw [Nat.add_zero, Nat.mul_left_comm row 4 vecCols, ← Nat.mul_add, Nat.mul_comm 4, Nat.mul_assoc]
    exact Nat.mul_comm _ 16
  rw [h, Nat.mul_mod_right]

/-- Concrete specialization checks for Gemma (3840 = 4 * 960, block 256) and DeepSeek (5120 = 4 * 1280, block 256). -/
example : 4 * 960 = 3840 := by decide
example : 4 * 1280 = 5120 := by decide
example : ∀ (tid : Fin 256) (g : Fin 4) (k : Fin 4),
    g.val * 256 + tid.val < 960 → vecCol 256 tid.val g.val k.val < 3840 := by
  intro tid g k hguard
  exact vecCol_in_bounds 256 tid.val g.val k.val 960 hguard k.isLt

end GeneralizedVectorLayout
