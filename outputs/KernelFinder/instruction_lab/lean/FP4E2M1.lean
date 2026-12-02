/- Formal verification of OCP MXFP4 E2M1 bitwise PRMT decoding and 8x4-bit packing
   used by the SM89 PTX register-in-place FP4 unpacker. -/

namespace FP4E2M1

/-- Exact 2 * magnitude table for OCP MXFP4 E2M1 (mag in 0..7):
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0  -- multiplied by 2 -> {0, 1, 2, 3, 4, 6, 8, 12}. -/
def e2m1TwoXMag : Fin 8 → Nat
  | ⟨0, _⟩ => 0
  | ⟨1, _⟩ => 1
  | ⟨2, _⟩ => 2
  | ⟨3, _⟩ => 3
  | ⟨4, _⟩ => 4
  | ⟨5, _⟩ => 6
  | ⟨6, _⟩ => 8
  | ⟨7, _⟩ => 12

/-- Exact PTX `prmt.b32 d, c0, c1, sel` low-byte semantics for sel in 0..7
    with upper selector nibbles = 0 (selecting byte 0 of c0, which is 0x00). -/
def prmtTwoX (c0 c1 : Nat) (mag : Fin 8) : Nat :=
  if mag.val < 4 then
    (c0 / (2 ^ (8 * mag.val))) % 256
  else
    (c1 / (2 ^ (8 * (mag.val - 4)))) % 256

def C0 : Nat := 0x03020100
def C1 : Nat := 0x0c080604

/-- Byte 0 of C0 is 0x00, so upper selector nibbles 0 zero-extend the upper 3 bytes. -/
theorem c0_byte0_zero : C0 % 256 = 0 := by decide

/-- Single-instruction `prmt.b32` with (C0, C1) matches the exact 2*E2M1 table for all 8 magnitudes. -/
theorem prmt_matches_e2m1_all_mags :
    ∀ m : Fin 8, prmtTwoX C0 C1 m = e2m1TwoXMag m := by
  decide

/-- Full signed 2*E2M1 value (sign bit = code / 8, magnitude = code % 8) over Int. -/
def decodeSignedTwoX (code : Fin 16) : Int :=
  let mag : Fin 8 := ⟨code.val % 8, Nat.mod_lt _ (by decide)⟩
  let v : Int := Int.ofNat (prmtTwoX C0 C1 mag)
  if code.val >= 8 then -v else v

/-- Encode a 4-bit nibble from (neg : Bool, mag : Fin 8). -/
def encodeCode (neg : Bool) (mag : Fin 8) : Fin 16 :=
  ⟨(if neg then 8 else 0) + mag.val, by cases neg <;> simp <;> omega⟩

/-- Exact sign-magnitude round-trip across all 16 E2M1 codes. -/
theorem decode_encode_sign_mag :
    ∀ (neg : Bool) (m : Fin 8),
      let c := encodeCode neg m
      (c.val >= 8) = neg ∧ (c.val % 8) = m.val := by
  decide

/-- Pack 8 4-bit nibbles into one 32-bit word and extract nibble i in Fin 8. -/
def pack8 (ns : Fin 8 → Fin 16) : Nat :=
  (ns ⟨0, by decide⟩).val
  + (ns ⟨1, by decide⟩).val * 16
  + (ns ⟨2, by decide⟩).val * 256
  + (ns ⟨3, by decide⟩).val * 4096
  + (ns ⟨4, by decide⟩).val * 65536
  + (ns ⟨5, by decide⟩).val * 1048576
  + (ns ⟨6, by decide⟩).val * 16777216
  + (ns ⟨7, by decide⟩).val * 268435456

def unpackNibble (word : Nat) (i : Fin 8) : Nat :=
  (word / (16 ^ i.val)) % 16

theorem pack8_fits_u32 (ns : Fin 8 → Fin 16) : pack8 ns < 2 ^ 32 := by
  unfold pack8
  have h0 := (ns ⟨0, by decide⟩).isLt
  have h1 := (ns ⟨1, by decide⟩).isLt
  have h2 := (ns ⟨2, by decide⟩).isLt
  have h3 := (ns ⟨3, by decide⟩).isLt
  have h4 := (ns ⟨4, by decide⟩).isLt
  have h5 := (ns ⟨5, by decide⟩).isLt
  have h6 := (ns ⟨6, by decide⟩).isLt
  have h7 := (ns ⟨7, by decide⟩).isLt
  omega

theorem unpack_pack8_exact (ns : Fin 8 → Fin 16) (i : Fin 8) :
    unpackNibble (pack8 ns) i = (ns i).val := by
  have h0 := (ns ⟨0, by decide⟩).isLt
  have h1 := (ns ⟨1, by decide⟩).isLt
  have h2 := (ns ⟨2, by decide⟩).isLt
  have h3 := (ns ⟨3, by decide⟩).isLt
  have h4 := (ns ⟨4, by decide⟩).isLt
  have h5 := (ns ⟨5, by decide⟩).isLt
  have h6 := (ns ⟨6, by decide⟩).isLt
  have h7 := (ns ⟨7, by decide⟩).isLt
  match i with
  | ⟨0, _⟩ => simp [unpackNibble, pack8]; omega
  | ⟨1, _⟩ => simp [unpackNibble, pack8]; omega
  | ⟨2, _⟩ => simp [unpackNibble, pack8]; omega
  | ⟨3, _⟩ => simp [unpackNibble, pack8]; omega
  | ⟨4, _⟩ => simp [unpackNibble, pack8]; omega
  | ⟨5, _⟩ => simp [unpackNibble, pack8]; omega
  | ⟨6, _⟩ => simp [unpackNibble, pack8]; omega
  | ⟨7, _⟩ => simp [unpackNibble, pack8]; omega

/-- Each group of 32 FP4 values occupies 4 uint32 words = 16 bytes, always 16-byte aligned for LDG.E.128. -/
theorem fp4_group32_aligned_16 (tok groupsPerTok g : Nat) :
    ((tok * groupsPerTok + g) * 16) % 16 = 0 := by
  exact Nat.mul_mod_left _ 16

end FP4E2M1
