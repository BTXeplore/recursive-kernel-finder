/- The coordinate transformation used by the 128-bit PTX I/O path.
   These facts speak about indices and alignment relative to an aligned row base. -/

def vectorIndex (lane slot : Nat) : Nat :=
  128 * (slot / 4) + 4 * lane + slot % 4

def laneOf (column : Nat) : Nat := (column % 128) / 4

def slotOf (column : Nat) : Nat := 4 * (column / 128) + column % 4

theorem laneOf_vectorIndex (lane slot : Nat) (laneValid : lane < 32) :
    laneOf (vectorIndex lane slot) = lane := by
  unfold laneOf vectorIndex
  omega

theorem slotOf_vectorIndex (lane slot : Nat) (laneValid : lane < 32) :
    slotOf (vectorIndex lane slot) = slot := by
  unfold slotOf vectorIndex
  omega

theorem vectorIndex_inverse (column : Nat) :
    vectorIndex (laneOf column) (slotOf column) = column := by
  unfold vectorIndex laneOf slotOf
  omega

theorem vectorIndex_fits (lane slot groups : Nat)
    (laneValid : lane < 32) (slotValid : slot < 4 * groups) :
    vectorIndex lane slot < 128 * groups := by
  unfold vectorIndex
  omega

theorem vectorStart_aligned (lane group : Nat) :
    vectorIndex lane (4 * group) % 4 = 0 := by
  unfold vectorIndex
  omega
