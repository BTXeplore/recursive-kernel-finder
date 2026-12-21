import MarkerFrame
import HalfShuffle

namespace RKFLimit.Marker
open Average Average.Shuffle Concrete
variable {m k C r : Nat} {V : Type}

def sideA (q : Team m V) := List.ofFn fun i => (q i).1
def sideB (q : Team m V) := List.ofFn fun i => (q i).2

theorem ndFn (f : Fin m → V) (hf : Function.Injective f) : (List.ofFn f).Nodup := by
  apply List.pairwise_iff_getElem.mpr
  intro i j hi hj lt
  rw [List.getElem_ofFn, List.getElem_ofFn]
  intro eq
  have bad : i = j := congrArg Fin.val (hf eq)
  omega

theorem marks_distinct (vs : List V) (q : Team m V) (hq : q ∈ teams m vs) :
    (Shuffle.marks q).Nodup := by
  obtain ⟨f,hf,rfl⟩ := (teams_mem vs q).mp hq
  have inj := ((frames_mem vs f).mp hf).2
  apply List.nodup_append.mpr
  refine ⟨ndFn _ ?_, ndFn _ ?_, ?_⟩
  · intro i j e
    exact Fin.succ_inj.mp (Sum.inl.inj (inj e))
  · intro i j e
    exact Sum.inr.inj (inj e)
  · intro x hx y hy eq
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hx
    obtain ⟨j,rfl⟩ := List.mem_ofFn.mp hy
    cases inj eq

variable [DecidableEq V] (vs : List V)
variable (D : V → Small vs → Int)

def same (S : List V) (a b : V) :=
  D a (oneMark vs b S) % 2 = D b (oneMark vs a S) % 2

def edge (R : List V) (x a b : V) := same vs D (insertPoint vs R x) a b

noncomputable def hasEdge (q : Team m V) (S : List V) : Bool := by
  classical
  exact decide (∃ a ∈ sideA q, ∃ b ∈ sideB q, same vs D S a b)

theorem edge_iff (q : Team m V) (S : List V) : hasEdge vs D q S = true ↔
    ∃ a ∈ sideA q, ∃ b ∈ sideB q, same vs D S a b := by
  classical
  simp [hasEdge]

theorem no_cross (R : List V) :
    NoCross (outside vs R) (edge vs D R) (missFrame (m:=m) vs R (hasEdge vs D)) := by
  intro f _ miss y z g cross
  have no : hasEdge vs D (project f) (insertPoint vs R (extra f)) = false :=
    by simpa using (Bool.and_eq_true _ _ |>.mp miss).2
  have yes : hasEdge vs D (project f) (insertPoint vs R (extra f)) = true := by
    apply (edge_iff ..).mpr
    rcases cross with ⟨i,j,rfl,rfl⟩|⟨i,j,rfl,rfl⟩
    · exact ⟨_,List.mem_ofFn.mpr ⟨i,rfl⟩,_,List.mem_ofFn.mpr ⟨j,rfl⟩,g⟩
    · exact ⟨_,List.mem_ofFn.mpr ⟨i,rfl⟩,_,List.mem_ofFn.mpr ⟨j,rfl⟩,Eq.symm g⟩
  simp [yes] at no

private theorem parity (x y : Int) (e : decide (x%2=1) = decide (y%2=1)) :
    x%2=y%2 := by
  have h : x%2=1 ↔ y%2=1 := by
    grind
  omega

theorem triangle (hd : vs.Nodup) (R : List V) (hR : R ∈ sets false vs 8) :
    Triple (outside vs R) (edge vs D R) := by
  have sub := ((sets_mem ..).mp hR).1
  intro x hx y hy z hz _ _ _
  have hxy := insert_comm hd (List.mem_filter.mp hx).1 (List.mem_filter.mp hy).1 sub
  have hxz := insert_comm hd (List.mem_filter.mp hx).1 (List.mem_filter.mp hz).1 sub
  have hyz := insert_comm hd (List.mem_filter.mp hy).1 (List.mem_filter.mp hz).1 sub
  let bit := fun a b c =>
    decide (D a (asSmall vs (insertMark vs c (insertMark vs b R))) % 2 = 1)
  refine ⟨bit x y z,bit y x z,bit z x y,?_,?_,?_⟩
  · intro h
    exact parity _ _ h
  · intro h
    change D x (asSmall vs (insertMark vs z (insertMark vs y R))) % 2 =
      D z (asSmall vs (insertMark vs x (insertMark vs y R))) % 2
    rw [← hxy]
    exact parity _ _ h
  · intro h
    change D x (asSmall vs (insertMark vs y (insertMark vs z R))) % 2 =
      D y (asSmall vs (insertMark vs x (insertMark vs z R))) % 2
    rw [←hyz, ←hxz]
    exact parity _ _ h


abbrev Index (k : Nat) := List.finRange k

/-- The remaining geometric obligation. The trial table and its edge
test are defined here. There is no free choice of distribution or hit
function and no assumption about the rank of any tested matrix. -/
structure KernelBounds (hk : 11 ≤ k) (m C : Nat) (d : Lift (standard k) r) where
  D : Fin k → Small (Index k) → Int
  x : Team m (Fin k) → Nat
  y : Team m (Fin k) → Nat
  left : SideLoss k m C (r-Powers.base k) (teams m (Index k)) x
  right : SideLoss k m C (r-Powers.base k) (teams m (Index k)) y
  kernels : ∀ q ∈ teams m (Index k),
    ∀ (hu : (sideA q).Nodup) (hv : (sideB q).Nodup)
      (sep : ∀ a ∈ sideA q, ∀ b ∈ sideB q, a ≠ b),
    let g := finGeometry hk (sideA q) (sideB q) hu hv sep
    let hits := hitList (Index k) (Shuffle.marks q) (hasEdge (Index k) D q)
    g.LossBound (g.KernelX (err d.G D)) hits (x q) ∧
      g.LossBound (g.KernelY (err d.G D)) hits (y q)

variable {hk : 11 ≤ k} {d : Lift (standard k) r}

theorem KernelBounds.test (b : KernelBounds hk m C d)
    (q : Team m (Fin k)) (hq : q ∈ teams m (Index k)) :
    hitRows (Index k) (Shuffle.marks q) (hasEdge (Index k) b.D q) ≤
      2*(r-Powers.base k) + (b.x q + b.y q) := by
  obtain ⟨hu,hv,sep⟩ := List.nodup_append.mp (marks_distinct _ _ hq)
  obtain ⟨hx,hy⟩ := b.kernels q hq hu hv sep
  obtain ⟨f,h⟩ := sampling_frame_of_losses hk d b.D (sideA q) (sideB q) hu hv sep
    (hasEdge (Index k) b.D q) (fun i _ e => (edge_iff ..).mp e) hx hy
  have g := f.rank
  rw [standard_size] at g
  exact Nat.le_trans h (Nat.add_le_add_right g _)

theorem KernelBounds.finite (b : KernelBounds hk m C d) (hm : 2*m+9 ≤ k) :
    (m+1)*k*(k-m)*binom k 9 ≤ (18*m*(m+1)+7*k)*(k-m)*binom k 9 +
      (m+1)*k*(2*(k-m)+20*C*m*m)*(r-Powers.base k) := by
  have hd := List.nodup_finRange k
  have pos := teams_positive m (Index k) hd (by simp [Index]; omega)
  have h := shuffled_bound (m:=m) (C:=C) (s:=r-Powers.base k)
    (Index k) hd pos (hasEdge (Index k) b.D) (edge (Index k) b.D)
    (triangle _ _ hd) (fun R _ => no_cross _ _ R) b.x b.y
  have len : (Index k).length = k := by simp [Index]
  rw [len] at h
  exact h b.left b.right b.test

/-- From a legal integer algorithm plus the two one-sided kernel estimates
to the asymptotic half bound. The estimates have not been discharged here. -/
theorem half_of_kernel_bounds (C : Nat) (w : Nat → Nat)
    (l : ∀ k, List (IntegerTerm (Bits k)))
    (legal : ∀ k x y z, ((2:Int)^(32+w k)) ∣
      (integerTensor (l k) x y z - 2^(w k) * xorTarget x y z))
    (bounds : ∀ k m, ∀ hk : 11 ≤ k, 1 ≤ m → 2*m+9 ≤ k →
      ∀ z : Lift (standard k) (l k).length, Nonempty (KernelBounds hk m C z))
    (p : Nat) (hp : 0 < p) :
    ∃ N, ∀ k : Nat, N ≤ k →
      binom k 9 * p ≤ (2*p+1)*((l k).length-Powers.base k) := by
  apply half_limit C (fun k => (l k).length-Powers.base k) _ p hp
  intro k m hk hm hkm
  obtain ⟨z⟩ := from_integer (w k) (l k) (legal k)
  obtain ⟨b⟩ := bounds k m hk hm hkm z
  exact b.finite hkm

#print axioms no_cross
#print axioms triangle
#print axioms KernelBounds.test
#print axioms KernelBounds.finite
#print axioms half_of_kernel_bounds
end RKFLimit.Marker
