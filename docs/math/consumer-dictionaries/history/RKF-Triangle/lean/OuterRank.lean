import Std

/-!
Outer-product rank bounds over the rationals. No linear algebra library needed.
An elimination step removes a product even when the dimensions are not fixed.
-/
namespace RKFLimit
variable {α β γ : Type} {m n : Nat}
abbrev Mat (α β : Type) := α → β → Rat

inductive Cost {α β : Type} : Nat → Mat α β → Prop
  | nil : Cost 0 (fun _ _ => 0)
  | more {n : Nat} {T : Mat α β} (u : α → Rat) (v : β → Rat) (h : Cost n T) :
      Cost (n+1) (fun a b => u a * v b + T a b)

@[local simp] theorem r0 : (0:Rat) - 0 = 0 := by grind
theorem Cost.eqOf {T S : Mat α β} (ht : Cost m T) (h : S = T) : Cost m S := h.symm ▸ ht

theorem Cost.zero (n : Nat) : @Cost α β n (fun _ _ => 0) := by
  induction n with
  | zero => exact .nil
  | succ n ih => simpa [Rat.zero_add] using Cost.more (fun _ => 0) (fun _ => 0) ih

theorem Cost.add {T S : Mat α β} (ht : Cost m T) (hs : Cost n S) :
    Cost (m+n) (fun i j => T i j + S i j) := by
  induction ht with
  | nil => simpa [Rat.zero_add] using hs
  | @more k T u v h ih =>
    rw [Nat.succ_add]
    apply Cost.eqOf (Cost.more u v ih)
    funext i j
    grind

theorem Cost.mulRows {T : Mat α β} (ht : Cost m T) (f : γ → α → Rat)
    (ix : List α) :
    Cost m (fun i j => (ix.map fun a => f i a * T a j).sum) := by
  induction ht with
  | nil =>
    have z : (fun (i : γ) (j : β) => (ix.map fun a => f i a * (0:Rat)).sum) = (fun _ _ => 0) := by
      funext i j
      induction ix <;> simp_all [Rat.zero_add]
    rw [z]
    exact .nil
  | @more k T u v h ih =>
    apply Cost.eqOf (Cost.more (fun i => (ix.map fun a => f i a * u a).sum) v ih)
    funext i j
    clear ih
    induction ix with
    | nil => simp [Rat.zero_add]
    | cons _ _ hi => simp only [List.map_cons,List.sum_cons]; grind

theorem Cost.cols {T : Mat α β} (ht : Cost m T) (b : β) (v : β → Rat) :
    Cost m (fun i j => T i j - T i b * v j) := by
  induction ht with
  | nil => simpa [Rat.zero_add] using (@Cost.nil α β)
  | @more k T u w h ih =>
    apply Cost.eqOf (Cost.more u (fun j => w j - w b*v j) ih)
    funext i j
    grind

theorem Cost.rows {T : Mat α β} (ht : Cost m T) (a : α) (u : α → Rat) :
    Cost m (fun i j => T i j - u i * T a j) := by
  induction ht with
  | nil => simpa [Rat.zero_add] using (@Cost.nil α β)
  | @more k T w v h ih =>
    apply Cost.eqOf (Cost.more (fun i => w i - u i*w a) v ih)
    funext i j
    grind

theorem Cost.select {T : Mat α β} (ht : Cost m T) (f : γ → α) (g : γ → β)
    (u v : γ → Rat) : Cost m (fun i j => u i * T (f i) (g j) * v j) := by
  induction ht with
  | nil => simpa [Rat.zero_add] using (@Cost.nil γ γ)
  | @more k T a b h ih =>
    apply Cost.eqOf (Cost.more (fun i => u i * a (f i)) (fun j => b (g j) * v j) ih)
    funext i j
    grind

theorem Cost.pick {T : Mat α β} (ht : Cost m T) (a : α) (b : β) (nz : T a b ≠ 0) :
    ∃ (n : Nat) (u : α → Rat) (v : β → Rat) (S : Mat α β),
      m = n+1 ∧ Cost n S ∧ v b ≠ 0 ∧ T = fun i j => u i * v j + S i j := by
  induction ht with
  | nil => exact False.elim (nz rfl)
  | @more k T u v h ih =>
    by_cases hv : v b = 0
    · have ht : T a b ≠ 0 := by simpa [hv, Rat.zero_add] using nz
      obtain ⟨n,x,y,S,hk,hS,hy,he⟩ := ih ht
      refine ⟨n+1,x,y,_,by omega,Cost.more u v hS,hy,?_⟩
      rw [he]
      funext i j
      grind
    · exact ⟨k,u,v,T,rfl,h,hv,rfl⟩

def schur (T : Mat α β) (a : α) (b : β) : Mat α β :=
  fun i j => T i j - T i b / T a b * T a j

theorem Cost.pivot {T : Mat α β} (ht : Cost m T) (a : α) (b : β) (nz : T a b ≠ 0) :
    ∃ n, m = n+1 ∧ Cost n (schur T a b) := by
  obtain ⟨n,u,v,S,hn,hS,hv,he⟩ := ht.pick a b nz
  let w := fun j => v j / v b
  have hsub : Cost n (fun i j => T i j - T i b * w j) := by
    rw [he]
    apply Cost.eqOf (hS.cols b w)
    funext i j
    have eq : w j * v b = v j := Rat.div_mul_cancel hv
    grind
  refine ⟨n, hn, ?_⟩
  apply Cost.eqOf (hsub.rows a (fun i => T i b / T a b))
  funext i j
  have eq : T i b / T a b * T a b = T i b := Rat.div_mul_cancel nz
  unfold schur
  grind

end RKFLimit
