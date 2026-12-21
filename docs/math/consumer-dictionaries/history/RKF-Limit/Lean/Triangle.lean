import JoinBlocks

open LocalBlocks
namespace RKFLimit
variable {α β V : Type} [DecidableEq V] [DecidableEq β]

def line (l : List (V × V)) (f : V × V → Rat) := (l.map f).sum

omit [DecidableEq V] in
theorem line_split (l : List (V × V)) (f g : V × V → Rat) :
    line l (fun e => f e + g e) = line l f + line l g := by
  unfold line
  induction l <;> simp only [List.map_nil,List.sum_nil,List.map_cons,List.sum_cons] <;> grind

def pick (e : V × V) (f : V × V → Rat) : V × V → Rat :=
  fun a => if a = e then f a else 0

theorem picked {l : List (V × V)} (hd : l.Nodup) (e : V × V) (f : V × V → Rat) :
    line l (pick e f) = if e ∈ l then f e else 0 := by
  unfold line
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨ha,hl⟩ := List.nodup_cons.mp hd
    simp only [List.map_cons,List.sum_cons,ih hl,List.mem_cons]
    unfold pick
    split <;> split <;> split <;> grind

structure Triangle (V : Type) where
  a : V
  b : V
  c : V

def marks (t : Triangle V) (e : V × V) : Rat :=
  (if e = (t.a,t.b) then 1 else 0) +
  (if e = (t.a,t.c) then 1 else 0) +
  (if e = (t.b,t.c) then 1 else 0)

def gather (edges : List (V × V)) (p : β → Triangle V)
    (M : V × V → Mat β β) : Mat β β :=
  fun i j => line edges (fun e => marks (p i) e * M e i j)

omit [DecidableEq β] in
theorem gather_eq (edges : List (V × V)) (hd : edges.Nodup) (p : β → Triangle V)
    (M : V × V → Mat β β) (i j : β)
    (ab : ((p i).a,(p i).b) ∈ edges) (ac : ((p i).a,(p i).c) ∈ edges)
    (bc : ((p i).b,(p i).c) ∈ edges) :
    gather edges p M i j =
    M ((p i).a,(p i).b) i j + M ((p i).a,(p i).c) i j + M ((p i).b,(p i).c) i j := by
  let f := fun e => M e i j
  have h : (fun e => marks (p i) e * M e i j) =
      fun e => (pick ((p i).a,(p i).b) f e + pick ((p i).a,(p i).c) f e)
      + pick ((p i).b,(p i).c) f e := by
    funext e
    unfold marks pick f
    split <;> split <;> split <;> grind
  unfold gather
  rw [h, line_split, line_split, picked hd, picked hd, picked hd]
  simp [ab,ac,bc,f]

omit [DecidableEq β] in
theorem gather_cost {m : Nat} (edges : List (V × V)) (p : β → Triangle V)
    (M : V × V → Mat β β) (hm : ∀ e ∈ edges, Cost m (M e)) :
    Cost (edges.length*m) (gather edges p M) := by
  induction edges with
  | nil =>
    rw [List.length_nil,Nat.zero_mul]
    exact .nil
  | cons e l ih =>
    have ht := ih (by intro d h; exact hm d (by simp [h]))
    have he := (hm e (by simp)).select id id (fun i => marks (p i) e) (fun _ => 1)
    rw [List.length_cons,Nat.succ_mul, Nat.add_comm]
    apply Cost.eqOf (he.add ht)
    funext i j
    simp [gather,line]

def Supported (edges : List (V × V)) (inc : β → V → Prop)
    (i : β) (p : Triangle V) :=
  inc i p.a ∧ inc i p.b ∧ inc i p.c ∧
  (p.a,p.b) ∈ edges ∧ (p.a,p.c) ∈ edges ∧ (p.b,p.c) ∈ edges

def tag (i j : β) := if i = j then (1:Int) else 0

theorem triangle_bound {s : Nat} (rows : List β) (hr : rows.Nodup)
    (edges : List (V × V)) (hd : edges.Nodup) (inc : β → V → Prop)
    (cover : ∀ i ∈ rows, ∃ t : Triangle V, Supported edges inc i t)
    (E : V → β → β → Int)
    (f : V × V → Frame α β)
    (hc : ∀ e ∈ edges, Cost (2*s) (f e).comm)
    (patch : ∀ e ∈ edges, ∀ i j, inc i e.1 → inc i e.2 →
      Nonempty ((f e).Cell i j (tag i j + E e.1 i j + E e.2 i j))) :
    rows.length ≤ edges.length * (4*s) := by
  classical
  cases rows with
  | nil => simp
  | cons i0 l =>
    let rows := i0 :: l
    let p := fun i => if h : i ∈ rows then Classical.choose (cover i h)
      else Classical.choose (cover i0 (by simp))
    have hp (i : β) (hi : i ∈ rows) : Supported edges inc i (p i) := by
      unfold p
      rw [dite_eq_left hi]
      exact Classical.choose_spec (cover i hi)
    let M := fun e => (f e).entry
    have h := gather_cost edges p M (fun e he => (f e).bound (hc e he))
    apply parityRank rows hr h
    intro i hi j _
    obtain ⟨a,b,c,ab,ac,bc⟩ := hp i hi
    rw [gather_eq edges hd p M i j ab ac bc]
    have aux (e : V × V) (he : e ∈ edges) (u : inc i e.1) (v : inc i e.2) :
        Residue (M e i j) (tag i j + E e.1 i j + E e.2 i j) :=
      (f e).reduce (Classical.choice (patch e he i j u v))
    have r := ((aux _ ab a b).add (aux _ ac a c)).add (aux _ bc b c)
    change Residue _ (tag i j)
    apply r.change
    dsimp only
    omega

#print axioms triangle_bound
end RKFLimit
