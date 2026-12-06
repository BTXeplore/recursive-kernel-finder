import AlgebraicRewrite
import BilinearCut
import SeparatorSchedule
import SpatialCommGeometry

namespace SevenAxisKernel
open BilinearCut SeparatorSchedule

inductive Formula where | expanded | factored deriving DecidableEq, Repr
inductive Fusion where | staged | fused deriving DecidableEq, Repr
inductive Tile where | one | two | four deriving DecidableEq, Repr
inductive Schedule where | serial | overlap deriving DecidableEq, Repr
inductive Layout where | nearL | nearR | wideL | wideR deriving DecidableEq, Repr
inductive Message where | raw | sum deriving DecidableEq, Repr

structure Key where
  p : Precision
  b : Tile
  c : Message
  deriving DecidableEq, Repr
structure Local where
  r : Formula
  f : Fusion
  s : Schedule
  deriving DecidableEq, Repr
structure Plan where
  key : Key
  localChoice : Local
  layout : Layout
  deriving DecidableEq, Repr
structure Limits where
  scratchBits : Nat
  errorBudget : Nat

def expr : Formula → AlgebraicRewrite.Expr
  | .expanded => .add (.add (.mul (.var 0) (.var 2)) (.mul (.var 0) (.var 3)))
                       (.add (.mul (.var 1) (.var 2)) (.mul (.var 1) (.var 3)))
  | .factored => .mul (.add (.var 0) (.var 1)) (.add (.var 2) (.var 3))

theorem expr_value (r : Formula) (v : Nat → Nat → Int) (i : Nat → Int) (k : Nat) :
    AlgebraicRewrite.eval v i (expr r) k = (v 0 k + v 1 k)*(v 2 k + v 3 k) := by
  cases r <;> simp only [expr, AlgebraicRewrite.eval] <;> grind

theorem formula_gram (r : Formula) (v : Nat → Nat → Int) (i : Nat → Int) (k : Nat) :
    AlgebraicRewrite.eval v i (expr r) k =
      (Mat.gram ⟨1,1,0,0⟩).form (v 0 k) (v 1 k) (v 2 k) (v 3 k) := by
  rw [expr_value, gram_sum]

inductive Packet where | pair (x y : Nat) | total (s : Nat) deriving DecidableEq

def send (k : Key) (x y : Nat) : Packet :=
  let a := x / k.p.step
  let b := y / k.p.step
  match k.c with
  | .raw => .pair a b
  | .sum => .total (a+b)

def receive (r : Formula) (q : Nat) (packet : Packet) (z w : Nat) : Nat :=
  let c := z / q
  let d := w / q
  q*q * match packet, r with
  | .pair a b, .expanded => (a*c+a*d)+(b*c+b*d)
  | .pair a b, .factored => (a+b)*(c+d)
  | .total s, _ => s*(c+d)

/-- Fixed-point reconstruction after evaluating on nonnegative codes, with no overflow. -/
def run (p : Plan) (x y z w : Nat) : Nat :=
  receive p.localChoice.r p.key.p.step (send p.key x y) z w

theorem run_value (p : Plan) (x y z w : Nat) :
    run p x y z w = (p.key.p.keep x + p.key.p.keep y)*(p.key.p.keep z + p.key.p.keep w) := by
  cases p with | mk k l _ =>
    cases k with | mk pr b c =>
      cases l with | mk r f s =>
        cases c <;> cases r <;> simp only [run, receive, send, Precision.keep] <;> grind

def Tile.width : Tile → Nat | .one => 1 | .two => 2 | .four => 4
def doubleBuffered : Schedule → Bool | .serial => false | .overlap => true
def chunks (k : Key) := 12 / k.b.width
def ceilRatio (n d : Nat) := (n+d-1)/d

def payload (k : Key) := match k.c with | .raw => 2*k.p.wordBits | .sum => k.p.sumBits

def wire (k : Key) (x y : Nat) := match send k x y with
  | .pair a b => a * 2^k.p.wordBits + b | .total s => s
def decode (k : Key) (token : Nat) : Packet := match k.c with
  | .raw => .pair (token / 2^k.p.wordBits) (token % 2^k.p.wordBits) | .sum => .total token

theorem wire_roundtrip (k : Key) : ∀ x y : Fin 8,
    wire k x y < 2^(payload k) ∧ decode k (wire k x y) = send k x y := by
  cases k with | mk p b c => cases p <;> cases c <;> simp only [wire, decode, send, payload] <;> decide +kernel

structure Row where
  x : Fin 8
  y : Fin 8
  z : Fin 8
  w : Fin 8

def pairs : List α → List (List α)
  | [] => [] | [a] => [[a]] | a::b::xs => [a,b] :: pairs xs
theorem pairs_flatten : ∀ xs : List α, (pairs xs).flatten = xs
  | [] => rfl | [_] => rfl
  | a::b::xs => by simp [pairs, pairs_flatten xs]

def groupRows (b : Tile) (xs : List α) : List (List α) :=
  match b with
  | .one => xs.map fun x => [x]
  | .two => pairs xs
  | .four => (pairs (pairs xs)).map List.flatten
theorem groupRows_flatten (b : Tile) (xs : List α) : (groupRows b xs).flatten = xs := by
  cases b with
  | one => induction xs <;> simp_all [groupRows]
  | two => exact pairs_flatten xs
  | four => simp [groupRows, ← List.flatten_flatten, pairs_flatten]

def packRow (p : Plan) (r : Row) := (wire p.key r.x r.y, r.z.val, r.w.val)
def consumeRow (p : Plan) (t : Nat × Nat × Nat) :=
  receive p.localChoice.r p.key.p.step (decode p.key t.1) t.2.1 t.2.2
def runRow (p : Plan) (r : Row) := run p r.x r.y r.z r.w
theorem consume_pack (p : Plan) (r : Row) : consumeRow p (packRow p r) = runRow p r := by
  simp [consumeRow, packRow, runRow, run, (wire_roundtrip p.key r.x r.y).2]

/-- Staging materializes the intermediate packets. Fusion consumes each packet immediately. -/
def execTile (p : Plan) (rows : List Row) := match p.localChoice.f with
  | .staged => (rows.map (packRow p)).map (consumeRow p)
  | .fused => rows.map (fun r => consumeRow p (packRow p r))
theorem execTile_eq (p : Plan) (rows : List Row) : execTile p rows = rows.map (runRow p) := by
  cases h : p.localChoice.f <;> simp [execTile, h, List.map_map, Function.comp_def, consume_pack]
def execBatch (p : Plan) (rows : List Row) :=
  ((groupRows p.key.b rows).map (execTile p)).flatten
theorem batch_semantics (p : Plan) (rows : List Row) : execBatch p rows = rows.map (runRow p) := by
  simp only [execBatch, funext (execTile_eq p), ← List.map_flatten, groupRows_flatten]

theorem payload_covers_cut (k : Key) : 2*(7/k.p.step)+1 ≤ 2^(payload k) := by
  cases k with | mk p b c => cases p <;> cases c <;> simp only [payload] <;> decide

def scratch (k : Key) (l : Local) :=
  let words := if l.f == .fused then 5 else 2
  k.b.width * (words*k.p.wordBits + (if l.r == .expanded then 4 else 2)) * slots (doubleBuffered l.s)

/-- Abstract timings. A dense SIMD row costs two compute ticks; the scalar factored row costs three.
    Staging spills two words per row and has a one-tick setup per tile. -/
def dma (k : Key) (l : Local) :=
  2 + ceilRatio (k.b.width * (if l.f == .staged then 6 else 4) * k.p.wordBits) 8
def compute (k : Key) (l : Local) :=
  1 + k.b.width * (if l.r == .expanded then 2 else 3) + (if l.f == .staged then 1 else 0)

def engineTicks (k : Key) (l : Local) :=
  match l.s with
  | .serial => MaxPlusPipeline.serial2 (chunks k) (dma k l) (compute k l)
  | .overlap => MaxPlusPipeline.overlap2 (chunks k) (dma k l) (compute k l)

theorem scheduled_edges (k : Key) (l : Local) :
    Edges (dma k l) (compute k l) (slots (doubleBuffered l.s))
      (period (doubleBuffered l.s) (dma k l) (compute k l)) :=
  (optimal_period _ _ _).1

def localCost (h : Limits) (k : Key) (l : Local) : Option Nat :=
  if k.p.loss ≤ h.errorBudget ∧ scratch k l ≤ h.scratchBits ∧
      (k.c = .sum → l.r = .factored) then some (engineTicks k l) else none

def endpoints : Layout → SpatialCommGeometry.Coord2D × SpatialCommGeometry.Coord2D
  | .nearL => (⟨0,0⟩, ⟨1,0⟩) | .nearR => (⟨3,0⟩, ⟨2,0⟩)
  | .wideL => (⟨0,0⟩, ⟨3,0⟩) | .wideR => (⟨3,0⟩, ⟨0,0⟩)
def bandwidth : Layout → Nat | .nearL | .nearR => 2 | .wideL | .wideR => 8
def mirror : Layout → Layout
  | .nearL => .nearR | .nearR => .nearL | .wideL => .wideR | .wideR => .wideL
def canonical : Layout → Layout | .nearL | .nearR => .nearL | .wideL | .wideR => .wideL
def routeTicks (k : Key) (l : Layout) (messageBits : Nat) :=
  let (a,b) := endpoints l
  chunks k * (SpatialCommGeometry.manhattan a b + ceilRatio (k.b.width * messageBits) (bandwidth l))
def network (k : Key) (l : Layout) := routeTicks k l (payload k)

theorem route_mono (k : Key) (l : Layout) {u v : Nat} (h : u ≤ v) :
    routeTicks k l u ≤ routeTicks k l v := by
  apply Nat.mul_le_mul_left
  apply Nat.add_le_add_left
  apply Nat.div_le_div_right
  exact Nat.sub_le_sub_right (Nat.add_le_add_right (Nat.mul_le_mul_left k.b.width h) _) _

/-- The bit lower bound carries through per-row packing, the topology and the integer link rate. -/
theorem protocol_route_lower (k : Key) (l : Layout) (bits : Nat)
    (enc : Nat → Nat → Nat) (recv : Nat → Nat → Nat → Nat)
    (width : ∀ a ≤ 7/k.p.step, ∀ b ≤ 7/k.p.step, enc a b < 2^bits)
    (correct : ∀ a ≤ 7/k.p.step, ∀ b ≤ 7/k.p.step, ∀ c ≤ 7/k.p.step, ∀ d ≤ 7/k.p.step,
      recv (enc a b) c d = (a+b)*(c+d)) :
    routeTicks k l k.p.sumBits ≤ routeTicks k l bits :=
  route_mono k l (protocol_min_width k.p bits enc recv width correct)

theorem mirror_action (l : Layout) : mirror (mirror l) = l := by cases l <;> rfl
theorem mirror_exact (k : Key) (l : Layout) : network k (mirror l) = network k l := by cases l <;> rfl
theorem orbit_exact (k : Key) (l : Layout) : network k (canonical l) = network k l := by cases l <;> rfl

def score (h : Limits) (p : Plan) := (localCost h p.key p.localChoice).map (· + network p.key p.layout)

theorem plan_lower {h p n} (ok : score h p = some n) :
    engineTicks p.key p.localChoice + routeTicks p.key p.layout p.key.p.sumBits ≤ n := by
  have adequate (k : Key) : k.p.sumBits ≤ payload k := by
    cases k with | mk pr b c => cases pr <;> cases c <;> simp only [payload] <;> decide
  unfold score localCost at ok
  split at ok
  · simp only [Option.map_some, Option.some.injEq] at ok
    exact ok ▸ Nat.add_le_add_left (route_mono p.key p.layout (adequate _)) _
  · contradiction

theorem run_le (p : Plan) (x y z w : Nat) :
    run p x y z w ≤ (x+y)*(z+w) := by
  have keep_le (a : Nat) : p.key.p.keep a ≤ a := by
    simpa [Precision.keep, Nat.mul_comm] using Nat.div_mul_le_self a p.key.p.step
  rw [run_value]
  exact Nat.mul_le_mul (Nat.add_le_add (keep_le _) (keep_le _)) (Nat.add_le_add (keep_le _) (keep_le _))

theorem legal_accuracy {h p n} (ok : score h p = some n) (x y z w : Fin 8) :
    (x.val+y.val)*(z.val+w.val) - run p x y z w ≤ h.errorBudget := by
  simp only [score, localCost] at ok
  split at ok
  · rename_i legal
    rw [run_value]; exact Nat.le_trans (tight_loss _ _ _ _ _) legal.1
  · contradiction

def keys : List Key := [Precision.exact,.step2,.step4].flatMap fun p =>
  [Tile.one,.two,.four].flatMap fun b => [Message.raw,.sum].map fun c => ⟨p,b,c⟩
def locals : List Local := [Formula.expanded,.factored].flatMap fun r =>
  [Fusion.staged,.fused].flatMap fun f => [Schedule.serial,.overlap].map fun s => ⟨r,f,s⟩
def representatives : List Layout := [.nearL,.wideL]

theorem key_mem (k : Key) : k ∈ keys := by
  cases k with | mk p b c => cases p <;> cases b <;> cases c <;> decide
theorem local_mem (l : Local) : l ∈ locals := by
  cases l with | mk r f s => cases r <;> cases f <;> cases s <;> decide

def leftCosts (h : Limits) (k : Key) := locals.filterMap (localCost h k)
def rightCosts (k : Key) := representatives.map (network k)
def optimum (h : Limits) := (eliminated keys (leftCosts h) rightCosts).min?

theorem score_in_join {h p n} (ok : score h p = some n) :
    n ∈ joined keys (leftCosts h) rightCosts := by
  obtain ⟨v, hv, rfl⟩ := Option.map_eq_some_iff.mp ok
  have rep : canonical p.layout ∈ representatives := by cases p.layout <;> decide
  exact List.mem_flatMap.mpr ⟨p.key, key_mem _, List.mem_flatMap.mpr
    ⟨v, List.mem_filterMap.mpr ⟨p.localChoice, local_mem _, hv⟩,
      List.mem_map.mpr ⟨network p.key p.layout, List.mem_map.mpr ⟨_, rep, orbit_exact _ _⟩, rfl⟩⟩⟩

structure Optimal (h : Limits) (p : Plan) (n : Nat) : Prop where
  attained : score h p = some n
  lower : ∀ q m, score h q = some m → n ≤ m

theorem optimum_spec (h : Limits) (n : Nat) : optimum h = some n ↔
    (∃ p, score h p = some n) ∧ (∀ p m, score h p = some m → n ≤ m) := by
  have realize {m} (hm : m ∈ joined keys (leftCosts h) rightCosts) : ∃ p, score h p = some m := by
    obtain ⟨k, _, hl⟩ := List.mem_flatMap.mp hm
    obtain ⟨v, hv, hr⟩ := List.mem_flatMap.mp hl
    obtain ⟨l, _, hlocal⟩ := List.mem_filterMap.mp hv
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hr
    obtain ⟨layout, _, rfl⟩ := List.mem_map.mp hu
    exact ⟨⟨k,l,layout⟩, by simp [score, hlocal]⟩
  rw [optimum, separator_exact, List.min?_eq_some_iff]
  constructor
  · intro ⟨hm, lower⟩
    exact ⟨realize hm, fun _ _ hp => lower _ (score_in_join hp)⟩
  · intro ⟨⟨_, hp⟩, lower⟩
    refine ⟨score_in_join hp, fun m hm => ?_⟩
    obtain ⟨p, hpm⟩ := realize hm
    exact lower p m hpm

theorem certify {h p n} (achieved : score h p = some n) (bound : optimum h = some n) : Optimal h p n := by
  exact ⟨achieved, ((optimum_spec h n).mp bound).2⟩

theorem infeasible {h} (empty : optimum h = none) : ∀ p n, score h p ≠ some n := by
  rw [optimum, separator_exact, List.min?_eq_none_iff] at empty
  intro p n ok
  have hn := score_in_join ok
  simp [empty] at hn

end SevenAxisKernel
