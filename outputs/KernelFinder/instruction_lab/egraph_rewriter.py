"""Lightweight E-Graph / Equality Saturation Rewriter with Zero-TCB Lean 4 Proof Traces (V2 Axis R).

Explores equivalent algebraic & reduction-fused tensor expressions using the exact 15 certified
rewrite rules formalized in `AlgebraicRewrite.lean`, extracts the minimum-cost fused expression,
and emits a machine-checkable Lean 4 certificate proved via `verifyTrace_sound ... (by decide)`.
"""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class Expr:
    kind: str  # "var", "inv", "lit", "add", "mul", "rsum"
    a: object = None
    b: object = None

    def to_lean(self) -> str:
        if self.kind == "var":
            return f"(.var {self.a})"
        if self.kind == "inv":
            return f"(.inv {self.a})"
        if self.kind == "lit":
            c = int(self.a)
            return f"(.lit ({c}))" if c < 0 else f"(.lit {c})"
        if self.kind == "add":
            return f"(.add {self.a.to_lean()} {self.b.to_lean()})"
        if self.kind == "mul":
            return f"(.mul {self.a.to_lean()} {self.b.to_lean()})"
        if self.kind == "rsum":
            return f"(.rsum {self.a} {self.b.to_lean()})"
        raise ValueError(f"unknown Expr kind {self.kind!r}")

    def pretty(self, var_names=None, inv_names=None) -> str:
        vn = var_names or {}
        in_ = inv_names or {}
        if self.kind == "var":
            return vn.get(self.a, f"x{self.a}[k]")
        if self.kind == "inv":
            return in_.get(self.a, f"s{self.a}")
        if self.kind == "lit":
            return str(self.a)
        if self.kind == "add":
            return f"({self.a.pretty(vn, in_)} + {self.b.pretty(vn, in_)})"
        if self.kind == "mul":
            return f"({self.a.pretty(vn, in_)} * {self.b.pretty(vn, in_)})"
        if self.kind == "rsum":
            return f"sum_{self.a}({self.b.pretty(vn, in_)})"
        raise ValueError(f"unknown Expr kind {self.kind!r}")


def Var(idx: int) -> Expr:
    return Expr("var", idx)


def Inv(idx: int) -> Expr:
    return Expr("inv", idx)


def Lit(c: int) -> Expr:
    return Expr("lit", int(c))


def Add(a: Expr, b: Expr) -> Expr:
    return Expr("add", a, b)


def Mul(a: Expr, b: Expr) -> Expr:
    return Expr("mul", a, b)


def RSum(length: int, body: Expr) -> Expr:
    return Expr("rsum", int(length), body)


def is_invariant(e: Expr) -> bool:
    """Exact Python mirror of `AlgebraicRewrite.isInvariant`."""
    if e.kind == "var":
        return False
    if e.kind in ("inv", "lit", "rsum"):
        return True
    if e.kind in ("add", "mul"):
        return is_invariant(e.a) and is_invariant(e.b)
    raise ValueError(e.kind)


RULES = (
    "addComm", "addAssocR", "addAssocL",
    "mulComm", "mulAssocR", "mulAssocL",
    "distribL", "factorL",
    "hoistScaleOut", "pushScaleIn",
    "fuseSumAdd", "splitSumAdd",
    "mulZeroR", "addZeroR", "mulOneR",
)


def apply_root(rule: str, e: Expr) -> Expr | None:
    """Exact Python mirror of `AlgebraicRewrite.applyRoot`."""
    if rule == "addComm" and e.kind == "add":
        return Add(e.b, e.a)
    if rule == "addAssocR" and e.kind == "add" and e.a.kind == "add":
        return Add(e.a.a, Add(e.a.b, e.b))
    if rule == "addAssocL" and e.kind == "add" and e.b.kind == "add":
        return Add(Add(e.a, e.b.a), e.b.b)
    if rule == "mulComm" and e.kind == "mul":
        return Mul(e.b, e.a)
    if rule == "mulAssocR" and e.kind == "mul" and e.a.kind == "mul":
        return Mul(e.a.a, Mul(e.a.b, e.b))
    if rule == "mulAssocL" and e.kind == "mul" and e.b.kind == "mul":
        return Mul(Mul(e.a, e.b.a), e.b.b)
    if rule == "distribL" and e.kind == "mul" and e.b.kind == "add":
        return Add(Mul(e.a, e.b.a), Mul(e.a, e.b.b))
    if rule == "factorL" and e.kind == "add" and e.a.kind == "mul" and e.b.kind == "mul" and e.a.a == e.b.a:
        return Mul(e.a.a, Add(e.a.b, e.b.b))
    if rule == "hoistScaleOut" and e.kind == "rsum" and e.b.kind == "mul" and is_invariant(e.b.a):
        return Mul(e.b.a, RSum(e.a, e.b.b))
    if rule == "pushScaleIn" and e.kind == "mul" and e.b.kind == "rsum" and is_invariant(e.a):
        return RSum(e.b.a, Mul(e.a, e.b.b))
    if rule == "fuseSumAdd" and e.kind == "add" and e.a.kind == "rsum" and e.b.kind == "rsum" and e.a.a == e.b.a:
        return RSum(e.a.a, Add(e.a.b, e.b.b))
    if rule == "splitSumAdd" and e.kind == "rsum" and e.b.kind == "add":
        return Add(RSum(e.a, e.b.a), RSum(e.a, e.b.b))
    if rule == "mulZeroR" and e.kind == "mul" and e.b.kind == "lit" and e.b.a == 0:
        return Lit(0)
    if rule == "addZeroR" and e.kind == "add" and e.b.kind == "lit" and e.b.a == 0:
        return e.a
    if rule == "mulOneR" and e.kind == "mul" and e.b.kind == "lit" and e.b.a == 1:
        return e.a
    return None


def apply_at(path: Tuple[str, ...], rule: str, e: Expr) -> Expr | None:
    """Exact Python mirror of `AlgebraicRewrite.applyAt`."""
    if not path:
        return apply_root(rule, e)
    head, tail = path[0], path[1:]
    if head == "left" and e.kind in ("add", "mul"):
        sub = apply_at(tail, rule, e.a)
        return None if sub is None else Expr(e.kind, sub, e.b)
    if head == "right" and e.kind in ("add", "mul"):
        sub = apply_at(tail, rule, e.b)
        return None if sub is None else Expr(e.kind, e.a, sub)
    if head == "body" and e.kind == "rsum":
        sub = apply_at(tail, rule, e.b)
        return None if sub is None else RSum(e.a, sub)
    return None


def replay_trace(start: Expr, trace: list[tuple[tuple[str, ...], str]]) -> Expr | None:
    cur = start
    for path, rule in trace:
        cur = apply_at(path, rule, cur)
        if cur is None:
            return None
    return cur


def verify_trace(start: Expr, trace: list[tuple[tuple[str, ...], str]], target: Expr) -> bool:
    return replay_trace(start, trace) == target


def _all_paths(e: Expr, prefix: Tuple[str, ...] = ()) -> list[Tuple[Tuple[str, ...], Expr]]:
    out = [(prefix, e)]
    if e.kind in ("add", "mul"):
        out.extend(_all_paths(e.a, (*prefix, "left")))
        out.extend(_all_paths(e.b, (*prefix, "right")))
    elif e.kind == "rsum":
        out.extend(_all_paths(e.b, (*prefix, "body")))
    return out


def expr_cost(e: Expr, in_reduction: bool = False) -> int:
    """Hardware-aware algebraic cost: heavily penalizes K-reductions and redundant ops inside K-loops."""
    if e.kind == "var":
        return 4 if in_reduction else 2
    if e.kind == "inv":
        return 1
    if e.kind == "lit":
        return 0
    if e.kind == "add":
        step = 12 if in_reduction else 2
        return step + expr_cost(e.a, in_reduction) + expr_cost(e.b, in_reduction)
    if e.kind == "mul":
        # Multiplying inside a K-reduction loop costs O(K); hoisting an invariant scale out saves K multiplies!
        step = 25 if in_reduction else 3
        inv_pen = 40 if (in_reduction and (is_invariant(e.a) or is_invariant(e.b))) else 0
        return step + inv_pen + expr_cost(e.a, in_reduction) + expr_cost(e.b, in_reduction)
    if e.kind == "rsum":
        return 1000 + expr_cost(e.b, in_reduction=True)
    raise ValueError(e.kind)


def saturate_and_extract(
    start: Expr,
    max_states: int = 1200,
    max_depth: int = 8,
    allowed_rules: tuple = RULES,
) -> dict:
    """Explore the equivalence class of `start` via bounded saturation and extract the minimum-cost
    expression together with its shortest Lean-verifiable rewrite proof trace."""
    # Priority-aware BFS / saturation keeping exact shortest proof tree.
    seen: dict[Expr, tuple[Expr | None, tuple[str, ...] | None, str | None, int]] = {
        start: (None, None, None, 0)
    }
    queue = deque([start])
    best_expr = start
    best_cost = expr_cost(start)
    start_cost = best_cost
    edges_explored = 0

    while queue and len(seen) < max_states:
        cur = queue.popleft()
        _, _, _, depth = seen[cur]
        if depth >= max_depth:
            continue
        for path, sub in _all_paths(cur):
            for rule in allowed_rules:
                nxt_sub = apply_root(rule, sub)
                if nxt_sub is None:
                    continue
                edges_explored += 1
                nxt = apply_at(path, rule, cur)
                if nxt is None or nxt in seen:
                    continue
                seen[nxt] = (cur, path, rule, depth + 1)
                c = expr_cost(nxt)
                if c < best_cost or (c == best_cost and len(nxt.to_lean()) < len(best_expr.to_lean())):
                    best_cost = c
                    best_expr = nxt
                if len(seen) < max_states:
                    queue.append(nxt)

    # Reconstruct exact rewrite proof trace from `start` -> `best_expr`.
    trace = []
    node = best_expr
    while node != start:
        prev, path, rule, _ = seen[node]
        trace.append((path, rule))
        node = prev
    trace.reverse()

    assert verify_trace(start, trace, best_expr), "internal error: extracted rewrite trace failed replay"
    return {
        "start_expr": start,
        "best_expr": best_expr,
        "start_cost": start_cost,
        "best_cost": best_cost,
        "cost_reduction_pct": round(100.0 * (start_cost - best_cost) / max(1, start_cost), 2),
        "trace": trace,
        "eclass_states_explored": len(seen),
        "rewrite_edges_tried": edges_explored,
    }


def _path_to_lean(path: Tuple[str, ...]) -> str:
    if not path:
        return "[]"
    return "[" + ", ".join(f".{d}" for d in path) + "]"


def emit_egraph_lean_certificates(cases: list[dict], out_path: Path, namespace: str = "EGraphRewriteCerts") -> Path:
    """Emit a standalone Lean 4 module verifying all extracted E-Graph rewrites via `verifyTrace_sound`."""
    lines = [
        "/- Auto-generated Lean 4 equivalence certificates from untrusted E-Graph saturation.",
        "   Zero TCB: Lean replays every rewrite trace inside the kernel via `verifyTrace_sound`. -/",
        "import AlgebraicRewrite",
        "",
        f"namespace {namespace}",
        "open AlgebraicRewrite",
        "",
    ]
    for case in cases:
        name = case["name"]
        start: Expr = case["result"]["start_expr"]
        best: Expr = case["result"]["best_expr"]
        trace = case["result"]["trace"]
        steps_lean = ",\n  ".join(f"⟨{_path_to_lean(p)}, .{r}⟩" for p, r in trace)
        lines.append(f"-- {name}: cost {case['result']['start_cost']} -> {case['result']['best_cost']} (-{case['result']['cost_reduction_pct']}%)")
        lines.append(f"def {name}_before : Expr := {start.to_lean()}")
        lines.append(f"def {name}_after  : Expr := {best.to_lean()}")
        lines.append(f"def {name}_trace  : List RewriteStep := [\n  {steps_lean}\n]" if trace else f"def {name}_trace : List RewriteStep := []")
        lines.append(
            f"theorem {name}_equiv : ∀ vEnv iEnv k, "
            f"eval vEnv iEnv {name}_before k = eval vEnv iEnv {name}_after k :=\n"
            f"  verifyTrace_sound {name}_before {name}_after {name}_trace (by decide)"
        )
        lines.append("")
    lines.append(f"end {namespace}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
