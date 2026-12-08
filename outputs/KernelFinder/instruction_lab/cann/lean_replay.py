"""Render the checked wire values as closed propositions decided by Lean's kernel."""
import re

from .certificates import lean_list
from .records import atomic, digest, encoded


def string(value):
    if re.fullmatch(r"[a-zA-Z0-9_./-]*", value):
        return '"' + value + '"'
    return "(String.ofList " + lean_list(f"Char.ofNat {ord(c)}" for c in value) + ")"


def nat(n):
    if type(n) is not int or n < 0:
        raise ValueError("expected a natural number")
    return str(n)


def optional(n):
    return "none" if n is None else "(some " + nat(n) + ")"


def pair(p):
    return f"({nat(p[0])}, {nat(p[1])})"


def tensor(t):
    return "⟨" + ", ".join([string(t["dtype"]), lean_list(map(nat, t["shape"])), string(t["layout"])]) + "⟩"


def node(n):
    return "⟨" + ", ".join([string(n["op"]), lean_list(map(pair, n["inputs"])),
                           lean_list(map(tensor, n["outputs"])), optional(n["epsilonBits"])]) + "⟩"


def body(nodes):
    return "[\n  " + ",\n  ".join(map(node, nodes)) + "]"


def render(request, checked):
    fingerprint = digest(encoded(request))
    if fingerprint != checked["request_sha256"]:
        raise ValueError("request does not match receipt")
    graph = request["graph"]
    lines = [f"-- RKF wire request SHA-256 {fingerprint}", "import RecursiveFuser.FusionAdmission", "",
             "open RecursiveFuser.FusionAdmission", "namespace RKFWireReplay", "",
             "set_option maxRecDepth 30000", "set_option maxHeartbeats 2000000", "",
             "private def source : Graph := ⟨" + ", ".join([lean_list(map(tensor, graph["inputs"])),
                 body(graph["nodes"]), lean_list(map(pair, graph["outputs"]))]) + "⟩", ""]
    for i, (p, v) in enumerate(zip(request["patches"], checked["results"], strict=True)):
        if p["id"] != v["id"]:
            raise ValueError("receipt ID mismatch")
        slots = lean_list(f"({nat(s)}, {pair(port)})" for s, port in p["slots"])
        bindings = lean_list(f"({pair(port)}, {nat(s)})" for port, s in p["bindings"])
        fields = [string(p["id"]), lean_list(map(nat, p["group"])), lean_list(map(pair, p["imports"])),
                  body(p["body"]), slots, bindings]
        receipt = f'({string(v["status"])}, {string(v["reason"])}, {optional(v["materialized_bytes"])})'
        lines.extend([f"private def stage{i} : Patch := ⟨" + ", ".join(fields) + "⟩",
                      f'theorem receipt{i} : verifies source stage{i} {optional(request["capacityBytes"])}',
                      f"    {receipt} = true := by decide +kernel", ""])
    return "\n".join([*lines, "end RKFWireReplay", ""])


def emit(path, request, checked):
    with atomic(path) as tmp:
        tmp.write_text(render(request, checked), encoding="utf-8", newline="\n")
