"""Portable wire format and one batched call to the RKF Lean admission kernel."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

from .ir import Node, infer
from .records import digest, encoded

FORMAL = Path(__file__).resolve().parents[4] / "formal" / "current"
TARGET = "rkf_fusion_check"


def wire_node(node, names):
    attrs = node.attrs
    if node.op in ("layer_norm", "rms_add", "normalize_rows", "normalize_cols"):
        if set(attrs) != {"epsilon"}:
            raise ValueError("normalization attribute outside the checker interface")
        epsilon = int.from_bytes(struct.pack(">d", attrs["epsilon"]), "big")
    elif node.op == "matmul" and "hf32_bits" in attrs:
        # The wire format carries one optional natural attribute per node. Normalizations
        # send the IEEE-754 bits of epsilon; matmul sends the HF32 truncation width itself.
        if set(attrs) != {"hf32_bits"}:
            raise ValueError("attribute outside the checker interface")
        epsilon = attrs["hf32_bits"]
    else:
        expected = {"cast": {"dtype"}, "view": {"shape"}}.get(node.op, set())
        if set(attrs) != expected:
            raise ValueError("attribute outside the checker interface")
        if node.op == "view" and tuple(attrs["shape"]) != node.outputs[0].shape:
            raise ValueError("view attribute disagrees with its descriptor")
        if node.op == "cast" and attrs["dtype"] != node.outputs[0].dtype:
            raise ValueError("cast attribute disagrees with its descriptor")
        epsilon = None
    return {"op": node.op, "inputs": [names[r] for r in node.inputs],
            "outputs": [asdict(t) for t in node.outputs], "epsilonBits": epsilon}


def wire_graph(g):
    ports = {name: (0, i) for i, name in enumerate(g.inputs)}
    nodes = []
    for i, node in enumerate(g.nodes, start=1):
        nodes.append(wire_node(node, ports))
        ports.update({p: (i, j) for j, p in enumerate(node.ports())})
    return {"inputs": [asdict(t) for t in g.inputs.values()], "nodes": nodes,
            "outputs": [ports[r] for r in g.outputs]}, ports


class Body:
    """Build a proposed stage in a fresh local port namespace."""
    def __init__(self, g, imports):
        self.names = {p: (0, i) for i, p in enumerate(imports)}
        self.types = {p: g.values[p] for p in imports}
        self.code = []

    def emit(self, op, inputs, attrs):
        outputs = infer(op, [self.types[p] for p in inputs], attrs)
        # Local keys are tuples, external keys are original graph strings.
        i = len(self.code) + 1
        refs = [(i, j) for j in range(len(outputs))]
        self.code.append(wire_node(Node(str(i), op, tuple(inputs), outputs, attrs), self.names))
        self.names.update(zip(refs, refs))
        self.types.update(zip(refs, outputs))
        return refs


def checker():
    binary = FORMAL / ".lake" / "build" / "bin" / (TARGET + (".exe" if os.name == "nt" else ""))
    lake = shutil.which("lake")
    if lake:
        build = subprocess.run([lake, "build", TARGET], cwd=FORMAL, capture_output=True, encoding="utf-8")
        if build.returncode:
            raise RuntimeError("Lean build failed: " + (build.stdout + build.stderr)[-1500:])
    if not binary.is_file():
        raise FileNotFoundError(f"build {TARGET} with lake in formal/current")
    if not lake:
        keys = {"FusionCheckMain.lean", "lean-toolchain",
                *(f"RecursiveFuser/{n}.lean" for n in ("FusionRule", "FusionCheck", "FusionAdmission"))}
        result = subprocess.run([str(binary), "--sources"], input=b"", capture_output=True, cwd=FORMAL)
        sources = {} if result.returncode else json.loads(result.stdout)
        if not isinstance(sources, dict) or set(sources) != keys or any(
                not isinstance(sources[k], str) or sources[k].replace("\r\n", "\n") !=
                (FORMAL / k).read_text(encoding="utf-8") for k in keys):
            raise FileNotFoundError(f"rebuild {TARGET} with lake in formal/current")
    return binary


def check(request):
    return replay(request, checker())


def replay(request, binary):
    """Replay against the already resolved build when checking a sequence of independent graphs."""
    payload = encoded(request)
    done = subprocess.run([str(binary)], input=payload, capture_output=True, cwd=FORMAL)
    if done.returncode:
        message = (done.stdout or done.stderr).decode("utf-8", "replace")
        raise ValueError("Lean rejected the request: " + message[:1000])
    response = json.loads(done.stdout)
    if not isinstance(response, dict) or response.get("version") != 1:
        raise ValueError("invalid Lean response")
    rows = response.get("results")
    if not isinstance(rows, list) or len(rows) != len(request["patches"]):
        raise ValueError("incomplete Lean response")
    for p, row in zip(request["patches"], rows, strict=True):
        if not isinstance(row, dict) or set(row) != {"id", "status", "reason", "materialized_bytes"}:
            raise ValueError("invalid Lean verdict")
        status, usage = row["status"], row["materialized_bytes"]
        if row["id"] != p["id"] or not isinstance(row["reason"], str):
            raise ValueError("invalid Lean verdict identity")
        if status == "admitted":
            if row["reason"] != "exact_flat_port_semantics" or type(usage) is not int or usage < 0:
                raise ValueError("incomplete admission receipt")
        elif status not in ("rejected", "unproved") or usage is not None:
            raise ValueError("invalid Lean refusal")
    return {"request_sha256": digest(payload), "results": rows}
