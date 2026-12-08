"""Independent CPU front-end probe using the published PyTorch reference Transformer decoder layer."""
import argparse
from collections import Counter
import inspect
from importlib import metadata
from pathlib import Path

from .ir import Graph, Tensor
from .oracle import all_regions
from .records import DATA, digest, read, write_json
from .search import RegionSearch

TORCH_REVISION = "70d99e998b4955e0049d13a98d77ae1b14db1f45"
TRANSFORMER_SHA256 = "ebf4e5af7173d1d8cd2738a3b410843e162915e7a011b4d6f0886fb1fe5437ca"


def probe_graph(sample):
    def shape(value):
        if not isinstance(value, list):
            return ()
        if not value:
            raise ValueError("empty captured decoder operand")
        child = shape(value[0])
        if any(shape(x) != child for x in value[1:]):
            raise ValueError("ragged captured decoder operand")
        return (len(value), *child)
    names = ("lhs", "rhs", "weight", "bias")
    g = Graph({k: Tensor(shape(x), sample["dtype"]) for k, x in zip(names, sample["operands"], strict=True)})
    x, = g.emit("sum", "add", "lhs", "rhs")
    y, _, _ = g.emit("norm", "layer_norm", x, "weight", "bias", epsilon=sample["epsilon"])
    return g.observe(y, *([x] if sample["other_sum_users"] else []))


def replay(sample):
    import numpy as np
    dtype = sample["dtype"]
    storage = np.float16 if dtype == "f16" else np.float32
    a, b, w, bias = (np.array(v, dtype=storage) for v in sample["operands"])
    value = (a + b).astype(storage).astype(np.float32)
    centered = value - np.mean(value, axis=-1, keepdims=True)
    inv = 1 / np.sqrt(np.mean(centered*centered, axis=-1, keepdims=True) + np.float32(sample["epsilon"]))
    ref = ((centered*inv)*w.astype(np.float32) + bias.astype(np.float32)).astype(storage)
    actual = np.array(sample["observed_output"], dtype=storage)
    tolerance = 2e-3 if dtype == "f16" else 2e-5
    g = probe_graph(sample)
    search, _ = RegionSearch(g).enumerate()
    region = search[(0, 1)]
    oracle = all_regions(g)[(0, 1)]
    return {"max_absolute_error": float(np.max(np.abs(actual.astype(np.float32)-ref.astype(np.float32)))),
            "within_predeclared_tolerance": bool(np.allclose(actual, ref, rtol=tolerance, atol=tolerance)),
            "atol": tolerance, "rtol": tolerance,
            "boundary_matches_oracle": (set(region.reads), set(region.writes), region.bytes_no_reuse) == oracle,
            "whole_vendor_equivalence": "unresolved"}


def export():
    import torch
    from torch.fx import Interpreter
    torch.set_num_threads(1)
    source = Path(inspect.getsourcefile(torch.nn.TransformerDecoderLayer)).read_bytes()
    if torch.version.git_version != TORCH_REVISION or digest(source.replace(b"\r\n", b"\n")) != TRANSFORMER_SHA256:
        raise ValueError("reference decoder revision differs from the frozen external probe")
    distribution = metadata.distribution("torch")
    lic = next(f for f in distribution.files if "dist-info/" in str(f) and str(f).endswith("/LICENSE"))
    output = {"torch": str(torch.__version__), "torch_source_commit": torch.version.git_version, "device": "cpu",
              "seed": 1729, "training": False, "weights": "PyTorch seeded initialization",
              "source_module_sha256": digest(source), "source_module_lf_sha256": TRANSFORMER_SHA256,
              "upstream": "https://github.com/pytorch/pytorch/tree/" + TORCH_REVISION,
              "upstream_license_sha256": "bd018feef8825e88181c84eb7e3aa4eafb8f08a20d9fd6ef948569610c4a3e43",
              "installed_license_sha256": digest(distribution.locate_file(lic).read_bytes()),
              "selection": "all direct aten.add.Tensor -> aten.layer_norm.default edges with contiguous operands",
              "cases": [], "unresolved": [], "graphs": {}}
    for dtype, tag in ((torch.float32, "f32"), (torch.float16, "f16")):
        torch.manual_seed(output["seed"])
        layer = torch.nn.TransformerDecoderLayer(16, 2, 32, 0.0, batch_first=True, device="cpu").eval().to(dtype)
        args = tuple(torch.randn(1, length, 16, device="cpu", dtype=torch.float32).to(dtype) for length in (3, 5))
        module = torch.export.export(layer, args).module()
        nodes = list(module.graph.nodes)
        pairs = [(n.args[0], n) for n in nodes if str(n.target) == "aten.layer_norm.default"
                 and str(n.args[0].target) == "aten.add.Tensor"]
        keep = {v for add, norm in pairs for v in (norm, *add.all_input_nodes, *norm.all_input_nodes)}
        observed = {}
        class Capture(Interpreter):
            def run_node(self, n):
                result = super().run_node(n)
                if n in keep and isinstance(result, torch.Tensor):
                    observed[n] = result.detach()
                return result
        with torch.no_grad():
            Capture(module).run(*args)
        output["graphs"][tag] = {"operators": dict(Counter(str(n.target) for n in nodes if n.op == "call_function")),
                                 "nodes": [{"name": n.name, "op": n.op, "target": str(n.target),
                                            "inputs": [v.name for v in n.all_input_nodes]} for n in nodes]}
        for add, norm in pairs:
            operands = [observed[v] for v in (*add.args[:2], *norm.args[2:4])]
            if (any(not v.is_contiguous() for v in operands) or
                    tuple(norm.args[1]) != operands[0].shape[-1:] or add.kwargs.get("alpha", 1) != 1):
                output["unresolved"].append([tag, norm.name, "unsupported layout, alpha or normalization axis"])
                continue
            sample = {"dtype": tag, "source_nodes": [add.name, norm.name],
                      "epsilon": float(norm.args[4] if len(norm.args)>4 else norm.kwargs.get("eps", 1e-5)),
                      "other_sum_users": [n.name for n in add.users if n != norm],
                      "operands": [v.tolist() for v in operands], "observed_output": observed[norm].tolist()}
            sample["rkf"] = replay(sample)
            output["cases"].append(sample)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", action="store_true", help="use the frozen reference tensors without installing PyTorch")
    p.add_argument("--out", type=Path, default=DATA / "decoder-probe.json")
    a = p.parse_args()
    if a.replay:
        samples = read(a.out)["cases"]
        results = [replay(s) for s in samples]
        if not results or not all(r["boundary_matches_oracle"] and r["within_predeclared_tolerance"] for r in results):
            raise SystemExit("external decoder replay failed")
    else:
        write_json(a.out, export())
