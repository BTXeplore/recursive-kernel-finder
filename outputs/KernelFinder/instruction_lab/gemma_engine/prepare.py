"""Instrument a disposable llama.cpp b12774 source tree for one-device A/B testing."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from ..planner import plan, buffer_shapes
from ..ptx import emit_module


HERE = Path(__file__).resolve().parent
CUDA_SHA = "bc77edd523b792e0e145fe0f73554bd27b44ee9d4736df8f1da4c3e8baf3eee2"
FORMULA_SHA = "43ff2d916f1369565024d54145678111cea535f83731fe7f67a56e22be0e32fd"


def render(schedule="native"):
    source = (HERE.parents[1] / "norm_formula.json").read_text(encoding="utf-8")
    if sha256(source.encode()).hexdigest() != FORMULA_SHA:
        raise ValueError("the hook requires the reviewed Gemma formula, epsilon and output order")
    recipe = json.loads(source)
    report, _, plans = plan(recipe, {"row": 724, "feature": 3840})
    kernels = plans["stage_0_5"] + plans["stage_0_4/stage_4_5"]
    bindings = tuple(s.reads + s.writes for s in kernels)
    if bindings != (("x", "w1", "skip", "w2", "r", "y"),
                    ("x", "w1", "skip", "r", "t"), ("r", "t", "w2", "y")):
        raise ValueError("unexpected launch ABI")
    shapes = buffer_shapes(recipe, report)
    if schedule == "native":
        from .native_math import emit
        block = 1024
        ptx = emit(recipe, shapes, kernels)
    elif schedule == "generic":
        block = 256
        ptx = emit_module(recipe, report, shapes, kernels, "sm_89",
                          vector_io=True, block=block, use_fma=True)
    else:
        raise ValueError("unknown RMSNorm schedule")
    template = (HERE / "hook.cuh.in").read_text(encoding="utf-8")
    return template.replace("@PTX@", ptx).replace("@BLOCK@", str(block))


def prepare(root, schedule="native"):
    path = Path(root) / "ggml/src/ggml-cuda/ggml-cuda.cu"
    src = path.read_text(encoding="utf-8")
    if sha256(src.encode()).hexdigest() != CUDA_SHA:
        raise ValueError("expected an unmodified ggml-cuda.cu from llama.cpp b12774")
    marker = "// try and fuse nodes and return the number of nodes to skip"
    entry = src.index("    ggml_tensor * node = cgraph->nodes[i];", src.index(marker))
    patch = """    if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && rkf_try(cuda_ctx, cgraph, i)) {
        return 4;
    }

"""
    src = src[:entry] + patch + src[entry:]
    path.write_text(src.replace(marker, render(schedule) + "\n" + marker, 1), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("disposable_source", type=Path)
    parser.add_argument("--schedule", choices=("generic", "native"), default="native")
    args = parser.parse_args()
    prepare(args.disposable_source, args.schedule)
