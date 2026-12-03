"""Opt-in dispatch at the vLLM-Ascend plain RMSNorm forward_oot boundary."""

import ast
import hashlib
from pathlib import Path

from .fetch_gamma import gamma_npy_bytes
from .replay import replay_case
from .verified_search import MODEL, REVISION, cut_candidates, rms_recipe


def _plain_layer(layer):
    return (
        not layer.training
        and layer.has_weight
        and layer.variance_epsilon == 1e-5
        and layer.variance_size_override is None
        and layer.bias is None
    )


def _dispatch(layer, native, weight, routes):
    if not routes:
        return native

    def forward_oot(x, residual=None):
        if (
            residual is None
            and layer.weight is weight
            and _plain_layer(layer)
            and x.ndim == 2
            and x.shape[1] == weight.numel()
            and x.device == weight.device
            and x.dtype == weight.dtype
            and x.is_contiguous()
        ):
            candidate = routes.get(x.shape[0])
            if candidate is not None:
                return candidate(x)
        return native(x, residual)

    return forward_oot


def _build_plan(ops, weight, recipe, plan, measured_plan):
    from formula import derive
    from portable_trial import make_stage

    derived = derive(recipe)
    plans, _ = cut_candidates(recipe, derived, 2)
    if plans[plan] != measured_plan:
        raise ValueError("the regenerated stage interfaces differ from the measured plan")

    trees = {name: ast.parse(expr, mode="eval").body for name, expr in recipe["equations"]}
    stages = []
    for spec in plans[plan]["stages"]:
        start, stop = spec["range"]
        stages.append(make_stage(
            ops, weight.device, None, derived["steps"][start:stop], trees, set(spec["writes"])
        ))
    gamma = weight.reshape(1, -1)

    def run(x):
        values = {"x": x, "gamma": gamma}
        for reads, writes, stage in stages:
            values.update(zip(writes, stage(*(values[name] for name in reads))))
        return values[recipe["outputs"][0]]

    return run


def prepare_forward_oot(layer, native, report, *, graph_mode, batch_invariant):
    """Prepare candidates once, after weights load and before ACL Graph capture."""
    if not graph_mode or batch_invariant or not _plain_layer(layer):
        return native
    if (
        report.get("backend_requested") != "ascend"
        or report.get("model") != MODEL
        or report.get("checkpoint_revision") != REVISION
    ):
        return native

    eligible = []
    for case in report["cases"]:
        if (
            case.get("status") != "measured_device"
            or case.get("baseline") != "torch_npu.npu_rms_norm"
            or case.get("compiled_stages") is not False
            or not case.get("regions_per_graph_launch")
            or case.get("recipe") != rms_recipe(case["rows"], 1)
        ):
            continue
        decision = replay_case(case, report["seed_roles"])
        if decision["promoted"] and decision["selected"] == case.get("selected"):
            eligible.append((case, decision["selected"]))
    if not eligible:
        return native

    weight = layer.weight
    if weight.device.type != "npu":
        return native

    import torch
    import torch_npu

    if weight.dtype != torch.float32 or weight.shape != (4096,) or not weight.is_contiguous():
        return native
    runtime = {
        "execution_device": str(weight.device),
        "device_name": torch.npu.get_device_name(weight.device.index),
        "torch": str(torch.__version__),
        "platform_version": str(torch_npu.__version__),
    }
    here = Path(__file__).resolve().parent
    sources = [here / "verified_search.py", *(
        here.parent / name for name in ("formula.py", "formula_cuda.py", "cut_contract.py", "portable_trial.py", "plan_selection.py")
    )]
    if any(hashlib.sha256(p.read_bytes()).hexdigest() != report["source_hashes"].get(p.name) for p in sources):
        return native
    eligible = [(case, plan) for case, plan in eligible if case["runtime"] == runtime]
    if not eligible:
        return native
    weight_sha = hashlib.sha256(gamma_npy_bytes(weight.detach().cpu().numpy())).hexdigest()
    if weight_sha != report.get("gamma_sha256"):
        return native

    with torch.inference_mode():
        routes = {
            case["rows"]: _build_plan(torch, weight, case["recipe"], plan, case["plans"][plan])
            for case, plan in eligible
        }
    return _dispatch(layer, native, weight, routes)
