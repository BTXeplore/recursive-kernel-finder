"""Load the unmodified public runner after checking its digest, compare all six ports."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from measure import N, errors, load, torch

RUNNER_SHA256 = "102e7529efc23d339f04bf88c915fd577c9e74a692f5dfce973fc8661f02b175"


def verify(root, tag):
    folder = root / "code" / "common"
    if hashlib.sha256((folder / "npu_acceptance_bench.py").read_bytes()).hexdigest() != RUNNER_SHA256:
        raise ValueError("runner differs from v21 archive")
    sys.path.insert(0, str(folder))
    from vllm_ascend.utils import enable_custom_op
    enable_custom_op()
    import npu_acceptance_bench as bench
    cases = bench._load_cases(root, "p0_3_mhc_bridge", "all", None)
    if len(cases) != 32:
        raise ValueError("expected 32 cases")
    N.set_device(0)
    flush = torch.zeros(2**28, dtype=torch.int8, device="npu")
    fns = {"gold": load("gold"), tag: load(tag)}
    for i, c in enumerate(cases):
        kwargs, native, _, meta = bench._build_native_p0_3(c, torch, "npu:0")
        ref = fns["gold"](**kwargs)
        actual = fns[tag](**kwargs)
        delta = errors(ref, actual)
        if any(v for v in delta if v is not None):
            raise ValueError((i, delta))
        del ref, actual
        timing = {}
        if meta["M_single_pass"]:
            methods = {"native": native, **{k: lambda op=op: op(**kwargs) for k, op in fns.items()}}
            order = ["native", "gold", tag] if i % 2 == 0 else [tag, "gold", "native"]
            for key in order:
                t = bench._bench_aclgraph(methods[key], is_empty=False, l2_flush_buf=flush, torch_mod=torch)
                timing[key] = {k: t[k] for k in ("cold_p50_us", "cold_p95_us", "hot_p50_us")}
        print(json.dumps(dict(case=i, delta=delta, timing=timing), allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("tag")
    args = parser.parse_args()
    verify(args.root, args.tag)
