"""Prepare and validate trusted, locally compiled uint32 kernels on a single NPU."""
import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

SEEDS = (1009,3011,5011)
EXAMPLES = Path(__file__).resolve().parent / "examples"


def examples():
    for name in ("dual","word"):
        yield name,json.loads((EXAMPLES/(name+".json")).read_text(encoding="utf-8"))
    for name,x,y in [
        ("zero","a*c-a*c","b*d-b*d"),
        ("one","a*c","-a*c"),
        ("two","a*c+b*d","a*c-b*d"),
        ("three","a*c+b*d","a*d+b*c"),
        ("negative","a*c+a*d+b*c-b*d","-a*d-b*c-b*d"),
    ]:
        yield name,dict(axes={"k":7,"row":131},inputs={s:["k","row"] for s in "abcd"},
                        equations=[["x",f"sum({x},'k')"],["y",f"sum({y},'k')"]],outputs=["x","y"])


def prepare(path, cuda):
    from .readout import plan,emit_plan
    from .synthesis import compile_bank
    table = compile_bank(cuda)
    path.mkdir(parents=True,exist_ok=False)
    for tag,recipe in examples():
        emit_plan(plan(recipe,domain="uint32",catalog=table),path/tag)


def inputs_and_expected(meta, seed):
    depth,width,n = meta["abi"]["input_shape"]
    if width!=4 or meta["domain"]!="uint32":
        raise ValueError("expected packed [depth,4,N] words")
    data = np.random.default_rng(seed).integers(0,2**32,(depth,4,n),dtype=np.uint32)
    # Independent direct contraction in the ring, including wrapped additions.
    outer = data[:,:2,None,:]*data[:,None,2:,:]
    products = outer.sum(axis=0,dtype=np.uint32).reshape(4,n)
    weights = np.asarray(meta["chosen"]["target"],dtype=np.int64).reshape(2,4).astype(np.uint32)
    return data,weights@products


def inspect(path):
    import torch
    import torch_npu  # noqa: F401
    meta = json.loads((path/"plan.json").read_text(encoding="utf-8"))
    digest = sha256((path/"program.asc").read_bytes()).hexdigest()
    if digest!=meta["source_sha256"]["program.asc"]:
        raise ValueError("source hash differs from the generated plan")
    so = (path/"program.so").resolve(strict=True)
    library = ctypes.CDLL(str(so))
    run = library.rkf_run
    run.restype = None
    run.argtypes = (ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p)
    stream = torch.npu.current_stream()
    checks = []
    for seed in SEEDS:
        data,expected = inputs_and_expected(meta,seed)
        # Storage is shared bit for bit. The host sees signed int32 buffers.
        src = torch.from_numpy(data.view(np.int32)).to("npu")
        dst = torch.full((expected.size+16,),0x24242424,device="npu",dtype=torch.int32)
        ptrs = (ctypes.c_void_p*2)(src.data_ptr(),dst[8:].data_ptr())
        stream.synchronize()
        run(ptrs,stream.npu_stream)
        stream.synchronize()
        result = dst.cpu().numpy().view(np.uint32)
        np.testing.assert_array_equal(result[8:-8],expected.reshape(-1))
        np.testing.assert_array_equal(result[:8],0x24242424)
        np.testing.assert_array_equal(result[-8:],0x24242424)
        np.testing.assert_array_equal(src.cpu().numpy().view(np.uint32),data)
        checks.append(dict(seed=seed,sha256=sha256(result[8:-8].tobytes()).hexdigest(),
                           guard_ok=True, input_unchanged=True))
    return dict(name=path.name, source_sha256=digest, binary_sha256=sha256(so.read_bytes()).hexdigest(),
                key=meta["chosen"]["key"], shape=meta["abi"]["input_shape"],
                terms=len(meta["factors"]), checks=checks)


def execute(paths,out):
    import torch
    import torch_npu
    results = [inspect(path) for path in paths]
    report = dict(device=torch.npu.get_device_name(0),torch=torch.__version__,
                  torch_npu=torch_npu.__version__,results=results)
    with out.open("x",encoding="utf-8") as file:
        json.dump(report,file,indent=2,allow_nan=False)
        file.write("\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command",required=True)
    build = modes.add_parser("prepare")
    build.add_argument("folder",type=Path)
    build.add_argument("--cuda",action="store_true")
    test = modes.add_parser("test")
    test.add_argument("paths",nargs="+",type=Path)
    test.add_argument("--out",type=Path,required=True)
    options = parser.parse_args()
    if options.command=="prepare":
        prepare(options.folder,options.cuda)
    else:
        execute(options.paths,options.out)
