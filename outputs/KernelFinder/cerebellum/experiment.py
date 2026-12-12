"""Paired, single-launch word benchmark with direct and integer controls.

Only generated source is compiled. Loading arbitrary submitted binaries is not
an agent primitive. The AI receives a small replay of this fixed experiment.
"""
import argparse
from contextlib import ExitStack
import ctypes
import json
from pathlib import Path
from random import Random
import subprocess

import numpy as np

from instruction_lab.consumer import ascend, bench, ptx
from instruction_lab.consumer.discover import target, MISSING, decode
from instruction_lab.consumer.synthesis import compile_bank
from instruction_lab.consumer.word import word_program
from .feedback import archive, digest, inspect_object

N, DEPTH = 4096, 64
KEY = 15
ROW = target(KEY)
SEEDS = (1009,3011,5011)
REPEATS = 31


def sources(target_name):
    # Exact and word variants always use the same input order and output ABI.
    _,_,table = compile_bank()
    fs = table[KEY]
    plans = {"direct":decode(KEY,MISSING),"integer":fs,"word":word_program(ROW,fs)}
    if target_name=="ascend_910b1":
        return {k:ascend.emit(v,ROW,N,DEPTH) for k,v in plans.items()}
    if target_name!="nvidia_sm89":
        raise ValueError("unknown target")
    return {**{k:bench.emit(v,ROW) for k,v in plans.items()},"ptx":ptx.emit(plans["word"],ROW)}


def write(path, text):
    path.write_bytes(text.encode())


def collect(folder, obj, chip, symbol, tools, **launch):
    receipt,dump = inspect_object(obj,chip,symbol,tools=tools,**launch)
    archive(folder,receipt,dump)
    return receipt["object_sha256"]


def cuda(root, tools):
    import cupy as cp
    from instruction_lab.driver import GPU
    chip = "nvidia_sm89"
    paths,records = {},{}
    with ExitStack() as resources:
        gpu = GPU(resources,0)
        if gpu.arch!="sm_89":
            raise ValueError("expected SM89")
        for tag,src in sources(chip).items():
            program = root/(tag+".ptx")
            if tag=="ptx":
                write(program,src)
            else:
                nv = cp.cuda.nvrtc
                handle = nv.createProgram(src,"program.cu",(),())
                try:
                    nv.compileProgram(handle,("--gpu-architecture=sm_89","--std=c++17"))
                    program.write_bytes(nv.getPTX(handle))
                finally:
                    nv.destroyProgram(handle)
            gpu.assemble(program)
            paths[tag] = program.with_suffix(".cubin")
            records[tag] = dict(source_sha256=digest(src),ptx_sha256=digest(program.read_bytes()))
    functions = {}
    for tag,obj in paths.items():
        binary_hash = collect(root/tag,obj,chip,"run",tools,cta_threads=128,fast_bytes=0)
        fn = cp.RawModule(path=str(obj)).get_function("run")
        if digest(obj.read_bytes())!=binary_hash or fn.attributes["shared_size_bytes"]!=0:
            raise ValueError("module or static shared size changed")
        records[tag].update(loaded_sha256=binary_hash,driver_registers=fn.attributes["num_regs"])
        functions[tag] = fn
    device = dict(chip=chip, name=gpu.name, driver=gpu.driver_version,
                  nvrtc=cp.cuda.nvrtc.getVersion(),cupy=cp.__version__,block=128)

    def prepare(data,expected):
        inp = cp.asarray(data)
        out = {k:cp.empty((2,N),cp.uint32) for k in functions}
        start,end = cp.cuda.Event(),cp.cuda.Event()

        def call(tag):
            functions[tag](((N+127)//128,),(128,),(inp,out[tag],np.uint32(N),np.uint32(DEPTH)))

        def check():
            np.testing.assert_array_equal(inp.get(),data)
            for buf in out.values():
                np.testing.assert_array_equal(buf.get(),expected)

        def timed(tag):
            start.record()
            call(tag)
            end.record()
            end.synchronize()
            return cp.cuda.get_elapsed_time(start,end)*1000

        return call,check,timed
    return device,records,prepare


def aicore(root,tools):
    import torch
    import torch_npu
    chip = "ascend_910b1"
    device = dict(chip=chip,name=torch.npu.get_device_name(0),torch=torch.__version__,
                  torch_npu=torch_npu.__version__,arch="dav-2201")
    if "910B1" not in device["name"]:
        raise ValueError("expected Ascend 910B1")
    records,functions = {},{}
    stream = torch.npu.current_stream()
    flags = ["bisheng","-O2","-std=c++17","-xasc","--npu-arch=dav-2201",
             "-fPIC","-I/usr/local/Ascend/cann/include"]
    for tag,src in sources(chip).items():
        program,obj,so = [root/(tag+suffix) for suffix in (".asc",".o",".so")]
        write(program,src)
        subprocess.run([*flags,"--cce-aicore-only","-c",program,"-o",obj],check=True)
        subprocess.run([*flags,"-shared","-L/usr/local/Ascend/cann/lib64",
                        "-lascendc_runtime","-lruntime","-lascendcl",program,"-o",so],check=True)
        module = so.read_bytes()
        blob = obj.read_bytes()
        if module.count(blob)!=1:
            raise ValueError("cannot bind the disassembled AI Core object to the loaded library")
        object_hash = collect(root/tag,obj,chip,"word_readout",tools)
        if digest(blob)!=object_hash:
            raise ValueError("device object changed")
        run = ctypes.CDLL(str(so.resolve())).rkf_run
        run.restype = None
        run.argtypes = [ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p]
        if so.read_bytes()!=module:
            raise ValueError("module changed")
        functions[tag] = run
        records[tag] = dict(source_sha256=digest(src),loaded_sha256=digest(module),
                            embedded_sha256=object_hash,embedded_offset=module.index(blob))
    def prepare(data,expected):
        inp = torch.from_numpy(data.view(np.int32)).to("npu")
        out = {k:torch.empty((2,N),device="npu",dtype=torch.int32) for k in functions}
        args = {k:(ctypes.c_void_p*2)(inp.data_ptr(),buf.data_ptr()) for k,buf in out.items()}
        start,end = [torch.npu.Event(enable_timing=True) for _ in range(2)]

        def call(tag):
            functions[tag](args[tag],stream.npu_stream)

        def check():
            stream.synchronize()
            np.testing.assert_array_equal(inp.cpu().numpy().view(np.uint32),data)
            for buf in out.values():
                np.testing.assert_array_equal(buf.cpu().numpy().view(np.uint32),expected)

        def timed(tag):
            start.record(stream)
            call(tag)
            end.record(stream)
            end.synchronize()
            return start.elapsed_time(end)*1000

        return call,check,timed
    return device,records,prepare


def measure(root, backend, tools=None):
    root.mkdir(parents=True,exist_ok=False)
    device,records,prepare = backend(root,tools)
    trials = []
    for seed in SEEDS:
        data = np.random.default_rng(seed).integers(0,2**32,(DEPTH,4,N),dtype=np.uint32)
        expected = bench.check_numpy(data,ROW)
        call,check,timed = prepare(data,expected)
        names = list(records)
        for tag in names:
            for _ in range(10):
                call(tag)
        check()
        rng = Random(seed)
        samples = {k:[] for k in names}
        order = []
        for _ in range(REPEATS):
            rng.shuffle(names)
            order.append(names[:])
            for tag in names:
                samples[tag].append(timed(tag))
        check()
        trials.append(dict(seed=seed,order=order,samples_us=samples,input_sha256=digest(data.tobytes()),
                           output_sha256=digest(expected.tobytes()),checked_before_and_after=True))
    result = dict(schema="rkf.paired.v1", device=device, objects=records, key=KEY,
                  input_shape=[DEPTH,4,N], boundary="single_device_event", warmup=10, trials=trials)
    write(root/"study.json",json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device",choices=("cuda","aicore"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--tools",type=Path)
    args = parser.parse_args()
    measure(args.out, {"cuda":cuda,"aicore":aicore}[args.device],args.tools)
