"""Run trusted generated kernels on SM89. The AI service never calls this driver."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

from .algebra import plan
from .cuda import emit, schedules
from .policy import (ARCHIVE, CASES, FRESH, TRAIN, TEST, WARM, REPEATS, ROUNDS, digest,
                     learn, protocol, recommend, report)


def fixture(readers, batch, seed):
    """Independent schoolbook contraction, including arbitrary signed readers."""
    n = len(readers[0])
    a, b = np.random.default_rng(seed).integers(0, 2**32, (2, batch, n), dtype=np.uint32)
    a[0] = 0
    b[0] = 0
    a[0, 0], b[0, 0] = 1, 1 << 31
    a[1] = b[1] = 0xffffffff
    c = np.zeros_like(a)
    indices = np.arange(n)
    for i in range(n):
        c += a[:, i:i+1]*b[:, indices ^ i]
    expected = c @ np.asarray(readers, dtype=np.int64).astype(np.uint32).T
    return a, b, expected


def compile_all(p, directory, tools):
    import cupy as cp
    from cerebellum.feedback import inspect_object
    from ..driver import GPU

    nv = cp.cuda.nvrtc
    sources = {emit(p, s) for s in schedules(p)}
    binaries = {}
    with ExitStack() as resources:
        gpu = GPU(resources, 0)
        if gpu.arch != "sm_89":
            raise RuntimeError("expected SM89")
        for source in sorted(sources):
            key = digest(source.encode())
            target = directory/(key+".ptx")
            handle = nv.createProgram(source, "program.cu", (), ())
            try:
                nv.compileProgram(handle, ("--gpu-architecture=sm_89", "--std=c++17"))
                target.write_bytes(nv.getPTX(handle))
            finally:
                nv.destroyProgram(handle)
            gpu.assemble(target)
            binaries[key] = target.with_suffix(".cubin")
    objects, loaded = {}, {}
    for key, path in binaries.items():
        rec, _ = inspect_object(path, "nvidia_sm89", "run", tools=tools)
        fn = cp.RawModule(path=str(path)).get_function("run")
        if (rec["object_sha256"] != digest(path.read_bytes()) or
                rec["static"]["registers"] != fn.attributes["num_regs"]):
            raise ValueError("object changed or register mismatch")
        objects[key] = dict(cubin=rec["object_sha256"], assembly=rec["assembly_sha256"],
                            registers=rec["static"]["registers"],
                            instructions=rec["static"]["instructions"], local_ops=rec["static"]["local_ops"])
        loaded[key] = fn
    device = dict(name=gpu.name, arch=gpu.arch, driver=gpu.driver_version, nvrtc=list(nv.getVersion()),
                  cupy=cp.__version__, objects=objects)
    return device, loaded


def trial(scope, loaded, batch, seed, *, priority=None):
    import cupy as cp

    a, b, expected = fixture(scope["readers"], batch, seed)
    data = [cp.asarray(x) for x in (a, b)]
    keys = list(priority or scope["bank"])
    initial = keys[:]
    out = {k: cp.full(expected.shape, 0xdeadbeef, dtype=cp.uint32) for k in keys}
    graphs = {}
    cp.cuda.get_current_stream().synchronize()
    stream = cp.cuda.Stream(non_blocking=True)

    def check():
        stream.synchronize()
        np.testing.assert_array_equal(data[0].get(), a)
        np.testing.assert_array_equal(data[1].get(), b)
        for name in keys:
            np.testing.assert_array_equal(out[name].get(), expected, err_msg=name)

    with stream:
        for key in initial:
            spec = scope["bank"][key]
            grid = (batch*spec["lanes"] + spec["block"]-1)//spec["block"]
            fn = loaded[spec["source"]]
            args = (*data, out[key], np.uint32(batch))
            for _ in range(WARM):
                fn((grid,), (spec["block"],), args)
            stream.begin_capture()
            for _ in range(REPEATS):
                fn((grid,), (spec["block"],), args)
            graphs[key] = stream.end_capture()
            graphs[key].launch(stream)
        check()
        start, end = cp.cuda.Event(), cp.cuda.Event()
        times = {k: [] for k in keys}
        order, rng = [], Random(seed)
        for _ in range(ROUNDS):
            rng.shuffle(keys)
            order.append(keys[:])
            for name in keys:
                start.record(stream)
                graphs[name].launch(stream)
                end.record(stream)
                end.synchronize()
                times[name].append(cp.cuda.get_elapsed_time(start, end)*1000/REPEATS)
        check()
    return dict(batch=batch, seed=seed, checked=True, us=times,
                order=[[initial.index(k) for k in row] for row in order],
                input_sha256=[digest(t.tobytes()) for t in (a, b)], output_sha256=digest(expected.tobytes()))


def run(name, root, tools):
    readers = CASES[name]
    with TemporaryDirectory() as temp:
        device, loaded = compile_all(plan(readers), Path(temp), tools)
        scope = protocol(readers, device)
        train = [trial(scope, loaded, *task) for task in TRAIN]
        lock = learn(scope, train)
        (root/(name+".lock")).write_text(json.dumps(lock), encoding="utf-8")
        print(name, "locked", lock["first"], lock["control"], flush=True)
        record = dict(scope=scope, train=train, lock=lock,
                      test=[trial(scope, loaded, *task) for task in TEST])
        result = report(record)
        (root/(name+".json")).write_bytes((json.dumps(record, allow_nan=False)+"\n").encode())
        print(name, result["clears_late"], result["clears_cold"], flush=True)


def repeat(name, root, tools):
    record = json.loads((ARCHIVE/(name+".json")).read_bytes())
    report(record)
    lock = record["lock"]
    with TemporaryDirectory() as temp:
        p = plan(CASES[name])
        device, loaded = compile_all(p, Path(temp), tools)
        scope = protocol(CASES[name], device)
        if digest(scope) != lock["scope"]:
            raise ValueError("different device, toolchain or binary. Start a new study")
        priority = recommend(scope, lock)
        data = dict(lock_sha256=digest(lock),
                    trials=[trial(scope, loaded, *task, priority=priority) for task in FRESH])
        (root/(name+"-repeat.json")).write_bytes(
            (json.dumps(data, separators=(",", ":"), allow_nan=False)+"\n").encode())
        print(name, "confirmed scope", priority[0], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tools", type=Path)
    parser.add_argument("--repeat", action="store_true", help="test archived priorities on new batches")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for case in CASES:
        (repeat if args.repeat else run)(case, args.out, args.tools)
