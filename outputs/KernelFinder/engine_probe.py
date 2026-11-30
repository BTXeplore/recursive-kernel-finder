"""Paired whole-model checks using separate llama.cpp server processes."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import socket
import statistics
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen

PROMPTS = ["用一个例子解释归并排序为什么稳定。", "举例解释自行车转弯时的向心力。", "用 Python 写出一个保留顺序的去重函数。"]
SWITCHES = {
    "native_fusion": ({"GGML_CUDA_DISABLE_FUSION":"1"}, {}),
    "graph_opt": ({}, {"GGML_CUDA_GRAPH_OPT":"1"}),
}


def bind_lifetime(proc):
    # Closing the controller's last handle kills its private benchmark server,
    # including when Windows terminates the controller between measurements.
    if os.name != "nt": return None
    import ctypes as ct
    from ctypes import wintypes as w
    class Basic(ct.Structure):
        _fields_ = [("user_time",ct.c_int64),("job_time",ct.c_int64),("flags",w.DWORD),
                    ("min_ws",ct.c_size_t),("max_ws",ct.c_size_t),("active",w.DWORD),
                    ("affinity",ct.c_size_t),("priority",w.DWORD),("scheduling",w.DWORD)]
    class Extended(ct.Structure):
        _fields_ = [("basic",Basic),("io",ct.c_uint64*6),("limits",ct.c_size_t*4)]
    api = ct.WinDLL("kernel32",use_last_error=True)
    api.CreateJobObjectW.argtypes,api.CreateJobObjectW.restype = [ct.c_void_p,w.LPCWSTR],w.HANDLE
    api.SetInformationJobObject.argtypes = [w.HANDLE,ct.c_int,ct.c_void_p,w.DWORD]
    api.AssignProcessToJobObject.argtypes = [w.HANDLE,w.HANDLE]
    api.CloseHandle.argtypes = [w.HANDLE]
    job = api.CreateJobObjectW(None,None)
    if not job: raise ct.WinError(ct.get_last_error())
    limits = Extended()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (api.SetInformationJobObject(job,9,ct.byref(limits),ct.sizeof(limits))
            and api.AssignProcessToJobObject(job,int(proc._handle))):
        error = ct.get_last_error()
        api.CloseHandle(job)
        raise ct.WinError(error)
    return lambda: api.CloseHandle(job)


def http(url, body=None, timeout=90):
    payload = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    req = Request(url, data=payload, headers={"Content-Type":"application/json"})
    with urlopen(req,timeout=timeout) as response:
        return json.load(response)


@contextmanager
def server(engine, overrides):
    exe = Path(engine["exe"])
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port = s.getsockname()[1]
    args = [str(exe),"-m",engine["gguf"],"-ngl","all","--fit","off","-c","1024","-np","1",
            "-fa","on","--spec-type","none","--reasoning","off","--cache-ram","0","--no-cache-prompt",
            "--host","127.0.0.1","--port",str(port)]
    env = dict(os.environ)
    for key in ("GGML_CUDA_DISABLE_FUSION","GGML_CUDA_GRAPH_OPT","GGML_CUDA_DISABLE_GRAPHS"):
        env.pop(key,None)
    env.update(overrides)
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(args,cwd=exe.parent,env=env,stdin=subprocess.DEVNULL,stdout=log,
                                stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        release = None
        try:
            release = bind_lifetime(proc)
            deadline = time.monotonic()+150
            while time.monotonic()<deadline:
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read()[-2500:].decode(errors="replace"))
                try:
                    if http(url+"/health",timeout=2).get("status") == "ok": break
                except OSError:
                    pass
                time.sleep(.35)
            else: raise TimeoutError("llama-server initialization exceeded 150 seconds")
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if release: release()


def sample(url, prompt, count):
    start = time.perf_counter()
    row = http(url+"/completion",{"prompt":prompt,"n_predict":count,"temperature":0,
               "return_tokens":True,"ignore_eos":True,"cache_prompt":False,"seed":12})
    elapsed = time.perf_counter()-start
    tokens = row["tokens"]
    if len(tokens)!=count or not all(isinstance(t,int) for t in tokens):
        raise ValueError("Incomplete token oracle from engine")
    return {"tokens":tokens,"wall_s":elapsed,"decode_tok_s":row["timings"]["predicted_per_second"],
            "prompt_eval_tokens":row["timings"]["prompt_n"]}


def benchmark(engine, name, alternate=None):
    baseline, candidate = ({}, {}) if alternate else SWITCHES[name]
    blocks = []
    for i, (variant, switches) in enumerate([("reference",baseline),("candidate",candidate),
                                             ("candidate",candidate),("reference",baseline)]):
        binary = alternate if alternate and variant=="candidate" else engine
        with server(binary,switches) as url:
            prompts = [http(url+"/apply-template",{"messages":[{"role":"user","content":p}],
                         "chat_template_kwargs":{"enable_thinking":False}})["prompt"] for p in PROMPTS]
            sample(url,prompts[0],12)
            order = list(range(len(prompts)))
            random.Random(2026+i//2).shuffle(order)
            rows = {str(j):sample(url,prompts[j],64) for j in order}
            blocks.append({"variant":variant,"env":switches,"samples":rows})
    gains, matches, total = [], 0, 0
    for r,c in [(blocks[0],blocks[1]),(blocks[3],blocks[2])]:
        for idx, ref in r["samples"].items():
            alt = c["samples"][idx]
            matches += sum(a==b for a,b in zip(ref["tokens"],alt["tokens"]))
            total += len(ref["tokens"])
            gains.append(100*(alt["decode_tok_s"]/ref["decode_tok_s"]-1))
    gain = statistics.median(gains)
    decision = "inconclusive"
    if matches != total: decision = "token_mismatch"
    elif min(gains)>0 and gain>=3: decision = "engine_gain"
    elif max(gains)<0 and gain<=-3: decision = "engine_regression"
    rates = {v:statistics.median(x["decode_tok_s"] for block in blocks if block["variant"]==v
                                  for x in block["samples"].values()) for v in ["reference","candidate"]}
    return {"switch":name,"decision":decision,"gain_pct":gain,"pair_gains_pct":gains,
            "token_matches":matches,"token_total":total,"median_decode_tok_s":rates,
            "order":"ABBA, fresh process per block","prompts":PROMPTS,"blocks":blocks,
            "reference_exe":engine["exe"],"candidate_exe":(alternate or engine)["exe"]}
