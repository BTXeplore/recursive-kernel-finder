import json
import os
import random
import socket
import statistics
import subprocess
import time
from pathlib import Path

import requests

root = Path("outputs/Gemma-4-12B").resolve()
runtime = root / "runtime"
model = root / "models/gemma-4-12b-it-qat-q4_0.gguf"
assistant = root / "models/mtp-gemma-4-12b-it-Q8_0.gguf"
logs = Path("work/local-gemma-logs").resolve()
logs.mkdir(exist_ok=True)
prompts = [
    "你是一位物理老师。用中文讲清楚为什么自行车在转弯时需要倾斜，再举两个日常例子。",
    "给我写一个 Python 生成器，按大小分批读取迭代器，包含边界检查、完整代码和两个例子。",
    "请逐项比较归并排序、快速排序和堆排序的时间、空间和稳定性，用中文详细解释原因。",
]
common = ["-m", str(model), "-ngl", "all", "-fa", "on", "-c", "8192", "-np", "1",
          "-b", "512", "-ub", "256", "-t", "8", "--host", "127.0.0.1",
          "--alias", "Gemma-4-12B-local", "--cache-ram", "256"]


def cfg(spec):
    if spec == "gpu-sampler":
        return ["--backend-sampling"]
    if spec == "baseline":
        return []
    fields=spec.removeprefix("mtp").split("-")
    flags=["--model-draft",str(assistant),"--spec-type","draft-mtp","--spec-draft-n-max",fields[0],
           "--spec-draft-backend-sampling"]
    for field in fields[1:]:
        if field=="gpu": flags.append("--backend-sampling")
        else: flags.extend(["--spec-draft-p-min",str(float(field)/100)])
    return flags


def bench(name):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd=[str(runtime/"llama-server.exe"),*common,"--port",str(port),*cfg(name)]
    with (logs/f"{name}.log").open("wb") as log:
        p=subprocess.Popen(cmd,cwd=runtime,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline=time.monotonic()+140
            while time.monotonic()<deadline:
                if p.poll() is not None: raise RuntimeError(f"Server exited {p.returncode}")
                try:
                    if requests.get(url+"/health",timeout=1).ok: break
                except requests.RequestException: pass
                time.sleep(.4)
            else: raise TimeoutError("Load timed out")
            gpu = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,memory.free","--format=csv,noheader,nounits"],text=True).strip()
            rendered=[]
            for prompt in prompts:
                resp=requests.post(url+"/apply-template",json={"messages":[{"role":"user","content":prompt}],
                                      "chat_template_kwargs":{"enable_thinking":False}},timeout=12)
                resp.raise_for_status()
                rendered.append(resp.json()["prompt"])
            (logs / "templates.json").write_text(json.dumps(rendered,ensure_ascii=False,indent=2),encoding="utf-8")
            def call(which, n):
                wall=time.perf_counter()
                resp=requests.post(url+"/completion",json={"prompt":rendered[which],"n_predict":n,"temperature":0,
                    "seed":234,"cache_prompt":False,"ignore_eos":True,"return_tokens":True},timeout=90)
                resp.raise_for_status()
                row=resp.json()
                return {"prompt_index":which,"wall_s":time.perf_counter()-wall,"timings":row["timings"],
                        "tokens":row.get("tokens",[]),"text":row["content"],"predicted":row["tokens_predicted"]}
            call(0,12)
            values=[]
            for rep in range(3):
                order=list(range(len(prompts))); random.Random(2026+rep).shuffle(order)
                for which in order:
                    values.append(call(which,96))
            rate=statistics.median(x["timings"]["predicted_per_second"] for x in values)
            print(name,gpu,round(rate,2),flush=True)
            return {"name":name,"resident_used_free_MiB":gpu,"median_decode_tok_s":rate,"runs":values}
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=12)


if __name__ == "__main__":
    import sys
    for name in (sys.argv[1:] or ["baseline","mtp2","mtp4","mtp6","gpu-sampler"]):
        try:
            result=bench(name)
            (logs/f"{name}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        except Exception as exc:
            print(name,str(exc),flush=True)
