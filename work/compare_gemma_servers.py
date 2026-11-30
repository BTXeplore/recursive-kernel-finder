import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import requests
from bench_cross_engine import PROMPTS, OUTPUT_TOKENS, run


ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
GEMMA = ROOT / "outputs/Gemma-4-12B"
SGL = ROOT / "outputs/SGLang"
CT = SGL / "gemma-4-12b"
IMAGE = "sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f"
SG_CONTAINER = "codex-gemma-sglang-benchmark"
DAILY_SG = "codex-sglang-local"
DAILY_LLAMA = [sys.executable, str(GEMMA / "local_chat.py")]
RESULTS = ROOT / "outputs/Gemma-AB"
HIDDEN = subprocess.CREATE_NO_WINDOW


def command(*args, check=True):
    return subprocess.run(args, check=check, text=True, encoding="utf-8", errors="replace",
                          capture_output=True, creationflags=HIDDEN)


def save(name, entry):
    (RESULTS / (name + ".json")).write_text(json.dumps(entry, ensure_ascii=False,indent=2)+"\n",
                                            encoding="utf-8")


def running(container):
    return command("docker","inspect","-f","{{.State.Running}}",container,check=False).stdout.strip()=="true"


def wait_for(base, alive, seconds=360):
    cutoff=time.monotonic()+seconds
    while time.monotonic()<cutoff:
        if not alive(): raise RuntimeError(f"Engine exited while starting {base}")
        try:
            if requests.get(base+"/health",timeout=3).ok: return
        except requests.RequestException:
            pass
        time.sleep(3)
    raise TimeoutError(f"Engine health timed out at {base}")


def memory():
    return command("nvidia-smi","--query-gpu=memory.used,memory.free","--format=csv,noheader,nounits").stdout.strip()


def llama(mtp=False):
    port = 18137
    name = "llama-mtp" if mtp else "llama"
    runtime=GEMMA/"runtime"
    args=[str(runtime/"llama-server.exe"),"-m",str(GEMMA/"models/gemma-4-12b-it-qat-q4_0.gguf"),
          "--host","127.0.0.1","--port",str(port),"--alias","gemma-test","-ngl","all",
          "-np","4","-c","4096","-fa","on","-b","512","-ub","256","-t","8","--cache-ram","0",
          "--no-cache-prompt","--reasoning","off"]
    if mtp:
        args += ["--model-draft",str(GEMMA/"models/mtp-gemma-4-12b-it-Q8_0.gguf"),"--spec-type","draft-mtp",
                 "--spec-draft-n-max","3","--spec-draft-backend-sampling","--backend-sampling"]
    else:
        args += ["--spec-type","none"]
    with (WORK/(name+"-ab.log")).open("wb") as log:
        proc=subprocess.Popen(args,cwd=runtime,stdout=log,stderr=subprocess.STDOUT,creationflags=HIDDEN)
        try:
            base=f"http://127.0.0.1:{port}"
            wait_for(base,lambda:proc.poll() is None)
            print(name,"ready",memory(),flush=True)
            values=run(base,"gemma-test","llama",[1,2,4])
            save(name,{"engine":name,"model":"Gemma 4 12B IT QAT Q4_0 GGUF",
                       "context_total":4096,"slots":4,"settled_vram_used_free_MiB":memory(),
                       "output_limit":OUTPUT_TOKENS,"prompts":PROMPTS,"concurrency":values})
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=12)


def sglang(offload, graph=True, auto_kv=False):
    port = 18138
    existing=command("docker","inspect","-f","{{json .Config.Labels}}",SG_CONTAINER,check=False)
    if existing.returncode == 0:
        labels=json.loads(existing.stdout)
        if not labels or labels.get("codex.scope")!="gemma-ab":
            raise RuntimeError("Existing SGLang benchmark container belongs to another service")
        command("docker","rm","-f",SG_CONTAINER)
    cli=["docker","run","-d","--name",SG_CONTAINER,"--label","codex.scope=gemma-ab","--gpus","all",
         "--shm-size","2g","--publish",f"127.0.0.1:{port}:30000",
         "--mount",f"type=bind,src={CT},dst=/model,readonly",
         "--mount","type=volume,src=codex-gemma-ab-jit-sm89,dst=/root/.cache/sglang",
         "--mount",f"type=bind,src={WORK / 'gemma-sglang-config.json'},dst=/model/config.json,readonly","--env","HF_HUB_OFFLINE=1",
         "--env","TRANSFORMERS_OFFLINE=1","--entrypoint","python3",IMAGE,"-m","sglang.launch_server",
         "--model-path","/model","--served-model-name","gemma-test","--host","0.0.0.0","--port","30000",
         "--context-length","1024","--max-total-tokens","2048" if auto_kv else "4096",
         "--chunked-prefill-size","512","--mem-fraction-static","0.94","--attention-backend","triton",
         "--cuda-graph-backend-prefill","disabled","--sampling-backend","pytorch","--disable-radix-cache"]
    if graph: cli += ["--cuda-graph-max-bs-decode","4"]
    else: cli += ["--cuda-graph-backend-decode","disabled"]
    if offload: cli += ["--cpu-offload-gb",str(offload)]
    if auto_kv: cli += ["--swa-full-tokens-ratio","1.0"]
    else: cli += ["--max-running-requests","4"]
    config = json.loads((CT/"config.json").read_text(encoding="utf-8"))
    # This SGLang build reads the projection input width from output_proj_dims.
    # The official Unified checkpoint specifies that width as audio_embed_dim.
    config["audio_config"]["output_proj_dims"] = config["audio_config"]["audio_embed_dim"]
    (WORK/"gemma-sglang-config.json").write_text(json.dumps(config),encoding="utf-8")
    command(*cli)
    try:
        base=f"http://127.0.0.1:{port}"
        wait_for(base,lambda:running(SG_CONTAINER),seconds=1800)
        print("sglang ready",memory(),"offload",offload,"CUDA graph",graph,flush=True)
        response = requests.post(base+"/v1/chat/completions", json={
            "model":"gemma-test","messages":[{"role":"user","content":"Return only the decimal integer equal to 17 times 4."}],
            "temperature":0,"max_tokens":20,"chat_template_kwargs":{"enable_thinking":False}},timeout=180)
        response.raise_for_status()
        smoke = response.json()["choices"][0]["message"]["content"]
        if "68" not in smoke:
            raise RuntimeError(f"Unexpected smoke-test answer: {smoke!r}")
        values=run(base,"gemma-test","sglang",[1,2,4])
        save("sglang",{"engine":"sglang 0.5.23","model":"Gemma 4 12B IT QAT W4A16 compressed tensors",
                       "context_per_request":1024,"total_kv_token_cap":2048 if auto_kv else 4096,"cuda_graph_decode":graph,
                       "cpu_offload_gb":offload,"automatic_request_cap":auto_kv,"smoke_answer":smoke,
                       "settled_vram_used_free_MiB":memory(),"output_limit":OUTPUT_TOKENS,
                       "prompts":PROMPTS,"concurrency":values})
    finally:
        suffix="-auto" if auto_kv else ""
        log=WORK/f"sglang-ab-offload-{offload}-graph-{graph}{suffix}.log"
        try:
            records=command("docker","logs",SG_CONTAINER,check=False)
            log.write_text(records.stdout+"\n"+records.stderr,encoding="utf-8")
        finally:
            if running(SG_CONTAINER): command("docker","stop","-t","8",SG_CONTAINER,check=False)
        print("SGLang log",log,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--engine",choices=("llama","sglang","both"),default="both")
    parser.add_argument("--auto-kv",action=argparse.BooleanOptionalAction,default=True)
    args=parser.parse_args()
    if args.engine != "llama" and (CT/"model.safetensors").stat().st_size!=10264229896:
        raise RuntimeError("SGLang Gemma weights are incomplete")
    RESULTS.mkdir(exist_ok=True)
    restore_llama=command(*DAILY_LLAMA,"status").stdout.strip().startswith("http://")
    restore_sglang=running(DAILY_SG)
    try:
        if restore_llama: command(*DAILY_LLAMA,"stop")
        if restore_sglang: command("docker","stop","-t","8",DAILY_SG)
        if args.engine in ("llama","both"):
            llama()
            llama(mtp=True)
        if args.engine in ("sglang","both"):
            failures=[]
            for offload, graph in ((0,True),(0,False),(2,False)):
                try:
                    sglang(offload,graph,auto_kv=args.auto_kv)
                    break
                except (RuntimeError,TimeoutError,requests.RequestException) as exc:
                    print(f"sglang attempt offload={offload} graph={graph} {exc}",flush=True)
                    failures.append(str(exc))
            else: raise RuntimeError(f"All SGLang configurations failed: {failures}")
    finally:
        try:
            if restore_sglang:
                command("docker","start",DAILY_SG)
                wait_for("http://127.0.0.1:30000",lambda:running(DAILY_SG),seconds=600)
                print("Restored",DAILY_SG,flush=True)
        finally:
            if restore_llama:
                print(command(*DAILY_LLAMA,"start").stdout.strip(),flush=True)
