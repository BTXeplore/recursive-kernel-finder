import json
import re
import statistics
import subprocess
import threading
from pathlib import Path
from urllib.parse import urljoin

import requests

root = Path("outputs/Gemma-4-12B")
base = json.loads((root / "state/server.json").read_text())["url"]
http = requests.Session()


def post(path, body, timeout=180):
    response = http.post(base + path, json=body, timeout=timeout)
    response.raise_for_status()
    return response.json()


def chat(question, expected, thinking):
    body = {"model":"Gemma-4-12B-local", "messages":[{"role":"user","content":question}],
            "temperature":0, "max_tokens":1536, "chat_template_kwargs":{"enable_thinking":thinking}}
    response = post("/v1/chat/completions",body)
    choice = response["choices"][0]
    message = choice["message"]
    text = message.get("content") or ""
    return {"question":question,"expected":expected,"thinking_requested":thinking,
            "passed":bool(re.search(expected,text)), "answer":text,
            "finish_reason":choice["finish_reason"],"usage":response["usage"]}


checks = [
    ("不放回地从3个红球和2个蓝球里抽两次，恰好一红一蓝的概率是多少？只给最简分数。",r"3\s*/\s*5",True),
    ("三台独立机器依次加工每件零件，各需3、2、3拍。4件完全相同的零件从第0拍开始，可流水，缓冲足够。最早第几拍全部完工？只输出整数。",r"(?<!\d)17(?!\d)",True),
    ("Python 执行 a=[[0]]*3 后再执行 a[1][0]=7。请只输出 a 的最终 JSON。",r"\[\s*\[7\]\s*,\s*\[7\]\s*,\s*\[7\]\s*\]",False),
]
quality = [chat(*test) for test in checks]
ui = http.get(base + "/", timeout=10)
ui.raise_for_status()
assert "html" in ui.headers.get("content-type","") and len(ui.content) > 500, "Missing chat UI HTML"
inventory = http.get(base + "/v1/models",timeout=8).json()
gpu=[]
stop=threading.Event()


def sample_gpu():
    while not stop.is_set():
        out=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,memory.free","--format=csv,noheader,nounits"],
                                    text=True,creationflags=subprocess.CREATE_NO_WINDOW)
        gpu.append([int(x.strip()) for x in out.splitlines()[0].split(",")])
        stop.wait(.15)


def render(text):
    return post("/apply-template",{"messages":[{"role":"user","content":text}],
                                   "chat_template_kwargs":{"enable_thinking":False}})["prompt"]


def long_prompt(n):
    return render("这份档案唯一需要记住的登记编号是 7319。\n" + "温室每日上午记录气温并检查灌溉。\n"*n
                  + "\n请只输出档案开头登记的四位编号。")


lo,hi=1,1500
while lo < hi:
    mid=(lo+hi+1)//2
    ids=post("/tokenize",{"content":long_prompt(mid),"add_special":True,"parse_special":True})["tokens"]
    if len(ids)<=7750: lo=mid
    else: hi=mid-1
probe=long_prompt(lo)
monitor=threading.Thread(target=sample_gpu,daemon=True)
monitor.start()
try:
    result=post("/completion",{"prompt":probe,"temperature":0,"n_predict":32,"cache_prompt":False})
finally:
    stop.set()
    monitor.join(timeout=4)
long_case={"prompt_tokens":result["timings"]["prompt_n"],"timings":result["timings"],
           "answer":result["content"],"needle_found":"7319" in result["content"],
           "total_gpu_used_peak_MiB":max(x[0] for x in gpu),"min_gpu_free_MiB":min(x[1] for x in gpu)}
short=[]
templates=json.loads(Path("work/local-gemma-logs/templates.json").read_text(encoding="utf-8"))
for rep in range(3):
    for i in (2,0,1):
        res=post("/completion",{"prompt":templates[i],"temperature":0,"n_predict":96,"cache_prompt":False,
                                "ignore_eos":True,"return_tokens":True,"seed":234})
        short.append({"prompt_index":i,"timings":res["timings"],"tokens":res["tokens"]})
summary={"url":base,"ui_http_status":ui.status_code,"ui_html_bytes":len(ui.content),
         "advertised_models":[m["id"] for m in inventory["data"]],"quality_checks":quality,
         "long_context":long_case,"final_service_median_decode_tok_s":statistics.median(
             x["timings"]["predicted_per_second"] for x in short),"service_decode_runs":short}
out=Path("work/local-gemma-logs/final-service-check.json")
out.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({k:v for k,v in summary.items() if k not in ("service_decode_runs","quality_checks")},ensure_ascii=True))
print("Quality", [(x["passed"], x["finish_reason"],x["answer"].encode("unicode_escape").decode()[:200]) for x in quality])
