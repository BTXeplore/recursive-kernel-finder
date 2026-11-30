"""Repeat the unanswered question without the original 1536-token limit."""
import json
import time
from pathlib import Path
import requests

logs=Path("work/local-gemma-logs")
original=json.loads((logs/"final-service-check.json").read_text(encoding="utf-8"))
question=original["quality_checks"][1]["question"]
records=[]
for label, temperature, thinking, cap in [("chat defaults",1.0,True,4096),
                                            ("extended greedy",0.0,True,4096),
                                            ("direct greedy",0.0,False,256)]:
    payload={"model":"Gemma-4-12B-local","messages":[{"role":"user","content":question}],
             "temperature":temperature,"seed":7319,"max_tokens":cap,
             "chat_template_kwargs":{"enable_thinking":thinking}}
    start=time.perf_counter()
    response=requests.post(original["url"]+"/v1/chat/completions",json=payload,timeout=210)
    response.raise_for_status()
    result=response.json()
    choice=result["choices"][0]
    records.append({"mode":label,"temperature":temperature,"thinking":thinking,"max_tokens":cap,
                    "answer":choice["message"].get("content"),"finish_reason":choice["finish_reason"],
                    "usage":result["usage"],"wall_s":time.perf_counter()-start,
                    "timings":result.get("timings")})
    (logs/"reasoning-retries.json").write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
    print(label,choice["finish_reason"],str(records[-1]["answer"]).encode("unicode_escape").decode()[:180],
          result["usage"]["completion_tokens"],flush=True)
