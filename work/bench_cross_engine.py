import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import statistics
import time
from pathlib import Path

import requests


PROMPTS = [
    "用中文解释自行车转弯为什么需要向内倾斜。举两个现实例子，最后总结常见误区。",
    "用 Python 写一个把任意可迭代对象分块读取的生成器，解释边界检查并举三个例子。",
    "比较归并排序、快速排序和堆排序，讲解最好、平均、最坏时间复杂度和稳定性。",
    "你是编译器工程师。用一个具体例子解释有界缓冲区如何破坏流水线的并行性。",
]
OUTPUT_TOKENS = 96


def request(base, model, engine, prompt, marker, length=OUTPUT_TOKENS):
    # Put the varying marker before the bulk of each prompt so warm requests
    # cannot serve from a previously measured long prefix.
    instruction = f"测量编号 {marker}。请用至少三百字回答，忽略编号。\n{prompt}"
    if engine == "llama":
        # The b12774 tokenizer adds BOS. The template for native Gemma 4 is
        # shared by the two official exporters.
        completion = f"<|turn>user\n{instruction}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        body = {"prompt":completion, "cache_prompt":False}
    else:
        body = {"messages":[{"role":"user","content":instruction}],
                "chat_template_kwargs":{"enable_thinking":False}}
    body.update({"model":model,"max_tokens":length,"temperature":0,"ignore_eos":True,
                 "stream":True,"stream_options":{"include_usage":True}})
    start = time.perf_counter()
    first = None
    final_usage = None
    with requests.post(base + ("/v1/completions" if engine == "llama" else "/v1/chat/completions"),
                       json=body,stream=True,timeout=(3,180)) as response:
        if not response.ok:
            raise RuntimeError(f"{response.status_code}: {response.text[:900]}")
        for raw in response.iter_lines():
            if not raw.startswith(b"data:"): continue
            data = raw[5:].strip()
            if data == b"[DONE]": break
            row = json.loads(data)
            if row.get("error"): raise RuntimeError(row["error"])
            if row.get("usage"): final_usage = row["usage"]
            for c in row.get("choices") or []:
                if (c.get("text") or c.get("delta",{}).get("content")) and first is None:
                    first = time.perf_counter()
    end = time.perf_counter()
    if first is None or final_usage is None:
        raise RuntimeError(f"Incomplete SSE response: first text {first}, usage {final_usage}")
    return {"ttft_s":first-start,"wall_s":end-start,"prompt_tokens":final_usage["prompt_tokens"],
            "completion_tokens":final_usage["completion_tokens"],
            "decode_tok_s":(final_usage["completion_tokens"]-1)/max(0.0001,end-first)}


def run(base, model, engine, sizes):
    request(base,model,engine,PROMPTS[0],"warm",48)
    results = {}
    for n in sizes:
        with ThreadPoolExecutor(max_workers=n) as pool:
            runs = []
            for trial in range(3):
                start = time.perf_counter()
                futures = [pool.submit(request,base,model,engine,PROMPTS[(i+trial)%4],
                                       f"{n}-{trial}-{i:02d}") for i in range(n)]
                rows = [f.result() for f in futures]
                wall = time.perf_counter()-start
                runs.append({"requests":rows,"total_wall_s":wall,
                             "aggregate_tok_s":sum(x["completion_tokens"] for x in rows)/wall})
        rows = [row for trial in runs for row in trial["requests"]]
        summary = {"median_ttft_ms":1000*statistics.median(x["ttft_s"] for x in rows),
                   "median_decode_tok_s":statistics.median(x["decode_tok_s"] for x in rows),
                   "median_aggregate_tok_s":statistics.median(x["aggregate_tok_s"] for x in runs),
                   "prompt_token_range":[min(x["prompt_tokens"] for x in rows),max(x["prompt_tokens"] for x in rows)],
                   "completion_token_range":[min(x["completion_tokens"] for x in rows),
                                             max(x["completion_tokens"] for x in rows)],"trials":runs}
        results[str(n)] = summary
        print(n,{k:round(v,2) if isinstance(v,float) else v for k,v in summary.items() if k!="trials"},flush=True)
    return results


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("engine",choices=("llama","sglang"))
    p.add_argument("port",type=int)
    p.add_argument("model")
    p.add_argument("output",type=Path)
    p.add_argument("--concurrency",nargs="+",type=int,default=[1,2,4])
    args=p.parse_args()
    values=run(f"http://127.0.0.1:{args.port}",args.model,args.engine,args.concurrency)
    args.output.write_text(json.dumps({"engine":args.engine,"prompts":PROMPTS,"output_token_limit":OUTPUT_TOKENS,
                                       "concurrency":values},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
