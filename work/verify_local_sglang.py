from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

import requests


base = "http://127.0.0.1:30000"
model = "qwen2.5-1.5b-local"
for attempt in range(180):
    try:
        if requests.get(base + "/health", timeout=2).ok:
            break
    except requests.RequestException:
        pass
    time.sleep(2)
else:
    raise RuntimeError("SGLang health endpoint did not become ready")

models = requests.get(base + "/v1/models", timeout=10)
models.raise_for_status()
assert model in [item["id"] for item in models.json()["data"]]


def chat(question, expected):
    response = requests.post(base + "/v1/chat/completions", json={
        "model": model,
        "messages": [{"role": "user", "content": question}],
        "temperature": 0,
        "max_tokens": 40,
    }, timeout=60)
    response.raise_for_status()
    body = response.json()
    answer = body["choices"][0]["message"]["content"]
    assert expected in answer, answer
    return {"prompt": question, "answer": answer, "usage": body["usage"]}


with ThreadPoolExecutor(max_workers=2) as pool:
    responses = [
        pool.submit(chat, "7 乘以 8 等于多少？请只输出数字。", "56"),
        pool.submit(chat, "中国的首都是哪里？请只写城市名称。", "北京"),
    ]
    results = [response.result() for response in responses]
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.free",
                               "--format=csv,noheader,nounits"], text=True).strip()
parts = [int(part) for part in gpu.split(",")]
report = {"api_base": base + "/v1", "sglang": "0.5.23", "model": model,
          "context_length": 4096, "requests_sent_concurrently": 2, "results": results,
          "total_vram_reported_used_MiB":parts[0], "vram_reported_free_MiB":parts[1]}
Path("outputs/SGLang/verification.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=True))
