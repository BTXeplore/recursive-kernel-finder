import hashlib
import json
import statistics
import struct
from pathlib import Path

root=Path("outputs/Gemma-4-12B")
logs=Path("work/local-gemma-logs")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def token_digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}i",*ids)).hexdigest()


baseline=read(logs/"baseline.json")
configs=[]
for p in logs.glob("*.json"):
    data=read(p)
    if not isinstance(data,dict) or "median_decode_tok_s" not in data: continue
    rows=[]
    for row, ref in zip(data["runs"],baseline["runs"]):
        assert row["prompt_index"] == ref["prompt_index"] and row["predicted"] == 96
        rows.append({"prompt_index":row["prompt_index"],"wall_s":row["wall_s"],"timings":row["timings"],
                     "token_sha256":token_digest(row["tokens"]),
                     "first_different_token_from_baseline":next((i for i,(a,b) in enumerate(
                         zip(row["tokens"],ref["tokens"])) if a!=b),None)})
    configs.append({"mode":data["name"],"median_decode_tok_s":data["median_decode_tok_s"],
                    "median_wall_s":statistics.median(x["wall_s"] for x in rows),
                    "median_decode_by_prompt":[statistics.median(x["timings"]["predicted_per_second"] for x in rows
                                                                 if x["prompt_index"]==i) for i in range(3)],
                    "resident_total_gpu_used_free_MiB":data["resident_used_free_MiB"],"runs":rows})
configs.sort(key=lambda d:-d["median_decode_tok_s"])
assert len(configs)==14
service=read(logs/"final-service-check.json")
assert service["ui_http_status"]==200 and service["long_context"]["needle_found"]
audit=read(root/"megakernel/validation.json")
assert audit["token_matches"]==audit["token_total"] and all(audit["first_decode_full_vocab_all_close"])
result={
  "local_date":"2026-11-26","machine":{"gpu":"NVIDIA GeForce RTX 4070 Ti","vram_MiB":12282,
  "driver":"596.21","cpu":"Intel Core i5-13600KF","RAM_GiB":31.8},
  "model":{"publisher":"Google","id":"google/gemma-4-12B-it-qat-q4_0-gguf",
           "revision":"29d097773436b69ff9feafd636ab4cf873786537","size_bytes":6975879296,
           "sha256":"93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b",
           "url":"https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf"},
  "drafter":{"id":"unsloth/gemma-4-12b-it-GGUF","revision":"fc034cfff751157913579611efad8462ac1be606",
             "filename":"MTP/mtp-gemma-4-12b-it-Q8_0.gguf","size_bytes":465109248,
             "sha256":"145db9094bc0f85f1701e255a2ed216dcc9800fc8bc8631ad00905b456bd451b"},
  "runtime":{"release":"b12774","commit":"171527522","distribution":"Windows x64 CUDA 12.4",
             "url":"https://github.com/ggml-org/llama.cpp/releases/tag/b12774"},
  "benchmark":{"model_precision":"fixed official QAT Q4_0","one_sequence":True,"context":8192,
               "flash_attention":"on","batch":512,"ubatch":256,"threads":8,"target_tokens":96,
               "prompt_cache":False,"greedy":True,"ignore_eos_for_timing":True,"warmup_tokens":12,
               "prompts":audit["prompts"],"runs_per_prompt":3,
               "metric":"Median of the nine server-reported predicted_per_second values. Wall-clock time is separate.",
               "mode_key":"mtpN = Q8 MTP head, at most N draft tokens. -gpu adds target GPU sampling. -60/-75/-80 set a minimum draft probability of .60/.75/.80. All MTP modes use draft GPU sampling.",
               "configurations":configs,"best_mode":configs[0]["mode"],
               "best_vs_baseline":configs[0]["median_decode_tok_s"]/baseline["median_decode_tok_s"]},
  "service_verification":service,
  "pipeline_question_retries":read(logs/"reasoning-retries.json"),
  "forced_short_thinking_budget_trial":read(logs/"reasoning-budget-check.json"),
  "region_experiment":{"scope":"Only the output projection, softcap and greedy token selection are fused in the custom persistent CUDA kernel. Prefill and all 48 transformer blocks use native llama.cpp.",
                       "runner":"Separate single-sequence C API driver. Alternating ABBA comparison after warmup; excludes prefill.",
                       "median_native_tok_s":statistics.median(audit["native_decode_tok_s"]),
                       "median_region_tok_s":statistics.median(audit["region_megakernel_decode_tok_s"]),
                       "validation":audit},
}
out=root/"benchmarks.json"
out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(out, len(configs), configs[0]["mode"], round(result["benchmark"]["best_vs_baseline"],3))
