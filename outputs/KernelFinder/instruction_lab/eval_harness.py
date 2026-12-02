"""Standardized evaluation & continuous regression harness:
1. Frozen Hugging Face benchmark slices (ARC-Challenge & GSM8K) for OpenAI-compatible local LLMs.
2. Frozen Loop-Depth Reasoning Baseline (2-hop / 4-hop / 6-hop) comparing 1-loop vs 4-loop vs TALA vs FP4-TALA.
3. Dual recursive-PTX megakernel (dual_rmsnorm + GeGLU = 48 calls/forward) end-to-end verification.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from statistics import median
import time
import urllib.request

from .looped_gemma_tala import (
    LaptopThermalGuard,
    LoopedGemmaConfig,
    LoopedGemmaTALA,
    kv_cache_analysis,
    make_multihop_batch,
)
from .torch_bridge import load_dual_rmsnorm_runner, load_geglu_runner


HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE / "benchmarks"
HISTORY_FILE = BENCH_DIR / "bench_history.jsonl"


def fetch_hf_slice(dataset: str, config: str, split: str, length: int, out_file: Path):
    """Download and freeze a deterministic Hugging Face Datasets Server slice (pure stdlib)."""
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset={dataset}&config={config}&split={split}&offset=0&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "recursive-kernel-finder-eval/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    rows = [item["row"] for item in payload.get("rows", [])]
    if len(rows) != length:
        raise ValueError(f"expected {length} rows from {dataset}, got {len(rows)}")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "dataset": dataset,
        "config": config,
        "split": split,
        "count": len(rows),
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
        "rows": rows,
    }
    raw = json.dumps(body, indent=2, ensure_ascii=False) + "\n"
    body["content_sha256"] = sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    out_file.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return body


def append_history(entry: dict, history_path: Path = HISTORY_FILE):
    history_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **entry}
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def _chat_openai(url: str, model: str, prompt: str, max_tokens: int = 256, api_key: str = ""):
    endpoint = url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    text = data["choices"][0]["message"]["content"]
    return text, dt


def eval_openai_arc(url: str, model: str, slice_path: Path, limit: int = None, api_key: str = ""):
    data = json.loads(slice_path.read_text(encoding="utf-8"))
    rows = data["rows"][:limit] if limit else data["rows"]
    correct = 0
    latencies = []
    for row in rows:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        opts = "\n".join(f"{lb}. {tx}" for lb, tx in zip(labels, texts))
        prompt = (
            "Answer the following multiple-choice science question. "
            "Reply with ONLY the single option letter (e.g. A, B, C, or D).\n\n"
            f"Question: {row['question']}\n{opts}\nAnswer:"
        )
        reply, dt = _chat_openai(url, model, prompt, max_tokens=16, api_key=api_key)
        latencies.append(dt)
        m = re.search(r"\b([A-E1-5])\b", reply.strip().upper())
        pred = m.group(1) if m else ""
        if pred == str(row["answerKey"]).strip().upper():
            correct += 1
    acc = correct / len(rows) if rows else 0.0
    summary = {
        "suite": "hf_arc_challenge",
        "model": model,
        "endpoint": url,
        "dataset_sha256": data.get("content_sha256"),
        "count": len(rows),
        "correct": correct,
        "accuracy": round(acc, 4),
        "median_latency_s": round(median(latencies), 3) if latencies else None,
    }
    append_history(summary)
    return summary


def eval_openai_gsm8k(url: str, model: str, slice_path: Path, limit: int = None, api_key: str = ""):
    data = json.loads(slice_path.read_text(encoding="utf-8"))
    rows = data["rows"][:limit] if limit else data["rows"]
    correct = 0
    latencies = []
    for row in rows:
        gold_m = re.search(r"####\s*([-+]?\d[\d,\.]*)", row["answer"])
        gold = gold_m.group(1).replace(",", "") if gold_m else ""
        prompt = (
            "Solve the math problem step by step, then put the final numeric answer "
            "on the last line after '#### '.\n\n"
            f"Question: {row['question']}\n"
        )
        reply, dt = _chat_openai(url, model, prompt, max_tokens=384, api_key=api_key)
        latencies.append(dt)
        nums = re.findall(r"[-+]?\d[\d,\.]*", reply.split("####")[-1] if "####" in reply else reply)
        pred = nums[-1].replace(",", "").rstrip(".") if nums else ""
        if pred == gold:
            correct += 1
    acc = correct / len(rows) if rows else 0.0
    summary = {
        "suite": "hf_gsm8k",
        "model": model,
        "endpoint": url,
        "dataset_sha256": data.get("content_sha256"),
        "count": len(rows),
        "correct": correct,
        "accuracy": round(acc, 4),
        "median_latency_s": round(median(latencies), 3) if latencies else None,
    }
    append_history(summary)
    return summary


def run_loop_depth_baseline(steps=300, batch_size=24, lr=1.5e-3, cooldown_ms=10,
                            max_temp=74, tools_dir=None, out_dir=None):
    """Controlled moderate-load baseline testing whether Looping + TALA + FP4 Base KV gets smarter."""
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = LaptopThermalGuard(max_temp_c=max_temp, cooldown_ms=cooldown_ms)
    guard.sample()

    # Fixed frozen evaluation sets at 2-hop, 4-hop, and 6-hop depths (100% deterministic).
    eval_sets = {}
    for hops in (2, 4, 6):
        ex, ey = make_multihop_batch(64, num_pairs=10, hops=hops, vocab_size=64,
                                     rng=Random(7000 + hops), device=device)
        eval_sets[f"hop{hops}"] = (ex, ey)

    variants = [
        ("gemma_6L_1loop_baseline", LoopedGemmaConfig(
            hidden_size=256, intermediate_size=768, num_heads=4, num_kv_heads=2,
            head_dim=64, num_global_kv_heads=1, global_head_dim=128, sliding_window=32,
            loop_steps=1, use_loop_adapter=False, use_tala=False,
        )),
        ("gemma_6L_4loop_naive_kv", LoopedGemmaConfig(
            hidden_size=256, intermediate_size=768, num_heads=4, num_kv_heads=2,
            head_dim=64, num_global_kv_heads=1, global_head_dim=128, sliding_window=32,
            loop_steps=4, use_loop_adapter=True, use_tala=False,
        )),
        ("gemma_6L_4loop_tala", LoopedGemmaConfig(
            hidden_size=256, intermediate_size=768, num_heads=4, num_kv_heads=2,
            head_dim=64, num_global_kv_heads=1, global_head_dim=128, sliding_window=32,
            loop_steps=4, use_loop_adapter=True, use_tala=True, use_fp4_tala_base=False,
        )),
        ("gemma_6L_4loop_tala_fp4base", LoopedGemmaConfig(
            hidden_size=256, intermediate_size=768, num_heads=4, num_kv_heads=2,
            head_dim=64, num_global_kv_heads=1, global_head_dim=128, sliding_window=32,
            loop_steps=4, use_loop_adapter=True, use_tala=True, use_fp4_tala_base=True,
        )),
    ]

    out_path = Path(out_dir) if out_dir is not None else (BENCH_DIR / "loop-depth-baseline")
    out_path.mkdir(parents=True, exist_ok=True)
    variant_reports = {}
    fp4_tala_model = None
    fp4_tala_cfg = None

    for label, cfg in variants:
        torch.manual_seed(2026)
        model = LoopedGemmaTALA(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
        rng = Random(2026)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            # Curriculum over 2-hop, 4-hop, and 6-hop associative chains.
            hops = (2, 4, 6)[step % 3]
            bx, by = make_multihop_batch(batch_size, num_pairs=10, hops=hops,
                                         vocab_size=cfg.vocab_size, rng=rng, device=device)
            opt.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), by.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            guard.breathe(step)

        elapsed = time.perf_counter() - t0
        model.eval()
        scores = {}
        with torch.no_grad():
            for hkey, (ex, ey) in eval_sets.items():
                elog = model(ex)
                eloss = F.cross_entropy(elog.view(-1, cfg.vocab_size), ey.view(-1), ignore_index=-100).item()
                mask = ey != -100
                preds = elog.argmax(dim=-1)
                all_acc = (preds[mask] == ey[mask]).float().mean().item()
                last_acc = (preds[:, -1] == ey[:, -1]).float().mean().item()
                scores[hkey] = {
                    "eval_loss": round(eloss, 4),
                    "all_hops_acc": round(all_acc, 4),
                    "final_hop_acc": round(last_acc, 4),
                }
        avg_final_acc = round(sum(s["final_hop_acc"] for s in scores.values()) / len(scores), 4)
        avg_loss = round(sum(s["eval_loss"] for s in scores.values()) / len(scores), 4)
        variant_reports[label] = {
            "params": model.parameter_count(),
            "effective_depth": cfg.num_layers * cfg.loop_steps,
            "elapsed_s": round(elapsed, 2),
            "kv_cache_8k_bf16": kv_cache_analysis(cfg, seq_len=8192, dtype_bytes=2),
            "scores": scores,
            "avg_eval_loss": avg_loss,
            "avg_final_hop_acc": avg_final_acc,
        }
        print(f"[{label}] params={model.parameter_count():,} depth={cfg.num_layers * cfg.loop_steps} "
              f"avg_loss={avg_loss} hop2={scores['hop2']['final_hop_acc']} "
              f"hop4={scores['hop4']['final_hop_acc']} hop6={scores['hop6']['final_hop_acc']} "
              f"time={elapsed:.1f}s", flush=True)
        if label == "gemma_6L_4loop_tala_fp4base":
            fp4_tala_model, fp4_tala_cfg = model, cfg

    # Verify & benchmark DUAL recursive PTX megakernels (dual_rmsnorm + GeGLU = 48 calls/forward!)
    dual_ptx_report = None
    if device.type == "cuda" and fp4_tala_model is not None:
        ptx_dir = out_path / "dual-ptx-kernels"
        dual_norm_runner = load_dual_rmsnorm_runner(
            width=fp4_tala_cfg.hidden_size, plan_key="stage_0_5", block=64,
            vector_io=True, use_fma=True, tools_dir=tools_dir, save_dir=ptx_dir / "dual_rmsnorm",
        )
        geglu_runner = load_geglu_runner(
            width=fp4_tala_cfg.intermediate_size, plan_key="stage_0_4", block=128,
            vector_io=True, use_fma=True, tools_dir=tools_dir, save_dir=ptx_dir / "geglu",
        )
        seeds = (1009, 3011, 5011)
        modes = [
            ("pytorch_eager", None, None),
            ("ptx_dual_norm_only", dual_norm_runner, None),
            ("ptx_dual_norm_plus_geglu", dual_norm_runner, geglu_runner),
        ]
        parity = {}
        timings = {name: [] for name, _, _ in modes}
        try:
            for seed in seeds:
                torch.manual_seed(seed)
                inp = torch.randint(0, fp4_tala_cfg.vocab_size, (8, 32), device=device)
                fp4_tala_model.detach_recursive_ptx()
                with torch.no_grad():
                    ref = fp4_tala_model(inp).clone()
                    ref_top1 = ref.argmax(dim=-1)
                for name, dn, gg in modes:
                    if dn is None:
                        fp4_tala_model.detach_recursive_ptx()
                    else:
                        fp4_tala_model.attach_recursive_ptx(dn, gg)
                    with torch.no_grad():
                        got = fp4_tala_model(inp)
                        diff = (got - ref).abs().max().item()
                        top1 = (got.argmax(dim=-1) == ref_top1).float().mean().item()
                    parity.setdefault(name, []).append({
                        "seed": seed, "max_abs_logit_diff": diff, "top1_match_rate": top1,
                    })
                    if diff > 1e-3:
                        raise ValueError(f"{name} logit mismatch on seed {seed}: diff={diff}")

                rng = Random(seed)
                order = list(modes)
                samples = {name: [] for name, _, _ in modes}
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                with torch.no_grad():
                    for rep in range(18):
                        rng.shuffle(order)
                        for name, dn, gg in order:
                            if dn is None:
                                fp4_tala_model.detach_recursive_ptx()
                            else:
                                fp4_tala_model.attach_recursive_ptx(dn, gg)
                            ev0.record()
                            _ = fp4_tala_model(inp)
                            ev1.record()
                            torch.cuda.synchronize()
                            if rep >= 3:
                                samples[name].append(ev0.elapsed_time(ev1))
                for name, _, _ in modes:
                    timings[name].append({
                        "seed": seed,
                        "median_ms": round(median(samples[name]), 4),
                        "samples_ms": [round(x, 4) for x in samples[name]],
                    })
        finally:
            fp4_tala_model.detach_recursive_ptx()
            dual_norm_runner.close()
            geglu_runner.close()

        def confirm(cand):
            checks = []
            for idx in range(1, len(seeds)):
                a = timings[cand][idx]["samples_ms"]
                b = timings["pytorch_eager"][idx]["samples_ms"]
                gains = [(y - x) / y for x, y in zip(a, b)]
                checks.append({
                    "seed": seeds[idx],
                    "median_gain_pct": round(100.0 * median(gains), 2),
                    "faster_fraction": round(sum(g > 0 for g in gains) / len(gains), 3),
                })
            return checks

        dual_ptx_report = {
            "ptx_calls_per_forward": {
                "dual_rmsnorm": fp4_tala_cfg.num_layers * fp4_tala_cfg.loop_steps,
                "geglu": fp4_tala_cfg.num_layers * fp4_tala_cfg.loop_steps,
                "total": 2 * fp4_tala_cfg.num_layers * fp4_tala_cfg.loop_steps,
            },
            "parity": parity,
            "static_sass_dual_rmsnorm": dual_norm_runner.sass_metrics,
            "static_sass_geglu": geglu_runner.sass_metrics,
            "timings": timings,
            "confirmation_vs_pytorch_eager": {
                "ptx_dual_norm_only": confirm("ptx_dual_norm_only"),
                "ptx_dual_norm_plus_geglu": confirm("ptx_dual_norm_plus_geglu"),
            },
        }
        print("Dual-PTX (48 calls/fwd) confirmation:",
              json.dumps(dual_ptx_report["confirmation_vs_pytorch_eager"]), flush=True)

    guard.sample()
    report = {
        "suite": "loop_depth_baseline",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": steps,
        "thermal_guard": guard.summary(),
        "variants": variant_reports,
        "dual_recursive_ptx": dual_ptx_report,
    }
    (out_path / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    append_history({
        "suite": "loop_depth_baseline",
        "device": report["device"],
        "steps": steps,
        "avg_eval_loss": {k: v["avg_eval_loss"] for k, v in variant_reports.items()},
        "avg_final_hop_acc": {k: v["avg_final_hop_acc"] for k, v in variant_reports.items()},
        "thermal_peak_c": report["thermal_guard"].get("peak_temp_c"),
        "dual_ptx_confirmation": dual_ptx_report["confirmation_vs_pytorch_eager"] if dual_ptx_report else None,
    })
    print("Thermal guard summary:", json.dumps(report["thermal_guard"]), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch-hf", help="Download and freeze Hugging Face ARC-Challenge & GSM8K slices")
    p_fetch.add_argument("--arc-count", type=int, default=50)
    p_fetch.add_argument("--gsm8k-count", type=int, default=30)

    p_oai = sub.add_parser("eval-openai", help="Evaluate an OpenAI-compatible local model on frozen HF slices")
    p_oai.add_argument("--url", required=True)
    p_oai.add_argument("--model", required=True)
    p_oai.add_argument("--suite", choices=("arc", "gsm8k", "both"), default="both")
    p_oai.add_argument("--limit", type=int)
    p_oai.add_argument("--api-key", default="")

    p_loop = sub.add_parser("eval-loop-suite", help="Run standardized 2/4/6-hop Loop+TALA+FP4+DualPTX baseline")
    p_loop.add_argument("--steps", type=int, default=300)
    p_loop.add_argument("--batch-size", type=int, default=24)
    p_loop.add_argument("--lr", type=float, default=1.5e-3)
    p_loop.add_argument("--cooldown-ms", type=int, default=10)
    p_loop.add_argument("--max-temp", type=int, default=74)
    p_loop.add_argument("--tools", type=Path)
    p_loop.add_argument("--out", type=Path, default=BENCH_DIR / "loop-depth-baseline")

    args = parser.parse_args()
    if args.cmd == "fetch-hf":
        arc = fetch_hf_slice("allenai/ai2_arc", "ARC-Challenge", "test", args.arc_count,
                             BENCH_DIR / f"hf_arc_challenge_{args.arc_count}.json")
        gsm = fetch_hf_slice("openai/gsm8k", "main", "test", args.gsm8k_count,
                             BENCH_DIR / f"hf_gsm8k_{args.gsm8k_count}.json")
        print(json.dumps({
            "arc": {"count": arc["count"], "sha256": arc["content_sha256"]},
            "gsm8k": {"count": gsm["count"], "sha256": gsm["content_sha256"]},
        }, indent=2))
    elif args.cmd == "eval-openai":
        if args.suite in ("arc", "both"):
            print(json.dumps(eval_openai_arc(
                args.url, args.model, BENCH_DIR / "hf_arc_challenge_50.json", args.limit, args.api_key
            ), indent=2))
        if args.suite in ("gsm8k", "both"):
            print(json.dumps(eval_openai_gsm8k(
                args.url, args.model, BENCH_DIR / "hf_gsm8k_30.json", args.limit, args.api_key
            ), indent=2))
    elif args.cmd == "eval-loop-suite":
        run_loop_depth_baseline(
            steps=args.steps, batch_size=args.batch_size, lr=args.lr,
            cooldown_ms=args.cooldown_ms, max_temp=args.max_temp,
            tools_dir=args.tools, out_dir=args.out,
        )


if __name__ == "__main__":
    main()
