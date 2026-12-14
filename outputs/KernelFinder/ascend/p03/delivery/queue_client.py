"""Local-only closed-pool client. Never saves prompts, generated tokens, or text."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import http.client
import json
from pathlib import Path
import random
import re
import sys
import threading
from decimal import Decimal
from time import perf_counter_ns, sleep


COUNTERS = ("iteration_tokens_total_count", "generation_tokens_total", "prompt_tokens_total",
            "num_preemptions_total", "spec_decode_num_drafts_total",
            "spec_decode_num_accepted_tokens_total", "spec_decode_num_draft_tokens_total",
            "prefix_cache_hits_total",
            "prompt_tokens_cached_total")


def endpoint():
    return http.client.HTTPConnection("127.0.0.1", 18731, timeout=900)


def metrics():
    conn = endpoint()
    conn.request("GET", "/metrics")
    result = conn.getresponse()
    text = result.read().decode()
    conn.close()
    if result.status != 200:
        raise RuntimeError("metrics status", result.status)
    return counters_in(text)


def counters_in(text):
    def counter(name):
        samples = re.findall(r"^vllm:" + name + r"\{([^}\n]+)\}\s+(\S+)$", text, re.M)
        if len(samples) != 1 or not re.search(r'(?:^|,)\s*engine="0"(?:,|$)', samples[0][0]):
            raise ValueError("single-engine counter required", name, len(samples))
        count = Decimal(samples[0][1])
        if not count.is_finite() or not 0 <= count < 2**53 or int(count) != count:
            raise ValueError("bad cumulative value", name)
        return int(count)
    return {k: counter(k) for k in COUNTERS}


def body(seed, j, length, mode):
    rng = random.Random(1000*seed+j)
    return json.dumps(dict(model="dsv4", cache_salt=f"queue-{mode}-{seed}-{j}",
                           prompt=[rng.randrange(1000, 16000) for _ in range(128)],
                           temperature=0, max_tokens=length, ignore_eos=True,
                           return_token_ids=True, stream=False, add_special_tokens=False)).encode()


def request(conn, payload, expected):
    conn.request("POST", "/v1/completions", payload, {"Content-Type": "application/json"})
    result = conn.getresponse()
    raw = result.read()
    received = perf_counter_ns()
    obj = json.loads(raw)
    if result.status != 200:
        error = obj.get("error", obj)
        raise RuntimeError(result.status, str(error.get("message", ""))[:180])
    choice, = obj["choices"]
    ids = choice["token_ids"]
    usage = obj["usage"]
    if (len(ids) != expected or usage["completion_tokens"] != expected or
            usage["prompt_tokens"] != 128 or choice["finish_reason"] != "length"):
        raise ValueError("output contract", usage, choice["finish_reason"], len(ids))
    if any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("invalid token ids")
    return received, sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def run(plan):
    width, lanes, budgets = plan["width"], plan["lanes"], plan["demand"]
    bodies = [body(plan["seed"], i, v, plan["mode"]) for i, v in enumerate(budgets)]
    start = [0]
    ready = threading.Barrier(width+1, timeout=90)
    go = threading.Event()
    cursor = width
    lock = threading.Lock()

    def worker(lane):
        nonlocal cursor
        conn = endpoint()
        conn.connect()
        ready.wait()
        go.wait()
        times = []
        tasks = iter(lanes[lane]) if lanes is not None else None
        i = next(tasks, None) if tasks is not None else plan["queue"][lane]
        while i is not None:
            sent = perf_counter_ns()-start[0]
            received, digest = request(conn, bodies[i], budgets[i])
            finished = received-start[0]
            times.append([i, lane, sent, finished, digest])
            if tasks is not None:
                i = next(tasks, None)
            else:
                with lock:
                    i = plan["queue"][cursor] if cursor < len(budgets) else None
                    cursor += 1
        conn.close()
        return times

    before = metrics()
    with ThreadPoolExecutor(max_workers=width) as executor:
        futures = [executor.submit(worker, lane) for lane in range(width)]
        ready.wait()
        start[0] = perf_counter_ns()
        go.set()
        times = [r for future in futures for r in future.result()]
    duration = max(row[3] for row in times)
    sleep(0.25)
    after = metrics()
    counters = {key: after[key]-value for key, value in before.items()}
    if min(counters.values()) < 0:
        raise ValueError("cumulative counter reset")
    if (counters["generation_tokens_total"] != sum(budgets) or
            counters["prompt_tokens_total"] != 128*len(budgets) or counters["num_preemptions_total"]
            or counters["prefix_cache_hits_total"] or counters["prompt_tokens_cached_total"]):
        raise ValueError("formal window mismatch", counters)
    return dict(plan=plan, duration_ns=duration, counters=counters, before=before, after=after,
                times=sorted(times), tok_s=1e9*sum(budgets)/duration)


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        print(metrics(), flush=True)
        print(request(endpoint(), body(17000, 0, 8, "smoke"), 8)[1], flush=True)
        sleep(0.25)
        print(metrics(), flush=True)
    else:
        plans = json.loads(Path(sys.argv[1]).read_bytes())
        with Path(sys.argv[2]).open("x") as f:
            for i in range(2):
                warm = dict(mode="warm", queue=list(range(12)), width=12, demand=[16]*12, seed=17000+i, lanes=None)
                print("warm", i, run(warm)["counters"], flush=True)
            for i, plan in enumerate(plans):
                sleep(2)
                print("begin", i, plan["mode"], flush=True)
                result = run(plan)
                print(json.dumps(result, separators=(",", ":"), allow_nan=False), file=f, flush=True)
                print("done", i, plan["mode"], result["tok_s"], result["counters"], flush=True)
