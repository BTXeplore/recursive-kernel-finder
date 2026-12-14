"""Slice instrumented server logs using formal Prometheus counters. Host only."""
import json
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import re
import sys
import gzip

KEYS = ("iteration_tokens_total_count", "generation_tokens_total",
        "spec_decode_num_drafts_total", "spec_decode_num_accepted_tokens_total",
        "spec_decode_num_draft_tokens_total")


def counters(path):
    text = path.read_text(encoding="utf8")
    result = []
    for key in KEYS:
        samples = re.findall(r"^vllm:" + key + r"(?:\{[^}\n]*\})?\s+(\S+)$", text, re.M)
        if len(samples) != 1:
            raise ValueError(f"single engine required for {key}")
        value = Decimal(samples[0])
        if not value.is_finite() or value != int(value) or value < 0:
            raise ValueError(f"bad counter {key}")
        result.append(int(value))
    return result


def window(all_rows, start, end):
    rows = all_rows[start:end]
    if not rows or len(rows) != end-start:
        raise ValueError("window incomplete")
    first = rows[0]
    mapping = {}
    compact = []
    for seq, engine, api, clock, n, p, q, a, f, running, waiting, batch in rows:
        if engine != 0:
            raise ValueError("multiple engines")
        cells = [[mapping.setdefault(j, len(mapping)), size, done] for j, size, done in batch]
        compact.append([seq, api-first[2], clock-first[3], n, p, q, a, f, running, waiting, cells])
    return compact


def export(root):
    src = (root/"delivery.jsonl").read_bytes()
    all_rows = list(map(json.loads, src.splitlines()))
    if [r[0] for r in all_rows] != list(range(1, len(all_rows)+1)):
        raise ValueError("nonconsecutive server trace")
    summary = json.loads((root/"summary.json").read_bytes())
    rounds = []
    for entry in summary["rounds"]:
        path, = (root/entry["run"]).rglob("before-formal.prom")
        before = counters(path)
        after = counters(path.with_name("after-formal.prom"))
        compact = window(all_rows, before[0], after[0])
        rounds.append(dict(run=entry["run"], before=before, after=after, rows=compact))
    return dict(tag=summary["tag"], log_sha256=sha256(src).hexdigest(), rounds=rounds)


def export_queue(root):
    src = (root/"delivery.jsonl").read_bytes()
    rows = list(map(json.loads, src.splitlines()))
    if [r[0] for r in rows] != list(range(1, len(rows)+1)):
        raise ValueError("nonconsecutive queue trace")
    client = (root/"result.jsonl").read_bytes()
    # The copy taken after G2 includes the repeats but excludes all queue requests.
    prefix = (root.parent/"out"/"g2"/"delivery.jsonl").read_bytes()
    if not prefix or not src.startswith(prefix):
        raise ValueError("queue not a continuation of G2")
    n = len(prefix.splitlines())
    rounds = []
    for entry in map(json.loads, client.splitlines()):
        before, after = ([entry[phase][k] for k in KEYS] for phase in ("before", "after"))
        plan = entry["plan"]
        rounds.append(dict(run=f"{plan['seed']}/{plan['mode']}", before=before, after=after,
                           rows=window(rows, before[0], after[0])))
    if not rounds or n >= rounds[0]["before"][0] or len(rows) != rounds[-1]["after"][0]:
        raise ValueError("unexpected queue boundary")
    return dict(tag="queue", client_sha256=sha256(client).hexdigest(),
                g2_prefix_sha256=sha256(prefix).hexdigest(), g2_prefix_steps=n,
                log_sha256=sha256(src).hexdigest(), rounds=rounds)


def boot(path):
    """Build a public manifest from one private host run directory and its adjacent log."""
    log = (path.parent.parent/"log"/("run-"+path.name)).read_text(encoding="utf8")
    service = (path/"server.log").read_text(encoding="utf8")
    lines = log.splitlines()
    key, = [v for v in service.splitlines() if v.startswith("PREFIX_SERVICE_EXEC_JSON ")]
    stamp, = [v.split()[-1] for v in service.splitlines() if v.startswith("RKF_delivery_installed ")]
    dates = [v for v in lines if re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d", v)]
    libs = {Path(v[66:]).name:v[:64] for v in lines if re.match(r"^[a-f0-9]{64}  /", v)}
    tag = json.loads((path/"summary.json").read_bytes())["tag"]
    module = {"gold":"mk_p0_3", "optb":"rkf_optb"}[tag]
    registered = service.count("RKF_registered "+module)
    if ("lib"+module+"_kernels.so" not in libs or lines.count("COMPLETE") != 1 or registered != 8
            or "TASK029_CANDIDATE_BOOTSTRAP_APPLIED=OK" not in service
            or "MK_P0_B_ARM_PATCH_APPLIED=OK" not in service or "RKF_delivery_failed" in service):
        raise ValueError("incomplete run or instrumentation")
    argv = json.loads(key.split(" ",1)[1])["argv"]
    if (argv[argv.index("--max-model-len")+1] != "68000"
            or argv[argv.index("--max-num-batched-tokens")+1] != "16384"):
        raise ValueError("different service configuration")

    def checksum(file):
        return sha256(file.read_bytes()).hexdigest()

    graphs = {}
    for kind in ("backbone", "dspark_head"):
        ranks = {}
        for f in (path/"vllm").rglob(kind+"/computation_graph.py"):
            rank = re.fullmatch(r"rank_([0-7])_0", f.parents[1].name)
            if not rank or rank[1] in ranks:
                raise ValueError("unexpected export")
            ranks[rank[1]] = checksum(f)
        if len(ranks) != 8:
            raise ValueError("missing rank")
        graphs[kind] = ranks
    return dict(dates=dates, graphs=graphs, observation_sha256=checksum(path/"observation.json"),
                instrumented_sha256=stamp, counts_sha256=checksum(path/"counts.json.gz"),
                summary_sha256=checksum(path/"summary.json"), bin=libs, registration=registered,
                command_fingerprint=sha256(key.encode()).hexdigest(),
                graph_files=len(list((path/"vllm").rglob("computation_graph.py"))),
                npu_idle_before=(path/"initial.npu").read_text().count("No running processes found"),
                service_log_sha256=checksum(path/"server.log"))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if sys.argv[2:] == ["--boots"]:
        print(json.dumps({k:boot(path/k) for k in ("g1", "b1", "b2", "g2")}, sort_keys=True, indent=2))
        sys.exit()
    if sys.argv[2:] not in ([], ["--queue"]):
        raise SystemExit("expected RUN_DIR, QUEUE_DIR --queue, or OUT_DIR --boots")
    out = export_queue(path) if sys.argv[2:] == ["--queue"] else export(path)
    stream = (json.dumps(out, separators=(",", ":"), allow_nan=False)+"\n").encode()
    (path/"counts.json.gz").write_bytes(gzip.compress(stream, mtime=0))
    for r in out["rounds"]:
        print(r["run"], len(r["rows"]), [a-b for a, b in zip(r["after"], r["before"])],
              [sum(x[k] for x in r["rows"]) for k in (3, 5, 6, 7)])
