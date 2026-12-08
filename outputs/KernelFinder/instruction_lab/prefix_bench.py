"""Measure a discovered prefix region through its last decoded reader on Gloo or HCCL."""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import struct
import subprocess
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch.distributed as dist

from formula_cuda import write_atomic
from .distributed_prefix import ARMS, CONTROLS, DistributedPrefix, check_scores
from .prefix_graph import bind_readers, export_readers
from .summary_search import Prices, synthesize


FIXTURE = Path(__file__).with_name("evidence") / "offline-20261207" / "fixture-224351.json"
QUERY = (1, -1, 2, -2, 1, -1, 2, -2)


@dataclass
class Packet:
    seed: int
    scores: list
    values: list
    expected: list
    features: torch.Tensor | None = None


def digest(columns):
    rows = zip(*(v.detach().cpu().tolist() for v in columns), strict=True)
    return hashlib.sha256(b"".join(struct.pack("<Ifbb", *row) for row in rows)).hexdigest()


def oracle(scores, values, sizes):
    ids = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    rows = [struct.pack("<Ifbb", i, scores[i], ((values[i] & 15) ^ 8) - 8,
                        ((values[i] >> 4) ^ 8) - 8) for i in ids[:max(sizes)]]
    return [hashlib.sha256(b"".join(rows[:k])).hexdigest() for k in sizes]


def inputs(case, n, archive, sizes):
    packets = []
    if case == "archive":
        for item in archive["inputs"]:
            packets.append(Packet(item["seed"], item["scores"]["q0"], item["values"]["v0"],
                                  item["reader_sha256"]))
    else:
        for seed in (104729, 347951, 518509):
            rng = random.Random(seed)
            features = torch.randint(-5, 6, (n, len(QUERY)), generator=torch.Generator().manual_seed(seed))
            scores = [sum(x * q for x, q in zip(row, QUERY, strict=True)) for row in features.tolist()]
            values = [rng.randrange(256) for _ in range(n)]
            packets.append(Packet(seed, scores, values, oracle(scores, values, sizes), features.float()))
    return packets


def build_case(case, world, wide_rows, archive):
    size = sum(archive["domain"]["rows"]) if case == "archive" else world * wide_rows
    if case == "archive":
        readers = archive["domain"]["readers"]
        sizes = tuple(r["k"] for r in readers)
        placements = tuple(r["rank"] % world for r in readers)
    else:
        sizes = (16, 128, 32, 64)
        placements = (world - 1, 0, world // 2, world - 1)
    if size % world or size < max(sizes) or 127 * size > 2**24:
        raise ValueError("need equal shards, enough rows for all prefixes and exact FP32 comparison keys")
    rows = (size // world,) * world
    exported = export_readers(rows, sizes, shared_sort=case == "wide",
                              features=len(QUERY) if case == "wide" else 0)
    # One logical island for a single host. The archived three-rank topology is separate.
    domain, region = bind_readers(exported, placements, (0,) * world)
    prices = Prices(**archive["prices"])
    program = synthesize(domain, prices)["generated"]
    graph_hash = hashlib.sha256(str(exported.graph).encode()).hexdigest()
    return exported.module(), (domain, program, region, graph_hash)


def share_object(value, source, device):
    box = [value]
    dist.broadcast_object_list(box, src=source, device=device)
    return box[0]


def percentile95(samples):
    return sorted(samples)[math.ceil(0.95 * len(samples)) - 1]


def compare(rounds, control):
    baseline = [max(row[control]) for row in rounds]
    candidate = [max(row["rkf_tree"]) for row in rounds]
    gains = [(b - c) / b for b, c in zip(baseline, candidate, strict=True)]
    wins = sum(g > 0 for g in gains)
    effect = median(gains)
    p95 = percentile95(candidate)
    return {"paired_median_reduction": effect, "wins": wins, "pairs": len(gains),
            "control_p50_us": median(baseline), "tree_p50_us": median(candidate),
            "control_p95_us": percentile95(baseline), "tree_p95_us": p95,
            "passes": (len(gains) >= 10 and effect >= 0.05 and wins >= 0.8 * len(gains)
                       and p95 <= percentile95(baseline))}


def sample(runtime, arm, produce_scores, table, expected, sync):
    sync()
    dist.barrier()
    sync()
    start = perf_counter_ns()
    ports = runtime.run(arm, produce_scores(), table)
    sync()
    elapsed_us = (perf_counter_ns() - start) / 1000
    actual = {i: digest(columns) for i, columns in ports.items()}
    wanted = {i: expected[i] for i in runtime.owned}
    # Both the exact output check and gathering rank times are outside the region.
    local = torch.tensor([elapsed_us, float(actual != wanted)], device=runtime.device)
    received = local.new_empty(runtime.world * 2)
    dist.all_gather_into_tensor(received, local)
    observations = received.reshape(-1, 2).cpu().tolist()
    for rank, (_, failed) in enumerate(observations):
        if failed:
            actual, wanted = share_object((actual, wanted), rank, runtime.device)
            raise ValueError(f"{arm} failed reader validation on rank {rank}: {actual}, expected {wanted}")
    return [us for us, _ in observations]


def run_case(case, args, device, sync, save):
    archive = json.loads(FIXTURE.read_bytes())
    rank, world = dist.get_rank(), dist.get_world_size()
    module = payload = issue = None
    if rank == 0:
        try:
            module, payload = build_case(case, world, args.rows_per_rank, archive)
        except Exception as exc:
            issue = f"{type(exc).__name__}: {exc}"
    issue, payload = share_object((issue, payload), 0, device)
    if issue:
        raise ValueError(issue)
    domain, program, region, graph_hash = payload
    runtime = DistributedPrefix(domain, program, device)
    local_sends = torch.tensor([runtime.send_bytes, runtime.send_count], dtype=torch.int32, device=device)
    buffer = local_sends.new_empty(2 * world)
    dist.all_gather_into_tensor(buffer, local_sends)
    sends = buffer.reshape(-1, 2).cpu().tolist()
    wire, messages = map(sum, zip(*sends, strict=True))
    if (wire, messages) != (program.cost.wire, program.cost.messages):
        raise ValueError("lowered peer transfers differ from the synthesized program")
    sizes = [r.k for r in domain.readers]
    packets = inputs(case, runtime.size, archive, sizes)
    result = {"case": case, "graph_sha256": graph_hash, "recognized": asdict(region),
              "domain": asdict(domain), "prices": archive["prices"],
              "start": "row-dot inputs ready" if case == "wide" else "scores ready",
              "tree": [g._asdict() for g in program.groups],
              "lowered_p2p": {"payload_bytes": wire, "messages": messages, "per_rank": sends},
              "verified_inputs": [], "phases": []}
    save(result)

    def tensors(packet):
        check_scores(packet.scores)
        owned = slice(runtime.starts[rank], runtime.starts[rank + 1])
        if packet.features is None:
            scores = torch.tensor(packet.scores[owned], device=device, dtype=torch.float32)
            produce = lambda: scores
        else:
            matrix = packet.features[owned].to(device)
            query = torch.tensor(QUERY, device=device, dtype=torch.float32)
            produce = lambda: matrix @ query
        return produce, torch.tensor(packet.values, device=device, dtype=torch.int32), packet.expected

    for packet in packets:
        verified = True
        if rank == 0:
            features = packet.features
            rows = torch.tensor(packet.scores, dtype=torch.float32) if features is None else features
            args_in = (rows.split(domain.rows), torch.tensor(packet.values, dtype=torch.int32))
            if features is not None:
                args_in += (torch.tensor(QUERY, dtype=torch.float32),)
            original = module(*args_in)
            verified = ([digest(cols) for cols in original] == packet.expected
                        and oracle(packet.scores, packet.values, sizes) == packet.expected)
        if not share_object(verified, 0, device):
            raise ValueError(f"captured graph or independent oracle differs at seed {packet.seed}")
        produce, table, expected = tensors(packet)
        owned = slice(runtime.starts[rank], runtime.starts[rank + 1])
        actual_scores = produce().detach().cpu().tolist()
        mismatch = torch.tensor([int(actual_scores != packet.scores[owned])], device=device, dtype=torch.int32)
        dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
        if mismatch.item():
            raise ValueError(f"device scores differ from bounded integer reference at seed {packet.seed}")
        for arm in ARMS:
            sample(runtime, arm, produce, table, expected, sync)
        result["verified_inputs"].append({"seed": packet.seed, "reader_sha256": expected})
    save(result)

    for phase_index, phase in enumerate(("screen", "confirm_1", "confirm_2")):
        # First three archived seeds were timed in the earlier two-control study.
        packet = packets[phase_index + 3 if case == "archive" else phase_index]
        produce, table, expected = tensors(packet)
        rng = random.Random(59863 + phase_index)
        rounds = []
        for _ in range(args.rounds):
            order = list(ARMS)
            rng.shuffle(order)
            rounds.append({arm: sample(runtime, arm, produce, table, expected, sync) for arm in order})
        report = {"phase": phase, "input_seed": packet.seed,
                  "arm_orders": [list(row) for row in rounds], "rounds_rank_us": rounds,
                  "vs_control": {name: compare(rounds, name) for name in CONTROLS}}
        result["phases"].append(report)
        if phase == "screen":
            medians = {arm: median(max(row[arm]) for row in rounds) for arm in ARMS}
            result["screen_choice"] = min(ARMS, key=medians.get)
            result["screen_control"] = min(CONTROLS, key=medians.get)
        save(result)
    passes = all(entry["passes"] for phase in result["phases"][1:]
                 for entry in phase["vs_control"].values())
    result["decision"] = ("tree_confirmed" if result["screen_choice"] == "rkf_tree" and passes
                          else "retain_shared_control")
    save(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gloo", "hccl"), required=True)
    parser.add_argument("--case", choices=("archive", "wide", "both", "scores"), default="both")
    parser.add_argument("--dataset", type=Path, help="external complete score rows for --case scores")
    parser.add_argument("--policy", type=Path, help="frozen decision to execute on held-out score rows")
    parser.add_argument("--policy-sha256", help="digest emitted by freeze before receiving holdout data")
    parser.add_argument("--rows-per-rank", type=int, default=4096, help="wide case only")
    parser.add_argument("--rounds", type=int, default=15, help="interleaved rounds per input phase")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.case == "scores") != (args.dataset is not None) or (args.policy and args.case != "scores"):
        parser.error("--case scores requires --dataset; --policy applies only to this case")
    if bool(args.policy_sha256) != bool(args.policy) or (args.case == "scores" and args.rounds < 10):
        parser.error("supply --policy with --policy-sha256; external scores require at least 10 rounds")
    if any(p is not None and args.output.resolve() == p.resolve() for p in (args.dataset, args.policy)):
        parser.error("use a separate path for the timing receipt")
    if args.rounds < 1 or args.rows_per_rank < 1:
        parser.error("rounds and rows per rank must be positive")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(1)
    env = {"torch": str(torch.__version__), "python": platform.python_version()}
    if args.case == "scores":
        env.update(os=platform.system(), architecture=platform.machine(),
                   processor=platform.processor(), torch_threads=torch.get_num_threads())
    if args.backend == "hccl":
        import torch_npu
        torch.npu.set_device(local_rank)
        device = torch.device("npu", local_rank)
        sync = torch.npu.synchronize
        env.update(torch_npu=str(torch_npu.__version__), device=torch.npu.get_device_name(local_rank),
                   cann_build=getattr(getattr(torch_npu, "version", None), "cann", None))
    else:
        device, sync = torch.device("cpu"), lambda: None
        env["device"] = "CPU"
    dist.init_process_group(args.backend, timeout=timedelta(minutes=3))
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        if world < 2:
            raise ValueError("use torchrun with at least two ranks")
        revision = None
        if rank == 0:
            try:
                revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                                   stderr=subprocess.DEVNULL, text=True).strip()
            except (OSError, subprocess.CalledProcessError):
                pass
        devices = [share_object({**env, "local_rank": local_rank}, r, device) for r in range(world)]
        sources = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                   for name in ("prefix_bench.py", "distributed_prefix.py", "prefix_graph.py",
                                "summary_search.py")}
        if args.case == "scores":
            from . import frozen_prefix
            sources = frozen_prefix.source_hashes()
        report = {"schema": 1, "status": "running", "backend": args.backend, "world_size": world,
                  "revision": revision, "ranks": devices, "rounds_per_phase": args.rounds,
                  "sources_sha256": sources, "fixture_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
                  "clock": "max of barrier-aligned host microseconds through device synchronization",
                  "cases": {}}

        def save(case=None):
            if rank == 0:
                if case is not None:
                    report["cases"][case["case"]] = case
                write_atomic(args.output, json.dumps(report, indent=2, allow_nan=False) + "\n")

        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
        save()
        cases = ("archive", "wide") if args.case == "both" else (args.case,)
        try:
            with torch.no_grad():
                for case in cases:
                    if case == "scores":
                        frozen_prefix.run_external(args, report, device, sync, save)
                    else:
                        run_case(case, args, device, sync, save)
        except Exception as exc:
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            save()
            raise
        report["status"] = "complete"
        save()
        if rank == 0:
            print(json.dumps({name: case["decision"] for name, case in report["cases"].items()}))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
