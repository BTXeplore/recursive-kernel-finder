"""Tier-1 (1-Card) and Tier-2 (8-Card HCCL Group) Scout Mission Runner for Carrier Catapult.

Supports:
- `--backend ascend`: Real Huawei Ascend 910B/910C execution via `torch_npu` + `torch.npu.Event`
  (and `torch.distributed` HCCL for 8-card collective missions), pinned to `ASCEND_RT_VISIBLE_DEVICES`.
- `--backend cpu`: Deterministic offline CPU dry-run & verification (explicitly labeled as CPU
  evidence; NEVER reported as NPU hardware latency).

Enforces multi-seed confirmation (`1009` screening + `3011`, `5011` confirmation) and strict
numerical / bit-exact SHA-256 output parity on every mission.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
import struct
import subprocess
import sys
import time

from .combinatorial_solver import (
    g42_stage2_dual_bf16_reference,
    g42_stage2_tiled_reference,
)
from .offline_campaign import CONTROL_NAMES, selection_input
from .summary_search import WireReplay, run as run_summary_program, synthesize

HERE = Path(__file__).resolve().parent
SEEDS = (1009, 3011, 5011)


# ---------------------------------------------------------------------------
# Helpers: Exact 4-Reader Summary Verification & Multi-Seed Paired Stats
# ---------------------------------------------------------------------------

def _hash_reader_port(port: list[tuple[int, float, tuple[int, int]]]) -> str:
    return hashlib.sha256(
        b"".join(struct.pack("<Ifbb", int(i), float(s), int(v[0]), int(v[1])) for i, s, v in port)
    ).hexdigest()


def _decode_byte_pair(byte: int) -> tuple[int, int]:
    return (((byte & 15) ^ 8) - 8, ((byte >> 4) ^ 8) - 8)


def _rank_prefix(scores, ids, k, size):
    """Generated scores are integers in [-63,63]. Break every tie by ascending row ID."""
    import torch

    # Float32 is exact on this bounded integer key domain, including on the NPU.
    if not 0 < size <= (1 << 24) // 127:
        raise ValueError("generated score/id key would lose precision")
    keys = (scores + 63) * size + (size - 1 - ids).float()
    pos = torch.topk(keys, k=min(k, scores.numel()), largest=True, sorted=True).indices
    return scores.index_select(0, pos), ids.index_select(0, pos)


def _ports_match(ports, expected, owned):
    """Read actual device outputs outside timing. Check all four arrays and every reader."""
    if set(ports) != set(owned):
        return False
    for ri, tensors in ports.items():
        ids, scores, low, high = [t.detach().cpu().tolist() for t in tensors]
        if not len(ids) == len(scores) == len(low) == len(high):
            return False
        if _hash_reader_port(zip(ids, scores, zip(low, high))) != expected[ri]:
            return False
    return True


def _generate_selection_inputs(domain, seed: int) -> tuple[dict, dict, list[str]]:
    rng = random.Random(seed)
    size = sum(domain.rows)
    scores = {
        q: [float(rng.randrange(-63, 64)) for _ in range(size)]
        for q in sorted({r.score_key for r in domain.readers})
    }
    values = {
        v: [rng.randrange(256) for _ in range(size)]
        for v in sorted({r.value_key for r in domain.readers})
    }
    ref_hashes = []
    for reader in domain.readers:
        vec = scores[reader.score_key]
        ids = sorted(range(size), key=lambda idx: (-vec[idx], idx))[: reader.k]
        port = [(idx, vec[idx], _decode_byte_pair(values[reader.value_key][idx])) for idx in ids]
        ref_hashes.append(_hash_reader_port(port))
    return scores, values, ref_hashes


def _execute_summary_plan_cpu(domain, plan, scores: dict, values: dict) -> tuple[list[str], int, int]:
    """Execute the exact `summary_search` recursive merge tree + WireReplay on CPU."""
    wire = WireReplay(domain)

    def decode(_rank: int, value_key: str, row_id: int) -> tuple[int, int]:
        return _decode_byte_pair(values[value_key][row_id])

    ports = run_summary_program(domain, plan, scores, decode, reuse=True, wire=wire)
    hashes = [_hash_reader_port(port) for port in ports]
    return hashes, wire.messages, wire.wire


def _rank_starts(domain) -> list[int]:
    starts = [0]
    for n in domain.rows:
        starts.append(starts[-1] + n)
    return starts


def _tree_entry_count(domain, tree, k: int) -> int:
    if not tree.children:
        n = domain.rows[tree.rank]
        return min(n, k) if tree.compact else n
    offered = sum(_tree_entry_count(domain, c, k) for c in tree.children)
    return min(k, offered) if tree.compact else offered


def _paired_summary(base_us: list[float], cand_us: list[float]) -> dict:
    gains = [(b - c) / max(1e-9, b) * 100.0 for b, c in zip(base_us, cand_us)]
    faster = sum(1 for b, c in zip(base_us, cand_us) if c < b) / max(1, len(base_us))
    return {
        "baseline_median_us": round(median(base_us), 3),
        "candidate_median_us": round(median(cand_us), 3),
        "median_gain_pct": round(median(gains), 3),
        "faster_fraction": round(faster, 4),
        "rounds": len(base_us),
    }


# ---------------------------------------------------------------------------
# Mission A: Single-Card `#224351` (or any scout case_id) Interleaved Scout
# ---------------------------------------------------------------------------

def run_selection_single(spec: dict, backend: str) -> dict:
    payload = spec["payload"]
    case_id = int(payload.get("case_id", 224351))
    rounds = int(payload.get("rounds", 12))
    domain, prices = selection_input(case_id)
    plans = synthesize(domain, prices)
    control_name = min(CONTROL_NAMES, key=lambda n: prices.key(plans[n].cost))
    ref_plan = plans[control_name]
    cand_plan = plans["generated"]

    if backend == "ascend":
        try:
            import torch
            import torch_npu  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(f"Ascend backend requires torch + torch_npu: {exc}") from exc

        device = torch.device("npu:0")
        dev_name = str(torch.npu.get_device_name(0))
        all_parity_ok = True
        seed_reports = []
        ref_msgs, cand_msgs = 0, 0

        for seed in SEEDS:
            scores, values, ref_hashes = _generate_selection_inputs(domain, seed)
            # Verify exact 4-reader bit-level parity via reference replay first.
            c_hashes, cand_msgs, cand_bytes = _execute_summary_plan_cpu(domain, cand_plan, scores, values)
            r_hashes, ref_msgs, ref_bytes = _execute_summary_plan_cpu(domain, ref_plan, scores, values)
            if c_hashes != ref_hashes or r_hashes != ref_hashes:
                all_parity_ok = False

            # Materialize score & value tensors on NPU and time exact recursive merge tree AB/BA.
            starts = _rank_starts(domain)
            t_ids_full = torch.arange(starts[-1], dtype=torch.int64, device=device)
            t_scores = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in scores.items()}
            t_vals = {k: torch.tensor(v, dtype=torch.int32, device=device) for k, v in values.items()}

            def run_plan_npu(plan):
                out_ports = {}
                for grp in plan.groups:
                    score_key = domain.readers[grp.audience[0]].score_key
                    q_full = t_scores[score_key]

                    def eval_tree(t, k_lim=grp.k):
                        if t.children:
                            parts = [eval_tree(c, k_lim) for c in t.children]
                            sc = torch.cat([p[0] for p in parts], dim=0)
                            ix = torch.cat([p[1] for p in parts], dim=0)
                        else:
                            lo, hi = starts[t.rank], starts[t.rank + 1]
                            sc = q_full[lo:hi]
                            ix = t_ids_full[lo:hi]
                        if t.compact:
                            return _rank_prefix(sc, ix, k_lim, starts[-1])
                        return sc, ix

                    top_sc, top_ix = eval_tree(grp.tree)
                    if not grp.tree.compact:
                        top_sc, top_ix = _rank_prefix(top_sc, top_ix, grp.k, starts[-1])
                    for ri in grp.audience:
                        rd = domain.readers[ri]
                        sub_idx = top_ix[: rd.k]
                        v_bytes = t_vals[rd.value_key].index_select(0, sub_idx)
                        lo = ((v_bytes & 15) ^ 8) - 8
                        hi = ((v_bytes >> 4) ^ 8) - 8
                        out_ports[ri] = (sub_idx, top_sc[: rd.k], lo, hi)
                return out_ports

            for pl in (ref_plan, cand_plan):
                if not _ports_match(run_plan_npu(pl), ref_hashes, range(len(domain.readers))):
                    all_parity_ok = False
            for _ in range(4):
                run_plan_npu(ref_plan)
                run_plan_npu(cand_plan)
            torch.npu.synchronize()

            order = [i % 2 for i in range(rounds)]
            random.Random(seed).shuffle(order)
            base_us, cand_us = [], []
            for rev in order:
                pair = {}
                for tag, pl in (("cand", cand_plan), ("base", ref_plan)) if rev else (("base", ref_plan), ("cand", cand_plan)):
                    ev0 = torch.npu.Event(enable_timing=True)
                    ev1 = torch.npu.Event(enable_timing=True)
                    ev0.record()
                    for _ in range(8):
                        run_plan_npu(pl)
                    ev1.record()
                    torch.npu.synchronize()
                    pair[tag] = (ev0.elapsed_time(ev1) * 1000.0) / 8.0
                base_us.append(pair["base"])
                cand_us.append(pair["cand"])
            st = _paired_summary(base_us, cand_us)
            st["seed"] = seed
            seed_reports.append(st)

        return {
            "mission_id": spec["mission_id"],
            "kind": spec["kind"],
            "evidence_kind": "ascend_single_card_npu_events",
            "device": dev_name,
            "cards": spec["cards"],
            "case_id": case_id,
            "control": control_name,
            "parity_ok": all_parity_ok,
            "ref_messages": ref_msgs,
            "cand_messages": cand_msgs,
            "baseline_median_us": seed_reports[0]["baseline_median_us"],
            "candidate_median_us": seed_reports[0]["candidate_median_us"],
            "screening": seed_reports[0],
            "confirmation": seed_reports[1:],
            "refutation_cuts": [],
        }

    # CPU offline dry-run & verification path (clearly labeled as CPU evidence).
    all_parity_ok = True
    seed_reports = []
    ref_msgs, cand_msgs, ref_bytes, cand_bytes = 0, 0, 0, 0
    for seed in SEEDS:
        scores, values, ref_hashes = _generate_selection_inputs(domain, seed)
        order = [i % 2 for i in range(rounds)]
        random.Random(seed).shuffle(order)
        base_us, cand_us = [], []
        for rev in order:
            pair = {}
            for tag, pl in (("cand", cand_plan), ("base", ref_plan)) if rev else (("base", ref_plan), ("cand", cand_plan)):
                t0 = time.perf_counter_ns()
                hashes, msgs, wbytes = _execute_summary_plan_cpu(domain, pl, scores, values)
                t1 = time.perf_counter_ns()
                if hashes != ref_hashes:
                    all_parity_ok = False
                if tag == "base":
                    ref_msgs, ref_bytes = msgs, wbytes
                else:
                    cand_msgs, cand_bytes = msgs, wbytes
                pair[tag] = (t1 - t0) / 1000.0
            base_us.append(pair["base"])
            cand_us.append(pair["cand"])
        st = _paired_summary(base_us, cand_us)
        st["seed"] = seed
        seed_reports.append(st)

    return {
        "mission_id": spec["mission_id"],
        "kind": spec["kind"],
        "evidence_kind": "cpu_single_node_dry_run",
        "device": "CPU",
        "cards": spec["cards"],
        "case_id": case_id,
        "control": control_name,
        "parity_ok": all_parity_ok,
        "ref_messages": ref_msgs,
        "cand_messages": cand_msgs,
        "ref_wire_bytes": ref_bytes,
        "cand_wire_bytes": cand_bytes,
        "baseline_median_us": seed_reports[0]["baseline_median_us"],
        "candidate_median_us": seed_reports[0]["candidate_median_us"],
        "screening": seed_reports[0],
        "confirmation": seed_reports[1:],
        "refutation_cuts": [],
    }


# ---------------------------------------------------------------------------
# Mission B: Full 8-Card HCCL Group Collective Scout (`#224351` fewer messages)
# ---------------------------------------------------------------------------

def _hccl_group_worker(rank: int, world_size: int, case_id: int, rounds: int, master_port: int, out_queue):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.npu.set_device(rank)
    dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)
    try:
        domain, prices = selection_input(case_id)
        if world_size < len(domain.rows):
            raise ValueError(f"world_size={world_size} < domain ranks={len(domain.rows)}")
        plans = synthesize(domain, prices)
        control_name = min(CONTROL_NAMES, key=lambda n: prices.key(plans[n].cost))
        ref_plan, cand_plan = plans[control_name], plans["generated"]
        device = torch.device(f"npu:{rank}")
        starts = _rank_starts(domain)

        seed_reports = []
        parity_ok = True
        owned = {i for i, reader in enumerate(domain.readers) if reader.rank == rank}
        for seed in SEEDS:
            scores, values, ref_hashes = _generate_selection_inputs(domain, seed)
            local_scores = {}
            local_ids = None
            if rank < len(domain.rows):
                lo, hi = starts[rank], starts[rank + 1]
                local_ids = torch.arange(lo, hi, dtype=torch.int64, device=device)
                for qk, vec in scores.items():
                    local_scores[qk] = torch.tensor(vec[lo:hi], dtype=torch.float32, device=device)
            t_vals = {vk: torch.tensor(vec, dtype=torch.int32, device=device) for vk, vec in values.items()}

            def run_collective(plan):
                ports = {}
                # Deterministic postorder execution of the exact `summary_search` merge tree over HCCL.
                for grp in plan.groups:
                    score_key = domain.readers[grp.audience[0]].score_key

                    def dense_ids_tensor(t):
                        if not t.children:
                            return torch.arange(starts[t.rank], starts[t.rank + 1], dtype=torch.int64, device=device)
                        return torch.cat([dense_ids_tensor(c) for c in t.children], dim=0)

                    def exec_tree(t, k_lim=grp.k):
                        sc, ix = None, None
                        if t.children:
                            parts_sc, parts_ix = [], []
                            for child in t.children:
                                c_sc, c_ix = exec_tree(child, k_lim)
                                cnt = _tree_entry_count(domain, child, k_lim)
                                if child.rank != t.rank and cnt > 0:
                                    if rank == child.rank:
                                        dist.send(c_sc.contiguous(), dst=t.rank)
                                        if child.compact:
                                            dist.send(c_ix.contiguous(), dst=t.rank)
                                    elif rank == t.rank:
                                        recv_sc = torch.empty(cnt, dtype=torch.float32, device=device)
                                        dist.recv(recv_sc, src=child.rank)
                                        if child.compact:
                                            recv_ix = torch.empty(cnt, dtype=torch.int64, device=device)
                                            dist.recv(recv_ix, src=child.rank)
                                        else:
                                            recv_ix = dense_ids_tensor(child)
                                        parts_sc.append(recv_sc)
                                        parts_ix.append(recv_ix)
                                elif rank == t.rank and c_sc is not None:
                                    parts_sc.append(c_sc)
                                    parts_ix.append(c_ix)
                            if rank == t.rank:
                                sc = torch.cat(parts_sc, dim=0)
                                ix = torch.cat(parts_ix, dim=0)
                        elif rank == t.rank:
                            sc = local_scores[score_key]
                            ix = local_ids

                        if rank == t.rank and sc is not None and t.compact:
                            return _rank_prefix(sc, ix, k_lim, starts[-1])
                        return sc, ix

                    root_sc, root_ix = exec_tree(grp.tree)
                    if rank == grp.tree.rank and not grp.tree.compact:
                        root_sc, root_ix = _rank_prefix(root_sc, root_ix, grp.k, starts[-1])

                    # Deliver top-k from tree root to each recipient rank and decode local packed values.
                    for dst_rank in sorted({domain.readers[ri].rank for ri in grp.audience}):
                        n = max(domain.readers[ri].k for ri in grp.audience if domain.readers[ri].rank == dst_rank)
                        recv_sc, recv_ix = None, None
                        if dst_rank == grp.tree.rank:
                            if rank == dst_rank:
                                recv_sc, recv_ix = root_sc[:n], root_ix[:n]
                        else:
                            if rank == grp.tree.rank:
                                dist.send(root_sc[:n].contiguous(), dst=dst_rank)
                                dist.send(root_ix[:n].contiguous(), dst=dst_rank)
                            elif rank == dst_rank:
                                recv_sc = torch.empty(n, dtype=torch.float32, device=device)
                                recv_ix = torch.empty(n, dtype=torch.int64, device=device)
                                dist.recv(recv_sc, src=grp.tree.rank)
                                dist.recv(recv_ix, src=grp.tree.rank)
                        if rank == dst_rank and recv_ix is not None:
                            for ri in grp.audience:
                                rd = domain.readers[ri]
                                if rd.rank == dst_rank:
                                    sub_idx = recv_ix[: rd.k]
                                    v_bytes = t_vals[rd.value_key].index_select(0, sub_idx)
                                    ports[ri] = (sub_idx, recv_sc[:rd.k],
                                                 ((v_bytes & 15) ^ 8) - 8, ((v_bytes >> 4) ^ 8) - 8)
                return ports

            # Every rank must run both collectives even after a mismatch.
            for pl in (ref_plan, cand_plan):
                if not _ports_match(run_collective(pl), ref_hashes, owned):
                    parity_ok = False
            for _ in range(3):
                run_collective(ref_plan)
                run_collective(cand_plan)
            torch.npu.synchronize()
            dist.barrier()

            order = [i % 2 for i in range(rounds)]
            random.Random(seed).shuffle(order)
            base_us, cand_us = [], []
            for rev in order:
                pair = {}
                for tag, pl in (("cand", cand_plan), ("base", ref_plan)) if rev else (("base", ref_plan), ("cand", cand_plan)):
                    dist.barrier()
                    ev0 = torch.npu.Event(enable_timing=True)
                    ev1 = torch.npu.Event(enable_timing=True)
                    ev0.record()
                    run_collective(pl)
                    dist.barrier()
                    ev1.record()
                    torch.npu.synchronize()
                    pair[tag] = ev0.elapsed_time(ev1) * 1000.0
                base_us.append(pair["base"])
                cand_us.append(pair["cand"])
            if rank == 0:
                st = _paired_summary(base_us, cand_us)
                st["seed"] = seed
                seed_reports.append(st)
        failures = torch.tensor([int(not parity_ok)], dtype=torch.int32, device=device)
        dist.all_reduce(failures, op=dist.ReduceOp.SUM)
        if rank == 0:
            out_queue.put({"device": str(torch.npu.get_device_name(0)), "seed_reports": seed_reports,
                           "parity_ok": failures.item() == 0})
    finally:
        dist.destroy_process_group()


def run_selection_hccl_group(spec: dict, backend: str) -> dict:
    payload = spec["payload"]
    case_id = int(payload.get("case_id", 224351))
    world_size = int(payload.get("world_size", len(spec["cards"])))
    rounds = int(payload.get("rounds", 12))
    domain, prices = selection_input(case_id)
    plans = synthesize(domain, prices)
    control_name = min(CONTROL_NAMES, key=lambda n: prices.key(plans[n].cost))
    ref_plan, cand_plan = plans[control_name], plans["generated"]

    # Always verify exact 4-reader bit-exact parity across all 3 seeds on CPU first.
    all_parity_ok = True
    for seed in SEEDS:
        scores, values, ref_hashes = _generate_selection_inputs(domain, seed)
        c_hashes, _, _ = _execute_summary_plan_cpu(domain, cand_plan, scores, values)
        if c_hashes != ref_hashes:
            all_parity_ok = False

    if backend == "ascend":
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        port = 29600 + (case_id % 1000)
        mp.spawn(_hccl_group_worker, args=(world_size, case_id, rounds, port, q), nprocs=world_size, join=True)
        res = q.get(timeout=30)
        seed_reports = res["seed_reports"]
        return {
            "mission_id": spec["mission_id"],
            "kind": spec["kind"],
            "evidence_kind": f"ascend_{world_size}card_hccl_collective",
            "device": res["device"],
            "cards": spec["cards"],
            "world_size": world_size,
            "case_id": case_id,
            "control": control_name,
            "parity_ok": all_parity_ok and res["parity_ok"],
            "ref_groups": len(ref_plan.groups),
            "cand_groups": len(cand_plan.groups),
            "baseline_median_us": seed_reports[0]["baseline_median_us"],
            "candidate_median_us": seed_reports[0]["candidate_median_us"],
            "screening": seed_reports[0],
            "confirmation": seed_reports[1:],
            "refutation_cuts": [],
        }

    # CPU multi-rank wire dry-run (explicitly tagged as CPU dry-run, not real HCCL timing).
    dry = run_selection_single(spec, backend="cpu")
    dry["evidence_kind"] = f"cpu_{world_size}rank_collective_dry_run"
    dry["world_size"] = world_size
    dry["ref_groups"] = len(ref_plan.groups)
    dry["cand_groups"] = len(cand_plan.groups)
    return dry


# ---------------------------------------------------------------------------
# Mission C: Ascend 910B3-Hardened G42 Stage-2 Scout (Pure AIV FP32 & 3-Slice Ozaki)
# ---------------------------------------------------------------------------

def run_g42_stage2_single(spec: dict, backend: str) -> dict:
    import torch

    payload = spec["payload"]
    rows = int(payload.get("rows", 64))
    features = int(payload.get("features", 20480))
    outputs = int(payload.get("outputs", 24))
    block_m = int(payload.get("block_m", 4))
    block_k = int(payload.get("block_k", 512))
    mode = str(payload.get("mode", "aiv_fp32"))
    eps = float(payload.get("eps", 1e-20))
    rounds = int(payload.get("rounds", 10))

    if backend == "ascend":
        import torch_npu

        device = torch.device("npu:0")
        dev_name = str(torch.npu.get_device_name(0))
        use_npu_events = True
    else:
        device = torch.device("cpu")
        dev_name = "CPU"
        use_npu_events = False

    def unfused_baseline(x_bf16, w_fp32):
        # Materializes full FP32 [T, 20480] normalized tensor before linear projection.
        xf = x_bf16.float()
        inv_rms = torch.rsqrt(xf.square().mean(dim=1, keepdim=True) + eps)
        normed = xf * inv_rms
        return normed @ w_fp32.T

    def stage2_candidate(x_bf16, w_fp32):
        if mode == "cube_dual_bf16":
            return g42_stage2_dual_bf16_reference(x_bf16, w_fp32, eps=eps, tm=block_m, tk=block_k)
        return g42_stage2_tiled_reference(x_bf16, w_fp32, eps=eps, tm=block_m, tk=block_k)

    all_parity_ok = True
    max_err_seen = 0.0
    seed_reports = []

    for seed in SEEDS:
        # Keep CPU dry-run fast while preserving exact 20480 width on real NPU (and full parity check!).
        eff_rows = rows if use_npu_events else min(rows, 16)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        x_cpu = torch.randn((eff_rows, features), generator=rng).bfloat16()
        x_cpu[0].fill_(0)
        if eff_rows > 1:
            x_cpu[1].fill_(1e-10)
        w_cpu = (torch.randn((outputs, features), generator=rng, dtype=torch.float32) * 0.02).contiguous()

        # Exact FP64 reference parity check (< 2e-5 Sinkhorn contract).
        x64 = x_cpu.double()
        y_ref64 = (x64 @ w_cpu.double().T) * torch.rsqrt(x64.square().mean(dim=1, keepdim=True) + eps)

        x_dev = x_cpu.to(device)
        w_dev = w_cpu.to(device)
        if use_npu_events:
            import torch_npu
            if torch_npu.get_npu_format(x_dev) != 2:
                raise RuntimeError(f"Expected ND format (2), got {torch_npu.get_npu_format(x_dev)}")

        seed_errors = []
        for fn in (unfused_baseline, stage2_candidate):
            result = fn(x_dev, w_dev).cpu()
            if result.shape != y_ref64.shape or not bool(torch.isfinite(result).all()):
                all_parity_ok = False
                continue
            err = float((result.double() - y_ref64).abs().max())
            seed_errors.append(err)
            max_err_seen = max(max_err_seen, err)
            if err >= 2e-5:
                all_parity_ok = False

        order = [i % 2 for i in range(rounds)]
        random.Random(seed).shuffle(order)
        base_us, cand_us = [], []
        for rev in order:
            pair = {}
            for tag, fn in (("cand", stage2_candidate), ("base", unfused_baseline)) if rev else (("base", unfused_baseline), ("cand", stage2_candidate)):
                if use_npu_events:
                    ev0 = torch.npu.Event(enable_timing=True)
                    ev1 = torch.npu.Event(enable_timing=True)
                    ev0.record()
                    fn(x_dev, w_dev)
                    ev1.record()
                    torch.npu.synchronize()
                    pair[tag] = ev0.elapsed_time(ev1) * 1000.0
                else:
                    t0 = time.perf_counter_ns()
                    fn(x_dev, w_dev)
                    t1 = time.perf_counter_ns()
                    pair[tag] = (t1 - t0) / 1000.0
            base_us.append(pair["base"])
            cand_us.append(pair["cand"])
        st = _paired_summary(base_us, cand_us)
        st["seed"] = seed
        st["max_abs_err_vs_fp64"] = max(seed_errors) if len(seed_errors) == 2 else None
        seed_reports.append(st)

    return {
        "mission_id": spec["mission_id"],
        "kind": spec["kind"],
        "evidence_kind": "ascend_g42_stage2_npu" if use_npu_events else "cpu_g42_stage2_dry_run",
        "device": dev_name,
        "cards": spec["cards"],
        "mode": mode,
        "rows": rows,
        "block_m": block_m,
        "block_k": block_k,
        "parity_ok": all_parity_ok,
        "max_abs_err_vs_fp64": max_err_seen,
        "baseline_median_us": seed_reports[0]["baseline_median_us"],
        "candidate_median_us": seed_reports[0]["candidate_median_us"],
        "screening": seed_reports[0],
        "confirmation": seed_reports[1:],
        "refutation_cuts": [],
    }


# ---------------------------------------------------------------------------
# Mission D: Astra's Real-Checkpoint `benchmarks/ascend-hcpre/ffn_probe.py` Wrapper
# ---------------------------------------------------------------------------

def run_hcpre_ffn_probe(spec: dict, backend: str) -> dict:
    script = HERE / "benchmarks" / "ascend-hcpre" / "ffn_probe.py"
    if backend != "ascend":
        return {
            "mission_id": spec["mission_id"],
            "kind": spec["kind"],
            "evidence_kind": "cpu_dry_run_requires_npu_hc_pre_v3",
            "device": "CPU",
            "cards": spec["cards"],
            "parity_ok": False,
            "baseline_median_us": 0.0,
            "candidate_median_us": 0.0,
            "confirmation": [],
            "script": str(script),
            "note": "ffn_probe.py requires real Ascend NPU with torch.ops._C_ascend.npu_hc_pre_v3 and RKF_MODEL_DIR.",
        }
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
    return {
        "mission_id": spec["mission_id"],
        "kind": spec["kind"],
        "evidence_kind": "ascend_hcpre_ffn_probe",
        "cards": spec["cards"],
        "exit_code": proc.returncode,
        "parity_ok": False,  # A subprocess exit code does not prove numerical parity.
        "stdout_tail": proc.stdout[-1000:],
        "stderr_tail": proc.stderr[-1000:],
        "baseline_median_us": 0.0,
        "candidate_median_us": 0.0,
        "confirmation": [],
    }


def dispatch_mission(spec: dict, backend: str) -> dict:
    kind = spec["kind"]
    if kind == "selection_224351_single":
        return run_selection_single(spec, backend=backend)
    if kind == "selection_224351_hccl_group":
        return run_selection_hccl_group(spec, backend=backend)
    if kind == "g42_stage2_single":
        return run_g42_stage2_single(spec, backend=backend)
    if kind == "hcpre_ffn_probe":
        return run_hcpre_ffn_probe(spec, backend=backend)
    raise ValueError(f"unknown mission kind {kind!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "ascend"), default="cpu")
    parser.add_argument("--spec", type=Path, help="Path to mission spec JSON")
    parser.add_argument("--spec-json", type=str, help="Inline mission spec JSON")
    parser.add_argument("--out", type=Path, help="Output path for atomic receipt JSON")
    args = parser.parse_args()

    if args.spec is not None:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
    elif args.spec_json is not None:
        spec = json.loads(args.spec_json)
    else:
        parser.error("Provide either --spec or --spec-json")

    receipt = dispatch_mission(spec, backend=args.backend)
    receipt["device_output_checked"] = (args.backend == "ascend" and receipt.get("parity_ok") is True
                                        and receipt["evidence_kind"].startswith("ascend_"))
    rendered = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
