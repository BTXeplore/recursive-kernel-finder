"""Lower ordered sparse gathers to read-only 4 KiB MFlashKV batches."""

import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryFile
from typing import NamedTuple

from formula_cuda import write_atomic


PAGE = 4096
U32 = (1 << 32) - 1
U64 = (1 << 64) - 1
UPSTREAM = "d9abc9d4d152347b2ddcc4bfca6352596f69c326"


class Copy(NamedTuple):
    slot: int
    offset: int
    length: int
    reader: int
    destination: int


class Batch(NamedTuple):
    phase: int
    rank: int
    blocks: tuple
    copies: tuple


def unsigned(value, limit, label):
    if type(value) is not int or not 0 <= value <= limit:
        raise ValueError(f"{label} must be an integer in [0, {limit}]")
    return value


def compile_plans(trace, staging_pages):
    if unsigned(staging_pages, U32, "staging pages") == 0:
        raise ValueError("at least one staging page is required")
    if not isinstance(trace, dict) or not isinstance(trace.get("readers"), list):
        raise ValueError("trace needs a reader list")
    blocks = unsigned(trace.get("block_count"), (1 << 52), "namespace block count")
    readers = trace["readers"]
    unsigned(len(readers), U32, "reader count")
    sizes = []
    groups = defaultdict(list)
    for index, reader in enumerate(readers):
        if not isinstance(reader, dict) or not isinstance(reader.get("ranges"), list):
            raise ValueError(f"reader {index} needs a list of byte ranges")
        rank = unsigned(reader.get("rank"), U32, "rank")
        phase = unsigned(reader.get("phase", 0), U32, "phase")
        ranges = []
        size = 0
        for span in reader["ranges"]:
            if not isinstance(span, (tuple, list)) or len(span) != 2:
                raise ValueError("each range is [byte offset, byte length]")
            start, length = (unsigned(v, U64, "byte range") for v in span)
            if start + length > blocks * PAGE:
                raise ValueError(f"reader {index} range exceeds the link namespace")
            ranges.append((start, length))
            size = unsigned(size + length, U64, "reader output size")
        sizes.append(size)
        groups[phase, rank].append((index, ranges))

    def batches(share):
        result = []
        for (phase, rank), audience in sorted(groups.items()):
            runs = [audience] if share else ([reader] for reader in audience)
            for run in runs:
                pages = defaultdict(list)
                for reader, ranges in run:
                    dest = 0
                    for start, length in ranges:
                        while length:
                            block, offset = divmod(start, PAGE)
                            count = min(length, PAGE - offset)
                            pages[block].append((offset, count, reader, dest))
                            start += count
                            dest += count
                            length -= count
                order = list(pages)
                for first in range(0, len(order), staging_pages):
                    ids = tuple(order[first:first + staging_pages])
                    copies = tuple(Copy(slot, *part) for slot, block in enumerate(ids)
                                   for part in pages[block])
                    result.append(Batch(phase, rank, ids, copies))
        return result

    return sizes, {"per_reader": batches(False), "shared_pages": batches(True)}


def metrics(batches, depth):
    if unsigned(depth, U32, "queue depth") < 2:
        raise ValueError("queue depth must reserve one empty slot")
    counts = [len(b.blocks) for b in batches]
    return {"read_requests": sum(counts), "payload_bytes": sum(counts) * PAGE,
            "submit_finish_pairs": len(counts),
            "queue_waves": sum((n + depth - 2) // (depth - 1) for n in counts),
            "peak_staging_bytes": max(counts, default=0) * PAGE}


def read_at(image, offset, length):
    image.seek(offset)
    data = image.read(length)
    if len(data) != length:
        raise ValueError(f"incomplete backing image at byte {offset}")
    return data


def replay(image, sizes, batches):
    outputs = [bytearray(size) for size in sizes]
    for batch in batches:
        pages = [read_at(image, block * PAGE, PAGE) for block in batch.blocks]
        for slot, offset, length, reader, dest in batch.copies:
            outputs[reader][dest:dest + length] = pages[slot][offset:offset + length]
    return outputs


def emit_header(sizes, batches, variant=None):
    if variant not in (None, "per_reader", "shared_pages"):
        raise ValueError("invalid native plan variant")
    namespace = "rkf_mflashkv_plan" if variant is None else "rkf_mflashkv_plan_" + variant
    lines = ['#pragma once', '#include "mflashkv_read.hpp"', '',
             f'namespace {namespace} {{', 'using namespace rkf_mflashkv;']
    def array(kind, name, entries):
        lines.append(f"inline constexpr std::array<{kind}, {len(entries)}> {name} = {{{{")
        lines.extend(f"    {e}," for e in entries)
        lines.append("}};")
    array("uint64_t", "output_bytes", [f"{s}ULL" for s in sizes])
    records = []
    for i, (phase, rank, blocks, copies) in enumerate(batches):
        array("uint64_t", f"blocks_{i}", [f"{n}ULL" for n in blocks])
        array("Copy", f"copies_{i}", [
            f"{{{c.slot}u, {c.offset}u, {c.length}u, {c.reader}u, {c.destination}ULL}}"
            for c in copies])
        records.append(f"{{{phase}u, {rank}u, blocks_{i}.data(), {len(blocks)}u, "
                       f"copies_{i}.data(), copies_{i}.size()}}")
    array("Batch", "batches", records)
    return "\n".join([*lines, "} // namespace " + namespace, ""])


def fixture_case(epoch):
    """Use the generated #224351 selector and its archived independent output hashes."""
    from .offline_campaign import selection_input
    from .summary_search import run, synthesize

    path = Path(__file__).with_name("evidence") / "offline-20261207/fixture-224351.json"
    fixture = json.loads(path.read_bytes())
    unsigned(epoch, len(fixture["inputs"]) - 1, "fixture epoch")
    sample = fixture["inputs"][epoch]
    domain, prices = selection_input(fixture["case_id"])
    program = synthesize(domain, prices)["generated"]
    ports = run(domain, program, sample["scores"],
                lambda rank, table, i: sample["values"][table][i])
    # Each archived packed value is byte zero of a synthetic 256-byte KV record.
    width = 256
    image = bytearray()
    bases = {}
    for table, values in sorted(sample["values"].items()):
        bases[table] = len(image)
        for i, value in enumerate(values):
            key = f"{sample['seed']}/{table}/{i}".encode()
            image.extend(bytes([value]) + hashlib.shake_256(key).digest(width - 1))
    image.extend(bytes(-len(image) % PAGE))
    readers = [{"rank": r.rank, "ranges": [[bases[r.value_key] + i * width, width]
                                           for i, _, _ in port]}
               for r, port in zip(domain.readers, ports, strict=True)]

    def verify(outputs):
        digests = []
        for output, port in zip(outputs, ports, strict=True):
            digest = hashlib.sha256()
            for j, (row, score, _) in enumerate(port):
                byte = output[j * width]
                digest.update(struct.pack("<Ifbb", row, score, ((byte & 15) ^ 8) - 8,
                                          ((byte >> 4) ^ 8) - 8))
            digests.append(digest.hexdigest())
        if digests != sample["reader_sha256"]:
            raise ValueError("paged gather disagrees with archived #224351 reader hashes")
        return digests

    return {"block_count": len(image) // PAGE, "readers": readers}, image, verify


def evaluate(trace, staging_pages, depth, image=None, verify=None, *, native_plan=None):
    sizes, plans = compile_plans(trace, staging_pages)
    stats = {name: metrics(plan, depth) for name, plan in plans.items()}
    selected = min(stats, key=lambda name: (stats[name]["read_requests"],
                                             stats[name]["submit_finish_pairs"]))
    chosen = native_plan or selected
    if chosen not in plans:
        raise ValueError(f"unknown read plan: {chosen}")
    record = {"upstream_commit": UPSTREAM, "block_bytes": PAGE, "queue_depth": depth,
              "staging_pages": staging_pages, "reader_bytes": sizes, "candidates": stats,
              "selected_by_io_counts": selected, "native_plan": chosen, "evidence": "plan_only"}
    if image is not None:
        image.seek(0, 2)
        if image.tell() < trace["block_count"] * PAGE:
            raise ValueError("backing image is shorter than the declared namespace")
        expected = [b"".join(read_at(image, start, length) for start, length in r["ranges"])
                    for r in trace["readers"]]
        for name, plan in plans.items():
            actual = replay(image, sizes, plan)
            if actual != expected:
                raise ValueError(f"{name}: output differs from ordered byte-range reads")
            if verify:
                record["archive_reader_sha256"] = verify(actual)
        record["evidence"] = "cpu_file_replay"
        record["output_sha256"] = [hashlib.sha256(data).hexdigest() for data in expected]
    return record, sizes, plans[chosen]


def add_arguments(sub):
    p = sub.add_parser("mflashkv", help="plan sparse KV gathers and replay ordered outputs")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--trace", type=Path, help="JSON with block_count and reader byte ranges")
    source.add_argument("--epoch", type=int, help="published #224351 input (0..11, default 0)")
    p.add_argument("--image", type=Path, help="regular file backing a custom trace")
    p.add_argument("--staging-pages", type=int, default=8)
    p.add_argument("--queue-depth", type=int, default=256)
    p.add_argument("--plan", choices=("per_reader", "shared_pages"),
                   help="choose the native plan for A/B (default: minimize reads, then batches)")
    p.add_argument("--emit-header", type=Path, help="emit the selected native C++17 read plan")
    p.add_argument("--output", type=Path, help="save the evidence JSON (default stdout)")


def execute(args):
    paths = [p.resolve() for p in (args.trace, args.image) if p is not None]
    for output in (args.emit_header, args.output):
        if output is not None:
            if any(output.resolve() == p or (p.exists() and output.exists() and output.samefile(p))
                   for p in paths):
                raise ValueError("each output needs its own path, separate from the inputs")
            paths.append(output.resolve())
    if args.trace is None:
        if args.image is not None:
            raise ValueError("--image requires --trace")
        epoch = 0 if args.epoch is None else args.epoch
        trace, backing, verify = fixture_case(epoch)
        with TemporaryFile() as image:
            image.write(backing)
            record, sizes, plan = evaluate(trace, args.staging_pages, args.queue_depth, image,
                                           verify, native_plan=args.plan)
        record["case_id"], record["epoch"], record["synthetic_row_bytes"] = 224351, epoch, 256
    else:
        trace = json.loads(args.trace.read_bytes())
        if args.image is None:
            record, sizes, plan = evaluate(trace, args.staging_pages, args.queue_depth,
                                           native_plan=args.plan)
        else:
            if not args.image.is_file():
                raise ValueError("--image must be a regular backing file")
            with args.image.open("rb") as image:
                record, sizes, plan = evaluate(trace, args.staging_pages, args.queue_depth,
                                               image, native_plan=args.plan)
    record["trace_sha256"] = hashlib.sha256(json.dumps(
        trace, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if args.emit_header:
        write_atomic(args.emit_header, emit_header(sizes, plan, args.plan))
    data = json.dumps(record, indent=2) + "\n"
    if args.output:
        write_atomic(args.output, data)
    else:
        print(data, end="")
