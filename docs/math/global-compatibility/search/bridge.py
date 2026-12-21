"""Offline source and resource checks for the frozen v21 one-edit search."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys

from compat_0731 import BASE, BUDGET, CANDIDATES, WEIGHTS, load, require
from rules import ORDER, SEEDS, SIDES, TAGS, fuzz, review

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCREEN = ROOT/"screen"
LOCK = ROOT/"LOCK.json"
PIN = "67f684923d4c70e460ba6fc7fe4c48d87fe1be5bcc2b2ae16c5a9330cf469e18"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


PINS = load((HERE/"fingerprints.json").read_bytes())
require(canonical(PINS) == PIN, "frozen fingerprint manifest changed")
require(TAGS[1:] == CANDIDATES and Counter(SIDES) == WEIGHTS, "table identity")


def join(readers, demands=()):
    """All consumers must admit ONE tag. Simultaneous allocations are unioned by identity."""
    require(bool(readers), "empty reader set")
    tags = set.intersection(*(set(s) for s in readers))
    live = BASE.copy()
    for allocation, pool, size in demands:
        require(pool in BUDGET and type(size) is int and size > 0 and size % 32 == 0,
                "invalid allocation")
        require(live.setdefault(allocation, (pool, size)) == (pool, size), "allocation disagrees")
    used = {p: sum(size for pool, size in live.values() if pool == p) for p in BUDGET}
    overflow = {k: used[k]-cap for k, cap in BUDGET.items() if used[k] > cap}
    return dict(feasible=sorted(tags) if not overflow else [], used_bytes=used, excess_bytes=overflow)


def counterexamples():
    # Synthetic acceptance sets for A, B and C. No measurements are imputed.
    allowed = [{"dl2", "dl3"}, {"dl3", "row4"}, {"row4", "dl2"}]
    pairs = [join(p)["feasible"] for p in combinations(allowed, 2)]
    extras = [(r, "UB", 192) for r in "ABC"]
    require(all(join([{"dl2"}], p)["feasible"] for p in combinations(extras, 2)), "pair overflow")
    return dict(synthetic=True, pair_choices=pairs, shared_choice=join(allowed)["feasible"],
                pair_extra_ub_bytes=384, triple_extra_ub_bytes=576,
                triple_overflow=join([{"dl2"}], extras)["excess_bytes"])


def expected_topology():
    order = ["attention"] + ["bridge", "moe", "shared", "add", "tp", "bridge", "attention"]*42
    order += ["bridge", "moe", "shared", "add", "tp", "post"]
    graph = dict(sides=SIDES, order=order, aux_indices=[81, 83])
    require(canonical(graph) == PINS["topology_sha256"], "frozen graph")
    return graph


def topology(graph):
    require(graph["topology"] == expected_topology(), "reader graph")
    ranks = graph["backbone_sha256"]
    require(set(ranks) == set(map(str, range(8))) and
            all(re.fullmatch("[0-9a-f]{64}", v) for v in ranks.values()), "rank coverage")


def reader_slots():
    # State (0,1,2) -> next bridge, or the final post. Slot 3 occurs twice in MoE.
    # C's 5 is returned externally and never fed into the next bridge by this graph.
    slots = {"A": (0, 1, 2, 3, 4, 3), "B": (0, 1, 2, 3), "C": (0, 1, 2, 3, 5)}
    return [slots[side] for side in expected_topology()["sides"]]


READERS = reader_slots()


def lane_check(row, col):
    """Decode the actual six-stride instructions, when external sources are supplied."""
    def parse(fields):
        *operands, strides = fields
        return (*map(int, operands), list(map(int, strides.split(","))))

    body = row.split("void SinkhornNormalizeRows8(", 1)[1].split("void SinkhornNormalizeCols8(", 1)[0]
    pattern = (r"Mul\(combMat\[(\d+)\], combMat\[(\d+)\], red, (\d+), (\d+), "
               r"\{([0-9, ]+)\}\);")
    calls = re.findall(r"Add\(tmp, combMat\[(\d+)\], combMat\[(\d+)\], (\d+), (\d+), "
                       r"\{([0-9, ]+)\}\);", col)
    require(len(calls) == 1 and re.search(r"Add\(red,\s+tmp,\s+tmp\[32\],\s+32\)", col),
            "column reduction")
    validate_lanes([parse(fields) for fields in re.findall(pattern, body)], parse(calls[0]))


def validate_lanes(rows, column):
    """Model strides in 32-byte blocks and check the ordered FP32 operands."""
    def lanes(offsets, width, repeat, strides):
        block, step = strides[:3], strides[3:]
        require(len(step) == 3 and 0 < width <= 64 and 0 < repeat <= 255, "instruction")
        for r in range(repeat):
            for lane in range(width):
                yield tuple(off + 8*(r*rep + (lane//8)*blk) + lane%8
                            for off, rep, blk in zip(offsets, step, block, strict=True))

    observed = Counter()
    for d, a, width, rep, strides in rows:
        observed.update(lanes((d, a, 0), width, rep, strides))
    expected = Counter((i, i, i//32*8 + i%8) for i in range(128))
    require(observed == expected, "row broadcasts or multiplicity")
    a, b, width, rep, strides = column
    tmp = {}
    for d, left, right in lanes((0, a, b), width, rep, strides):
        require(0 <= d < 64 and d not in tmp, "tmp overlap or overflow")
        tmp[d] = left, right
    require(all((tmp.get(i), tmp.get(32+i)) == ((i, i+32), (i+64, i+96)) for i in range(32)),
            "ordered column pairs")


def tile_check():
    """v21 has fixed fn, tile offsets and lengths per engine. Check both ping-pong slots."""
    saved = 0
    # 2D is gated at M <= 3072. The other path always uses 16 tiles.
    for mdim in (1, 2, 3, 4, 6, 8, 12, 24):
        kdim = 24//mdim
        split = ((16384+kdim-1)//kdim+255)//256*256
        for start in range(0, 16384, split):
            end = min(16384, start+split)
            tiles = [(k, min(1024, end-k)) for k in range(start, end, 1024)]
            require(len(tiles) <= (16 if mdim == 24 else 8), "tile array")
            index, slots = 0, [None, None]
            for call in range(128):
                for k, count in tiles:
                    require(count > 0 and count % 128 == 0 and count*32 <= 32768, "tile length")
                    if len(tiles) != 1 or index < 2:
                        slots[index % 2] = (k, count)
                    elif mdim == 1 and call < 3:  # ceil(96 / 32)
                        saved += 24*count*4
                    require(slots[index % 2] == (k, count), "stale weight slot")
                    index += 1
    require(saved == 24*16384*4, "M=96 weight-copy payload")
    return saved


def check_storage(src):
    """Trace the explicit reservations and no-alias assumptions used in the static budget."""
    # The two vector paths have mutually exclusive workers and the same three buffers.
    allocations = re.findall(r"InitBuffer\((\w+), (.*?)\);", src)
    terms = {"256 * 1024": 256*1024, "64 * 1024": 65536,
             "HIDDEN_SIZE * sizeof(float)": 4096*4, "7680": 7680, "168 * 1024": 168*1024}
    expected = Counter()
    for name, (pool, size) in BASE.items():
        symbol = "gammaFp32" if name == "gamma" else name.lower()
        expected[symbol+"Buf_", size] = 2 if pool == "UB" else 1
    require(Counter((key, terms.get(expr)) for key, expr in allocations) == expected, "worker budget")
    constants = dict(re.findall(r"\b(\w+)\s*=\s*(\d+);", src))
    require(all(constants.get(k) == str(n) for k, n in
                (("HIDDEN_SIZE", 4096), ("META_VEC_SINK", 1048), ("META_PRE_ROWS", 1368))), "vector layout")
    offsets = set(re.findall(r"(\w+)\s*=\s*vecBuf\[(\d+)\]", src))
    require({("combMat", "96"), ("red", "224"), ("tmp", "256")} <= offsets, "vector alias")
    require(re.search(r"l1bIdx_\s*=\s*0\b", src) and re.search(r"l1bIdx_\+\+", src), "slot index")


def rebuild(root):
    """Recreate sources in memory. Only the exact archived generator is accepted."""
    root = root.resolve(strict=True)
    for folder, files in PINS["external"].items():
        if folder == "judge" and not (root/folder).exists():
            continue
        for name, expected in files.items():
            require(digest(root/folder/name) == expected, "external revision "+folder+"/"+name)
    if (root/"judge").exists():
        topology(load((root/"judge/graph.json").read_bytes()))
    for name, expected in PINS["sources"]["gold"].items():
        require(digest(root/"gold"/name) == expected, "gold byte drift")
    # Restrict lookup to the checked external package. Leave no bytecode in that tree.
    from importlib.util import module_from_spec, spec_from_file_location
    name = "_rkf_0731_external"
    require(not any(k == name or k.startswith(name+".") for k in sys.modules), "duplicate generator")
    spec = spec_from_file_location(name, root/"direct/__init__.py")
    package = module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.modules[name] = package
    try:
        spec.loader.exec_module(package)
        from _rkf_0731_external import generate as generator
        require(generator.TAGS == TAGS and generator.DIGESTS == PINS["sources"]["gold"], "generator identity")
        raw = {f: (root/"gold"/f).read_text(encoding="utf8") for f in generator.DIGESTS}
        kernel = "mk_p0_3_kernel.cpp"
        bodies = generator.programs(raw[kernel])
        snapshot = any((root/t).exists() for t in TAGS)
        if snapshot:
            generator.generate(root/"gold", root, check=True)
    finally:
        sys.dont_write_bytecode = old
        for key in tuple(sys.modules):
            if key == name or key.startswith(name+"."):
                del sys.modules[key]
    for tag, body in bodies.items():
        module = "rkf_"+tag
        generated = {f.replace("mk_p0_3", module): sha256(s.replace("mk_p0_3", module).encode()).hexdigest()
                     for f, s in {**raw, kernel: body}.items()}
        require(generated == PINS["sources"][tag], "regenerated file drift "+tag)
        check_storage(body)
    for tag in ("row2", "row4"):
        lane_check(bodies[tag], bodies["dl3"])
    return dict(status="verified", generated_files=3*len(bodies), existing_outputs_checked=snapshot,
                judge_checked=(root/"judge").exists(), storage_and_lanes_checked=True)


def sources(root=None):
    reconstruction = (rebuild(root) if root is not None else
                      dict(status="skipped", reason="--sources not supplied", storage_and_lanes_checked=False))
    kernels = {t: PINS["sources"][t][f"rkf_{t}_kernel.cpp"] for t in TAGS}
    counts = Counter(slot for row in READERS for slot in row)
    return dict(source_reconstruction=reconstruction, frozen_kernel_sha256=kernels,
                per_worker=join([TAGS]), budget_bytes=BUDGET,
                dl2_M96_skipped_copy_payload_bytes=tile_check(),
                bridge_count=len(READERS), reader_edges_by_slot=[counts[i] for i in range(6)],
                exported_aux=[81, 83], compiled_by_this_check=False,
                comparison="finite max absolute delta zero, signed zeros compare equal",
                concurrency="serialized on one device stream, fixed v21 per-device workspace")
