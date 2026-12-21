"""Offline witness for the four-stream post operation. Python 3.11+, standard library only."""
import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


TAGS = ("gold", "row2", "r2pair", "r2sub")
H, D = 4096, 16384
PIN = "f5f46a2b04d5005566cbce8a6796886a37350bd72cce22d68075f50269744d2a"
RECORD = Path(__file__).with_name("post.json")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(blob):
    return sha256(blob).hexdigest()


def seal(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def integer(expr, **env):
    """Only the tiny integer address grammar in the frozen sources."""
    names = dict(HIDDEN_SIZE=H, HC_MULT=4, HC_DIM=D, **env)
    expr = re.sub(r"static_cast<uint(?:16|32|64)_t>", "", expr)

    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name):
            return names[node.id]
        if isinstance(node, ast.BinOp):
            a, b = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return a+b
            if isinstance(node.op, ast.Sub):
                return a-b
            if isinstance(node.op, ast.Mult):
                return a*b
            if isinstance(node.op, ast.Div) and b > 0 and a % b == 0:
                return a//b
        raise ValueError("unsupported address expression")
    return walk(ast.parse(expr, mode="eval").body)


def address(text, **env):
    m = re.fullmatch(r"(\w+)(?:\[(.+)\])?", text)
    check(m, "unsupported operand")
    return m[1].rstrip("_"), integer(m[2] or "0", **env)


def compact(text):
    return re.sub(r"\s+", "", re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S))


def section(src, label):
    start = src.index("void "+label+"(")
    stop = src.index("\n}\n", start)+2
    return src[start:stop]


def calls(body, pattern):
    return [(op, arg.split(",")) for op, arg in re.findall(r"("+pattern+r")\(([^;]*)\);", body)]


def ordered_plan():
    # One vector lane per stream. The feature block is 0 for branch, 1..4 for residuals.
    # Coefficient indices are relative to either p or C, as specified in the record.
    return [[[0, s]]+[[1+i, 4*i+s] for i in range(4)] for s in range(4)]


def parse_math(body, width):
    """Decode Muls/Axpy chains, respecting the alternating scratch registers on subrows."""
    full = width == H
    ops = calls(body, "Cast|Muls|Axpy")
    env = dict(tileLen=width)
    plans = [[] for _ in range(4)]
    check([op for op, _ in ops[-2:]] == ["Cast", "Cast"], "missing conversion pair")
    rounded, widened = [args for op, args in ops[-2:]]
    dest = "dstB" if full else "dstBf16"
    check(rounded[:2] == [dest, "acc"] and widened[:2] == ["acc", dest], "cast provenance")
    check([a[2].split("::")[-1] for a in (rounded, widened)] == ["CAST_RINT", "CAST_NONE"],
          "slot 0 rounding order")
    check(all(integer(a[3], **env) == (width if full else 4*width)
              for a in (rounded, widened)), "rounding extent")
    if full:
        check(re.search(r"for\(uint32_ts=0;s<HC_MULT;\+\+s\)", body), "stream range")
    for s in range(4 if full else 1):
        loaded = {}
        env["s"] = s
        for op, (dst, source, factor, count) in ops[:-2]:
            dname, d = address(dst, **env)
            name, offset = address(source, **env)
            size = integer(count, **env)
            if op == "Cast":
                check(factor.endswith("::CAST_NONE") and name == ("inBf16" if full else "src"),
                      "BF16 source widening")
                check(size % width == offset % width == d % width == 0 and offset+size <= 5*width,
                      "input block alignment")
                for j in range(0, size, width):
                    loaded[dname, d+j] = (offset+j)//width
                continue
            check(dname == "acc" and d % width == 0 and size == width, "accumulator address")
            lane = s if full else d//width
            check(0 <= lane < 4 and (not full or d == 0), "output stream")
            key, coef = address(factor, **env)
            first = not plans[lane]
            check((op, key) == (("Muls", "pReg") if first else ("Axpy", "cReg")),
                  "ordered multiply/add")
            plans[lane].append([loaded[name, offset], coef])
    check(plans == ordered_plan(), "branch or C orientation")
    return plans


def binding_checks(src, kernel):
    binding = compact(src)
    check("kMaxSinglePassM=16384" in binding and "r0+=kMaxSinglePassM" in binding, "chunk")
    alloc = re.findall(r"at::Tensor(\w+)=at::empty\(\{([M,\d]+)\},(\w+)\)", binding)
    check(("residual_next", "M,4,4096", "bf16_opts") in alloc, "slot 0 allocation")
    check(re.search(r"bf16_opts=branch_out\.options\(\)", binding)
          and "branch_out.scalar_type()==at::kBFloat16" in binding, "slot 0 type")
    returns = [v.split(",") for v in re.findall(r"returnstd::make_tuple\(([^)]*)\)", binding)]
    check(len(returns) == 3 and [v[0] for v in returns] == ["residual_next"]*2+["rn"]
          and all(len(v) == 6 for v in returns), "six outputs including zero row and meta")
    strides = {name:integer(expr, r0=1) for name, expr in
               re.findall(r"static_cast<uint8_t\*>\((\w+)\.data_ptr\(\)\)\+(r0\*[\d*]+);", binding)}
    expected = dict(branch_out=2*H, residual_prev=2*D, post_prev=16, comb_prev=64, residual_next=2*D)
    check(all(strides.get(k) == v for k, v in expected.items()), "chunk byte pitches")
    gm = Counter(re.findall(r"(\w+)_\.SetGlobalBuffer\(\(__gm__(\w+)\*\)(\w+)\)", kernel))
    for name, tensor, ty in (("branchGm", "branchOut", "bfloat16_t"),
                             ("resPrevGm", "residualPrev", "bfloat16_t"),
                             ("postPrevGm", "postPrev", "float"),
                             ("combPrevGm", "combPrev", "float"),
                             ("resNextGm", "residualNext", "bfloat16_t"),
                             ("wsGm", "workspace", "float")):
        check(gm[name, ty, tensor] == 2, "both dispatch workers require identical types")
    return list(expected.values())


def transfers(text):
    return [args for _, args in calls(text, "DataCopyPad|DataCopy")]


def dma_checks(kernel, full, mix):
    """Decode the DMA base expressions, vector extents and the three strided descriptors."""
    tiny = kernel.split("if(M_<=24){", 1)[1].split("return;", 1)[0]
    check("h0=(vId_%hParts)*tileLen" in tiny and "m=vId_/hParts" in tiny, "subrow partition")
    check("hParts<<1" in tiny and "maxP=NUM_AIV/M_" in tiny, "subrow count")
    check("tileLen=HIDDEN_SIZE/hParts" in tiny, "tile extent")
    check("pBase=META_POST_PREV+r*4" in full and "cBase=META_COMB_PREV+r*16" in full, "metadata pitch")
    for body, offsets in ((tiny, ("META_POST_PREV", "META_COMB_PREV")), (full, ("pBase", "cBase"))):
        for (reg, n), base in zip((("pReg", 4), ("cReg", 16)), offsets):
            check(re.search(r"i<"+str(n)+r";\+\+i\)"+reg+r"\[i\]=metaUb_?\.GetValue\("+base+r"\+i\)",
                            body), "coefficient register order")
    # Distinct nonzero values distinguish global rows, local workspace rows, and the ping-pong base.
    for g in (0, 1, 95, 16383):
        env = dict(gRow=g, wRow=7, xSlotBase=31*D, bgRow0=g, ngRow=g, nextAGRow0=g,
                   localCount=6, nextACount=3, META_POST_PREV=656, META_COMB_PREV=688)
        for body, count in ((full, 6), (mix, 3)):
            loads = []
            for args in transfers(body):
                if not re.match(r"(branch|resPrev|postPrev|combPrev)Gm", args[1]):
                    continue
                name, addr = address(args[1], **env)
                _, local = address(args[0], **env)
                length = args[2] if args[2] == "pPost" else integer(args[2], **env)
                loads.append((name, addr, local, length))
            expected = [("postPrevGm", 4*g, 656, "pPost"), ("combPrevGm", 16*g, 688, 16*count)]
            expected += [("branchGm", H*g, 0, H), ("resPrevGm", D*g, H, D)]*(2 if body == full else 1)
            check(loads == expected, "full input map or preload")
        for s in range(4):
            stores = [(address(a[0], s=s, **env), a[1], integer(a[2], **env))
                      for a in transfers(full) if a[0].startswith(("resNextGm", "wsXGmBase"))]
            check(stores == [(("resNextGm", g*D+s*H), "dstB", H),
                             (("wsXGmBase", 7*D+s*H), "acc", H)], "full row stores")
        for width in (1024, 2048):
            for start in range(0, H, width):
                values = dict(env, m=g, h0=start, tileLen=width)
                for args in transfers(tiny):
                    if "h0" not in ",".join(args):
                        continue
                    dst, src = (address(a, **values) for a in args[:2])
                    expected = {"tileLen": (("inBf16", 0), ("branchGm", g*H+start)),
                                "rp": (("inBf16", width), ("resPrevGm", g*D+start)),
                                "rnOutP": (("resNextGm", g*D+start), ("outBf16", 0)),
                                "wsOutP": (("wsGm", (31+g)*D+start), ("wsFp32", 0))}
                    check((dst, src) == expected[args[2]], "tile addresses")
                check(sum("h0" in ",".join(a) for a in transfers(tiny)) == 4, "tile transfer count")
    for width in (1024, 2048):
        for name, size, read in (("rp", 2, True), ("rnOutP", 2, False), ("wsOutP", 4, False)):
            fields = re.search(r"DataCopyParams"+name+r"\{([^}]+)\}", tiny)[1]
            count, length, sgap, dgap = [integer(x, tileLen=width) for x in fields.split(",")]
            gap = (H-width)*size//32
            check(count == 4 and length*32 == width*size
                  and (sgap, dgap) == ((gap, 0) if read else (0, gap)), "DMA 32-byte strides")
    check(kernel.count("ProjectSegmentsWithA2(wsGm[") == 2, "workspace projection readers")
    check(kernel.count("RunMixAndRmsNormBatchFromWsX(&pipe_,wsGm_[") == 2, "mix readers")
    check(len([args for args in transfers(kernel) if args[0].startswith("resNextGm")]) == 3
          and not any(args[1].startswith("resNextGm") for args in transfers(kernel)), "slot 0 DMA roles")
    env = dict(wsRowStart=3, rowWsOff=5*D, r=2, lRow0=11, localStart=8, xSlotBase=37*D)
    reads = [(address(d), address(x, **env), integer(size)) for d, x, size in
             (a for a in transfers(kernel) if a[0].startswith("sIn["))]
    check(reads == [(("sIn", off), ("wsXGmBase" if i < 4 else "wsGm", row*D+off), 2*H)
                    for i, (row, off) in enumerate(((3, 0), (3, 2*H), (5, 2*H), (6, 0),
                                                    (48, 0), (48, 2*H), (45, 0), (45, 2*H)))],
          "internal mix reads rounded workspace")
    ops = calls(mix, "Muls|Axpy|Add|Cast")
    streams = [(op, address(a[1]), a[2]) for op, a in ops
               if op in ("Muls", "Axpy") and a[1].startswith("sIn")]
    check(streams == [("Axpy" if i else "Muls", ("sIn", i*H), "p"+str(i)) for i in range(4)],
          "four-stream weighted reader")
    mean = [(address(a[1]), address(a[2])) for op, a in ops if op == "Add" and a[1].startswith("sIn")]
    check(mean == [(("sIn", 0), ("sIn", H)), (("sIn", 2*H), ("sIn", 3*H))]
          and any(op == "Muls" and a[2] == "0.25f" for op, a in ops)
          and any(op == "Cast" and a[0] == "auxB" and a[1] == "workFp32" for op, a in ops),
          "optional mean reader")


def regions(src):
    keys = ("ComputeHcPostTileSubRow", "RunHcPostFullRowsStreamPingPong",
            "RunMixAndRmsNormBatchFromWsX", "SinkhornNormalizeRows8")
    return [section(src, label) for label in keys]


def source_witness(root):
    """Read exactly the three build inputs per arm. No source, paths, or connection data in output."""
    arms, shared = {}, None
    for tag in TAGS:
        mod = "mk_p0_3" if tag == "gold" else "rkf_"+tag
        build, bridge, kernel = [(root/tag/f).read_bytes() for f in
                                 ("CMakeLists.txt", mod+"_binding.cpp", mod+"_kernel.cpp")]
        src = kernel.decode("utf8")
        tiny, full, mix, row = regions(src)
        unchanged = [blob.replace(mod.encode(), b"MODULE") for blob in
                     (build, bridge, src.replace(row, "", 1).encode())]
        if shared is None:
            shared = unchanged
        check(shared == unchanged, "edit outside row normalization")
        whole = compact(src)
        constants = dict(re.findall(r"constexpruint32_t(\w+)=(\d+);", whole))
        expected = dict(HIDDEN_SIZE=H, HC_MULT=4, NUM_AIC=24, NUM_AIV=48, M_SINGLE_WAVE_MAX=384,
                        M_2D_FP32_MAX=3072, WAVE_2D_L2_LIMIT=1536, WAVE_2D_CHUNK=768, WAVE_ROWS=16,
                        WAVE_HALF=8, META_POST_PREV=656, META_COMB_PREV=688)
        check(all(constants[k] == str(x) for k, x in expected.items()), "kernel parameters")
        check("HC_DIM=HIDDEN_SIZE*HC_MULT" in whole, "hidden-width stride")
        check("M<=M_SINGLE_WAVE_MAX" in whole and "M<=M_2D_FP32_MAX&&emitFp32!=0" in whole,
              "path predicate")
        pitches = binding_checks(bridge.decode("utf8"), whole)
        dma_checks(whole, compact(full), compact(mix))
        for width in (1024, 2048, H):
            check(parse_math(compact(full if width == H else tiny), width) == ordered_plan(), "ordered plan")
        intervals = {key: [1+src.count("\n", 0, src.index(body)),
                           1+src.count("\n", 0, src.index(body)+len(body))]
                     for key, body in zip(("subrow", "full_row", "internal_mix", "edited_region"),
                                          (tiny, full, mix, row))}
        arms[tag] = dict(sha256=dict(build=sha(build), binding=sha(bridge), kernel=sha(kernel)),
                         line_intervals_1based=intervals, edited_region_sha256=sha(row.encode()))
    check(len({v["edited_region_sha256"] for v in arms.values()}) == 4, "unexpected identical row edits")
    return dict(arms=arms, shared_sha256=dict(zip(("normalized_build", "normalized_binding",
                "normalized_kernel_without_row_normalization"), map(sha, shared))),
                common_sections_sha256=dict(zip(("subrow", "full_row", "internal_mix"),
                                               (sha(v.encode()) for v in (tiny, full, mix)))),
                row_pitches_bytes=pitches, operand_order=ordered_plan())


def ownership():
    """Enumerate shape dispatch and interval coverage for nonempty chunks, without timing."""
    def partition(rows, units, active):
        base, rem = divmod(rows, units)
        next_row = 0
        for i in range(units):
            start = i*base+min(i, rem)
            end = min(start+base+int(i < rem), active)
            if start < active:
                check(start == next_row and end > start, "row coverage")
                next_row = end
        check(next_row == active, "missing rows")

    # Every subrow covers one contiguous interval per stream using the DMA pitch.
    tiles = Counter()
    for m in range(1, 25):
        pieces = 4 if 48//m >= 4 else 2
        width = H//pieces
        seen = set()
        for worker in range(m*pieces):
            row, part = divmod(worker, pieces)
            for s in range(4):
                begin = row*D+s*H+part*width
                check(begin % width == 0, "tile alignment")
                seen.add(begin//width)
        check(seen == set(range(m*4*pieces)), "tile coverage")
        tiles[str(width)] += 1
    totals = Counter()
    for m in range(1, 16385):
        for emit in (0, 1):
            if m <= 24:
                totals["subrow"] += 1
            elif m <= 384 or (emit and m <= 3072):
                totals["split_2d"] += 1
                waves = 1 if m <= 1536 else (m+767)//768
                size = (m+waves-1)//waves
                for w in range(waves):
                    partition(size, 48, min(size, m-w*size))
            else:
                totals["row_split"] += 1
                partition(m, 24, m)
    # Both vector subworkers partition each 16-row wave in the row-split branch.
    for rows in range(1, (16384+23)//24+1):
        covered = []
        for start in range(0, rows, 16):
            for offset in (0, 8):
                covered.extend(range(start+offset, min(start+offset+8, rows)))
        check(covered == list(range(rows)), "subworker coverage")
    return dict(chunk_sizes=[1, 16384], fp32_flags=[0, 1], aux_independent=True,
                shape_flag_counts=dict(totals), subrow_width_shape_counts=dict(tiles))


def public_contract():
    return dict(
        scope="Frozen source-level witness. No binary, hardware or model equivalence claim.",
        inputs=dict(x=["BF16","M",H], R=["BF16","M",4,H], p=["FP32","M",4], C=["FP32","M",4,4]),
        pitches_in_order=["x","R","p","C","slot0"],
        output=dict(slot=0, count=6, shape=["BF16","M",4,H], index="m*16384+s*4096+h"),
        real_shadow="per row: [p | transpose(C)] (4 by 5) times [transpose(x) above R] (5 by 4096)",
        layout="ordered pairs [feature block, coefficient offset] per s. Block 0 uses x and p. Blocks 1..4 use R and C.",
        arithmetic=["widen x and R to FP32", "Muls with p[s]", "four Axpy with C[i,s], i=0..3",
                    "CAST_RINT to BF16 slot 0", "CAST_NONE from that BF16 result to FP32 workspace"],
        workspace_readers=["projection and square sum", "pre-weighted stream mix", "optional mean"],
        graph_contract="slot 0 goes to the next bridge or final post. Consumer topology is a separate premise.",
        assumptions=["valid contiguous same-device buffers of the stated types and extents",
                     "serialized workspace use, intended DMA, vector and event semantics",
                     "independent coefficient and feature coordinates only in the abstract bilinear model",
                     "no assumption that all coefficient tuples are reachable in the deployed model"])


def validate(data):
    check(data["contract"] == public_contract(), "contract drift")
    observed = data["observed"]
    check(set(observed["arms"]) == set(TAGS), "arm coverage")
    check(observed["row_pitches_bytes"] == [8192,32768,16,64,32768], "row pitch witness")
    check(observed["operand_order"] == ordered_plan(), "coefficient orientation")
    check(data["address_model"] == ownership(), "address model")
    check(seal(data) == PIN, "source witness fingerprint")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, help="optional parent of gold, row2, r2pair and r2sub")
    parser.add_argument("--emit", action="store_true", help="print the verified public JSON")
    args = parser.parse_args()
    data = json.loads(RECORD.read_bytes())
    validate(data)
    if args.sources is not None:
        check(source_witness(args.sources) == data["observed"], "source witness mismatch")
    if args.emit:
        print(json.dumps(data, indent=2, sort_keys=True))
    else:
        print(json.dumps(dict(record_sha256=PIN, address_model="passed",
                              private_sources="verified" if args.sources else "not supplied",
                              arms=list(TAGS), can_dispatch=False)))


if __name__ == "__main__":
    main()
