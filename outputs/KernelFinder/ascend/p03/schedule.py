"""Generate co-loadable bridge variants from the frozen public release."""
import argparse
from hashlib import sha256
from pathlib import Path

HASHES = {
    "mk_p0_3_kernel.cpp": "a19d90b76b53f292a417662b2fc265a98f604afca81d68cda50df31af365870b",
    "mk_p0_3_binding.cpp": "ee230a2816a9adaea207842f6e01a554786acc793ab756d564ef7bdc00e912d8",
    "CMakeLists.txt": "7d8e61f481bae0ffe1d6ed698355774b2954ff5e271c89c2d5192c12d746ddce",
}
def cube_tiles(slot_bytes=32 * 1024):
    """Enumerate KL0 depths for a 32-row A tile and a padded 32-column B tile.

    The upstream K split is rounded to 256. Both the rounded tail and all
    1024-wide full tiles must divide exactly without reading beyond L1.
    """
    return [k for k in (64, 128, 256, 512, 1024)
            if 256 % k == 0 and 32 * k * 4 <= slot_bytes and (k // 8) * 2 <= 255]


VARIANTS = ("pack", "pair", "flat", "fold", "lanes", "wide", "cube", "combo", "decode", "braid", "weave")


def edit(text, start, end, new):
    if text.count(start) != 1:
        raise ValueError("expected unique schedule site: " + start)
    i = text.index(start)
    j = text.index(end, i)
    return text[:i] + new + "\n    " + text[j:]


def transform(src, variant):
    if variant not in VARIANTS:
        raise ValueError("unknown variant")
    if variant in ("braid", "weave"):
        if __package__:
            from .lanes import rewrite
        else:
            from lanes import rewrite
        return rewrite(transform(src, "pair" if variant == "braid" else "combo"))
    if variant in ("cube", "combo", "decode"):
        depth = max(cube_tiles())
        sites = 1 if variant == "decode" else 2
        if src.count("CubeHF32Engine<128> cube;") != 2:
            raise ValueError("unexpected number of cube workers")
        src = src.replace("CubeHF32Engine<128> cube;", f"CubeHF32Engine<{depth}> cube;", sites)
        if variant != "combo":
            return src
        variant = "pair"
    if variant in ("fold", "lanes", "wide"):
        # Keep the original sequential FP32 sum. Repeated adds write to a fixed
        # accumulator block while the source advances by one split-K partial.
        src = edit(src, "for (uint32_t k = 1; k < activeKDim_; ++k) {", "event_t evVM2", """
            if (activeKDim_ > 1) {
                for (uint32_t col = 0; col < zBatch; col += 64) {
                    const uint32_t n = zBatch - col < 64 ? zBatch - col : 64;
                    Add(metaUb_[META_Z_UB + col], zScratch[zBatch + col], metaUb_[META_Z_UB + col],
                        n, activeKDim_ - 1, {1,1,1,0,static_cast<uint8_t>(zBatch / 8),0});
                }
                for (uint32_t col = 0; col < a2Batch; col += 64) {
                    const uint32_t n = a2Batch - col < 64 ? a2Batch - col : 64;
                    Add(metaUb_[META_A2_UB + col], a2Scratch[a2Batch + col], metaUb_[META_A2_UB + col],
                        n, activeKDim_ - 1, {1,1,1,0,static_cast<uint8_t>(a2Batch / 8),0});
                }
                PipeBarrier<PIPE_V>();
            }""")
        if variant == "fold":
            return src
        if variant == "wide":
            src = src.replace("for (uint32_t it = 1; it < sinkhornIters;", "#pragma unroll 4\n    for (uint32_t it = 1; it < sinkhornIters;")
        variant = "flat"
    # Each 32-byte block holds the same (i,j) for eight independent tokens.
    # Reuse a row factor across the four blocks in one vector repeat.
    for op in ("Sub", "Mul"):
        src = edit(src, op + "(combMat[0], combMat[0], red, 8, 4, pRowOp);", "PipeBarrier",
                   op + "(combMat, combMat, red, 32, 4, {1, 1, 0, 4, 4, 1});")
    if variant in ("pair", "flat"):
        # Preserve the tree ((0+1)+(2+3)). No reassociation or reciprocal approximations.
        for op in ("Add", "Max"):
            src = edit(src, op + "(red, combMat[0], combMat[8]", op + "(red, red, tmp, 32);",
                       op + "(tmp, combMat[0], combMat[8], 64, 1, {1, 2, 2, 8, 8, 8});\n"
                       "    PipeBarrier<PIPE_V>();")
            src = src.replace(op + "(red, red, tmp, 32);",
                              op + "(red, tmp, tmp[8], 32, 1, {1, 2, 2, 4, 8, 8});", 1)
        src = edit(src, "Add(red, combMat[0], combMat[32]", "PipeBarrier",
                   "Add(tmp, combMat, combMat[32], 32, 2, {1, 1, 1, 4, 8, 8});")
        src = src.replace("Add(red, red, tmp, 32);", "Add(red, tmp, tmp[32], 32);", 1)
    if variant == "flat":
        src = edit(src, "Mul(preMat, preMat, rstd,", "PipeBarrier",
                   "Mul(preMat, preMat, rstd, 64, 3, {1, 1, 0, 8, 8, 0});")
        src = edit(src, "Add(preMat, preMat, baseBrc,", "PipeBarrier",
                   "Add(preMat, preMat, baseBrc, 192);")
    return src


def emit(root, output, variant):
    files = {}
    for name, digest in HASHES.items():
        content = (root / name).read_text(encoding="utf-8")
        if sha256(content.encode()).hexdigest() != digest:
            raise ValueError("unverified upstream file: " + name)
        files[name] = content
    kernel = "mk_p0_3_kernel.cpp"
    files[kernel] = transform(files[kernel], variant)
    output.mkdir(exist_ok=False)
    for name, data in files.items():
        # Rename *both* the device library and registration to avoid ELF interposition.
        prefix = "rkf_" + variant
        (output / name.replace("mk_p0_3", prefix)).write_bytes(data.replace("mk_p0_3", prefix).encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("variant", choices=VARIANTS)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    emit(a.source, a.output, a.variant)
