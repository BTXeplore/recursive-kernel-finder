"""Synthesize Ascend C FP32 broadcasts by the source bytes observed at each lane.

One block holds eight floats. The consumer updates its left buffer in place.
The right operand is independent. Only same-order contiguous destinations,
one full-width repeat command and nonnegative affine right strides are allowed.
"""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Broadcast:
    width: int
    repeats: int
    right_block: int
    right_repeat: int

    def observed(self):
        return tuple(j*self.right_repeat + i*self.right_block
                     for j in range(self.repeats) for i in range(self.width))

    def cpp(self):
        w = self.width
        strides = [1, 1, self.right_block, w, w, self.right_repeat]
        return f"{8*w}, {self.repeats}, {{" + ", ".join(map(str, strides)) + "}"


def synthesize(reads):
    """All layouts of a single call, modulo strides on singleton dimensions."""
    reads = tuple(reads)
    if not reads or any(type(r) is not int or r < 0 for r in reads):
        raise ValueError("nonempty nonnegative block addresses required")
    candidates = []
    for width in range(1, 9):
        repeats, rem = divmod(len(reads), width)
        if rem or not 1 <= repeats <= 255:
            continue
        # Given width, the first two addresses in each varying direction fix
        # its stride uniquely, since both initial offsets are zero.
        b = reads[1] if width > 1 else 0
        r = reads[width] if repeats > 1 else 0
        layout = Broadcast(width, repeats, b, r)
        if b <= 255 and r <= 255 and layout.observed() == reads:
            candidates.append(layout)
    return candidates


def routes():
    # The source is pinned and verified by schedule.emit. Gather maps the
    # 24 pre/post/comb channels to consecutive 8-token blocks. Brcb makes
    # the first RMS block uniform. Copy replicated it another seven times.
    return {"rstd": (0,)*24, "base": tuple(range(24)), "rms": (0,)*(4096//8)}


def choose():
    return {name: min(synthesize(reads), key=lambda c: c.repeats)
            for name, reads in routes().items()}


def certificate():
    return {key: dict(**asdict(choice), legal=len(synthesize(routes()[key])),
                      observed_blocks=len(choice.observed()))
            for key, choice in choose().items()}


def rewrite(src):
    chosen = choose()
    # The only producer substitutions are on the three trusted, finite sites.
    def replace_once(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError("unexpected producer/consumer site")
        src = src.replace(old, new, 1)

    replace_once("""Mul(preMat, preMat, rstd, 8, 4, pRstd);
    Mul(postMat, postMat, rstd, 8, 4, pRstd);
    Mul(combMat, combMat, rstd, 8, 16, pRstd);""",
                 "Mul(preMat, preMat, rstd, " + chosen["rstd"].cpp() + ");")
    replace_once("""Add(preMat, preMat, baseBrc, 8, 4, pBase);
    Add(postMat, postMat, baseBrc[4 * 8], 8, 4, pBase);
    Add(combMat, combMat, baseBrc[8 * 8], 8, 16, pBase);""",
                 "Add(preMat, preMat, baseBrc, " + chosen["base"].cpp() + ");")
    replace_once("""Copy(redWork64[8], redWork64, 8, 7, {1, 1, 1, 0});
        PipeBarrier<PIPE_V>();
        Mul(accFp32, accFp32, redWork64, NUM_PER_REP_FP32, HIDDEN_SIZE / NUM_PER_REP_FP32, {1, 1, 1, 8, 8, 0});""",
                 "Mul(accFp32, accFp32, redWork64, " + chosen["rms"].cpp() + ");")
    return src
