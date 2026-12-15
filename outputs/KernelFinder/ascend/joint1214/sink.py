"""FP32 Sinkhorn tail for the one-token decode.mixes path."""
import torch
import triton
import triton.language as tl


@triton.jit
def _sum_four(x, AXIS: tl.constexpr, ORDER: tl.constexpr):
    if ORDER == -1:
        return tl.sum(x, axis=AXIS)
    elif ORDER == 0 or ORDER == 1:
        # Each reduction has only two inputs, fixing the pairing.
        if AXIS == 0:
            pairs = tl.reshape(x, (2, 2, 4))
        else:
            pairs = tl.reshape(x, (4, 2, 2))
        return tl.sum(tl.sum(pairs, axis=AXIS + ORDER), axis=AXIS)
    else:
        # Extract each positive term by summing it with zeros. This keeps
        # both the additions and the subsequent division on vector tensors.
        j = tl.arange(0, 4)
        if AXIS == 0:
            k = j[:, None]
        else:
            k = j[None, :]
        a = tl.sum(tl.where(k == 0, x, 0.0), axis=AXIS)
        b = tl.sum(tl.where(k == 1, x, 0.0), axis=AXIS)
        c = tl.sum(tl.where(k == 2, x, 0.0), axis=AXIS)
        d = tl.sum(tl.where(k == 3, x, 0.0), axis=AXIS)
        return ((a + b) + c) + d


@triton.jit
def _sink(C, Out, COL: tl.constexpr, ROW: tl.constexpr):
    j = tl.arange(0, 4)
    offsets = 4 * j[:, None] + j[None, :]
    x = tl.load(C + offsets)
    # The caller already performed the first row softmax and epsilon add.
    x = x / (_sum_four(x, 0, COL)[None, :] + 1.0e-6)
    for _ in range(19):
        x = x / (_sum_four(x, 1, ROW)[:, None] + 1.0e-6)
        x = x / (_sum_four(x, 0, COL)[None, :] + 1.0e-6)
    tl.store(Out + offsets, x)


def sink(c, col_order, row_order):
    """Normalize contiguous FP32 [1,4,4] after softmax(-1) + 1e-6.

    Per-axis orders are -1 for native, 0 for (a+c)+(b+d), 1 for
    (a+b)+(c+d), and 2 for ((a+b)+c)+d. Column sums reduce dim -2.
    """
    if c.shape != (1, 4, 4) or c.dtype != torch.float32 or not c.is_contiguous():
        raise ValueError("sink requires contiguous float32 [1,4,4]")
    if col_order not in (-1, 0, 1, 2) or row_order not in (-1, 0, 1, 2):
        raise ValueError("expected reduction order -1, 0, 1 or 2")
    out = torch.empty_like(c)
    _sink[(1,)](c, out, col_order, row_order)
    return out
