"""Triton Vector producer for exact BF16 widening and FP32 inverse RMS."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_widen(x, widened, inverse_rms, WIDTH: tl.constexpr, TILE: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, TILE)
    squared = tl.full((TILE,), 0, tl.float32)
    for block in range(tl.cdiv(WIDTH, TILE)):
        feature = block * TILE + lane
        element = row * WIDTH + feature
        values = tl.load(x + element, mask=feature < WIDTH, other=0).to(tl.float32)
        squared += values * values
        tl.store(widened + element, values, mask=feature < WIDTH)
    mean_square = tl.sum(squared, 0) / WIDTH
    tl.store(inverse_rms + row, tl.rsqrt(mean_square + EPS))


@triton.jit
def _widen_partial(x, widened, partials, WIDTH: tl.constexpr, TILE: tl.constexpr, SHARDS: tl.constexpr):
    program = tl.program_id(0)
    row = program // SHARDS
    shard = program % SHARDS
    feature = shard * TILE + tl.arange(0, TILE)
    element = row * WIDTH + feature
    values = tl.load(x + element, mask=feature < WIDTH, other=0).to(tl.float32)
    tl.store(widened + element, values, mask=feature < WIDTH)
    tl.store(partials + program, tl.sum(values * values, 0))


@triton.jit
def _reduce_scale(
    partials, projected, mixes, WIDTH: tl.constexpr, OUTPUTS: tl.constexpr,
    SHARDS: tl.constexpr, SHARD_PAD: tl.constexpr, OUTPUT_PAD: tl.constexpr, EPS: tl.constexpr,
):
    row = tl.program_id(0)
    shard = tl.arange(0, SHARD_PAD)
    squared = tl.load(partials + row * SHARDS + shard, mask=shard < SHARDS, other=0)
    factor = tl.rsqrt(tl.sum(squared, 0) / WIDTH + EPS)
    column = tl.arange(0, OUTPUT_PAD)
    index = row * OUTPUTS + column
    dot = tl.load(projected + index, mask=column < OUTPUTS, other=0)
    tl.store(mixes + index, dot * factor, mask=column < OUTPUTS)


def rms_widen(x, eps, tile):
    rows, width = x.shape
    widened = torch.empty_like(x, dtype=torch.float32)
    inverse_rms = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    _rms_widen[(rows,)](x, widened, inverse_rms, width, tile, eps)
    return widened, inverse_rms


def rms_widen_partials(x, tile):
    rows, width = x.shape
    shards = triton.cdiv(width, tile)
    widened = torch.empty_like(x, dtype=torch.float32)
    partials = torch.empty((rows, shards), dtype=torch.float32, device=x.device)
    _widen_partial[(rows * shards,)](x, widened, partials, width, tile, shards)
    return widened, partials


def rms_reduce_scale(partials, projected, width, eps):
    rows, outputs = projected.shape
    shards = partials.shape[1]
    mixes = torch.empty_like(projected)
    _reduce_scale[(rows,)](
        partials, projected, mixes, width, outputs, shards, triton.next_power_of_2(shards),
        triton.next_power_of_2(outputs), eps,
    )
    return mixes
