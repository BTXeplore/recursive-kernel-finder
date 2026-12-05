"""Auto-generated Stage-2 G42 MHC Zero-Materialization Fused Kernel (Triton-Ascend).
Eliminates the entire FP32 [T, 20480] HBM write+read roundtrip by streaming K in 512-wide
chunks into UB/L1, accumulating both sum(x^2) and the [BM=32, 24] projection on-chip.
"""
import triton
import triton.language as tl


@triton.jit
def g42_stage2_fused_rms_proj_kernel(
    x_ptr,          # BF16 [T, 20480]
    w_ptr,          # FP32/BF16 [24, 20480]
    out_ptr,        # FP32 [T, 24]
    rows,
    eps,
    FEATURES: tl.constexpr,
    OUTPUTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < rows
    offs_n = tl.arange(0, OUTPUTS)

    acc_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_proj = tl.zeros((BLOCK_M, OUTPUTS), dtype=tl.float32)

    for k0 in range(0, FEATURES, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < FEATURES
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * FEATURES + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_sq += tl.sum(x_tile * x_tile, axis=1)

        w_tile = tl.load(
            w_ptr + offs_n[:, None] * FEATURES + offs_k[None, :],
            mask=mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        # On-chip contraction [BLOCK_M, BLOCK_K] x [BLOCK_K, OUTPUTS] without HBM spill.
        acc_proj += tl.dot(x_tile, tl.trans(w_tile))

    inv_rms = tl.rsqrt(acc_sq / FEATURES + eps)
    scaled = acc_proj * inv_rms[:, None]
    tl.store(
        out_ptr + offs_m[:, None] * OUTPUTS + offs_n[None, :],
        scaled,
        mask=mask_m[:, None],
    )
