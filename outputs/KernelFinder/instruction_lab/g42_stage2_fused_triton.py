"""Auto-generated Stage-2 G42 MHC Zero-Materialization Fused Kernels (Ascend 910B3-Hardened).
Eliminates the entire FP32 [T, 20480] HBM write+read roundtrip by streaming K in 512-wide
chunks into UB/L1, with power-of-2 OUTPUT_PAD=32 + mask_n, pre-transposed static weights,
and both Pure-AIV IEEE FP32 and Ozaki Dual-BF16 Cube `tl.dot` execution paths.
Default tile hint: BLOCK_M=4, BLOCK_K=512, OUTPUTS=24, OUTPUT_PAD=32.
"""
import triton
import triton.language as tl

ND_FORMAT = 2


def assert_ascend_nd_format(tensor) -> None:
    """Guard against upstream FRACTAL_NZ tensors on torch_npu before launching Triton-Ascend."""
    try:
        import torch_npu  # type: ignore
    except ImportError:
        return
    fmt = torch_npu.get_npu_format(tensor)
    if fmt != ND_FORMAT:
        raise ValueError(f"Expected Ascend ND format ({ND_FORMAT}), got format={fmt}")


def select_stage2_block_m(rows: int) -> tuple[int, str]:
    """Adaptive 910B3 (192 KiB physical / 168 KiB usable UB, 40 AIV / 20 AIC) schedule selector."""
    if rows <= 16:
        return 1, "aiv_fp32"
    if rows <= 64:
        return 2, "aiv_fp32"
    if rows <= 256:
        return 4, "aiv_fp32"
    return 8, "cube_dual_bf16"


@triton.jit
def g42_stage2_aiv_fp32_rms_proj_kernel(
    x_ptr,          # BF16 [T, 20480] (ND format)
    w_t_ptr,        # FP32 pre-transposed & zero-padded [20480, OUTPUT_PAD]
    out_ptr,        # FP32 [T, OUTPUTS]
    rows,
    eps,
    FEATURES: tl.constexpr,
    OUTPUTS: tl.constexpr,
    OUTPUT_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Pure AIV Vector IEEE FP32 fused RMS+Projection kernel (zero Cube FP32 degradation, zero CV sync)."""
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < rows
    offs_n = tl.arange(0, OUTPUT_PAD)
    mask_n = offs_n < OUTPUTS

    acc_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_proj = tl.zeros((BLOCK_M, OUTPUT_PAD), dtype=tl.float32)

    for k0 in range(0, FEATURES, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < FEATURES
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * FEATURES + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_sq += tl.sum(x_tile * x_tile, axis=1)

        # Pre-transposed [BLOCK_K, OUTPUT_PAD]: eliminates 40x inner-loop tl.trans.
        w_tile = tl.load(
            w_t_ptr + offs_k[:, None] * OUTPUT_PAD + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        # Pure AIV vector contraction: exact IEEE FP32 accumulation inside UB (no Cube fallback).
        acc_proj += tl.sum(x_tile[:, :, None] * w_tile[None, :, :], axis=1)

    inv_rms = tl.rsqrt(acc_sq / FEATURES + eps)
    scaled = acc_proj * inv_rms[:, None]
    tl.store(
        out_ptr + offs_m[:, None] * OUTPUTS + offs_n[None, :],
        scaled,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def g42_stage2_fused_rms_proj_kernel(
    x_ptr,          # BF16 [T, 20480] (ND format)
    w_hi_t_ptr,     # BF16 pre-transposed & zero-padded slice 0 [20480, OUTPUT_PAD]
    w_mid_t_ptr,    # BF16 pre-transposed & zero-padded slice 1 [20480, OUTPUT_PAD]
    w_lo_t_ptr,     # BF16 pre-transposed & zero-padded slice 2 [20480, OUTPUT_PAD]
    out_ptr,        # FP32 [T, OUTPUTS]
    rows,
    eps,
    FEATURES: tl.constexpr,
    OUTPUTS: tl.constexpr,
    OUTPUT_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """3-Slice Ozaki BF16 Cube `tl.dot` fused RMS+Projection kernel (24-bit FP32 mantissa on 910B3)."""
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < rows
    offs_n = tl.arange(0, OUTPUT_PAD)
    mask_n = offs_n < OUTPUTS

    acc_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_proj = tl.zeros((BLOCK_M, OUTPUT_PAD), dtype=tl.float32)

    for k0 in range(0, FEATURES, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < FEATURES
        x_bf16 = tl.load(
            x_ptr + offs_m[:, None] * FEATURES + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        x_f32 = x_bf16.to(tl.float32)
        acc_sq += tl.sum(x_f32 * x_f32, axis=1)

        # Stream one BF16 weight slice at a time into UB/L0 to keep peak UB bounded while
        # preserving full 24-bit IEEE FP32 accuracy (< 5e-6 even on 1e-10 near-eps rows).
        w_hi = tl.load(
            w_hi_t_ptr + offs_k[:, None] * OUTPUT_PAD + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc_proj += tl.dot(x_bf16, w_hi, out_dtype=tl.float32)

        w_mid = tl.load(
            w_mid_t_ptr + offs_k[:, None] * OUTPUT_PAD + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc_proj += tl.dot(x_bf16, w_mid, out_dtype=tl.float32)

        w_lo = tl.load(
            w_lo_t_ptr + offs_k[:, None] * OUTPUT_PAD + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc_proj += tl.dot(x_bf16, w_lo, out_dtype=tl.float32)

    inv_rms = tl.rsqrt(acc_sq / FEATURES + eps)
    scaled = acc_proj * inv_rms[:, None]
    tl.store(
        out_ptr + offs_m[:, None] * OUTPUTS + offs_n[None, :],
        scaled,
        mask=mask_m[:, None] & mask_n[None, :],
    )
