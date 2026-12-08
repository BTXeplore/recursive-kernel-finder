"""SM89 native E2M1 FP4 (OCP MXFP4) quantizer, zero-LUT PRMT PTX unpacker, and Gemma-4 KV-dot benchmark."""
import argparse
from array import array
from contextlib import ExitStack
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
from random import Random
from statistics import median
import struct
import subprocess

import numpy as np

from .driver import GPU
from .evidence import disassemble_detailed


E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_TABLE = np.concatenate([E2M1_POS, -E2M1_POS])
GROUP_SIZE = 32
C0_HEX = "0x03020100"
C1_HEX = "0x0c080604"


def quantize_e2m1_group32(x: np.ndarray):
    """Quantize a 2D float32 array [rows, width] (width % 32 == 0) to packed E2M1 FP4 + half_scale.

    Each group of 32 values is packed into 4 uint32 words (16 bytes) plus 1 float32 half_scale
    (scale * 0.5) so the PTX unpacker decodes 2*E2M1 via single-cycle `prmt.b32` with zero extra 0.5 mul.
    """
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] % GROUP_SIZE != 0:
        raise ValueError(f"expected 2D float32 array with width % {GROUP_SIZE} == 0, got {arr.shape}")
    rows, width = arr.shape
    groups = width // GROUP_SIZE
    grouped = arr.reshape(rows, groups, GROUP_SIZE)
    amax = np.max(np.abs(grouped), axis=-1)  # [rows, groups]
    scale = np.where(amax > 0.0, amax / 6.0, 1.0).astype(np.float32)
    inv_scale = np.where(amax > 0.0, 6.0 / amax, 0.0).astype(np.float32)
    scaled = grouped * inv_scale[..., None]

    sign = (scaled < 0.0).astype(np.uint32)
    abs_val = np.abs(scaled)
    # Nearest E2M1 magnitude among {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
    diffs = np.abs(abs_val[..., None] - E2M1_POS[None, None, None, :])
    mag = np.argmin(diffs, axis=-1).astype(np.uint32)
    codes = (sign << 3) | mag  # [rows, groups, 32] in 0..15

    # Pack 8 nibbles -> 1 uint32 word => [rows, groups, 4] uint32 (16 bytes per group).
    c8 = codes.reshape(rows, groups, 4, 8)
    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, None, :]
    packed = np.bitwise_or.reduce(c8 << shifts, axis=-1).astype(np.uint32)
    half_scales = (scale * np.float32(0.5)).astype(np.float32)
    return np.ascontiguousarray(packed), np.ascontiguousarray(half_scales)


def dequantize_e2m1_group32(packed: np.ndarray, half_scales: np.ndarray) -> np.ndarray:
    """Exact CPU reference decoding of packed [rows, groups, 4] uint32 + [rows, groups] half_scales."""
    rows, groups, four = packed.shape
    assert four == 4
    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, None, :]
    codes = ((packed[..., None] >> shifts) & np.uint32(0xF)).reshape(rows, groups, GROUP_SIZE)
    two_x = (E2M1_TABLE[codes] * np.float32(2.0)).astype(np.float32)
    return (two_x * half_scales[..., None]).reshape(rows, groups * GROUP_SIZE)


def fp32_to_bf16_u32(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> packed BF16 pairs in uint32 [rows, width // 2]."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    rows, width = arr.shape
    assert width % 2 == 0
    u32 = arr.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding) >> np.uint32(16)).astype(np.uint32).reshape(rows, width // 2, 2)
    return np.ascontiguousarray(bf16[..., 0] | (bf16[..., 1] << np.uint32(16)))


def bf16_u32_to_fp32(packed_bf16: np.ndarray) -> np.ndarray:
    rows, half_w = packed_bf16.shape
    lo = (packed_bf16 & np.uint32(0xFFFF)) << np.uint32(16)
    hi = packed_bf16 & np.uint32(0xFFFF0000)
    out = np.empty((rows, half_w, 2), dtype=np.uint32)
    out[..., 0] = lo
    out[..., 1] = hi
    return out.reshape(rows, half_w * 2).view(np.float32)


def _emit_fp4_unpack_dot_word(lines, w_reg, q_regs, acc_reg, idx_base):
    """Unpack 8 E2M1 nibbles from uint32 `w_reg` via `prmt.b32` and accumulate FMA into `acc_reg`."""
    for i in range(8):
        bit_off = 4 * i
        q_reg = q_regs[idx_base + i]
        lines.append(f"    bfe.u32 %r_mag, {w_reg}, {bit_off}, 3;")
        lines.append(f"    prmt.b32 %r_u8, {C0_HEX}, {C1_HEX}, %r_mag;")
        lines.append("    cvt.rn.f32.u32 %f_v, %r_u8;")
        if i == 7:
            lines.append(f"    and.b32 %r_sgn, {w_reg}, 0x80000000;")
        else:
            lines.append(f"    shl.b32 %r_sgn, {w_reg}, {28 - bit_off};")
            lines.append("    and.b32 %r_sgn, %r_sgn, 0x80000000;")
        lines.append("    mov.b32 %r_fb, %f_v;")
        lines.append("    xor.b32 %r_fb, %r_fb, %r_sgn;")
        lines.append("    mov.b32 %f_v, %r_fb;")
        lines.append(f"    fma.rn.f32 {acc_reg}, {q_reg}, %f_v, {acc_reg};")


def emit_gemma4_kv_dot_ptx(arch="sm_89", head_dim=512, tokens_per_thread=4):
    """Emit apples-to-apples FP32, BF16, and E2M1 FP4 Gemma-4 Global-KV dot kernels in PTX.

    Geometry: 16 threads per token (each thread covers 1 group of 32 dims for head_dim=512),
    256 threads per CTA (16 tokens/step * tokens_per_thread tokens/CTA).
    Query q[512] is cached once per thread in 32 FP32 registers and reused across tokens_per_thread.
    """
    if head_dim != 512:
        raise ValueError("this Gemma-4 global-head kernel expects head_dim == 512")
    q_regs = [f"%fq{i}" for i in range(32)]

    def header_and_q_load(entry_name, extra_params):
        params = [".param .u64 p_q", *extra_params, ".param .u64 p_out", ".param .u32 p_seq"]
        lines = [
            f".visible .entry {entry_name}({', '.join(params)})",
            ".reqntid 256, 1, 1",
            "{",
            "    .reg .b32 %r_cta, %r_tid, %r_grp, %r_ltok, %r_tok, %r_seq, %r_base_tok;",
            "    .reg .b32 %r_mag, %r_u8, %r_sgn, %r_fb, %r_b0, %r_b1, %r_peer, %r_accb;",
            "    .reg .b32 %rw<8>;",
            "    .reg .b64 %rd_q, %rd_k, %rd_s, %rd_out, %rd_off, %rd_ptr;",
            "    .reg .f32 %fq<32>;",
            "    .reg .f32 %fk<8>;",
            "    .reg .f32 %f_v, %f_v0, %f_v1, %f_acc, %f_sc, %f_peer;",
            "    .reg .pred %p_ok, %p_grp0;",
            "    ld.param.u64 %rd_q, [p_q];",
            "    ld.param.u64 %rd_out, [p_out];",
            "    ld.param.u32 %r_seq, [p_seq];",
            "    mov.u32 %r_cta, %ctaid.x;",
            "    mov.u32 %r_tid, %tid.x;",
            "    and.b32 %r_grp, %r_tid, 15;",
            "    shr.u32 %r_ltok, %r_tid, 4;",
            "    setp.eq.u32 %p_grp0, %r_grp, 0;",
            f"    mad.lo.u32 %r_base_tok, %r_cta, {16 * tokens_per_thread}, %r_ltok;",
            "    // Cache thread's 32 query elements (8 x LDG.E.128) once in registers.",
            "    mul.wide.u32 %rd_off, %r_grp, 128;",
            "    add.u64 %rd_ptr, %rd_q, %rd_off;",
        ]
        for v in range(8):
            r4 = ", ".join(q_regs[4 * v: 4 * v + 4])
            lines.append(f"    ld.global.v4.f32 {{{r4}}}, [%rd_ptr+{16 * v}];")
        return lines

    def finish_token(lines, step_idx):
        lines.extend([
            "    // 16-lane half-warp butterfly reduction across the 16 groups of head_dim=512.",
            "    mov.b32 %r_accb, %f_acc;",
            "    shfl.sync.bfly.b32 %r_peer, %r_accb, 8, 31, 0xffffffff;",
            "    mov.b32 %f_peer, %r_peer; add.rn.f32 %f_acc, %f_acc, %f_peer;",
            "    mov.b32 %r_accb, %f_acc;",
            "    shfl.sync.bfly.b32 %r_peer, %r_accb, 4, 31, 0xffffffff;",
            "    mov.b32 %f_peer, %r_peer; add.rn.f32 %f_acc, %f_acc, %f_peer;",
            "    mov.b32 %r_accb, %f_acc;",
            "    shfl.sync.bfly.b32 %r_peer, %r_accb, 2, 31, 0xffffffff;",
            "    mov.b32 %f_peer, %r_peer; add.rn.f32 %f_acc, %f_acc, %f_peer;",
            "    mov.b32 %r_accb, %f_acc;",
            "    shfl.sync.bfly.b32 %r_peer, %r_accb, 1, 31, 0xffffffff;",
            "    mov.b32 %f_peer, %r_peer; add.rn.f32 %f_acc, %f_acc, %f_peer;",
            "    mul.wide.u32 %rd_off, %r_tok, 4;",
            "    add.u64 %rd_ptr, %rd_out, %rd_off;",
            "    @%p_grp0 st.global.f32 [%rd_ptr], %f_acc;",
            f"L_SKIP_{step_idx}:",
        ])

    # 1) stage_0_1: FP32 KV dot (2048 B/token)
    k_fp32 = header_and_q_load("stage_0_1", [".param .u64 p_k"])
    k_fp32.append("    ld.param.u64 %rd_k, [p_k];")
    for s in range(tokens_per_thread):
        k_fp32.append(f"    add.u32 %r_tok, %r_base_tok, {16 * s};")
        k_fp32.append("    setp.lt.u32 %p_ok, %r_tok, %r_seq;")
        k_fp32.append(f"    @!%p_ok bra L_SKIP_{s};")
        k_fp32.append("    mad.lo.u32 %r_b0, %r_tok, 16, %r_grp;")
        k_fp32.append("    mul.wide.u32 %rd_off, %r_b0, 128;")
        k_fp32.append("    add.u64 %rd_ptr, %rd_k, %rd_off;")
        k_fp32.append("    mov.f32 %f_acc, 0f00000000;")
        for v in range(8):
            k_fp32.append(f"    ld.global.v4.f32 {{%fk0, %fk1, %fk2, %fk3}}, [%rd_ptr+{16 * v}];")
            for j in range(4):
                k_fp32.append(f"    fma.rn.f32 %f_acc, {q_regs[4 * v + j]}, %fk{j}, %f_acc;")
        finish_token(k_fp32, s)
    k_fp32.extend(["    ret;", "}"])

    # 2) stage_0_2: BF16 KV dot (1024 B/token)
    k_bf16 = header_and_q_load("stage_0_2", [".param .u64 p_k"])
    k_bf16.append("    ld.param.u64 %rd_k, [p_k];")
    for s in range(tokens_per_thread):
        k_bf16.append(f"    add.u32 %r_tok, %r_base_tok, {16 * s};")
        k_bf16.append("    setp.lt.u32 %p_ok, %r_tok, %r_seq;")
        k_bf16.append(f"    @!%p_ok bra L_SKIP_{s};")
        k_bf16.append("    mad.lo.u32 %r_b0, %r_tok, 16, %r_grp;")
        k_bf16.append("    mul.wide.u32 %rd_off, %r_b0, 64;")
        k_bf16.append("    add.u64 %rd_ptr, %rd_k, %rd_off;")
        k_bf16.append("    mov.f32 %f_acc, 0f00000000;")
        for v in range(4):
            k_bf16.append(f"    ld.global.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd_ptr+{16 * v}];")
            for w in range(4):
                idx = 8 * v + 2 * w
                k_bf16.append(f"    shl.b32 %r_b0, %rw{w}, 16;")
                k_bf16.append(f"    and.b32 %r_b1, %rw{w}, 0xffff0000;")
                k_bf16.append("    mov.b32 %f_v0, %r_b0; mov.b32 %f_v1, %r_b1;")
                k_bf16.append(f"    fma.rn.f32 %f_acc, {q_regs[idx]}, %f_v0, %f_acc;")
                k_bf16.append(f"    fma.rn.f32 %f_acc, {q_regs[idx + 1]}, %f_v1, %f_acc;")
        finish_token(k_bf16, s)
    k_bf16.extend(["    ret;", "}"])

    # 3) stage_0_3: E2M1 FP4 KV dot via PRMT (320 B/token = 1 x LDG.E.128 + 1 x scale)
    k_fp4 = header_and_q_load("stage_0_3", [".param .u64 p_k", ".param .u64 p_s"])
    k_fp4.append("    ld.param.u64 %rd_k, [p_k];")
    k_fp4.append("    ld.param.u64 %rd_s, [p_s];")
    for s in range(tokens_per_thread):
        k_fp4.append(f"    add.u32 %r_tok, %r_base_tok, {16 * s};")
        k_fp4.append("    setp.lt.u32 %p_ok, %r_tok, %r_seq;")
        k_fp4.append(f"    @!%p_ok bra L_SKIP_{s};")
        k_fp4.append("    mad.lo.u32 %r_b0, %r_tok, 16, %r_grp;")
        k_fp4.append("    mul.wide.u32 %rd_off, %r_b0, 16;")
        k_fp4.append("    add.u64 %rd_ptr, %rd_k, %rd_off;")
        k_fp4.append("    ld.global.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd_ptr];")
        k_fp4.append("    mul.wide.u32 %rd_off, %r_b0, 4;")
        k_fp4.append("    add.u64 %rd_ptr, %rd_s, %rd_off;")
        k_fp4.append("    ld.global.f32 %f_sc, [%rd_ptr];")
        k_fp4.append("    mov.f32 %f_acc, 0f00000000;")
        for w in range(4):
            _emit_fp4_unpack_dot_word(k_fp4, f"%rw{w}", q_regs, "%f_acc", 8 * w)
        k_fp4.append("    mul.rn.f32 %f_acc, %f_acc, %f_sc;")
        finish_token(k_fp4, s)
    k_fp4.extend(["    ret;", "}"])

    return "\n\n".join([
        f".version 8.0\n.target {arch}\n.address_size 64",
        "\n".join(k_fp32),
        "\n".join(k_bf16),
        "\n".join(k_fp4),
    ]) + "\n"


def benchmark_gemma4_kv_dot(seq_len=65536, head_dim=512, rounds=31, replays=16,
                            seeds=(1009, 3011, 5011), tools_dir=None, out_dir=None):
    """Benchmark FP32 vs BF16 vs E2M1 FP4 PRMT KV-dot on Gemma-4's global_head_dim=512."""
    tokens_per_thread = 4
    grid_x = ceil(seq_len / (16 * tokens_per_thread))
    out_path = Path(out_dir) if out_dir is not None else Path("instruction_lab/evidence-fp4-e2m1")
    out_path.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        gpu = GPU(stack, 0)
        ptx_text = emit_gemma4_kv_dot_ptx(arch=gpu.arch, head_dim=head_dim, tokens_per_thread=tokens_per_thread)
        ptx_file = out_path / "kv_dot_fp4.ptx"
        ptx_file.write_text(ptx_text, encoding="utf-8")
        cubin = gpu.assemble(ptx_file)
        cubin_sha = sha256(cubin.read_bytes()).hexdigest()
        sass = None
        if tools_dir is not None:
            try:
                sass = disassemble_detailed(cubin, Path(tools_dir))
            except (FileNotFoundError, subprocess.CalledProcessError, OSError):
                sass = None
        kernels = gpu.load(cubin, ["stage_0_1", "stage_0_2", "stage_0_3"])
        cubin.unlink(missing_ok=True)
        ptx_file.with_suffix(".jit.txt").unlink(missing_ok=True)

        groups = head_dim // GROUP_SIZE
        d_q = gpu.allocate(head_dim * 4)
        d_k_fp32 = gpu.allocate(seq_len * head_dim * 4)
        d_k_bf16 = gpu.allocate(seq_len * (head_dim // 2) * 4)
        d_k_fp4 = gpu.allocate(seq_len * groups * 4 * 4)
        d_s_fp4 = gpu.allocate(seq_len * groups * 4)
        d_out = gpu.allocate(seq_len * 4)
        seq_arg = struct.pack("<I", seq_len)

        import ctypes as C
        seq_u32 = C.c_uint(seq_len)

        def launch_fp32():
            gpu.launch(kernels["stage_0_1"], grid_x, (d_q, d_k_fp32, d_out, seq_u32), block=256)

        def launch_bf16():
            gpu.launch(kernels["stage_0_2"], grid_x, (d_q, d_k_bf16, d_out, seq_u32), block=256)

        def launch_fp4():
            gpu.launch(kernels["stage_0_3"], grid_x, (d_q, d_k_fp4, d_s_fp4, d_out, seq_u32), block=256)

        launchers = {
            "fp32_kv": launch_fp32,
            "bf16_kv": launch_bf16,
            "fp4_e2m1_prmt_kv": launch_fp4,
        }
        graphs = {}
        for name, fn in launchers.items():
            def rep(f=fn, n=replays):
                for _ in range(n):
                    f()
            graphs[name] = gpu.capture(rep)

        trials = {name: [] for name in launchers}
        for seed in seeds:
            rng = np.random.default_rng(seed)
            q = rng.normal(0.0, 0.5, size=(head_dim,)).astype(np.float32)
            k = rng.normal(0.0, 0.5, size=(seq_len, head_dim)).astype(np.float32)
            k_bf16_u32 = fp32_to_bf16_u32(k)
            k_bf16_ref = bf16_u32_to_fp32(k_bf16_u32)
            k_fp4_u32, s_fp4 = quantize_e2m1_group32(k)
            k_fp4_ref = dequantize_e2m1_group32(k_fp4_u32, s_fp4)

            gpu.upload(d_q, array("f", q.tolist()))
            gpu.upload(d_k_fp32, memoryview(k).cast("B"))
            gpu.upload(d_k_bf16, memoryview(k_bf16_u32).cast("B"))
            gpu.upload(d_k_fp4, memoryview(k_fp4_u32).cast("B"))
            gpu.upload(d_s_fp4, memoryview(s_fp4).cast("B"))

            refs = {
                "fp32_kv": (k.astype(np.float64) @ q.astype(np.float64)),
                "bf16_kv": (k_bf16_ref.astype(np.float64) @ q.astype(np.float64)),
                "fp4_e2m1_prmt_kv": (k_fp4_ref.astype(np.float64) @ q.astype(np.float64)),
            }
            exact_fp32_ref = refs["fp32_kv"]
            errs = {}
            quant_err = {}
            for name, fn in launchers.items():
                gpu.poison(d_out, seq_len)
                fn()
                gpu.sync()
                got = np.frombuffer(gpu.download(d_out, seq_len), dtype=np.float32).astype(np.float64)
                max_err = float(np.max(np.abs(got - refs[name])))
                if not isfinite(max_err) or max_err > 1e-3:
                    raise ValueError(f"{name} kernel mismatch on seed {seed}: max_err={max_err}")
                errs[name] = max_err
                # Relative L2 error vs unquantized FP32 dot product.
                quant_err[name] = float(np.linalg.norm(got - exact_fp32_ref) / np.linalg.norm(exact_fp32_ref))

            order = list(graphs)
            shuf = Random(seed)
            samples = {name: [] for name in graphs}
            for rep_i in range(rounds + 4):
                shuf.shuffle(order)
                for name in order:
                    us = gpu.time_microseconds(graphs[name]) / replays
                    if rep_i >= 4:
                        samples[name].append(us)
            bytes_by_mode = {
                "fp32_kv": seq_len * (head_dim * 4 + 4),
                "bf16_kv": seq_len * (head_dim * 2 + 4),
                "fp4_e2m1_prmt_kv": seq_len * (groups * 16 + groups * 4 + 4),
            }
            for name in launchers:
                med = median(samples[name])
                bw_gb_s = (bytes_by_mode[name] / (med * 1e-6)) / 1e9
                trials[name].append({
                    "seed": seed,
                    "median_us": round(med, 3),
                    "effective_gb_s": round(bw_gb_s, 2),
                    "kernel_max_abs_err_vs_dequant_ref": errs[name],
                    "rel_l2_err_vs_fp32_kv": round(quant_err[name], 5),
                    "samples_us": [round(x, 3) for x in samples[name]],
                })

    # Holdout confirmation: FP4 vs BF16 and FP4 vs FP32.
    def confirm(contender, control):
        out = []
        for idx in range(1, len(seeds)):
            a = trials[contender][idx]["samples_us"]
            b = trials[control][idx]["samples_us"]
            gains = [(y - x) / y for x, y in zip(a, b)]
            out.append({
                "seed": seeds[idx],
                "median_gain_pct": round(100.0 * median(gains), 2),
                "speedup_x": round(median([y / x for x, y in zip(a, b)]), 3),
                "faster_fraction": round(sum(g > 0 for g in gains) / len(gains), 3),
            })
        return out

    report = {
        "device": gpu.name,
        "architecture": gpu.arch,
        "gemma4_global_head_dim": head_dim,
        "seq_len": seq_len,
        "group_size": GROUP_SIZE,
        "bytes_per_token": {"fp32_kv": 2048, "bf16_kv": 1024, "fp4_e2m1_prmt_kv": 320},
        "compression_vs_bf16": 1024 / 320,
        "compression_vs_fp32": 2048 / 320,
        "cubin_sha256": cubin_sha,
        "static_sass": {
            "fp32_kv": sass.get("stage_0_1") if sass else None,
            "bf16_kv": sass.get("stage_0_2") if sass else None,
            "fp4_e2m1_prmt_kv": sass.get("stage_0_3") if sass else None,
        },
        "trials": trials,
        "confirmation_fp4_vs_bf16": confirm("fp4_e2m1_prmt_kv", "bf16_kv"),
        "confirmation_fp4_vs_fp32": confirm("fp4_e2m1_prmt_kv", "fp32_kv"),
        "note": "Static SASS counts describe compiled machine code; dynamic DRAM/L2 counters require Nsight Compute.",
    }
    (out_path / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=65536)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--replays", type=int, default=16)
    parser.add_argument("--tools", type=Path)
    parser.add_argument("--out", type=Path, default=Path("instruction_lab/evidence-fp4-e2m1"))
    args = parser.parse_args()
    rep = benchmark_gemma4_kv_dot(
        seq_len=args.seq_len, rounds=args.rounds, replays=args.replays,
        tools_dir=args.tools, out_dir=args.out,
    )
    print(json.dumps({
        "seq_len": rep["seq_len"],
        "fp4_vs_bf16": rep["confirmation_fp4_vs_bf16"],
        "fp4_vs_fp32": rep["confirmation_fp4_vs_fp32"],
        "medians_us": {k: [t["median_us"] for t in v] for k, v in rep["trials"].items()},
        "effective_gb_s": {k: [t["effective_gb_s"] for t in v] for k, v in rep["trials"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
