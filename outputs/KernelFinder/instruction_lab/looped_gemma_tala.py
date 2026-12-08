"""Looped-Gemma (Gemma-4 5-SWA+1-Full cycle) + TALA Shared Token Latents + Recursive-PTX Bridge.

Designed for gentle laptop-GPU experimentation with an active nvidia-smi thermal guard,
zero-copy integration with instruction_lab's recursive PTX megakernel, and exact KV math.
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from random import Random
import shutil
from statistics import median
import subprocess
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .torch_bridge import load_dual_rmsnorm_runner, load_geglu_runner


E2M1_POS_VALS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def fake_quant_e2m1_group32(x: torch.Tensor) -> torch.Tensor:
    """OCP MXFP4 E2M1 group-32 quantization with Straight-Through Estimator for training."""
    orig_shape = x.shape
    last = orig_shape[-1]
    if last % 32 != 0:
        raise ValueError(f"E2M1 group-32 quantization requires last dim % 32 == 0, got {last}")
    g = x.reshape(-1, 32)
    amax = g.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 6.0, torch.ones_like(amax))
    inv_scale = torch.where(amax > 0, 6.0 / amax, torch.zeros_like(amax))
    scaled = g * inv_scale
    sign = torch.sign(scaled)
    abs_s = scaled.abs()
    grid = torch.tensor(E2M1_POS_VALS, device=x.device, dtype=x.dtype)
    idx = (abs_s.unsqueeze(-1) - grid).abs().argmin(dim=-1)
    q = sign * grid[idx] * scale
    q = q.reshape(orig_shape)
    return x + (q - x).detach()


@dataclass(frozen=True)
class LoopedGemmaConfig:
    vocab_size: int = 64
    hidden_size: int = 512
    intermediate_size: int = 1024
    num_layers: int = 6
    layer_types: tuple = (
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    )
    num_heads: int = 8
    num_kv_heads: int = 4
    head_dim: int = 64
    num_global_kv_heads: int = 1
    global_head_dim: int = 128
    attention_k_eq_v: bool = True
    sliding_window: int = 32
    rms_norm_eps: float = 1e-6
    final_logit_softcapping: float = 30.0
    loop_steps: int = 4
    use_loop_adapter: bool = True
    adapter_rank: int = 16
    use_tala: bool = True
    tala_base_dim: int = 48
    tala_stage_dim: int = 16
    tala_global_base_dim: int = 96
    tala_global_stage_dim: int = 32
    tala_reuse_stage_bank: bool = True
    use_fp4_tala_base: bool = False

    def to_dict(self):
        data = asdict(self)
        data["layer_types"] = list(self.layer_types)
        return data


def kv_cache_analysis(cfg: LoopedGemmaConfig, seq_len: int = 8192, dtype_bytes: int = 2):
    """Exact KV-cache byte comparison across Standard, Naive Looped, and TALA Looped designs."""
    n_swa = sum(1 for t in cfg.layer_types if t == "sliding_attention")
    n_full = sum(1 for t in cfg.layer_types if t == "full_attention")
    swa_eff = min(seq_len, cfg.sliding_window)

    # Full-precision-dim KV per single 6-layer cycle:
    # SWA stores K and V (2 * num_kv_heads * head_dim * swa_eff).
    # Full with k_eq_v=True stores 1 shared KV tensor (1 * num_global_kv_heads * global_head_dim * seq_len).
    full_mult = 1 if cfg.attention_k_eq_v else 2
    cycle_swa_elems = n_swa * 2 * cfg.num_kv_heads * cfg.head_dim * swa_eff
    cycle_full_elems = n_full * full_mult * cfg.num_global_kv_heads * cfg.global_head_dim * seq_len
    cycle_naive_bytes = (cycle_swa_elems + cycle_full_elems) * dtype_bytes

    # Standard non-looped model of the same effective depth (num_layers * loop_steps):
    standard_depth_bytes = cycle_naive_bytes * cfg.loop_steps
    # Naive looped model caching separate KV per loop step:
    looped_naive_bytes = cycle_naive_bytes * cfg.loop_steps

    # TALA: 1 global uncontextualized Token Base KV shared across ALL layers and ALL loop steps!
    # Base KV covers both SWA heads (capped at swa_eff or full seq_len) and Global head (seq_len).
    tala_base_swa_elems = 2 * cfg.num_kv_heads * cfg.tala_base_dim * swa_eff
    tala_base_full_elems = full_mult * cfg.num_global_kv_heads * cfg.tala_global_base_dim * seq_len
    if cfg.use_fp4_tala_base:
        # 32 FP4 values = 16 bytes + 4 bytes FP32 half_scale = 20 bytes / 32 elems = 0.625 B/elem.
        tala_base_bytes = int(((tala_base_swa_elems + tala_base_full_elems) * 20) // 32)
    else:
        tala_base_bytes = (tala_base_swa_elems + tala_base_full_elems) * dtype_bytes

    # Compact per-layer contextual Stage KV:
    stage_cycle_swa_elems = n_swa * 2 * cfg.num_kv_heads * cfg.tala_stage_dim * swa_eff
    stage_cycle_full_elems = n_full * full_mult * cfg.num_global_kv_heads * cfg.tala_global_stage_dim * seq_len
    stage_cycle_bytes = (stage_cycle_swa_elems + stage_cycle_full_elems) * dtype_bytes

    tala_per_loop_stage_bytes = tala_base_bytes + stage_cycle_bytes * cfg.loop_steps
    tala_shared_bank_bytes = tala_base_bytes + stage_cycle_bytes

    return {
        "seq_len": seq_len,
        "dtype_bytes": dtype_bytes,
        "effective_depth": cfg.num_layers * cfg.loop_steps,
        "stored_layers": cfg.num_layers,
        "parameter_reuse_factor": cfg.loop_steps,
        "standard_equivalent_depth_bytes": standard_depth_bytes,
        "looped_naive_kv_bytes": looped_naive_bytes,
        "tala_per_loop_stage_kv_bytes": tala_per_loop_stage_bytes,
        "tala_shared_bank_kv_bytes": tala_shared_bank_bytes,
        "compression_vs_naive_per_loop_stage": round(looped_naive_bytes / tala_per_loop_stage_bytes, 3),
        "compression_vs_naive_shared_bank": round(looped_naive_bytes / tala_shared_bank_bytes, 3),
    }


class LaptopThermalGuard:
    """Monitors GPU temperature/power via nvidia-smi and throttles gently to protect laptop GPUs."""

    def __init__(self, max_temp_c=74, hard_stop_c=80, cooldown_ms=25):
        self.max_temp_c = max_temp_c
        self.hard_stop_c = hard_stop_c
        self.cooldown_ms = cooldown_ms
        self.smi = shutil.which("nvidia-smi")
        self.samples = []
        self.cooldown_pauses = 0

    def sample(self):
        if not self.smi:
            return None
        try:
            out = subprocess.check_output(
                [self.smi, "--query-gpu=temperature.gpu,power.draw,memory.used",
                 "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
            ).strip().splitlines()[0]
            temp, power, mem = [float(x.strip()) for x in out.split(",")]
            entry = {"temp_c": temp, "power_w": power, "vram_mib": mem}
            self.samples.append(entry)
            return entry
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None

    def breathe(self, step):
        if self.cooldown_ms > 0:
            time.sleep(self.cooldown_ms / 1000.0)
        if step % 8 == 0:
            info = self.sample()
            if info is None:
                return
            if info["temp_c"] >= self.hard_stop_c:
                raise RuntimeError(
                    f"Thermal guard hard stop: GPU reached {info['temp_c']:.0f} C >= {self.hard_stop_c} C"
                )
            while info is not None and info["temp_c"] >= self.max_temp_c:
                self.cooldown_pauses += 1
                time.sleep(2.0)
                info = self.sample()

    def summary(self):
        if not self.samples:
            return {"status": "unavailable"}
        return {
            "status": "monitored",
            "start_temp_c": self.samples[0]["temp_c"],
            "peak_temp_c": max(s["temp_c"] for s in self.samples),
            "end_temp_c": self.samples[-1]["temp_c"],
            "peak_power_w": round(max(s["power_w"] for s in self.samples), 2),
            "peak_vram_mib": round(max(s["vram_mib"] for s in self.samples), 1),
            "cooldown_pauses": self.cooldown_pauses,
            "thermal_limit_c": self.max_temp_c,
        }


class GemmaRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


def apply_rope(x: torch.Tensor, partial_factor: float = 1.0) -> torch.Tensor:
    """Rotary position embedding supporting Gemma-4 proportional partial RoPE."""
    bsz, n_heads, seq_len, dim = x.shape
    rot_dim = int(dim * partial_factor)
    rot_dim = rot_dim - (rot_dim % 2)
    if rot_dim <= 0:
        return x
    half = rot_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rot_dim, 2, device=x.device, dtype=torch.float32) / rot_dim))
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos()[None, None, :, :].to(x.dtype)
    sin = freqs.sin()[None, None, :, :].to(x.dtype)
    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return torch.cat([rotated, x_pass], dim=-1) if rot_dim < dim else rotated


class TALAGlobalBaseProjector(nn.Module):
    """Computes ONE global uncontextualized Token Base KV shared across all layers & loops (TALA)."""

    def __init__(self, cfg: LoopedGemmaConfig):
        super().__init__()
        self.cfg = cfg
        self.swa_k_base = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.tala_base_dim, bias=False)
        self.swa_v_base = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.tala_base_dim, bias=False)
        self.full_kv_base = nn.Linear(cfg.hidden_size, cfg.num_global_kv_heads * cfg.tala_global_base_dim, bias=False)
        if not cfg.attention_k_eq_v:
            self.full_v_base = nn.Linear(cfg.hidden_size, cfg.num_global_kv_heads * cfg.tala_global_base_dim, bias=False)
        else:
            self.full_v_base = None

    def forward(self, token_embeds: torch.Tensor):
        b, t, _ = token_embeds.shape
        c = self.cfg
        swa_k = self.swa_k_base(token_embeds).view(b, t, c.num_kv_heads, c.tala_base_dim).transpose(1, 2)
        swa_v = self.swa_v_base(token_embeds).view(b, t, c.num_kv_heads, c.tala_base_dim).transpose(1, 2)
        full_k = self.full_kv_base(token_embeds).view(b, t, c.num_global_kv_heads, c.tala_global_base_dim).transpose(1, 2)
        full_v = full_k if self.full_v_base is None else (
            self.full_v_base(token_embeds).view(b, t, c.num_global_kv_heads, c.tala_global_base_dim).transpose(1, 2)
        )
        if c.use_fp4_tala_base:
            swa_k = fake_quant_e2m1_group32(swa_k.reshape(b, t, -1)).view(b, t, c.num_kv_heads, c.tala_base_dim).transpose(1, 2)
            swa_v = fake_quant_e2m1_group32(swa_v.reshape(b, t, -1)).view(b, t, c.num_kv_heads, c.tala_base_dim).transpose(1, 2)
            full_k = fake_quant_e2m1_group32(full_k)
            full_v = full_k if self.full_v_base is None else fake_quant_e2m1_group32(full_v)
        return {"swa": (swa_k, swa_v), "full": (full_k, full_v)}


class Gemma4Attention(nn.Module):
    """Gemma-4 SWA / Full (k_eq_v=True) attention with optional TALA Base+Stage KV composition."""

    def __init__(self, cfg: LoopedGemmaConfig, layer_type: str):
        super().__init__()
        self.cfg = cfg
        self.layer_type = layer_type
        self.is_full = layer_type == "full_attention"
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_global_kv_heads if self.is_full else cfg.num_kv_heads
        self.head_dim = cfg.global_head_dim if self.is_full else cfg.head_dim
        self.groups = self.num_heads // self.num_kv_heads
        self.partial_rope = 0.25 if self.is_full else 1.0

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        if cfg.use_tala:
            self.stage_dim = cfg.tala_global_stage_dim if self.is_full else cfg.tala_stage_dim
            self.k_stage_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.stage_dim, bias=False)
            if self.is_full and cfg.attention_k_eq_v:
                self.v_stage_proj = None
            else:
                self.v_stage_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.stage_dim, bias=False)
        else:
            self.stage_dim = self.head_dim
            self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
            if self.is_full and cfg.attention_k_eq_v:
                self.v_proj = None
            else:
                self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, tala_base=None):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        if self.cfg.use_tala:
            base_k, base_v = tala_base["full" if self.is_full else "swa"]
            sk = self.k_stage_proj(x).view(b, t, self.num_kv_heads, self.stage_dim).transpose(1, 2)
            sv = sk if self.v_stage_proj is None else (
                self.v_stage_proj(x).view(b, t, self.num_kv_heads, self.stage_dim).transpose(1, 2)
            )
            k = torch.cat([base_k, sk], dim=-1)
            v = torch.cat([base_v, sv], dim=-1)
        else:
            k = self.k_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = k if self.v_proj is None else (
                self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
            )

        q = apply_rope(q, partial_factor=self.partial_rope)
        k = apply_rope(k, partial_factor=self.partial_rope)

        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        idx = torch.arange(t, device=x.device)
        causal = idx[:, None] >= idx[None, :]
        if not self.is_full:
            window_ok = (idx[:, None] - idx[None, :]) < self.cfg.sliding_window
            mask = causal & window_ok
        else:
            mask = causal
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, self.num_heads * self.head_dim)
        return self.o_proj(out)


class Gemma4GeGLUMLP(nn.Module):
    def __init__(self, cfg: LoopedGemmaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, ptx_geglu=None) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if ptx_geglu is not None and not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.float32:
            b, t, d = gate.shape
            act = ptx_geglu.run({
                "gate": gate.contiguous().view(b * t, d),
                "up": up.contiguous().view(b * t, d),
            })["y"].view(b, t, d)
        else:
            act = F.gelu(gate, approximate="tanh") * up
        return self.down_proj(act)


class Gemma4CycleLayer(nn.Module):
    """Single Gemma-4 layer whose post_attn_norm+res+pre_mlp_norm and GeGLU map to recursive PTX."""

    def __init__(self, cfg: LoopedGemmaConfig, layer_type: str):
        super().__init__()
        self.pre_attn_norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = Gemma4Attention(cfg, layer_type)
        self.post_attn_norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.pre_mlp_norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = Gemma4GeGLUMLP(cfg)
        self.post_mlp_norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, h: torch.Tensor, tala_base=None, ptx_dual_norm=None, ptx_geglu=None) -> torch.Tensor:
        attn_out = self.attn(self.pre_attn_norm(h), tala_base=tala_base)
        if ptx_dual_norm is not None and not torch.is_grad_enabled() and h.is_cuda and h.dtype == torch.float32:
            b, t, d = h.shape
            res = ptx_dual_norm.run({
                "x": attn_out.contiguous().view(b * t, d),
                "skip": h.contiguous().view(b * t, d),
                "w1": self.post_attn_norm.weight.contiguous(),
                "w2": self.pre_mlp_norm.weight.contiguous(),
            })
            r = res["r"].view(b, t, d)
            y = res["y"].view(b, t, d)
        else:
            r = self.post_attn_norm(attn_out) + h
            y = self.pre_mlp_norm(r)
        mlp_out = self.mlp(y, ptx_geglu=ptx_geglu)
        return self.post_mlp_norm(mlp_out) + r


class LoopStepAdapter(nn.Module):
    """Lightweight loop-step adapter (zero-initialized up projection for stable iterative refinement)."""

    def __init__(self, hidden_size: int, rank: int, eps: float = 1e-6):
        super().__init__()
        self.norm = GemmaRMSNorm(hidden_size, eps)
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=False)
        self.step_bias = nn.Parameter(torch.zeros(hidden_size))
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(F.silu(self.down(self.norm(h)))) + self.step_bias


class LoopedGemmaTALA(nn.Module):
    def __init__(self, cfg: LoopedGemmaConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.tala_base = TALAGlobalBaseProjector(cfg) if cfg.use_tala else None
        self.layers = nn.ModuleList([Gemma4CycleLayer(cfg, lt) for lt in cfg.layer_types])
        self.loop_adapters = (
            nn.ModuleList([LoopStepAdapter(cfg.hidden_size, cfg.adapter_rank, cfg.rms_norm_eps)
                           for _ in range(cfg.loop_steps)])
            if cfg.use_loop_adapter and cfg.loop_steps > 1
            else None
        )
        self.final_norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.ptx_dual_norm = None
        self.ptx_geglu = None

    def attach_recursive_ptx(self, dual_norm_runner, geglu_runner=None):
        self.ptx_dual_norm = dual_norm_runner
        self.ptx_geglu = geglu_runner

    def detach_recursive_ptx(self):
        self.ptx_dual_norm = None
        self.ptx_geglu = None

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x0 = self.embed(input_ids)
        tala_base = self.tala_base(x0) if self.tala_base is not None else None
        h = x0
        for step in range(self.cfg.loop_steps):
            if self.loop_adapters is not None:
                h = self.loop_adapters[step](h)
            for layer in self.layers:
                h = layer(h, tala_base=tala_base, ptx_dual_norm=self.ptx_dual_norm, ptx_geglu=self.ptx_geglu)
        h = self.final_norm(h)
        logits = F.linear(h, self.embed.weight)
        cap = self.cfg.final_logit_softcapping
        if cap and cap > 0:
            logits = cap * torch.tanh(logits / cap)
        return logits


def make_multihop_batch(batch_size: int, num_pairs: int, hops: int, vocab_size: int,
                        rng: Random, device):
    """Multi-hop associative pointer-chasing task where iterative depth genuinely matters.

    Format: [k0, v0, k1, v1, ..., k_{P-1}, v_{P-1}, SEP, p0, p1, ..., p_{hops}]
    Target loss is evaluated on predicting [p1, ..., p_{hops}] given the table and p0.
    """
    sep = vocab_size - 1
    usable = vocab_size - 1
    assert num_pairs <= usable
    seq_len = 2 * num_pairs + 1 + hops + 1
    xs = torch.zeros((batch_size, seq_len - 1), dtype=torch.long)
    ys = torch.full((batch_size, seq_len - 1), -100, dtype=torch.long)
    for b in range(batch_size):
        keys = rng.sample(range(usable), num_pairs)
        vals = keys[:]
        rng.shuffle(vals)
        table = dict(zip(keys, vals))
        tokens = []
        for k, v in zip(keys, vals):
            tokens.extend([k, v])
        tokens.append(sep)
        cur = rng.choice(keys)
        tokens.append(cur)
        for _ in range(hops):
            cur = table[cur]
            tokens.append(cur)
        xs[b] = torch.tensor(tokens[:-1], dtype=torch.long)
        # Predict every hop p1..p_hops (aligned at positions after p0).
        start_pos = 2 * num_pairs + 1
        ys[b, start_pos:] = torch.tensor(tokens[start_pos + 1:], dtype=torch.long)
    return xs.to(device), ys.to(device)


def train_gentle_variant(label: str, cfg: LoopedGemmaConfig, steps: int, batch_size: int,
                         lr: float, seed: int, device, guard: LaptopThermalGuard):
    torch.manual_seed(seed)
    model = LoopedGemmaTALA(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = Random(seed)
    eval_rng = Random(seed + 99991)
    eval_x, eval_y = make_multihop_batch(32, num_pairs=12, hops=4, vocab_size=cfg.vocab_size,
                                         rng=eval_rng, device=device)

    history = []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        bx, by = make_multihop_batch(batch_size, num_pairs=12, hops=4, vocab_size=cfg.vocab_size,
                                     rng=rng, device=device)
        opt.zero_grad(set_to_none=True)
        logits = model(bx)
        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), by.view(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        guard.breathe(step)

        if step in (1, steps // 2, steps):
            model.eval()
            with torch.no_grad():
                elog = model(eval_x)
                eloss = F.cross_entropy(elog.view(-1, cfg.vocab_size), eval_y.view(-1), ignore_index=-100).item()
                mask = eval_y != -100
                preds = elog.argmax(dim=-1)
                acc = (preds[mask] == eval_y[mask]).float().mean().item()
                # Final 4th-hop accuracy specifically tests deep multi-hop composition.
                final_acc = (preds[:, -1] == eval_y[:, -1]).float().mean().item()
            history.append({
                "step": step,
                "train_loss": round(loss.item(), 4),
                "eval_loss": round(eloss, 4),
                "eval_acc": round(acc, 4),
                "hop4_acc": round(final_acc, 4),
            })
    elapsed = time.perf_counter() - t0
    return model, {
        "label": label,
        "params": model.parameter_count(),
        "effective_depth": cfg.num_layers * cfg.loop_steps,
        "elapsed_s": round(elapsed, 2),
        "kv_cache_at_8k_bf16": kv_cache_analysis(cfg, seq_len=8192, dtype_bytes=2),
        "history": history,
    }


def benchmark_ptx_bridge(model: LoopedGemmaTALA, cfg: LoopedGemmaConfig, tools_dir, out_dir: Path,
                         seeds=(1009, 3011, 5011), rounds=15, batch_size=8, seq_len=32):
    """Compare Pure PyTorch vs Recursive-PTX-Accelerated Looped-Gemma+TALA across independent seeds."""
    device = next(model.parameters()).device
    model.eval()
    ptx_dir = out_dir / "ptx-dual-norm"
    runner_fused = load_dual_rmsnorm_runner(
        width=cfg.hidden_size, plan_key="stage_0_5", block=128,
        vector_io=True, use_fma=True, tools_dir=tools_dir, save_dir=ptx_dir / "stage_0_5",
    )
    runner_split = load_dual_rmsnorm_runner(
        width=cfg.hidden_size, plan_key="stage_0_4/stage_4_5", block=128,
        vector_io=True, use_fma=True, tools_dir=tools_dir, save_dir=ptx_dir / "stage_0_4_split",
    )

    modes = [
        ("pytorch_eager", None),
        ("recursive_ptx_fused", runner_fused),
        ("recursive_ptx_split_0_4", runner_split),
    ]
    parity_checks = {}
    timings = {name: [] for name, _ in modes}

    try:
        for seed in seeds:
            torch.manual_seed(seed)
            inp = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
            model.detach_recursive_ptx()
            with torch.no_grad():
                ref_logits = model(inp).clone()
                ref_top1 = ref_logits.argmax(dim=-1)

            for name, runner in modes:
                if runner is None:
                    model.detach_recursive_ptx()
                else:
                    model.attach_recursive_ptx(runner)
                with torch.no_grad():
                    out_logits = model(inp)
                    max_diff = (out_logits - ref_logits).abs().max().item()
                    top1_match = (out_logits.argmax(dim=-1) == ref_top1).float().mean().item()
                parity_checks.setdefault(name, []).append({
                    "seed": seed,
                    "max_abs_logit_diff": max_diff,
                    "top1_match_rate": top1_match,
                })
                if max_diff > 5e-4:
                    raise ValueError(f"{name} logit mismatch on seed {seed}: max_diff={max_diff}")

            # Randomized paired timing per seed (gentle: only `rounds` forward passes).
            rng = Random(seed)
            order = list(modes)
            samples = {name: [] for name, _ in modes}
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            with torch.no_grad():
                for rep in range(rounds + 3):
                    rng.shuffle(order)
                    for name, runner in order:
                        if runner is None:
                            model.detach_recursive_ptx()
                        else:
                            model.attach_recursive_ptx(runner)
                        start_ev.record()
                        _ = model(inp)
                        end_ev.record()
                        torch.cuda.synchronize()
                        if rep >= 3:
                            samples[name].append(start_ev.elapsed_time(end_ev))
            for name, _ in modes:
                timings[name].append({
                    "seed": seed,
                    "median_ms": round(median(samples[name]), 4),
                    "samples_ms": [round(x, 4) for x in samples[name]],
                })
    finally:
        model.detach_recursive_ptx()
        runner_fused.close()
        runner_split.close()

    # Confirmation check vs pytorch_eager across holdout seeds (3011, 5011).
    def confirm_vs_eager(cand_name):
        checks = []
        for idx in range(1, len(seeds)):
            c_s = timings[cand_name][idx]["samples_ms"]
            e_s = timings["pytorch_eager"][idx]["samples_ms"]
            gains = [(e - c) / e for c, e in zip(c_s, e_s)]
            checks.append({
                "seed": seeds[idx],
                "median_gain_pct": round(100.0 * median(gains), 2),
                "faster_fraction": round(sum(g > 0 for g in gains) / len(gains), 3),
            })
        return checks

    return {
        "dual_norm_calls_per_forward": cfg.num_layers * cfg.loop_steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "parity": parity_checks,
        "static_sass_fused": runner_fused.sass_metrics,
        "static_sass_split": runner_split.sass_metrics,
        "timings": timings,
        "confirmation_vs_pytorch_eager": {
            "recursive_ptx_fused": confirm_vs_eager("recursive_ptx_fused"),
            "recursive_ptx_split_0_4": confirm_vs_eager("recursive_ptx_split_0_4"),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=80, help="gentle training steps per variant")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--cooldown-ms", type=int, default=25, help="breathing pause per step for laptop GPU")
    parser.add_argument("--max-temp", type=int, default=74, help="thermal pause threshold in Celsius")
    parser.add_argument("--tools", type=Path, help="directory containing nvdisasm")
    parser.add_argument("--out", type=Path, default=Path("instruction_lab/evidence-looped-gemma-tala"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = LaptopThermalGuard(max_temp_c=args.max_temp, cooldown_ms=args.cooldown_ms)
    guard.sample()

    variants = [
        ("gemma_6L_1loop_baseline", LoopedGemmaConfig(loop_steps=1, use_loop_adapter=False, use_tala=False)),
        ("gemma_6L_4loop_naive_kv", LoopedGemmaConfig(loop_steps=4, use_loop_adapter=True, use_tala=False)),
        ("gemma_6L_4loop_tala", LoopedGemmaConfig(loop_steps=4, use_loop_adapter=True, use_tala=True)),
    ]

    results = {}
    tala_model = None
    tala_cfg = None
    for label, cfg in variants:
        model, summary = train_gentle_variant(
            label, cfg, steps=args.steps, batch_size=args.batch_size,
            lr=args.lr, seed=2026, device=device, guard=guard,
        )
        results[label] = summary
        last = summary["history"][-1]
        print(f"[{label}] params={summary['params']:,} depth={summary['effective_depth']} "
              f"eval_loss={last['eval_loss']} eval_acc={last['eval_acc']} hop4_acc={last['hop4_acc']} "
              f"time={summary['elapsed_s']}s", flush=True)
        if label == "gemma_6L_4loop_tala":
            tala_model, tala_cfg = model, cfg

    args.out.mkdir(parents=True, exist_ok=True)
    bridge_report = None
    if device.type == "cuda" and tala_model is not None:
        bridge_report = benchmark_ptx_bridge(tala_model, tala_cfg, args.tools, args.out)
        print("PTX bridge parity & holdout confirmation:",
              json.dumps(bridge_report["confirmation_vs_pytorch_eager"]), flush=True)

    guard.sample()
    report = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "thermal_guard": guard.summary(),
        "variants": results,
        "recursive_ptx_bridge": bridge_report,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Thermal guard summary:", json.dumps(report["thermal_guard"]), flush=True)


if __name__ == "__main__":
    main()
