"""G42 MHC mixing projection, with the original FP32 linear operation."""

from dataclasses import dataclass
from math import isfinite


FEATURES = 4 * 5120
OUTPUTS = 4 + 4 + 4 * 4
RMS_EPS = 1e-20
TILES = (4096, 2048, 8192, 1024)
BASELINE = "g42_native"
ND_FORMAT = 2


@dataclass(frozen=True)
class Tiling:
    tile: int
    split: bool = False

    @property
    def route(self):
        return f"s{self.tile}" if self.split else str(self.tile)

    @property
    def name(self):
        return f"rms_split_k{self.tile}" if self.split else f"rms_widen_k{self.tile}"


def parse_tiling(value):
    split = value.startswith("s")
    tile = int(value[1:] if split else value)
    if tile not in TILES:
        raise ValueError(f"unsupported G42 tiling: {value}")
    return Tiling(tile, split)


def native_project(x, weight, gamma, eps):
    import torch
    import torch.nn.functional as F
    import torch_npu

    normalized, inverse_rms = torch_npu.npu_rms_norm(x, gamma, eps)
    del normalized
    if inverse_rms.dtype != torch.float32:
        raise ValueError("G42 requires FP32 inverse RMS statistics")
    return F.linear(x.float(), weight) * inverse_rms.reshape(x.shape[0], 1)


def project_candidate(x, weight, eps, tiling):
    import torch.nn.functional as F
    import torch_npu

    from .rms_widen import rms_reduce_scale, rms_widen, rms_widen_partials

    if torch_npu.get_npu_format(x) != ND_FORMAT:
        raise ValueError("the G42 Vector producer requires ND activation storage")
    if tiling.split:
        widened, partials = rms_widen_partials(x, tiling.tile)
        projected = F.linear(widened, weight)
        if torch_npu.get_npu_format(projected) != ND_FORMAT:
            projected = torch_npu.npu_format_cast(projected, ND_FORMAT)
        return rms_reduce_scale(partials, projected.contiguous(), x.shape[1], eps)

    widened, inverse_rms = rms_widen(x, eps, tiling.tile)
    return F.linear(widened, weight) * inverse_rms


def torch_control(x, eps, tiling):
    """CPU control for the masked FP32 tile reduction used by the producer."""
    import torch

    widened = x.float()
    if tiling.split:
        partials = [chunk.square().sum(1, keepdim=True) for chunk in widened.split(tiling.tile, dim=1)]
        total = torch.cat(partials, 1).sum(1, keepdim=True)
    else:
        sums = torch.zeros((x.shape[0], tiling.tile), dtype=torch.float32, device=x.device)
        for values in widened.split(tiling.tile, dim=1):
            sums[:, :values.shape[1]].add_(values.square())
        total = sums.sum(1, keepdim=True)
    inverse_rms = torch.rsqrt(total / x.shape[1] + eps)
    return widened, inverse_rms


def configured_tiles(spec):
    """Decode the opt-in row-to-tile mapping prepared before graph capture."""
    choices = {}
    for entry in spec.split(",") if spec else ():
        row_text, route = entry.split(":")
        row = int(row_text)
        if not 1 <= row <= 4096 or row in choices:
            raise ValueError(f"invalid or duplicate G42 row-to-tile entry: {entry}")
        choices[row] = parse_tiling(route)
    return choices


def try_project(routes, x, weight, eps):
    """Return None for inputs outside the explicitly selected NPU contract."""
    import torch

    tiling = routes.get(x.shape[0]) if x.ndim == 2 else None
    if (
        tiling is None or x.device.type != "npu" or not torch.is_inference_mode_enabled()
        or x.shape[1] != FEATURES or x.dtype != torch.bfloat16 or not x.is_contiguous()
        or weight.shape != (OUTPUTS, FEATURES) or weight.dtype != torch.float32
        or weight.device != x.device or not weight.is_contiguous()
        or not isfinite(eps) or eps != RMS_EPS
    ):
        return None

    import torch_npu

    if torch_npu.get_npu_format(x) != ND_FORMAT:
        return None
    return project_candidate(x, weight, eps, tiling)
