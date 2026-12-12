"""Calibrated device-time model for RKF stage candidates.

The constants below come from measurements on this machine, not from a simulator:

- ``BANDWIDTH_GBPS = 1070``: Ascend 910B1 mixed read/write stream bandwidth reported by the
  wio hardware limits probe.
- ``LAUNCH_US = 20``: fixed per-launch cost estimated from the eager-mode slope method.
- ``EFFICIENCY = 0.85``: fraction of peak bandwidth the model assumes for a large stream.

``predict_us`` is a *prediction*, not a measurement of the candidate that carries it. The
selected model parameters are echoed next to every prediction so a reader can recalibrate.
"""
from math import isfinite

BANDWIDTH_GBPS = 1070.0
LAUNCH_US = 20.0
EFFICIENCY = 0.85
NOTE = ("calibrated model (910B1 wio bandwidth + launch slope); predicted time, "
        "not a measurement of this candidate")


def _positive(value, name, *, allow_zero=False):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'non-negative' if allow_zero else 'positive'}")
    return float(value)


def predict_us(bytes_moved, launches, bandwidth_gbps=BANDWIDTH_GBPS, launch_us=LAUNCH_US,
               efficiency=EFFICIENCY):
    """Predicted device time in microseconds for ``bytes_moved`` over ``launches`` kernels."""
    moved = _positive(bytes_moved, "bytes_moved", allow_zero=True)
    if type(launches) is not int or launches < 0:
        raise ValueError("launches must be a non-negative integer")
    bandwidth = _positive(bandwidth_gbps, "bandwidth_gbps")
    fixed = _positive(launch_us, "launch_us", allow_zero=True)
    fraction = _positive(efficiency, "efficiency")
    if fraction > 1:
        raise ValueError("efficiency must not exceed 1")
    return moved / (bandwidth * 1e9 * fraction) * 1e6 + launches * fixed


def parameters(bandwidth_gbps=None, launch_us=None, efficiency=None):
    """Resolve the calibrated parameters, honouring explicit overrides."""
    resolved = {
        "bandwidth_gbps": BANDWIDTH_GBPS if bandwidth_gbps is None else _positive(bandwidth_gbps, "bandwidth_gbps"),
        "launch_us": LAUNCH_US if launch_us is None else _positive(launch_us, "launch_us", allow_zero=True),
        "efficiency": EFFICIENCY if efficiency is None else _positive(efficiency, "efficiency"),
    }
    if resolved["efficiency"] > 1:
        raise ValueError("efficiency must not exceed 1")
    return {"kind": "calibrated", "note": NOTE, **resolved,
            "formula": "bytes_moved / (bandwidth_gbps * 1e9 * efficiency) * 1e6 + launches * launch_us"}


def resolve(model=None):
    """Resolve a sparse override mapping (``bandwidth_gbps``/``launch_us``/``efficiency``)."""
    values = dict(model or {})
    unknown = set(values) - {"bandwidth_gbps", "launch_us", "efficiency"}
    if unknown:
        raise ValueError("unsupported device model override")
    return parameters(values.get("bandwidth_gbps"), values.get("launch_us"), values.get("efficiency"))


def add_arguments(parser):
    parser.add_argument("--bw-gbps", type=float, default=None,
                        help="override calibrated stream bandwidth in GB/s")
    parser.add_argument("--launch-us", type=float, default=None,
                        help="override calibrated fixed per-launch cost in microseconds")
    parser.add_argument("--efficiency", type=float, default=None,
                        help="override calibrated bandwidth efficiency in (0, 1]")


def from_arguments(args):
    """Sparse override mapping from parsed CLI flags, ready for ``certified_search``."""
    chosen = {"bandwidth_gbps": args.bw_gbps, "launch_us": args.launch_us, "efficiency": args.efficiency}
    return {name: value for name, value in chosen.items() if value is not None}
