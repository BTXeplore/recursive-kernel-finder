"""Prebind the selected shared object in a disposable, already patched hot32 image."""
import os
from pathlib import Path

target = Path("/vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v4/mk_p0_sockets.py")
tag = os.environ["RKF_ARM"]
if not tag.isidentifier() or not tag.isascii():
    raise ValueError("invalid extension")
module = "mk_p0_3" if tag == "gold" else "rkf_" + tag
so, = (Path("/rkf") / tag / "build").glob("_" + module + "_ext*.so")
text = target.read_text()
if "def register_p0_candidate" not in text or "# RKF bridge" in text:
    raise ValueError("unexpected socket")
target.write_text(text + f'''
# RKF bridge
import torch as _torch
_torch.ops.load_library({str(so)!r})
_rkf_mhc = _torch.ops.{module}.mhc_bridge

def _rkf_bridge(*, branch_out, residual_prev, post_prev, comb_prev,
                hc_fn_next, hc_scale_next, hc_base_next, norm_weight, hc_mult=4,
                hc_sinkhorn_iters=20, norm_eps=1e-6, hc_eps=1e-6, emit_fp32_cast=True,
                emit_aux_mean=False):
    return _rkf_mhc(branch_out, residual_prev, post_prev, comb_prev, hc_fn_next,
                    hc_scale_next, hc_base_next, norm_weight, int(hc_mult),
                    int(hc_sinkhorn_iters), float(norm_eps), float(hc_eps),
                    bool(emit_fp32_cast), bool(emit_aux_mean))

register_p0_candidate("p0_3_mhc_bridge", _rkf_bridge)
print("RKF_registered {module}", flush=True)
''')


if os.environ.get("RKF_OBSERVE_SOCKET") == "1":
    # Sample the socket's existing counters only on an explicit post-run request.
    # Graph replay bypasses Python, so also inspect each rank's compiled graph.
    target.write_text(target.read_text() + '''
def _rkf_observe():
    import json
    import time
    from pathlib import Path
    while not Path("/tmp/rkf-read-counters").exists():
        time.sleep(5)
    print("RKF_socket " + json.dumps(get_p0_telemetry("p0_3_mhc_bridge"), sort_keys=True), flush=True)

import threading as _rkf_threading
_rkf_threading.Thread(target=_rkf_observe, daemon=True).start()
''')
