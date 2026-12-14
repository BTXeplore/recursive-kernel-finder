"""910B1 proxy, executed in the same image as measure.py after candidate lock.

Keep all 85 state transitions and optional readers. Substitute local projections
and shared reads for the model internals. No HCCL, service, or cache miss claim.
"""
import json
import random
import sys
from pathlib import Path

import torch

if __package__:
    from ..measure import N, SIDES, errors, load, operands
else:
    from measure import N, SIDES, errors, load, operands


def inputs():
    first = operands(96, 1953)
    layers = []
    for i in range(85):
        params = operands(96, 1954+i)[4:]
        # Distinct, streamed projection weights, deliberately narrower than DSA/MoE.
        a = torch.randn(4096, 512, device="npu", dtype=torch.bfloat16)*0.015625
        b = torch.randn(512, 4096, device="npu", dtype=torch.bfloat16)*0.03125
        layers.append((params, a, b))
    return first[:4], layers


def forward(f, sides, initial, layers):
    state = initial
    kept = []
    for side, (params, a, b) in zip(sides, layers, strict=True):
        out = f(*state, *params, *SIDES[side])
        kept.append(out)
        h, p, c, y, cast, _ = out
        shared = (y @ a) @ b
        if side == "A":
            # Proxy for a second MoE reader, not a collective or a routing decision.
            x = shared + cast.to(torch.bfloat16)
        else:
            x = shared
        state = x, h, p, c
    return kept


def run(sides, tags):
    if sides != "AB"*40+"ACACA":
        raise ValueError("unknown decode backbone")
    if N.device_count() != 1:
        raise ValueError("isolate one device")
    N.set_device(0)
    fs = {k: load(k) for k in tags}
    with N.stream(N.Stream()):
        initial, layers = inputs()
        flush = torch.zeros(2**28, device="npu", dtype=torch.int8)
        graphs, outputs = {}, {}
        for tag, f in fs.items():
            for _ in range(2):
                forward(f, sides, initial, layers)
            N.synchronize()
            g = graphs[tag] = N.NPUGraph()
            with N.graph(g, stream=N.current_stream()):
                outputs[tag] = forward(f, sides, initial, layers)
            g.replay()
            N.synchronize()
        deltas = {k: [errors(a, b) for a, b in zip(outputs["gold"], seq, strict=True)]
                  for k, seq in outputs.items() if k != "gold"}
        if any(x for seq in deltas.values() for row in seq for x in row if x is not None):
            raise ValueError("chain differs from v21")
        order = list(tags)
        rng = random.Random(9317)
        samples = []
        start, end = N.Event(enable_timing=True), N.Event(enable_timing=True)
        for i in range(-10, 51):
            rng.shuffle(order)
            times = {}
            for k in order:
                flush.add_(1)
                start.record()
                graphs[k].replay()
                end.record()
                end.synchronize()
                us = start.elapsed_time(end)*1000
                if not 0 < us < float("inf"):
                    raise ValueError("invalid timing")
                times[k] = round(us, 4)
            if i >= 0:
                samples.append(dict(order=order[:], us=times))
    return dict(boundary="projection_proxy_85", sides=sides, m=96, seed=9317,
                deltas=deltas, samples=samples)


if __name__ == "__main__":
    seq = json.loads(Path(sys.argv[1]).read_bytes())["topology"]["sides"]
    data = run(seq, ["gold", *sys.argv[3:]])
    with open(sys.argv[2], "x") as f:
        print(json.dumps(data, allow_nan=False, indent=2), file=f)
