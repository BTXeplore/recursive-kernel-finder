"""Optional single-GPU integer arithmetic replay. Run with --write to capture a new device record."""

import argparse
import json
import statistics
from itertools import product
from pathlib import Path

from .seven_axis import midpoint_packet, midpoint_receive
from .seven_axis_reference import exact_polynomial, minimax_probe_error, reference_loss


def measure():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA-enabled PyTorch installation and GPU are required")
    device = torch.device("cuda", torch.cuda.current_device())
    rows = list(product(range(8), repeat=4))
    inputs = torch.tensor(rows, device=device, dtype=torch.int64)
    x,y,z,w = inputs.unbind(1)
    steps = (1,2,4)
    bits = range(5)
    col = lambda values: torch.tensor(list(values), device=device, dtype=torch.int64).reshape(-1,1)
    q = col(steps)
    radix = col((8,4,2))
    codewords = col(2**b for b in bits)
    sizes = (15+codewords-1)//codewords

    def replay():
        a,b,c,d = x//q, y//q, z//q, w//q
        packet = a*radix+b
        u,v = packet//radix, packet%radix
        scale = q*q
        dense = scale*((u*c+u*d)+(v*c+v*d))
        raw_factored = scale*((u+v)*(c+d))
        sum_packet = a+b
        projected = scale*(sum_packet*(c+d))
        token = (x+y)//sizes
        lo = token*sizes
        hi = torch.clamp(lo+sizes-1,max=14)
        lossy = ((lo+hi)*(z+w))//2
        return dense,raw_factored,projected,lossy

    outputs = [t.cpu().tolist() for t in replay()]
    truth = [exact_polynomial(*r) for r in rows]
    quant_errors, lossy_errors = [], []
    for j,step in enumerate(steps):
        expected = [exact_polynomial(*(v-v%step for v in r)) for r in rows]
        if any(path[j] != expected for path in outputs[:3]):
            raise RuntimeError(f"device quantized output disagrees at step {step}")
        observed = max(abs(a-b) for a,b in zip(outputs[0][j],truth))
        if observed != reference_loss(step):
            raise RuntimeError(f"device error disagrees at step {step}")
        quant_errors.append(observed)
    for b in bits:
        expected = [midpoint_receive(b,midpoint_packet(b,x,y),z,w) for x,y,z,w in rows]
        observed = max(abs(a-v) for a,v in zip(outputs[3][b],truth))
        if outputs[3][b] != expected or observed != minimax_probe_error(b):
            raise RuntimeError(f"device output or minimax radius disagrees at {b} bits")
        lossy_errors.append(observed)

    warmups, samples, repeats = 10, 25, 10
    for _ in range(warmups):
        replay()
    torch.cuda.synchronize(device)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(samples):
        start.record()
        for _ in range(repeats):
            replay()
        end.record()
        end.synchronize()
        times.append(round(1000*start.elapsed_time(end)/repeats,3))
    return {
        "kind": "single-GPU hardware measurement", "device": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)), "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda, "dtype": "int64", "rows": len(rows),
        "execution": "PyTorch eager CUDA integer kernels; inputs resident on one GPU",
        "timing_scope": "one replay of nine quantized paths and five midpoint paths over all rows",
        "two_site_latency_measured": False, "compared_output_values": len(rows)*(3*len(steps)+len(bits)),
        "quantized_worst_error_by_step_1_2_4": quant_errors, "minimax_error_by_bits_0_to_4": lossy_errors,
        "cuda_events": {"warmups": warmups, "samples": samples, "replays_per_sample": repeats,
                        "us_per_replay": times, "median_us_per_replay": statistics.median(times)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="save this hardware sample in seven-axis-cuda.json")
    args = parser.parse_args()
    record = measure()
    data = json.dumps(record,indent=2) + "\n"
    if args.write:
        Path(__file__).with_name("seven-axis-cuda.json").write_text(data,encoding="utf-8",newline="\n")
    print(data,end="")


if __name__ == "__main__":
    main()
