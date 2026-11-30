"""CUDA Graph microbenchmarks. Each plan must produce the same live outputs."""
import itertools
import sys
import time
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel_boundary_probe as probe
from kernel_boundary_probe import cp, np

COPIES = 24
BLOCKS = (128, 256, 512, 1024)
ANCHORS = {"residual_norm": "A|BC", "gate": "A|B"}
GATE_SOURCE = r"""
__device__ float activate(float x) { return ACTIVATION; }
extern "C" __global__ void gate(const float* g,const float* u,float* tmp,float* y,int n,int mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (mode == 0) tmp[i] = activate(g[i]);
    if (mode == 1) y[i] = tmp[i] * u[i];
    if (mode == 2) y[i] = activate(g[i]) * u[i];
}
"""
ACTIVATIONS = {
    "gelu_pytorch_tanh": "0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f*x*x*x)))",
    "silu": "x / (1.0f + expf(-x))",
}


def capture_gate(rows, cols, activation, seed, stream, choices):
    rng = np.random.default_rng(seed)
    g, u = (rng.standard_normal((rows, cols), dtype=np.float32) for _ in range(2))
    g.flat[:5] = [-10, -1, 0, 1, 10]
    x = g.astype(np.float64)
    a = (x / (1 + np.exp(-x)) if activation == "silu" else
         0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3))))
    expected = (a * u).astype(np.float32)
    gate, up = cp.asarray(g), cp.asarray(u)
    tmp, out = cp.empty_like(gate), cp.empty_like(up)
    module = cp.RawModule(code=GATE_SOURCE.replace("ACTIVATION", ACTIVATIONS[activation]))
    kernel = module.get_function("gate")
    args = (gate, up, tmp, out, np.int32(g.size))
    cp.cuda.Device().synchronize()
    graphs = {}
    with stream:
        for layout, block in choices:
            modes = (0, 1) if layout == "A|B" else (2,)
            grid = ((g.size + block - 1) // block,)
            def launch():
                for mode in modes:
                    kernel(grid, (block,), (*args, np.int32(mode)), stream=stream)
            out.fill(cp.nan)
            tmp.fill(cp.nan)
            launch()
            np.testing.assert_allclose(out.get(), expected, rtol=2e-5, atol=2e-6)
            stream.begin_capture()
            for _ in range(COPIES):
                launch()
            graphs[layout, block] = stream.end_capture()
    return graphs, (module, args)


def measure(region, model, rows, seed, shortlist=None):
    stream = cp.cuda.Stream(non_blocking=True)
    if region == "residual_norm":
        cols = model["hidden_size"]
        layouts = ["|".join(s) for s in probe.contiguous_partitions("ABC")]
    else:
        cols = model["intermediate_size"]
        layouts = ["A|B", "AB"]
    choices = list(shortlist.items()) if shortlist else list(itertools.product(layouts, BLOCKS))
    if region == "residual_norm":
        arrays, r, y = probe.input_data(rows, cols, seed, model["epsilon"])
        modules = {b: probe.compile_module(cols, b, model["epsilon"]) for _, b in choices}
        graphs = {(s,b): probe.capture_plan(modules[b], s.split("|"), b, arrays, stream,
                                             COPIES, r, y) for s,b in choices}
    else:
        graphs, keepalive = capture_gate(rows, cols, model["activation"], seed, stream, choices)
    deadline = time.monotonic() + 0.35
    while time.monotonic() < deadline:
        for graph in graphs.values():
            graph.launch(stream)
        stream.synchronize()
    samples = probe.timed_rounds(graphs, stream, COPIES, 31 if shortlist else 11, seed)
    # The screen selects both the launch size and the comparison representatives.
    config = {s: min((b for a,b in choices if a == s), key=lambda b: median(samples[s,b]))
              for s in layouts}
    return {"rows":rows,"cols":cols,"seed":seed,"validated_plans":len(graphs),
            "copies":COPIES,"blocks":config,"samples_us":{
                s:samples[s,b] for s,b in config.items()},
            "all_screen_medians_us":{f"{s}@{b}":median(v) for (s,b),v in samples.items()}}


def comparison(samples, first, second):
    # Positive differences favor 'first'. Paired quantiles describe spread, not a CI.
    lhs, rhs = np.array(samples[first]), np.array(samples[second])
    savings = rhs - lhs
    gains = 100 * savings / rhs
    return {"candidate":first,"reference":second,"candidate_us":median(lhs),"reference_us":median(rhs),
            "saved_us":median(savings),"gain_pct":median(gains),"p20_pct":float(np.quantile(gains,.2)),
            "p80_pct":float(np.quantile(gains,.8))}


def confirm(region, model, rows, screen):
    initial = screen["samples_us"]
    choose = lambda names: min(names,key=lambda k:median(initial[k]))
    selected = choose(initial)
    # Decisions are frozen before measuring a fresh input and order.
    pairs = {}
    for edge in (["AB","BC"] if region == "residual_norm" else ["AB"]):
        pairs[edge] = (choose([k for k in initial if edge in k]),
                       choose([k for k in initial if edge not in k]))
    held = measure(region, model, rows, 32771+rows, screen["blocks"])
    samples = held["samples_us"]
    value = comparison(samples, selected, ANCHORS[region])
    decision = "reference" if selected == ANCHORS[region] else "inconclusive"
    if value["gain_pct"] >= 5 and value["p20_pct"] > 0:
        decision = "regional_gain"
    edges = {}
    for name,(join,cut) in pairs.items():
        edge = comparison(samples,join,cut)
        edge["action"] = ("join" if edge["gain_pct"] >= 5 and edge["p20_pct"] > 0 else
                          "cut" if edge["gain_pct"] <= -5 and edge["p80_pct"] < 0 else "uncertain")
        edges[name] = edge
    return {**held,"selected":selected,"decision":decision,"versus_reference":value,"edges":edges}
