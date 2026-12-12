"""One decoded batch, one stream, the two sides in each graph, 85 bridges per step."""
import json
from measure import N, SIDES, load, operands, torch, errors


def main():
    N.set_device(0)
    with N.stream(N.Stream()):
        args = operands(96, 13121)
        ops = {k: load(k) for k in ("gold", "combo")}
        for flags in [SIDES["A"], SIDES["B"]]:
            ref, candidate = (op(*args, *flags) for op in ops.values())
            assert not any(errors(ref, candidate))
        blocks = {}
        for k, op in ops.items():
            blocks[k] = g = N.NPUGraph()
            N.synchronize()
            with N.graph(g, stream=N.current_stream()):
                for i in range(85):
                    op(*args, i % 2 == 0, False)
        # Capture dispatch composition only. No inter-layer dependency is modelled here.
        starts = N.Event(enable_timing=True)
        ends = N.Event(enable_timing=True)
        traces = {k: [] for k in ops}
        for i in range(-10, 50):
            for name in (list(ops) if i % 2 == 0 else list(ops)[::-1]):
                starts.record()
                blocks[name].replay()
                ends.record()
                ends.synchronize()
                if i >= 0:
                    traces[name].append(round(starts.elapsed_time(ends)*1000, 4))
        print(json.dumps(traces), flush=True)


if __name__ == "__main__":
    main()
