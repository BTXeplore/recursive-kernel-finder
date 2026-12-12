"""Independent p0_3 probes. Record failures instead of excluding difficult rows."""
import argparse
import itertools
import json
import random

from measure import N, SIDES, operands, errors, load, torch


def fp64(xs, steps, eps):
    x, r, post, c, w, scale, bias, gamma = [t.cpu().double() for t in xs[:8]]
    # This FP64 probe uses a symmetric mix. The canary pass also tests orientation-sensitive mixes.
    z = (c @ r + post[:, :, None] * x[:, None, :]).bfloat16().double()
    v = z.flatten(1)
    p = (v @ w.T) * torch.rsqrt((v*v).mean(1, keepdim=True) + eps)
    a = torch.sigmoid(p[:, :4] * scale[0] + bias[:4]) + eps
    b = 2 * torch.sigmoid(p[:, 4:8] * scale[1] + bias[4:8])
    d = torch.softmax((p[:, 8:] * scale[2] + bias[8:]).reshape(-1, 4, 4), dim=2) + eps
    for j in range(steps):
        if j:
            d = d / (d.sum(2, keepdim=True) + eps)
        d = d / (d.sum(1, keepdim=True) + eps)
    h = (a[:, :, None]*z).sum(1).bfloat16().double()
    y = (h * torch.rsqrt((h*h).mean(1, keepdim=True)+eps) * gamma).bfloat16().double()
    return z, b, d, y, y, z.mean(1).bfloat16().double()


def check(ref, out):
    delta = errors(ref, out)
    if any(v is not None and v != 0 for v in delta):
        raise ValueError(delta)


def graph_check(op, gold, sizes):
    pool = N.graph_pool_handle()
    cases = []
    for m in sizes:
        args = (*operands(m, m), True, False)
        expected = gold(*args)
        op(*args)
        graph = N.NPUGraph()
        with N.graph(graph, pool=pool, stream=N.current_stream()):
            result = op(*args)
        cases.append((graph, expected, result, args))
    N.synchronize()
    start = N.memory_allocated()
    rng = random.Random(2026)
    for _ in range(20):
        rng.shuffle(cases)
        for graph, expected, result, _inputs in cases:
            graph.replay()
            check(expected, result)
    N.synchronize()
    return N.memory_allocated() - start


def run(op, gold):
    for m in [1, 24, 96, 385, 1711, 4179]:
        xs = operands(m, m)
        for extreme in (False, True):
            if extreme:
                xs[5].fill_(1e4)
                xs[6][::2] = -1e4
                xs[6][1::2] = 1e4
            out = op(*xs, True, False)
            check(gold(*xs, True, False), out)
            c = out[2]
            err = max((c.sum(k)-1).abs().max().item() for k in (1, 2))
            yield 1, m, dict(extreme=extreme, residual=err, passed=c.min().item() >= 0 and err <= 1e-5)
    for m in [17, 96, 385, 1537, 3073, 4179]:
        xs = operands(m, m)
        a = op(*xs, True, True)
        perm = torch.randperm(m, device="npu")
        result = []
        for ix in (perm, perm[:1]):
            args = tuple(x[ix] for x in xs[:4]) + xs[4:]
            b = op(*args, True, True)
            check(gold(*args, True, True), b)
            result.append(errors([x[ix] for x in a], b))
        yield 2, m, dict(max_abs=result)
    for m in [16385, 20000, 32768, 50000]:
        xs = operands(m, m)
        large = op(*xs, True, True)
        for start in range(0, m, 16384):
            sl = slice(start, start+16384)
            piece = op(*(x[sl] for x in xs[:4]), *xs[4:], True, True)
            check([v[sl] for v in large], piece)
        del large, piece, xs
        yield 3, m, True
    for i, v in enumerate([0, 1, -1000, 1e-6, 1e-40, -1, 1000]):
        xs = operands(12, i)
        if i in (0, 1, 3, 4):
            xs[0].fill_(v)
            xs[1].fill_(v)
            xs[6].zero_()
        elif i == 5:
            xs[7].neg_()
        else:
            xs[0][:, 5] = v
        out = op(*xs, True, True)
        check(gold(*xs, True, True), out)
        if not i:
            assert out[0].abs().max().item() == out[3].abs().max().item() == 0
            assert (out[2]-.25).abs().max().item() < 1e-5
        yield 4, i, True
    xs = operands(96, 0)
    def chain(f):
        x, r, p, c = xs[:4]
        for s in "ACA":
            r, p, c, x, _, _ = f(x, r, p, c, *xs[4:], *SIDES[s])
        return torch.ops._C_ascend.npu_hc_post(x[None], r[None], p[None], c[None])
    assert torch.equal(chain(op), chain(gold))
    yield 5, 96, True
    for m in (20000, 3073, 3072, 1537, 385, 384, 64, 15, 0, 8):
        xs = operands(m, m)
        xs[3].copy_(xs[3].roll(1, 1))
        guarded = []
        for x in xs[:8]:
            t = torch.full((x.numel()+128,), float("nan"), dtype=x.dtype, device=x.device)
            t[64:-64].copy_(x.flatten())
            guarded.append(t)
        out = op(*(t[64:-64].view_as(x) for t, x in zip(guarded, xs)), *xs[8:], True, True)
        check(gold(*xs, True, True), out)
        for t in guarded:
            assert t[:64].isnan().all().item() and t[-64:].isnan().all().item()
        yield 6, m, True
    for sizes in ((12, 96, 240, 512), (512, 240, 96, 12)):
        yield 7, sizes, dict(delta=graph_check(op, gold, sizes))
    compiled = torch.compile(lambda *xs: op(*xs), fullgraph=True, dynamic=True, backend="eager")
    for m in (96, 4179):
        xs = operands(m, m)
        for flags in SIDES.values():
            out = op(*xs, *flags)
            check(out, compiled(*xs, *flags))
            yield 8, m, flags
            check(gold(*xs, *flags), out)
            assert (out[4] is not None, out[5] is not None) == flags
            if flags[1]:
                assert torch.equal(out[0].float().mean(1).bfloat16(), out[5])
            yield 9, m, flags
    xs = operands(4, 2026)
    for steps, eps in itertools.product((1, 5, 20, 40), (1e-6, 1e-5, 1e-3)):
        args = (*xs[:9], steps, eps, eps, True, True)
        out = op(*args)
        check(gold(*args), out)
        want = fp64(xs, steps, eps)
        rel = [((a.cpu().double()-b).norm()/b.norm().clamp_min(1e-10)).item()
               for a, b in zip(out, want, strict=True)]
        yield 10, steps, dict(eps=eps, rel_l2=rel)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    a = p.parse_args()
    N.set_device(0)
    with N.stream(N.Stream()):
        for case in run(load(a.tag), load("gold")):
            print(json.dumps(case, allow_nan=False), flush=True)
