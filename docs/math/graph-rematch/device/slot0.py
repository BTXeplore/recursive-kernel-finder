"""Full-slot BF16 probes for the two already built bridges. No timing or logs."""

import argparse
import json
import struct
import sys
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple


N = 4096
D = 1 << 14                 # a and b are integers in units of 1/D.
Q = 4 * D                   # C and all pre-rounding results use units of 1/Q.
S = range(4)
PLAN = (("exact", 1, "B"), ("exact", 24, "B"), ("exact", 96, "B"),
        ("exact", 385, "B"), ("exact", 385, "A"), ("direction", 1, "B"),
        ("rounding", 7, "B"), ("branch", 24, "B"))


def require(condition, code):
    if not condition:
        raise ValueError(code)


@lru_cache(maxsize=None)
def bf16(q):
    """Signed 16-bit storage and exact decoded value in units of 1/Q."""
    require(abs(q) < 1 << 24, "fp32_bound")
    word, = struct.unpack(">I", struct.pack(">f", q / Q))
    bits = (word + 0x7FFF + ((word >> 16) & 1)) >> 16
    value, = struct.unpack(">f", struct.pack(">I", bits << 16))
    require((value * Q).is_integer(), "bf16_grid")
    return (bits if bits < 32768 else bits - 65536), int(value * Q)


class Row(NamedTuple):
    r: list                 # BF16 inputs, exactly integral
    c: list                 # physical [i,s], integer numerator
    want: list              # signed bit patterns [s,h]


class BranchRow(NamedTuple):
    r: list                 # BF16 inputs on the quarter grid
    c: list                 # physical [i,s], integer numerator over Q
    want: list
    x: list                 # branch, positive integer
    p: list                 # post, integer numerator over Q


def validate(row):
    """Independently contract physical C by column and bound every FP32 prefix."""
    r, c, want = row
    require(all(sum(v) == Q and min(v) > 0 for v in (*c, *zip(*c))), "stochastic")
    require(all(len(v) == N and max(map(abs, v)) <= 256 for v in r), "residual")
    for s in S:
        for h in range(N):
            terms = [c[i][s] * r[i][h] for i in S]
            require(sum(map(abs, terms)) < 1 << 24, "exact_prefix")
            require(bf16(sum(terms))[0] == want[s][h], "physical_reference")
    return row


def pairs(seed):
    """Cycle all four unit vectors or generate fixed small integers."""
    for j in range(N // 2):
        if seed is None:
            yield [int(i == j % 4) for i in S]
        else:
            v = []
            for _ in S:
                seed = (1664525 * seed + 1013904223) % (1 << 32)
                v.append((seed >> 16) % 9 - 4)
            yield v


def encode(a, b, source, exact):
    require(max(abs(a), abs(b)) <= D // 32, "coefficient")
    if exact:
        require(a and b, "nonzero")
    # L diag(aI+bJ, a) with a fourth zero column, then right-multiply by H.
    left = [[a, b, 0, 0], [b, a + b, 0, 0], [0, 0, a, 0]]
    left.append([-sum(col) for col in zip(*left)])
    ct = [[D + 4 * v - sum(line) for v in line] for line in left]
    c = [list(col) for col in zip(*ct)]
    r, want = [[] for _ in S], [[] for _ in S]
    for x0, y0, x1, y1 in source:
        for x, y, t in ((x0, y0, x0 + x1), (x1, y1, y0 + y1)):
            residual = (x, y, t, -x - y - t)
            u, v, w = a * x + b * y, b * x + (a + b) * y, a * t
            for s, z in enumerate((u, v, w, -u - v - w)):
                r[s].append(residual[s])
                bits, decoded = bf16(4 * z)
                require(not exact or decoded == 4 * z, "exact_bf16")
                want[s].append(bits)
    return validate(Row(r, c, want))


def direction():
    # Physical C = U/8 + P/2, P[i,i+1 mod 4] = 1. Probe r_h = e_(h mod 4).
    def entry(i, s):
        return Q // 8 + (Q // 2) * (s == (i + 1) % 4)

    c = [[entry(i, s) for s in S] for i in S]
    r = [[int(h % 4 == i) for h in range(N)] for i in S]
    want = [[bf16(entry(h % 4, s))[0] for h in range(N)] for s in S]
    wrong = [[bf16(entry(s, h % 4))[0] for h in range(N)] for s in S]
    require(sum(u != v for a, b in zip(want, wrong) for u, v in zip(a, b)) == 2 * N,
            "negative_control")
    return validate(Row(r, c, want)), wrong


def branch_row(a, b, seed, fixed):
    """branch.md §2. Here a, b, C and p initially use units of 1/32."""
    require(abs(a) == abs(b) == 1, "branch_coefficients")
    mat = [[a, b, 0], [b, -a, 0], [0, 0, a]]
    centered = [v + [-sum(v)] for v in mat]
    centered.append([-sum(v) for v in zip(*centered)])
    c = [[8 + val for val in v] for v in centered]
    require(all(min(v) > 0 and sum(v) == 32 for v in (*c, *zip(*c))), "branch_comb")
    p = [32, 32, 32 + a, 32 - a] if fixed else [32, 32, 32, 32 + a]
    require(all(0 < val < 64 for val in p) and sum(p) == (128 if fixed else 128 + a),
            "branch_post")
    r, want, branch = [[] for _ in S], [[] for _ in S], []
    for x0, y0, x1, y1 in pairs(seed):
        x0, x1 = x0 % 5 - 2, x1 % 5 - 2
        y0, y1 = 1 + y0 % 2, 1 + y1 % 2
        for x, y, t in ((x0, y0, x0), (x1, y1, y0 if fixed else x1)):
            # x,y denote X_h,Y_h here. The physical branch is Y_h.
            d = t - y if fixed else t
            w = (x, -y, d, 0)
            r4 = [4 * val - sum(w) - 4 * y for val in w]
            require(y > 0 and bf16(y * Q)[1] == y * Q, "branch_x_exact")
            branch.append(y)
            u, v, z = a * x - b * y, b * x + a * y, a * t
            total = 0 if fixed else a * y
            for s, expected in enumerate((u, v, z, total - u - v - z)):
                rq = r4[s] * (Q // 4)
                require(bf16(rq)[1] == rq, "branch_residual_exact")
                r[s].append(r4[s] / 4)
                # Every individual product and ordered prefix is on a 1/128 grid.
                acc = 4 * p[s] * y
                require(abs(acc) < 1 << 24, "branch_muls")
                for i in S:
                    prod = c[i][s] * r4[i]
                    acc += prod
                    require(max(abs(prod), abs(acc)) < 1 << 24, "branch_axpy")
                require(acc == 4 * expected, "branch_physical")
                q = expected * (Q // 32)
                bits, decoded = bf16(q)
                require(decoded == q, "branch_output_exact")
                want[s].append(bits)
    return BranchRow(r, [[v * (Q // 32) for v in row] for row in c], want,
                     branch, [v * (Q // 32) for v in p])


def fixtures():
    require(bf16(Q + 256)[1] == Q and bf16(Q + 768)[1] == Q + 1024, "ties_even")
    exact = [encode(a, b, pairs(None if not j else 731 + k), True)
             for j in (0, 1) for k, (a, b) in enumerate(
                 ((512, 512), (512, -512), (-512, 512), (-512, -512)))]
    control, wrong = direction()
    # Rows 0+1 and 3+4 each sum to the same coefficient point (512,1).
    # Row 6 is the affine origin. All seven rows have identical residuals.
    points = ((512, 0), (0, 1), (512, 1), (256, -1), (256, 2), (512, 1), (0, 0))
    rounded = [encode(a, b, [(1, 1, 0, 0)] * (N // 2), False) for a, b in points]
    for j in (0, 3):
        for i in S:
            for s in S:
                nums = [row.c[i][s] for row in rounded]
                require(nums[j] + nums[j + 1] == nums[j + 2] + nums[6], "affine_input")
    expected = [512, 1, 512, 255, 258, 512, 0]
    for row, z in zip(rounded, expected):
        require(row.want[0][::2] == [bf16(4 * z)[0]] * (N // 2), "rounding_probe")
    branch = [branch_row(a, b, seed, fixed) for fixed in (False, True)
              for a in (1, -1) for b in (1, -1) for seed in (731, 732, 733)]
    require(all(left.x == right.x and left.c == right.c and left.want[:2] == right.want[:2]
                for left, right in zip(branch[:12], branch[12:])), "branch_pairing")
    return {"exact": exact, "direction": [control], "rounding": rounded, "branch": branch}, wrong


def device_run(data, wrong):
    # Import after independent CPU preparation. The launch directory holds judge/.
    sys.path.insert(0, str(Path.cwd() / "judge"))
    from measure import N as npu, SIDES, load, torch

    require(npu.device_count() == 1, "single_device")
    npu.set_device(0)
    require(SIDES["B"] == (False, False) and SIDES["A"] == (True, False), "flags")
    methods = {"v21": load("gold"), "r2sub": load("r2sub")}
    results = {tag: {"bf16_mismatches_per_call": [], "elements": 0} for tag in methods}
    with npu.stream(npu.Stream()), torch.no_grad():
        for case, m, side in PLAN:
            rows = data[case]
            ids = torch.arange(m, device="cpu") % len(rows)

            def batch(key, dtype):
                table = torch.tensor([getattr(r, key) for r in rows], device="cpu", dtype=dtype)
                return table.index_select(0, ids)

            r = batch("r", torch.bfloat16)
            c = batch("c", torch.float32) / Q
            want = batch("want", torch.int16)
            if case == "branch":
                require(m == len(rows) == 24, "branch_rows")
                x = batch("x", torch.bfloat16)
                p = batch("p", torch.float32) / Q
            for tag, op in methods.items():
                def full(shape, value, dtype=torch.float32):
                    return torch.full(shape, value, dtype=dtype, device="npu")

                x_in = x.to("npu") if case == "branch" else full((m, N), 0, torch.bfloat16)
                p_in = p.to("npu") if case == "branch" else full((m, 4), .5)
                args = (x_in, r.to("npu"), p_in,
                        c.to("npu"), full((24, 4 * N), 0), full((3,), .125),
                        full((24,), 0), full((N,), 1, torch.bfloat16),
                        4, 20, 1e-6, 1e-6, *SIDES[side])
                out = op(*args)
                npu.synchronize()
                require(len(out) == 6 and out[0].device.type == "npu", "device_slot")
                got = out[0].cpu().contiguous()
                require(got.dtype == torch.bfloat16 and got.shape == (m, 4, N), "slot_format")
                bits = got.view(torch.int16)
                result = results[tag]
                result["elements"] += bits.numel()
                result["bf16_mismatches_per_call"].append(int((bits != want).sum().item()))
                if case == "direction":
                    other = torch.tensor([wrong], dtype=torch.int16, device="cpu")
                    result["wrong_direction_mismatches"] = int((bits != other).sum().item())
                if case == "rounding":
                    z = got[:, 0, ::2].float() * D
                    result["violations_even_s0"] = [
                        int(((z[j] + z[j + 1]) != (z[j + 2] + z[6])).sum().item())
                        for j in (0, 3)]
                if case == "branch":
                    sum_wrong = got.float().sum(dim=1) != (p.sum(dim=1, keepdim=True) - 4) * x.float()
                    result["branch"] = {
                        name: {"bf16_mismatches": int((bits[sl] != want[sl]).sum().item()),
                               "sum_mismatches": int(sum_wrong[sl].sum().item())}
                        for name, sl in (("full", slice(0, 12)), ("fixed", slice(12, 24)))}
                del args, out
    ok = all(not any(v["bf16_mismatches_per_call"]) and
             v["wrong_direction_mismatches"] == 2 * N and
             v["violations_even_s0"] == [N // 2, N // 2] and
             all(not any(part.values()) for part in v["branch"].values())
             for v in results.values())
    return dict(ok=ok, mode="npu_eager", slot=0, dtype="bf16", n=N, calls=PLAN, arms=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="CPU oracle only, standard library")
    parser.add_argument("output", type=Path, nargs="?", help="fresh device JSON filename")
    args = parser.parse_args()
    if args.self_test == (args.output is not None):
        parser.error("choose --self-test or a device output file")
    data, wrong = fixtures()
    if args.self_test:
        print(json.dumps(dict(ok=True, mode="cpu_oracle_only", n=N,
                              templates={k: len(v) for k, v in data.items()})))
        return 0
    require(not args.output.exists(), "output_exists")
    result = device_run(data, wrong)
    with args.output.open("x", encoding="utf-8") as stream:
        print(json.dumps(result, separators=(",", ":"), allow_nan=False), file=stream)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
