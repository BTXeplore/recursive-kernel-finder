"""Generate complete SM89 schedules for a checked XOR reader contract.

ABI: contiguous uint32 A[B,N], B[B,N], out[B,readers]. Distinct aligned
buffers, no aliasing. Each CTA has an integral number of full warps.
"""
from dataclasses import dataclass

from .algebra import character, plan


@dataclass(frozen=True)
class Schedule:
    placement: str
    method: str
    parts: int = 1
    pack: int = 1
    block: int = 128

    @property
    def key(self):
        return f"{self.placement}_{self.method}_p{self.parts}_v{self.pack}_b{self.block}"

    def lanes(self, p):
        return p.n if self.placement == "late" else p.q*self.parts


def identity(w):
    return len(w) == len(w[0]) and all(x == (i == j) for i, row in enumerate(w)
                                       for j, x in enumerate(row))


def schedules(p):
    if p.n > 32:
        return ()
    result = []
    for block in (128, 256):
        for method in ("direct", "walsh"):
            result.append(Schedule("late", method, block=block))
        methods = []
        if p.q != p.n:
            methods.extend(("walsh", "direct"))
        if not identity(p.reduced):
            methods.append("observer")
        for pack in (1, 2, 4):
            if p.kernel[:pack] != tuple(range(pack)):
                continue
            for j in range(len(p.kernel).bit_length()):
                parts = 1 << j
                if parts*pack <= len(p.kernel):
                    result.extend(Schedule("early", m, parts, pack, block) for m in methods)
    return tuple(result)


def linear_index(name, mapping):
    """Encode a linear bit permutation as a short XOR circuit, no lookup loads."""
    if all(k == value for k, value in enumerate(mapping)):
        return name
    terms = [f"((0u - (({name} >> {i}) & 1u)) & {mapping[1<<i]}u)"
             for i in range(len(mapping).bit_length()-1) if mapping[1<<i]]
    return "(" + (" ^ ".join(terms) or "0u") + ")"


def emit(p, s):
    if p != plan(p.readers) or s not in schedules(p):
        raise ValueError("schedule outside the checked search space")
    early = s.placement == "early"
    n, q, group = p.n, p.q, s.lanes(p)
    width = q if early else n
    outputs = len(p.readers)
    constants, body = [], []
    line = body.append

    def butterfly(names, size):
        for j in range(size.bit_length()-1):
            bit = 1 << j
            for var in names:
                line(f"{var} = __shfl_xor_sync(mask, {var}, {bit}, {size}) + "
                     f"((lane & {bit}) ? -{var} : {var});")

    def restrict(size):
        line(f"mask = __ballot_sync(mask, lane < {size});")
        line(f"if (lane >= {size}) return;")

    line(f"const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;")
    line(f"const unsigned r = tid / {group}, lane = tid % {group};")
    line("unsigned mask = 0xffffffffu;")
    line("unsigned x = 0, y = 0;")
    line("if (r < rows) {")
    if early:
        pack = s.pack
        line(f"  const unsigned col = lane % {q}, part = lane / {q};")
        index = linear_index("col", p.representatives)
        delta = linear_index("part", p.kernel[:s.parts*pack:pack])
        line(f"  const unsigned start = {index} ^ {delta};")
        for j in range(0, len(p.kernel), s.parts*pack):
            offset = f"(r * {n} + (start ^ {p.kernel[j]}u))"
            for var, data in (("x", "a"), ("y", "b")):
                if pack == 1:
                    op = "+" if character(p.phase, p.kernel[j]) == 1 else "-"
                    line(f"  {var} {op}= {data}[{offset}];")
                else:
                    label = f"{var}{j}"
                    line(f"  const uint{pack} {label} = reinterpret_cast<const uint{pack}*>"
                         f"({data})[{offset} / {pack}];")
                    for k in range(pack):
                        op = "+" if character(p.phase, p.kernel[j+k]) == 1 else "-"
                        line(f"  {var} {op}= {label}.{'xyzw'[k]};")
        if p.phase:
            line(f"  if (__popc(start & {p.phase}u) & 1) {{ x = -x; y = -y; }}")
    else:
        line(f"  x = a[r*{n}+lane]; y = b[r*{n}+lane];")
    line("}")
    if group > width:
        for j in range(s.parts.bit_length()-1):
            for var in ("x", "y"):
                line(f"{var} += __shfl_xor_sync(mask, {var}, {width << j}, {group});")
        restrict(width)

    if s.method == "direct":
        line("unsigned z = 0;")
        for j in range(width):
            if width > 1:
                line(f"z += __shfl_sync(mask, x, {j}, {width}) * __shfl_sync(mask, y, lane ^ {j}, {width});")
            else:
                line("z = x*y;")
    else:
        lifted = max(p.shifts) if s.method == "observer" else width.bit_length()-1
        line("using Word = " + ("unsigned long long;" if lifted else "unsigned;"))
        line("Word u = x, v = y;")
        butterfly(("u", "v"), width)
        if s.method == "observer":
            active = sum(1 << i for i in p.active)
            line(f"Word z = (({active}u >> lane) & 1u) ? u*v : 0;")
        else:
            line("Word t = u*v;")
            butterfly(("t",), width)
            line(f"unsigned z = (unsigned)(t >> {lifted});")

    if not early and n > q:
        line(f"const unsigned col = lane % {q};")
        line(f"const unsigned base = {linear_index('col', p.representatives)};")
        line("unsigned folded = 0;")
        for delta in p.kernel:
            op = "+" if character(p.phase, delta) == 1 else "-"
            line(f"folded {op}= __shfl_sync(mask, z, base ^ {delta}u, {n});")
        # Phase has no pivot bits. Every representative has positive sign.
        line("z = folded;")
        restrict(q)

    if s.method != "observer" and identity(p.reduced):
        line(f"if (r < rows) out[r*{q}+lane] = z;")
    else:
        matrix, shifts = ((p.numerators, p.shifts) if s.method == "observer"
                          else (p.reduced, [0]*outputs))
        for k, (row, d) in enumerate(zip(matrix, shifts)):
            data = ", ".join(map(str, row))
            constants.append(f"__device__ __constant__ int W{k}[{q}] = {{{data}}};")
            line(f"auto y{k} = z * W{k}[lane];")
            for j in range(q.bit_length()-1):
                line(f"y{k} += __shfl_xor_sync(mask, y{k}, {1<<j}, {q});")
            line(f"if (r < rows && lane == 0) out[r*{outputs}+{k}] = (unsigned)(y{k} >> {d});")
    signature = ('extern "C" __global__ void run(const unsigned* a, const unsigned* b, '
                 'unsigned* out, unsigned rows) {')
    return "\n".join(constants + [signature] + ["  "+v for v in body] + ["}", ""])
