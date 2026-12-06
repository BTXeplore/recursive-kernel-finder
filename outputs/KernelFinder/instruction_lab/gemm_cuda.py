"""Emit CUDA from the signed straight-line programs and compile natively with NVRTC."""

import ctypes as C
import os
import sys
from ctypes.util import find_library
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .gemm_candidates import TILES
from .gemm_program import allocate, compile_program, split_phases


def emit_steps(code, outputs, *, inputs, initial=()):
    """Slot assignments implement the same read-before-write schedule as the Lean replay."""
    slots, peak = allocate(code, outputs, initial)
    lines = ["T " + ", ".join(f"t{i}" for i in range(peak)) + ";"]
    lines.extend(f"t{slots[v]} = {inputs[v]};" for v in initial)

    def read(ref):
        i = abs(ref)
        value = f"t{slots[i]}" if i in slots else inputs[i]
        return value if ref > 0 else f"(-{value})"

    for i, op in code:
        sign = "*" if op.op == "mul" else "+"
        lines.append(f"t{slots[i]} = {read(op.a)} {sign} {read(op.b)};")
    return "\n".join(lines), [read(i) for i in outputs]


def kernel_source(p, *, float_counterexample=False, floating=False):
    lr, lc, mr, mc, kp = TILES[p.tile]
    a_inputs = {i + 1: f"a{i}" for i in range(4)}
    inputs = {**a_inputs, **{i + 5: f"b{i}" for i in range(4)}}
    dag = compile_program(p.formula, p.schedule)
    early = p.fusion == "early"
    if early:
        inner, refs = emit_steps(list(enumerate(dag.steps, 9)), dag.outputs, inputs=inputs)
        final, stores = "", [f"acc[u][v][{i}]" for i in range(4)]
    else:
        pre, post = split_phases(dag)
        inner, refs = emit_steps(pre, dag.products, inputs=inputs)
        final, stores = emit_steps(
            post,
            dag.outputs,
            initial=dag.products,
            inputs={x: f"acc[u][v][{i}]" for i, x in enumerate(dag.products)},
        )
    inner += "\n" + "\n".join(f"acc[u][v][{i}] += {x};" for i, x in enumerate(refs))
    writes = "\n".join(
        f"if ({'i' if q < 2 else 'i+H'} < M && {'j' if q % 2 == 0 else 'j+W'} < N) "
        f"C[(i+{q // 2}*H)*N+j+{q % 2}*W] = {val};"
        for q, val in enumerate(stores)
    )
    # These accessors explicitly check both the logical quadrant and the original extent.
    get_a = "(i < H && t < D && ar < M && ak < K) ? A[ar*K+ak] : T(0)"
    b_index = "bk*N+bc" if p.layout == "row" else "bc*K+bk"
    get_b = f"(j < W && t < D && bk < K && bc < N) ? B[{b_index}] : T(0)"
    shared = p.comm == "shared"
    shared_decl = "__shared__ T as[4][TR][KP], bs[4][KP][TC];" if shared else ""
    stage = (
        """
    for (int x = lane; x < 4*TR*KP; x += LR*LC) {
      int q=x/(TR*KP), r=(x/KP)%TR, t=x%KP;
      as[q][r][t] = getA(q,baseI+r,baseT+t);
    }
    for (int x = lane; x < 4*KP*TC; x += LR*LC) {
      int q=x/(KP*TC), t=(x/TC)%KP, c=x%TC;
      bs[q][t][c] = getB(q,baseT+t,baseJ+c);
    }
    __syncthreads();"""
        if shared
        else ""
    )
    a = [f"as[{q}][ri][kt]" if shared else f"getA({q},baseI+ri,baseT+kt)" for q in range(4)]
    b = [f"bs[{q}][kt][cj]" if shared else f"getB({q},baseT+kt,baseJ+cj)" for q in range(4)]
    read = "\n".join(
        f"T {prefix}{q}={val};" for prefix, exprs in (("a", a), ("b", b)) for q, val in enumerate(exprs)
    )
    scalar = "unsigned int" if p.bits == 32 else "unsigned long long"
    if float_counterexample:
        if p.bits != 32:
            raise ValueError("the rounding counterexample uses binary32")
        scalar = "float"
    if floating:
        scalar = "float" if p.bits == 32 else "double"
    storage = "float" if floating else scalar
    return f"""
extern "C" __global__ void {p.name}(const {storage}* __restrict__ A, const {storage}* __restrict__ B,
                                    {storage}* __restrict__ C,int M,int N,int K) {{
  using T={scalar};
  constexpr int LR={lr}, LC={lc}, MR={mr}, MC={mc}, KP={kp}, TR=LR*MR, TC=LC*MC;
  int H=(M+1)/2, W=(N+1)/2, D=(K+1)/2, gridCols=(W+TC-1)/TC;
  int lane=threadIdx.x, baseI=(blockIdx.x/gridCols)*TR, baseJ=(blockIdx.x%gridCols)*TC;
  auto getA = [&](int q,int i,int t) {{
    int ar=i+(q/2)*H, ak=t+(q%2)*D; return {get_a};
  }};
  auto getB = [&](int q,int t,int j) {{
    int bk=t+(q/2)*D, bc=j+(q%2)*W; return {get_b};
  }};
  {shared_decl}
  T acc[MR][MC][{len(refs)}]={{}};
  for (int baseT=0;baseT<D;baseT+=KP) {{
    {stage}
    #pragma unroll 1
    for (int kt=0;kt<KP;++kt) {{
      #pragma unroll
      for (int u=0;u<MR;++u) {{
        int ri=lane/LC+u*LR;
        #pragma unroll
        for (int v=0;v<MC;++v) {{
          int cj=lane%LC+v*LC;
          {read}
          {inner}
        }}
      }}
    }}
    {"__syncthreads();" if shared else ""}
  }}
  #pragma unroll
  for (int u=0;u<MR;++u) {{
    int i=baseI+lane/LC+u*LR;
    #pragma unroll
    for (int v=0;v<MC;++v) {{
      int j=baseJ+lane%LC+v*LC;
      if (i<H && j<W) {{
        {final}
        {writes}
      }}
    }}
  }}
}}
"""


class Nvrtc:
    def __init__(self, path=None):
        path = path or find_library("nvrtc")
        if not path and sys.platform == "win32":
            candidates = sorted(Path(sys.prefix).glob("Lib/site-packages/torch/lib/nvrtc64_*.dll"))
            if candidates:
                path = str(candidates[-1])
        if path and sys.platform == "win32" and Path(path).is_absolute():
            self.dll_dir = os.add_dll_directory(str(Path(path).parent))
            # NVRTC loads its versioned builtins by basename while compiling.
            self.builtins = [C.CDLL(str(dll)) for dll in Path(path).parent.glob("nvrtc-builtins64_*.dll")]
        self.lib = C.CDLL(path or "libnvrtc.so")
        self.lib.nvrtcGetErrorString.restype = C.c_char_p
        major, minor = C.c_int(), C.c_int()
        self.check(self.lib.nvrtcVersion(C.byref(major), C.byref(minor)))
        self.version = f"{major.value}.{minor.value}"

    def check(self, status):
        if status:
            raise RuntimeError(self.lib.nvrtcGetErrorString(status).decode())

    def compile(self, source, arch, extra=()):
        lib = self.lib
        prog = C.c_void_p()
        self.check(lib.nvrtcCreateProgram(C.byref(prog), source.encode(), b"gemm.cu", 0, None, None))
        try:
            arguments = (f"--gpu-architecture={arch}", "--std=c++17", *extra)
            opts = (C.c_char_p * len(arguments))(*(s.encode() for s in arguments))
            status = lib.nvrtcCompileProgram(prog, len(opts), opts)
            size = C.c_size_t()
            if status:
                self.check(lib.nvrtcGetProgramLogSize(prog, C.byref(size)))
                buf = C.create_string_buffer(size.value)
                self.check(lib.nvrtcGetProgramLog(prog, buf))
                raise RuntimeError(buf.value.decode())
            self.check(lib.nvrtcGetCUBINSize(prog, C.byref(size)))
            buf = C.create_string_buffer(size.value)
            self.check(lib.nvrtcGetCUBIN(prog, buf))
            return buf.raw
        finally:
            self.check(lib.nvrtcDestroyProgram(C.byref(prog)))


FLOAT_FLAGS = ("--fmad=false", "--ftz=false")


def module_images(candidates, cache, compiler, arch, *, floating=False):
    groups = {}
    for p in candidates:
        groups.setdefault((p.bits, p.tile, p.comm), []).append(p)
    for (bits, tile, comm), group in groups.items():
        source = "".join(kernel_source(p, floating=floating) for p in group)
        digest = sha256(source.encode()).hexdigest()
        flags = FLOAT_FLAGS if floating else ()
        variant = sha256(" ".join(flags).encode()).hexdigest()[:12] + "-" if flags else ""
        path = cache / f"{arch}-{compiler.version}-{variant}{digest}.cubin"
        if not path.exists():
            image = compiler.compile(source, arch, flags) if flags else compiler.compile(source, arch)
            with TemporaryDirectory(dir=cache) as scratch:
                tmp = Path(scratch) / "module.cubin"
                tmp.write_bytes(image)
                tmp.replace(path)
        yield (
            group,
            path,
            {
                "source": digest,
                "cubin": sha256(path.read_bytes()).hexdigest(),
                "group": f"{bits}-{tile}-{comm}",
            },
        )
