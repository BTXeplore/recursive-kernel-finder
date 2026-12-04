"""Zero-copy bridge launching instruction_lab PTX megakernels directly on live PyTorch CUDA tensors."""
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .driver import DevicePtr, Handle, Int, Ref, Size, UInt
from .evidence import disassemble_detailed
from .planner import buffer_shapes, plan_auto
from .ptx import emit_module


BRIDGE_SIGNATURES = {
    "cuDeviceGet": (Ref(Int), Int),
    "cuDeviceGetAttribute": (Ref(Int), Int, Int),
    "cuCtxGetCurrent": (Ref(Handle),),
    "cuLinkCreate_v2": (UInt, Ref(Int), Ref(Handle), Ref(Handle)),
    "cuLinkAddData_v2": (Handle, Int, Handle, Size, C.c_char_p, UInt, Ref(Int), Ref(Handle)),
    "cuLinkComplete": (Handle, Ref(Handle), Ref(Size)),
    "cuLinkDestroy": (Handle,),
    "cuModuleLoadData": (Ref(Handle), Handle),
    "cuModuleUnload": (Handle,),
    "cuModuleGetFunction": (Ref(Handle), Handle, C.c_char_p),
    "cuLaunchKernel": (Handle, UInt, UInt, UInt, UInt, UInt, UInt, UInt, Handle,
                       Ref(Handle), Ref(Handle)),
    "cuGetErrorString": (Int, Ref(C.c_char_p)),
}


class _CudaBridgeDriver:
    def __init__(self):
        self.lib = (C.WinDLL("nvcuda.dll") if sys.platform == "win32"
                    else C.CDLL("libcuda.so.1"))
        for name, argtypes in BRIDGE_SIGNATURES.items():
            fn = getattr(self.lib, name)
            fn.argtypes = argtypes
            fn.restype = Int

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            reason = C.c_char_p()
            self.lib.cuGetErrorString(status, C.byref(reason))
            desc = reason.value.decode() if reason.value else "unknown CUDA error"
            raise RuntimeError(f"{name}: {desc} (CUDA error {status})")

    def device_arch(self, ordinal=0):
        dev = Int()
        self.call("cuDeviceGet", C.byref(dev), ordinal)
        major, minor = Int(), Int()
        self.call("cuDeviceGetAttribute", C.byref(major), 75, dev.value)
        self.call("cuDeviceGetAttribute", C.byref(minor), 76, dev.value)
        return f"sm_{major.value}{minor.value}"

    def assemble_ptx(self, ptx_text, name="module.ptx"):
        info = C.create_string_buffer(8192)
        failure = C.create_string_buffer(8192)
        options = (Int * 4)(3, 4, 5, 6)
        values = (Handle * 4)(C.addressof(info), len(info), C.addressof(failure), len(failure))
        linker = Handle()
        self.call("cuLinkCreate_v2", 4, options, values, C.byref(linker))
        try:
            src = C.create_string_buffer(ptx_text.encode("utf-8"))
            self.call("cuLinkAddData_v2", linker, 1, src, len(src), name.encode("utf-8"), 0, None, None)
            image, size = Handle(), Size()
            self.call("cuLinkComplete", linker, C.byref(image), C.byref(size))
            return C.string_at(image, size.value)
        except RuntimeError as exc:
            raise RuntimeError(f"{exc}\n{failure.value.decode(errors='replace')}") from exc
        finally:
            self.call("cuLinkDestroy", linker)


class RecursivePTXRunner:
    """Compiles a formula partition plan into a live CUDA module runnable on PyTorch tensors."""

    def __init__(self, recipe, width, plan_key=None, block=128, vector_io=True, use_fma=True,
                 max_plans=32, tools_dir=None, save_dir=None, device_index=0):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("RecursivePTXRunner requires a CUDA-enabled PyTorch runtime")
        self.torch = torch
        # Ensure PyTorch's primary CUDA context is initialized and current on this thread.
        torch.cuda.set_device(device_index)
        _ = torch.empty(1, device=f"cuda:{device_index}")

        self.driver = _CudaBridgeDriver()
        self.arch = self.driver.device_arch(device_index)
        self.recipe = recipe
        self.width = int(width)
        self.block = int(block)
        self.vector_io = bool(vector_io)
        self.use_fma = bool(use_fma)
        self.device = torch.device(f"cuda:{device_index}")

        # Derive mathematical dependencies and stage interfaces (width fixed; row dynamic at launch).
        report, all_stages, plans, plan_costs, planner_mode = plan_auto(
            recipe, {"row": 1, "feature": self.width}, max_plans=max_plans
        )
        self.report = report
        self.shapes = buffer_shapes(recipe, report)
        self.planner_mode = planner_mode
        self.plans = plans
        self.plan_costs = plan_costs

        if plan_key is None:
            plan_key = next(k for k, ch in plans.items() if len(ch) == 1)
        if plan_key not in plans:
            raise ValueError(f"unknown plan_key {plan_key!r}; available: {sorted(plans)}")
        self.plan_key = plan_key
        self.chain = plans[plan_key]

        self.ptx_text = emit_module(
            recipe, report, self.shapes, list(self.chain), self.arch,
            vector_io=self.vector_io, block=self.block, use_fma=self.use_fma,
        )
        cubin_bytes = self.driver.assemble_ptx(self.ptx_text)
        self.cubin_sha256 = sha256(cubin_bytes).hexdigest()

        self.sass_metrics = None
        if save_dir is not None:
            out_dir = Path(save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "kernels.ptx").write_text(self.ptx_text, encoding="utf-8")
            if tools_dir is not None:
                cubin_path = out_dir / "kernels.cubin"
                cubin_path.write_bytes(cubin_bytes)
                try:
                    self.sass_metrics = disassemble_detailed(cubin_path, Path(tools_dir))
                except (FileNotFoundError, subprocess.CalledProcessError, OSError):
                    self.sass_metrics = None
                finally:
                    cubin_path.unlink(missing_ok=True)
        elif tools_dir is not None:
            with TemporaryDirectory(prefix="ptx-bridge-") as tmp:
                cubin_path = Path(tmp) / "kernels.cubin"
                cubin_path.write_bytes(cubin_bytes)
                try:
                    self.sass_metrics = disassemble_detailed(cubin_path, Path(tools_dir))
                except (FileNotFoundError, subprocess.CalledProcessError, OSError):
                    self.sass_metrics = None

        self._cubin_buf = C.create_string_buffer(cubin_bytes)
        self._module = Handle()
        self.driver.call("cuModuleLoadData", C.byref(self._module), self._cubin_buf)
        self._functions = {}
        for stage in self.chain:
            fn = Handle()
            self.driver.call("cuModuleGetFunction", C.byref(fn), self._module, stage.name.encode("utf-8"))
            self._functions[stage.name] = fn
        self._scratch_cache = {}

    def _get_buffer(self, name, rows):
        axes = self.shapes[name]
        shape = tuple(rows if a == "row" else self.width for a in axes)
        key = (name, shape)
        buf = self._scratch_cache.get(key)
        if buf is None:
            buf = self.torch.empty(shape, dtype=self.torch.float32, device=self.device)
            self._scratch_cache[key] = buf
        return buf

    def run(self, inputs, outputs=None):
        """Launch the compiled stage chain directly on live contiguous FP32 PyTorch CUDA tensors."""
        torch = self.torch
        buffers = {}
        rows = None
        for name, axes in self.recipe["inputs"].items():
            if name not in inputs:
                raise KeyError(f"missing input tensor {name!r}")
            t = inputs[name]
            if not (t.is_cuda and t.dtype == torch.float32 and t.is_contiguous()):
                raise ValueError(f"input {name!r} must be a contiguous CUDA float32 tensor")
            if self.vector_io and "feature" in axes and (t.data_ptr() % 16 != 0):
                raise ValueError(f"input {name!r} is not 16-byte aligned for vector_io")
            if "row" in axes:
                t_rows = t.shape[0]
                if rows is None:
                    rows = t_rows
                elif rows != t_rows:
                    raise ValueError(f"row mismatch for {name!r}: {t_rows} != {rows}")
            if "feature" in axes and t.shape[-1] != self.width:
                raise ValueError(f"width mismatch for {name!r}: {t.shape[-1]} != {self.width}")
            buffers[name] = t

        if rows is None or rows < 1:
            raise ValueError("at least one row-indexed input with rows >= 1 is required")

        provided_outputs = outputs or {}
        for stage in self.chain:
            for name in stage.writes:
                if name in provided_outputs:
                    out_t = provided_outputs[name]
                    if not (out_t.is_cuda and out_t.dtype == torch.float32 and out_t.is_contiguous()):
                        raise ValueError(f"output {name!r} must be a contiguous CUDA float32 tensor")
                    buffers[name] = out_t
                elif name in self.recipe["outputs"]:
                    axes = self.shapes[name]
                    shape = tuple(rows if a == "row" else self.width for a in axes)
                    buffers[name] = torch.empty(shape, dtype=torch.float32, device=self.device)
                else:
                    buffers[name] = self._get_buffer(name, rows)

        stream_handle = Handle(torch.cuda.current_stream(self.device).cuda_stream)
        for stage in self.chain:
            arg_names = (*stage.reads, *stage.writes)
            ptrs = [DevicePtr(buffers[n].data_ptr()) for n in arg_names]
            arg_array = (Handle * len(ptrs))(*(C.addressof(p) for p in ptrs))
            self.driver.call(
                "cuLaunchKernel",
                self._functions[stage.name],
                rows, 1, 1,
                self.block, 1, 1,
                0,
                stream_handle,
                arg_array,
                None,
            )
        return {name: buffers[name] for name in self.recipe["outputs"]}

    def close(self):
        if getattr(self, "_module", None) and self._module.value:
            try:
                cur = Handle()
                self.driver.call("cuCtxGetCurrent", C.byref(cur))
                if cur.value:
                    self.driver.call("cuModuleUnload", self._module)
            except RuntimeError:
                pass
            self._module = Handle()

    def __del__(self):
        self.close()


def load_dual_rmsnorm_runner(width, plan_key=None, block=128, vector_io=True, use_fma=True,
                             tools_dir=None, save_dir=None):
    """Build a zero-copy RecursivePTXRunner for Gemma-4's dual-RMSNorm + residual formula."""
    formula_path = Path(__file__).resolve().parent.parent / "norm_formula.json"
    recipe = json.loads(formula_path.read_text(encoding="utf-8-sig"))
    return RecursivePTXRunner(
        recipe, width=width, plan_key=plan_key, block=block,
        vector_io=vector_io, use_fma=use_fma, tools_dir=tools_dir, save_dir=save_dir,
    )


def load_geglu_runner(width, plan_key=None, block=128, vector_io=True, use_fma=True,
                      tools_dir=None, save_dir=None):
    """Build a zero-copy RecursivePTXRunner for Gemma-4's GeGLU (gelu_tanh(gate) * up) formula."""
    formula_path = Path(__file__).resolve().parent / "geglu_formula.json"
    recipe = json.loads(formula_path.read_text(encoding="utf-8-sig"))
    return RecursivePTXRunner(
        recipe, width=width, plan_key=plan_key, block=block,
        vector_io=vector_io, use_fma=use_fma, tools_dir=tools_dir, save_dir=save_dir,
    )
