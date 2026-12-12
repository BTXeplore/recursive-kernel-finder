"""The small CUDA Driver API surface used to run preassembled cubins."""
from array import array
from contextlib import ExitStack
import ctypes as C
from pathlib import Path
import sys
from uuid import UUID


Handle = C.c_void_p
DevicePtr = C.c_uint64
UInt = C.c_uint
Int = C.c_int
Size = C.c_size_t
Float = C.c_float
Ref = C.POINTER
UUIDBytes = C.c_ubyte * 16

SIGNATURES = {
    "cuInit": (UInt,),
    "cuDeviceGet": (Ref(Int), Int),
    "cuDeviceGetName": (Handle, Int, Int),
    "cuDeviceGetAttribute": (Ref(Int), Int, Int),
    "cuDeviceGetUuid": (Ref(UUIDBytes), Int),
    "cuDriverGetVersion": (Ref(Int),),
    "cuCtxCreate_v2": (Ref(Handle), UInt, Int),
    "cuCtxDestroy_v2": (Handle,),
    "cuLinkCreate_v2": (UInt, Ref(Int), Ref(Handle), Ref(Handle)),
    "cuLinkAddData_v2": (Handle, Int, Handle, Size, C.c_char_p, UInt, Ref(Int), Ref(Handle)),
    "cuLinkComplete": (Handle, Ref(Handle), Ref(Size)),
    "cuLinkDestroy": (Handle,),
    "cuModuleLoadData": (Ref(Handle), Handle),
    "cuModuleUnload": (Handle,),
    "cuModuleGetFunction": (Ref(Handle), Handle, C.c_char_p),
    "cuFuncGetAttribute": (Ref(Int), Int, Handle),
    "cuOccupancyMaxActiveBlocksPerMultiprocessor": (Ref(Int), Handle, Int, Size),
    "cuMemAlloc_v2": (Ref(DevicePtr), Size),
    "cuMemFree_v2": (DevicePtr,),
    "cuMemcpyHtoDAsync_v2": (DevicePtr, Handle, Size, Handle),
    "cuMemcpyDtoHAsync_v2": (Handle, DevicePtr, Size, Handle),
    "cuMemsetD32Async": (DevicePtr, UInt, Size, Handle),
    "cuStreamCreate": (Ref(Handle), UInt),
    "cuStreamDestroy_v2": (Handle,),
    "cuStreamSynchronize": (Handle,),
    "cuLaunchKernel": (Handle, UInt, UInt, UInt, UInt, UInt, UInt, UInt, Handle,
                       Ref(Handle), Ref(Handle)),
    "cuStreamBeginCapture_v2": (Handle, Int),
    "cuStreamEndCapture": (Handle, Ref(Handle)),
    "cuGraphInstantiateWithFlags": (Ref(Handle), Handle, C.c_uint64),
    "cuGraphDestroy": (Handle,),
    "cuGraphExecDestroy": (Handle,),
    "cuGraphLaunch": (Handle, Handle),
    "cuEventCreate": (Ref(Handle), UInt),
    "cuEventDestroy_v2": (Handle,),
    "cuEventRecord": (Handle, Handle),
    "cuEventSynchronize": (Handle,),
    "cuEventElapsedTime": (Ref(Float), Handle, Handle),
    "cuGetErrorString": (Int, Ref(C.c_char_p)),
}


class GPU:
    def __init__(self, resources: ExitStack, ordinal):
        self.resources = resources
        self.lib = (C.WinDLL("nvcuda.dll") if sys.platform == "win32"
                    else C.CDLL("libcuda.so.1"))
        for name, arguments in SIGNATURES.items():
            entry = getattr(self.lib, name)
            entry.argtypes = arguments
            entry.restype = Int
        self.call("cuInit", 0)
        device = self.output("cuDeviceGet", Int, ordinal).value
        name = C.create_string_buffer(160)
        self.call("cuDeviceGetName", name, len(name), device)
        self.name = name.value.decode()
        self.uuid = f"GPU-{UUID(bytes=bytes(self.output('cuDeviceGetUuid', UUIDBytes, device)))}"
        self.driver_version = self.output("cuDriverGetVersion", Int).value
        major = self.output("cuDeviceGetAttribute", Int, 75, device).value
        minor = self.output("cuDeviceGetAttribute", Int, 76, device).value
        self.arch = f"sm_{major}{minor}"
        self.context = self.resource("cuCtxCreate_v2", "cuCtxDestroy_v2", 0, device)
        self.stream = self.resource("cuStreamCreate", "cuStreamDestroy_v2", 1)
        self.start = self.resource("cuEventCreate", "cuEventDestroy_v2", 0)
        self.stop = self.resource("cuEventCreate", "cuEventDestroy_v2", 0)

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            reason = C.c_char_p()
            self.lib.cuGetErrorString(status, C.byref(reason))
            description = reason.value.decode() if reason.value else "unknown CUDA error"
            raise RuntimeError(f"{name}: {description} (CUDA error {status})")

    def output(self, create, result_type, *args):
        result = result_type()
        self.call(create, C.byref(result), *args)
        return result

    def resource(self, create, destroy, *args, result_type=Handle):
        result = self.output(create, result_type, *args)
        self.resources.callback(self.call, destroy, result)
        return result

    def load(self, path, names):
        binary = C.create_string_buffer(Path(path).read_bytes())
        module = self.resource("cuModuleLoadData", "cuModuleUnload", binary)
        return {name: self.output("cuModuleGetFunction", Handle, module, name.encode())
                for name in names}

    def assemble(self, ptx):
        info = C.create_string_buffer(8192)
        failure = C.create_string_buffer(8192)
        # CU_JIT_INFO_LOG_BUFFER, its size, CU_JIT_ERROR_LOG_BUFFER, its size.
        options = (Int * 4)(3, 4, 5, 6)
        values = (Handle * 4)(C.addressof(info), len(info), C.addressof(failure), len(failure))
        linker = Handle()
        self.call("cuLinkCreate_v2", 4, options, values, C.byref(linker))
        try:
            source = C.create_string_buffer(ptx.read_bytes())
            self.call("cuLinkAddData_v2", linker, 1, source, len(source),
                      ptx.name.encode(), 0, None, None)  # CU_JIT_INPUT_PTX
            image, count = Handle(), Size()
            self.call("cuLinkComplete", linker, C.byref(image), C.byref(count))
            ptx.with_suffix(".cubin").write_bytes(C.string_at(image, count.value))
        except RuntimeError as error:
            raise RuntimeError(f"{error}\n{failure.value.decode(errors='replace')}") from error
        finally:
            if log := info.value + failure.value:
                ptx.with_suffix(".jit.txt").write_text(log.decode(errors="replace"), encoding="utf-8")
            self.call("cuLinkDestroy", linker)
        return ptx.with_suffix(".cubin")

    def allocate(self, nbytes):
        return self.resource("cuMemAlloc_v2", "cuMemFree_v2", nbytes, result_type=DevicePtr)

    def upload(self, pointer, host):
        self.call("cuMemcpyHtoDAsync_v2", pointer, C.addressof(C.c_char.from_buffer(host)),
                  len(host) * host.itemsize, self.stream)
        self.sync()

    def download(self, pointer, count, typecode="f"):
        host = array(typecode, [0]) * count
        self.call("cuMemcpyDtoHAsync_v2", C.addressof(C.c_char.from_buffer(host)), pointer,
                  len(host) * host.itemsize, self.stream)
        self.sync()
        return host

    def poison(self, pointer, count):
        self.call("cuMemsetD32Async", pointer, 0x7fc00000, count, self.stream)

    def sync(self):
        self.call("cuStreamSynchronize", self.stream)

    def launch(self, kernel, rows, arguments, block=32, shared_bytes=0):
        pointers = (Handle * len(arguments))(*(C.addressof(value) for value in arguments))
        self.call("cuLaunchKernel", kernel, rows, 1, 1, block, 1, 1, shared_bytes,
                  self.stream, pointers, None)

    def capture(self, launch):
        self.call("cuStreamBeginCapture_v2", self.stream, 0)
        graph = Handle()
        try:
            launch()
        finally:
            self.call("cuStreamEndCapture", self.stream, C.byref(graph))
        try:
            return self.resource("cuGraphInstantiateWithFlags", "cuGraphExecDestroy", graph, 0)
        finally:
            self.call("cuGraphDestroy", graph)

    def replay(self, graph):
        self.call("cuGraphLaunch", graph, self.stream)

    def time_microseconds(self, graph, *, before_start=None):
        self.replay(graph)
        if before_start is not None:
            before_start()  # queued on this stream, outside the two timing events
        self.call("cuEventRecord", self.start, self.stream)
        self.replay(graph)
        self.call("cuEventRecord", self.stop, self.stream)
        self.call("cuEventSynchronize", self.stop)
        return self.output("cuEventElapsedTime", Float, self.start, self.stop).value * 1000
