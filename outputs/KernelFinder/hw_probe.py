"""Inventory accelerators and calibrate two small CUDA workloads on the selected device."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import shutil
from statistics import median
import subprocess
import sys


HERE = Path(__file__).resolve().parent
MIB = 1024 ** 2
METRICS = ("dram__bytes_read.sum", "dram__bytes_write.sum")
SOURCE = r"""
extern "C" __global__ void KF_empty() {}
extern "C" __global__ void KF_copy(const unsigned* a, unsigned* b, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i];
}
extern "C" __global__ void KF_fill(unsigned* a, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned x = i + 17;
    x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; x ^= x >> 16;
    if (i < n) a[i] = x;
}
"""


def run(argv, timeout=12):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, "", str(exc)


def find_tool(name, roots):
    located = shutil.which(name)
    if located:
        return located
    names = (name + ".exe", name) if os.name == "nt" else (name,)
    for root in roots:
        for filename in names:
            path = root / filename
            if path.is_file() and os.access(path, os.X_OK):
                return str(path)
    return None


def sdk_roots():
    amd = [Path("/opt/rocm/bin")]
    ascend = [Path("/usr/local/Ascend/ascend-toolkit/latest/bin"), Path("/usr/local/sbin"),
              Path("/usr/local/Ascend/driver/tools")]
    nvidia = [Path("/usr/local/cuda/bin"), *sorted(Path("/opt/nvidia/nsight-compute").glob("*/"))]
    for dirs, variables in ((amd, ("ROCM_PATH", "HIP_PATH")), (ascend, ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME")),
                            (nvidia, ("CUDA_PATH",))):
        for key in variables:
            if os.environ.get(key):
                dirs.append(Path(os.environ[key]) / "bin")
    if os.name == "nt":
        systems = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        nvidia.extend(sorted((systems / "NVIDIA Corporation").glob("Nsight Compute*"), reverse=True))
    return {"nvidia": nvidia, "amd": amd, "ascend": ascend}


def pci_inventory():
    ids = {"10de": "nvidia", "1002": "amd", "19e5": "ascend"}
    if os.name == "nt":
        query = ("[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
                 "$ErrorActionPreference='Stop'; "
                 "$p=Get-CimInstance Win32_PnPEntity -Filter \"DeviceID LIKE 'PCI%'\"; "
                 "ConvertTo-Json -InputObject @($p | Select-Object Name,PNPClass,DeviceID) -Compress")
        code, out, err = run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", query])
        if code != 0:
            return {"source": "Windows PnP", "status": "query_failed", "detail": err[-500:], "candidates": []}
        devices = []
        for row in json.loads(out.lstrip("\ufeff")):
            match = re.search(r"VEN_(\w{4})&DEV_(\w{4})", row["DeviceID"], re.I)
            if not match or match[1].lower() not in ids:
                continue
            cls, label = row["PNPClass"] or "", row["Name"] or ""
            if cls.lower() not in {"display", "computeaccelerator"} and not re.search("Ascend|Atlas|accelerator", label, re.I):
                continue
            devices.append({"platform": ids[match[1].lower()], "vendor_device": ":".join(match.groups()).lower(),
                            "class": cls, "name": label})
        return {"source": "Windows PnP", "status": "queried", "candidates": devices}
    base = Path("/sys/bus/pci/devices")
    devices = []
    if not base.is_dir():
        return {"source": "PCI sysfs", "status": "unavailable", "candidates": []}
    for path in base.iterdir():
        try:
            vendor, chip, cls = [(path / field).read_text().strip().lower().removeprefix("0x")
                                 for field in ("vendor", "device", "class")]
        except OSError:
            continue
        if vendor in ids and cls[:2] in {"03", "0b", "12"}:
            devices.append({"platform": ids[vendor], "vendor_device": f"{vendor}:{chip}", "class": cls, "bus": path.name})
    return {"source": "PCI sysfs", "status": "queried", "candidates": devices}


def platforms(pci):
    roots = sdk_roots()
    commands = {"nvidia": ("nvidia-smi", "ncu"), "amd": ("rocminfo", "amd-smi", "rocprofv3"),
                "ascend": ("npu-smi", "msprof")}
    result = {}
    for vendor, names in commands.items():
        tools = {n: find_tool(n, roots[vendor]) for n in names}
        candidates = [d for d in pci["candidates"] if d["platform"] == vendor]
        item = {"tools": tools, "pci_candidates": candidates, "kernel_execution": "not_measured",
                "tool_checks": {}}
        checks = {"rocminfo": [], "amd-smi": ["list"], "rocprofv3": ["--list-avail"],
                  "npu-smi": ["info", "-l"], "msprof": ["--help"]}
        for name, args in checks.items():
            if tools.get(name):
                code, out, err = run([tools[name], *args], timeout=15)
                item["tool_checks"][name] = {"arguments": args, "return_code": code,
                                              "output_excerpt": (out or err)[:2000]}
        result[vendor] = item
    return result


def probe_cuda():
    if str(HERE.parent) not in sys.path:
        sys.path.insert(0, str(HERE.parent))
    import kernel_boundary_probe as support
    return support.cp


def summarize(samples):
    return {"samples_us": samples, "median_us": median(samples)}


def cuda_measure(cp, device):
    props = cp.cuda.runtime.getDeviceProperties(device)
    fields = {"totalGlobalMem": "memory_bytes", "l2CacheSize": "l2_bytes",
              "multiProcessorCount": "sm_count", "warpSize": "warp_size",
              "maxThreadsPerBlock": "max_threads_per_block", "sharedMemPerBlock": "shared_bytes_per_block",
              "regsPerBlock": "registers_per_block"}
    spec = {label: int(props[key]) for key, label in fields.items() if key in props}
    spec.update(source="cudaGetDeviceProperties", device=device, name=props["name"].decode(),
                compute_capability=f"{props['major']}.{props['minor']}", cupy=cp.__version__,
                driver_api_version=cp.cuda.runtime.driverGetVersion(),
                runtime_version=cp.cuda.runtime.runtimeGetVersion(), pci_bus=cp.cuda.Device(device).pci_bus_id)
    free, _ = cp.cuda.runtime.memGetInfo()
    l2 = spec.get("l2_bytes", 0)
    # Limit allocations to at most one fifth of currently free device memory.
    small = min(MIB, max(4096, l2 // 8)) if l2 else MIB
    large = min(max(32 * MIB, 2 * l2), 128 * MIB, free // 10) // 4 * 4
    if large < small:
        return spec, {"status": "insufficient_free_memory", "free_bytes_before": free}
    stream = cp.cuda.Stream(non_blocking=True)
    mod = cp.RawModule(code=SOURCE)
    empty, copy, fill = (mod.get_function("KF_" + op) for op in ("empty", "copy", "fill"))
    import numpy as np

    def time_graph(enqueue, repeats):
        enqueue()
        stream.synchronize()
        stream.begin_capture()
        for _ in range(repeats):
            enqueue()
        graph = stream.end_capture()
        graph.launch(stream)
        stream.synchronize()
        start, end = cp.cuda.Event(), cp.cuda.Event()
        samples = []
        for _ in range(17):
            start.record(stream)
            graph.launch(stream)
            end.record(stream)
            end.synchronize()
            samples.append(1000 * cp.cuda.get_elapsed_time(start, end) / repeats)
        return {**summarize(samples), "nodes_per_replay": repeats}

    with stream:
        noop = time_graph(lambda: empty((1,), (1,), (), stream=stream), 128)
        transfers = []
        for size in dict.fromkeys((small, large)):
            count = size // 4
            a, b = cp.empty(count, cp.uint32), cp.empty(count, cp.uint32)
            grid, block = ((count + 255) // 256,), (256,)
            fill(grid, block, (a, np.uint32(count)), stream=stream)
            b.fill(0)
            timing = time_graph(lambda: copy(grid, block, (a, b, np.uint32(count)), stream=stream), 8)
            if not bool(cp.array_equal(a, b)):
                raise RuntimeError("copy validation failed")
            transfers.append({**timing, "array_bytes": size, "working_set_bytes": size * 2,
                              "effective_GB_s": 2 * size / (timing["median_us"] * 1000)})
            del a, b
    return spec, {"status": "measured", "method": "CUDA events around steady-state graph replays; one stream",
                  "empty_graph_node": noop, "copy": transfers,
                  "bandwidth_definition": "effective GB/s = logical read plus write bytes / elapsed time; cache may serve transfers"}


def numeric_counters(output):
    rows = csv.reader(output.splitlines())
    columns = {}
    for row in rows:
        if all(name in row for name in METRICS):
            columns = {name: row.index(name) for name in METRICS}
            continue
        if columns:
            try:
                values = {name: int(row[idx].replace(",", "")) for name, idx in columns.items()}
            except (ValueError, IndexError):
                continue
            if all(v >= 0 for v in values.values()):
                return values
    return None


def ncu_counters(path, device):
    if not path:
        return {"status": "tool_not_found", "tool": "ncu", "values": {}}
    args = [path, "--csv", "--page", "raw", "--print-units", "base", "--kernel-name-base", "function",
            "--kernel-name", "KF_copy", "--launch-count", "1", "--metrics", ",".join(METRICS),
            sys.executable, str(Path(__file__).resolve()), "--counter-workload", "--device", str(device)]
    code, out, err = run(args, timeout=60)
    values = numeric_counters(out)
    if code == 0 and values is not None:
        return {"status": "collected", "tool": path, "workload": "one KF_copy of 16 MiB", "values": values}
    combined = out + "\n" + err
    status = "permission_denied" if "ERR_NVGPUCTRPERM" in combined else "collection_failed"
    return {"status": status, "tool": path, "return_code": code, "detail": combined[-1600:].strip(), "values": {}}


def counter_workload(device):
    cp = probe_cuda()
    import numpy as np
    with cp.cuda.Device(device):
        n = 16 * MIB // 4
        a, b = cp.empty(n, cp.uint32), cp.empty(n, cp.uint32)
        mod = cp.RawModule(code=SOURCE)
        grid, block = ((n + 255)//256,), (256,)
        mod.get_function("KF_fill")(grid, block, (a, np.uint32(n)))
        mod.get_function("KF_copy")(grid, block, (a, b, np.uint32(n)))
        cp.cuda.Device(device).synchronize()


def profile(device=0):
    pci = pci_inventory()
    vendors = platforms(pci)
    report = {"schema_version": 1, "utc": datetime.now(timezone.utc).isoformat(),
              "os": platform.platform(), "pci_inventory": pci, "platforms": vendors,
              "reported": {}, "measured": {}, "counters": {}}
    try:
        cp = probe_cuda()
        if cp.cuda.runtime.is_hip:
            raise RuntimeError("this calibration uses CUDA; CuPy uses HIP on this machine")
        with cp.cuda.Device(device):
            spec, measured = cuda_measure(cp, device)
        report.update(reported=spec, measured=measured)
        vendors["nvidia"]["kernel_execution"] = measured["status"]
    except Exception as exc:
        report["measured"] = {"status": "unavailable", "detail": f"{type(exc).__name__}: {exc}"}
    nvidia = vendors["nvidia"]["tools"]
    if nvidia["nvidia-smi"] and report["reported"]:
        fields = "name,driver_version,power.draw,temperature.gpu,utilization.gpu,clocks.current.sm"
        code, out, err = run([nvidia["nvidia-smi"], "--id=" + report["reported"]["pci_bus"],
                              "--query-gpu=" + fields, "--format=csv,noheader,nounits"])
        report["telemetry_after_run"] = {"source": "nvidia-smi", "return_code": code,
                                         "fields": fields.split(","), "units": ["", "", "W", "C", "%", "MHz"],
                                         "values": next(csv.reader([out.strip()], skipinitialspace=True)) if code == 0 else [],
                                         "detail": err[-250:]}
    report["counters"]["nvidia"] = ncu_counters(nvidia["ncu"], device)
    for vendor, tool in (("amd", "rocprofv3"), ("ascend", "msprof")):
        report["counters"][vendor] = {"tool": tool, "status": "tool_present_no_collection"
                                      if vendors[vendor]["tools"][tool] else "tool_not_found", "values": {}}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    p.add_argument("--output", type=Path)
    p.add_argument("--counter-workload", action="store_true", help=argparse.SUPPRESS)
    opts = p.parse_args()
    if opts.device < 0:
        p.error("--device must be nonnegative")
    if opts.counter_workload:
        counter_workload(opts.device)
        return
    data = json.dumps(profile(opts.device), ensure_ascii=False, indent=2, allow_nan=False)
    if opts.output:
        opts.output.write_text(data + "\n", encoding="utf-8")
    else:
        print(data)


if __name__ == "__main__":
    main()
