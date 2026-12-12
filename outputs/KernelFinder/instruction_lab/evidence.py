"""Preserve disassembly, parse detailed SASS metrics, and sample read-only board telemetry."""
import csv
import re
import shutil
import subprocess
import time
from collections import Counter


TELEMETRY_FIELDS = ("timestamp", "pstate", "clocks.current.sm",
                    "clocks.current.memory", "power.draw", "temperature.gpu")


def find_tool(name, tools_dir):
    if tools_dir is not None:
        for suffix in (".exe", ""):
            candidate = tools_dir / (name + suffix)
            if candidate.is_file():
                return str(candidate.resolve())
        raise FileNotFoundError(f"{name} was not found in {tools_dir}")
    found = shutil.which(name)
    if not found:
        raise FileNotFoundError(f"{name} was not found. Use --tools with its directory.")
    return found


def disassemble(cubin, tools_dir):
    tool = find_tool("nvdisasm", tools_dir)
    run = subprocess.run([tool, str(cubin)], check=True, capture_output=True, text=True)
    cubin.with_suffix(".sass.txt").write_text(run.stdout, encoding="utf-8")
    return opcode_summary(run.stdout)


def disassemble_detailed(cubin, tools_dir):
    tool = find_tool("nvdisasm", tools_dir)
    run = subprocess.run([tool, str(cubin)], check=True, capture_output=True, text=True)
    cubin.with_suffix(".sass.txt").write_text(run.stdout, encoding="utf-8")
    return sass_metrics(run.stdout)


def entry_pattern(entry):
    """Stage symbols by default. Explicit symbols always match literally."""
    if entry is None:
        return r"stage_\d+_\d+"
    if not isinstance(entry,str) or not re.fullmatch(r"[a-zA-Z_$][\w$.]{0,255}",entry,re.ASCII):
        raise ValueError("invalid entry symbol")
    return re.escape(entry)


def opcode_summary(disassembly, *, entry=None):
    pattern = entry_pattern(entry)
    functions = {}
    current = None
    for line in disassembly.splitlines():
        if re.match(r"\s*\.section\s+",line):
            current = None
        symbol = re.match(r"\s*(" + pattern + r"):\s*$", line)
        if symbol:
            current = functions.setdefault(symbol.group(1), Counter())
            continue
        opcode = re.match(r"\s*/\*[\da-fA-F]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]*)\b", line)
        if opcode and current is not None:
            current[opcode.group(1).split(".")[0]] += 1
    return {name: dict(counts) for name, counts in functions.items()}


def sass_metrics(disassembly, *, entry=None):
    """Extract per-stage static SASS opcode counts, vector I/O breakdown, registers, and frame size.

    Note: All counts returned here are static SASS instruction / ELF metadata figures,
    distinct from dynamic DRAM/L2 hardware counters.
    """
    pattern = entry_pattern(entry)
    reg_counts = {}
    frame_sizes = {}
    min_stacks = {}
    current_section = None
    pending_attr = None
    pending_sym = None

    lines = disassembly.splitlines()
    for line in lines:
        if "EIATTR_FRAME_SIZE" in line:
            pending_attr = "frame"
            pending_sym = None
        elif "EIATTR_MIN_STACK_SIZE" in line:
            pending_attr = "stack"
            pending_sym = None
        elif "EIATTR_REGCOUNT" in line:
            pending_attr = "reg"
            pending_sym = None
        elif "EIATTR_" in line:
            pending_attr = None
            pending_sym = None

        if pending_attr:
            sym_m = re.search(r"index@\((" + pattern + r")\)", line)
            if sym_m:
                pending_sym = sym_m.group(1)
                continue
            val_m = re.search(r"\.word\s+(0x[\da-fA-F]+|\d+)", line)
            if pending_sym and val_m:
                val = int(val_m.group(1), 0)
                if pending_attr == "frame":
                    frame_sizes[pending_sym] = val
                elif pending_attr == "stack":
                    min_stacks[pending_sym] = val
                elif pending_attr == "reg":
                    reg_counts[pending_sym] = val
                pending_sym = None

        sec_m = re.match(r"\s*\.section\s+\.text\.(" + pattern + r")(?=[,\s]|$)", line)
        if re.match(r"\s*\.section\s+",line):
            current_section = None
        if sec_m:
            current_section = sec_m.group(1)
            continue
        if current_section:
            shi_m = re.search(r"SHI_REGISTERS=(\d+)", line)
            if shi_m:
                reg_counts[current_section] = int(shi_m.group(1))
                current_section = None

    functions = {}
    current = None
    for line in lines:
        symbol = re.match(r"\s*(" + pattern + r"):\s*$", line)
        if symbol:
            name = symbol.group(1)
            current = functions.setdefault(name, {
                "opcodes": Counter(),
                "detailed_io": Counter(),
                "total_instructions": 0,
            })
            continue
        if re.match(r"\s*\.section\s+", line):
            current = None
            continue
        opcode_m = re.match(r"\s*/\*[\da-fA-F]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]*)\b", line)
        if opcode_m and current is not None:
            full_op = opcode_m.group(1)
            base_op = full_op.split(".")[0]
            if base_op == "NOP":
                continue
            current["opcodes"][base_op] += 1
            current["total_instructions"] += 1
            if base_op in ("LDG", "STG", "LDL", "STL", "LDS", "STS"):
                if ".128" in full_op:
                    current["detailed_io"][f"{base_op}.128"] += 1
                elif ".64" in full_op:
                    current["detailed_io"][f"{base_op}.64"] += 1
                else:
                    current["detailed_io"][f"{base_op}.32"] += 1

    result = {}
    for name, info in functions.items():
        opcodes = dict(info["opcodes"])
        io_counts = dict(info["detailed_io"])
        result[name] = {
            "registers": reg_counts.get(name),
            "frame_size_bytes": frame_sizes.get(name, 0 if entry is None else None),
            "min_stack_size_bytes": min_stacks.get(name, 0),
            "total_instructions": info["total_instructions"],
            "opcodes": opcodes,
            "detailed_io": io_counts,
            "static_ldg_total": opcodes.get("LDG", 0),
            "static_stg_total": opcodes.get("STG", 0),
            "static_ldg_128": io_counts.get("LDG.128", 0),
            "static_stg_128": io_counts.get("STG.128", 0),
            "static_ffma": opcodes.get("FFMA", 0),
            "static_bar": opcodes.get("BAR", 0),
            "static_shfl": opcodes.get("SHFL", 0),
            "static_local_spill_ops": opcodes.get("LDL", 0) + opcodes.get("STL", 0),
        }
    return result


def sample_board(device, replay_batch, seconds=1.2):
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"status": "nvidia-smi unavailable", "samples": []}
    command = [smi, f"--id={device}", "--query-gpu=" + ",".join(TELEMETRY_FIELDS),
               "--format=csv,noheader,nounits", "--loop-ms=100"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, errors="replace") as process:
        try:
            deadline = time.monotonic() + seconds
            while process.poll() is None and time.monotonic() < deadline:
                replay_batch()
        finally:
            if process.poll() is None:
                process.terminate()
            stdout, stderr = process.communicate(timeout=4)
    samples = [dict(zip(TELEMETRY_FIELDS, row)) for row in csv.reader(
        stdout.splitlines(), skipinitialspace=True) if len(row) == len(TELEMETRY_FIELDS)]
    return {"status": "sampled" if samples else "no telemetry returned",
            "samples": samples, **({"diagnostic": stderr.strip()} if stderr.strip() else {})}
