"""Preserve disassembly and sample read-only board telemetry."""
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


def opcode_summary(disassembly):
    functions = {}
    current = None
    for line in disassembly.splitlines():
        symbol = re.match(r"\s*(stage_\d+_\d+):\s*$", line)
        if symbol:
            current = functions.setdefault(symbol.group(1), Counter())
            continue
        opcode = re.match(r"\s*/\*[\da-fA-F]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]*)\b", line)
        if opcode and current is not None:
            current[opcode.group(1).split(".")[0]] += 1
    return {name: dict(counts) for name, counts in functions.items()}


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
