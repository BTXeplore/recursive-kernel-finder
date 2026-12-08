"""Run on a POSIX CPU with a C compiler supporting binary16. No accelerator runtime is loaded."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
from .records import DATA, digest, write_json


def measure(compiler):
    src = Path(__file__).with_name("cpu_model.c")
    flags = ["-std=gnu11", "-O3", "-march=native", "-ffp-contract=off", "-fno-fast-math"]
    with tempfile.TemporaryDirectory() as tmp:
        binary = str(Path(tmp) / "model")
        subprocess.run([compiler, *flags, str(src), "-lm", "-o", binary], check=True)
        rec = json.loads(subprocess.check_output([binary]))
    rec.update(cpu=next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name")), platform.machine()), os=platform.platform(),
               compiler=subprocess.check_output([compiler, "--version"], text=True).splitlines()[0], flags=flags,
               model_sha256=digest(src.read_bytes()), staged_median_ns=statistics.median(rec["staged_ns"]),
               grouped_median_ns=statistics.median(rec["grouped_ns"]),
               scope="one add, one smooth input, no reshape; original graph ordering; one CPU thread; preallocated buffers")
    rec["staged_over_grouped"] = rec["staged_median_ns"] / rec["grouped_median_ns"]
    return rec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cc", default="cc")
    p.add_argument("--out", type=Path, default=DATA / "cpu-performance.json")
    a = p.parse_args()
    write_json(a.out, measure(a.cc))
