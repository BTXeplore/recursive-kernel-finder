"""Verify v21 sources and reproduce the exact per-arm namespaces in a new directory."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
KERNEL = "mk_p0_3_kernel.cpp"
NAMES = (KERNEL, "mk_p0_3_binding.cpp", "CMakeLists.txt")


def verified(path, digest):
    data = path.read_text(encoding="utf8").encode()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected source {path.name}")
    return data


def rebuild(src, dst):
    meta = json.loads((HERE/"experiment.json").read_bytes())
    if meta["arms"] != {"A": "plaina", "B": "optb"} or meta["lock"] != meta["dev"]:
        raise ValueError("expected the unmodified two finalists")
    original = {name: verified(src/name, meta["source_sha256"][name]) for name in NAMES}
    dst.mkdir(parents=True, exist_ok=False)
    gold = dst/"gold"
    gold.mkdir()
    for name, data in original.items():
        (gold/name).write_bytes(data)
    for arm, tag in meta["arms"].items():
        script = HERE/"variants"/arm/"make_candidate.py"
        with TemporaryDirectory() as folder:
            candidate = Path(folder)/"source"
            subprocess.run([sys.executable, "-B", str(script), str(gold), str(candidate)], check=True)
            out = dst/tag
            out.mkdir()
            for name in NAMES:
                digest = meta["lock"][arm] if name == KERNEL else meta["source_sha256"][name]
                data = verified(candidate/name, digest)
                new = "rkf_"+tag
                target = out/name.replace("mk_p0_3", new)
                target.write_bytes(data.replace(b"mk_p0_3", new.encode()))
                if name == KERNEL:
                    verified(target, meta["compiled_sources"][tag])
                    print(arm, tag, sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: rebuild.py V21 NEW_DIRECTORY")
    rebuild(Path(sys.argv[1]), Path(sys.argv[2]))
