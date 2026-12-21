"""Check the frontier counterexample and repair with Lean 4.36.0."""
import os
from pathlib import Path
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
KERNEL = HERE.parents[4] / "outputs" / "KernelFinder"
SOURCES = (
    KERNEL / "instruction_lab" / "lean" / "BoundaryDiscovery.lean",
    HERE / "frontier" / "MinimalStateFrontier.lean",
    HERE / "OneNode.lean",
    HERE / "FrontierRepair.lean",
)


def check():
    with tempfile.TemporaryDirectory() as temp:
        env = dict(os.environ, LEAN_PATH=temp)
        for src in SOURCES:
            print("Checking", src.name, flush=True)
            subprocess.run(
                ["lean", "-DwarningAsError=true", "-o", str(Path(temp) / (src.stem + ".olean")), src.name],
                env=env, cwd=src.parent, check=True,
            )


if __name__ == "__main__":
    check()
