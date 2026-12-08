"""Fetch the exact six commits into a separate bare-object archive."""
import argparse
from pathlib import Path
import subprocess
from .records import DATA, read


def fetch(root):
    root = root.resolve()
    project = Path(subprocess.check_output(["git", "-C", str(DATA), "rev-parse", "--show-toplevel"],
                                           text=True).strip()).resolve()
    if root.is_relative_to(project):
        raise ValueError("choose a third-party archive outside the RKF checkout")
    root.mkdir(parents=True, exist_ok=True)
    for name, pin in read(DATA / "pins.json").items():
        repo = root / (name + ".git")
        if not repo.exists():
            subprocess.run(["git", "init", "--bare", str(repo)], check=True)
        if subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--is-bare-repository"],
                                   text=True).strip() != "true":
            raise ValueError(f"expected bare archive: {repo}")
        cmd = ["git", "-C", str(repo)]
        exists = subprocess.run([*cmd, "cat-file", "-e", pin["commit"] + "^{commit}"], stderr=subprocess.DEVNULL)
        if exists.returncode:
            subprocess.run([*cmd, "fetch", "--depth=1", "--no-tags", pin["url"] + ".git", pin["commit"]], check=True)
        subprocess.run([*cmd, "update-ref", "refs/rkf/pinned/" + pin["commit"], pin["commit"]], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    fetch(p.parse_args().archive)
