"""Create a local third-party evidence archive, separate from the MIT implementation."""
import argparse
import gzip
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile, ZIP_STORED
from .records import DATA, atomic, digest, read


def pack(cache, target):
    with atomic(target) as tmp:
        with ZipFile(tmp, "w", compression=ZIP_STORED, allowZip64=True) as archive:
            archive.write(DATA / "pins.json", "pins.json")
            for repo, pin in read(DATA / "pins.json").items():
                local = cache / (repo + ".git")
                subprocess.run(["git", "-C", str(local), "fsck", "--full", "--no-reflogs", "--no-dangling"], check=True)
                archive.writestr(repo + ".git/config", "[core]\n\trepositoryFormatVersion = 0\n\tbare = true\n")
                archive.writestr(repo + ".git/HEAD", pin["commit"] + "\n")
                archive.writestr(repo + ".git/refs/heads/pinned", pin["commit"] + "\n")
                if (local / "shallow").exists():
                    archive.write(local / "shallow", f"{repo}.git/shallow")
                for p in sorted((local / "objects").rglob("*")):
                    if p.is_file() and re.fullmatch(r"(?:pack/pack-[0-9a-f]+\.(?:pack|idx|rev)|[a-f0-9]{2}/[a-f0-9]{38})",
                                                   p.relative_to(local / "objects").as_posix()):
                        archive.write(p, repo + ".git/" + p.relative_to(local).as_posix())
                for report, prefix in (("issue-pages", "page"), ("discussions", "discussion-page")):
                    manifest = DATA / f"{repo}-{report}.json"
                    archive.write(manifest, "manifests/" + manifest.name)
                    for n, meta in enumerate(read(manifest)["pages"], 1):
                        if "sha256" not in meta:
                            continue
                        key = f"{prefix}-{n:05}.json.gz"
                        raw = cache / "issue-archive" / repo / key
                        if digest(gzip.decompress(raw.read_bytes())) != meta["sha256"]:
                            raise ValueError(f"raw response mismatch for {repo}/{key}")
                        archive.write(raw, f"issue-archive/{repo}/{key}")
                        receipt = raw.with_suffix("").with_suffix(".receipt")
                        archive.write(receipt, f"issue-archive/{repo}/{receipt.name}")
            archive.writestr("README.txt", "The six shallow bare Git repositories retain their upstream licenses. "
                             "Use git -C <name>.git show HEAD:LICENSE and git ls-tree -r HEAD. "
                             "The public API responses are mutable evidence captured at the UTC times in manifests/. "
                             "Keep these third-party bytes separate from RKF's MIT code.\n")
        with ZipFile(tmp) as check:
            if bad := check.testzip():
                raise ValueError(f"archive CRC mismatch: {bad}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("archive", type=Path)
    a = p.parse_args()
    pack(a.cache, a.archive)
