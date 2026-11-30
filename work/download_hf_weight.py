import argparse
import concurrent.futures
import hashlib
import os
import threading
import time
from pathlib import Path
from urllib.parse import quote

import requests


def run(repo, revision, filename, expected_size, digest, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size == expected_size and hashlib.file_digest(destination.open("rb"), "sha256").hexdigest() == digest:
            print("Verified existing", destination, flush=True)
            return
        raise ValueError(f"Existing destination differs: {destination}")
    parts = Path(__file__).parent / "model-parts" / digest
    parts.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{quote(filename)}"
    size = 16 * 1024**2
    starts = range(0, expected_size, size)
    pool = threading.local()

    def fetch(start):
        end = min(start + size, expected_size) - 1
        part = parts / f"{start:012d}"
        if part.exists() and part.stat().st_size == end - start + 1:
            return
        if not hasattr(pool, "http"):
            pool.http = requests.Session()
        for attempt in range(5):
            try:
                with pool.http.get(url, params={"download": "true", "part": f"{start}-{attempt}"},
                                   headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                                   stream=True, timeout=(12, 60)) as resp:
                    resp.raise_for_status()
                    if resp.status_code != 206 or resp.headers.get("Content-Range") != f"bytes {start}-{end}/{expected_size}":
                        raise IOError(f"Unexpected range: {resp.status_code}, {resp.headers.get('Content-Range')}")
                    temp = part.with_suffix(".part")
                    with temp.open("wb") as f:
                        for data in resp.iter_content(1024**2):
                            f.write(data)
                    if temp.stat().st_size != end-start+1:
                        raise IOError("Truncated download")
                    os.replace(temp, part)
                return
            except (requests.RequestException, OSError) as exc:
                if attempt == 4:
                    raise RuntimeError(f"Chunk {start} failed: {type(exc).__name__}, status {getattr(getattr(exc,'response',None),'status_code',None)}") from None
                time.sleep(0.6 * 2**attempt)

    stamp = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(fetch, start) for start in starts]
        for count, future in enumerate(concurrent.futures.as_completed(futures),1):
            future.result()
            if count % 24 == 0 or count == len(starts):
                print(f"{count}/{len(starts)} in {time.monotonic()-stamp:.0f}s", flush=True)
    sha = hashlib.sha256()
    temp = destination.with_suffix(".incomplete")
    with temp.open("wb") as out:
        for start in starts:
            with (parts / f"{start:012d}").open("rb") as src:
                for chunk in iter(lambda:src.read(2**20), b""):
                    out.write(chunk)
                    sha.update(chunk)
    if sha.hexdigest() != digest:
        raise IOError("File digest differs from published LFS hash")
    os.replace(temp, destination)
    for start in starts:
        (parts / f"{start:012d}").unlink()
    parts.rmdir()
    print("SHA-256 verified", destination, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("revision")
    parser.add_argument("filename")
    parser.add_argument("size",type=int)
    parser.add_argument("sha")
    parser.add_argument("destination")
    a = parser.parse_args()
    run(a.repo,a.revision,a.filename,a.size,a.sha,a.destination)
