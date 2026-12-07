"""Recover the single public BF16 gamma used in the GLM-5.3-Flash trials."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request, urlopen


MANIFEST = Path(__file__).with_name("evidence") / "layer0-rmsnorm-gamma.json"


def read_range(url, start, size):
    last = start + size - 1
    request = Request(f"{url}?download=true&range_start={start}",
                      headers={"Range": f"bytes={start}-{last}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=30) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
            f"bytes {start}-{last}/"
        ):
            raise ValueError("upstream did not return the requested byte range")
        data = response.read(size + 1)
    if len(data) != size:
        raise ValueError("wrong response length")
    return data


def gamma_npy_bytes(gamma):
    import numpy as np

    stream = BytesIO()
    np.save(stream, gamma, allow_pickle=False)
    return stream.getvalue()


def fetch_gamma(manifest):
    import numpy as np

    url = f"https://huggingface.co/{manifest['checkpoint']}/resolve/{manifest['revision']}/{manifest['shard']}"
    header_size = int.from_bytes(read_range(url, 0, 8), "little")
    if not 0 < header_size <= 8 * 1024 * 1024:
        raise ValueError("invalid safetensors header size")
    metadata = json.loads(read_range(url, 8, header_size))[manifest["tensor"]]
    start, stop = metadata["data_offsets"]
    size = manifest["source_bytes"]
    if metadata["dtype"] != "BF16" or metadata["shape"] != manifest["shape"] or start < 0 or stop - start != size:
        raise ValueError("upstream tensor layout does not match the manifest")
    raw = read_range(url, 8 + header_size + start, size)
    if hashlib.sha256(raw).hexdigest() != manifest["raw_sha256"]:
        raise ValueError("upstream tensor checksum differs")
    gamma = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
    data = gamma_npy_bytes(gamma)
    if hashlib.sha256(data).hexdigest() != manifest["npy_sha256"]:
        raise ValueError("converted gamma checksum differs")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    data = fetch_gamma(manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    print(hashlib.sha256(data).hexdigest(), args.output)


if __name__ == "__main__":
    main()
