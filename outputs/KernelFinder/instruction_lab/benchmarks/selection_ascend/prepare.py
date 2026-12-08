"""Lower the frozen #224351 fixture to the standalone Ascend ACLNN replay inputs."""

import argparse
import hashlib
import json
import struct
from pathlib import Path


FIXTURE_SHA = "f8547e2c31c8f50feb8caed6bfc148755382afcbc14d7b5a355a473558897c17"
ORDER = ("balanced", "generated")


def port_bytes(sample, reader):
    scores = sample["scores"][reader["score_key"]]
    values = sample["values"][reader["value_key"]]
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:reader["k"]]
    output = bytearray()
    for i in order:
        low = values[i] & 15
        high = values[i] >> 4
        output.extend(struct.pack("<Ifbb", i, scores[i], low - 16 * (low >= 8),
                                  high - 16 * (high >= 8)))
    return bytes(output)


def cpp_list(items):
    return "{" + ",".join(map(str, items)) + "}"


def tree_cpp(tree):
    rank, compact, children = tree
    return cpp_list((rank, str(compact).lower(), cpp_list(map(tree_cpp, children))))


def prepare(fixture, dest):
    payload = fixture.read_bytes()
    if hashlib.sha256(payload).hexdigest() != FIXTURE_SHA:
        raise ValueError("expected the released #224351 fixture, byte for byte")
    data = json.loads(payload)
    domain = data["domain"]
    readers = domain["readers"]
    rows = sum(domain["rows"])
    samples = data["inputs"]
    if rows >= 512 or {(r["score_key"], r["value_key"]) for r in readers} != {("q0", "v0")}:
        raise ValueError("this replay requires one shared score/value contract and fewer than 512 IDs")
    lines = [
        "const std::vector<int> rows = " + cpp_list(domain["rows"]) + ";",
        "const std::vector<int> islands = " + cpp_list(domain["islands"]) + ";",
        "const std::vector<Reader> readers = " + cpp_list(
            cpp_list((r["rank"], r["k"])) for r in readers) + ";",
        f"constexpr int epochs = {len(samples)};",
        "const std::vector<int> seeds = " + cpp_list(s["seed"] for s in samples) + ";",
    ]
    for name in ORDER:
        groups = (cpp_list((cpp_list(g["audience"]), g["k"], tree_cpp(g["tree"])))
                  for g in data["groups"][name])
        lines.append("const std::vector<Group> " + name + " = " + cpp_list(groups) + ";")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "fixture.hpp").write_bytes(("\n".join(lines) + "\n").encode())
    with (dest / "inputs.bin").open("wb") as inputs, (dest / "reference.bin").open("wb") as ref:
        for sample in samples:
            scores = sample["scores"]["q0"]
            if not all(type(s) is int and abs(s) <= 63 for s in scores):
                raise ValueError("composite FP32 order key would need a new exactness certificate")
            inputs.write(struct.pack(f"<{rows}f", *scores))
            inputs.write(bytes(sample["values"]["v0"]))
            for n, reader in enumerate(readers):
                port = port_bytes(sample, reader)
                if hashlib.sha256(port).hexdigest() != sample["reader_sha256"][n]:
                    raise ValueError("independent order/codec disagrees with released port")
                ref.write(port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.fixture, args.destination)
