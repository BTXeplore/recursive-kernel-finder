"""Rebuild the four-output synthetic #224351 input packet from its released CPU receipt."""

import argparse
import hashlib
import json
import random
import struct
from dataclasses import asdict
from pathlib import Path

from .offline_campaign import CONTROL_NAMES, selection_input
from .summary_search import synthesize

CASE = (
    Path(__file__).with_name("evidence") / "offline-20261207" / "selection-224351.json"
)


def fixture():
    evidence = json.loads(CASE.read_bytes())
    key = evidence["id"]
    domain, prices = selection_input(key)
    plans = synthesize(domain, prices)
    control = min(CONTROL_NAMES, key=lambda n: prices.key(plans[n].cost))
    groups = {
        name: [g._asdict() for g in plans[name].groups]
        for name in (control, "generated")
    }
    if (
        control != evidence["strongest"]
        or json.loads(json.dumps(groups["generated"])) != evidence["program"]
    ):
        raise ValueError("published program changed")
    inputs = []
    for epoch in range(12):
        seed = 16_000_001 + key + epoch * 104729
        rng = random.Random(seed)
        size = sum(domain.rows)
        scores = {
            q: [rng.randrange(-63, 64) for _ in range(size)]
            for q in sorted({r.score_key for r in domain.readers})
        }
        values = {
            v: [rng.randrange(256) for _ in range(size)]
            for v in sorted({r.value_key for r in domain.readers})
        }
        ports, hashes = [], []
        for reader in domain.readers:
            vector = scores[reader.score_key]
            ids = sorted(range(size), key=lambda idx: (-vector[idx], idx))[: reader.k]
            port = []
            for idx in ids:
                byte = values[reader.value_key][idx]
                decoded = (((byte & 15) ^ 8) - 8, ((byte >> 4) ^ 8) - 8)
                port.append((idx, vector[idx], decoded))
            hashes.append(
                hashlib.sha256(
                    b"".join(struct.pack("<Ifbb", i, s, *v) for i, s, v in port)
                ).hexdigest()
            )
            ports.append(port)
        original = hashlib.sha256(repr(ports).encode()).hexdigest()
        if epoch == 0 and original != evidence["output_sha256"]:
            raise ValueError("archived four-output hash differs")
        inputs.append(
            {
                "id": f"seed-{epoch}" if epoch else "archive",
                "seed": seed,
                "scores": scores,
                "values": values,
                "reader_sha256": hashes,
                "archive_repr_sha256": original,
            }
        )
    return {
        "schema": 1,
        "case_id": key,
        "domain": asdict(domain),
        "prices": asdict(prices),
        "groups": groups,
        "expected_payload": evidence["observed_materialization"],
        "archive_output_sha256": evidence["output_sha256"],
        "inputs": inputs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with parser.parse_args().output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(fixture(), f, separators=(",", ":"))
