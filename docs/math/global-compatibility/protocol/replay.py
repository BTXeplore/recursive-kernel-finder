"""Recheck the frozen Global 0731 package without a device or older archives."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

if __package__:
    from . import verify as audit
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import verify as audit


ROOT = Path(__file__).resolve().parent.parent

# audit.digest uses SHA-256 of json.dumps(obj, sort_keys=True).encode().
# Reference records come from the 0731 challenge and joint archives.
INPUTS = "13d7b491f9cb07b509b7391e5c39b3d46142c43db954e17f3b5404a5c8f0cfa1"
GOLD_SOURCE = "b41043e5bf9a51db400d49851feba9d1e2eb04bb3b6f8a6b9f73e09dc1c08f1e"
GOLD_GRAPH = "71030398fbb279bb5d987eeb551c200d7f2ee999ad65710a440729ee403b1a59"
LAST_PRIOR_END = datetime.fromisoformat("2026-12-15T17:51:44+08:00")
# The present experiment's preregistered lock, independent of its service data.
LOCK = "3740be5a4e3c02785d010b5bde6164e1e365826e63055a05a982daaa7135422f"

# One SHA-256 per client detail file, never any requests or responses.
HISTORY = frozenset((
    # challenge G1 A1 A2 G2, two rounds per boot
    "da7fbae1ab8d6c9663c04b1edd9ac16ba1ac3edbc576c0f0cae9a9d3300125f6",
    "bcb7ed3f789b91c83ffb6aab304f063998fbd5457eee8706a67671eba48258da",
    "2430637ce100fa4a9e32504db41c5d39576016cd1fd04eba349aa3ba99c11f20",
    "7099c25bd805c1df7088dc603b0dfb4e32ac172e83a120bee24b191e97f3175f",
    "debbac2a12506953a4e82eb327c529e4c4f8794cf1a8d558a819849cef150070",
    "714dd9e3a35e8ee5cb5e8ee34ceb2252f45a68bd1f0f1caacd8d4449b3d394eb",
    "bbc41bdaed0057e0b681540b205b6be0670d7223008753a98d94d56b419f800d",
    "f532dc785dfb1dc8d89cf1663d27e0a87627faa410109b60c1be62fc5aa740bd",
    # joint G1 A1 T1, two rounds per boot
    "224d8ea1c4dca420f05b1fb7e785c2f5fcb60b29efc2517d143456706ee8fccf",
    "f10a48b67a04166fec5bc629ceea2d1e2dc196b8092d1c884fff3787b3e8ef66",
    "8e21dfd4a496f8cb1fe0a5fc4fede7a8596284788ad51e1a5e8a881691eaea87",
    "4d14cb92717ed6a785d41f2657aab91381f749db3808e63eb4e3eca9d87bae52",
    "e3105d18106089ec179f6064517b75e97fa2cd0681a815da77b2e0ab9c6ea93e",
    "50cf0302d6b9e377f48475f723c38a807fb0f90652ef9168e90085f1b6302feb",
))


def inputs(root):
    lock = audit.read(root / "LOCK.json")
    audit.check(audit.digest(lock) == LOCK and lock["order"] == list(audit.PLAN), "experiment lock")
    candidate = lock["nominee"]
    protocol = hashlib.sha256((root / "PROTOCOL.md").read_bytes()).hexdigest()
    audit.check(protocol == lock["protocol"], "protocol digest")
    controls = audit.read(root / "screen" / "controls.json")
    direct = audit.read(root / "screen" / "direct.json")
    for name, c in (("controls", controls), ("direct", direct)):
        reference = {k: c[k] for k in ("control_sha256", "entry", "parser")}
        audit.check(audit.digest(reference) == INPUTS, name + " historical inputs")
        audit.check(c["protocol_sha256"] == protocol, name + " protocol")
        audit.check(c["sources"][candidate] == lock["source"] and
                    c["binaries"][candidate] == lock["binaries"][candidate], name + " candidate identity")
        for arm in ("gold", candidate):
            rc = c["tests"]["build-" + arm]
            audit.check(type(rc) is int and rc == 0, name + " build " + arm)
    audit.check(audit.digest(controls["sources"]["gold"]) == GOLD_SOURCE, "v21 source identity")
    audit.check(controls["binaries"]["gold"] == lock["binaries"]["gold"] == audit.V21,
                "v21 binary identity")
    return lock


def replay(root=ROOT, evidence=None, inputs_only=False):
    lock = inputs(root)
    candidate = lock["nominee"]
    record = dict(scope="inputs_only", candidate=candidate, scheduled_order=lock["order"],
                  inputs_match_history=True, v21_source_and_build_match_history=True,
                  protocol_and_lock_match=True, can_dispatch=False)
    if inputs_only:
        return record
    folder = root / "evidence" if evidence is None else evidence
    data = audit.collect(folder, candidate)
    audit.check(data["g1"]["first"] > LAST_PRIOR_END, "boot predates end of historical series")
    for label, boot in data.items():
        arm = "gold" if label.startswith("g") else candidate
        audit.check(boot["binary"] == lock["binaries"][arm], label + " differs from locked binary")
        if arm == "gold":
            audit.check(audit.digest(boot["graph"]["backbone_sha256"]) == GOLD_GRAPH, label + " v21 graph")
    result = audit.report(data, candidate, HISTORY)
    result.update(record)
    result["scope"] = "four_boot_replay"
    result["boot_windows"] = {
        k: {"start": v["first"].isoformat(), "end": v["end"].isoformat()} for k, v in data.items()
    }
    result["registration_and_static_graphs_checked"] = True
    result["throughput_acceptance_kv_preemption_all_pass"] = all(
        result[k] for k in ("stable_throughput", "acceptance_ok", "kv_ok", "no_preemption"))
    result["unverified"].extend(["device replay counts", "causal attribution", "future performance",
                                 "model weight bytes", "independence of cache contents"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="package root, defaults to the parent of protocol")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--inputs-only", action="store_true", help="check the frozen inputs only, without scores")
    group.add_argument("--evidence", type=Path, help="directory containing g1, t1, t2, g2")
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.root, args.evidence, args.inputs_only), indent=2, allow_nan=False))
    except OSError as e:
        parser.error("cannot read " + (Path(e.filename).name if e.filename else "a required record"))
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as e:
        parser.error(str(e))
