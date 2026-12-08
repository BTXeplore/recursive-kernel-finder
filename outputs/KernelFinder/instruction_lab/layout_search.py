"""Finite placement search on a token-aligned region with named tensor ports.

Every live-out and side reader must be declared. Replicated inputs can be sliced
locally. Owned outputs are padded equal chunks in one TP group. A replicated
consumer needs one shared AllGather per owned producer port. No compression,
recomputation, cross-group transfer or implicit side-input movement is modeled.
All numerical certificates and time envelopes apply to this exact workload.
"""

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from .collective_handoff import TokenPartition


def natural(value, *, positive=False):
    if type(value) is not int or value < int(positive):
        raise ValueError(
            "expected a positive integer"
            if positive
            else "expected a nonnegative integer"
        )
    return value


def gate(value):
    if value not in ("pass", "fail", "unknown"):
        raise ValueError("a gate must be pass, fail or unknown")
    return value


def meet(states):
    return "fail" if "fail" in states else "unknown" if "unknown" in states else "pass"


@dataclass(frozen=True)
class Time:
    lower_ns: int = 0
    upper_ns: int | None = None
    estimate_ns: int | None = None
    certificate: str = ""

    def __post_init__(self):
        natural(self.lower_ns)
        if self.upper_ns is not None and natural(self.upper_ns) < self.lower_ns:
            raise ValueError("inverted timing bounds")
        if self.estimate_ns is not None:
            natural(self.estimate_ns)
        if (
            self.lower_ns or self.upper_ns is not None
        ) and not self.certificate.strip():
            raise ValueError(
                "nontrivial hard bounds require a workload-specific certificate"
            )


def receive_bytes(rows, ranks, bytes_per_row):
    natural(rows, positive=True)
    natural(ranks, positive=True)
    natural(bytes_per_row, positive=True)
    return TokenPartition(rows, ranks, 0).chunk * (ranks - 1) * bytes_per_row


def trace_crossings(rows_by_rank, replicated_ports):
    """Replay a layout predicate on actual per-layer row counts from the TP group.

    replicated_ports(layer, rows) maps each distinct materialized tensor to its
    bytes per row. The sum counts transferred payload across distinct layer
    invocations. Timing requires separate dependencies and overlap evidence.
    """
    if not rows_by_rank or not rows_by_rank[0]:
        raise ValueError("empty TP trace")
    rows = tuple(rows_by_rank[0])
    if any(tuple(rank) != rows for rank in rows_by_rank):
        raise ValueError("rank traces disagree on the group geometry")
    crossed = []
    for layer, count in enumerate(rows):
        natural(count, positive=True)
        ports = replicated_ports(layer, count)
        payloads = {
            p: receive_bytes(count, len(rows_by_rank), width)
            for p, width in ports.items()
        }
        if payloads:
            crossed.append({"layer": layer, "rows": count, "bytes_by_port": payloads})
    return {
        "layers": crossed,
        "receive_bytes_per_rank": sum(
            sum(x["bytes_by_port"].values()) for x in crossed
        ),
    }


@dataclass(frozen=True)
class Link:
    sku: str
    ranks: int
    gather: str
    estimated_Bps: int | None = None
    estimated_startup_ns: int = 0
    ingress_ceiling_Bps: int | None = None
    ceiling_certificate: str = ""

    def __post_init__(self):
        natural(self.ranks, positive=True)
        gate(self.gather)
        natural(self.estimated_startup_ns)
        for rate in (self.estimated_Bps, self.ingress_ceiling_Bps):
            if rate is not None:
                natural(rate, positive=True)
        if (
            self.ingress_ceiling_Bps is not None
            and not self.ceiling_certificate.strip()
        ):
            raise ValueError(
                "ingress ceiling must bound aggregate ingress across all active links"
            )

    def transfer(self, payload):
        def ns(rate):
            return (payload * 10**9 + rate - 1) // rate

        if not payload:
            return Time(0, 0, 0, "no transfer")
        floor = ns(self.ingress_ceiling_Bps) if self.ingress_ceiling_Bps else 0
        estimate = (
            self.estimated_startup_ns + ns(self.estimated_Bps)
            if self.estimated_Bps
            else None
        )
        return Time(
            lower_ns=floor, estimate_ns=estimate, certificate=self.ceiling_certificate
        )


@dataclass(frozen=True)
class Port:
    name: str
    row_bytes: int
    replica_agreement: str = "unknown"


@dataclass(frozen=True)
class Op:
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[Port, ...]
    full: Time
    owned: Time | None = None
    row_contract: str = "unknown"
    full_backend: str = "unknown"
    owned_backend: str = "unknown"


@dataclass(frozen=True)
class Region:
    sku: str
    rows: int
    ranks: int
    ops: tuple[Op, ...]
    liveouts: dict[str, str]
    schedule_feasible: str

    def __post_init__(self):
        natural(self.rows, positive=True)
        natural(self.ranks, positive=True)
        gate(self.schedule_feasible)
        ports, names = set(), set()
        for op in self.ops:
            if (
                not op.name
                or op.name in names
                or not set(op.inputs) <= ports
                or not op.outputs
            ):
                raise ValueError(
                    "operations must have unique names, outputs and topologically ordered inputs"
                )
            names.add(op.name)
            for check in (op.row_contract, op.full_backend, op.owned_backend):
                gate(check)
            for port in op.outputs:
                if not port.name or port.name in ports:
                    raise ValueError("duplicate or empty port")
                ports.add(port.name)
                natural(port.row_bytes, positive=True)
                gate(port.replica_agreement)
        if (
            not self.liveouts
            or not self.liveouts.keys() <= ports
            or not set(self.liveouts.values()) <= {"owned", "replicated"}
        ):
            raise ValueError("invalid external output contract")
        live = set(self.liveouts)
        for op in reversed(self.ops):
            if not any(p.name in live for p in op.outputs):
                raise ValueError("dead operation in cost region")
            live.update(op.inputs)


def evaluate(region, link, owned):
    if (region.sku, region.ranks) != (link.sku, link.ranks):
        raise ValueError("link evidence belongs to a different SKU or group size")
    if not owned <= {op.name for op in region.ops if op.owned is not None}:
        raise ValueError("missing local implementation")
    math_checks = {}
    device_checks = {"whole-region schedule and peak memory": region.schedule_feasible}
    emitters, timings, gathers = {}, {}, {}

    # Task finish lower bounds follow dependencies; a serial sum of certified
    # upper durations is feasible under the declared schedule contract.
    def task(key, parents, time):
        timings[key] = (
            max((timings[p][0] for p in parents), default=0) + time.lower_ns,
            time,
        )
        return key

    def read(port_name, layout):
        producer, port = emitters[port_name]
        if producer not in owned or layout == "owned" or region.ranks == 1:
            return ("op", producer)
        if port_name not in gathers:
            payload = receive_bytes(region.rows, region.ranks, port.row_bytes)
            gathers[port_name] = payload
            math_checks["replica agreement: " + port_name] = port.replica_agreement
            device_checks["group AllGather"] = link.gather
            task(("gather", port_name), [("op", producer)], link.transfer(payload))
        return ("gather", port_name)

    for op in region.ops:
        local = op.name in owned
        layout = "owned" if local else "replicated"
        if local:
            math_checks["row and side-input contract: " + op.name] = op.row_contract
        device_checks[layout + " kernel: " + op.name] = (
            op.owned_backend if local else op.full_backend
        )
        task(
            ("op", op.name),
            [read(x, layout) for x in op.inputs],
            op.owned if local else op.full,
        )
        for port in op.outputs:
            emitters[port.name] = (op.name, port)
    ends = [read(p, layout) for p, layout in region.liveouts.items()]
    costs = [t for _, t in timings.values()]

    def total(field):
        values = [getattr(v, field) for v in costs]
        return None if None in values else sum(values)

    received = sum(gathers.values())
    critical_floor = max(timings[k][0] for k in ends)
    # All materializations finish inside this region and use the same receiver.
    # Overlapping transfers still share its aggregate ingress capacity.
    ingress_floor = link.transfer(received).lower_ns
    return {
        "owned": sorted(owned),
        "math": meet(math_checks.values()),
        "hardware": meet(device_checks.values()),
        "unresolved": sorted(
            k
            for checks in (math_checks, device_checks)
            for k, v in checks.items()
            if v == "unknown"
        ),
        "violated": sorted(
            k
            for checks in (math_checks, device_checks)
            for k, v in checks.items()
            if v == "fail"
        ),
        "gathers": gathers,
        "receive_bytes_per_rank": received,
        "critical_lower_ns": critical_floor,
        "ingress_lower_ns": ingress_floor,
        "elapsed_lower_ns": max(critical_floor, ingress_floor),
        "serial_upper_ns": total("upper_ns"),
        "serial_estimate_ns": total("estimate_ns"),
    }


def search(region, link, *, max_plans=65536):
    movable = [op.name for op in region.ops if op.owned is not None]
    if (1 << len(movable)) > natural(max_plans, positive=True):
        raise ValueError(
            "region exceeds the exact enumeration budget; select a smaller closed boundary"
        )
    plans = [
        evaluate(region, link, {n for n, on in zip(movable, bits) if on})
        for bits in product((False, True), repeat=len(movable))
    ]
    caps = [
        p
        for p in plans
        if p["math"] == p["hardware"] == "pass" and p["serial_upper_ns"] is not None
    ]
    incumbent = min(caps, key=lambda p: p["serial_upper_ns"], default=None)
    for p in plans:
        if "fail" in (p["math"], p["hardware"]):
            p["performance"] = "ineligible"
        elif "unknown" in (p["math"], p["hardware"]):
            p["performance"] = "unverified"
        elif incumbent and p["elapsed_lower_ns"] > incumbent["serial_upper_ns"]:
            p["performance"] = "certified_slower"
        else:
            p["performance"] = "open"
    eligible = [p for p in plans if p["performance"] in ("open", "unverified")]
    unanswered = sorted({k for p in eligible for k in p["unresolved"]})
    questions = sorted(
        (
            {
                "condition": k,
                "plans_affected": sum(k in p["unresolved"] for p in eligible),
            }
            for k in unanswered
        ),
        key=lambda q: (-q["plans_affected"], q["condition"]),
    )
    ranked = sorted(
        (p for p in eligible if p["serial_estimate_ns"] is not None),
        key=lambda p: (p["serial_estimate_ns"], p["owned"]),
    )
    return {
        "plans": plans,
        "incumbent_upper_ns": incumbent["serial_upper_ns"] if incumbent else None,
        "incumbent_owned": incumbent["owned"] if incumbent else None,
        "ranked_by_serial_estimate": [p["owned"] for p in ranked],
        "open_questions": questions,
    }


def probe_value(weights, costs, signals, *, uses, experiment_cost):
    """Expected value of a finite signal in the same utility units as experiment_cost.

    Each row is a possible world with an integer probability weight, a cost for
    every eligible plan, and the signal observable in that world. Plans must
    meet the same output contract. Multiply per-use decision value by the number
    of future decisions sharing that world. Return exact integer numerators.
    """
    natural(uses)
    natural(experiment_cost)
    if (
        not costs
        or not costs[0]
        or len(weights) != len(costs)
        or len(signals) != len(costs)
    ):
        raise ValueError("missing scenarios, plans, weights or signals")
    parts = {}
    n = len(costs[0])
    totals = [0] * n
    for w, cs, s in zip(weights, costs, signals, strict=True):
        natural(w, positive=True)
        if len(cs) != n:
            raise ValueError("every world must score the same plans")
        group = parts.setdefault(s, [0] * n)
        for i, c in enumerate(cs):
            weighted = w * natural(c)
            group[i] += weighted
            totals[i] += weighted
    denominator = sum(weights)
    value = uses * (min(totals) - sum(min(group) for group in parts.values()))
    return {
        "denominator": denominator,
        "value_numerator": value,
        "net_numerator": value - experiment_cost * denominator,
    }


def from_spec(spec):
    r = spec["region"]
    ops = []
    for o in r["ops"]:
        timing = {k: Time(**o[k]) for k in ("full", "owned") if o.get(k) is not None}
        ops.append(
            Op(
                **{
                    k: v
                    for k, v in o.items()
                    if k not in ("inputs", "outputs", "full", "owned")
                },
                inputs=tuple(o["inputs"]),
                outputs=tuple(Port(**p) for p in o["outputs"]),
                **timing,
            )
        )
    return Region(**{k: v for k, v in r.items() if k != "ops"}, ops=tuple(ops)), Link(
        **spec["link"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    args = parser.parse_args()
    print(json.dumps(search(*from_spec(json.loads(args.spec.read_bytes()))), indent=2))
