"""Disassembly-to-Lean hardware witness reduction, reusable pruning certificates, and loop calibration.

Architectural boundary (strict separation of concerns):
- Static disassembly facts (registers, frame bytes, LDL/STL spills, static LDG/STG/vec128/BAR counts)
  are compressed into `DisasmWitness` records and checked against Lean 4 theorems in `HardwareWitness.lean`.
- Permanent pruning certificates (spill / fast-memory overflow / Pareto dominance) are cached by
  canonical stage+schedule signature and reused across search rounds and loop depths.
- Dynamic hardware timing measurements (microseconds) ONLY calibrate empirical cost-model weights
  used to rank legal candidates; they are NEVER asserted as Lean axioms.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from .evidence import sass_metrics


@dataclass(frozen=True)
class HwCap:
    name: str
    lean_const: str
    max_regs_per_thread: int
    reg_file_per_unit: int
    fast_mem_bytes: int
    vec_align_bytes: int


HW_CAPS = {
    "nvidia_sm89": HwCap(
        name="nvidia_sm89",
        lean_const="nvidiaSM89",
        max_regs_per_thread=255,
        reg_file_per_unit=65536,
        fast_mem_bytes=49152,
        vec_align_bytes=16,
    ),
    "ascend_910c": HwCap(
        name="ascend_910c",
        lean_const="ascend910C",
        max_regs_per_thread=256,
        reg_file_per_unit=65536,
        fast_mem_bytes=262144,
        vec_align_bytes=32,
    ),
    "tenstorrent_blackhole": HwCap(
        name="tenstorrent_blackhole",
        lean_const="tenstorrentBlackhole",
        max_regs_per_thread=64,
        reg_file_per_unit=4096,
        fast_mem_bytes=1572864,
        vec_align_bytes=32,
    ),
}


def get_hw_cap(target_name: str) -> HwCap:
    if target_name not in HW_CAPS:
        raise ValueError(f"unknown hardware cap {target_name!r}; expected one of {sorted(HW_CAPS)}")
    return HW_CAPS[target_name]


@dataclass(frozen=True)
class DisasmWitness:
    """Compressed static disassembly witness mirroring `HardwareWitness.DisasmWitness` in Lean 4."""
    regs_per_thread: int
    cta_threads: int
    fast_bytes: int
    frame_bytes: int
    spill_ops: int
    static_ldg: int
    static_stg: int
    static_vec128: int
    static_bar: int
    total_insns: int
    err_bound: int = 0

    @property
    def static_io(self) -> int:
        return self.static_ldg + self.static_stg

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DisasmWitness":
        return cls(
            regs_per_thread=int(data["regs_per_thread"]),
            cta_threads=int(data["cta_threads"]),
            fast_bytes=int(data["fast_bytes"]),
            frame_bytes=int(data["frame_bytes"]),
            spill_ops=int(data["spill_ops"]),
            static_ldg=int(data["static_ldg"]),
            static_stg=int(data["static_stg"]),
            static_vec128=int(data["static_vec128"]),
            static_bar=int(data["static_bar"]),
            total_insns=int(data["total_insns"]),
            err_bound=int(data.get("err_bound", 0)),
        )

    def to_lean_literal(self) -> str:
        return (
            f"{{ regsPerThread := {self.regs_per_thread}, "
            f"ctaThreads := {self.cta_threads}, "
            f"fastBytes := {self.fast_bytes}, "
            f"frameBytes := {self.frame_bytes}, "
            f"spillOps := {self.spill_ops}, "
            f"staticLdg := {self.static_ldg}, "
            f"staticStg := {self.static_stg}, "
            f"staticVec128 := {self.static_vec128}, "
            f"staticBar := {self.static_bar}, "
            f"totalInsns := {self.total_insns}, "
            f"errBound := {self.err_bound} }}"
        )


def witness_legal(hw: HwCap, w: DisasmWitness) -> bool:
    """Exact Python mirror of `HardwareWitness.witnessLegalBool`."""
    return (
        w.regs_per_thread <= hw.max_regs_per_thread
        and w.regs_per_thread * w.cta_threads <= hw.reg_file_per_unit
        and w.fast_bytes <= hw.fast_mem_bytes
        and w.frame_bytes == 0
        and w.spill_ops == 0
    )


def compose_seq(a: DisasmWitness, b: DisasmWitness) -> DisasmWitness:
    """Exact Python mirror of `HardwareWitness.composeSeq`."""
    return DisasmWitness(
        regs_per_thread=max(a.regs_per_thread, b.regs_per_thread),
        cta_threads=max(a.cta_threads, b.cta_threads),
        fast_bytes=max(a.fast_bytes, b.fast_bytes),
        frame_bytes=a.frame_bytes + b.frame_bytes,
        spill_ops=a.spill_ops + b.spill_ops,
        static_ldg=a.static_ldg + b.static_ldg,
        static_stg=a.static_stg + b.static_stg,
        static_vec128=a.static_vec128 + b.static_vec128,
        static_bar=a.static_bar + b.static_bar,
        total_insns=a.total_insns + b.total_insns,
        err_bound=a.err_bound + b.err_bound,
    )


def loop_repeat(depth: int, body: DisasmWitness) -> DisasmWitness:
    """Exact Python mirror of `HardwareWitness.loopRepeat`."""
    if depth < 0:
        raise ValueError("loop depth must be nonnegative")
    acc = DisasmWitness(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    for _ in range(depth):
        acc = compose_seq(acc, body)
    return acc


def dominates(a: DisasmWitness, b: DisasmWitness) -> bool:
    """Exact Python mirror of `HardwareWitness.Dominates`."""
    return (
        a.regs_per_thread <= b.regs_per_thread
        and a.cta_threads <= b.cta_threads
        and a.fast_bytes <= b.fast_bytes
        and a.frame_bytes <= b.frame_bytes
        and a.spill_ops <= b.spill_ops
        and a.static_io <= b.static_io
        and a.static_bar <= b.static_bar
        and a.total_insns <= b.total_insns
        and a.err_bound <= b.err_bound
    )


def strictly_dominates(a: DisasmWitness, b: DisasmWitness) -> bool:
    # Dominance compares total static I/O, not the LDG/STG split or the
    # vectorization count. Distinct records can tie on every objective.
    return dominates(a, b) and not dominates(b, a)


def compress_sass_to_witnesses(
    sass_text: str,
    cta_threads: int,
    fast_bytes_by_stage: dict | None = None,
    err_bound_by_stage: dict | None = None,
) -> dict:
    """Compress raw `nvdisasm` SASS text into compact per-stage `DisasmWitness` records."""
    parsed = sass_metrics(sass_text)
    fast_map = fast_bytes_by_stage or {}
    err_map = err_bound_by_stage or {}
    out = {}
    for stage_name, info in sorted(parsed.items()):
        regs = info["registers"]
        if regs is None or regs<=0 or info["total_instructions"]<=0:
            raise ValueError(f"missing resource evidence for {stage_name}")
        out[stage_name] = DisasmWitness(
            regs_per_thread=int(regs),
            cta_threads=int(cta_threads),
            fast_bytes=int(fast_map.get(stage_name, 0)),
            frame_bytes=int(info["frame_size_bytes"]),
            spill_ops=int(info["static_local_spill_ops"]),
            static_ldg=int(info["static_ldg_total"]),
            static_stg=int(info["static_stg_total"]),
            static_vec128=int(info["static_ldg_128"]) + int(info["static_stg_128"]),
            static_bar=int(info["static_bar"]),
            total_insns=int(info["total_instructions"]),
            err_bound=int(err_map.get(stage_name, 0)),
        )
    return out


def diagnose_prune_certificate(hw: HwCap, w: DisasmWitness) -> dict | None:
    """Return a permanent Lean-backed pruning certificate if `w` violates hard hardware invariants."""
    if w.spill_ops > 0:
        return {
            "pruned": True,
            "kind": "register_spill",
            "lean_theorem": "HardwareWitness.spill_prunes_all_seq_extensions",
            "detail": f"static LDL/STL spill_ops={w.spill_ops} > 0",
        }
    if w.fast_bytes > hw.fast_mem_bytes:
        return {
            "pruned": True,
            "kind": "fast_mem_overflow",
            "lean_theorem": "HardwareWitness.fastMem_overflow_prunes_seq",
            "detail": f"fast_bytes={w.fast_bytes} > {hw.name}.fast_mem_bytes={hw.fast_mem_bytes}",
        }
    if w.frame_bytes > 0:
        return {
            "pruned": True,
            "kind": "frame_spill",
            "lean_theorem": "HardwareWitness.witnessLegalBool_iff",
            "detail": f"frame_bytes={w.frame_bytes} > 0",
        }
    if w.regs_per_thread > hw.max_regs_per_thread:
        return {
            "pruned": True,
            "kind": "reg_per_thread_overflow",
            "lean_theorem": "HardwareWitness.witnessLegalBool_iff",
            "detail": f"regs_per_thread={w.regs_per_thread} > {hw.max_regs_per_thread}",
        }
    if w.regs_per_thread * w.cta_threads > hw.reg_file_per_unit:
        return {
            "pruned": True,
            "kind": "reg_file_overflow",
            "lean_theorem": "HardwareWitness.witnessLegalBool_iff",
            "detail": f"regs*cta={w.regs_per_thread * w.cta_threads} > {hw.reg_file_per_unit}",
        }
    return None


def find_pareto_prune_certificates(witnesses_by_id: dict) -> dict:
    """Find all candidates strictly Pareto-dominated by another candidate in the same equivalence group."""
    certs = {}
    items = sorted(witnesses_by_id.items())
    for cid, w in items:
        for other_id, other_w in items:
            if other_id == cid:
                continue
            if strictly_dominates(other_w, w):
                certs[cid] = {
                    "pruned": True,
                    "kind": "pareto_dominated",
                    "lean_theorem": "HardwareWitness.dominates_composeSeq_right",
                    "dominator": other_id,
                    "detail": (
                        f"dominated by {other_id}: regs {other_w.regs_per_thread}<={w.regs_per_thread}, "
                        f"static_io {other_w.static_io}<={w.static_io}, "
                        f"insns {other_w.total_insns}<={w.total_insns}, "
                        f"bar {other_w.static_bar}<={w.static_bar}"
                    ),
                }
                break
    return certs


def canonical_key(target: str, stage: str, schedule_tag: str, cta_threads: int, dtype_bits: int = 32) -> str:
    return f"{target}|{stage}|{schedule_tag}|cta{cta_threads}|b{dtype_bits}"


class WitnessFeedbackStore:
    """Persistent compressed hardware-witness store, reusable pruning cache, and loop calibrator."""

    def __init__(self, target_name: str = "nvidia_sm89", *, recipe=None, sizes=None, schedules=()):
        self.scope = self._scope(recipe, sizes) if recipe is not None else None
        # Stage rejection requires a declared finite schedule domain.
        self.schedules = tuple((tag, int(cta)) for tag, cta in schedules)
        self.target_name = target_name
        self.hw = get_hw_cap(target_name)
        self.witnesses: dict[str, dict] = {}
        self.prune_certificates: dict[str, dict] = {}
        self.calibration = {
            "rounds": 0,
            "samples_seen": 0,
            # Empirical penalty weights (in equivalent logical I/O elements per static instruction unit).
            # Updated ONLY from empirical hardware feedback; never asserted as Lean axioms.
            "reg_pressure_weight": 0.0,
            "barrier_weight": 0.0,
            "scalar_io_penalty": 0.0,
            "insn_weight": 0.0,
        }
        self.stats = {
            "raw_disasm_bytes_ingested": 0,
            "compressed_witness_bytes": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "pruned_hard": 0,
            "pruned_pareto": 0,
        }

    @staticmethod
    def _scope(recipe, sizes):
        from formula import derive

        dims = derive(recipe, sizes)["axis_sizes"]
        # Axis and equation order affect layout and stage IDs.
        payload = {**recipe, "axes": list(dims.items()), "inputs": list(recipe["inputs"].items())}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def matches(self, recipe, sizes, target_name):
        return (self.target_name == target_name and self.scope is not None
                and self.scope == self._scope(recipe, sizes))

    def rejects_stage(self, stage_name, dtype_bits=32):
        if not self.schedules:
            return False
        keys = (canonical_key(self.target_name, stage_name, tag, cta, dtype_bits)
                for tag, cta in self.schedules)
        return all(key in self.witnesses and not self.witnesses[key]["legal"] for key in keys)

    def _invalidate(self, key):
        for other, cert in list(self.prune_certificates.items()):
            if other == key or cert.get("dominator") == key:
                del self.prune_certificates[other]
                stat = "pruned_pareto" if cert["kind"] == "pareto_dominated" else "pruned_hard"
                self.stats[stat] = max(0, self.stats[stat] - 1)

    def ingest_sass_file(
        self,
        sass_path: Path,
        schedule_tag: str,
        cta_threads: int,
        dtype_bits: int = 32,
        fast_bytes_by_stage: dict | None = None,
    ) -> dict:
        """Compress a `.sass.txt` file into cached witnesses and permanent hard pruning certificates."""
        text = Path(sass_path).read_text(encoding="utf-8", errors="replace")
        raw_bytes = len(text.encode("utf-8"))
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        self.stats["raw_disasm_bytes_ingested"] += raw_bytes

        extracted = compress_sass_to_witnesses(
            text,
            cta_threads=cta_threads,
            fast_bytes_by_stage=fast_bytes_by_stage,
        )
        added = {}
        for stage_name, w in extracted.items():
            key = canonical_key(self.target_name, stage_name, schedule_tag, cta_threads, dtype_bits)
            legal = witness_legal(self.hw, w)
            record = {
                "key": key,
                "target": self.target_name,
                "stage": stage_name,
                "schedule_tag": schedule_tag,
                "dtype_bits": dtype_bits,
                "source_sha256_16": sha,
                "source_file": str(sass_path.name),
                "legal": legal,
                "witness": w.to_dict(),
            }
            self._invalidate(key)
            self.witnesses[key] = record
            added[key] = record

            cert = diagnose_prune_certificate(self.hw, w)
            if cert is not None:
                cert["key"] = key
                cert["source_sha256_16"] = sha
                self.prune_certificates[key] = cert
                self.stats["pruned_hard"] += 1

        self._refresh_compressed_size()
        return added

    def ingest_witness(
        self,
        stage_name: str,
        schedule_tag: str,
        witness: DisasmWitness,
        dtype_bits: int = 32,
        source_label: str = "synthetic",
    ) -> dict:
        """Register an already-extracted static witness (e.g., Ascend BiShengIR or Tenstorrent CB)."""
        key = canonical_key(self.target_name, stage_name, schedule_tag, witness.cta_threads, dtype_bits)
        legal = witness_legal(self.hw, witness)
        record = {
            "key": key,
            "target": self.target_name,
            "stage": stage_name,
            "schedule_tag": schedule_tag,
            "dtype_bits": dtype_bits,
            "source_sha256_16": hashlib.sha256(json.dumps(witness.to_dict(), sort_keys=True).encode()).hexdigest()[:16],
            "source_file": source_label,
            "legal": legal,
            "witness": witness.to_dict(),
        }
        self._invalidate(key)
        self.witnesses[key] = record
        cert = diagnose_prune_certificate(self.hw, witness)
        if cert is not None:
            cert["key"] = key
            self.prune_certificates[key] = cert
            self.stats["pruned_hard"] += 1
        self._refresh_compressed_size()
        return record

    def compute_stage_pareto_pruning(self) -> dict:
        """Group cached witnesses by `(target, stage, dtype_bits)` and emit reusable Pareto certificates."""
        groups: dict[tuple, dict[str, DisasmWitness]] = {}
        for key, rec in self.witnesses.items():
            if not rec["legal"]:
                continue
            gkey = (rec["target"], rec["stage"], rec["dtype_bits"])
            groups.setdefault(gkey, {})[key] = DisasmWitness.from_dict(rec["witness"])

        new_certs = {}
        for _, members in sorted(groups.items()):
            certs = find_pareto_prune_certificates(members)
            for key, cert in certs.items():
                cert["key"] = key
                self.prune_certificates[key] = cert
                new_certs[key] = cert
        self.stats["pruned_pareto"] = sum(
            1 for c in self.prune_certificates.values() if c["kind"] == "pareto_dominated"
        )
        self._refresh_compressed_size()
        return new_certs

    def lookup(self, stage_name: str, schedule_tag: str, cta_threads: int, dtype_bits: int = 32):
        key = canonical_key(self.target_name, stage_name, schedule_tag, cta_threads, dtype_bits)
        rec = self.witnesses.get(key)
        if rec is not None:
            self.stats["cache_hits"] += 1
        else:
            self.stats["cache_misses"] += 1
        return rec, self.prune_certificates.get(key)

    def best_legal_witness_for_stage(self, stage_name: str, dtype_bits: int = 32):
        """Return the unpruned legal witness with minimal `(static_io, total_insns, regs)` for a stage."""
        best = None
        for key, rec in self.witnesses.items():
            if rec["target"] != self.target_name or rec["stage"] != stage_name or rec["dtype_bits"] != dtype_bits:
                continue
            if not rec["legal"] or key in self.prune_certificates:
                continue
            w = DisasmWitness.from_dict(rec["witness"])
            rank = (w.static_io, w.total_insns, w.regs_per_thread, w.static_bar, key)
            if best is None or rank < best[0]:
                best = (rank, key, w)
        return None if best is None else (best[1], best[2])

    def is_stage_all_pruned(self, stage_name: str, dtype_bits: int = 32) -> bool:
        """True if we have cached witnesses for `stage_name` and ALL of them failed hard legality."""
        seen = [
            rec for rec in self.witnesses.values()
            if rec["target"] == self.target_name and rec["stage"] == stage_name and rec["dtype_bits"] == dtype_bits
        ]
        return bool(seen) and all(not rec["legal"] for rec in seen)

    def calibrate_loop_round(self, observations: list[dict], learning_rate: float = 0.25) -> dict:
        """Update empirical stage-penalty weights from one loop round of `(witness, measured_us)` pairs.

        Each observation has:
          - `witness`: DisasmWitness (or dict)
          - `measured_us`: float > 0
          - `logical_io_elements`: int > 0
        This produces a loop-level calibrated cost feedback for Bellman-DP ranking while keeping
        Lean legality/pruning invariants untouched.
        """
        if not observations:
            return dict(self.calibration)

        # Compute empirical slowdown residual per normalized logical I/O element vs best observation.
        normalized = []
        for obs in observations:
            w = obs["witness"] if isinstance(obs["witness"], DisasmWitness) else DisasmWitness.from_dict(obs["witness"])
            us = float(obs["measured_us"])
            io_elems = max(1, int(obs["logical_io_elements"]))
            normalized.append((w, us / io_elems, us, io_elems))

        best_us_per_elem = min(item[1] for item in normalized)
        reg_grad = 0.0
        bar_grad = 0.0
        scalar_grad = 0.0
        insn_grad = 0.0
        n = len(normalized)

        for w, us_per_elem, _, io_elems in normalized:
            excess_ratio = max(0.0, (us_per_elem / max(1e-12, best_us_per_elem)) - 1.0)
            if excess_ratio <= 0.0:
                continue
            reg_pressure = max(0.0, (w.regs_per_thread - 32) / 32.0)
            scalar_io = max(0, w.static_io - w.static_vec128)
            scale = excess_ratio * io_elems * 0.05
            reg_grad += scale * reg_pressure / max(1.0, w.regs_per_thread)
            bar_grad += scale * w.static_bar / max(1.0, w.total_insns)
            scalar_grad += scale * scalar_io / max(1.0, w.static_io)
            insn_grad += scale * (w.total_insns / 100.0) / max(1.0, w.total_insns)

        lr = float(learning_rate)
        self.calibration["rounds"] += 1
        self.calibration["samples_seen"] += n
        self.calibration["reg_pressure_weight"] = round(
            (1.0 - lr) * self.calibration["reg_pressure_weight"] + lr * (reg_grad / n), 4
        )
        self.calibration["barrier_weight"] = round(
            (1.0 - lr) * self.calibration["barrier_weight"] + lr * (bar_grad / n), 4
        )
        self.calibration["scalar_io_penalty"] = round(
            (1.0 - lr) * self.calibration["scalar_io_penalty"] + lr * (scalar_grad / n), 4
        )
        self.calibration["insn_weight"] = round(
            (1.0 - lr) * self.calibration["insn_weight"] + lr * (insn_grad / n), 4
        )
        self._refresh_compressed_size()
        return dict(self.calibration)

    def stage_feedback_penalty(self, stage_name: str, dtype_bits: int = 32) -> int:
        """Return integer logical-I/O-equivalent penalty from the best cached legal witness."""
        hit = self.best_legal_witness_for_stage(stage_name, dtype_bits=dtype_bits)
        if hit is None:
            return 0
        _, w = hit
        scalar_io = max(0, w.static_io - w.static_vec128)
        reg_excess = max(0, w.regs_per_thread - 32)
        penalty = (
            self.calibration["reg_pressure_weight"] * reg_excess
            + self.calibration["barrier_weight"] * w.static_bar
            + self.calibration["scalar_io_penalty"] * scalar_io
            + self.calibration["insn_weight"] * w.total_insns
        )
        return max(0, int(round(penalty)))

    def compression_ratio(self) -> float:
        comp = max(1, self.stats["compressed_witness_bytes"])
        return round(self.stats["raw_disasm_bytes_ingested"] / comp, 2) if self.stats["raw_disasm_bytes_ingested"] else 0.0

    def _refresh_compressed_size(self):
        payload = json.dumps(
            {
                "target": self.target_name,
                "witnesses": self.witnesses,
                "prune_certificates": self.prune_certificates,
                "calibration": self.calibration,
            },
            separators=(",", ":"),
            sort_keys=True,
        )
        self.stats["compressed_witness_bytes"] = len(payload.encode("utf-8"))

    def to_dict(self) -> dict:
        self._refresh_compressed_size()
        return {
            "target": self.target_name,
            "scope_sha256": self.scope,
            "schedules": self.schedules,
            "hw_cap": asdict(self.hw),
            "calibration": dict(self.calibration),
            "stats": {**self.stats, "compression_ratio": self.compression_ratio()},
            "witnesses": self.witnesses,
            "prune_certificates": self.prune_certificates,
        }

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "WitnessFeedbackStore":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls(target_name=data["target"], schedules=data.get("schedules", ()))
        store.scope = data.get("scope_sha256")  # Unscoped legacy data is inspection-only.
        store.witnesses = data.get("witnesses", {})
        cached = data.get("prune_certificates", {})
        store.prune_certificates = {k:v for k,v in cached.items() if v["kind"]!="pareto_dominated"}
        if len(cached)!=len(store.prune_certificates):
            # Rebuild old cost comparisons. Legacy caches could prune both
            # representatives of a tie merely because their records differed.
            store.compute_stage_pareto_pruning()
        store.calibration.update(data.get("calibration", {}))
        for k in store.stats:
            if k in data.get("stats", {}):
                store.stats[k] = data["stats"][k]
        store._refresh_compressed_size()
        return store

    def emit_lean_certificates(self, out_path: Path, namespace: str = "MeasuredWitnessCerts", loop_depths=(2, 4, 8)) -> Path:
        """Emit a standalone Lean 4 certificate module verifying real cached witnesses & pruning proofs."""
        lines = [
            "/- Auto-generated Lean 4 certificate module from compressed static disassembly witnesses.",
            "   Every theorem below is machine-checked against `HardwareWitness.lean` with zero `sorry`. -/",
            "import HardwareWitness",
            "",
            f"namespace {namespace}",
            "open HardwareWitness",
            "",
        ]
        ident_map = {}
        for idx, (key, rec) in enumerate(sorted(self.witnesses.items())):
            ident = f"w_{idx}"
            ident_map[key] = ident
            w = DisasmWitness.from_dict(rec["witness"])
            lines.append(f"-- {key} (src={rec['source_file']}, sha={rec['source_sha256_16']})")
            lines.append(f"def {ident} : DisasmWitness := {w.to_lean_literal()}")
            if rec["legal"]:
                lines.append(
                    f"theorem {ident}_legal : WitnessLegal {self.hw.lean_const} {ident} := "
                    f"(witnessLegalBool_iff {self.hw.lean_const} {ident}).mp (by decide)"
                )
            else:
                lines.append(
                    f"theorem {ident}_illegal : ¬ WitnessLegal {self.hw.lean_const} {ident} := by "
                    f"intro h; have hb := (witnessLegalBool_iff {self.hw.lean_const} {ident}).mpr h; "
                    f"revert hb; decide"
                )
            lines.append("")

        # Emit Pareto dominance certificates backed by `dominates_composeSeq_right`.
        dom_idx = 0
        for key, cert in sorted(self.prune_certificates.items()):
            if cert["kind"] == "pareto_dominated" and key in ident_map and cert["dominator"] in ident_map:
                a_id = ident_map[cert["dominator"]]
                b_id = ident_map[key]
                lines.append(f"-- Reusable Pareto prune: {cert['dominator']} dominates {key}")
                lines.append(
                    f"theorem pareto_prune_{dom_idx} : Dominates {a_id} {b_id} := by "
                    f"unfold Dominates staticIO {a_id} {b_id}; decide"
                )
                lines.append(
                    f"theorem pareto_prune_{dom_idx}_seq (suf : DisasmWitness) : "
                    f"Dominates (composeSeq {a_id} suf) (composeSeq {b_id} suf) := "
                    f"dominates_composeSeq_right suf pareto_prune_{dom_idx}"
                )
                lines.append("")
                dom_idx += 1

        # Emit loop-depth reusability theorems for the first verified unpruned legal witness.
        best_legal_ident = None
        for key, rec in sorted(self.witnesses.items()):
            if rec["legal"] and key not in self.prune_certificates:
                best_legal_ident = ident_map[key]
                break
        if best_legal_ident is not None:
            for depth in loop_depths:
                lines.append(
                    f"theorem {best_legal_ident}_loop{depth}_legal : "
                    f"WitnessLegal {self.hw.lean_const} (loopRepeat {depth} {best_legal_ident}) := "
                    f"loopRepeat_legal {self.hw.lean_const} {best_legal_ident} {depth} {best_legal_ident}_legal"
                )
            lines.append("")

        lines.append(f"end {namespace}")
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path
