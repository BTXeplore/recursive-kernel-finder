"""The 4 standard RKF Cerebellum primitives (JSON-in / JSON-out, fail-closed).

  1. check_contract  - SSA live-value / residual-consumer, precision, and hardware-cliff gate
  2. calibrate_hw    - anti-fake-topology & live silicon probe reconciliation
  3. search_regime   - Graph-native multi-seed piecewise dispatch table builder
  4. audit_e2e       - self-noise-calibrated, speculative-deconfounded E2E auditor
"""
from __future__ import annotations

import math
from statistics import mean, median
from typing import Any, Dict, List, Optional

import cut_contract
import plan_selection
from instruction_lab.witness_feedback import DisasmWitness, get_hw_cap, witness_legal

from .catalog import catalog
from .witness_db import DEFAULT_WITNESS_DB_PATH, load_witnesses, query_witnesses


MCP_TOOL_MANIFEST: Dict[str, Any] = catalog({
    "server_name": "rkf-cerebellum",
    "version": "1.0.0",
    "description": (
        "Hardware-grounded Cerebellum for AI kernel fusion: contract checking, "
        "silicon calibration, graph-native multi-seed regime search, and E2E auditing."
    ),
    "tools": [
        {
            "name": "rkf_check_contract",
            "description": (
                "Fail-closed pre-flight verifier for residual consumers (SSA liveness), "
                "closed seams (e.g. Engram / row-shard), precision gates (bit-exact vs atol), "
                "static disassembly legality, and cross-chip Hardware Witness cliffs."
            ),
            "inputSchema": {
                "type": "object",
                "required": ["target"],
                "properties": {
                    "target": {"type": "string"},
                    "ssa_graph": {
                        "type": "object",
                        "properties": {
                            "steps": {"type": "array"},
                            "inputs": {"type": "array"},
                            "outputs": {"type": "array"},
                            "stages": {"type": "array"},
                        },
                    },
                    "closed_seams": {"type": "array", "items": {"type": "string"}},
                    "fused_seams": {"type": "array", "items": {"type": "string"}},
                    "precision": {
                        "type": "object",
                        "properties": {
                            "mode": {"type": "string", "enum": ["bit_exact", "atol_rtol"]},
                            "atol": {"type": "number"},
                            "observed_upd_max_abs": {"type": "number"},
                            "observed_out_max_abs": {"type": "number"},
                        },
                    },
                    "fast_mem_bytes": {"type": "integer"},
                    "batch_m": {"type": "integer"},
                    "op_tags": {"type": "array", "items": {"type": "string"}},
                    "disasm_witness": {"type": "object"},
                },
            },
        },
        {
            "name": "rkf_calibrate_hw",
            "description": (
                "Reconciles static target specs against live silicon/simulator probe facts "
                "(grid geometry, empty columns, fast memory, HBM BW, compute TFLOPS). "
                "Blocks execution if paper geometry contradicts real hardware topology."
            ),
            "inputSchema": {
                "type": "object",
                "required": ["target", "observed_probe"],
                "properties": {
                    "target": {"type": "string"},
                    "observed_probe": {"type": "object"},
                    "declared_spec": {"type": "object"},
                },
            },
        },
        {
            "name": "rkf_search_regime",
            "description": (
                "Runs plan_selection.select() across batch sizes M with independent screening "
                "and confirmation seeds, enforces Graph-replay hygiene for small decode M, and "
                "coalesces confirmed winners into a deterministic piecewise dispatch table."
            ),
            "inputSchema": {
                "type": "object",
                "required": ["records_by_m"],
                "properties": {
                    "records_by_m": {"type": "object"},
                    "execution_mode": {"type": "string", "enum": ["graph", "eager", "mixed"]},
                    "decode_graph_threshold_m": {"type": "integer", "default": 64},
                },
            },
        },
        {
            "name": "rkf_audit_e2e",
            "description": (
                "Strict multi-round full-model A/B auditor: enforces explicit baseline labeling, "
                "formal jit_delta==0, A1-vs-A2 self-noise logits envelope, speculative accept_len "
                "de-confounding (norm_step_ms & step_rate), and HBM ceiling checks."
            ),
            "inputSchema": {
                "type": "object",
                "required": ["baseline_label", "arm_a", "arm_b"],
                "properties": {
                    "baseline_label": {"type": "string"},
                    "arm_a": {"type": "object"},
                    "arm_b": {"type": "object"},
                    "self_noise_baseline": {"type": "object"},
                    "hbm_cap_mib": {"type": "integer", "default": 65536},
                },
            },
        },
    ],
})


def check_contract(
    spec: Dict[str, Any],
    *,
    db_path=DEFAULT_WITNESS_DB_PATH,
) -> Dict[str, Any]:
    """Primitive 1: Fail-closed SSA, seam, precision, and hardware-cliff contract check."""
    violations: List[str] = []
    warnings: List[str] = []

    raw_target = spec.get("target")
    target = raw_target.strip().lower() if isinstance(raw_target,str) else ""
    if not target:
        violations.append("missing required field 'target'")

    elif target not in load_witnesses(db_path).get("targets",{}):
        violations.append("unregistered hardware target")
    for key,minimum in (("fast_mem_bytes",0),("batch_m",1)):
        if key in spec and (type(spec[key]) is not int or spec[key]<minimum):
            violations.append(f"invalid {key}")
            spec = {k:v for k,v in spec.items() if k!=key}

    # 1. SSA live-value & residual-consumer verification (delegates to cut_contract)
    ssa = spec.get("ssa_graph")
    if ssa is not None:
        try:
            cut_contract.verify_interfaces(
                ssa["steps"], ssa["inputs"], ssa["outputs"], ssa["stages"]
            )
        except Exception as exc:
            violations.append(f"ssa_contract_violation: {exc}")

    # 2. Closed-seam guard (e.g., Engram layers, last layer, unsupported row-shard seam)
    closed = set(spec.get("closed_seams") or ())
    fused = set(spec.get("fused_seams") or ())
    illegal_seams = sorted(closed & fused)
    if illegal_seams:
        violations.append(
            f"fused_closed_seam_violation: attempted to fuse closed seam(s) {illegal_seams}"
        )

    # 3. Numerical precision & residual-preservation gate
    prec = spec.get("precision")
    if prec is not None:
        mode = prec.get("mode", "atol_rtol")
        upd_err = prec.get("observed_upd_max_abs")
        out_err = prec.get("observed_out_max_abs")
        atol = prec.get("atol", 2e-5)
        def valid_error(value):
            return type(value) in (int,float) and math.isfinite(value) and value>=0

        if mode not in ("bit_exact","atol_rtol") or not valid_error(atol):
            violations.append("invalid precision mode or tolerance")
        else:
            limit = 0 if mode=="bit_exact" else atol
            for name,value in (("residual",upd_err),("output",out_err)):
                if not valid_error(value) or value>limit:
                    violations.append(f"{name} precision missing or outside tolerance")

    # 4. Static disassembly witness legality (delegates to witness_feedback)
    dw_raw = spec.get("disasm_witness")
    if dw_raw is not None:
        cap_name = spec.get("hw_cap_name") or target
        try:
            if cap_name!=target:
                raise ValueError("witness target differs from contract")
            hw_cap = get_hw_cap(cap_name)
            if (not isinstance(dw_raw,dict) or set(dw_raw)-DisasmWitness.__annotations__.keys()
                    or any(type(n) is not int or n<0 for n in dw_raw.values())):
                raise ValueError("expected nonnegative integer witness fields")
            dw = DisasmWitness.from_dict(dw_raw)
            if (not dw.cta_threads or not dw.regs_per_thread or not dw.total_insns
                    or (target=="nvidia_sm89" and dw.cta_threads>1024)
                    or ("fast_mem_bytes" in spec and spec["fast_mem_bytes"]!=dw.fast_bytes)):
                raise ValueError("incomplete or inconsistent launch metadata")
            if not witness_legal(hw_cap, dw):
                violations.append(
                    f"disasm_witness_illegal on {cap_name}: "
                    f"regs={dw.regs_per_thread}/{hw_cap.max_regs_per_thread}, "
                    f"fast_bytes={dw.fast_bytes}/{hw_cap.fast_mem_bytes}, "
                    f"spills={dw.spill_ops}, frame_bytes={dw.frame_bytes}"
                )
        except (ValueError, KeyError, TypeError) as exc:
            violations.append(f"disasm_witness_invalid: {exc}")

    # 5. Cross-chip Hardware Witness DB pre-flight check
    w_res = query_witnesses(
        target,
        fast_mem_bytes=spec.get("fast_mem_bytes"),
        op_tags=spec.get("op_tags"),
        batch_m=spec.get("batch_m"),
        db_path=db_path,
    )
    for blk in w_res["hard_blocks"]:
        violations.append(f"hardware_witness_hard_cliff [{blk['id']}]: {blk['summary']}")
    for w in w_res["witnesses"]:
        if not w["triggered"] and w["severity"] in {"warning", "hard_cliff"}:
            warnings.append(f"witness_advisory [{w['id']}]: {w['summary']}")

    return {
        "passed": len(violations) == 0,
        "unchecked": [k for k in ("ssa_graph","precision","disasm_witness") if spec.get(k) is None],
        "can_dispatch": False,
        "verdict": "CONTRACT_PASS" if not violations else "CONTRACT_REJECTED_FAIL_CLOSED",
        "target": target,
        "violations": violations,
        "warnings": warnings,
        "witness_hits": w_res["witnesses"],
    }


def calibrate_hw(
    target: str,
    observed_probe: Dict[str, Any],
    *,
    declared_spec: Optional[Dict[str, Any]] = None,
    db_path=DEFAULT_WITNESS_DB_PATH,
) -> Dict[str, Any]:
    """Primitive 2: Anti-fake-topology & live silicon probe reconciliation.

    Compares `declared_spec` (or Witness DB reference spec) against `observed_probe`.
    Any mismatch in discrete topology (grid_cols, grid_rows, empty_cols, functional_cores,
    has_l2) or fast-memory capacity triggers `DRIFT_BLOCKED` so offline planners never
    emit certificates on nonexistent hardware geometry.
    """
    db = load_witnesses(db_path)
    target_key = target.lower().strip()
    ref_spec = declared_spec if declared_spec is not None else db.get("targets", {}).get(target_key, {})

    mismatches: List[Dict[str, Any]] = []
    notes: List[str] = []

    exact_keys = (
        "grid_cols",
        "grid_rows",
        "empty_cols",
        "functional_cores",
        "has_l2",
        "fast_mem_bytes",
        "aiv_cores_per_die",
    )
    compared = [k for k in exact_keys if k in observed_probe and k in ref_spec]
    if not compared:
        mismatches.append({"field":"topology","severity":"blocking","reason":"no comparable observations"})
    for key in compared:
        if (observed_probe[key] != ref_spec[key] or type(observed_probe[key]) is not type(ref_spec[key])
                or observed_probe[key] is None):
            mismatches.append({
                "field": key,
                "declared": ref_spec[key],
                "observed": observed_probe[key],
                "severity": "blocking",
            })

    # Continuous bandwidth/compute drift advisory (>20% deviation from declared spec)
    for key in ("hbm_bw_gbs", "cube_tflops"):
        if key in observed_probe and key in ref_spec and ref_spec[key]:
            decl_v = float(ref_spec[key])
            obs_v = float(observed_probe[key])
            rel_diff = abs(obs_v - decl_v) / decl_v
            if rel_diff > 0.20:
                notes.append(
                    f"{key} drifted {rel_diff * 100:.1f}% (declared={decl_v}, observed={obs_v}); "
                    "re-calibrate roofline weights before ranking candidates"
                )

    calibrated = dict(ref_spec)
    calibrated.update(observed_probe)

    return {
        "target": target_key,
        "status": "CALIBRATED_OK" if not mismatches else "DRIFT_BLOCKED",
        "topology_valid": len(mismatches) == 0,
        "mismatches": mismatches,
        "notes": notes,
        "calibrated_spec": calibrated,
        "compared": compared,
        "unobserved": [k for k in exact_keys if k in ref_spec and k not in observed_probe],
    }


def search_regime(
    records_by_m: Dict[Any, Dict[str, Any]],
    *,
    execution_mode: str = "graph",
    decode_graph_threshold_m: int = 64,
) -> Dict[str, Any]:
    """Primitive 3: Multi-seed piecewise dispatch table builder using `plan_selection.select`.

    Enforces:
      - Separate screening and confirmation seeds (via `plan_selection.select`).
      - Execution-mode hygiene: flags decode shapes (M <= decode_graph_threshold_m) that
        were only measured in `eager` mode (because host launch overhead masks real
        `NPUGraph`/`CUDAGraph` phase flips, e.g. 910C M=24/64).
    """
    if not records_by_m:
        raise ValueError("records_by_m must be non-empty")

    if any(type(k) not in (str,int) or not str(k).isdecimal() or str(k)!=str(int(k))
           or int(k)<=0 for k in records_by_m):
        raise ValueError("expected canonical positive M keys")
    sorted_ms = sorted(int(k) for k in records_by_m)
    if len(set(sorted_ms))!=len(sorted_ms):
        raise ValueError("duplicate M")
    per_m: List[Dict[str, Any]] = []
    warnings: List[str] = []

    for m in sorted_ms:
        rec = records_by_m.get(m, records_by_m.get(str(m)))
        rec_mode = str(rec.get("execution_mode", execution_mode)).lower()
        if rec_mode not in ("graph","eager","mixed") or rec.get("shape",{}).get("row",m)!=m:
            raise ValueError("inconsistent execution mode or M")
        if m <= decode_graph_threshold_m and rec_mode == "eager":
            warnings.append(
                f"M={m} measured in eager mode (<= decode_graph_threshold_m={decode_graph_threshold_m}); "
                "host dispatch overhead can mask NPUGraph/CUDAGraph crossover — re-verify inside graph capture"
            )
        sel = plan_selection.select(rec)
        if (m<=decode_graph_threshold_m and rec_mode!="graph" and execution_mode=="graph"
                and sel["status"]=="confirmed_against_baseline"):
            sel = dict(sel,selected=sel["baseline"],status="awaiting_graph_confirmation")
        conf_gains = [c["median_gain_pct"] for c in sel["confirmation"]]
        min_faster = min((c["faster_fraction"] for c in sel["confirmation"]), default=0.0)
        per_m.append({
            "M": m,
            "execution_mode": rec_mode,
            "status": sel["status"],
            "baseline": sel["baseline"],
            "nominated": sel["nominated"],
            "selected": sel["selected"],
            "confirmed": sel["status"] == "confirmed_against_baseline",
            "min_confirm_gain_pct": round(min(conf_gains), 2) if conf_gains else 0.0,
            "min_confirm_faster_fraction": round(min_faster, 4),
            "confirmation": sel["confirmation"],
        })

    # Only dispatch on the explicit list of measured M values, never on gaps.
    dispatch_table: List[Dict[str, Any]] = []
    for row in per_m:
        if (dispatch_table and dispatch_table[-1]["selected"] == row["selected"]
                and dispatch_table[-1]["execution_mode"] == row["execution_mode"]):
            seg = dispatch_table[-1]
            seg["m_max"] = row["M"]
            seg["ms"].append(row["M"])
            seg["all_confirmed"] = seg["all_confirmed"] and row["confirmed"]
        else:
            dispatch_table.append({
                "m_min": row["M"],
                "m_max": row["M"],
                "ms": [row["M"]],
                "selected": row["selected"],
                "execution_mode": row["execution_mode"],
                "all_confirmed": row["confirmed"],
            })

    confirmed_wins = sum(1 for r in per_m if r["confirmed"])
    return {
        "total_shapes": len(per_m),
        "confirmed_wins": confirmed_wins,
        "warnings": warnings,
        "match_on": "explicit_ms_only",
        "dispatch_table": dispatch_table,
        "per_m": per_m,
    }


def _pct_gain(a: float, b: float, *, lower_is_better: bool) -> float:
    if a == 0:
        return 0.0
    if lower_is_better:
        return round((a - b) / a * 100.0, 2)
    return round((b - a) / a * 100.0, 2)


def audit_e2e(
    arm_a: Dict[str, Any],
    arm_b: Dict[str, Any],
    *,
    baseline_label: str,
    self_noise_baseline: Optional[Dict[str, Any]] = None,
    hbm_cap_mib: int = 65536,
) -> Dict[str, Any]:
    """Primitive 4: Multi-round, self-noise-calibrated, speculative-deconfounded E2E auditor.

    Enforces every strict audit rule:
      1. Mandatory non-empty `baseline_label` (explicitly naming version/stack, preventing
         cross-branch claims like CANN 9.2 vs CANN 9.3).
      2. Formal-window `jit_delta == 0` across all rounds of both arms.
      3. Multi-round check (>= 2 rounds per tier required for `PROMOTED_CONFIRMED`).
      4. Speculative decoding (`accept_len`) de-confounding: computes `norm_step_ms` and
         `step_rate` so speculative acceptance luck is separated from true silicon speed.
      5. Logits & greedy parity checked against `self_noise_baseline` (A1-vs-A2 envelope)
         when provided, or strict bit-exact / tolerance thresholds.
      6. Peak HBM safety check against `hbm_cap_mib`.
    """
    hard_failures: List[str] = []
    advisories: List[str] = []

    if not isinstance(baseline_label, str) or not baseline_label.strip():
        hard_failures.append(
            "baseline_label is required (must explicitly identify stack/version, e.g. CANN 9.2 G133)"
        )

    # 1. Formal JIT hygiene check
    jit_a = arm_a.get("formal_jit_delta")
    jit_b = arm_b.get("formal_jit_delta")
    if type(jit_a) is not int or type(jit_b) is not int or jit_a != 0 or jit_b != 0:
        hard_failures.append(
            f"JIT_CONTAMINATED: formal_jit_delta must be 0 on both arms (arm_a={jit_a}, arm_b={jit_b})"
        )

    # 2. HBM ceiling check
    hbm_b = arm_b.get("peak_hbm_mib")
    if type(hbm_b) not in (int, float) or not 0 < hbm_b < hbm_cap_mib:
        hard_failures.append(f"HBM_OOM_RISK: arm_b peak_hbm_mib={hbm_b} >= cap={hbm_cap_mib}")

    # 3. Logits & greedy parity audit (calibrated against A1-vs-A2 self-noise when supplied)
    parity = arm_b.get("logits_parity") or {}
    metrics = ("tok0_argmax_match_rate", "prefix_chosen_mean", "tok0_top5_median")
    def valid(values, names):
        return all(type(values.get(key)) in (int, float) and math.isfinite(values[key])
                   and values[key] >= 0 for key in names)

    if not valid(parity, metrics) or (self_noise_baseline is not None and
                                      not valid(self_noise_baseline, metrics[1:])):
        hard_failures.append("missing or invalid logits parity / self-noise data")
    else:
        tok0_rate = float(parity["tok0_argmax_match_rate"])
        if tok0_rate != 1.0:
            hard_failures.append(f"tok0_argmax_match_rate={tok0_rate:.4f} < 1.0")

        prefix_diff = parity.get("prefix_chosen_mean")
        tok0_med = parity.get("tok0_top5_median")
        if self_noise_baseline is not None:
            sn_prefix = float(self_noise_baseline.get("prefix_chosen_mean", 0.0))
            sn_tok0 = float(self_noise_baseline.get("tok0_top5_median", 0.0))
            # Allow tiny 15% statistical margin above unmodified self-noise mean/median
            if prefix_diff is not None and float(prefix_diff) > max(sn_prefix * 1.15, sn_prefix + 0.005):
                hard_failures.append(
                    f"logits_drift_above_self_noise: prefix_chosen_mean={prefix_diff:.5f} > "
                    f"self_noise={sn_prefix:.5f}"
                )
            if tok0_med is not None and float(tok0_med) > max(sn_tok0 * 1.15, sn_tok0 + 0.05):
                hard_failures.append(
                    f"tok0_drift_above_self_noise: tok0_top5_median={tok0_med:.5f} > "
                    f"self_noise={sn_tok0:.5f}"
                )
        else:
            if prefix_diff > 0.05 or tok0_med > 0.05:
                hard_failures.append(
                    f"prefix_chosen_mean={prefix_diff:.5f} without A1-vs-A2 self_noise_baseline; "
                    "run unmodified baseline twice to establish intrinsic self-noise"
                )

    # 4. Per-tier multi-round & speculative-deconfounded analysis
    tiers_a = arm_a.get("tiers") or {}
    tiers_b = arm_b.get("tiers") or {}
    tier_reports: Dict[str, Any] = {}
    all_tiers_multi_round = bool(tiers_a) and tiers_a.keys() == tiers_b.keys()
    if not all_tiers_multi_round:
        hard_failures.append("both arms require the same nonempty tier set")
    deconf_gains: List[float] = []
    raw_tps_gains: List[float] = []
    non_overlapping_wins = 0

    for tname in sorted(set(tiers_a.keys()) & set(tiers_b.keys())):
        ta, tb = tiers_a[tname], tiers_b[tname]
        if any(not isinstance(t.get("tps_rounds"),list) or not t["tps_rounds"]
               or any(type(v) not in (int,float) for v in t["tps_rounds"])
               or any(type(t[k]) not in (int,float) for k in ("tpot_med_ms","accept_len","step_rate")
                      if k in t) for t in (ta,tb)):
            hard_failures.append(f"tier {tname}: expected numeric measurements")
            all_tiers_multi_round = False
            continue
        ra_tps = [float(x) for x in (ta.get("tps_rounds") or ())]
        rb_tps = [float(x) for x in (tb.get("tps_rounds") or ())]
        if (len(ra_tps) != len(rb_tps) or any(not math.isfinite(v) or v <= 0 for v in ra_tps + rb_tps)
                or any(not math.isfinite(float(v)) or float(v) <= 0 for t in (ta, tb)
                       for k, v in t.items() if k in ("tpot_med_ms", "accept_len", "step_rate"))):
            hard_failures.append(f"tier {tname}: invalid or unmatched measurements")
            all_tiers_multi_round = False
            continue
        if len(ra_tps) < 2 or len(rb_tps) < 2:
            all_tiers_multi_round = False
            advisories.append(f"tier {tname}: fewer than 2 independent rounds (single-run noise risk)")

        med_a = median(ra_tps) if ra_tps else float(ta.get("tps_med", 0.0))
        med_b = median(rb_tps) if rb_tps else float(tb.get("tps_med", 0.0))
        raw_gain = _pct_gain(med_a, med_b, lower_is_better=False)
        raw_tps_gains.append(raw_gain)

        non_overlap = bool(ra_tps and rb_tps and min(rb_tps) > max(ra_tps))
        if non_overlap:
            non_overlapping_wins += 1

        # Speculative decoding de-confounding:
        # Either (tpot_med_ms + accept_len) -> norm_step_ms, or step_rate directly.
        deconf_gain = None
        norm_step_a = norm_step_b = None
        if "tpot_med_ms" in ta and "accept_len" in ta and "tpot_med_ms" in tb and "accept_len" in tb:
            norm_step_a = round(float(ta["tpot_med_ms"]) * float(ta["accept_len"]), 3)
            norm_step_b = round(float(tb["tpot_med_ms"]) * float(tb["accept_len"]), 3)
            deconf_gain = _pct_gain(norm_step_a, norm_step_b, lower_is_better=True)
        elif "step_rate" in ta and "step_rate" in tb:
            deconf_gain = _pct_gain(float(ta["step_rate"]), float(tb["step_rate"]), lower_is_better=False)

        if deconf_gain is not None:
            deconf_gains.append(deconf_gain)

        tier_reports[tname] = {
            "rounds_a": len(ra_tps),
            "rounds_b": len(rb_tps),
            "tps_med_a": round(med_a, 2),
            "tps_med_b": round(med_b, 2),
            "raw_tps_gain_pct": raw_gain,
            "non_overlapping_win": non_overlap,
            "norm_step_ms_a": norm_step_a,
            "norm_step_ms_b": norm_step_b,
            "deconfounded_step_gain_pct": deconf_gain,
        }

    # 5. Final fail-closed verdict
    is_bit_exact_kernel = arm_b.get("kernel_bit_exact") is True
    if type(arm_b.get("kernel_bit_exact",False)) is not bool:
        hard_failures.append("kernel_bit_exact must be boolean")
    all_deconf_positive = len(deconf_gains) == len(tiers_a) and all(g > 0.0 for g in deconf_gains)
    all_raw_positive = bool(raw_tps_gains) and all(g > 0.0 for g in raw_tps_gains)

    if hard_failures:
        verdict = "REJECTED_FAIL_CLOSED"
    elif all_tiers_multi_round and all_deconf_positive and all_raw_positive:
        verdict = "PROMOTED_CONFIRMED"
    elif all_tiers_multi_round and is_bit_exact_kernel and all_deconf_positive:
        verdict = "BIT_EXACT_SAFE_PR"
    else:
        verdict = "MIXED_NOT_PROMOTED"

    return {
        "verdict": verdict,
        "baseline_label": baseline_label,
        "multi_round_verified": all_tiers_multi_round,
        "non_overlapping_tier_wins": non_overlapping_wins,
        "hard_failures": hard_failures,
        "advisories": advisories,
        "tiers": tier_reports,
        "mean_deconfounded_step_gain_pct": round(mean(deconf_gains), 2) if deconf_gains else None,
    }
