"""RKF Cerebellum: hardware-grounded reflex layer for AI kernel fusion.

The original four primitives and compiler feedback tools can be invoked
directly by AI coding agents (CLI / MCP) or Python scripts:
  1. check_contract  - SSA residual-consumer, precision, and hardware-cliff gate
  2. calibrate_hw    - anti-fake-topology & live silicon probe reconciliation
  3. search_regime   - Graph-native multi-seed piecewise dispatch table builder
  4. audit_e2e       - self-noise-calibrated, speculative-deconfounded E2E auditor
"""
from .architecture import (
    CORE_MODULES,
    LAB_MODULES,
    architecture_summary,
    check_lab_promotion_gate,
    verify_registry_files,
)
from .primitives import (
    MCP_TOOL_MANIFEST,
    audit_e2e,
    calibrate_hw,
    check_contract,
    search_regime,
)
from .witness_db import (
    DEFAULT_WITNESS_DB_PATH,
    load_witnesses,
    query_witnesses,
    record_witness,
)

from .agent import invoke
from .guide import guide
from .examples import demo

__all__ = [
    "guide", "demo", "invoke",
    "CORE_MODULES",
    "LAB_MODULES",
    "MCP_TOOL_MANIFEST",
    "DEFAULT_WITNESS_DB_PATH",
    "architecture_summary",
    "check_lab_promotion_gate",
    "verify_registry_files",
    "load_witnesses",
    "query_witnesses",
    "record_witness",
    "check_contract",
    "calibrate_hw",
    "search_regime",
    "audit_e2e",
]
