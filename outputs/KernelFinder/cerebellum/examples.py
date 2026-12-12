"""Fixed, read-only CPU examples. No device, job queue or user-selected path."""
from io import BytesIO
import json

from .architecture import KERNEL_FINDER_ROOT as ROOT
from .guide import details
from .topics import TOPICS


def _local(topic):
    if topic == "search":
        from instruction_lab.planner import plan
        report, stages, plans = plan(json.loads((ROOT/"norm_formula.json").read_bytes()), {"row": 724})
        return dict(equations=len(report["steps"]), distinct_stages=len(stages), plans=list(plans))

    if topic == "codegen":
        from ascend.formula_codegen import generate
        recipe = json.loads((ROOT/"ascend/examples/broadcast.json").read_bytes())
        source, manifest = generate(recipe, solver="ideals")
        return dict(manifest=manifest, source=source, compiled=False)

    if topic == "cann":
        from instruction_lab.cann.records import DATA, read
        return read(DATA/"coverage.json")

    if topic == "memory":
        from instruction_lab.mflashkv import evaluate, fixture_case
        trace, backing, verify = fixture_case(0)
        report, _, _ = evaluate(trace, 8, 256, BytesIO(backing), verify)
        return dict(report, evidence="in_memory_byte_replay")

    if topic == "experiments":
        from instruction_lab.scout_evidence import BUNDLE, verify
        return verify(BUNDLE)

    raise ValueError("missing local example")


def demo(topic):
    from .agent import invoke

    spec = next((t for t in TOPICS if t.key == topic), None)
    if spec is None:
        raise ValueError("expected a topic id from rkf_guide")
    presentation = details(spec)
    call = presentation["example"]
    result = invoke(**call) if call else _local(topic)
    return dict(topic=topic, scope=spec.scope, example=call, result=result, can_dispatch=False,
                evidence=presentation["example_evidence"])
