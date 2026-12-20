"""Read-only compiler primitives. Arguments never select files, commands or network targets."""
from functools import lru_cache
import json
import math

from . import analysis
from .guide import guide
from .examples import demo
from .catalog import MCP_TOOL_MANIFEST
from .primitives import audit_e2e, calibrate_hw, check_contract, search_regime
from .witness_db import query_witnesses
from .feedback import digest, reduce_disassembly
from .replay import model_evidence, word_evidence

SCHEMAS = {t["name"]:t["inputSchema"] for t in MCP_TOOL_MANIFEST["tools"]}


@lru_cache(maxsize=1)
def _table():
    from instruction_lab.consumer.synthesis import compile_bank
    return compile_bank()


def plan_readout(recipe,domain,emit="none",target=None):
    from instruction_lab.consumer.readout import plan
    from instruction_lab.tensor_factors import Factor
    if (len(recipe["equations"])>128 or len(recipe["inputs"])!=4 or len(recipe["outputs"])!=2
            or len(json.dumps(recipe))>32768):
        raise ValueError("agent expects a bounded four-input, two-output readout")
    result = plan(recipe,domain=domain,catalog=_table())
    key = result["chosen"]
    row = key["target"]
    terms = tuple(Factor(**f) for f in result["factors"])
    response = {k:result[k] for k in ("contract_sha256","domain","outputs","abi","chosen",
                "factors","rewritten","domain_identity_checked","integer_identity_checked","latency_promoted",
                "guarded_alternative")}
    response.update(partitions_checked=len(result["partitions"]),
                    objective="bilinear product count per reduction index",
                    oracle="integer pencil and finite-ring coefficient checks",lean_executed=False,
                    next_action="compile_and_compare_with_control" if domain=="uint32" else "verify_integer_witness")
    if target:
        if domain!="uint32":
            raise ValueError("hardware observations require an explicit word domain")
        from instruction_lab.consumer import ascend, bench, ptx
        depth,_,n = result["abi"]["input_shape"]
        gpu = target=="nvidia_sm89"
        if (gpu and emit=="ascend") or (not gpu and emit in ("ptx","cuda")):
            raise ValueError("requested backend does not match the target")
        source_tag = "ptx" if emit=="ptx" else "word"
        source = (ptx.emit(terms,row) if source_tag=="ptx" else
                  bench.emit(terms,row) if gpu else ascend.emit(terms,row,n,depth))
        study = word_evidence(target)
        feedback = dict(target=target,status="unmeasured",can_dispatch=False,can_prune=False,
                        candidate=source_tag,source_sha256=digest(source))
        candidate = study["programs"][source_tag]
        if (study["key"]==key["key"] and study["input_shape"]==result["abi"]["input_shape"]
                and digest(source)==candidate["source_sha256"]):
            feedback.update(status="matching_archive",device=study["device"],boundary=study["boundary"],
                            scope_sha256=study["scope_sha256"],control=study["control"],
                            nominee=study["nominee"],selected_on_screen=source_tag==study["nominee"],
                            record_sha256=study["record_sha256"],object_sha256=candidate["object_sha256"],
                            assembly_sha256=candidate["assembly_sha256"],
                            static_instructions=candidate["instructions"],
                            confirmation=study["heldout"][source_tag],decision=study["decision"])
            response["next_action"] = study["next_action"]
        response["hardware_feedback"] = feedback
    if emit=="cuda" and result["guarded_alternative"] is not None:
        from instruction_lab.consumer import guarded
        response["guarded_alternative"]["source"] = guarded.emit(row)
    if emit=="lean":
        from instruction_lab.consumer.certificate import source
        response["source"] = source(row,tuple(Factor(**f) for f in result["integer_factors"]))
    elif emit!="none":
        if domain!="uint32":
            raise ValueError("device emission requires uint32")
        from instruction_lab.consumer import ascend, bench, ptx
        depth,_,n = result["abi"]["input_shape"]
        response["source"] = {"ptx":lambda:ptx.emit(terms,row),
                              "cuda":lambda:bench.emit(terms,row),
                              "ascend":lambda:ascend.emit(terms,row,n,depth)}[emit]()
    if emit!="none":
        response["format"] = emit
    return response


def hardware(**arguments):
    from service_model.variants import search
    return search(**arguments)


def solve_waves(**arguments):
    from service_model.launch import solve
    return solve(**arguments)


def audit_route(**arguments):
    from service_model.routing import compare
    return compare(**arguments)


def project_delivery(**arguments):
    from service_model.exposure import project
    return project(**arguments)


def explain_consumers(**arguments):
    from service_model.exposure import explain
    return explain(**arguments)


def grade_decode(**arguments):
    from service_model.paired import grade
    return grade(**arguments)


def forecast_variants(**arguments):
    from service_model.counterfactual import forecast
    return forecast(**arguments)


def model_service(**arguments):
    from service_model.model import evaluate
    return evaluate(**arguments)


def attribute_joint(**arguments):
    from service_model.joint1214 import attribute_joint as split
    return split(**arguments)


def discover_boundaries(deps, outputs, barriers, costs=None):
    from service_model.discover import discover
    from service_model.cover import optimize
    regions = discover(deps, outputs, barriers)
    solution = None if costs is None else optimize(deps, outputs, barriers, costs)
    return dict(regions=regions, additive_optimum=solution, can_dispatch=False,
                authorizes_speed_claim=False, can_prune=False)


def pareto_frontier(deps, outputs, barriers, variants=None, budgets=None,
                    initial_hw="init", max_region_size=None):
    from collections import defaultdict
    from service_model.convex_frontier import discover_convex_regions
    from service_model.pareto_bellman import COST_AXES, amortized_horizon_envelope, pareto_optimize
    if budgets is not None:
        for axis, limit in budgets.items():
            if axis not in COST_AXES or type(limit) is not int or limit < 0:
                raise ValueError(f"invalid budget for {axis!r}: expected nonnegative integer")
    regions = discover_convex_regions(deps, outputs, barriers, max_region_size=max_region_size)
    if variants is None:
        return dict(region_count=len(regions), regions=regions, pareto=None,
                    horizon_regimes=None, can_dispatch=False,
                    authorizes_speed_claim=False, can_prune=False)
    grouped = defaultdict(list)
    for item in variants:
        grouped[tuple(sorted(item["nodes"]))].append(item)
    solved = pareto_optimize(deps, outputs, barriers, grouped,
                             initial_hw=initial_hw, budgets=budgets)
    regimes = amortized_horizon_envelope(solved["frontier"])
    return dict(region_count=len(regions), pareto=solved, horizon_regimes=regimes,
                can_dispatch=False, authorizes_speed_claim=False, can_prune=False)


def check_joint_schedule(**arguments):
    from service_model.joint1214 import validate_schedule
    return validate_schedule(**arguments)


def replay_evidence(study):
    if study == "auto_1214":
        from ascend.auto1214.audit import replay
        return replay()
    if study == "joint_1214":
        from service_model.joint1214 import replay
        return replay()
    if study == "decode_1214":
        from service_model.decode1214 import replay
        return replay()
    if study == "rematch_1214":
        from service_model.rematch import replay
        return replay()
    if study == "flash_1214":
        from service_model.flash1214 import replay
        return replay()
    if study == "service_0731":
        from service_model.archive import replay
        return replay()
    if study == "queue_0731":
        from ascend.p03.delivery.queue_review import review
        return review()
    if study == "hot32_delivery":
        from ascend.p03.delivery.study import review
        return review()
    if study == "hot32_slots":
        from ascend.p03.delivery.study import history
        return history()
    if study == "hot32_rematch":
        from ascend.p03.forecast.review import review
        return review()
    if study == "hot32_reversal":
        from ascend.p03.forecast.study import counterexample
        return counterexample()
    if study == "spectral_sm89":
        from instruction_lab.spectral.policy import CASES, replay
        return {name: replay(name) for name in CASES}
    if study=="deepseek_910b1":
        return model_evidence()
    return word_evidence({"word_sm89":"nvidia_sm89","word_910b1":"ascend_910b1"}[study])


def predict_tail(**arguments):
    from ascend.p03.delivery.model import predict_tail as predict
    return predict(**arguments)


def plan_queue(**arguments):
    from ascend.p03.delivery.shadow import plan_queue as plan
    return plan(**arguments)


def forecast_e2e(candidate_step_us=None, **arguments):
    from ascend.p03.forecast.model import Work, forecast_e2e as forecast
    result = forecast(**arguments)
    if candidate_step_us is not None:
        from ascend.p03.delivery.model import step_budget
        result["strict_budget"] = step_budget(Work(**arguments["baseline"]), candidate_step_us)
    return result


def check_invariant(**arguments):
    from instruction_lab.consumer.pencil import linear_conflict
    return linear_conflict(**arguments)


HANDLERS = {
    "rkf_search_hardware": hardware, "rkf_solve_waves": solve_waves,
    "rkf_audit_route": audit_route, "rkf_forecast_variants": forecast_variants,
    "rkf_project_delivery": project_delivery, "rkf_explain_consumers": explain_consumers,
    "rkf_grade_decode": grade_decode,
    "rkf_discover_boundaries": discover_boundaries,
    "rkf_pareto_frontier": pareto_frontier,
    "rkf_check_joint_schedule": check_joint_schedule, "rkf_attribute_joint": attribute_joint,
    "rkf_model_service": model_service,
    "rkf_forecast_e2e": forecast_e2e, "rkf_predict_tail": predict_tail, "rkf_plan_queue": plan_queue,
    "rkf_guide": guide, "rkf_demo": demo,
    "rkf_derive": analysis.derive,
    "rkf_compare_factors": analysis.compare_factors,
    "rkf_plan_precision": analysis.plan_precision,
    "rkf_spectral_plan": analysis.spectral_plan,
    "rkf_choose_handoff": analysis.choose_handoff,
    "rkf_check_contract":lambda **payload:check_contract(payload),
    "rkf_calibrate_hw":calibrate_hw, "rkf_search_regime":search_regime,
    "rkf_audit_e2e":audit_e2e, "rkf_witnesses":query_witnesses,
    "rkf_reduce_disassembly":reduce_disassembly, "rkf_replay_evidence":replay_evidence,
    "rkf_check_invariant":check_invariant, "rkf_plan_readout":plan_readout,
}


def validate(arg, schema, path="arguments", depth=0):
    if depth>48:
        raise ValueError("request is nested too deeply")
    kinds = {str:"string",int:"integer",float:"number",bool:"boolean",dict:"object",list:"array",type(None):"null"}
    kind = kinds.get(type(arg))
    allowed = schema.get("type",kind)
    if isinstance(allowed,str):
        allowed = [allowed]
    if (kind is None or (kind not in allowed and not (kind=="integer" and "number" in allowed))
            or ("enum" in schema and arg not in schema["enum"])):
        raise ValueError(f"{path} has an invalid type or value")
    if kind=="number" and not math.isfinite(arg):
        raise ValueError(f"{path} must be finite")
    if kind=="object":
        fields = schema.get("properties",{})
        missing = set(schema.get("required",()))-set(arg)
        if missing:
            raise ValueError(f"{path} missing {sorted(missing)}")
        for key,value in arg.items():
            if not isinstance(key,str) or (schema.get("additionalProperties") is False and key not in fields):
                raise ValueError(f"unexpected field in {path}")
            validate(value,fields.get(key,{}),path+"."+key,depth+1)
    if kind=="array":
        for value in arg:
            validate(value,schema.get("items",{}),path+"[]",depth+1)


def invoke(name, arguments):
    """Run a single catalog tool. Keep normal negative verdicts distinct from invalid requests."""
    if name not in SCHEMAS:
        raise ValueError("unknown tool")
    validate(arguments,SCHEMAS[name])
    if name=="rkf_check_invariant":
        # Avoid unbounded powers of ten when converting decimals to rational numbers.
        from decimal import Decimal,InvalidOperation
        for value in (arguments["residual_lower"],arguments["tolerance"],
                      *arguments["weights"],*arguments["radii"]):
            for part in str(value).split("/"):
                try:
                    if len(part)>128 or not Decimal(part).is_finite() or abs(Decimal(part).as_tuple().exponent)>256:
                        raise ValueError("use finite numbers with bounded exponents")
                except InvalidOperation as exc:
                    raise ValueError("invalid rational number") from exc
    result = HANDLERS[name](**arguments)
    # Do not leak mutable references to the cached table or Python-only types.
    return json.loads(json.dumps(result,allow_nan=False))
