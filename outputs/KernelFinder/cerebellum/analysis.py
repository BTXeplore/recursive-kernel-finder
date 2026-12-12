"""Small, pure requests into existing planners. No device initialization or job submission."""
import json


def derive(recipe, order="source"):
    from formula import derive as analyze, order_recipe

    if (len(recipe["axes"]) > 8 or len(recipe["equations"]) > 48 or
            len(recipe["inputs"]) > 32 or len(json.dumps(recipe)) > 8192):
        raise ValueError("for larger recipes use finder derive locally")
    try:
        result = analyze(order_recipe(recipe, order))
    except SyntaxError as exc:
        raise ValueError("invalid tensor expression") from exc
    return dict(result, outputs=recipe["outputs"], order=order, can_dispatch=False,
                objective="logical elements across a single cut")


def compare_factors(domain, mul_weight, add_weight):
    from instruction_lab.tensor_factors import additions, choose, schemes

    winner, costs = choose(domain, mul_weight, add_weight)
    available = schemes()
    valid = {name: dict(products=len(available[name]), additions=additions(available[name], 4),
                        weighted_cost=cost) for name, cost in costs.items()}
    return dict(domain=domain, choice=winner, valid=valid, excluded=sorted(available.keys()-costs.keys()),
                scope="archived 2x2 matmul schemes without common subexpression reuse",
                can_dispatch=False)


def plan_precision(target, operators, budgets, dtype_a=None, dtype_b=None):
    from instruction_lab.combinatorial_solver import ContractionOp
    from instruction_lab.precision_search import plan_precision as solve

    if not 1 <= len(operators) <= 4 or not 1 <= len(budgets) <= 16:
        raise ValueError("use 1..4 operators and 1..16 budgets or run finder precision locally")
    if len({op["name"] for op in operators}) != len(operators) or len(json.dumps(operators)) > 4096:
        raise ValueError("provide short, distinct contraction names")
    records = [ContractionOp(**op) for op in operators]
    return dict(solve(records, target, budgets, dtype_a, dtype_b), can_dispatch=False,
                scope="independent contractions, finite tile grid, fixed output representations")


def choose_handoff(layout, costs_ns, row_invariant, equivalent_reduction,
                   replica_agreement=False, repeatable_plans=None):
    from instruction_lab.collective_handoff import AffineMixBudget, assess_handoff

    if isinstance(equivalent_reduction, dict):
        equivalent_reduction = AffineMixBudget(**equivalent_reduction)
    result = assess_handoff(layout, costs_ns, row_invariant=row_invariant,
                            equivalent_reduction=equivalent_reduction, replica_agreement=replica_agreement,
                            repeatable_plans=repeatable_plans)
    return dict(result, layout=layout, can_dispatch=False,
                scope="caller-supplied costs and numerical attestations for one SUM handoff")


def spectral_plan(domain, readers, schedule=None, power=1):
    from instruction_lab.spectral.bounds import power_bound
    from instruction_lab.spectral.algebra import describe, plan
    from instruction_lab.spectral.cuda import emit, schedules
    from instruction_lab.spectral.policy import CASES, digest, replay

    if domain != "uint32":
        raise ValueError("the guarded backend requires uint32")
    p = plan(readers)
    bound = power_bound(p, power)
    # Preserve potentially huge counts even for clients using binary64 JSON numbers.
    for key in ("lower", "upper"):
        bound[key] = str(bound[key])
    bank = {s.key: s for s in schedules(p)}
    result = dict(describe(p), domain=domain, tensor_power=bound,
                  readers_sha256=digest(readers), schedules=list(bank),
                  abi=dict(inputs=["a", "b"], shape=["batch", p.n], outputs=["batch", len(readers)],
                           layout="row-major uint32, separate 16-byte-aligned buffers",
                           max_batch=(2**32-256)//max(p.n, len(readers))),
                  hardware_feedback={"status": "unmeasured"})
    for name, rows in CASES.items():
        if rows == readers:
            rec = replay(name)
            result["hardware_feedback"] = dict(status="matching_archive", study="spectral_sm89",
                placement=name, historical_first=rec["first"], cold_setbacks=rec["cold_setbacks"],
                scope_sha256=rec["scope_sha256"], historical_first_clears_cold=rec["clears_cold"],
                holdout_batches=sorted({r["batch"] for r in rec["holdout"]}),
                repeat_batches=[r["batch"] for r in rec["repeat"]], can_dispatch=False)
            if schedule is not None:
                result["hardware_feedback"]["selected_on_training"] = schedule == rec["first"]
            break
    if schedule is not None:
        if schedule not in bank:
            raise ValueError("use an enumerated SM89 schedule for width <= 32")
        choice = bank[schedule]
        source = emit(p, choice)
        result.update(source=source, source_sha256=digest(source.encode()), format="cuda",
                      block=choice.block, lanes_per_row=choice.lanes(p), schedule=schedule)
    return result
