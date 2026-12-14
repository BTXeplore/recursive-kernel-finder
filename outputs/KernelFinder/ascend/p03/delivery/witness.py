"""Construct indistinguishable aggregate counters with distinct tail vacancies."""
from .trace import COUNT, TARGET, WIDTH, account


def cohort(delayed):
    # Four jobs per lane, all jobs emit 1, then 127 x 8, then 7. Delayed
    # lanes start one step later. Some lanes are always delivering.
    output = []
    for t in range(517):
        batch = []
        for lane in range(WIDTH):
            offset = t-int(lane < delayed)
            if 0 <= offset < 516:
                slot, index = divmod(offset, 129)
                amount = 1 if index == 0 else 7 if index == 128 else 8
                batch.append([slot*WIDTH+lane, amount, int(index == 128)])
        produced = sum(n for _, n, _ in batch)
        starts = sum(n == 1 for _, n, _ in batch)
        drafts = len(batch)-starts
        output.append([t+1, t*1000, t*1000, produced, starts, drafts,
                       produced-len(batch), drafts*7, None, None, batch])
    summary = dict(run="synthetic", total_steps=len(output), duration_s=1,
                   drafts=128*COUNT, accepted=COUNT*(TARGET-129))
    trace = dict(run="synthetic", before=[0]*5, after=[len(output), COUNT*TARGET,
                 summary["drafts"], summary["accepted"], 7*summary["drafts"]], rows=output)
    return summary, trace


def budget_witness():
    """First delivery is one. Shorter targets can require fewer delivery steps."""
    from .shadow import certificate, greedy, plan_lengths
    emissions = [[1, 1, 1, 1, 1], [1, 2], [1, 2], [1]]
    budgets = list(map(sum, emissions))
    costs = list(map(len, emissions))
    fixed = plan_lengths(budgets, 2)["balanced"]
    realized = certificate(costs, fixed["placement"], 2)
    refill = greedy(costs, 2, range(len(costs)))
    return dict(synthetic=True, emissions=emissions, budgets=budgets, budget_plan=fixed,
                fixed_actual=realized, dynamic_actual=refill)


def witness():
    results = []
    for delay in (1, WIDTH-1):
        summary, trace = cohort(delay)
        values = account(summary, trace)
        results.append(dict(summary=summary, first_delay_count=delay,
                            front=values["pre_tail_vacancy"], tail=values["tail_vacancy"],
                            gaps=values["internal_gaps"]))
    return dict(synthetic=True, examples=results)
