"""A closed, barrier-synchronous service with explicit arrivals and refill decisions."""

from collections import Counter, deque
from hashlib import sha256
from heapq import heappop, heappush

from ascend.p03.delivery.shadow import plan_queue
from ascend.p03.forecast.graph import check

from .graph import analyze_batch, natural
from .occupancy import factors, occupancy


def validate_jobs(requests, width):
    natural(width, 1, 64)
    check(type(requests) is list and 0 < len(requests) <= 512, "expected 1..512 jobs")
    for r in requests:
        check(type(r) is dict and {"tokens"} <= r.keys() <= {"tokens", "arrival_ns"}, "job fields")
        natural(r["tokens"], 1, 10**15)
        natural(r.get("arrival_ns", 0))
    return [r["tokens"] for r in requests], [r.get("arrival_ns", 0) for r in requests]


def validate_chunks(demand, chunks):
    check(type(chunks) is list and len(chunks) == len(demand), "missing request trajectories")
    count = 0
    for target, seq in zip(demand, chunks, strict=True):
        check(type(seq) is list and 0 < len(seq) <= 131072 - count, "invalid or excessive trace")
        count += len(seq)
        check(all(natural(n, 1, 10**6) for n in seq) and sum(seq) == target, "wrong output budget")
    return count


def dispatch(policy, demand, arrivals, width):
    """Return a stateful admission function of the clock and idle lanes."""
    check(policy in ("fifo", "longest", "packed"), "unknown queue policy")
    order = sorted(range(len(demand)), key=lambda i: (arrivals[i], i))
    pending, ready = deque(order), []
    if policy == "packed":
        lanes = [deque(v) for v in plan_queue(demand, width)["placement"]]
    else:
        lanes = None

    def admit(now, free):
        new = {}
        if lanes is not None:
            wake = None
            for k in free:
                if lanes[k]:
                    t = arrivals[lanes[k][0]]
                    if t <= now:
                        new[k] = lanes[k].popleft()
                    elif wake is None or t < wake:
                        wake = t
            return new, wake
        while pending and arrivals[pending[0]] <= now:
            i = pending.popleft()
            priority = -demand[i] if policy == "longest" else 0
            heappush(ready, (priority, arrivals[i], i))
        for k in free:
            if not ready:
                break
            new[k] = heappop(ready)[-1]
        return new, arrivals[pending[0]] if pending else None

    return admit


def simulate(
    ops, policy, demand, arrivals, chunks, width, profiles, free_communication=False, record=False
):
    """Only ready jobs and declared token budgets are visible to dispatch.

    The supplied positive increments are consumed *after* each barrier. No
    admission or selection decision reads the future trajectory.
    """
    admit = dispatch(policy, demand, arrivals, width)
    now = idle = steps = 0
    active, counts = {}, Counter()
    cursor = [0] * len(chunks)
    started, completed = [None] * len(chunks), [None] * len(chunks)
    ledger = sha256()
    delivered = events = finished = vacancies = cut = 0
    head = []
    emissions = [[] for _ in demand] if record else None
    while finished < len(demand):
        new, wake = admit(now, [k for k in range(width) if k not in active])
        for lane, j in new.items():
            check(started[j] is None and arrivals[j] <= now, "invalid admission")
            started[j] = now
            active[lane] = j
        if not active:
            check(wake is not None and wake > now, "service deadlock")
            idle += wake - now
            now = wake
            continue
        n = len(active)
        if n not in profiles:
            profiles[n] = analyze_batch(ops, n)
        duration = profiles[n]["zero_communication_ns" if free_communication else "wall_ns"]
        if record:
            check(duration > 0, "nonpositive service step")
        counts[n] += 1
        steps += 1
        start = now
        now += duration
        events += n
        if new:
            cut = steps
            vacancies = 0
        else:
            vacancies += width - n
        changes = []
        for lane, j in sorted(active.items()):
            amount = chunks[j][cursor[j]]
            if record:
                emissions[j].append((now, amount))
            delivered += amount
            changes.append([lane, j, amount])
            cursor[j] += 1
            if cursor[j] == len(chunks[j]):
                completed[j] = now
                finished += 1
                del active[lane]
        ledger.update(repr((start, now, changes)).encode("ascii"))
        if steps <= 8:
            head.append(dict(start_ns=start, end_ns=now, deliveries=changes))
    check(cursor == list(map(len, chunks)) and delivered == sum(demand), "job loss")
    check(sum(n * v for n, v in counts.items()) == events == sum(cursor), "event loss")
    check(max(completed) == now, "bad endpoint")
    result = dict(
        wall_ns=now,
        idle_ns=idle,
        steps=steps,
        tokens=delivered,
        output_events=events,
        active_batches=dict(counts),
        pre_tail_vacancy=width * steps - events - vacancies,
        tail_vacancy=vacancies,
        last_admission_step=cut,
        starts_ns=started,
        completions_ns=completed,
        trace_sha256=ledger.hexdigest(),
        first_steps=head,
    )
    if record:
        clock = occupancy(list(zip(started, completed, strict=True)), width, now, emissions)
        # The in-system clock includes wait time before admission, without a lane cap.
        system = occupancy(list(zip(arrivals, completed, strict=True)), len(demand), now)
        wait = sum(t - a for t, a in zip(started, arrivals, strict=True))
        check(wait + clock["area_ns"] == system["area_ns"], "queue area mismatch")
        result.update(
            lanes=clock, system=system, wait_ns=wait, factors=factors(delivered, now, clock["area_ns"])
        )
    return result


def run(ops, policy, demand, arrivals, chunks, width):
    profiles = {}
    observed = simulate(ops, policy, demand, arrivals, chunks, width, profiles, record=True)
    alternate = simulate(ops, policy, demand, arrivals, chunks, width, profiles, True)
    counts = observed["active_batches"]

    def total(k):
        return sum(count * profiles[n][k] for n, count in counts.items())

    check(observed["wall_ns"] == observed["idle_ns"] + total("wall_ns"), "bad wall ledger")
    check(
        observed["lanes"]["area_ns"]
        == sum(n * count * profiles[n]["wall_ns"] for n, count in counts.items()),
        "lane clock mismatch",
    )
    return dict(
        observed,
        policy=policy,
        profiles=profiles,
        simultaneous_ns=total("simultaneous_ns"),
        communication_union_ns=total("communication_union_ns"),
        fixed_schedule_comm_saving_ns=total("fixed_order_comm_saving_ns"),
        replayed_comm_saving_ns=observed["wall_ns"] - alternate["wall_ns"],
        zero_communication=dict(
            wall_ns=alternate["wall_ns"],
            steps=alternate["steps"],
            active_batches=alternate["active_batches"],
            trace_sha256=alternate["trace_sha256"],
        ),
    )
