"""Token-axis reduction followed by a consumer such as mHC post.

The measured region starts with per-rank partials and side tensors already in
the layout required by that plan. Group rank order defines token ownership.
"""

from dataclasses import dataclass


PLANS = {
    "replicated": ("allreduce_full", "scatter_local_gather", "allreduce_slice_local_gather"),
    "owned": ("allreduce_full_slice", "allreduce_slice_local", "scatter_local"),
}
USES_SCATTER = {"scatter_local", "scatter_local_gather"}
LOCAL_CONSUMER = USES_SCATTER | {"allreduce_slice_local", "allreduce_slice_local_gather"}


@dataclass(frozen=True)
class AffineMixBudget:
    """Uniform certified bounds in integer units with gain*sum_error in output units.

    Applies to a common residual plus a fixed gain times the collective sum.
    Include the entire remaining arithmetic/rounding discrepancy on each side.
    """

    max_abs_gain: int
    sum_error: int
    reference_roundoff: int
    candidate_roundoff: int
    output_budget: int

    def __post_init__(self):
        values = (
            self.max_abs_gain,
            self.sum_error,
            self.reference_roundoff,
            self.candidate_roundoff,
            self.output_budget,
        )
        if any(type(v) is not int or v < 0 for v in values):
            raise ValueError("affine error bounds must be nonnegative integers")

    def admits(self):
        bound = (
            self.max_abs_gain * self.sum_error
            + self.reference_roundoff
            + self.candidate_roundoff
        )
        return bound <= self.output_budget


@dataclass(frozen=True)
class TokenPartition:
    rows: int
    ranks: int
    rank: int

    def __post_init__(self):
        if self.rows < 1 or self.ranks < 1 or not 0 <= self.rank < self.ranks:
            raise ValueError("expected a positive token count and a valid group rank")

    @property
    def chunk(self):
        return (self.rows + self.ranks - 1) // self.ranks

    @property
    def start(self):
        return min(self.rank * self.chunk, self.rows)

    @property
    def valid(self):
        return min(self.chunk, self.rows - self.start)

    def owned(self, tensor):
        return tensor.narrow(0, self.start, self.valid)


def pad_rows(tensor, target):
    """Right-pad the leading dimension with zeros. Return a view/input when aligned."""
    missing = target - tensor.shape[0]
    if missing < 0:
        raise ValueError("target shorter than input")
    if not missing:
        return tensor
    import torch

    return torch.cat((tensor, tensor.new_zeros((missing, *tensor.shape[1:]))))


def choose_handoff(
    layout, costs_ns, *, row_invariant, equivalent_reduction, repeatable_plans=None,
    replica_agreement=False,
):
    """Select a measured plan under the caller's numerical and layout contract.

    row_invariant certifies that the consumer computes the identical result on
    each valid row when evaluated in padded chunks. equivalent_reduction is
    either an attestation about the final numerical output after changing the
    reduction, or an AffineMixBudget with certified bounds for that consumer.
    When repeatability is required, supply the set of certified repeatable
    plans (possibly empty). An empty feasible set returns None. Cost and
    numerical evidence must apply to the same shape and runtime settings.
    Reassembling rows computed on distinct ranks with the original AllReduce
    also requires agreement with each receiving rank's full reference.
    """
    return assess_handoff(layout, costs_ns, row_invariant=row_invariant,
                          equivalent_reduction=equivalent_reduction, repeatable_plans=repeatable_plans,
                          replica_agreement=replica_agreement)["choice"]


def assess_handoff(
    layout, costs_ns, *, row_invariant, equivalent_reduction, repeatable_plans=None,
    replica_agreement=False,
):
    """Report the same selection as choose_handoff with per-plan exclusion reasons."""
    if layout not in PLANS:
        raise ValueError("unknown output layout")
    candidates = PLANS[layout]
    if candidates[0] not in costs_ns or not set(costs_ns) <= set(candidates):
        raise ValueError("include the reference measurement and use one output layout")
    if any(type(t) is not int or t <= 0 for t in costs_ns.values()):
        raise ValueError("timings must be positive integer nanoseconds")
    if isinstance(equivalent_reduction, AffineMixBudget):
        equivalent_reduction = equivalent_reduction.admits()
    if type(row_invariant) is not bool or type(equivalent_reduction) is not bool:
        raise ValueError(
            "expected a row condition and a reduction condition or an affine budget"
        )
    if type(replica_agreement) is not bool:
        raise ValueError("expected a replicated numerical-output contract")
    allowed = set(candidates) if repeatable_plans is None else set(repeatable_plans)
    if not allowed <= set(candidates):
        raise ValueError("repeatability evidence belongs to a different layout")
    rejected = {}
    legal = []
    for plan in candidates:
        missing = []
        if plan not in costs_ns:
            missing.append("measurement")
        if plan not in allowed:
            missing.append("repeatability")
        if plan in LOCAL_CONSUMER and not row_invariant:
            missing.append("row_invariance")
        if plan in USES_SCATTER and not equivalent_reduction:
            missing.append("equivalent_reduction")
        if plan == "allreduce_slice_local_gather" and not replica_agreement:
            missing.append("replica_agreement")
        if missing:
            rejected[plan] = missing
        else:
            legal.append(plan)
    return dict(choice=min(legal, key=costs_ns.__getitem__, default=None), legal=legal,
                rejected=rejected, reference=candidates[0])


def prepare_handoff(plan, rows, kernel, *, group=None):
    """Build a torch.distributed SUM handoff; all group members must call it.

    The returned function consumes a fresh contiguous (tokens, features) partial
    tensor on each call (AllReduce writes it in place). Pass side tensors in
    kernel argument order. Local kernels receive equal-size chunks with zero
    padding, full kernels receive the original rows. Owned results expose only
    valid rows. Replicated results have the original token order and row count.
    The kernel must preserve its first dimension and return a tensor.
    """
    import torch.distributed as dist

    if plan not in (*PLANS["replicated"], *PLANS["owned"]):
        raise ValueError("unknown token handoff")
    part = TokenPartition(rows, dist.get_world_size(group), dist.get_rank(group))
    local = plan in LOCAL_CONSUMER
    side_rows = part.chunk if local else rows

    def execute(partial, *sides):
        if partial.ndim != 2 or partial.shape[0] != rows or not partial.is_contiguous():
            raise ValueError("expected a contiguous token-by-feature partial")
        if any(s.ndim == 0 or s.shape[0] != side_rows for s in sides):
            raise ValueError("side tensors must follow the selected token layout")
        if plan in USES_SCATTER:
            whole = pad_rows(partial, part.chunk * part.ranks)
            x = partial.new_empty((part.chunk, partial.shape[1]))
            dist.reduce_scatter_tensor(x, whole, group=group)
        else:
            dist.all_reduce(partial, group=group)
            x = pad_rows(part.owned(partial), part.chunk) if local else partial
        out = kernel(x, *sides)
        if out.ndim == 0 or out.shape[0] != side_rows:
            raise ValueError("consumer must preserve the token dimension")
        if plan == "allreduce_full_slice":
            return part.owned(out)
        if plan in ("scatter_local_gather", "allreduce_slice_local_gather"):
            full = out.new_empty((part.chunk * part.ranks, *out.shape[1:]))
            dist.all_gather_into_tensor(full, out.contiguous(), group=group)
            return full[:rows]
        return out[: part.valid] if local else out

    return execute
