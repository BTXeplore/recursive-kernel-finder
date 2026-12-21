"""Embed the shared pencil at one observed 0731 state edge before rounding."""
from fractions import Fraction as Q
import json
from pathlib import Path

from instruction_lab.consumer import block_price, shared_price
from .ports import describe, successor, SIDES


def grouped(n, g):
    # Each nonempty group reads both of its coordinate sums. D[j,h]=[h % g == j].
    return [[[int(i % g == j and z == k) for z in range(2)] for i in range(n)]
            for j in range(g) for k in range(2)]


def stochastic_comb(a, b):
    """Physical C, not its transpose. Dyadic witnesses for the exact row-sum cap."""
    if any(type(x) not in (int, Q) or abs(x) > Q(1, 32) for x in (a, b)):
        raise ValueError("require small rational pencil inputs")
    # C^T = 11^T/4 + L diag(aI+bJ, a) H. Columns of L sum to zero.
    l = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]]
    m = [[a, b, 0], [b, a+b, 0], [0, 0, a]]
    return [[Q(1, 4) + sum(l[s][j]*m[j][k]*(int(k == i) - Q(1, 4))
                          for j in range(3) for k in range(3)) for s in range(4)] for i in range(4)]


def capacity(n, columns, unused="zero"):
    """Tight product ceiling over indicated encodings. Every column has zero sum."""
    if type(n) is not int or type(columns) is not int or not 1 <= n <= columns:
        raise ValueError("expected 1 <= n <= columns")
    if unused not in ("zero", "third", "all"):
        raise ValueError("unknown channel contract")
    extra = n + {"zero": 0, "third": 1, "all": 3}[unused]*(columns-n)
    return 3*n + min(n, extra//2)


def branch_capacity(width, branch_rank, variable_sum):
    """Maximum among admissible encodings, not the cost of any single set of weights."""
    if (type(width) is not int or type(branch_rank) is not int or type(variable_sum) is not bool
            or not 0 <= branch_rank <= width or width < 1):
        raise ValueError("invalid branch or sum contract")
    effective = branch_rank if variable_sum else 0
    return 3*width + (width + effective)//2


def price_0731(bridge=0, width=4096, groups=None, graph=None, contract="stochastic", outputs=None):
    """One token, first width features active, one shared golden pair. See POST.md."""
    target = successor(bridge)
    if type(width) is not int or not 1 <= width <= 4096:
        raise ValueError("expected 1..4096 active columns")
    if outputs is not None and groups is not None:
        raise ValueError("use either groups or outputs")
    if groups is None and outputs is None:
        groups = 1
    if groups is not None and (type(groups) is not int or not 0 <= groups <= width):
        raise ValueError("expected 0 <= groups <= width, 1 <= width <= 4096")
    if contract not in ("stochastic", "free"):
        raise ValueError("expected stochastic or free")
    if contract == "stochastic" and groups is not None and 2*groups > width:
        raise ValueError("need two active columns per group for zero-sum encoding")
    if graph is None:
        graph = json.loads((Path(__file__).resolve().parents[1] / "forecast/graph.json").read_bytes())
    proof = describe(graph)
    if not proof["archive_match"]:
        raise ValueError("unrecognized export, verify source and rank bindings first")
    source = f"bridge_{bridge}"
    edge = [source, 0, target, 1]
    if edge not in proof["edges"]:
        raise ValueError("no observed state edge")
    # In the stochastic case, pack the same 2g sums into one channel at
    # distinct columns. The fourth channel cancels the first three.
    # In the free case, C^T rows (a,b,0,0), (b,a+b,0,0), (0,0,a,0), (0,0,0,a).
    # Free R2,R3 hold D u and D v padded to the hidden dimension. D has disjoint
    # nonzero rows, so W is K-stable of dimension 2g. No dense 8192-square matrix.
    if outputs is not None:
        shared = shared_price.price(width, outputs, "golden")
        d = shared["readout_rank"]
        # A row basis of A-BK^-1 can be placed in the remaining physical channels.
        # Restoring the requested readouts may require linear recombination.
        if contract == "stochastic" and d > width:
            raise ValueError("quotient rank exceeds available zero-sum channels")
        rank, closure, intersection = shared["lower"], shared["closure_rank"], shared["intersection_rank"]
        independent = None
    else:
        rank = 3*width + groups
        d = closure = intersection = 2*groups
        independent = 4*width if groups else 3*width
    crosschecked = width <= 12 and outputs is None
    if crosschecked:
        rows = grouped(width, groups)
        shared = shared_price.price(width, [[xy + [0, 0] for xy in row] for row in rows], "golden")
        separate = block_price.price(rows or [[[0, 0] for _ in range(width)]])
        if (rank != shared["lower"] or rank != shared["upper"]
                or independent != separate["lower"] or independent != separate["upper"]):
            raise ArithmeticError("structured rank identity failed")
    graph_summary = {k: v for k, v in proof.items() if k not in ("edges", "slot0_successors")}
    return dict(graph=graph_summary, edge=edge, flag=SIDES[bridge], output_cast="BF16",
                scope="one_token_one_site_pre_round_restriction", domain="rational",
                action="golden", coefficient_pairs=1, width=width, groups=groups, contract=contract,
                max_under_contract=capacity(width, 4096) if contract == "stochastic" else 4*width,
                closure_rank=closure, intersection_rank=intersection, lower=rank, upper=rank,
                readout_rank=d, requires_linear_readout=outputs is not None,
                alternate_full_width_ceilings=dict(
                    constant_post_sum=branch_capacity(4096, 4096, False),
                    variable_post_sum_full_rank_branch=branch_capacity(4096, 4096, True)),
                exact=True, independent_input_comparison=independent, dense_crosscheck=crosschecked,
                # For a free 4x5 by 5x4096 map the output flattening has rank 4H.
                # The direct sum-of-products algorithm uses 20H multiplications.
                unrestricted_ideal_post=dict(lower=4*4096, upper=20*4096, exact=False),
                full_model_rank=None, reachable_in_model=None, bf16_equivalence=None,
                additive_across_sites=False, can_dispatch=False, can_prune=False,
                authorizes_speed_claim=False, tok_s=None)
