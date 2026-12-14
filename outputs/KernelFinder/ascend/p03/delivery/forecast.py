"""Pre-register a transfer from historical v21/B pairs before reading new B scores."""
from fractions import Fraction as Q
from hashlib import sha256
from statistics import median
import json
from pathlib import Path

from ..abba.model import TOKENS
from ..forecast.graph import check
from ..forecast.model import LIMITS, pool
from ..forecast.study import checksum, model_rows, read
from ..forecast.review import REMATCH, frozen_forecast
from .trace import load_boot


def freeze(folder):
    p = Path(folder)
    g1 = load_boot(p, "g1", "gold")
    g = pool(read(p/"g1/summary.json")["rounds"], TOKENS)
    prior = frozen_forecast()["predictions"]["B"]
    old = model_rows(REMATCH)[0]
    baseline = [pool([r], TOKENS) for r in old["g"]]
    b = [pool([r], TOKENS) for r in old["b"]]
    proxy = Q(prior["median_saving_us"])
    check(g.wall > proxy, "infeasible transfer")
    ratio = [Q(y.steps, x.steps) for x, y in zip(baseline, b, strict=True)]
    paired = [g.rate*y.rate/x.rate
              for x, y in zip(baseline, b, strict=True)]
    direct = g.rate*g.wall/(g.wall-proxy)
    estimates = dict(reference=g.rate, proxy=direct, adjusted=direct/median(ratio))
    return dict(method="historical_step_ratio_v1", steps=[r["steps"] for r in g1],
                previous_step_ratios=list(map(str, ratio)), old_proxy_saving_us=str(proxy),
                tok_s={k: str(v) for k, v in estimates.items()},
                stressed_tok_s=list(map(str, paired)),
                inputs={"g1/summary.json": checksum(p/"g1/summary.json"),
                        "g1/counts.json.gz": sha256((p/"g1/counts.json.gz").read_bytes()).hexdigest(),
                        "previous_frozen": checksum(REMATCH/"frozen.json"),
                        "previous_summaries": [checksum(REMATCH/"evidence"/s/"summary.json")
                                               for s in ("g1", "g2", "b1", "b2")]},
                **LIMITS)


if __name__ == "__main__":
    import sys
    print(json.dumps(freeze(Path(sys.argv[1])), indent=2))
