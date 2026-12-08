"""Summarize only committed gzip members from a running or completed CPU campaign."""

import argparse
import gzip
import io
import json
import os
from array import array
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

from .offline_campaign import accumulate, selection_input
from .summary_search import synthesize

NAMES = {
    "plain": "普通递归",
    "tensor_spectrum": "张量渐近谱",
    "grh_bracket": "上下界夹逼",
    "gram": "Gram 谱",
    "treewidth": "存活分隔状态",
    "egraph": "E-graph",
    "maxplus": "Max-Plus",
    "information": "信息论",
    "fixed_wire": "定长通信协议",
    "separator_path": "分隔状态＋依赖路径",
    "joint": "联合",
}
INDIVIDUAL = ("grh_bracket", "treewidth", "maxplus", "fixed_wire")


def wait_end(directory):
    """Wait on this specific Windows process handle; no polling or process control."""
    import ctypes
    from ctypes import wintypes

    from .offline_worker import limit_windows

    status = json.loads((directory / "status.json").read_bytes())
    if status["state"] not in ("starting", "running"):
        return
    limit_windows(192 * 1024**2)
    lib = ctypes.WinDLL("kernel32", use_last_error=True)
    lib.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    lib.OpenProcess.restype = wintypes.HANDLE
    handle = lib.OpenProcess(0x100000 | 0x1000, False, status["pid"])
    if not handle:
        if ctypes.get_last_error() == 87:
            return
        raise ctypes.WinError(ctypes.get_last_error())
    lib.CloseHandle.argtypes = [wintypes.HANDLE]
    try:
        stamp = wintypes.FILETIME
        stamps = [stamp() for _ in range(4)]
        lib.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(stamp)] * 4)]
        if not lib.GetProcessTimes(handle, *(ctypes.byref(s) for s in stamps)):
            raise ctypes.WinError(ctypes.get_last_error())
        begin = (
            (stamps[0].dwHighDateTime << 32) + stamps[0].dwLowDateTime
        ) / 1e7 - 11644473600
        delta = datetime.fromisoformat(status["started_utc"]).timestamp() - begin
        if not -1 <= delta < 60:
            return  # PID was reused; this process is unrelated to the study.
        lib.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        lib.WaitForSingleObject.restype = wintypes.DWORD
        if lib.WaitForSingleObject(handle, 0xFFFFFFFF) != 0:
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        lib.CloseHandle(handle)


def read_run(path):
    status = json.loads((path / "status.json").read_bytes())
    raw = b""
    if status["journal_bytes"]:
        with (path / "cases.jsonl.gz").open("rb") as f:
            raw = f.read(status["journal_bytes"])

    def rows():
        n = 0
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            for line in stream:
                yield json.loads(line)
                n += 1
        if n != status["ablation_cases"] + status["selection_cases"]:
            raise ValueError("journal and committed snapshot disagree")

    return status, rows()


def metrics(rows):
    totals, all_metrics, together = {}, {}, {}
    values = defaultdict(lambda: (array("d"), array("d"), array("d")))
    examples = []
    for r in rows:
        accumulate(totals, r)
        if r["type"] == "selection":
            ref = r["strongest"]
            base, new = r["costs"][ref], r["costs"]["generated"]
            if "paired_cpu_region_ns" in r:
                p = synthesize(*selection_input(r["id"]))
                same = p[ref].groups == p["generated"].groups
                t = r["paired_cpu_region_ns"]
                ratios = [
                    (a - b) / a for a, b in zip(t[ref], t["generated"], strict=True)
                ]
                group = totals["selection"][r["fold"]]
                k = "identical_program_AA" if same else "distinct_program_AB"
                group[k] = group.get(k, 0) + 1
                if median(ratios) >= 0.05:
                    group[k + "_positive"] = group.get(k + "_positive", 0) + 1
                    if base > 0 and new * 100 <= 95 * base:
                        group[k + "_recalled"] = group.get(k + "_recalled", 0) + 1
            if base and new < base and r["fold"] == "holdout":
                a, b = (r["observed_materialization"][k] for k in (ref, "generated"))
                examples.append(
                    {
                        "id": r["id"],
                        "reference": ref,
                        "gain_pct": 100 * (base - new) / base,
                        "wire": [a["wire"], b["wire"]],
                        "cross": [a["cross"], b["cross"]],
                        "rows": r["domain"]["rows"],
                        "prices": r["prices"],
                        "cpu_paired_saving_ns": r.get("median_paired_saving_ns"),
                    }
                )
            continue
        for idx, regime in enumerate(("node_cap", "wall_cap")):
            case = {pair[idx]["arm"]: pair[idx] for pair in r["results"]}
            if regime == "node_cap":
                for name in ("tensor_spectrum", "gram", "egraph", "information"):
                    if any(
                        case[name][f] != case["plain"][f]
                        for f in (
                            "states",
                            "best",
                            "witness",
                            "lower",
                            "proven_assignments",
                            "pending_assignments",
                        )
                    ):
                        raise ValueError("no-match control changed the search")
            truth = r["oracle"]
            key = f"{r['fold']}/{regime}"
            tally = together.setdefault(
                key,
                {
                    "cases": 0,
                    "unique_better_primal": 0,
                    "strictly_tighter_certificate": 0,
                    "more_proved_assignments": 0,
                    "extra_detected_5pct_positive": 0,
                },
            )
            joint = case["joint"]
            others = [case[n] for n in INDIVIDUAL]
            tally["cases"] += 1
            tally["unique_better_primal"] += joint["best"] < min(
                x["best"] for x in others
            )
            tally["strictly_tighter_certificate"] += joint["certified_gap"] < min(
                x["certified_gap"] for x in others
            )
            tally["more_proved_assignments"] += joint["proven_assignments"] > max(
                x["proven_assignments"] for x in others
            )
            tally["extra_detected_5pct_positive"] += (
                100 * joint["best"]
                <= 95 * joint["baseline"]
                < min(100 * x["best"] for x in others)
            )
            for n, x in case.items():
                if (
                    x["assignments"]
                    != x["proven_assignments"]
                    + x["pending_assignments"]
                    + x["completed_leaves"]
                ):
                    raise ValueError("search-space accounting mismatch")
                if not x["lower"] <= truth <= x["best"]:
                    raise ValueError("invalid optimality interval")
                gaps, duals, times = values[key, n]
                gaps.append(100 * (x["best"] - truth) / truth)
                duals.append(100 * (x["best"] - x["lower"]) / x["best"])
                times.append(x["search_wall_ns"] / 1e6)
    for (key, n), (gaps, duals, times) in values.items():
        fold, regime = key.split("/")
        aggregate = totals["ablation"][fold][regime][n]
        peak = aggregate.get("max_python_peak_bytes")
        all_metrics.setdefault(key, {})[n] = {
            "cases": len(gaps),
            "optimal": aggregate["found_optimum"],
            "positives": aggregate["oracle_positives"],
            "recalled": aggregate["recalled_positives"],
            "eliminated_pct": 100
            * aggregate["proven_assignments"]
            / aggregate["assignments"],
            "median_actual_gap_pct": median(gaps),
            "median_certified_gap_pct": median(duals),
            "median_wall_ms": median(times),
            "peak_py_kib": peak / 1024 if peak else None,
        }
    examples.sort(
        key=lambda e: (
            e["wire"][1] < e["wire"][0] and e["cross"][1] <= e["cross"][0],
            e["gain_pct"],
        ),
        reverse=True,
    )
    return {
        "ablation": all_metrics,
        "joint_vs_individual": together,
        "selection": totals.get("selection", {}),
        "example": examples[0] if examples else None,
    }


def markdown(status, summary):
    tz = timezone(timedelta(hours=8))

    def local(s):
        return datetime.fromisoformat(s).astimezone(tz).strftime("%m-%d %H:%M:%S")

    lines = [
        "# RKF 离线搜索与配对消融",
        "",
        f"北京时间 {local(status['started_utc'])} 开始，截止 {local(status['deadline_utc'])}。本页截取至 {local(status['as_of_utc'])}。任务状态为 `{status['state']}`。",
        "",
        f"已记录 {status['ablation_cases']} 个匹配消融单元和 {status['selection_cases']} 个多消费者选择问题。每个消融单元完整运行 11 组。校准和留出按依赖深度或图形状分组。",
        "",
        "解码器来自固定 1017 源码，外部输出保留 hidden_states 和 pre_mix。费用单位为预先声明的模拟 tick。接收器带宽、启动代价和局部算子耗时取自情景参数。报告中的最优性针对这个模型及其有限放置空间。",
        "",
    ]
    for group, title in [
        ("holdout/node_cap", "留出图，同搜索节点预算"),
        ("holdout/wall_cap", "留出图，同 2 ms 软时限"),
        ("calibration/node_cap", "校准图，同搜索节点预算"),
    ]:
        if group not in summary["ablation"]:
            continue
        lines.extend(
            [
                f"## {title}",
                "",
                "| 规则 | 已证可删的赋值 | 找到最优 | ≥5% 正例召回 | 实际差距中位数 | 可证差距中位数 | 耗时中位数 ms | 峰值 KiB |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for n, label in NAMES.items():
            x = summary["ablation"][group][n]
            peak = "—" if x["peak_py_kib"] is None else f"{x['peak_py_kib']:.1f}"
            no_match = (
                "（无匹配）"
                if n in ("tensor_spectrum", "gram", "egraph", "information")
                else ""
            )
            lines.append(
                f"| {label}{no_match} | {x['eliminated_pct']:.1f}% | {x['optimal']}/{x['cases']} | {x['recalled']}/{x['positives']} | {x['median_actual_gap_pct']:.2f}% | {x['median_certified_gap_pct']:.2f}% | {x['median_wall_ms']:.3f} | {peak} |"
            )
        j = summary["joint_vs_individual"][group]
        lines.extend(
            [
                "",
                f"逐单元与四个适用的单项规则中当次最佳者比较，联合组有 {j['unique_better_primal']}/{j['cases']} 次找到严格更优候选，{j['strictly_tighter_certificate']} 次缩紧证书，{j['extra_detected_5pct_positive']} 次额外找出跨过 5% 门槛的候选。",
                "",
            ]
        )
    lines.extend(
        [
            "实际差距以独立穷举最优值为分母。可证差距以当前可行上界为分母。已证可删率按赋值数加权，预算耗尽时仍在队列的赋值单列于原始回执。内存为另一次等节点重放的 Python 分配峰值。软时限含初始可行解计算，结束时的证书整理可能让观测墙时超过 2 ms。",
            "",
            "## 多消费者候选",
            "",
        ]
    )
    for fold, s in summary["selection"].items():
        lines.append(
            f"- {fold} 共 {s['cases']} 个问题。相对每例最强简单对照，{s['proxy_5pct_wins']} 个代理目标改善至少 5%，其中 {s['wins_with_less_wire_and_no_extra_cross']} 个同时减少总传输字节且跨组字节不增加。CPU 编解码计时 {s.get('cpu_timed', 0)} 例，代理预测抓住了 {s.get('cpu_positive_recalled_by_proxy', 0)}/{s.get('cpu_positive', 0)} 个 CPU 区域耗时正例。"
        )
        lines.append(
            f"  其中不同程序有 {s.get('distinct_program_AB', 0)} 次实测，捕获 {s.get('distinct_program_AB_recalled', 0)}/{s.get('distinct_program_AB_positive', 0)} 个 CPU 正例。同一程序 A/A 共 {s.get('identical_program_AA', 0)} 次，其中 {s.get('identical_program_AA_positive', 0)} 次也出现了超过门槛的计时波动。"
        )
    if summary["example"]:
        e = summary["example"]
        lines.extend(
            [
                "",
                f"留出示例 {e['id']} 的逐 rank 输入为 {e['rows']}。相对 {e['reference']}，CPU 实际编码的总字节从 {e['wire'][0]} 到 {e['wire'][1]}，其中跨组从 {e['cross'][0]} 到 {e['cross'][1]}。这些字节由 CPU 内存中的序列化回放计数。",
            ]
        )
    lines.extend(
        [
            "",
            "CPU 计时覆盖选择、打包、解包与最终读者输出，脚本按同序评分，逐端口对拍独立全量排序。真实设备链路、算子启动和模型服务延迟需要目标硬件回放。",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output_prefix", type=Path)
    parser.add_argument(
        "--after-exit",
        action="store_true",
        help="sleep on the worker handle and publish the final report",
    )
    a = parser.parse_args()
    if a.after_exit:
        wait_end(a.run)
    status, rows = read_run(a.run)
    if a.after_exit and status["state"] in ("starting", "running"):
        status["state"] = "interrupted_after_last_checkpoint"
    s = metrics(rows)
    for suffix, data in (
        (".md", markdown(status, s)),
        (".json", json.dumps({"status": status, "results": s}, indent=2)),
    ):
        target = a.output_prefix.with_suffix(suffix)
        stage = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        stage.write_text(data, encoding="utf8")
        stage.replace(target)


if __name__ == "__main__":
    main()
