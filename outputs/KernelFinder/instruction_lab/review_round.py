"""Prepare public evidence for two DeepSeek reviewers and an Antigravity review."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess


TASKS = (
    ("deepseek-search", "DeepSeek · 搜索", "挑一个最可能改变选择的切分或硬件调度假设。给出可证伪的实验。"),
    ("deepseek-measurement", "DeepSeek · 测量", "判断停机证据和两组独立复核是否充分。给出一个排除计时噪声的实验。"),
    ("gemini", "Antigravity · Gemini", "独立复查小行数与大行数的选择差别。用三条解释结果、证据边界和下一次测量。"),
)


def packet(reports):
    lines = [
        "公开项目 BTXeplore/recursive-kernel-finder。",
        "以下是同机 CUDA Graph 数据。两个输出通过 FP64 对拍，带内存保护区和只读输入检查。"
        "统计单位是每段微秒，搜索结果仅覆盖本次候选。请只回复文字，无需读取或改动本机文件。",
    ]
    for report in reports:
        shape = report["shape"]
        selected = report["selected"]
        lines.append(f"{shape['row']}×{shape['feature']}，{report['device']}，最终选择 {selected}。"
                     f"状态 {report['status']}。")
        for wave in report["waves"]:
            screen = wave["screening"]["timings"]
            best = min(screen, key=lambda key: screen[key]["p50_us_per_launch"])
            lines.append(f"  {wave['family']}，{len(wave['attempted'])} 个新候选，"
                         f"对照 p50 {screen[wave['anchor']]['p50_us_per_launch']:.2f}，"
                         f"筛选最快 {best} {screen[best]['p50_us_per_launch']:.2f}，选择 {wave['selected']}。")
        if report.get("audit"):
            audit = report["audit"]
            gains = [round(c["median_gain"] * 100, 2) for c in audit["checks"]]
            lines.append(f"  两组最终留出复核收益（%）{gains}，通过={audit['confirmed']}。")
    return "\n".join(lines)


def ask(command, prompt, cwd, *, gemini):
    if gemini:
        message = {"event": "user", "message": {"content": prompt}}
        prompt = json.dumps(message, ensure_ascii=False) + "\n"
    try:
        result = subprocess.run(command, input=prompt, cwd=cwd, capture_output=True, encoding="utf-8",
                                errors="replace", timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return "调用未完成", []
    if result.returncode:
        status = "CLI 凭据待配置" if "MISSING_CREDENTIAL" in result.stderr else "CLI 返回失败"
        return status, []
    response = result.stdout.strip()
    if gemini:
        try:
            events = [json.loads(line) for line in response.splitlines() if line.startswith("{")]
        except json.JSONDecodeError:
            return "CLI 回复格式异常", []
        terminal = next((e.get("result", {}) for e in reversed(events) if e.get("event") == "result"), {})
        response = terminal.get("response", "") if terminal.get("status") == "SUCCESS" else ""
    return ("收到回复", [response[:2400]]) if response else ("等待可用回复", [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dsh", help="trusted DeepSeek Harness CLI executable")
    parser.add_argument("--agy", help="trusted Antigravity CLI executable")
    parser.add_argument("--gemini-conversation", help="ID of the dedicated existing Antigravity CLI conversation")
    args = parser.parse_args()
    if args.agy and not args.gemini_conversation:
        parser.error("--agy requires the dedicated --gemini-conversation")
    args.out.mkdir(parents=True, exist_ok=True)
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    shared = packet(reports)

    def review(task):
        name, reviewer, instruction = task
        prompt = f"{shared}\n\n{instruction}\n请用中文回复，至多三条。"
        (args.out / f"{name}.request.md").write_text(prompt + "\n", encoding="utf-8")
        status, notes = "请求已准备", []
        if name == "gemini" and args.agy:
            command = [args.agy, "--mode", "plan", "--conversation", args.gemini_conversation,
                       "--input-format", "stream-json", "--output-format", "stream-json"]
            status, notes = ask(command, prompt, args.out, gemini=True)
        elif name != "gemini" and args.dsh:
            command = [args.dsh, "headless", "--permission-mode", "read-only", "--approval-policy", "never", "-"]
            status, notes = ask(command, prompt, args.out, gemini=False)
        return {"reviewer": reviewer, "status": status, "notes": notes}

    with ThreadPoolExecutor(max_workers=len(TASKS)) as pool:
        reviews = list(pool.map(review, TASKS))
    (args.out / "reviews.json").write_text(json.dumps(reviews, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
