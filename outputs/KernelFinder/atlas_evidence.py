"""Embed measured records in the offline atlas, preserving the interactive case study."""
from html import escape
import json
import os
from pathlib import Path
from statistics import median
import tempfile
from urllib.parse import quote

from plan_selection import select


BEGIN = "<!-- kernel-finder:measured-begin -->"
END = "<!-- kernel-finder:measured-end -->"


def evidence_link(origin, file):
    url = quote(Path(os.path.relpath(file, origin.parent)).as_posix(), safe="/")
    return f'<a href="{escape(url, quote=True)}">逐轮记录 ↗</a>'


def hardware_card(path, atlas):
    if not path.exists():
        return "<p>当前实验目录还没有硬件探针记录。</p>"
    h = json.loads(path.read_text(encoding="utf-8"))
    spec, measured = h["reported"] or {}, h["measured"]
    parts = [f'<h3>{escape(spec.get("name", "当前设备"))}</h3>']
    if "l2_bytes" in spec:
        parts.append(f'<p>驱动报告 · {spec["sm_count"]} 个 SM · {spec["l2_bytes"]/2**20:g} MiB L2'
                     f' · 计算能力 {escape(spec["compute_capability"])}</p>')
    if measured.get("status") == "measured":
        empty = measured["empty_graph_node"]
        parts.append(f'<p>CUDA Event 实测 · 空核图节点中位 <b>{empty["median_us"]:.3f} µs</b></p>')
        parts.append('<table><thead><tr><th>复制工作集</th><th>有效读写带宽</th></tr></thead><tbody>')
        for item in measured["copy"]:
            parts.append(f'<tr><td>{item["working_set_bytes"]/2**20:g} MiB</td>'
                         f'<td>{item["effective_GB_s"]:.1f} GB/s</td></tr>')
        parts.append('</tbody></table><p>按读和写的总字节数计算，缓存命中也计入有效带宽。</p>')
    else:
        parts.append(f'<p>本机校准状态 · {escape(measured["status"])}</p>')
    counter = h.get("counters", {}).get("nvidia", {})
    if counter.get("values"):
        parts.append('<p>探针已采集逐核计数器，原始值与单位见记录。</p>')
    else:
        parts.append('<p>此记录没有逐核 DRAM 字节数和 L2 命中率。</p>')
    for vendor, title in (("amd", "AMD ROCm"), ("ascend", "华为昇腾")):
        platform = h.get("platforms", {}).get(vendor, {})
        tools = [name for name, loc in platform.get("tools", {}).items() if loc]
        parts.append(f'<p>{title} · 此次硬件校准未进行该平台的设备计时。'
                     + (f'发现工具 {escape(", ".join(tools))}。' if tools else '未发现对应工具。') + '</p>')
    parts.append(evidence_link(atlas, path))
    return "".join(parts)


def plan_label(candidate):
    return " ｜ ".join(" ".join(segment) for segment in candidate["segments"])


def result_card(path, atlas):
    record = json.loads(path.read_text(encoding="utf-8"))
    decision = select(record)
    candidates = record["candidates"]
    plan = candidates[decision["selected"]]
    shape = record["shape"]
    seeds = record["validation"]["seeds"]
    labels = {"uncontested": "只有一个可用方案，未作比较", "confirmed_against_baseline": "独立输入复核通过", "baseline_selected": "筛选选中基线",
              "awaiting_independent_seed": "待独立输入验证，保留基线", "retained_baseline": "复核未达门槛，保留基线"}
    title = {"generated-cuts-gemma":"Gemma 双归一化", "generated-cuts-centered":"居中门控"}.get(path.stem, path.stem)
    parts = [f'<h3>{escape(title)}</h3><p>{shape["row"]} 行 × {shape["feature"]} 维 · '
             f'{record["block"]} 线程块 · {len(candidates)} 个候选 · {len(seeds)} 组输入 · '
             f'每组 {record["rounds"]} 轮</p>',
             f'<p><b>{labels[decision["status"]]}</b> · 采用 <code>{escape(plan_label(plan))}</code></p>']
    if decision["confirmation"] and decision["nominated"] != decision["baseline"]:
        gains = "、".join(f'{x["median_gain_pct"]:+.1f}%' for x in decision["confirmation"])
        parts.append(f'<p>初选方案相对基线的独立输入配对收益 {gains}。基线 '
                     f'<code>{escape(plan_label(candidates[decision["baseline"]]))}</code>。</p>')
    rows = sorted(candidates.values(), key=lambda c: median(c["trials"][0]["samples_us"]))
    parts.append('<details><summary>查看每种切法的中位耗时</summary><div class="kf-scroll"><table><thead><tr>'
                 '<th>切分位置</th>' + "".join(f"<th>种子 {s}（µs）</th>" for s in seeds)
                 + '</tr></thead><tbody>')
    for candidate in rows:
        parts.append('<tr><td><code>' + escape(plan_label(candidate)) + '</code></td>' +
                     "".join(f'<td>{t["median_us"]:.2f}</td>' for t in candidate["trials"]) + '</tr>')
    parts.append('</tbody></table></div></details>' + evidence_link(atlas, path))
    return "".join(parts)


def refresh(atlas, state, results=None):
    original = atlas.read_text(encoding="utf-8-sig")
    if (original.count(BEGIN), original.count(END)) == (1, 1):
        left, rest = original.split(BEGIN)
        _, right = rest.split(END)
        original = left + right
    if BEGIN in original or END in original or original.lower().count("</body>") != 1:
        raise ValueError("unexpected atlas markup, could not locate the evidence section")
    files = sorted(state.glob("generated-cuts-*.json")) if results is None else results
    panels = {"hardware-profile": hardware_card(state / "hardware-profile.json", atlas),
              "generated-cuts": "".join(result_card(Path(f).resolve(), atlas) for f in files)
              or "<p>当前实验目录还没有自动生成的内核记录。</p>"}
    block = [BEGIN, """<style>.kf-evidence{min-width:0;line-height:1.55}.kf-evidence h3{margin:1em 0 .35em;font-size:1.1rem}
.kf-evidence p{margin:.55em 0}.kf-evidence details{margin:.8em 0}.kf-evidence summary{cursor:pointer}
.kf-evidence table{border-collapse:collapse;width:100%;font-size:.87rem}.kf-evidence th,.kf-evidence td{text-align:left;padding:.4em .65em;border-bottom:1px solid #8795a766}
.kf-scroll{overflow:auto}.kf-evidence a{display:inline-block;text-decoration:underline;margin:.4em 0}.kf-evidence code{overflow-wrap:anywhere}</style>"""]
    for name, contents in panels.items():
        block.append(f'<template id="kf-{name}"><div class="kf-evidence">{contents}</div></template>')
    block.append("""<script>
for (const id of ['hardware-profile','generated-cuts']) {
  const host = document.getElementById(id);
  if (host) host.replaceChildren(document.getElementById('kf-'+id).content.cloneNode(true));
}
</script>""")
    block.append(END)
    insert_at = original.lower().rindex("</body>")
    updated = original[:insert_at] + "\n".join(block) + original[insert_at:]
    with tempfile.NamedTemporaryFile(dir=atlas.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        tmp_path.write_text(updated, encoding="utf-8")
        tmp_path.replace(atlas)
    finally:
        tmp_path.unlink(missing_ok=True)
