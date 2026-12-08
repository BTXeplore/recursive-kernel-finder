"""Import the published FA3 compact interval trace. CPU only, Python standard library."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET


REVISION = "05382173690ec9cec31c343a4468da4645cd10a3"
FILENAME = "flash-attention-3-fwd-sm90-bf16-hdim128-b1s512h4.json"
SOURCE_SHA256 = "16c454a5d14b798dc27d0b29138d768d1b5e129fc4d86e6fc288e7f6428facd2"
COLORS = ("#325c96", "#577aad", "#b45632", "#9a4678", "#526c83", "#78588e",
          "#477b71", "#bc852b", "#8a601b", "#177c71")


def read_trace(path):
    raw = path.read_bytes()
    trace = json.loads(raw)
    if not isinstance(trace, dict) or trace.get("clock") != "anchor":
        raise ValueError("expected the compact anchor clock (nanoseconds)")
    if type(trace["span"]) is not int or trace["span"] <= 0:
        raise ValueError("expected a positive nanosecond axis span")
    scopes = {s["id"]: s for s in trace["scopes"]}
    if len(scopes) != len(trace["scopes"]):
        raise ValueError("duplicate stage ID")
    rows = [[] for _ in trace["lanes"]]
    for index, item in enumerate(trace["intervals"]):
        if not isinstance(item, list) or len(item) != 4 or any(type(x) is not int for x in item):
            raise ValueError(f"interval {index}: expected four integers")
        lane, stage, start, duration = item
        if not 0 <= lane < len(rows):
            raise ValueError(f"interval {index}: unknown lane index {lane}")
        if stage not in scopes:
            raise ValueError(f"interval {index}: unknown stage ID {stage}")
        if duration < 0:
            raise ValueError(f"interval {index}: negative duration {duration}")
        if start < 0 or start + duration > trace["span"]:
            raise ValueError(f"interval {index}: outside the declared time axis")
        rows[lane].append((start, start + duration, stage))
    return trace, rows, hashlib.sha256(raw).hexdigest()


def interval_stats(intervals):
    ordered = sorted(intervals)
    if not ordered:
        return dict(segments=0, sum_ns=0, union_ns=0, first_ns=None, last_ns=None, span_ns=None)
    first = right = ordered[0][0]
    total = covered = 0
    for start, end, _stage in ordered:
        total += end - start
        covered += max(0, end - max(start, right))
        right = max(right, end)
    return dict(segments=len(ordered), sum_ns=total, union_ns=covered,
                first_ns=first, last_ns=right, span_ns=right-first)


def summarize(trace, rows, digest):
    lanes = [dict(lane=i, **info, **interval_stats(row))
             for i, (info, row) in enumerate(zip(trace["lanes"], rows))]
    blocks = sorted({lane["block"] for lane in lanes if lane["segments"]})
    # Bind upstream provenance to the bytes, never to the local file name.
    source = {"sha256": digest, "upstream": None}
    if digest == SOURCE_SHA256:
        source["upstream"] = {"repository": "G-Watch/G-Watch.github.io", "commit": REVISION,
                              "path": "public/traces/" + FILENAME}
    return {
        "source": source, "kernel": trace["kernel"],
        "clock": trace["clock"], "unit": "ns", "declared_span_ns": trace["span"],
        "sampling": {k: trace[k] for k in ("sampledEvery", "laneRepeat", "totalThreads")},
        "launch": {k: trace[k] for k in ("grid", "block", "blockSize")},
        "declared_blocks": math.prod(trace["grid"]), "recorded_blocks": len(blocks),
        "recorded_block_ids": blocks, "recorded_lanes": sum(bool(row) for row in rows),
        "all_lanes": interval_stats(item for row in rows for item in row), "lanes": lanes,
    }


def draw(trace, rows, summary):
    """Keep source nanoseconds as the SVG rectangles' x and width coordinates."""
    def add(parent, tag, text=None, **attrs):
        attrs = {k.rstrip("_").replace("_", "-"): str(v) for k, v in attrs.items()}
        node = ET.SubElement(parent, tag, attrs)
        node.text = text
        return node

    scopes = {s["id"]: s for s in trace["scopes"]}
    roles = {}
    for scope in scopes.values():
        roles.setdefault(scope.get("role", "Stages"), []).append(scope)
    width, left, right, row_h = 1040, 91, 33, 12
    top = 92 + 19 * len(roles)
    plot_w, plot_h = width-left-right, row_h*len(rows)
    height = top + plot_h + 27
    svg = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "width": str(width),
                     "height": str(height), "viewBox": f"0 0 {width} {height}", "role": "img",
                     "aria-labelledby": "title desc", "font-family": "DejaVu Sans, Arial, sans-serif",
                     "font-size": "11", "fill": "#23354b"})
    title = "FlashAttention-3 forward · SM90 BF16" if summary["source"]["upstream"] else "Recorded phase intervals"
    add(svg, "title", title, id="title")
    add(svg, "desc", "One row per stored lane, grouped by block. Overlapping scopes occupy separate "
        "stripes in a row. Blank time has no recorded scope.", id="desc")
    add(svg, "rect", width=width, height=height, fill="white")
    add(svg, "text", title, x=12, y=26, font_size=20, font_weight="bold")
    subtitle = (f"{summary['recorded_lanes']} recorded lanes   ·   {summary['recorded_blocks']} recorded "
                f"blocks / {summary['declared_blocks']} in grid   ·   anchor clock, ns from trace origin")
    add(svg, "text", subtitle, x=12, y=46)
    colors = {sid: COLORS[j % len(COLORS)] for j, sid in enumerate(scopes)}
    cell = (width - 116) // max(map(len, roles.values()), default=1)
    for j, (role, phases) in enumerate(roles.items()):
        y = 59 + 19*j
        add(svg, "text", role, x=12, y=y+8, font_weight="bold")
        for k, scope in enumerate(phases):
            x = 116 + cell*k
            add(svg, "rect", x=x, y=y, width=13, height=8, fill=colors[scope["id"]])
            add(svg, "text", scope["label"], x=x+19, y=y+8)
    add(svg, "text", "Block", x=12, y=top-9)
    add(svg, "text", "Lane", x=52, y=top-9)
    order = sorted(range(len(rows)), key=lambda i: (trace["lanes"][i]["block"], i))
    previous = None
    for j, lane in enumerate(order):
        block = trace["lanes"][lane]["block"]
        y = top + j*row_h
        if block != previous:
            add(svg, "line", x1=9, x2=width-right, y1=y, y2=y, stroke="#c1cbd5")
            add(svg, "text", f"B{block}", x=12, y=y+10, font_size=10, font_weight="bold")
        add(svg, "text", str(lane), x=70, y=y+10, font_size=10, text_anchor="end")
        previous = block
    span = trace["span"]
    tick_ns = max(1, (span + 4999) // 5000) * 1000
    for t in [*range(0, span, tick_ns), span]:
        x = round(left + t*plot_w/span, 3)
        add(svg, "line", x1=x, x2=x, y1=top-4, y2=top+plot_h, stroke="#dbe2e8")
        for y in (top-9, top+plot_h+17):
            add(svg, "text", f"{t:,}", x=x, y=y, text_anchor="middle", font_size=10)
    bars = add(svg, "svg", x=left, y=top, width=plot_w, height=plot_h,
               viewBox=f"0 0 {span} {plot_h}", preserveAspectRatio="none")
    for j, lane in enumerate(order):
        group = add(bars, "g", id=f"lane-{lane}")
        # Longer intervals starting together occupy the upper stripe. A stripe
        # may be reused as soon as its preceding half-open interval has ended.
        ends, placed = [], []
        for start, end, stage in sorted(rows[lane], key=lambda e: (e[0], -e[1], e[2])):
            stripe = next((k for k, free_at in enumerate(ends) if free_at <= start), len(ends))
            if stripe == len(ends):
                ends.append(end)
            else:
                ends[stripe] = end
            placed.append((start, end, stage, stripe))
        band = (row_h-2) / max(1, len(ends))
        for start, end, stage, stripe in placed:
            y = j*row_h + 1 + stripe*band
            bar = add(group, "rect", x=start, y=f"{y:g}", width=end-start,
                      height=f"{band * 0.8:g}", fill=colors[stage], data_scope=stage)
            add(bar, "title", f"Lane {lane} · {scopes[stage]['label']} · {start}–{end} ns")
    return ET.tostring(svg, encoding="utf-8", xml_declaration=True) + b"\n"


def export(path, out):
    trace, rows, digest = read_trace(path)
    summary = summarize(trace, rows, digest)
    svg = draw(trace, rows, summary)
    summary["timeline_sha256"] = hashlib.sha256(svg).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as staging:
        tmp = Path(staging)
        (tmp / "timeline.svg").write_bytes(svg)
        (tmp / "summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
        (tmp / "timeline.svg").replace(out / "timeline.svg")
        (tmp / "summary.json").replace(out / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        export(args.input, args.out)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"xtrace import failed: {error}\n")
