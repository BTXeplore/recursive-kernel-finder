"""Build the offline interactive Recursive Megakernel Lab dashboard from live archived artifacts."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent


def _read_json(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_jsonl(path: Path):
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def extract_sass_functions(path: Path, wanted, max_lines=95):
    """Extract clean SASS instruction listings for selected stage symbols."""
    if not path.is_file():
        return {}
    out = {}
    current = None
    wanted_set = set(wanted)
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        sym = re.match(r"^\s*(stage_\d+_\d+):\s*$", line)
        if sym:
            name = sym.group(1)
            current = name if name in wanted_set else None
            if current is not None:
                out.setdefault(current, [])
            continue
        if re.match(r"^\s*\.section\s+", line):
            current = None
            continue
        if current is not None and re.match(r"^\s*/\*[\da-fA-F]+\*/", line):
            if "NOP;" in line:
                continue
            if len(out[current]) < max_lines:
                out[current].append(line.strip())
    return {k: "\n".join(v) for k, v in out.items()}


def _compact_pipeline_report(rep):
    if not rep:
        return None
    plans = []
    for key, cand in rep["candidates"].items():
        meds = [round(t["median_us"], 3) for t in cand["trials"]]
        cost = rep["plan_costs"][key]
        plans.append({
            "key": key,
            "kernels": cost["kernels"],
            "logical_io": cost["logical_io_elements"],
            "medians": meds,
            "best_med": meds[0],
            "is_baseline": key == rep["selection"]["baseline"],
            "is_selected": key == rep["selection"]["selected"],
        })
    plans.sort(key=lambda x: x["best_med"])

    scheds = []
    sm = rep.get("schedule_matrix")
    if sm:
        for label, item in sm["candidates"].items():
            m = item.get("static_sass", {})
            scheds.append({
                "label": label,
                "block": item["block"],
                "vector_io": item["vector_io"],
                "use_fma": item["use_fma"],
                "regs": m.get("registers"),
                "frame": m.get("frame_size_bytes", 0),
                "ldg128": m.get("static_ldg_128", 0),
                "ldg32": m.get("detailed_io", {}).get("LDG.32", 0),
                "stg128": m.get("static_stg_128", 0),
                "stg32": m.get("detailed_io", {}).get("STG.32", 0),
                "ffma": m.get("static_ffma", 0),
                "bar": m.get("static_bar", 0),
                "spills": m.get("static_local_spill_ops", 0),
                "medians": [round(t["median_us"], 3) for t in item["trials"]],
                "is_selected": label == sm["selected"],
            })
        scheds.sort(key=lambda x: x["medians"][0])

    return {
        "device": rep["device"],
        "arch": rep["architecture"],
        "shape": rep["shape"],
        "planner_mode": rep["planner_mode"],
        "block": rep["block"],
        "selection": rep["selection"],
        "lean": rep.get("lean_verification"),
        "ascend": rep.get("ascend_handoff_plan"),
        "plans": plans,
        "schedules": scheds,
        "schedule_summary": {
            "selected": sm["selected"],
            "baseline": sm["baseline"],
            "confirmed": sm["confirmed"],
            "confirmation": sm["confirmation"],
        } if sm else None,
        "sass_stages": rep.get("disassembly", {}).get("stages", {}),
    }


def collect_data():
    gemma_3840 = _compact_pipeline_report(_read_json(HERE / "evidence-3840-gemma" / "report.json"))
    moe_3840 = _compact_pipeline_report(_read_json(HERE / "evidence-3840-moe-gate" / "report.json"))
    fp4 = _read_json(HERE / "evidence-fp4-e2m1" / "report.json")
    loop_base = _read_json(HERE / "benchmarks" / "loop-depth-baseline" / "report.json")
    loop_512 = _read_json(HERE / "evidence-looped-gemma-tala" / "report.json")
    history = _read_jsonl(HERE / "benchmarks" / "bench_history.jsonl")

    arc = _read_json(HERE / "benchmarks" / "hf_arc_challenge_50.json")
    gsm = _read_json(HERE / "benchmarks" / "hf_gsm8k_30.json")

    sass_snippets = {
        "gemma_3840": extract_sass_functions(
            HERE / "evidence-3840-gemma" / "kernels.sass.txt",
            ["stage_0_4", "stage_4_5", "stage_0_5"],
            max_lines=85,
        ),
        "moe_3840": extract_sass_functions(
            HERE / "evidence-3840-moe-gate" / "kernels.sass.txt",
            ["stage_0_4", "stage_4_8", "stage_0_8"],
            max_lines=85,
        ),
        "fp4_e2m1": extract_sass_functions(
            HERE / "evidence-fp4-e2m1" / "kv_dot_fp4.sass.txt",
            ["stage_0_3", "stage_0_2", "stage_0_1"],
            max_lines=95,
        ),
        "geglu": extract_sass_functions(
            HERE / "benchmarks" / "loop-depth-baseline" / "dual-ptx-kernels" / "geglu" / "kernels.sass.txt",
            ["stage_0_4"],
            max_lines=85,
        ),
    }

    lean_files = {}
    for fname in (
        "TreewidthBenders.lean",
        "WholeModel80LCerts.lean",
        "SpatialCommGeometry.lean",
        "SpatialNoCCerts.lean",
        "MaxPlusPipeline.lean",
        "AlgebraicRewrite.lean",
        "EGraphRewriteCerts.lean",
        "AtlasPipelineCerts.lean",
        "ContractionPipeline.lean",
        "PipelineBounds.lean",
        "ContractionTiling.lean",
        "PrecisionLattice.lean",
        "PrecisionProjection.lean",
        "HardwareWitness.lean",
        "MeasuredWitnessCerts.lean",
        "JointFrontierCerts.lean",
        "FP4E2M1.lean",
        "GeneralizedVectorLayout.lean",
        "VectorLayout.lean",
    ):
        p = HERE / "lean" / fname
        if p.is_file():
            lean_files[fname] = p.read_text(encoding="utf-8")

    combinatorial = _read_json(HERE / "combinatorial-atlas.json")
    v2_showcase = _read_json(HERE / "v2-showcase.json")
    v3_v4_atlas = _read_json(HERE / "v3-v4-grand-atlas.json")
    for model in (v3_v4_atlas or {}).get("v3_whole_model_80l", []):
        model.pop("precision_runs", None)  # The dashboard displays the aggregate bounds.

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "gemma_3840": gemma_3840,
        "moe_3840": moe_3840,
        "fp4": fp4,
        "loop_base": loop_base,
        "loop_512": loop_512,
        "history": history[-20:],
        "combinatorial": combinatorial,
        "v2_showcase": v2_showcase,
        "v3_v4_atlas": v3_v4_atlas,
        "hf_samples": {
            "arc": {
                "count": arc["count"],
                "sha256": arc.get("content_sha256", "")[:16],
                "rows": arc["rows"][:6],
            } if arc else None,
            "gsm8k": {
                "count": gsm["count"],
                "sha256": gsm.get("content_sha256", "")[:16],
                "rows": gsm["rows"][:5],
            } if gsm else None,
        },
        "sass": sass_snippets,
        "lean": lean_files,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Recursive Kernel Finder · 巨核实验室交互可视化面板</title>
<style>
  :root {
    --bg: #0b1020;
    --bg2: #111831;
    --card: #161f3d;
    --card-hi: #1d284d;
    --border: #2a3763;
    --text: #eef2ff;
    --muted: #94a3c8;
    --blue: #60a5fa;
    --cyan: #22d3ee;
    --purple: #a78bfa;
    --green: #34d399;
    --amber: #fbbf24;
    --rose: #fb7185;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Cascadia Code", monospace;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
    background: radial-gradient(circle at 12% 8%, #172347 0%, var(--bg) 52%);
    color: var(--text);
    min-height: 100vh;
    line-height: 1.55;
  }
  .wrap { max-width: 1360px; margin: 0 auto; padding: 20px 24px 56px; }

  /* Header */
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 14px; padding: 18px 22px; border-radius: 16px;
    background: linear-gradient(135deg, rgba(28,40,78,0.92), rgba(18,25,50,0.92));
    border: 1px solid var(--border); box-shadow: 0 12px 32px rgba(0,0,0,0.35);
    margin-bottom: 18px;
  }
  .brand h1 { font-size: 21px; font-weight: 800; letter-spacing: 0.3px; display: flex; align-items: center; gap: 10px; }
  .pill {
    font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px;
    background: rgba(34,211,238,0.14); color: var(--cyan); border: 1px solid rgba(34,211,238,0.35);
  }
  .brand p { font-size: 13px; color: var(--muted); margin-top: 4px; }
  .controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .btn {
    border: 1px solid var(--border); background: var(--card); color: var(--text);
    padding: 8px 14px; border-radius: 10px; cursor: pointer; font-size: 13px; font-weight: 600;
    transition: all 0.16s ease; text-decoration: none; display: inline-flex; align-items: center; gap: 6px;
  }
  .btn:hover { border-color: var(--cyan); color: var(--cyan); transform: translateY(-1px); }
  .btn.active {
    background: linear-gradient(135deg, #2563eb, #7c3aed); border-color: transparent; color: #fff;
    box-shadow: 0 4px 16px rgba(99,102,241,0.4);
  }

  /* Nav Tabs */
  .tabs {
    display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 20px;
    background: rgba(17,24,49,0.8); padding: 8px; border-radius: 14px; border: 1px solid var(--border);
  }
  .tab {
    flex: 1; min-width: 150px; text-align: center; padding: 10px 14px; border-radius: 10px;
    border: 1px solid transparent; background: transparent; color: var(--muted);
    font-size: 13.5px; font-weight: 700; cursor: pointer; transition: all 0.15s;
  }
  .tab:hover { color: var(--text); background: rgba(255,255,255,0.04); }
  .tab.active {
    background: var(--card-hi); color: #fff; border-color: rgba(96,165,250,0.5);
    box-shadow: 0 4px 14px rgba(0,0,0,0.25);
  }

  .panel { display: none; animation: fadeIn 0.18s ease; }
  .panel.active { display: block; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }
  .search-controls { display:flex; flex-wrap:wrap; gap:12px; margin:12px 0; align-items:center }
  .search-controls label { display:flex; gap:8px; align-items:center; color:var(--muted) }
  .search-controls select { max-width:100%; color:var(--text); background:var(--card-hi); border:1px solid var(--border); border-radius:6px; padding:7px }
  .search-table { overflow-x:auto; margin-top:12px }
  .search-table table { min-width:730px; width:100%; border-collapse:collapse; text-align:left }
  .search-table th, .search-table td { padding:8px; border-bottom:1px solid var(--border); vertical-align:middle }
  .search-table th { color:var(--muted); font-size:12px }
  .search-table td:first-child { overflow-wrap:anywhere }
  .search-table tr.search-selected { background:rgba(96,165,250,0.10) }
  .search-plan { border:0; padding:0; background:none; color:var(--cyan); font:inherit; cursor:pointer; text-align:left }
  .search-meter { display:block; height:4px; margin-top:5px; border-radius:4px; background:var(--cyan) }
  .search-details { margin-top:16px; }
  .search-details p { margin:8px 0; white-space:pre-wrap }
  .search-summary { margin:9px 0; color:var(--muted); overflow-wrap:anywhere }

  /* Grid & Cards */
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin-bottom: 18px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 18px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px 20px; box-shadow: 0 6px 20px rgba(0,0,0,0.22);
  }
  .card h2 { font-size: 16px; font-weight: 700; margin-bottom: 10px; display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .card h3 { font-size: 14px; font-weight: 700; color: var(--cyan); margin: 12px 0 8px; }
  .kpi-label { font-size: 12px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi-val { font-size: 28px; font-weight: 800; margin: 6px 0 4px; background: linear-gradient(90deg, #fff, var(--cyan)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  .kpi-sub { font-size: 12.5px; color: var(--muted); }
  .kpi-sub strong { color: var(--green); }

  /* Analogy Banner */
  .analogy-box {
    display: none; background: linear-gradient(135deg, rgba(124,58,237,0.18), rgba(34,211,238,0.12));
    border: 1px solid rgba(167,139,250,0.45); border-radius: 12px; padding: 14px 16px; margin-bottom: 16px;
    font-size: 13.5px; color: #e9d5ff;
  }
  body.kitchen-mode .analogy-box { display: block; }
  .analogy-box b { color: #fde68a; }

  /* Bar Charts */
  .bar-row { display: grid; grid-template-columns: 185px 1fr 120px; align-items: center; gap: 10px; margin-bottom: 9px; font-size: 12.5px; }
  .bar-name { font-family: var(--mono); color: #dbeafe; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bar-track { background: rgba(255,255,255,0.06); height: 22px; border-radius: 6px; overflow: hidden; position: relative; }
  .bar-fill { height: 100%; border-radius: 6px; transition: width 0.35s ease; display: flex; align-items: center; padding-left: 8px; font-size: 11px; font-weight: 700; color: #0b1020; }
  .bar-fill.win { background: linear-gradient(90deg, #34d399, #22d3ee); }
  .bar-fill.fused { background: linear-gradient(90deg, #60a5fa, #a78bfa); color: #fff; }
  .bar-fill.base { background: linear-gradient(90deg, #fb7185, #f59e0b); }
  .bar-fill.norm { background: linear-gradient(90deg, #475569, #64748b); color: #fff; }
  .bar-val { text-align: right; font-family: var(--mono); color: var(--text); font-weight: 700; }

  /* Tables */
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid rgba(255,255,255,0.07); text-align: left; }
  th { color: var(--muted); font-weight: 700; font-size: 11.5px; background: rgba(255,255,255,0.03); }
  tr:hover td { background: rgba(96,165,250,0.06); }
  .mono { font-family: var(--mono); }
  .tag { display: inline-block; padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: 700; }
  .t-green { background: rgba(52,211,153,0.16); color: var(--green); }
  .t-blue { background: rgba(96,165,250,0.16); color: var(--blue); }
  .t-amber { background: rgba(251,191,36,0.16); color: var(--amber); }
  .t-purple { background: rgba(167,139,250,0.16); color: var(--purple); }
  .t-rose { background: rgba(251,113,133,0.16); color: var(--rose); }

  /* Code / SASS Viewer */
  .code-box {
    background: #080c18; border: 1px solid var(--border); border-radius: 10px;
    padding: 14px; font-family: var(--mono); font-size: 12px; line-height: 1.55;
    overflow: auto; max-height: 410px; white-space: pre; color: #cbd5e1;
  }
  .hl-io { color: #34d399; font-weight: 700; }
  .hl-prmt { color: #fbbf24; font-weight: 700; }
  .hl-fma { color: #60a5fa; font-weight: 700; }
  .hl-sync { color: #fb7185; font-weight: 700; }
  .hl-mufu { color: #c084fc; font-weight: 700; }

  /* Interactive E2M1 Playground */
  .nib-grid { display: grid; grid-template-columns: repeat(8, 1fr); gap: 8px; margin: 12px 0; }
  .nib-btn {
    padding: 10px 6px; border-radius: 8px; border: 1px solid var(--border); background: var(--bg2);
    color: var(--text); cursor: pointer; text-align: center; font-family: var(--mono); transition: all 0.14s;
  }
  .nib-btn:hover { border-color: var(--cyan); }
  .nib-btn.active { background: linear-gradient(135deg, #0ea5e9, #7c3aed); border-color: transparent; color: #fff; }
  .nib-btn .nb-bits { font-size: 12px; font-weight: 800; display: block; }
  .nib-btn .nb-val { font-size: 11px; color: var(--muted); }
  .nib-btn.active .nb-val { color: #f8fafc; }

  .sub-switch { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
  .sub-btn {
    padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border); background: var(--bg2);
    color: var(--muted); font-size: 12.5px; font-weight: 700; cursor: pointer;
  }
  .sub-btn.active { background: var(--blue); color: #0b1020; border-color: var(--blue); }

  .note { font-size: 12px; color: var(--muted); margin-top: 10px; border-left: 3px solid var(--amber); padding-left: 10px; }
  .hf-q { background: var(--bg2); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; margin-bottom: 10px; font-size: 13px; }
  .hf-q .q-meta { font-size: 11px; color: var(--cyan); font-family: var(--mono); margin-bottom: 4px; }
  .thermal-bar { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 8px; font-size: 13px; }
  .thermal-chip { background: rgba(52,211,153,0.12); border: 1px solid rgba(52,211,153,0.35); padding: 6px 12px; border-radius: 9px; color: #a7f3d0; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <h1>Recursive Kernel Finder · 巨核实验室 <span class="pill">SM89 实测 + Lean 4 + 昇腾 910C 规划</span></h1>
      <p id="metaLine">数学递归探索 → 巨核生成 → SASS 反汇编 → Looped-Gemma + TALA + FP4</p>
    </div>
    <div class="controls">
      <button class="btn" id="kitchenToggle" onclick="toggleKitchen()">🍳 切换：后厨比喻模式</button>
      <a class="btn" href="../kernel-atlas.html" target="_blank">🗺️ 打开旧版 4070Ti 缓存图谱</a>
    </div>
  </div>

  <div class="tabs">
    <button class="tab active" onclick="showTab('overview', this)">📊 总览 · 战报总控</button>
    <button class="tab" onclick="showTab('splits', this)">⚡ 3840 递归切分 & SASS</button>
    <button class="tab" onclick="showTab('fp4', this)">🧊 FP4 E2M1 (PRMT) 实验室</button>
    <button class="tab" onclick="showTab('loop', this)">🔁 Looped-Gemma + TALA & 榜单</button>
    <button class="tab" onclick="showTab('formal', this)">🛡️ 昇腾 910C 规划 & Lean 4</button>
    <button class="tab" onclick="showTab('combinatorial', this)">🧠 组合最优机 · 三芯片前沿 & 主战场</button>
    <button class="tab" id="searchTab" onclick="showTab('search', this)">搜索复盘</button>
  </div>

  <!-- TAB 1: OVERVIEW -->
  <section id="tab-overview" class="panel active">
    <div class="analogy-box">
      <b>🍳 米其林后厨总控室：</b> 左上角是咱们的“浓缩冻干块单手秒拆（FP4 PRMT）”战绩，右上角是“金牌动线规划师（3840 递归切分）”，左下角是“6人转4圈+墙上FP4白板（Looped-Gemma+TALA）”的智力成绩单，右下角是“小萝莉 4060 体检报告”——全程最高才 <b>55°C</b>！
    </div>
    <div class="grid-4" id="heroCards"></div>
    <div class="grid-2">
      <div class="card">
        <h2>🌡️ 笔记本 RTX 4060 温控护栏体检报告 <span class="tag t-green">温柔护卡 · 0 过热暂停</span></h2>
        <div id="thermalOverview"></div>
        <p class="note">所有实验均开启 <code>nvidia-smi</code> 实时温控（72–74°C 软限、80°C 硬停）与步间呼吸冷却，既能跑出真实统计显著性又不累着小显卡。</p>
      </div>
      <div class="card">
        <h2>🧭 四层确定性资产闭环（无 AI 也能推进）</h2>
        <table>
          <thead><tr><th>层级</th><th>核心模块</th><th>当前状态</th></tr></thead>
          <tbody>
            <tr><td>1. 数学递归规划</td><td class="mono">formula.py + planner.py (Bellman DP)</td><td><span class="tag t-green">O(N²·K) 已验证</span></td></tr>
            <tr><td>2. 底层巨核发射</td><td class="mono">ptx.py + fp4_e2m1.py + torch_bridge.py</td><td><span class="tag t-blue">3840+ / 128b / PRMT</span></td></tr>
            <tr><td>3. 反汇编与复核</td><td class="mono">evidence.py (nvdisasm) + plan_selection.py</td><td><span class="tag t-purple">3 独立种子 + 0 spill</span></td></tr>
            <tr><td>4. 形式化与跨卡</td><td class="mono">Lean 4.36.0 + targets.py (Ascend 910C)</td><td><span class="tag t-amber">零公理通过 · 待到卡</span></td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 2: 3840 RECURSIVE SPLITS & SASS -->
  <section id="tab-splits" class="panel">
    <div class="analogy-box">
      <b>🍳 动线规划师的惊人发现：</b> 在 724×3840 这么大份量的菜上，如果硬把 5 步或 8 步全塞一口锅（单核全融合），小操作台（32 MB L2 缓存）就被塞爆了！拆成<b>两口锅接力</b>（<code>stage_0_4/stage_4_5</code>）反而比一锅硬焖快 <b>14%</b>！
    </div>
    <div class="sub-switch">
      <button class="sub-btn active" onclick="renderSplitDataset('gemma_3840', this)">双 RMSNorm · 724×3840 (全枚举 16 方案)</button>
      <button class="sub-btn" onclick="renderSplitDataset('moe_3840', this)">8 等式 MoE 门控 · 724×3840 (Bellman-DP 128→16)</button>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2 id="splitChartTitle">切分方案耗时对比（三组独立种子中位数，µs）</h2>
        <div id="splitBars"></div>
        <p class="note">绿色为独立复核胜出方案；紫蓝为单核全融合；红橙为全拆分基线。所有方案均经过 FP64 + 64B 内存护栏校验。</p>
      </div>
      <div class="card">
        <h2>🎛️ 巨核调度矩阵（标量 vs 128-bit 向量化 vs FMA）</h2>
        <div id="schedTable"></div>
        <p class="note">注：表中 <code>LDG.128 / STG.128 / FFMA / BAR</code> 均为静态 SASS 编译指令数，动态 DRAM/L2 命中率需 Nsight Compute 计数器测定。</p>
      </div>
    </div>
    <div class="card">
      <h2>🔬 真实 SM89 SASS 反汇编浏览器 <span class="tag t-purple" id="sassBadge">nvdisasm 实录</span></h2>
      <div class="sub-switch" id="sassStageButtons"></div>
      <div class="code-box" id="sassCodeBox"></div>
    </div>
  </section>

  <!-- TAB 3: FP4 E2M1 PRMT LAB -->
  <section id="tab-fp4" class="panel">
    <div class="analogy-box">
      <b>🍳 浓缩冻干块 + 单手秒拆绝活：</b> 同样存 64K 个 Gemma-4 全局注意力 Token，FP32 要 134 MB、BF16 要 67 MB，而我们的 <b>E2M1 FP4 只要 21 MB——直接整批塞进 32 MB L2 小冰柜</b>！配合单周期 <code>PRMT</code> 指令零查表拆包，实测比 BF16 快 <b>3.785 倍</b>！
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>🚀 Gemma-4 全局头（head_dim=512, 64K 上下文）实测对比</h2>
        <div id="fp4Bars"></div>
        <div id="fp4Table"></div>
      </div>
      <div class="card">
        <h2>🎮 互动玩具：16 码字 E2M1 FP4 <code>PRMT</code> 位解码演练场</h2>
        <p style="font-size:12.5px;color:var(--muted);">点击任意 4-bit 编码（0000~1111），实时看 SM89 如何用一条 <code>prmt.b32</code> 从常量 <code>(0x03020100, 0x0c080604)</code> 零查表解出精确值（已由 Lean 4.36.0 证毕）：</p>
        <div class="nib-grid" id="nibGrid"></div>
        <div class="card" style="background:var(--bg2);padding:12px 14px;" id="nibDetail"></div>
      </div>
    </div>
    <div class="card">
      <h2>🔬 SM89 真实 SASS 实录：<code>stage_0_3</code>（E2M1 FP4 `PRMT` + `I2FP` + `FFMA`）</h2>
      <div class="code-box" id="fp4SassBox"></div>
    </div>
  </section>

  <!-- TAB 4: LOOPED GEMMA + TALA + HF BENCHMARKS -->
  <section id="tab-loop" class="panel">
    <div class="analogy-box">
      <b>🍳 6 人小班转 4 圈 + 墙上 FP4 白板：</b> 只雇 6 层厨师干出 24 层的深度！给墙上的共享底料白板（TALA Base KV）贴上 <b>E2M1 FP4 浓缩标签</b>后，备忘录体积暴降 <b>8.38 倍</b>，6 步连环推理全跳准确率竟然直接从 14% 飙到 <b>76.56%</b>！
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>🧠 多跳推理智力对比（300 步控制基线，6-hop 全跳准确率）</h2>
        <div id="loopAccBars"></div>
        <div id="loopMetricsTable"></div>
      </div>
      <div class="card">
        <h2>💾 8K BF16 KV Cache 压缩账本（6 层 × 4 轮 = 24 有效层）</h2>
        <div id="kvBars"></div>
        <h3>⚡ 零拷贝双递归 PTX 接入实测（dual_rmsnorm + GeGLU）</h3>
        <div id="ptxBridgeSummary"></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>📚 冻结 Hugging Face 考卷预览（ARC-Challenge 50 & GSM8K 30）</h2>
        <div class="sub-switch">
          <button class="sub-btn active" onclick="renderHF('arc', this)">ARC-Challenge (50 题)</button>
          <button class="sub-btn" onclick="renderHF('gsm8k', this)">GSM8K (30 题)</button>
        </div>
        <div id="hfPreview"></div>
      </div>
      <div class="card">
        <h2>📒 持续回归成绩档案（<code>bench_history.jsonl</code>）</h2>
        <div id="historyBox"></div>
      </div>
    </div>
  </section>

  <!-- TAB 5: ASCEND 910C & LEAN 4 -->
  <section id="tab-formal" class="panel">
    <div class="analogy-box">
      <b>🍳 提前给昇腾 910C 大厨房画好蓝图 + 请数学公证员盖章：</b> 虽然昇腾卡还没到（绝不伪造跑分！），但我们已经用同一套数学底座把 910C 的分块大小、双槽交接和 mode 2 同步号全算好了；所有坐标变换、反汇编证人、精度相变、收缩分块和 FP4 编解码都由 Lean 4.36.0 数学内核盖章零 `sorry` 通过！
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>🇨🇳 昇腾 910C 规划导出 <span class="tag t-amber">planning_only_no_ascend_npu</span></h2>
        <div id="ascendPlanBox"></div>
      </div>
      <div class="card">
        <h2>Lean 4.36.0 证明源码</h2>
        <div class="sub-switch" id="leanButtons"></div>
        <div class="code-box" id="leanCodeBox"></div>
      </div>
    </div>
  </section>

  <!-- TAB 6: COMBINATORIAL OPTIMALITY MACHINE & TENSTORRENT BATTLEFIELD -->
  <section id="tab-combinatorial" class="panel">
    <div class="analogy-box">
      <b>八个收缩算子的分块与精度搜索。</b> A* 用剩余误差预算给每个后缀计算流量下界。Lean 从各芯片的候选网格独立回放最优方案，并排除预算内更低的模型流量。
    </div>
    <div class="card">
      <h2>⚔️ 开源主战场永久收藏夹（一键直达）</h2>
      <div class="controls" style="margin-top:8px;">
        <a class="btn" href="https://github.com/BTXeplore/recursive-kernel-finder" target="_blank">🏠 BTXeplore / recursive-kernel-finder</a>
        <a class="btn" href="https://github.com/tenstorrent/tt-mlir/issues" target="_blank">🔥 Tenstorrent tt-mlir Issues</a>
        <a class="btn" href="https://github.com/tenstorrent/tt-metal/issues?q=is%3Aissue+is%3Aopen+label%3Abounty" target="_blank">💰 Tenstorrent tt-metal 悬赏榜</a>
        <a class="btn" href="https://docs.tenstorrent.com/" target="_blank">📘 Tenstorrent 官方架构文档</a>
        <a class="btn" href="https://github.com/wio1997/Domestic-Chip-Operators" target="_blank">🤝 团队仓库 Domestic-Chip-Operators</a>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>🎛️ 互动 λ 滑块：三芯片“不要脑子”联合量化-融合 Pareto 前沿</h2>
        <div class="sub-switch" id="chipSwitch">
          <button class="sub-btn active" onclick="renderJointChip('nvidia_sm89', this)">NVIDIA SM89 (48 KiB SMEM)</button>
          <button class="sub-btn" onclick="renderJointChip('ascend_910c', this)">华为昇腾 910C (256 KiB UB)</button>
          <button class="sub-btn" onclick="renderJointChip('tenstorrent_blackhole', this)">Tenstorrent Blackhole (1.5 MiB L1)</button>
        </div>
        <div style="margin:10px 0;padding:10px 12px;background:var(--bg2);border:1px solid var(--border);border-radius:10px;">
          <div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:6px;">
            <span>精度惩罚权重 <b>λ</b>（越左越狂飙速度，越右越保精度）</span>
            <span class="mono" style="color:var(--cyan)" id="lamReadout">λ = 1024</span>
          </div>
          <input type="range" id="lamSlider" min="0" max="5" step="1" value="2" style="width:100%;" oninput="updateLamSelection()">
          <div id="lamPickBox" style="margin-top:8px;font-size:13px;"></div>
        </div>
        <div id="jointFrontierTable"></div>
      </div>
      <div class="card">
        <h2>🧬 真实 RTX 4060 反汇编证人压缩 & Lean 4 永久剪枝</h2>
        <div id="witnessSummaryBox"></div>
        <h3>🚀 G42 Stage-2 零落盘收缩分块（T=4096, K=20480, N=24）</h3>
        <div id="g42Stage2Box"></div>
      </div>
    </div>
    <div class="card">
      <h2>八个收缩算子的最优模型流量</h2>
      <div id="bnbTableBox"></div>
      <p class="note">组合数是各算子前沿大小的乘积。误差预算使用整数代理分数。对偶间隙衡量下界与最优模型流量之间的距离。完整证明可在「形式化与跨卡」的 <code>AtlasPipelineCerts.lean</code> 中查看。</p>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>🌀 V2 轴 R：E-Graph 等价饱和 → Lean 4 零 TCB 重写证明</h2>
        <div id="egraphBox"></div>
      </div>
      <div class="card">
        <h2>⏱️ V2 轴 S：Max-Plus 双缓冲流水重叠（<code>bufs=2</code> vs <code>bufs=1</code>）</h2>
        <div id="maxplusBox"></div>
        <p class="note">注：周期数为基于校准字节与芯片峰值带宽/算力的 Max-Plus 解析流水线模型，与真机实测微秒区分标注。</p>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>80 层混合精度搜索与对偶证书（640 个算子）</h2>
        <div id="v3Box"></div>
      </div>
      <div class="card">
        <h2>🗺️ V4 轴 L & C：Blackhole 10×12 空间布局 & 32 卡 Galaxy 通信几何</h2>
        <div id="v4Box"></div>
      </div>
    </div>
  </section>

  <section id="tab-search" class="panel">
    <div class="analogy-box">每轮先用同一份数据测试所有候选。复核时换两份输入，和这一轮的现用方案逐次计时。只在两份数据都通过门槛时更新选择。</div>
    <div class="card">
      <h2>巨核搜索轨迹</h2>
      <div class="search-controls">
        <label>实验 <select id="searchRun"></select></label>
        <label>搜索轮次 <select id="searchWave"></select></label>
        <label>打开本地记录 <input id="searchFile" type="file" accept=".json,application/json"></label>
      </div>
      <p id="searchSummary" class="search-summary" aria-live="polite"></p>
      <div id="searchTable" class="search-table"></div>
      <div id="searchDetails" class="search-details" aria-live="polite"></div>
    </div>
    <div class="card search-details">
      <h2>模型评审</h2>
      <div id="searchReviews"></div>
      <p class="search-summary">候选晋级由同机样本决定。指令数量来自静态 SASS，动态访存与占用率需要计数器实测。</p>
    </div>
  </section>
</div>

<script>
const DATA = __DATA_JSON__;

function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function setupSearch() {
  const runs = [...(DATA.search || [])];
  const byId = id => document.getElementById(id);
  const runSelect = byId("searchRun");
  const waveSelect = byId("searchWave");
  const summary = byId("searchSummary");
  const tableBox = byId("searchTable");
  const detail = byId("searchDetails");
  const labels = {cut:"切分", cta:"CTA 大小", io:"读写与 FMA", reduction:"归约顺序"};
  const statuses = {running:"搜索中", frontier_unchanged:"最后两轮未晋级", neighborhood_finished:"本次候选已测完"};
  const pct = v => (v * 100).toFixed(2) + "%";
  const us = v => Number.isFinite(v) ? v.toFixed(2) + " µs" : "—";
  const add = (parent, tag, value) => {
    const el = document.createElement(tag);
    if (value !== undefined) el.textContent = value;
    parent.appendChild(el);
    return el;
  };
  function describe(run, wave, name) {
    detail.replaceChildren();
    add(detail, "h3", name);
    const candidate = run.candidates[name];
    const comparison = wave.comparisons[name];
    if (comparison) {
      for (const check of comparison.checks) {
        const records = wave.holdouts.find(r => r.seed === check.seed)?.timings;
        const base = records?.[wave.anchor];
        const trial = records?.[name];
        add(detail, "p", `种子 ${check.seed} · p50 ${us(base?.p50_us_per_launch)} → ${us(trial?.p50_us_per_launch)} · 配对中位收益 ${pct(check.median_gain)} · 更快轮次 ${pct(check.faster_fraction)} · p95 比值 ${check.p95_ratio.toFixed(3)}`);
      }
    } else {
      add(detail, "p", wave.screening.rejected[name] || (name === wave.anchor ? "本轮同机对照" : "本轮已筛选，尚未进入独立复核"));
    }
    for (const segment of candidate?.segments || []) {
      const sass = candidate.static_sass?.[segment.stage];
      const stats = sass ? ` · ${sass.registers} 寄存器 · ${sass.static_ldg_128} 条 LDG.128 · ${sass.static_bar} 条 BAR` : "";
      add(detail, "p", `${segment.stage} · 读 ${segment.reads.join("、")} · 写 ${segment.writes.join("、")}${stats}`);
    }
  }
  function renderWave() {
    tableBox.replaceChildren();
    detail.replaceChildren();
    const run = runs[runSelect.selectedIndex];
    const final = Boolean(run?.audit && waveSelect.selectedIndex === run.waves.length);
    const wave = final ? {
      anchor: run.initial, attempted: [run.audit.candidate], screening: run.audit.runs[0],
      holdouts: run.audit.runs, comparisons: {[run.audit.candidate]:run.audit}, selected: run.selected,
    } : run?.waves[waveSelect.selectedIndex];
    if (!wave) {
      summary.textContent = run ? "本轮正在生成首批候选。" : "打开 search.json 即可查看本机搜索结果。";
      return;
    }
    const count = run.waves.reduce((total, w) => total + w.attempted.length, 0);
    const audit = run.audit ? (run.audit.confirmed ? " · 最终独立复核通过" : " · 最终复核保留起始方案") : "";
    summary.textContent = `${run.shape.row} × ${run.shape.feature} · ${run.device} · ${count} 个候选 · ${statuses[run.status] || run.status}${audit}。当前选择 ${run.selected || wave.selected}。`;
    const table = add(tableBox, "table");
    const head = add(add(table, "thead"), "tr");
    const timingLabel = final ? `复核 ${wave.screening.seed}` : "筛选";
    for (const label of ["计划", timingLabel + " p50", timingLabel + " p95", "状态"]) add(head, "th", label);
    const body = add(table, "tbody");
    const timings = wave.screening.timings;
    const names = [wave.anchor, ...wave.attempted];
    const maxTime = Math.max(...Object.values(timings).map(t => t.p50_us_per_launch));
    for (const name of names) {
      const row = add(body, "tr");
      if (name === wave.selected) row.className = "search-selected";
      const button = add(add(row, "td"), "button", name);
      button.type = "button";
      button.className = "search-plan";
      button.addEventListener("click", () => describe(run, wave, name));
      const timing = timings[name];
      const elapsed = add(row, "td", us(timing?.p50_us_per_launch));
      if (timing && maxTime > 0) {
        const bar = add(elapsed, "span");
        bar.className = "search-meter";
        bar.style.width = pct(timing.p50_us_per_launch / maxTime);
        bar.setAttribute("aria-hidden", "true");
      }
      add(row, "td", us(timing?.p95_us_per_launch));
      const comparison = wave.comparisons[name];
      const status = name === wave.anchor ? "对照" : !timing ? "数值未通过"
        : comparison?.confirmed ? "复核通过" : comparison ? "复核未晋级" : "已筛选";
      add(row, "td", status);
    }
    describe(run, wave, wave.selected);
  }
  function updateWaves() {
    waveSelect.replaceChildren();
    const run = runs[runSelect.selectedIndex];
    for (const wave of run?.waves || []) add(waveSelect, "option", labels[wave.family] || wave.family);
    if (run?.audit) add(waveSelect, "option", "最终留出复核");
    waveSelect.disabled = !waveSelect.options.length;
    renderWave();
  }
  function addRun(run) {
    add(runSelect, "option", `${run.shape.row} × ${run.shape.feature}`);
    runSelect.disabled = false;
  }
  for (const run of runs) addRun(run);
  runSelect.disabled = !runs.length;
  runSelect.addEventListener("change", updateWaves);
  waveSelect.addEventListener("change", renderWave);
  byId("searchFile").addEventListener("change", async event => {
    const file = event.target.files[0];
    if (!file) return;
    try {
      const run = JSON.parse(await file.text());
      if (!run.shape || !Array.isArray(run.waves) || !run.candidates) throw new Error("缺少搜索字段");
      runs.push(run);
      addRun(run);
      runSelect.selectedIndex = runs.length - 1;
      updateWaves();
    } catch (error) {
      summary.textContent = "这个文件无法读取为搜索报告。" + error.message;
    } finally {
      event.target.value = "";
    }
  });
  const review = byId("searchReviews");
  const notes = DATA.search_reviews || [];
  if (!notes.length) add(review, "p", "暂无已收录的模型评审。");
  for (const item of notes) {
    add(review, "h3", item.reviewer + " · " + item.status);
    for (const note of item.notes || []) add(review, "p", note);
  }
  updateWaves();
  if (location.hash === "#search") showTab("search", byId("searchTab"));
}

function highlightSass(text) {
  return esc(text || "(无 SASS 文本)")
    .replace(/\b(LDG\.E\.128|STG\.E\.128|LDG\.E|STG\.E|LDL|STL)\b/g, '<span class="hl-io">$1</span>')
    .replace(/\b(PRMT|I2FP|SGXT)\b/g, '<span class="hl-prmt">$1</span>')
    .replace(/\b(FFMA|FMUL|FADD)\b/g, '<span class="hl-fma">$1</span>')
    .replace(/\b(BAR\.SYNC|BAR|SHFL\.BFLY|SHFL)\b/g, '<span class="hl-sync">$1</span>')
    .replace(/\b(MUFU\.[A-Z0-9]+)\b/g, '<span class="hl-mufu">$1</span>');
}

function toggleKitchen() {
  document.body.classList.toggle("kitchen-mode");
  const btn = document.getElementById("kitchenToggle");
  btn.classList.toggle("active");
  btn.textContent = document.body.classList.contains("kitchen-mode")
    ? "🔬 切换回：纯硬核工程模式" : "🍳 切换：后厨比喻模式";
}

function showTab(id, btn) {
  document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
  document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
  document.getElementById("tab-" + id).classList.add("active");
  btn.classList.add("active");
}

function renderOverview() {
  document.getElementById("metaLine").textContent =
    `本地实时数据生成于 ${DATA.generated_at} · 设备：${DATA.gemma_3840?.device || "RTX 4060 Laptop"} (${DATA.gemma_3840?.arch || "sm_89"})`;

  const fp4VsBf = DATA.fp4?.confirmation_fp4_vs_bf16?.[0];
  const fp4Med = DATA.fp4?.trials?.fp4_e2m1_prmt_kv?.[1]?.median_us;
  const gSel = DATA.gemma_3840?.selection;
  const gGain = gSel?.confirmation?.[0]?.median_gain_pct?.toFixed(2);
  const mGain = DATA.moe_3840?.selection?.confirmation?.[0]?.median_gain_pct?.toFixed(2);
  const lb = DATA.loop_base?.variants?.gemma_6L_4loop_tala_fp4base;
  const th = DATA.loop_base?.thermal_guard;

  document.getElementById("heroCards").innerHTML = `
    <div class="card">
      <div class="kpi-label">SM89 E2M1 FP4 (PRMT) · 64K KV</div>
      <div class="kpi-val">${fp4VsBf ? fp4VsBf.speedup_x + "×" : "-"}</div>
      <div class="kpi-sub">相对 BF16 实测提速（<strong>${fp4Med} µs</strong> vs 272.6 µs），有效带宽 <strong>294.9 GB/s</strong>，3 组种子 100% 胜率</div>
    </div>
    <div class="card">
      <div class="kpi-label">724×3840 递归切分发现</div>
      <div class="kpi-val">+${gGain}% / +${mGain}%</div>
      <div class="kpi-sub">双 RMSNorm 与 8 等式 Bellman-DP 均发现<strong>两段切分反超单核全融合</strong>（最高快 14.0%），0 局部溢出</div>
    </div>
    <div class="card">
      <div class="kpi-label">Looped-Gemma + TALA + FP4 Base</div>
      <div class="kpi-val">${lb ? (lb.scores.hop6.all_hops_acc * 100).toFixed(1) + "%" : "-"}</div>
      <div class="kpi-sub">6-hop 全跳准确率（单遍基线 8.9%），8K KV 压缩 <strong>${lb?.kv_cache_8k_bf16?.compression_vs_naive_shared_bank}×</strong>，loss 降至 ${lb?.avg_eval_loss}</div>
    </div>
    <div class="card">
      <div class="kpi-label">Lean 4 形式化 + 零拷贝 PTX</div>
      <div class="kpi-val">35 / 36 通过</div>
      <div class="kpi-sub">Lean 4.36.0 零公理证毕 <strong>FP4E2M1 + 广义向量布局 + 32 实测计划</strong>；48 次/步 PTX 零拷贝误差 ≤ 1.14e-5</div>
    </div>
  `;

  document.getElementById("thermalOverview").innerHTML = th ? `
    <div class="thermal-bar">
      <div class="thermal-chip">起始温度 <b>${th.start_temp_c}°C</b></div>
      <div class="thermal-chip">最高峰值 <b>${th.peak_temp_c}°C</b>（红线 ${th.thermal_limit_c}°C）</div>
      <div class="thermal-chip">峰值功耗 <b>${th.peak_power_w} W</b></div>
      <div class="thermal-chip">峰值显存 <b>${th.peak_vram_mib} / 8188 MiB</b></div>
    </div>
  ` : "<p>暂无温度记录</p>";
}

let currentSplitKey = "gemma_3840";
function renderSplitDataset(key, btn) {
  currentSplitKey = key;
  if (btn) {
    btn.parentElement.querySelectorAll(".sub-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
  }
  const ds = DATA[key];
  if (!ds) return;
  document.getElementById("splitChartTitle").textContent =
    `${key === "gemma_3840" ? "双 RMSNorm" : "8 等式 MoE 门控"} (${ds.shape.row}×${ds.shape.feature}, ${ds.planner_mode})`;

  const shown = ds.plans.slice(0, 7);
  const basePlan = ds.plans.find(p => p.is_baseline);
  if (basePlan && !shown.includes(basePlan)) shown.push(basePlan);
  const maxMs = Math.max(...shown.map(p => p.best_med));

  document.getElementById("splitBars").innerHTML = shown.map(p => {
    const pct = Math.max(8, (p.best_med / maxMs) * 100).toFixed(1);
    const cls = p.is_selected ? "win" : (p.is_baseline ? "base" : (p.kernels === 1 ? "fused" : "norm"));
    const badge = p.is_selected ? "★ 复核胜出" : (p.kernels === 1 ? "单核全融合" : (p.is_baseline ? "全拆分基线" : `${p.kernels} 核`));
    return `<div class="bar-row">
      <div class="bar-name" title="${p.key}">${p.key}</div>
      <div class="bar-track"><div class="bar-fill ${cls}" style="width:${pct}%">${badge}</div></div>
      <div class="bar-val">${p.medians[1]} µs</div>
    </div>`;
  }).join("");

  document.getElementById("schedTable").innerHTML = `
    <table>
      <thead><tr><th>调度</th><th>Block</th><th>Regs</th><th>LDG.128 / 32</th><th>STG.128 / 32</th><th>FFMA</th><th>3 种子中位 (µs)</th></tr></thead>
      <tbody>${ds.schedules.map(s => `
        <tr>
          <td class="mono">${s.label} ${s.is_selected ? '<span class="tag t-green">胜出</span>' : ''}</td>
          <td>${s.block}</td>
          <td>${s.regs}</td>
          <td class="mono">${s.ldg128} / ${s.ldg32}</td>
          <td class="mono">${s.stg128} / ${s.stg32}</td>
          <td>${s.ffma}</td>
          <td class="mono">${s.medians.join(" / ")}</td>
        </tr>`).join("")}
      </tbody>
    </table>
  `;

  const sassMap = DATA.sass[key] || {};
  const stages = Object.keys(sassMap);
  const btnBox = document.getElementById("sassStageButtons");
  btnBox.innerHTML = stages.map((st, i) =>
    `<button class="sub-btn ${i===0?'active':''}" onclick="showSass('${key}','${st}',this)">${st}</button>`
  ).join("");
  if (stages.length) showSass(key, stages[0], null);
}

function showSass(dsKey, stageName, btn) {
  if (btn) {
    btn.parentElement.querySelectorAll(".sub-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
  }
  const m = DATA[dsKey]?.sass_stages?.[stageName];
  document.getElementById("sassBadge").textContent = m
    ? `${stageName}: ${m.registers} regs · ${m.frame_size_bytes}B frame · ${m.static_ldg_128} LDG.128 · ${m.static_ffma} FFMA · ${m.static_bar} BAR`
    : stageName;
  document.getElementById("sassCodeBox").innerHTML = highlightSass(DATA.sass[dsKey]?.[stageName]);
}

const E2M1_TWOX = [0, 1, 2, 3, 4, 6, 8, 12];
function renderFP4() {
  const f = DATA.fp4;
  if (!f) return;
  const rows = [
    { id: "fp32_kv", label: "FP32 KV (2048 B/tok · 134 MB)", cls: "base" },
    { id: "bf16_kv", label: "BF16 KV (1024 B/tok · 67 MB)", cls: "fused" },
    { id: "fp4_e2m1_prmt_kv", label: "E2M1 FP4 PRMT (320 B/tok · 21 MB)", cls: "win" },
  ];
  const maxUs = Math.max(...rows.map(r => f.trials[r.id][1].median_us));
  document.getElementById("fp4Bars").innerHTML = rows.map(r => {
    const t = f.trials[r.id][1];
    const pct = Math.max(10, (t.median_us / maxUs) * 100).toFixed(1);
    return `<div class="bar-row" style="grid-template-columns:230px 1fr 130px;">
      <div class="bar-name">${r.label}</div>
      <div class="bar-track"><div class="bar-fill ${r.cls}" style="width:${pct}%">${t.effective_gb_s} GB/s</div></div>
      <div class="bar-val">${t.median_us} µs</div>
    </div>`;
  }).join("");

  document.getElementById("fp4Table").innerHTML = `
    <table>
      <thead><tr><th>格式</th><th>Regs</th><th>LDG.128</th><th>PRMT</th><th>FFMA</th><th>相对 FP32 误差 (L2)</th></tr></thead>
      <tbody>${rows.map(r => {
        const s = f.static_sass[r.id] || {};
        const t = f.trials[r.id][1];
        return `<tr>
          <td class="mono">${r.id}</td>
          <td>${s.registers ?? '-'}</td>
          <td>${s.static_ldg_128 ?? '-'}</td>
          <td>${s.opcodes?.PRMT ?? 0}</td>
          <td>${s.static_ffma ?? '-'}</td>
          <td class="mono">${t.rel_l2_err_vs_fp32_kv}</td>
        </tr>`;
      }).join("")}</tbody>
    </table>
  `;

  // Interactive 16-code playground
  const grid = document.getElementById("nibGrid");
  grid.innerHTML = Array.from({length: 16}, (_, code) => {
    const bits = code.toString(2).padStart(4, "0");
    const neg = code >= 8;
    const val = (neg ? -1 : 1) * (E2M1_TWOX[code % 8] * 0.5);
    const valStr = (neg && val === 0) ? "-0.0" : val.toFixed(1);
    return `<button class="nib-btn ${code===13?'active':''}" onclick="selectNib(${code}, this)">
      <span class="nb-bits">${bits}</span>
      <span class="nb-val">${valStr}</span>
    </button>`;
  }).join("");
  selectNib(13, null);

  document.getElementById("fp4SassBox").innerHTML = highlightSass(DATA.sass.fp4_e2m1?.stage_0_3);
}

function selectNib(code, btn) {
  if (btn) {
    document.querySelectorAll(".nib-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
  }
  const bits = code.toString(2).padStart(4, "0");
  const neg = code >= 8;
  const mag = code & 7;
  const twoX = E2M1_TWOX[mag];
  const val = (neg ? -1 : 1) * (twoX * 0.5);
  const srcConst = mag < 4 ? "C0 = 0x03020100" : "C1 = 0x0c080604";
  document.getElementById("nibDetail").innerHTML = `
    <div style="font-family:var(--mono);font-size:13px;">
      <div>输入 4-bit Nibble: <b style="color:var(--cyan)">0b${bits}</b> (十进制 ${code}) → 符号位 s=<b>${neg?1:0}</b>, 3-bit 幅值 mag=<b>${mag}</b></div>
      <div style="margin-top:6px;">① <code>prmt.b32 %r_u8, 0x03020100, 0x0c080604, ${mag}</code> → 从 <b>${srcConst}</b> 取字节得 <b style="color:var(--amber)">2×|x| = ${twoX}</b></div>
      <div style="margin-top:4px;">② <code>cvt.rn.f32.u32</code> + 符号位 XOR → <b style="color:var(--green)">${neg ? "-" : "+"}${twoX}.0f</b></div>
      <div style="margin-top:4px;">③ 整组 32 元素累加完毕后，统一乘 1 次 <code>half_scale (0.5 × scale)</code> → 还原为 <b style="color:#fff">${val.toFixed(1)} × scale</b></div>
    </div>
  `;
}

function renderLoop() {
  const lb = DATA.loop_base;
  if (!lb) return;
  const order = [
    "gemma_6L_1loop_baseline",
    "gemma_6L_4loop_naive_kv",
    "gemma_6L_4loop_tala",
    "gemma_6L_4loop_tala_fp4base",
  ];
  document.getElementById("loopAccBars").innerHTML = order.map(k => {
    const v = lb.variants[k];
    const acc = (v.scores.hop6.all_hops_acc * 100);
    const cls = k.includes("fp4") ? "win" : (k.includes("tala") ? "fused" : (k.includes("naive") ? "base" : "norm"));
    return `<div class="bar-row" style="grid-template-columns:220px 1fr 90px;">
      <div class="bar-name">${k}</div>
      <div class="bar-track"><div class="bar-fill ${cls}" style="width:${Math.max(8, acc).toFixed(1)}%">loss ${v.avg_eval_loss}</div></div>
      <div class="bar-val">${acc.toFixed(2)}%</div>
    </div>`;
  }).join("");

  document.getElementById("loopMetricsTable").innerHTML = `
    <table>
      <thead><tr><th>变体</th><th>参数量</th><th>深度</th><th>avg_loss</th><th>2-hop</th><th>4-hop</th><th>6-hop 全跳</th></tr></thead>
      <tbody>${order.map(k => {
        const v = lb.variants[k];
        return `<tr>
          <td class="mono">${k}</td>
          <td>${(v.params/1e6).toFixed(2)}M</td>
          <td>${v.effective_depth}</td>
          <td class="mono">${v.avg_eval_loss}</td>
          <td class="mono">${(v.scores.hop2.all_hops_acc*100).toFixed(1)}%</td>
          <td class="mono">${(v.scores.hop4.all_hops_acc*100).toFixed(1)}%</td>
          <td class="mono"><b>${(v.scores.hop6.all_hops_acc*100).toFixed(2)}%</b></td>
        </tr>`;
      }).join("")}</tbody>
    </table>
  `;

  const kvBase = lb.variants.gemma_6L_4loop_naive_kv.kv_cache_8k_bf16;
  const kvTala = lb.variants.gemma_6L_4loop_tala.kv_cache_8k_bf16;
  const kvFp4 = lb.variants.gemma_6L_4loop_tala_fp4base.kv_cache_8k_bf16;
  const kvRows = [
    { name: "朴素 6×4 循环 KV", mb: kvBase.looped_naive_kv_bytes / 1e6, cls: "base", tag: "1.00×" },
    { name: "TALA (逐轮 Stage)", mb: kvTala.tala_per_loop_stage_kv_bytes / 1e6, cls: "norm", tag: kvTala.compression_vs_naive_per_loop_stage + "×" },
    { name: "TALA (共享 Stage 槽)", mb: kvTala.tala_shared_bank_kv_bytes / 1e6, cls: "fused", tag: kvTala.compression_vs_naive_shared_bank + "×" },
    { name: "TALA + FP4 Base (共享槽)", mb: kvFp4.tala_shared_bank_kv_bytes / 1e6, cls: "win", tag: kvFp4.compression_vs_naive_shared_bank + "×" },
  ];
  const maxMb = kvRows[0].mb;
  document.getElementById("kvBars").innerHTML = kvRows.map(r => `
    <div class="bar-row" style="grid-template-columns:195px 1fr 90px;">
      <div class="bar-name">${r.name}</div>
      <div class="bar-track"><div class="bar-fill ${r.cls}" style="width:${Math.max(10, r.mb/maxMb*100).toFixed(1)}%">${r.tag}</div></div>
      <div class="bar-val">${r.mb.toFixed(2)} MB</div>
    </div>
  `).join("");

  const b512 = DATA.loop_512?.recursive_ptx_bridge;
  const bDual = lb.dual_recursive_ptx;
  document.getElementById("ptxBridgeSummary").innerHTML = `
    <p style="font-size:12.5px;color:var(--muted);margin-bottom:8px;">
      • <b>H=512 实测</b>（24 次 <code>dual_rmsnorm</code> 零拷贝）：相对 PyTorch Eager 端到端确认提速
      <b style="color:var(--green)">+${b512?.confirmation_vs_pytorch_eager?.recursive_ptx_fused?.[0]?.median_gain_pct}% / +${b512?.confirmation_vs_pytorch_eager?.recursive_ptx_fused?.[1]?.median_gain_pct}%</b>，误差 ≤ 1.24e-5，Top-1 100%。<br>
      • <b>H=256 双核实测</b>（24 次 <code>dual_rmsnorm</code> + 24 次 <code>GeGLU</code> = <b>48 次/前向</b>）：误差 ≤ <b>1.14e-5</b>，Top-1 100%；GeGLU 静态 SASS 仅 <b>26 regs / 4 LDG.128 / 2 STG.128 / 8 MUFU / 0 spill</b>。
    </p>
  `;

  renderHF("arc", null);
  document.getElementById("historyBox").innerHTML = `
    <table>
      <thead><tr><th>时间 (UTC)</th><th>测试套件</th><th>峰值温度</th><th>关键指标</th></tr></thead>
      <tbody>${(DATA.history || []).map(h => `
        <tr>
          <td class="mono">${(h.timestamp_utc || "").slice(0, 19).replace("T", " ")}</td>
          <td class="mono">${h.suite}</td>
          <td>${h.thermal_peak_c ?? '-'}°C</td>
          <td class="mono">${h.avg_eval_loss ? "FP4-TALA loss=" + h.avg_eval_loss.gemma_6L_4loop_tala_fp4base : JSON.stringify(h.accuracy ?? "")}</td>
        </tr>`).join("")}
      </tbody>
    </table>
  `;
}

function renderHF(kind, btn) {
  if (btn) {
    btn.parentElement.querySelectorAll(".sub-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
  }
  const box = document.getElementById("hfPreview");
  if (kind === "arc" && DATA.hf_samples.arc) {
    const a = DATA.hf_samples.arc;
    box.innerHTML = `<div class="note" style="margin:0 0 10px;">allenai/ai2_arc · ARC-Challenge test · 冻结 ${a.count} 题 · sha256:${a.sha256}…</div>` +
      a.rows.slice(0, 3).map(r => `<div class="hf-q">
        <div class="q-meta">ID: ${esc(r.id)} · 标准答案: ${esc(r.answerKey)}</div>
        <div>${esc(r.question)}</div>
      </div>`).join("");
  } else if (kind === "gsm8k" && DATA.hf_samples.gsm8k) {
    const g = DATA.hf_samples.gsm8k;
    box.innerHTML = `<div class="note" style="margin:0 0 10px;">openai/gsm8k · main test · 冻结 ${g.count} 题 · sha256:${g.sha256}…</div>` +
      g.rows.slice(0, 3).map((r, i) => `<div class="hf-q">
        <div class="q-meta">GSM8K #${i+1}</div>
        <div>${esc(r.question)}</div>
      </div>`).join("");
  }
}

function renderFormal() {
  const ascG = DATA.gemma_3840?.ascend;
  const ascM = DATA.moe_3840?.ascend;
  document.getElementById("ascendPlanBox").innerHTML = [ascG, ascM].filter(Boolean).map(a => `
    <div class="hf-q">
      <div class="q-meta">${a.target.name} (${a.target.arch}) · ${a.execution_status}</div>
      <div><b>Plan:</b> <span class="mono">${a.plan_key}</span> · 形状 ${a.shape.row}×${a.shape.feature}</div>
      <div><b>同步协议:</b> <span class="mono">${a.target.sync_protocol}</span> · AIV UB: ${(a.target.onchip_fast_bytes/1024)} KiB · L2: ${(a.target.l2_bytes/1048576)} MiB</div>
      <div><b>总逻辑访存:</b> ${(a.total_logical_io_bytes/1e6).toFixed(2)} MB · 推荐单核 tile 行数: <b>${a.stages[0]?.recommended_tile_rows}</b> (${a.stages[0]?.recommended_handoff_slots}-slot 交接)</div>
    </div>
  `).join("") + `<p class="note">严格遵守硬件诚实原则：当前无昇腾物理卡，仅导出确定性分块与 mode 2 同步规划；到卡后接入 AscendC / bisheng + llvm-objdump 即可复测。</p>`;

  const files = Object.keys(DATA.lean || {});
  const btnBox = document.getElementById("leanButtons");
  btnBox.innerHTML = files.map((f, i) =>
    `<button class="sub-btn ${i===0?'active':''}" onclick="showLean('${f}', this)">${f}</button>`
  ).join("");
  if (files.length) showLean(files[0], null);
}

function showLean(fname, btn) {
  if (btn) {
    btn.parentElement.querySelectorAll(".sub-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
  }
  document.getElementById("leanCodeBox").textContent = DATA.lean[fname] || "";
}

let CURRENT_CHIP = "nvidia_sm89";
const LAM_STEPS = [0, 64, 1024, 16384, 65536, 1048576];

function renderJointChip(chip, btn) {
  CURRENT_CHIP = chip;
  if (btn) {
    btn.parentElement.querySelectorAll(".sub-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
  }
  const rep = DATA.combinatorial?.joint_co_search?.[chip];
  if (!rep) return;
  const st = rep.stats;
  document.getElementById("jointFrontierTable").innerHTML = `
    <div class="note" style="margin:0 0 8px;">
      片上容量 <b>${(rep.target.onchip_fast_bytes/1024).toFixed(0)} KiB</b> · 并发 Tile 行数 <b>${rep.tile_rows}</b> ·
      Pareto 剪枝 <b>${st.pareto_pruned_states}</b> 状态 · 相变解锁 <b>${st.phase_transition_unlocks}</b> 次
    </div>
    <table>
      <thead><tr><th>切分 + 精度组合</th><th>核数</th><th>硬件代价</th><th>Hessian 误差</th></tr></thead>
      <tbody>${rep.frontier.map(p => `
        <tr data-plan-id="${esc(p.plan_id)}">
          <td class="mono">${esc(p.plan_id)}</td>
          <td>${p.kernels}</td>
          <td class="mono">${(p.hw_cost/1e6).toFixed(2)} MB</td>
          <td class="mono">${p.err}</td>
        </tr>`).join("")}
      </tbody>
    </table>`;
  updateLamSelection();
}

function updateLamSelection() {
  const rep = DATA.combinatorial?.joint_co_search?.[CURRENT_CHIP];
  if (!rep) return;
  const idx = Number(document.getElementById("lamSlider").value);
  const lam = LAM_STEPS[idx] ?? 1024;
  document.getElementById("lamReadout").textContent = "λ = " + lam.toLocaleString();
  const best = rep.frontier.reduce((a, b) =>
    (b.hw_cost + lam * b.err) < (a.hw_cost + lam * a.err) ? b : a
  );
  document.getElementById("lamPickBox").innerHTML = `
    自动选中最优解：<span class="tag t-green mono">${esc(best.plan_id)}</span>
    （<b>${best.kernels} 核</b> · 代价 <b>${(best.hw_cost/1e6).toFixed(2)} MB</b> · 误差 <b>${best.err}</b>）`;
  document.querySelectorAll("#jointFrontierTable tr[data-plan-id]").forEach(tr => {
    tr.style.background = tr.getAttribute("data-plan-id") === best.plan_id ? "rgba(52,211,153,0.14)" : "";
  });
}

function renderCombinatorial() {
  const comb = DATA.combinatorial;
  if (!comb) return;
  renderJointChip("nvidia_sm89", null);

  const ws = comb.witness_store;
  const prunedList = Object.entries(ws.prune_certificates || {}).map(([k, c]) =>
    `<tr><td class="mono">${esc(k.split("|").slice(1,3).join(" · "))}</td><td><span class="tag t-purple">${esc(c.kind)}</span></td><td class="mono" style="font-size:11px;">${esc(c.detail)}</td></tr>`
  ).join("");
  document.getElementById("witnessSummaryBox").innerHTML = `
    <div class="hf-q">
      <div class="q-meta">RTX 4060 真实 SASS 语料 → Lean 4 压缩证人库</div>
      <div>原始反汇编 <b>${ws.stats.raw_disasm_bytes_ingested.toLocaleString()} B</b> → 压缩证人 <b>${ws.stats.compressed_witness_bytes.toLocaleString()} B</b>（压缩比 <b style="color:var(--green)">${ws.stats.compression_ratio}×</b>）</div>
      <div>自动 Pareto 永久剪枝：<b style="color:var(--cyan)">${ws.stats.pruned_pareto} / ${Object.keys(ws.witnesses).length}</b> 套调度（已由 <code>MeasuredWitnessCerts.lean</code> 零 sorry 证毕）</div>
    </div>
    <table><thead><tr><th>被剪调度</th><th>证书</th><th>静态 SASS 支配证据</th></tr></thead><tbody>${prunedList}</tbody></table>`;

  const g42 = comb.g42_stage2;
  document.getElementById("g42Stage2Box").innerHTML = `
    <div class="note" style="margin:4px 0 8px;">CPU K-分块零落盘参考精度对拍 FP64 最大绝对误差：<b style="color:var(--green)">${g42.parity_max_abs_err_vs_fp64.toExponential(3)}</b>（≤ 2e-5）· 已生成 <code>${esc(g42.triton_kernel_file)}</code></div>
    <table>
      <thead><tr><th>芯片</th><th>精确 BF16×FP32 最优 Tile</th><th>流量 vs Stage-1</th><th>量化极限 vs Stage-1</th></tr></thead>
      <tbody>${Object.entries(g42.chips).map(([chip, c]) => {
        const t = c.exact_bf16_fp32.tile;
        const q = c.best_quantized;
        return `<tr>
          <td class="mono">${esc(chip)}</td>
          <td class="mono">(${t.tm}, ${t.tn}, ${t.tk})</td>
          <td><span class="tag t-green">${c.stage2_exact_vs_stage1_reduction}×</span> (${(c.exact_bf16_fp32.traffic_bytes/1e6).toFixed(1)} MB)</td>
          <td><span class="tag t-blue">${c.stage2_quant_vs_stage1_reduction}×</span> (${esc(q.dtype_a)}×${esc(q.dtype_b)})</td>
        </tr>`;
      }).join("")}</tbody>
    </table>`;

  const bnb = comb.exact_pipeline_bnb;
  document.getElementById("bnbTableBox").innerHTML = `
    <table>
      <thead><tr><th>芯片目标</th><th>前沿组合数</th><th>A* 展开节点</th><th>方案误差 / 预算</th><th>最优模型流量</th><th>对偶下界</th><th>对偶间隙</th><th>Lean 定理</th></tr></thead>
      <tbody>${Object.entries(bnb).map(([chip, item]) => {
        const b = item.branch_and_bound;
        const d = item.lagrangian_dual;
        return `<tr>
          <td class="mono"><b>${esc(chip)}</b></td>
          <td class="mono">${b.stats.raw_combinatorial_space.toLocaleString()}</td>
          <td class="mono">${b.stats.nodes_expanded.toLocaleString()}</td>
          <td class="mono">${b.optimal_err} / ${b.error_budget}</td>
          <td class="mono"><b>${(b.optimal_cost/1e6).toFixed(1)} MB</b></td>
          <td class="mono">${(d.dual_lower_bound/1e6).toFixed(1)} MB</td>
          <td><span class="tag t-blue">${d.certified_duality_gap_pct.toFixed(4)}%</span></td>
          <td class="mono">${esc(item.lean_theorem || "—")}</td>
        </tr>`;
      }).join("")}</tbody>
    </table>`;

  const v2 = DATA.v2_showcase;
  if (v2) {
    document.getElementById("egraphBox").innerHTML = (v2.egraph_rewrites || []).map(item => `
      <div class="hf-q">
        <div class="q-meta">${esc(item.title)} · 降本 <b style="color:var(--green)">-${item.cost_reduction_pct}%</b> · ${item.trace_steps} 步轨迹（探索 ${item.eclass_states_explored} 等价态）</div>
        <div class="mono" style="font-size:11.5px;color:var(--muted);">前：${esc(item.before)}</div>
        <div class="mono" style="font-size:11.5px;color:var(--cyan);margin-top:3px;">后：${esc(item.after)}</div>
        <div class="mono" style="font-size:11px;margin-top:4px;color:var(--green);">✓ ${esc(item.lean_theorem)}（Lean 4.36.0 零 sorry 验真）</div>
      </div>`).join("");

    document.getElementById("maxplusBox").innerHTML = `
      <table>
        <thead><tr><th>芯片 · 算子</th><th>胜出模式</th><th>双缓冲加速</th><th>bufs=1 周期</th><th>bufs=2 周期</th></tr></thead>
        <tbody>${(v2.maxplus_schedules || []).map(m => {
          const s = m.best_serial_buf1;
          const d = m.best_double_buf2;
          return `<tr>
            <td class="mono">${esc(m.target.replace("tenstorrent_","tt_"))} · ${esc(m.op)}</td>
            <td><span class="tag ${m.winner_bufs===2?'t-green':'t-amber'}">bufs=${m.winner_bufs}</span></td>
            <td class="mono"><b>${m.double_vs_serial_cycle_speedup}×</b></td>
            <td class="mono">${s ? s.total_cycles.toLocaleString() : "—"}</td>
            <td class="mono">${d ? d.total_cycles.toLocaleString() : "—"}</td>
          </tr>`;
        }).join("")}</tbody>
      </table>`;
  }

  const v34 = DATA.v3_v4_atlas;
  if (v34) {
    document.getElementById("v3Box").innerHTML = `
      <table>
        <thead><tr><th>芯片目标</th><th>空间规模</th><th>80 层总流量</th><th>Lean 对偶下界</th><th>对偶间隙</th><th>自动位宽 (L0/中/L79)</th></tr></thead>
        <tbody>${(v34.v3_whole_model_80l || []).map(c => {
          const bp = c.auto_layer_bit_profile;
          return `<tr>
            <td class="mono">${esc(c.target.replace("tenstorrent_","tt_"))}</td>
            <td class="mono">10<sup>${c.log10_combinatorial_space}</sup></td>
            <td class="mono"><b>${(c.primal_cost_bytes/1e9).toFixed(2)} GB</b></td>
            <td class="mono">${(c.dual_lower_bound_bytes/1e9).toFixed(2)} GB</td>
            <td><span class="tag t-green">${c.certified_duality_gap_pct.toFixed(4)}%</span></td>
            <td class="mono">${bp.layer_0_avg_bits} / ${bp.layer_mid_avg_bits} / ${bp.layer_last_avg_bits}</td>
          </tr>`;
        }).join("")}</tbody>
      </table>
      <p class="note">层敏感度按位置取 4、2、1。<code>WholeModel80LCerts.lean</code> 核验导出表的可行方案与对偶下界。</p>`;

    const s16 = v34.v4_spatial_layout_16c;
    document.getElementById("v4Box").innerHTML = `
      <div class="hf-q">
        <div class="q-meta">Tenstorrent Blackhole 10×12 Tensix 空间布局（16 核 Sharded）</div>
        <div>最优 <code>${esc(s16.best_layout.layout)}</code>：凸包半周长 <b>${s16.best_layout.bbox_half_perim_hops} 跳</b>（分散对照 ${s16.scattered_baseline.bbox_half_perim_hops} 跳 → 缩减 <b style="color:var(--green)">${s16.span_reduction_vs_scattered}×</b>）· 双射无越界已由 <code>SpatialNoCCerts.lean</code> 证毕</div>
      </div>
      <table>
        <thead><tr><th>多卡集群拓扑</th><th>1D Ring 跳数</th><th>2D Mesh 跳数</th><th>跳数压缩</th><th>解析耗时加速</th></tr></thead>
        <tbody>${(v34.v4_multichip_comm || []).map(r => `<tr>
          <td class="mono">${esc(r.topology)}</td>
          <td class="mono">${r.ring_latency_steps}</td>
          <td class="mono"><b>${r.mesh2d_latency_steps}</b></td>
          <td><span class="tag t-cyan">${r.hop_reduction}×</span></td>
          <td><span class="tag t-green">${r.est_speedup}×</span></td>
        </tr>`).join("")}</tbody>
      </table>`;
  }
}

renderOverview();
renderSplitDataset("gemma_3840", null);
renderFP4();
renderLoop();
renderFormal();
renderCombinatorial();
setupSearch();
</script>
</body>
</html>
"""


def build(out_path: Path = HERE / "dashboard.html", search_reports=None, reviews=None):
    payload = collect_data()
    if search_reports is None:
        search_reports = sorted((HERE / "search-runs").glob("rows-*.json"))
    payload["search"] = [_read_json(path) for path in search_reports]
    if any(not report or not {"shape", "waves", "candidates"} <= report.keys() for report in payload["search"]):
        raise ValueError("each search report must contain shape, waves, and candidates")
    payload["search_reviews"] = _read_json(reviews) if reviews else []
    serialized = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__DATA_JSON__", serialized)
    out_path.write_text(html, encoding="utf-8", newline="\n")
    return out_path, len(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "dashboard.html")
    parser.add_argument("--search-report", type=Path, action="append")
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    path, size = build(args.out, args.search_report, args.reviews)
    print(f"Built {path} ({size:,} bytes)")
