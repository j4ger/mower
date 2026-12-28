"""Render the V4.4 3x2 Crossed Scaling Law & 4-Axis Exam Interactive HTML Report."""
import json
import os
import sys

RESULTS_DIR = "/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch/v44_results"
OUT_HTML = os.path.join(
    os.environ.get("ORCA_CHAT_SCRATCH_DIR", RESULTS_DIR),
    "v44-scaling-law-3x2-matrix.html",
)

ORDER = [
    ("perceiver_dense_small", "Perceiver-Dense", "Small", "dense", "#60a5fa"),
    ("perceiver_condmoe_small", "Perceiver-CondMoE", "Small", "condmoe", "#34d399"),
    ("loop_condmoe_small", "Loop-CondMoE", "Small", "loop", "#f59e0b"),
    ("perceiver_dense_large", "Perceiver-Dense", "Large", "dense", "#2563eb"),
    ("perceiver_condmoe_large", "Perceiver-CondMoE", "Large", "condmoe", "#10b981"),
    ("loop_condmoe_large", "Loop-CondMoE", "Large", "loop", "#d97706"),
]

STAGE_SHORT = {
    "main_00-11": "0-11", "main_01-07": "1-7", "main_01-10": "1-10", "main_01-12": "1-12",
    "main_02-02": "2-2", "main_02-04": "2-4", "main_02-06": "2-6", "main_02-08": "2-8", "main_02-10": "2-10",
    "main_03-01": "3-1", "main_03-02": "3-2", "main_03-04": "3-4", "main_03-06": "3-6", "main_03-08": "3-8★",
    "main_04-02": "4-2", "main_04-04": "4-4★", "main_04-06": "4-6", "main_04-08": "4-8", "main_04-10": "4-10",
    "main_05-01": "5-1", "main_05-03": "5-3", "main_05-06": "5-6★", "main_05-08": "5-8", "main_05-10": "5-10",
    "main_06-02": "6-2", "main_06-05": "6-5★", "main_06-07": "6-7", "main_06-10": "6-10",
    "wk_melee_5": "CE-5", "wk_melee_6": "CE-6★", "wk_kc_5": "LS-5", "wk_kc_6": "LS-6",
    "wk_toxic_4": "AP-4", "wk_toxic_5": "AP-5★", "wk_armor_4": "SK-4", "wk_armor_5": "SK-5★",
    "wk_fly_4": "CA-4", "wk_fly_5": "CA-5★",
}


def compact_replay(rep: dict, max_frames: int = 120) -> dict:
    frames = rep.get("frames", [])
    if len(frames) > max_frames:
        step = len(frames) / max_frames
        frames = [frames[min(len(frames) - 1, int(i * step))] for i in range(max_frames - 1)] + [frames[-1]]
    # Compact tile grid to single-char codes: F=forbidden, W=wall(ranged), R=road(melee), S=start, E=end, X=other
    tile_rows = []
    for row in rep["tiles"]:
        s = []
        for t in row:
            k, b = t["k"], t["b"]
            if k == "tile_start" or k == "tile_flystart": s.append("S")
            elif k == "tile_end": s.append("E")
            elif b == "MELEE": s.append("M")
            elif b == "RANGED": s.append("H")
            elif b == "ALL": s.append("A")
            else: s.append(".")
        tile_rows.append("".join(s))
    return {
        "stage": rep["stage"], "code": rep["code"], "rows": rep["rows"], "cols": rep["cols"],
        "tiles": tile_rows, "res": rep["result"], "life": rep["life"], "maxLife": rep["maxLife"],
        "kills": rep["kills"], "total": rep["totalEnemies"],
        "dep": rep["deploys"], "sOn": rep["skillOnCasts"], "sOff": rep["skillOffCasts"], "ret": rep["retreats"],
        "frames": frames,
    }


def main():
    models = []
    replays = []
    for tag, arch_label, scale_label, arch_key, color in ORDER:
        mp = os.path.join(RESULTS_DIR, tag, "metrics.json")
        if not os.path.exists(mp):
            print(f"MISSING: {mp}", file=sys.stderr)
            sys.exit(1)
        hist = json.load(open(mp))
        fin = hist[-1]
        peak_umap_ret = max(r["eval_unseen_maps"]["avg_return"] for r in hist)
        peak_umap_win = max(r["eval_unseen_maps"]["win_rate"] for r in hist)
        peak_umap_3s = max(r["eval_unseen_maps"]["three_star_rate"] for r in hist)
        peak_2x0_kill = max(r["eval_double_unseen"]["avg_kills_ratio"] for r in hist)
        peak_low_kill = max(r["eval_low_rarity"]["avg_kills_ratio"] for r in hist)

        models.append({
            "tag": tag,
            "arch_label": arch_label,
            "scale_label": scale_label,
            "arch_key": arch_key,
            "color": color,
            "params_m": fin["params_m"],
            "elapsed_min": round(fin["elapsed_s"] / 60.0, 1),
            "ms_step": fin["eval_seen"]["ms_per_step"],
            "vloss": fin.get("vloss", 0),
            "ev": fin.get("explained_var", 0),
            "seen": fin["eval_seen"],
            "umap": fin["eval_unseen_maps"],
            "d2x0": fin["eval_double_unseen"],
            "low": fin["eval_low_rarity"],
            "peak_umap_ret": round(peak_umap_ret, 2),
            "peak_umap_win": round(peak_umap_win * 100, 1),
            "peak_umap_3s": round(peak_umap_3s * 100, 1),
            "peak_2x0_kill": round(peak_2x0_kill * 100, 1),
            "peak_low_kill": round(peak_low_kill * 100, 1),
            "ttc": fin.get("test_time_scaling"),
            "curve": [
                {
                    "upd": r["update"],
                    "seen_3s": round(r["eval_seen"]["three_star_rate"] * 100, 1),
                    "seen_win": round(r["eval_seen"]["win_rate"] * 100, 1),
                    "seen_ret": round(r["eval_seen"]["avg_return"], 2),
                    "umap_ret": round(r["eval_unseen_maps"]["avg_return"], 2),
                    "d2x0_kill": round(r["eval_double_unseen"]["avg_kills_ratio"] * 100, 1),
                    "low_kill": round(r["eval_low_rarity"]["avg_kills_ratio"] * 100, 1),
                    "vloss": r.get("vloss", 0),
                    "ev": r.get("explained_var", 0),
                }
                for r in hist
            ],
        })

    # Pick 6 best/most informative replays across models (staying well under 512KB!)
    cand_reps = []
    for tag, arch_label, scale_label, _, _ in ORDER:
        for kind, kind_lbl in [("double0shot", "双零样本"), ("lowrarity", "纯3★-4★低星")]:
            for sid in ["main_03-08", "wk_melee_6", "wk_fly_5"]:
                rp = os.path.join(RESULTS_DIR, tag, f"replay_{kind}_{sid}.json")
                if os.path.exists(rp):
                    raw = json.load(open(rp))
                    kr = raw["kills"] / max(1, raw["totalEnemies"])
                    cand_reps.append((kr, f"{arch_label} ({scale_label}) · {kind_lbl} · {raw['code']}", raw))
    # Select top 4 highest-kill replays covering both Large & Small and both Double-0Shot & Low-Rarity
    cand_reps.sort(key=lambda x: -x[0])
    chosen_reps = []
    seen_labels = set()
    for kr, lbl, raw in cand_reps:
        if len(chosen_reps) >= 4:
            break
        key = lbl.split(" · ")[0] + lbl.split(" · ")[1]
        if key in seen_labels and len(chosen_reps) < 3:
            continue
        seen_labels.add(key)
        c = compact_replay(raw, max_frames=90)
        c["title"] = f"{lbl} ({raw['kills']}/{raw['totalEnemies']} 击杀, {raw['skillOnCasts']}次技能)"
        chosen_reps.append(c)

    seen_stages = list(models[0]["seen"]["per_stage"].keys())
    unseen_stages = list(models[0]["umap"]["per_stage"].keys())

    payload = {
        "models": models,
        "seen_stages": seen_stages,
        "unseen_stages": unseen_stages,
        "stage_short": STAGE_SHORT,
        "replays": chosen_reps,
        "slap_baseline": {"seen_win": 23.3, "seen_3s": 20.0, "seen_kill": 36.5, "umap_win": 0.0, "d2x0_kill": 8.2, "low_kill": 10.2},
    }
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mower Combat V4.4 — 3×2 Crossed Scaling Law & 4-Axis Exam</title>
<style>
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0;
  background: var(--background, #0d1117);
  color: var(--foreground, #e6edf3);
  font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
  font-size: 13px; line-height: 1.5;
}}
.wrap {{ display: flex; flex-direction: column; gap: 16px; }}
.header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px; border-bottom: 1px solid var(--border, #30363d); padding-bottom: 10px; }}
.header h1 {{ margin: 0; font-size: 18px; font-weight: 700; letter-spacing: -0.01em; }}
.badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: var(--secondary, #21262d); color: var(--secondary-foreground, #c9d1d9); border: 1px solid var(--border, #30363d); }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; }}
.kpi {{ background: var(--card, #161b22); color: var(--card-foreground, #e6edf3); border: 1px solid var(--border, #30363d); border-radius: var(--radius, 8px); padding: 14px 16px; }}
.kpi .lbl {{ font-size: 11px; color: var(--muted-foreground, #8b949e); text-transform: uppercase; letter-spacing: 0.04em; }}
.kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }}
.kpi .sub {{ font-size: 11px; color: var(--muted-foreground, #8b949e); margin-top: 3px; }}
.panel {{ background: var(--card, #161b22); color: var(--card-foreground, #e6edf3); border: 1px solid var(--border, #30363d); border-radius: var(--radius, 8px); padding: 16px; }}
.panel-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 12px; }}
.panel-title {{ font-size: 14px; font-weight: 700; margin: 0; }}
.tabs {{ display: flex; flex-wrap: wrap; gap: 6px; }}
.btn {{
  cursor: pointer; border: 1px solid var(--border, #30363d); background: var(--secondary, #21262d);
  color: var(--secondary-foreground, #c9d1d9); border-radius: 6px; padding: 4px 10px; font-size: 11px; font-weight: 600;
  transition: background 0.15s;
}}
.btn:hover {{ background: var(--accent, #30363d); color: var(--accent-foreground, #fff); }}
.btn.active {{ background: var(--primary, #2563eb); color: var(--primary-foreground, #fff); border-color: transparent; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }}
th, td {{ padding: 7px 8px; border-bottom: 1px solid var(--border, #30363d); text-align: right; white-space: nowrap; }}
th {{ color: var(--muted-foreground, #8b949e); font-weight: 600; font-size: 11px; }}
th:first-child, td:first-child {{ text-align: left; }}
tr.best-row {{ background: rgba(16, 185, 129, 0.08); }}
.pos {{ color: #10b981; font-weight: 600; }}
.neg {{ color: #f87171; font-weight: 600; }}
.muted {{ color: var(--muted-foreground, #8b949e); }}
.two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }}
.hm-wrap {{ overflow-x: auto; }}
.hm-cell {{ display: inline-flex; align-items: center; justify-content: center; width: 32px; height: 22px; border-radius: 4px; font-size: 10px; font-weight: 700; }}
.replay-wrap {{ display: flex; flex-direction: column; gap: 10px; }}
.replay-ctrl {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
canvas {{ width: 100%; max-width: 720px; height: auto; border-radius: 6px; border: 1px solid var(--border, #30363d); background: #0b0f14; display: block; }}
select {{
  background: var(--secondary, #21262d); color: var(--foreground, #e6edf3);
  border: 1px solid var(--border, #30363d); border-radius: 6px; padding: 4px 8px; font-size: 12px;
}}
.legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 11px; margin-top: 6px; color: var(--muted-foreground, #8b949e); }}
.dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>除草机 · 3×2 交叉缩放定律 & 四轴实战考场总报告 (V4.4)</h1>
    <div>
      <span class="badge">30 训练图 + 8 未见图</span>
      <span class="badge">32 平衡干员 + 13 低星干员</span>
      <span class="badge">200 upd × 32 env = 819k 步/组</span>
    </div>
  </div>

  <div class="kpi-grid" id="kpi-grid"></div>

  <div class="two-col">
    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Scaling Law 交叉图：Small → Large</h2>
        <div class="tabs" id="slope-tabs"></div>
      </div>
      <div id="slope-svg"></div>
      <div class="legend" id="slope-legend"></div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">LoopPerceiver 零样本测试时算力外推 (K=2→4→6)</h2>
        <span class="badge">仅用 K∈&#123;2,3,4&#125; 训练</span>
      </div>
      <div id="ttc-box"></div>
    </div>
  </div>

  <div class="panel">
    <div class="panel-head">
      <h2 class="panel-title">6 组全量四轴终考总榜（含“随便摆”防碾压基线）</h2>
    </div>
    <div style="overflow-x:auto">
      <table id="score-table"></table>
    </div>
  </div>

  <div class="panel">
    <div class="panel-head">
      <h2 class="panel-title">38 关分关攻克热力图（30 训练图 + 8 未见图★）</h2>
      <div class="tabs" id="hm-tabs"></div>
    </div>
    <div class="hm-wrap" id="hm-box"></div>
  </div>

  <div class="panel">
    <div class="panel-head">
      <h2 class="panel-title">实战回放播放器（双零样本 & 纯 3★–4★ 低星考实录）</h2>
      <select id="rep-select"></select>
    </div>
    <div class="replay-wrap">
      <div class="replay-ctrl">
        <button class="btn active" id="btn-play">暂停</button>
        <button class="btn" id="btn-spd">2×</button>
        <input type="range" id="rep-slider" min="0" max="100" value="0" style="flex:1;min-width:140px;">
        <span id="rep-hud" style="font-family:var(--font-mono,monospace);font-size:11px;"></span>
      </div>
      <canvas id="rep-canvas" width="700" height="440"></canvas>
    </div>
  </div>
</div>

<script>
const D = {data_json};
const cs = getComputedStyle(document.documentElement);
const C_DENSE = cs.getPropertyValue('--chart-1').trim() || '#3b82f6';
const C_MOE   = cs.getPropertyValue('--chart-2').trim() || '#10b981';
const C_LOOP  = cs.getPropertyValue('--chart-3').trim() || '#f59e0b';
const C_MUTED = cs.getPropertyValue('--muted-foreground').trim() || '#8b949e';
const C_BDR   = cs.getPropertyValue('--border').trim() || '#30363d';
const C_FG    = cs.getPropertyValue('--foreground').trim() || '#e6edf3';
const ARCH_COL = {{ dense: C_DENSE, condmoe: C_MOE, loop: C_LOOP }};
const ARCH_NAME = {{ dense: 'Perceiver-Dense', condmoe: 'Perceiver-CondMoE', loop: 'Loop-CondMoE' }};

const byTag = Object.fromEntries(D.models.map(m => [m.tag, m]));

// 1. KPIs
(() => {{
  const bestSeen = [...D.models].sort((a,b) => b.seen.three_star_rate - a.seen.three_star_rate || b.seen.avg_return - a.seen.avg_return)[0];
  const bestLow  = [...D.models].sort((a,b) => b.low.avg_kills_ratio - a.low.avg_kills_ratio)[0];
  const best2x0  = [...D.models].sort((a,b) => b.peak_2x0_kill - a.peak_2x0_kill)[0];
  const dDelta3s = ((byTag.perceiver_dense_large.seen.three_star_rate - byTag.perceiver_dense_small.seen.three_star_rate) * 100).toFixed(0);
  const mDelta3s = ((byTag.perceiver_condmoe_large.seen.three_star_rate - byTag.perceiver_condmoe_small.seen.three_star_rate) * 100).toFixed(0);
  const lDelta3s = ((byTag.loop_condmoe_large.seen.three_star_rate - byTag.loop_condmoe_small.seen.three_star_rate) * 100).toFixed(0);
  const kpis = [
    {{ lbl: '全场总冠军 (SEEN 30关)', val: `${{bestSeen.arch_label}}`, sub: `${{bestSeen.scale_label}} (${{bestSeen.params_m}}M) · ${{(bestSeen.seen.win_rate*100).toFixed(0)}}% 胜 / ${{(bestSeen.seen.three_star_rate*100).toFixed(0)}}% 3★ / +${{bestSeen.seen.avg_return.toFixed(2)}}` }},
    {{ lbl: 'Scaling 反转 Δ (3★率)', val: `CondMoE ${{mDelta3s>=0?'+':''}}${{mDelta3s}}%`, sub: `Dense ${{dDelta3s>=0?'+':''}}${{dDelta3s}}% · Loop ${{lDelta3s>=0?'+':''}}${{lDelta3s}}%` }},
    {{ lbl: '纯 3★-4★ 低星考最佳', val: `${{(bestLow.low.avg_kills_ratio*100).toFixed(1)}}% 击杀`, sub: `${{bestLow.arch_label}} (${{bestLow.scale_label}}) · 基线仅 10.2%` }},
    {{ lbl: '双零样本峰值击杀', val: `${{best2x0.peak_2x0_kill.toFixed(1)}}%`, sub: `${{best2x0.arch_label}} (${{best2x0.scale_label}}) · 基线仅 8.2%` }},
  ];
  document.getElementById('kpi-grid').innerHTML = kpis.map(k =>
    `<div class="kpi"><div class="lbl">${{k.lbl}}</div><div class="val">${{k.val}}</div><div class="sub">${{k.sub}}</div></div>`
  ).join('');
}})();

// 2. Slope Crossover SVG
const METRICS = [
  {{ key: 'seen_3s',   label: '训练 3★%',     fmt: v => v.toFixed(0)+'%', get: m => m.seen.three_star_rate*100 }},
  {{ key: 'seen_win',  label: '训练 胜率%',   fmt: v => v.toFixed(0)+'%', get: m => m.seen.win_rate*100 }},
  {{ key: 'seen_ret',  label: '训练 收益',    fmt: v => (v>=0?'+':'')+v.toFixed(2), get: m => m.seen.avg_return }},
  {{ key: 'umap_ret',  label: '未见图 收益',  fmt: v => v.toFixed(2), get: m => m.umap.avg_return }},
  {{ key: 'd2x0_kill', label: '双零样本 击杀%',fmt: v => v.toFixed(1)+'%', get: m => m.d2x0.avg_kills_ratio*100 }},
  {{ key: 'low_kill',  label: '低星考 击杀%', fmt: v => v.toFixed(1)+'%', get: m => m.low.avg_kills_ratio*100 }},
];
let activeSlope = 'seen_3s';
function renderSlope() {{
  const met = METRICS.find(x => x.key === activeSlope);
  document.getElementById('slope-tabs').innerHTML = METRICS.map(x =>
    `<button class="btn ${{x.key===activeSlope?'active':''}}" onclick="activeSlope='${{x.key}}';renderSlope()">${{x.label}}</button>`
  ).join('');
  const pairs = [
    ['dense', byTag.perceiver_dense_small, byTag.perceiver_dense_large],
    ['condmoe', byTag.perceiver_condmoe_small, byTag.perceiver_condmoe_large],
    ['loop', byTag.loop_condmoe_small, byTag.loop_condmoe_large],
  ];
  const vals = pairs.flatMap(([,s,l]) => [met.get(s), met.get(l)]);
  let ymin = Math.min(...vals), ymax = Math.max(...vals);
  const pad = Math.max(1e-3, (ymax - ymin) * 0.22);
  ymin -= pad; ymax += pad;
  const W = 440, H = 220, xL = 92, xR = 348, yT = 24, yB = 188;
  const yOf = v => yB - ((v - ymin) / (ymax - ymin)) * (yB - yT);

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;display:block;">`;
  for (let i = 0; i <= 4; i++) {{
    const v = ymin + (ymax - ymin) * i / 4;
    const y = yOf(v);
    svg += `<line x1="${{xL-14}}" y1="${{y}}" x2="${{xR+14}}" y2="${{y}}" stroke="${{C_BDR}}" stroke-dasharray="3,3" stroke-width="1"/>`;
    svg += `<text x="${{xL-20}}" y="${{y+3}}" fill="${{C_MUTED}}" font-size="10" text-anchor="end">${{met.fmt(v)}}</text>`;
  }}
  svg += `<line x1="${{xL}}" y1="${{yT-6}}" x2="${{xL}}" y2="${{yB+6}}" stroke="${{C_BDR}}" stroke-width="1.5"/>`;
  svg += `<line x1="${{xR}}" y1="${{yT-6}}" x2="${{xR}}" y2="${{yB+6}}" stroke="${{C_BDR}}" stroke-width="1.5"/>`;
  svg += `<text x="${{xL}}" y="${{H-8}}" fill="${{C_FG}}" font-size="11" font-weight="700" text-anchor="middle">Small (3.5–5.2M)</text>`;
  svg += `<text x="${{xR}}" y="${{H-8}}" fill="${{C_FG}}" font-size="11" font-weight="700" text-anchor="middle">Large (20.6–31.5M)</text>`;

  pairs.forEach(([ak, s, l]) => {{
    const vs = met.get(s), vl = met.get(l);
    const ys = yOf(vs), yl = yOf(vl);
    const col = ARCH_COL[ak];
    svg += `<line x1="${{xL}}" y1="${{ys}}" x2="${{xR}}" y2="${{yl}}" stroke="${{col}}" stroke-width="3" stroke-linecap="round"/>`;
    svg += `<circle cx="${{xL}}" cy="${{ys}}" r="5" fill="${{col}}"/>`;
    svg += `<circle cx="${{xR}}" cy="${{yl}}" r="5" fill="${{col}}"/>`;
    svg += `<text x="${{xL-10}}" y="${{ys-7}}" fill="${{col}}" font-size="10.5" font-weight="700" text-anchor="end">${{met.fmt(vs)}}</text>`;
    svg += `<text x="${{xR+10}}" y="${{yl+4}}" fill="${{col}}" font-size="10.5" font-weight="700" text-anchor="start">${{met.fmt(vl)}}</text>`;
  }});
  svg += `</svg>`;
  document.getElementById('slope-svg').innerHTML = svg;
  document.getElementById('slope-legend').innerHTML = ['dense','condmoe','loop'].map(k =>
    `<span><span class="dot" style="background:${{ARCH_COL[k]}}"></span>${{ARCH_NAME[k]}}</span>`
  ).join('');
}}
renderSlope();

// 3. TTC Box
(() => {{
  const loops = [byTag.loop_condmoe_small, byTag.loop_condmoe_large].filter(m => m && m.ttc);
  let h = `<table><thead><tr><th>模型</th><th>推理深度 K</th><th>未见图 收益</th><th>双零样本 收益</th><th>纯低星 收益</th></tr></thead><tbody>`;
  loops.forEach(m => {{
    ['K=2','K=4','K=6'].forEach((k, idx) => {{
      const t = m.ttc[k];
      const bold = k === 'K=6' ? 'style="font-weight:700;color:'+C_LOOP+'"' : '';
      h += `<tr><td>${{idx===0 ? m.arch_label+' ('+m.scale_label+' '+m.params_m+'M)' : ''}}</td><td ${{bold}}>${{k}}</td><td ${{bold}}>${{t.unseen_map_ret.toFixed(2)}}</td><td ${{bold}}>${{t.double_unseen_ret.toFixed(2)}}</td><td ${{bold}}>${{t.low_rarity_ret.toFixed(2)}}</td></tr>`;
    }});
  }});
  h += `</tbody></table><p class="muted" style="margin:10px 0 0;font-size:11px;">训练仅随机采样 K∈&#123;2,3,4&#125;，推理时零样本拉长思考步数至 K=6，直接检验循环思考是否具备测试时算力缩放（Test-Time Compute Scaling）增益。</p>`;
  document.getElementById('ttc-box').innerHTML = h;
}})();

// 4. Scoreboard Table
(() => {{
  const bestSeenRet = Math.max(...D.models.map(m => m.seen.avg_return));
  let h = `<thead><tr>
    <th>模型架构</th><th>规模</th><th>参数</th><th>耗时</th><th>延迟</th>
    <th>训练30关 胜/3★/杀</th><th>训练收益</th>
    <th>未见8关 收益(峰值3★)</th><th>双零样本 杀%(峰)</th><th>纯3★-4★低星 杀%(峰)</th>
  </tr></thead><tbody>`;
  h += `<tr class="muted"><td>随便摆防碾压基线 (无脑下人+开技能)</td><td>—</td><td>0M</td><td>—</td><td>—</td>
    <td>23% / 20% / 36.5%</td><td>—</td><td>0% 胜 / 0% 3★</td><td>8.2% (0% 胜)</td><td>10.2% (0% 胜)</td></tr>`;
  D.models.forEach(m => {{
    const isBest = Math.abs(m.seen.avg_return - bestSeenRet) < 1e-6;
    const peakBadge = m.peak_umap_3s > 0 ? `<span class="pos">★${{m.peak_umap_3s.toFixed(0)}}% 3★</span>` : (m.peak_umap_win > 0 ? `${{m.peak_umap_win.toFixed(0)}}% 胜` : `0%`);
    h += `<tr class="${{isBest?'best-row':''}}">
      <td><span class="dot" style="background:${{ARCH_COL[m.arch_key]}}"></span><strong>${{m.arch_label}}</strong></td>
      <td>${{m.scale_label}}</td>
      <td>${{m.params_m.toFixed(2)}}M</td>
      <td>${{m.elapsed_min}}m</td>
      <td>${{m.ms_step.toFixed(1)}}ms</td>
      <td><strong>${{(m.seen.win_rate*100).toFixed(0)}}%</strong> / <strong>${{(m.seen.three_star_rate*100).toFixed(0)}}%</strong> / ${{(m.seen.avg_kills_ratio*100).toFixed(1)}}%</td>
      <td class="${{m.seen.avg_return>0?'pos':''}}">${{m.seen.avg_return>=0?'+':''}}${{m.seen.avg_return.toFixed(2)}}</td>
      <td>${{m.umap.avg_return.toFixed(2)}} <span class="muted">(${{peakBadge}})</span></td>
      <td>${{(m.d2x0.avg_kills_ratio*100).toFixed(1)}}% <span class="muted">(峰 ${{m.peak_2x0_kill.toFixed(1)}}%)</span></td>
      <td>${{(m.low.avg_kills_ratio*100).toFixed(1)}}% <span class="muted">(峰 ${{m.peak_low_kill.toFixed(1)}}%)</span></td>
    </tr>`;
  }});
  h += `</tbody>`;
  document.getElementById('score-table').innerHTML = h;
}})();

// 5. Heatmap
let activeHm = 'seen';
function renderHm() {{
  const tabs = [['seen','训练 30 关'],['umap','未见 8 关 (训练干员)'],['d2x0','双零样本 (未见图×未见干员)'],['low','纯 3★-4★ 低星考 (未见8关)']];
  document.getElementById('hm-tabs').innerHTML = tabs.map(([k,l]) =>
    `<button class="btn ${{k===activeHm?'active':''}}" onclick="activeHm='${{k}}';renderHm()">${{l}}</button>`
  ).join('');
  const stList = activeHm === 'seen' ? D.seen_stages : D.unseen_stages;
  let h = `<table><thead><tr><th>模型</th>` + stList.map(s => `<th style="text-align:center;padding:4px 2px;">${{D.stage_short[s]||s}}</th>`).join('') + `</tr></thead><tbody>`;
  D.models.forEach(m => {{
    const ps = m[activeHm].per_stage;
    h += `<tr><td>${{m.arch_label}} (${{m.scale_label[0]}})</td>`;
    stList.forEach(s => {{
      const v = ps[s];
      let bg = 'rgba(248,113,113,0.16)', fg = '#fca5a5', txt = Math.round(v.kills_ratio*100)+'%';
      if (v.three_star) {{ bg = 'rgba(16,185,129,0.32)'; fg = '#6ee7b7'; txt = '3★'; }}
      else if (v.win) {{ bg = 'rgba(59,130,246,0.30)'; fg = '#93c5fd'; txt = '胜'; }}
      else if (v.kills_ratio >= 0.65) {{ bg = 'rgba(245,158,11,0.28)'; fg = '#fcd34d'; }}
      h += `<td style="text-align:center;padding:3px 2px;"><span class="hm-cell" style="background:${{bg}};color:${{fg}}" title="${{s}}: kill=${{(v.kills_ratio*100).toFixed(0)}}% leaks=${{v.leaks}} skills=${{v.skills}} ret=${{v.ret}}">${{txt}}</span></td>`;
    }});
    h += `</tr>`;
  }});
  h += `</tbody></table>`;
  document.getElementById('hm-box').innerHTML = h;
}}
renderHm();

// 6. Replay Canvas
const sel = document.getElementById('rep-select');
const slider = document.getElementById('rep-slider');
const hud = document.getElementById('rep-hud');
const cvs = document.getElementById('rep-canvas');
const ctx = cvs.getContext('2d');
D.replays.forEach((r, i) => {{
  const o = document.createElement('option');
  o.value = i; o.textContent = r.title;
  sel.appendChild(o);
}});
let repIdx = 0, fIdx = 0, playing = true, speed = 2, timer = null;

function drawFrame() {{
  const rep = D.replays[repIdx];
  if (!rep || !rep.frames.length) return;
  const fr = rep.frames[Math.min(fIdx, rep.frames.length - 1)];
  const R = rep.rows, C = rep.cols;
  const cell = Math.min(Math.floor(cvs.width / C), Math.floor(cvs.height / R));
  const ox = Math.floor((cvs.width - C * cell) / 2);
  const oy = Math.floor((cvs.height - R * cell) / 2);

  ctx.fillStyle = '#0b0f14';
  ctx.fillRect(0, 0, cvs.width, cvs.height);

  for (let r = 0; r < R; r++) {{
    for (let c = 0; c < C; c++) {{
      const ch = rep.tiles[r][c];
      let col = '#11161d';
      if (ch === 'M') col = '#1f2937';
      else if (ch === 'H') col = '#334155';
      else if (ch === 'A') col = '#273549';
      else if (ch === 'S') col = '#7f1d1d';
      else if (ch === 'E') col = '#1d4ed8';
      ctx.fillStyle = col;
      ctx.fillRect(ox + c * cell + 1, oy + r * cell + 1, cell - 2, cell - 2);
    }}
  }}

  // Operators: [short, x, y, dir, hpR, active, spR]
  const dirVec = {{ UP:[0,-1], RIGHT:[1,0], DOWN:[0,1], LEFT:[-1,0] }};
  for (const op of fr.ops) {{
    const [sh, x, y, dir, hpR, act, spR] = op;
    const px = ox + (x + 0.5) * cell, py = oy + (y + 0.5) * cell;
    ctx.fillStyle = act ? '#f59e0b' : '#10b981';
    ctx.beginPath(); ctx.arc(px, py, cell * 0.34, 0, Math.PI * 2); ctx.fill();
    const dv = dirVec[dir] || [1,0];
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px + dv[0]*cell*0.36, py + dv[1]*cell*0.36); ctx.stroke();
    ctx.fillStyle = '#04120c'; ctx.font = `bold ${{Math.max(10, Math.floor(cell*0.3))}}px sans-serif`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(sh, px, py);
    // HP bar
    ctx.fillStyle = '#000'; ctx.fillRect(px - cell*0.32, py + cell*0.32, cell*0.64, 4);
    ctx.fillStyle = '#34d399'; ctx.fillRect(px - cell*0.32, py + cell*0.32, cell*0.64 * hpR, 4);
  }}

  // Enemies: [x, y, hpR, blocked, isFly]
  for (const e of fr.foes) {{
    const [x, y, hpR, blk, fly] = e;
    const px = ox + (x + 0.5) * cell, py = oy + (y + 0.5) * cell;
    ctx.fillStyle = fly ? '#c084fc' : (blk ? '#f97316' : '#ef4444');
    ctx.beginPath();
    if (fly) {{
      ctx.moveTo(px, py - cell*0.24); ctx.lineTo(px + cell*0.22, py + cell*0.18); ctx.lineTo(px - cell*0.22, py + cell*0.18); ctx.closePath();
    }} else {{
      ctx.arc(px, py, cell * 0.21, 0, Math.PI * 2);
    }}
    ctx.fill();
    ctx.fillStyle = '#000'; ctx.fillRect(px - cell*0.22, py - cell*0.30, cell*0.44, 3);
    ctx.fillStyle = '#fca5a5'; ctx.fillRect(px - cell*0.22, py - cell*0.30, cell*0.44 * hpR, 3);
  }}

  slider.max = rep.frames.length - 1;
  slider.value = fIdx;
  hud.textContent = `t=${{(fr.f/30).toFixed(0)}}s | DP=${{fr.dp}} | 生命=${{fr.life}}/${{rep.maxLife}} | 击杀=${{fr.k}}/${{rep.total}} | 部署=${{rep.dep}} 技能=${{rep.sOn}} 撤退=${{rep.ret}}`;
}}

function resetTimer() {{
  if (timer) clearInterval(timer);
  timer = setInterval(() => {{
    if (!playing) return;
    const rep = D.replays[repIdx];
    fIdx = (fIdx + 1) % rep.frames.length;
    drawFrame();
  }}, Math.round(280 / speed));
}}
sel.onchange = () => {{ repIdx = +sel.value; fIdx = 0; drawFrame(); }};
slider.oninput = () => {{ fIdx = +slider.value; drawFrame(); }};
document.getElementById('btn-play').onclick = (e) => {{ playing = !playing; e.target.textContent = playing ? '暂停' : '播放'; }};
document.getElementById('btn-spd').onclick = (e) => {{ speed = speed === 1 ? 2 : (speed === 2 ? 4 : 1); e.target.textContent = speed + '×'; resetTimer(); }};
drawFrame(); resetTimer();
</script>
</body>
</html>"""

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    sz = os.path.getsize(OUT_HTML)
    print(f"WROTE {OUT_HTML} ({sz/1024:.1f} KB)")
    assert sz < 512 * 1024, f"HTML too large: {sz} bytes!"


if __name__ == "__main__":
    main()
