"""Production Prong B: High-Res 2x2 Video-to-Copilot Tiered Harvester (yt-dlp -> CV y-up -> DeepSeek Flash 4.1 -> @aue/sim 3* Trace Export).
Targets the exact 10 training stages where MAA Copilot had 0-1 verified 3* clears (strictly 0 unseen stages!).
"""
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRATCH = "/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch"
PROD = os.path.join(SCRATCH, "data_mining_prod")
VID_DIR = os.path.join(PROD, "videos")
WORK_DIR = os.path.join(PROD, "video_work")
VER_DIR = os.path.join(PROD, "video_verified")
VERIFIER = os.path.join(SCRATCH, "data_mining_exp/verify_candidate.mjs")
STAGES = json.load(open(os.path.join(SCRATCH, "extracted_stages_v5.json")))

UNSEEN_16 = {
    "main_03-08", "main_04-04", "main_05-06", "main_06-05",
    "wk_melee_6", "wk_toxic_5", "wk_armor_5", "wk_fly_5",
    "main_07-04", "main_07-11", "sub_04-2-3", "sub_05-4-2",
    "sub_06-1-2", "pro_a_2", "pro_b_2", "pro_c_2",
}

# Exact 10 blind-spot training stages (0-1 verified MAA clears in Track 1 Full-120!)
TARGETS = [
    ("wk_kc_6", "Arknights LS-6 low rarity"),
    ("wk_kc_5", "Arknights LS-5 low rarity"),
    ("wk_kc_4", "Arknights LS-4 low rarity"),
    ("sub_03-2-2", "Arknights S3-2 low rarity"),
    ("sub_03-3-2", "Arknights S3-4 low rarity"),
    ("sub_04-3-1", "Arknights S4-7 low rarity"),
    ("sub_04-3-3", "Arknights S4-9 low rarity"),
    ("main_02-10", "Arknights 2-10 low rarity"),
    ("main_04-08", "Arknights 4-8 low rarity"),
    ("wk_armor_4", "Arknights AP-4 low rarity"),
]
assert not ({s for s, _ in TARGETS} & UNSEEN_16), "UNSEEN LEAKAGE BLOCKED!"

for d in (VID_DIR, WORK_DIR, VER_DIR):
    os.makedirs(d, exist_ok=True)


def ascii_stage_map(stage_id: str) -> str:
    lv = STAGES[stage_id]["level"]
    H, W = lv["height"], lv["width"]
    lines = [f"Stage {stage_id} ({lv.get('code', stage_id)}) | H={H} rows (0=VISUAL BOTTOM..{H-1}=VISUAL TOP, Arknights y-up), W={W} cols (0=left..{W-1}=right)"]
    lines.append("Legend: M=MELEE, R=RANGED, A=ALL, S=RED_START, E=BLUE_GOAL, .=unbuildable")
    lines.append("     " + " ".join(f"{c:2d}" for c in range(W)))
    for r in range(H - 1, -1, -1):
        row_s = []
        for c in range(W):
            t = lv["tiles"][r][c]
            if t["key"] in ("tile_start", "tile_flystart"):
                ch = " S"
            elif t["key"] == "tile_end":
                ch = " E"
            elif t["buildable"] == "MELEE":
                ch = " M"
            elif t["buildable"] == "RANGED":
                ch = " R"
            elif t["buildable"] == "ALL":
                ch = " A"
            else:
                ch = " ."
            row_s.append(ch)
        lines.append(f"r={r:2d} " + " ".join(row_s))
    return "\n".join(lines)


def draw_yup_grid(frame_bgr: np.ndarray, H: int, W: int, label: str) -> Image.Image:
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    iw, ih = img.size
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    y_top, y_bot = int(ih * 0.14), int(ih * 0.80)
    x_top_l, x_top_r = int(iw * 0.14), int(iw * 0.86)
    x_bot_l, x_bot_r = int(iw * 0.08), int(iw * 0.92)
    for r in range(H + 1):
        v = r / H
        y = int(y_top + v * (y_bot - y_top))
        dr.line([(int(x_top_l + v * (x_bot_l - x_top_l)), y), (int(x_top_r + v * (x_bot_r - x_top_r)), y)], fill=(0, 255, 220, 95), width=1)
    for c in range(W + 1):
        u = c / W
        dr.line([(int(x_top_l + u * (x_top_r - x_top_l)), y_top), (int(x_bot_l + u * (x_bot_r - x_bot_l)), y_bot)], fill=(0, 255, 220, 95), width=1)
    for r_vis in range(H):
        r_sim = (H - 1) - r_vis
        v = (r_vis + 0.5) / H
        y = int(y_top + v * (y_bot - y_top))
        xl = int(x_top_l + v * (x_bot_l - x_top_l))
        xr = int(x_top_r + v * (x_bot_r - x_top_r))
        for c in range(W):
            u = (c + 0.5) / W
            dr.text((int(xl + u * (xr - xl)) - 10, y - 6), f"{r_sim},{c}", fill=(255, 255, 80, 195))
    dr.rectangle([(0, 0), (iw, 22)], fill=(0, 0, 0, 185))
    dr.text((6, 4), label, fill=(255, 255, 255, 255))
    return Image.alpha_composite(img, ov).convert("RGB")


def make_2x2_sheets(vpath: str, sid: str, sdir: str) -> list[str]:
    lv = STAGES[sid]["level"]
    H, W = lv["height"], lv["width"]
    cap = cv2.VideoCapture(vpath)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w_px = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step_f = max(1, int(round(fps / 2.0)))
    sampled = []
    idx = 0
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        if idx % step_f == 0:
            dock = fr[int(h_px * 0.80) : int(h_px * 0.99), int(w_px * 0.10) : int(w_px * 0.99)]
            sampled.append((idx / fps, fr, cv2.resize(dock, (120, 24)).astype(np.float32)))
        idx += 1
    cap.release()
    if len(sampled) < 4:
        return []

    diffs = [0.0] + [float(np.abs(sampled[i][2] - sampled[i - 1][2]).mean()) for i in range(1, len(sampled))]
    thr = float(np.percentile(diffs, 80))
    ev_idxs = []
    last_t = -99.0
    for i in range(1, len(sampled)):
        if diffs[i] >= max(thr, 5.5) and sampled[i][0] - last_t >= 2.5:
            ev_idxs.append((diffs[i], i))
            last_t = sampled[i][0]
    ev_idxs.sort(reverse=True)
    # Pick 12 highest-signal frames: squad/start + top 10 CV dock events -> 3 crisp 2x2 sheets (720px per tile!)
    chosen = sorted(set([min(len(sampled) - 1, 2), min(len(sampled) - 1, 10)] + [i for _, i in ev_idxs[:10]]))[:12]
    imgs = [draw_yup_grid(sampled[i][1], H, W, f"{sid} t={sampled[i][0]:5.1f}s") for i in chosen]
    sheets = []
    for si in range(0, len(imgs), 4):
        chunk = imgs[si : si + 4]
        tw = 720
        th = int(tw * imgs[0].size[1] / imgs[0].size[0])
        sh = Image.new("RGB", (2 * tw, 2 * th), (12, 12, 16))
        for k, im in enumerate(chunk):
            r, c = divmod(k, 2)
            sh.paste(im.resize((tw, th), Image.Resampling.BILINEAR), (c * tw, r * th))
        sp = os.path.join(sdir, f"sheet_{si // 4 + 1}.jpg")
        sh.save(sp, quality=90)
        sheets.append(sp)
    with open(os.path.join(sdir, "stage_map.txt"), "w") as f:
        f.write(ascii_stage_map(sid) + "\n")
    return sheets


def process_target(item: tuple[str, str]) -> dict:
    sid, query = item
    t0 = time.time()
    sdir = os.path.join(WORK_DIR, sid)
    os.makedirs(sdir, exist_ok=True)
    trace_out = os.path.join(VER_DIR, f"{sid}_video_3s.json")
    if os.path.exists(trace_out):
        return {"stage_id": sid, "ok": True, "cached": True, "elapsed_s": 0.0}

    # 1. Download clean low-rarity video via yt-dlp
    existing = [f for f in os.listdir(VID_DIR) if f.startswith(sid + "_") and f.endswith(".mp4")]
    if existing:
        vpath = os.path.join(VID_DIR, existing[0])
    else:
        env = dict(os.environ, SSL_CERT_FILE="/etc/ssl/certs/ca-bundle.crt")
        cmd_dl = [
            "uvx", "yt-dlp", "--no-playlist", "--match-filter", "duration < 360",
            "-f", "bv*[height<=480][ext=mp4]/b[height<=480][ext=mp4]/b[ext=mp4]/b",
            "--max-filesize", "25M",
            "-o", os.path.join(VID_DIR, f"{sid}_%(id)s.%(ext)s"),
            f"ytsearch1:{query}",
        ]
        subprocess.run(cmd_dl, env=env, capture_output=True, text=True, timeout=90)
        existing = [f for f in os.listdir(VID_DIR) if f.startswith(sid + "_") and f.endswith(".mp4")]
        if not existing:
            return {"stage_id": sid, "ok": False, "error": "download_failed", "elapsed_s": round(time.time() - t0, 1)}
        vpath = os.path.join(VID_DIR, existing[0])

    # 2. Generate 2x2 high-res (720px/tile) y-up sheets
    sheets = make_2x2_sheets(vpath, sid, sdir)
    if not sheets:
        return {"stage_id": sid, "ok": False, "error": "cv_failed", "elapsed_s": round(time.time() - t0, 1)}

    # 3. Tier-1 extraction via opencode2 --standalone + opencode-go/deepseek-v4.1-flash!
    smap = open(os.path.join(sdir, "stage_map.txt")).read()
    prompt = f"""Extract an Arknights 3-star trajectory for stage `{sid}` from the attached 2x2 high-res y-up grid sheets.
Stage map (row 0 = visual bottom .. row H-1 = visual top; col 0 = left .. col W-1 = right):
```
{smap.strip()}
```
STRICT RULES (finish within 90s!):
- DO NOT write cropping scripts, C++, HTML, or read videos. Inspect attached images directly.
- Write `{sdir}/cand_v1.json` immediately on step 1 (`stage_id`, `opers`, `actions`, `"auto_skill": true`, `"sequential": true`, `"video_source": "{os.path.basename(vpath)}"`).
- Note: `verify_candidate.mjs` auto-deducts video intro offset, OR you can pass `"kills": <int>` from top-right HUD.
- Run `node {VERIFIER} {sdir}/cand_v1.json --export-trace {trace_out}`.
- If `"ok": false`, run up to 3 fast repairs (`cand_v2.json`..`cand_v4.json`) with `--export-trace {trace_out}` and stop as soon as `"ok": true`!
"""
    cmd = [
        "opencode2", "run", "--standalone",
        "--model", "opencode-go/deepseek-v4.1-flash",
        "--auto", "--archived",
        "--title", f"prod-vid-{sid}",
    ]
    for sh in sheets:
        cmd.extend(["-f", sh])
    cmd.append(prompt)

    with open(os.path.join(sdir, "opencode.log"), "w") as lf:
        try:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, timeout=220, cwd=sdir)
        except subprocess.TimeoutExpired:
            pass

    # Independent verification + export check
    best = None
    for k in (1, 2, 3, 4):
        cp = os.path.join(sdir, f"cand_v{k}.json")
        if os.path.exists(cp):
            r = subprocess.run(["node", VERIFIER, cp, "--export-trace", trace_out], capture_output=True, text=True)
            try:
                v = json.loads(r.stdout)
                best = v
                if v.get("ok"):
                    break
            except Exception:
                pass
    ok = os.path.exists(trace_out) and bool(best and best.get("ok"))
    print(f"[PROD-VID | {sid:10s}] ok={ok} kr={best.get('kills_ratio') if best else None} elapsed={time.time()-t0:.1f}s", flush=True)
    return {"stage_id": sid, "ok": ok, "kills_ratio": best.get("kills_ratio") if best else 0.0, "video": os.path.basename(vpath), "elapsed_s": round(time.time() - t0, 1)}


def main():
    t0 = time.time()
    print(f"PROD VIDEO HARVEST: targeting {len(TARGETS)} zero/low-MAA training stages (3-way parallel DeepSeek Flash 4.1)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(process_target, TARGETS))
    passed = [r for r in results if r.get("ok")]
    failed = [r for r in results if not r.get("ok")]
    summary = {
        "total": len(TARGETS),
        "tier1_ds41_passed_3s": len(passed),
        "needs_tier2_escalation": [r["stage_id"] for r in failed],
        "elapsed_s": round(time.time() - t0, 1),
        "results": results,
    }
    out_p = os.path.join(PROD, "video_harvest_summary.json")
    with open(out_p, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nPROD VIDEO HARVEST DONE in {summary['elapsed_s']}s | Tier-1 DS4.1 3*={len(passed)}/{len(TARGETS)} | escalate={summary['needs_tier2_escalation']}", flush=True)


if __name__ == "__main__":
    main()
