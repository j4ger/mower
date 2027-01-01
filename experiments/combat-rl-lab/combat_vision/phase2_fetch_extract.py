#!/usr/bin/env python3
"""Phase-2 Expansion:
1. Parallel download 16 diverse cam=True stages (6 drone-heavy, 5 roadblock, 5 boss/faction) using node JS runtime
2. Auto-detect [t_start, t_end], sample 28 evenly spaced frames/stage -> raw + 768x384 SoM + B4-gated 4fps clips
3. Generate visual QA sheet phase2/som_sanity_sheet.jpg & cross-stage shuffled 16-frame Flash batches manifest!
"""

import concurrent.futures
import glob
import gzip
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "<SCRATCH_DIR>/combat_vision_mve")
from phase1_extract_and_som import render_som, read_frame_at, bf_thumb, make_contact_sheet

MVE_DIR = Path("<SCRATCH_DIR>/combat_vision_mve")
VID_DIR = MVE_DIR / "videos_p2"
OUT_DIR = MVE_DIR / "phase2"
RAW_DIR = OUT_DIR / "raw"
SOM_DIR = OUT_DIR / "som"
CLIP_DIR = OUT_DIR / "clips"
CAT_PATH = Path("<REPO_ROOT>/android/app/src/main/assets/combat/gamedata/stages_catalog.json.gz")

for d in (VID_DIR, OUT_DIR, RAW_DIR, SOM_DIR, CLIP_DIR):
    d.mkdir(parents=True, exist_ok=True)

P2_QUERIES = [
    # 6 diverse drone / aerial stages
    ("CA-3", "Arknights CA-3 clear low rarity"),
    ("5-7",  "Arknights 5-7 clear low rarity"),
    ("6-11", "Arknights 6-11 clear low rarity"),
    ("H5-1", "Arknights H5-1 clear guide"),
    ("LS-5", "Arknights LS-5 clear low rarity"),
    ("2-5",  "Arknights 2-5 clear low rarity"),
    # 5 roadblock / adjustable-box stages
    ("4-4",  "Arknights 4-4 clear low rarity"),
    ("5-4",  "Arknights 5-4 clear low rarity"),
    ("4-6",  "Arknights 4-6 clear low rarity"),
    ("S4-1", "Arknights S4-1 clear low rarity"),
    ("3-4",  "Arknights 3-4 clear low rarity"),
    # 5 boss / faction / diverse lighting stages
    ("5-10", "Arknights 5-10 clear low rarity"),
    ("4-10", "Arknights 4-10 clear low rarity"),
    ("MB-8", "Arknights MB-8 clear low rarity"),
    ("WD-8", "Arknights WD-8 clear low rarity"),
    ("SK-5", "Arknights SK-5 clear low rarity"),
]

FRAMES_PER_STAGE = 28
NODE_BIN = "<HOME>/.nix-profile/bin/node"
ENV = os.environ.copy()
ENV["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-bundle.crt"
if os.path.exists(NODE_BIN):
    ENV["PATH"] = os.path.dirname(NODE_BIN) + ":" + ENV.get("PATH", "")


def fetch_one(item):
    stage, query = item
    out_mp4 = VID_DIR / f"{stage}.mp4"
    if out_mp4.exists() and out_mp4.stat().st_size > 2_000_000:
        return (stage, "CACHED", out_mp4.stat().st_size)
    r = subprocess.run(
        ["uvx", "yt-dlp", "--flat-playlist", "--print", "%(id)s|%(duration)s|%(title)s", f"ytsearch6:{query}"],
        capture_output=True, text=True, env=ENV, timeout=60,
    )
    for line in (r.stdout or "").splitlines():
        parts = line.split("|", 2)
        if len(parts) < 3:
            continue
        cid, dur_s, ttl = parts
        try:
            dur = float(dur_s)
        except Exception:
            continue
        if not (75 <= dur <= 480):
            continue
        cmd = [
            "uvx", "yt-dlp",
            "-f", "bestvideo[height<=720][ext=mp4]/best[height<=720][ext=mp4]/18",
            "--no-playlist",
            "-o", str(VID_DIR / f"{stage}.%(ext)s"),
            f"https://www.youtube.com/watch?v={cid.strip()}",
        ]
        if os.path.exists(NODE_BIN):
            cmd[2:2] = ["--js-runtimes", f"node:{NODE_BIN}"]
        subprocess.run(cmd, capture_output=True, text=True, env=ENV, timeout=180)
        if out_mp4.exists() and out_mp4.stat().st_size > 1_000_000:
            return (stage, f"OK({cid.strip()}: {ttl[:34]})", out_mp4.stat().st_size)
    return (stage, "FAIL", 0)


def bf_small(rgb):
    h, w, _ = rgb.shape
    return cv2.resize(rgb[int(h*0.08):int(h*0.82), int(w*0.10):int(w*0.90)], (192, 112)).astype(np.float32) / 255.0


def extract_stage(stage_code: str, st: dict, tile_legend: dict):
    vid_path = VID_DIR / f"{stage_code}.mp4"
    if not vid_path.exists():
        return None
    cap = cv2.VideoCapture(str(vid_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    dur = n_frames / max(fps, 1.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if dur < 25.0:
        cap.release()
        return None

    # Fast battle window detection (sample every 2s instead of 1s -> 2x faster!)
    ref_thumbs = []
    for frac in np.linspace(0.18, 0.85, 20):
        fr = read_frame_at(cap, dur * float(frac))
        if fr is not None and fr.mean() > 20.0:
            ref_thumbs.append(bf_thumb(fr))
    if len(ref_thumbs) < 6:
        cap.release()
        return None
    med_thumb = np.median(np.stack(ref_thumbs, axis=0), axis=0)

    diffs = []
    for t in range(2, int(dur) - 2, 2):
        fr = read_frame_at(cap, float(t))
        if fr is None or fr.mean() < 20.0:
            diffs.append((t, 1.0))
        else:
            diffs.append((t, float(np.abs(bf_thumb(fr) - med_thumb).mean())))

    d_vals = sorted(d for _, d in diffs)
    p25 = d_vals[len(d_vals) // 4]
    thr = min(0.15, max(0.085, p25 * 2.1 + 0.02))

    t_start = next((diffs[i][0] for i in range(len(diffs) - 1) if diffs[i][1] < thr and diffs[i+1][1] < thr), int(dur * 0.12))
    t_end = next((diffs[i][0] for i in range(len(diffs) - 1, 0, -1) if diffs[i][1] < thr + 0.03 and diffs[i-1][1] < thr + 0.03), int(dur * 0.90))
    if t_end <= t_start + 15:
        t_end = int(dur * 0.90)

    sample_ts = np.linspace(min(t_start + 4.0, t_end - 4.0), max(t_start + 8.0, t_end - 1.0), FRAMES_PER_STAGE)
    records = []
    mid_som = None
    clip_map = {}

    for idx, ts in enumerate(sample_ts):
        fr = read_frame_at(cap, float(ts))
        if fr is None:
            continue
        fid = f"{stage_code}_f{idx:02d}"
        raw_p = RAW_DIR / f"{fid}.jpg"
        som_p = SOM_DIR / f"{fid}.jpg"
        Image.fromarray(fr).save(raw_p, quality=94)
        som_img = render_som(fr, st, tile_legend, stage_code, f"f{idx:02d} t={ts:.0f}s")
        som_img.save(som_p, quality=90)
        if idx == FRAMES_PER_STAGE // 2:
            mid_som = som_img

        # Extract B4-gated 4fps preceding clip [t-0.75s, t-0.50s, t-0.25s] right here!
        ref_sm = bf_small(fr)
        last_sm = ref_sm
        prev_paths = []
        for step_k, dt in ((1, -0.25), (2, -0.50), (3, -0.75)):
            tc = float(ts) + dt
            if tc < 0.3:
                break
            cfr = read_frame_at(cap, tc)
            if cfr is None:
                break
            csm = bf_small(cfr)
            d_step = np.abs(last_sm - csm).mean(axis=2)
            d_ref = np.abs(ref_sm - csm).mean(axis=2)
            if (
                float(d_step.mean()) > 0.085
                or float(np.percentile(d_step, 75)) > 0.042
                or float(d_step.mean()) < 0.0012
                or float(d_ref.mean()) > 0.110
                or float(np.percentile(d_ref, 75)) > 0.055
            ):
                break
            cp = CLIP_DIR / f"{fid}_m{step_k}.jpg"
            Image.fromarray(cfr).save(cp, quality=92)
            prev_paths.append(str(cp))
            last_sm = csm
        prev_paths.reverse()
        clip_map[fid] = prev_paths

        records.append({
            "f": fid,
            "stage": stage_code,
            "t_sec": round(float(ts), 1),
            "raw": str(raw_p),
            "som": str(som_p),
            "rows": st["r"],
            "cols": st["c"],
        })

    cap.release()
    print(f"[{stage_code:5s}] {w}x{h} dur={dur:5.1f}s | win=[{t_start:3d}s..{t_end:3d}s] | extracted={len(records)} frames + clips", flush=True)
    return {
        "stage": stage_code, "video": str(vid_path), "w": w, "h": h, "dur": round(dur, 1),
        "records": records, "clip_map": clip_map,
        "mid_som": mid_som.resize((400, 200), Image.Resampling.BILINEAR) if mid_som else None,
    }


def main():
    print("=== STEP 1: Parallel download of 16 Phase-2 videos ===", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for st, status, sz in ex.map(fetch_one, P2_QUERIES):
            print(f"  [{st:5s}] {status} | {sz/1e6:.1f} MB", flush=True)

    print("\n=== STEP 2: Extract frames, SoM overlays & 4fps clips ===", flush=True)
    cat = json.load(gzip.open(CAT_PATH, "rt"))
    tile_legend = cat["tile_legend"]

    all_records, all_clips, stages_meta, som_panels = [], {}, [], []
    for sc, _ in P2_QUERIES:
        res = extract_stage(sc, cat["stages"][sc], tile_legend)
        if res is None:
            continue
        ms = res.pop("mid_som")
        if ms is not None:
            som_panels.append((f"{sc} mid-battle SoM ({res['w']}x{res['h']})", ms))
        all_records.extend(res["records"])
        all_clips.update(res["clip_map"])
        stages_meta.append({k: v for k, v in res.items() if k not in ("records", "clip_map")})

    make_contact_sheet(som_panels, OUT_DIR / "som_sanity_sheet.jpg", 400, 200)

    # Interleave across stages -> zero same-stage adjacent repetition!
    rng = random.Random(2027)
    by_stage = {}
    for rec in all_records:
        by_stage.setdefault(rec["stage"], []).append(rec)
    for lst in by_stage.values():
        rng.shuffle(lst)
    interleaved = []
    keys = sorted(by_stage.keys())
    max_len = max((len(v) for v in by_stage.values()), default=0)
    for k in range(max_len):
        order = keys[:]
        rng.shuffle(order)
        for sc in order:
            if k < len(by_stage[sc]):
                interleaved.append(by_stage[sc][k])

    batches = []
    for i in range(0, len(interleaved), 16):
        ch = interleaved[i:i+16]
        batches.append({"batch_id": f"p2_b{len(batches):02d}", "count": len(ch), "frames": ch})

    (OUT_DIR / "clips_map.json").write_text(json.dumps(all_clips, indent=2))
    (OUT_DIR / "manifest.json").write_text(json.dumps({
        "n_stages": len(stages_meta),
        "n_frames": len(interleaved),
        "n_batches": len(batches),
        "stages": stages_meta,
        "batches": batches,
    }, indent=2, ensure_ascii=False))
    print(f"\nPHASE-2 EXTRACT DONE! {len(stages_meta)} stages, {len(interleaved)} frames -> {len(batches)} batches!", flush=True)


if __name__ == "__main__":
    main()
