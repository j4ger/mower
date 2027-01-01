#!/usr/bin/env python3
"""Phase-1 Dataset Extractor:
1. Scans all 16 Arknights stage videos in scratch/combat_vision_mve/videos/
2. Auto-detects true battle_running window [t_start, t_end] & extracts TRUE t=0 empty bg
3. Samples N evenly spaced combat frames per stage, renders exact wz=-0.30 Z-buffered 768x384 SoM overlays
4. Generates 2 visual QA contact sheets:
   - phase1/bg_contact_sheet.jpg  (all 16 extracted t=0 backgrounds + timestamps)
   - phase1/som_sanity_sheet.jpg  (1 mid-battle SoM overlay per stage to verify grid lock!)
5. Shuffles all frames across stages (no same-stage adjacent repetition) into 16-frame Flash batches.
"""

import glob
import gzip
import json
import math
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MVE_DIR = Path("<SCRATCH_DIR>/combat_vision_mve")
VID_DIR = MVE_DIR / "videos"
OUT_DIR = MVE_DIR / "phase1"
RAW_DIR = OUT_DIR / "raw"
SOM_DIR = OUT_DIR / "som"
BG_DIR = OUT_DIR / "bg"
CAT_PATH = Path("<REPO_ROOT>/android/app/src/main/assets/combat/gamedata/stages_catalog.json.gz")

STAGES_16 = [
    "CA-5", "6-5", "OF-8", "1-7",
    "SV-7", "SN-7", "6-16", "JT8-2",
    "7-18", "RI-8", "TW-8", "WR-8",
    "AP-5", "LS-6", "CE-6", "CA-4",
]

# Unseen held-out test stages (plus 0-1 real Waydroid!)
UNSEEN_TEST_STAGES = {"CE-6", "CA-4"}
FRAMES_PER_TRAIN_STAGE = 40
FRAMES_PER_TEST_STAGE = 24
WZ_HIGH = -0.30
SOM_W, SOM_H = 768, 384


def load_font(size: int):
    cands = sorted(glob.glob("/nix/store/*dejavu*/share/fonts/truetype/DejaVuSans-Bold.ttf"))
    if cands:
        return ImageFont.truetype(cands[0], size)
    return ImageFont.load_default()


FONT_SM = load_font(12)
FONT_MD = load_font(16)
FONT_LG = load_font(22)


def detect_active_rect(rgb_np: np.ndarray) -> tuple[int, int, int, int]:
    h, w, _ = rgb_np.shape
    gray = rgb_np.mean(axis=2)
    row_ok = np.where(gray.mean(axis=1) > 8.0)[0]
    col_ok = np.where(gray.mean(axis=0) > 8.0)[0]
    if len(row_ok) < h // 2 or len(col_ok) < w // 2:
        return (0, 0, w, h)
    return (int(col_ok[0]), int(row_ok[0]), int(col_ok[-1]) + 1, int(row_ok[-1]) + 1)


def project_pt(wx: float, wy: float, wz: float, view: list[float], x0: int, y0: int, aw: int, ah: int) -> tuple[float, float]:
    ratio = ah / aw
    tan20 = math.tan(math.radians(20.0))
    cos30, sin30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    from_r, to_r = 9.0 / 16.0, 3.0 / 4.0
    ay, az = (0.0, 0.0) if ratio < from_r - 1e-5 else (
        -1.4 * (ratio - from_r) / (to_r - from_r),
        -2.8 * (ratio - from_r) / (to_r - from_r),
    )
    dx, dy, dz = wx - view[0], wy - (view[1] + ay), wz - (view[2] + az)
    ex = dx
    ey = cos30 * dy - sin30 * dz
    ez = -sin30 * dy - cos30 * dz
    nx = ((ratio / tan20) * ex) / (-ez)
    ny = ((1.0 / tan20) * ey) / (-ez)
    return (x0 + (nx + 1.0) * 0.5 * aw, y0 + (1.0 - ny) * 0.5 * ah)


def render_som(rgb_np: np.ndarray, st: dict, tile_legend: dict, stage_code: str, tag: str) -> Image.Image:
    """Render exact wz=-0.30 Z-buffered 768x384 Set-of-Mark grid overlay."""
    h, w, _ = rgb_np.shape
    x0, y0, x1, y1 = detect_active_rect(rgb_np)
    aw, ah = x1 - x0, y1 - y0
    # Crop active area & resize to 768x384? Wait: preserve aspect by cropping battlefield + HUD cleanly
    # Actually in Round 2/3 we resized the full active frame (16:9) to 768x432 or cropped to 768x384.
    # Let's crop y=[0.00..0.888] of active frame (removes only bottom card dock bottom edge) -> exact 16:8 = 2:1 -> 768x384!
    cy0 = y0
    cy1 = y0 + int(round(ah * 0.8889))
    cx0, cx1 = x0, x1
    cw, ch = cx1 - cx0, cy1 - cy0

    base = Image.fromarray(rgb_np[cy0:cy1, cx0:cx1]).resize((SOM_W, SOM_H), Image.Resampling.BILINEAR).convert("RGBA")
    overlay = Image.new("RGBA", (SOM_W, SOM_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    rows, cols, g, view = st["r"], st["c"], st["g"], st["v"]

    def to_som(px, py):
        return ((px - cx0) / cw * SOM_W, (py - cy0) / ch * SOM_H)

    def poly(r, c, wz):
        wx, wy = c - (cols - 1) * 0.5, r - (rows - 1) * 0.5
        return [
            to_som(*project_pt(wx - 0.5, wy - 0.5, wz, view, x0, y0, aw, ah)),
            to_som(*project_pt(wx + 0.5, wy - 0.5, wz, view, x0, y0, aw, ah)),
            to_som(*project_pt(wx + 0.5, wy + 0.5, wz, view, x0, y0, aw, ah)),
            to_som(*project_pt(wx - 0.5, wy + 0.5, wz, view, x0, y0, aw, ah)),
        ]

    def center(r, c, wz):
        wx, wy = c - (cols - 1) * 0.5, r - (rows - 1) * 0.5
        return to_som(*project_pt(wx, wy, wz, view, x0, y0, aw, ah))

    # Draw ground polygons first, then elevated top faces (Z-buffered painter's order back-to-front!)
    for r in range(rows - 1, -1, -1):
        for c in range(cols):
            ch_t = g[r * cols + c]
            h_t, _, tk = tile_legend[ch_t]
            h_t = int(h_t)
            if tk == "tile_forbidden":
                continue
            if h_t == 0:
                p = poly(r, c, 0.0)
                if tk in ("tile_start", "tile_flystart"):
                    col = (255, 70, 70, 175)
                elif tk == "tile_end":
                    col = (70, 170, 255, 175)
                else:
                    col = (0, 240, 220, 125)
                draw.polygon(p, outline=col)

    for r in range(rows - 1, -1, -1):
        for c in range(cols):
            ch_t = g[r * cols + c]
            h_t, _, tk = tile_legend[ch_t]
            h_t = int(h_t)
            if tk == "tile_forbidden":
                continue
            if h_t > 0:
                tp = poly(r, c, WZ_HIGH)
                draw.polygon(tp, outline=(255, 210, 60, 150))

    # Draw crisp compact labels `r,c` at tile centers
    for r in range(rows):
        for c in range(cols):
            ch_t = g[r * cols + c]
            h_t, _, tk = tile_legend[ch_t]
            h_t = int(h_t)
            if tk == "tile_forbidden":
                continue
            cx, cy = center(r, c, WZ_HIGH if h_t > 0 else 0.0)
            if not (6 <= cx <= SOM_W - 22 and 6 <= cy <= SOM_H - 14):
                continue
            lbl = f"{r},{c}"
            # Put label slightly toward bottom of tile so enemies' bodies remain unobscured
            tx, ty = int(cx - 10), int(cy + 2)
            # Thin dark outline for readability on snow & volcanic maps
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                draw.text((tx + dx, ty + dy), lbl, fill=(0, 0, 0, 210), font=FONT_SM)
            txt_col = (255, 235, 110, 225) if h_t > 0 else (180, 255, 250, 225)
            draw.text((tx, ty), lbl, fill=txt_col, font=FONT_SM)

    out = Image.alpha_composite(base, overlay).convert("RGB")
    d2 = ImageDraw.Draw(out)
    d2.rectangle([0, 0, 210, 20], fill=(0, 0, 0))
    d2.text((5, 2), f"{stage_code} | {tag} ({rows}x{cols})", fill=(255, 255, 255), font=FONT_SM)
    return out


def read_frame_at(cap: cv2.VideoCapture, t_sec: float) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
    ok, bgr = cap.read()
    if not ok or bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def bf_thumb(rgb: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = detect_active_rect(rgb)
    aw, ah = x1 - x0, y1 - y0
    cx0, cy0 = x0 + int(aw * 0.04), y0 + int(ah * 0.08)
    cx1, cy1 = x1 - int(aw * 0.04), y0 + int(ah * 0.82)
    crop = rgb[cy0:cy1, cx0:cx1]
    return cv2.resize(crop, (192, 112), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def process_stage(stage_code: str, st: dict, tile_legend: dict) -> dict | None:
    vid_path = VID_DIR / f"{stage_code}.mp4"
    if not vid_path.exists():
        print(f"[SKIP] Missing {vid_path}", flush=True)
        return None

    cap = cv2.VideoCapture(str(vid_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    dur = n_frames / max(fps, 1.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if dur < 20.0:
        cap.release()
        print(f"[SKIP] {stage_code} too short ({dur:.1f}s)", flush=True)
        return None

    # 1. Compute reference battle median from 25 frames in [18%, 85%] of video
    ref_thumbs = []
    for frac in np.linspace(0.18, 0.85, 25):
        fr = read_frame_at(cap, dur * float(frac))
        if fr is not None and fr.mean() > 20.0:
            ref_thumbs.append(bf_thumb(fr))
    if len(ref_thumbs) < 8:
        cap.release()
        print(f"[SKIP] {stage_code} too few valid ref frames", flush=True)
        return None
    med_thumb = np.median(np.stack(ref_thumbs, axis=0), axis=0)

    # 2. Scan 1 fps across full video to detect exact battle_running window [t_start, t_end]
    scan_ts = list(range(1, int(dur) - 1, 1))
    diffs = []
    for t in scan_ts:
        fr = read_frame_at(cap, float(t))
        if fr is None or fr.mean() < 20.0:
            diffs.append((t, 1.0))
        else:
            th = bf_thumb(fr)
            d = float(np.abs(th - med_thumb).mean())
            diffs.append((t, d))

    # Adaptive threshold: battle frames cluster near min_diff (typically 0.03-0.09); menus are >0.18-0.35
    d_vals = sorted(d for _, d in diffs)
    p25 = d_vals[len(d_vals) // 4]
    thresh_in = min(0.15, max(0.085, p25 * 2.1 + 0.02))

    # Find earliest run of >= 3 consecutive seconds inside battle_running
    t_start = None
    for i in range(len(diffs) - 2):
        if diffs[i][1] < thresh_in and diffs[i + 1][1] < thresh_in and diffs[i + 2][1] < thresh_in:
            t_start = diffs[i][0]
            break
    if t_start is None:
        t_start = int(dur * 0.10)

    # Find latest run of >= 3 consecutive seconds inside battle_running
    t_end = None
    for i in range(len(diffs) - 1, 1, -1):
        if diffs[i][1] < thresh_in + 0.03 and diffs[i - 1][1] < thresh_in + 0.03 and diffs[i - 2][1] < thresh_in + 0.03:
            t_end = diffs[i][0]
            break
    if t_end is None or t_end <= t_start + 15:
        t_end = int(dur * 0.90)

    # 3. Extract TRUE t=0 empty background!
    # Pick t_bg = t_start + 1.5s (past fade-in, before operators deploy!), or check t_start + [1.0, 2.0, 3.0]
    # and choose the one with lowest diff vs med_thumb (skips transient "START" white flash!).
    bg_cands = []
    for dt in (1.0, 2.0, 3.0, 4.0):
        tb = min(t_start + dt, t_end - 5)
        fr = read_frame_at(cap, float(tb))
        if fr is not None:
            d = float(np.abs(bf_thumb(fr) - med_thumb).mean())
            bg_cands.append((d, tb, fr))
    bg_cands.sort(key=lambda x: x[0])
    bg_diff, t_bg, bg_rgb = bg_cands[0]
    bg_path = BG_DIR / f"bg_{stage_code}.jpg"
    Image.fromarray(bg_rgb).save(bg_path, quality=95)

    # 4. Sample evenly spaced combat frames inside [t_start + 4s, t_end - 1s]
    n_want = FRAMES_PER_TEST_STAGE if stage_code in UNSEEN_TEST_STAGES else FRAMES_PER_TRAIN_STAGE
    t_lo = min(t_start + 4.0, t_end - 4.0)
    t_hi = max(t_lo + 4.0, t_end - 1.0)
    sample_ts = np.linspace(t_lo, t_hi, n_want)

    records = []
    mid_som_img = None
    for idx, ts in enumerate(sample_ts):
        fr = read_frame_at(cap, float(ts))
        if fr is None:
            continue
        f_id = f"{stage_code}_f{idx:02d}"
        raw_p = RAW_DIR / f"{f_id}.jpg"
        som_p = SOM_DIR / f"{f_id}.jpg"
        Image.fromarray(fr).save(raw_p, quality=94)
        som_img = render_som(fr, st, tile_legend, stage_code, f"f{idx:02d} t={ts:.0f}s")
        som_img.save(som_p, quality=90)
        if idx == n_want // 2:
            mid_som_img = som_img
        records.append({
            "f": f_id,
            "stage": stage_code,
            "split_role": "unseen_test" if stage_code in UNSEEN_TEST_STAGES else "train_pool",
            "t_sec": round(float(ts), 1),
            "raw": str(raw_p),
            "som": str(som_p),
            "bg": str(bg_path),
            "rows": st["r"],
            "cols": st["c"],
        })

    cap.release()
    print(
        f"[{stage_code:5s}] {w}x{h} dur={dur:5.1f}s | win=[{t_start:3d}s..{t_end:3d}s] "
        f"| t_bg={t_bg:4.1f}s (diff={bg_diff:.3f}, thr={thresh_in:.3f}) | extracted={len(records)} frames",
        flush=True,
    )
    return {
        "stage": stage_code,
        "video": str(vid_path),
        "w": w,
        "h": h,
        "dur": round(dur, 1),
        "t_start": t_start,
        "t_end": t_end,
        "t_bg": round(t_bg, 1),
        "bg_diff": round(bg_diff, 4),
        "bg_path": str(bg_path),
        "records": records,
        "bg_thumb": Image.fromarray(bg_rgb).resize((400, 225), Image.Resampling.BILINEAR),
        "mid_som": mid_som_img.resize((400, 200), Image.Resampling.BILINEAR) if mid_som_img else None,
    }


def make_contact_sheet(panels: list[tuple[str, Image.Image]], out_path: Path, cell_w: int, cell_h: int):
    cols = 4
    rows = math.ceil(len(panels) / cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for i, (caption, im) in enumerate(panels):
        r, c = divmod(i, cols)
        sheet.paste(im.resize((cell_w, cell_h), Image.Resampling.BILINEAR), (c * cell_w, r * cell_h))
        draw.rectangle([c * cell_w, r * cell_h, c * cell_w + cell_w, r * cell_h + 22], fill=(0, 0, 0))
        draw.text((c * cell_w + 5, r * cell_h + 3), caption, fill=(255, 255, 0), font=FONT_SM)
    sheet.save(out_path, quality=92)
    print(f"Saved contact sheet -> {out_path}", flush=True)


def main():
    for d in (OUT_DIR, RAW_DIR, SOM_DIR, BG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    cat = json.load(gzip.open(CAT_PATH, "rt"))
    tile_legend = cat["tile_legend"]

    stages_meta = []
    all_records = []
    bg_panels = []
    som_panels = []

    for sc in STAGES_16:
        if sc not in cat["stages"]:
            print(f"[WARN] {sc} not in catalog!", flush=True)
            continue
        res = process_stage(sc, cat["stages"][sc], tile_legend)
        if res is None:
            continue
        bg_panels.append((f"{sc} t_bg={res['t_bg']}s (d={res['bg_diff']:.3f})", res.pop("bg_thumb")))
        ms = res.pop("mid_som")
        if ms is not None:
            som_panels.append((f"{sc} mid-battle SoM ({res['w']}x{res['h']})", ms))
        all_records.extend(res["records"])
        stages_meta.append({k: v for k, v in res.items() if k != "records"})

    make_contact_sheet(bg_panels, OUT_DIR / "bg_contact_sheet.jpg", 400, 225)
    make_contact_sheet(som_panels, OUT_DIR / "som_sanity_sheet.jpg", 400, 200)

    # Shuffle across stages (stratified round-robin + seeded shuffle so each 16-frame batch spans ALL 16 stages!)
    rng = random.Random(2026)
    by_stage = {}
    for rec in all_records:
        by_stage.setdefault(rec["stage"], []).append(rec)
    for lst in by_stage.values():
        rng.shuffle(lst)

    # Interleave one frame from each stage per batch -> ZERO consecutive same-stage frames!
    interleaved = []
    stage_keys = sorted(by_stage.keys())
    max_len = max(len(v) for v in by_stage.values())
    for k in range(max_len):
        order = stage_keys[:]
        rng.shuffle(order)
        for sc in order:
            if k < len(by_stage[sc]):
                interleaved.append(by_stage[sc][k])

    batch_size = 16
    batches = []
    for b_idx in range(0, len(interleaved), batch_size):
        chunk = interleaved[b_idx:b_idx + batch_size]
        batches.append({
            "batch_id": f"b{len(batches):02d}",
            "count": len(chunk),
            "frames": chunk,
        })

    manifest = {
        "n_stages": len(stages_meta),
        "n_frames": len(interleaved),
        "n_batches": len(batches),
        "batch_size": batch_size,
        "unseen_test_stages": sorted(UNSEEN_TEST_STAGES),
        "stages": stages_meta,
        "batches": batches,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"\nDONE! {len(stages_meta)} stages, {len(interleaved)} frames -> {len(batches)} shuffled batches in {OUT_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
