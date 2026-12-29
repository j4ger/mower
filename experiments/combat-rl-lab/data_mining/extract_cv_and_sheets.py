"""Track 2 (Pure CV) + Keyframe/Contact-Sheet Generator for Track 3 (Hybrid) & Track 4 (Pure Agent).
Processes all 3 downloaded Arknights clear videos using OpenCV (cv2) + PIL:
  1. Detects gameplay segment (battle start/end), dock-bar change events, and deploy bullet-time/drag events.
  2. Outputs Track 2 pure-CV telemetry + candidate JSONs (honest baseline: pure pixel heuristics without VLM).
  3. Outputs Track 3 Hybrid artifacts: CV-proposed event keyframes WITH exact (row, col) grid overlay + ASCII stage map.
  4. Outputs Track 4 Pure-Agent artifacts: uniform 3s-interval RAW contact sheets (NO CV proposals, NO grid overlay).
"""
import glob
import json
import math
import os
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRATCH = "/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch"
EXP = os.path.join(SCRATCH, "data_mining_exp")
STAGES = json.load(open(os.path.join(SCRATCH, "extracted_stages_v5.json")))


def ascii_stage_map(stage_id: str) -> str:
    lv = STAGES[stage_id]["level"]
    H, W = lv["height"], lv["width"]
    lines = [f"Stage {stage_id} ({lv.get('code', stage_id)}) | H={H} rows (0=VISUAL BOTTOM..{H-1}=VISUAL TOP, Arknights native y-up), W={W} cols (0=left..{W-1}=right)"]
    lines.append("Legend: M=MELEE(ground), R=RANGED(highland), A=ALL, S=RED_START, E=BLUE_GOAL, .=unbuildable")
    lines.append("     " + " ".join(f"{c:2d}" for c in range(W)))
    # Print visual top-to-bottom (r = H-1 down to 0) so ASCII visually matches the gameplay screen!
    for r in range(H - 1, -1, -1):
        row_s = []
        for c in range(W):
            t = lv["tiles"][r][c]
            if t["key"] == "tile_start" or t["key"] == "tile_flystart":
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


def draw_grid_overlay(frame_bgr: np.ndarray, H: int, W: int, label: str) -> Image.Image:
    """Overlay crisp Arknights perspective-approximate (row, col) coordinate guides for Track 3 Hybrid Agent."""
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    iw, ih = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Approximate standard 16:9 Arknights playfield trapezoid (top narrower than bottom, dock at bottom 16%)
    y_top, y_bot = int(ih * 0.14), int(ih * 0.80)
    x_top_l, x_top_r = int(iw * 0.14), int(iw * 0.86)
    x_bot_l, x_bot_r = int(iw * 0.08), int(iw * 0.92)

    for r in range(H + 1):
        v = r / H
        y = int(y_top + v * (y_bot - y_top))
        xl = int(x_top_l + v * (x_bot_l - x_top_l))
        xr = int(x_top_r + v * (x_bot_r - x_top_r))
        draw.line([(xl, y), (xr, y)], fill=(0, 255, 220, 95), width=1)
    for c in range(W + 1):
        u = c / W
        xt = int(x_top_l + u * (x_top_r - x_top_l))
        xb = int(x_bot_l + u * (x_bot_r - x_bot_l))
        draw.line([(xt, y_top), (xb, y_bot)], fill=(0, 255, 220, 95), width=1)

    for r_vis in range(H):
        # Arknights native y-up: r_sim = 0 is visual bottom, r_sim = H-1 is visual top!
        r_sim = (H - 1) - r_vis
        v = (r_vis + 0.5) / H
        y = int(y_top + v * (y_bot - y_top))
        xl = int(x_top_l + v * (x_bot_l - x_top_l))
        xr = int(x_top_r + v * (x_bot_r - x_top_r))
        for c in range(W):
            u = (c + 0.5) / W
            x = int(xl + u * (xr - xl))
            draw.text((x - 10, y - 6), f"{r_sim},{c}", fill=(255, 255, 80, 185))

    draw.rectangle([(0, 0), (iw, 22)], fill=(0, 0, 0, 180))
    draw.text((6, 4), label, fill=(255, 255, 255, 255))
    return Image.alpha_composite(img, overlay).convert("RGB")


def make_contact_sheet(images: list[Image.Image], cols: int = 3, tile_w: int = 480) -> Image.Image:
    if not images:
        return Image.new("RGB", (tile_w, 270), (0, 0, 0))
    w0, h0 = images[0].size
    tile_h = int(tile_w * h0 / w0)
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (12, 12, 16))
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        sheet.paste(im.resize((tile_w, tile_h), Image.Resampling.BILINEAR), (c * tile_w, r * tile_h))
    return sheet


def process_video(vpath: str):
    t0 = time.time()
    base = os.path.basename(vpath)
    # Filename format: {stage_id}_{vid}.mp4
    stage_id = None
    for sid in sorted(STAGES.keys(), key=len, reverse=True):
        if base.startswith(sid + "_"):
            stage_id = sid
            break
    assert stage_id is not None, f"Cannot infer stage_id from {base}"
    lv = STAGES[stage_id]["level"]
    H, W = lv["height"], lv["width"]

    cap = cv2.VideoCapture(vpath)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = n_frames / fps
    w_px = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Sample at 2 fps across the whole video for fast CV event detection
    step_f = max(1, int(round(fps / 2.0)))
    sampled = []  # (t_sec, frame_bgr, dock_vec, field_small, bright_ratio)
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step_f == 0:
            t_sec = idx / fps
            # Bottom dock bar region (y: 80%..99%, x: 10%..99%)
            dock = frame[int(h_px * 0.80) : int(h_px * 0.99), int(w_px * 0.10) : int(w_px * 0.99)]
            dock_s = cv2.resize(dock, (120, 24)).astype(np.float32)
            field = frame[int(h_px * 0.12) : int(h_px * 0.80), int(w_px * 0.08) : int(w_px * 0.92)]
            field_s = cv2.resize(field, (96, 54)).astype(np.float32)
            # Detect dark overlay / pause / bullet-time dimming or squad screen
            mean_luma = float(field_s.mean())
            sampled.append((t_sec, frame, dock_s, field_s, mean_luma))
        idx += 1
    cap.release()

    # Track 2 Pure CV event proposals: dock-bar spikes (deploy/retreat/card shift) + field-luma dips (deploy/skill bullet-time)
    dock_diffs = [0.0]
    field_diffs = [0.0]
    for i in range(1, len(sampled)):
        dock_diffs.append(float(np.abs(sampled[i][2] - sampled[i - 1][2]).mean()))
        field_diffs.append(float(np.abs(sampled[i][3] - sampled[i - 1][3]).mean()))

    dock_arr = np.array(dock_diffs)
    thr_dock = float(np.percentile(dock_arr, 82)) if len(dock_arr) > 5 else 8.0
    cv_events = []
    last_ev_t = -99.0
    for i in range(1, len(sampled)):
        t_sec = sampled[i][0]
        # Peak in dock diff (operator dragged out / retreated / card shifted) with 2.0s NMS
        if dock_diffs[i] >= max(thr_dock, 6.0) and (t_sec - last_ev_t >= 2.0):
            # Locate hotspot in field_diff between i-1 and i+1 (approximate deploy/skill location!)
            j_next = min(len(sampled) - 1, i + 1)
            fdiff_map = np.abs(sampled[j_next][3] - sampled[i - 1][3]).mean(axis=-1)  # [54, 96]
            py, px = np.unravel_index(int(np.argmax(fdiff_map)), fdiff_map.shape)
            est_r = int(np.clip(round((py + 0.5) / fdiff_map.shape[0] * H - 0.5), 0, H - 1))
            est_c = int(np.clip(round((px + 0.5) / fdiff_map.shape[1] * W - 0.5), 0, W - 1))
            cv_events.append({
                "idx": i, "t_sec": round(t_sec, 1),
                "dock_diff": round(dock_diffs[i], 2),
                "field_diff": round(field_diffs[i], 2),
                "est_row": est_r, "est_col": est_c,
            })
            last_ev_t = t_sec

    # Cap to top 18 CV event frames (always include early squad/battle start frame + mid/late peaks)
    if len(cv_events) > 16:
        # Keep first 2 (squad/opening) + top 14 by dock_diff sorted chronologically
        head = cv_events[:2]
        tail = sorted(cv_events[2:], key=lambda x: x["dock_diff"], reverse=True)[:14]
        cv_events = sorted(head + tail, key=lambda x: x["t_sec"])

    # Always include t=2s (squad preview / opening) and t=15s for squad roster visibility
    key_indices = sorted(set([min(len(sampled) - 1, 2), min(len(sampled) - 1, 10)] + [e["idx"] for e in cv_events]))
    # Keep at most 18 frames -> 2 clean 3x3 contact sheets (9 frames per sheet = crisp readable text & portraits!)
    if len(key_indices) > 18:
        step_k = len(key_indices) / 18.0
        key_indices = [key_indices[int(k * step_k)] for k in range(18)]

    # Save Track 3 (Hybrid: CV-proposed keyframes WITH grid overlay)
    t3_dir = os.path.join(EXP, "track3_hybrid", stage_id)
    os.makedirs(t3_dir, exist_ok=True)
    t3_imgs = []
    for k_i in key_indices:
        t_sec, fr, _, _, _ = sampled[k_i]
        t3_imgs.append(draw_grid_overlay(fr, H, W, f"{stage_id} t={t_sec:5.1f}s (CV proposal #{k_i})"))
    t3_sheets = []
    for si in range(0, len(t3_imgs), 9):
        sh = make_contact_sheet(t3_imgs[si : si + 9], cols=3, tile_w=540)
        sp = os.path.join(t3_dir, f"sheet_{si//9 + 1}.jpg")
        sh.save(sp, quality=88)
        t3_sheets.append(sp)
    with open(os.path.join(t3_dir, "stage_map.txt"), "w") as f:
        f.write(ascii_stage_map(stage_id) + "\n")
    with open(os.path.join(t3_dir, "cv_proposals.json"), "w") as f:
        json.dump(cv_events, f, indent=2)

    # Save Track 4 (Pure Agent: uniform raw keyframes, NO CV proposals, NO grid overlay — 18 evenly spaced frames!)
    t4_dir = os.path.join(EXP, "track4_agent", stage_id)
    os.makedirs(t4_dir, exist_ok=True)
    u_indices = np.linspace(0, max(0, len(sampled) - 1), min(18, len(sampled)), dtype=int).tolist()
    t4_imgs = []
    for ui in u_indices:
        t_sec, fr, _, _, _ = sampled[ui]
        im = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(im)
        dr.rectangle([(0, 0), (140, 22)], fill=(0, 0, 0))
        dr.text((6, 4), f"t={t_sec:5.1f}s", fill=(255, 255, 255))
        t4_imgs.append(im)
    t4_sheets = []
    for si in range(0, len(t4_imgs), 9):
        sh = make_contact_sheet(t4_imgs[si : si + 9], cols=3, tile_w=540)
        sp = os.path.join(t4_dir, f"raw_sheet_{si//9 + 1}.jpg")
        sh.save(sp, quality=88)
        t4_sheets.append(sp)
    with open(os.path.join(t4_dir, "stage_map.txt"), "w") as f:
        f.write(ascii_stage_map(stage_id) + "\n")

    # Save Track 2 Pure-CV blind report (honest programmatic-only output)
    t2_dir = os.path.join(EXP, "track2_cv")
    os.makedirs(t2_dir, exist_ok=True)
    t2_report = {
        "stage_id": stage_id,
        "video": base,
        "duration_s": round(dur, 1),
        "resolution": f"{w_px}x{h_px}",
        "cv_elapsed_s": round(time.time() - t0, 2),
        "proposed_events": len(cv_events),
        "events": cv_events,
        "limitation": "Pure pixel-diff CV detects deploy/retreat timestamps & approximate tile hotspots, but CANNOT identify operator identity, skill index, or facing direction without a portrait/icon classifier + OCR.",
    }
    with open(os.path.join(t2_dir, f"{stage_id}_cv_report.json"), "w") as f:
        json.dump(t2_report, f, indent=2)

    print(
        f"[{stage_id:10s}] {base} ({dur:.0f}s, {w_px}x{h_px}) | CV={time.time()-t0:.1f}s | "
        f"proposals={len(cv_events)} | T3 sheets={len(t3_sheets)} | T4 sheets={len(t4_sheets)}",
        flush=True,
    )


def main():
    vids = sorted(glob.glob(os.path.join(EXP, "videos", "*.mp4")))
    for vp in vids:
        process_video(vp)


if __name__ == "__main__":
    main()
