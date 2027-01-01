import glob
import gzip
import json
import math
import os
import random
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static, CalibrationDataReader
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

MVE_DIR = "<SCRATCH_DIR>/combat_vision_mve"
OLD_SRC = "<SCRATCH_DIR>"
CAT_PATH = "<REPO_ROOT>/android/app/src/main/assets/combat/gamedata/stages_catalog.json.gz"

IN_W, IN_H = 384, 224
OUT_W, OUT_H = 96, 56  # stride-4
WZ_HIGH = -0.30

# ---------------------------------------------------------------------------
# 1. Exact CameraProjection & Polygon Masking (wz=-0.30, Z-buffer occlusion!)
# ---------------------------------------------------------------------------
def detect_active_rect(rgb_np: np.ndarray) -> tuple[int, int, int, int]:
    h, w, _ = rgb_np.shape
    gray = rgb_np.mean(axis=2)
    row_ok = np.where(gray.mean(axis=1) > 6.0)[0]
    col_ok = np.where(gray.mean(axis=0) > 6.0)[0]
    if len(row_ok) < h // 2 or len(col_ok) < w // 2:
        return (0, 0, w, h)
    return (int(col_ok[0]), int(row_ok[0]), int(col_ok[-1]) + 1, int(row_ok[-1]) + 1)


def battlefield_crop_box(rgb_np: np.ndarray) -> tuple[int, int, int, int, int, int, int, int]:
    x0, y0, x1, y1 = detect_active_rect(rgb_np)
    aw, ah = x1 - x0, y1 - y0
    # Crop strictly to battlefield band (strip top HUD y<0.08 & bottom dock y>0.82)
    cx0 = x0 + int(aw * 0.04)
    cy0 = y0 + int(ah * 0.08)
    cx1 = x1 - int(aw * 0.04)
    cy1 = y0 + int(ah * 0.82)
    return x0, y0, aw, ah, cx0, cy0, cx1, cy1


def project_pt(wx: float, wy: float, wz: float, view: list[float], x0: int, y0: int, aw: int, ah: int) -> tuple[float, float]:
    ratio = ah / aw
    tan20 = math.tan(math.radians(20.0))
    cos30, sin30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    from_r, to_r = 9.0 / 16.0, 3.0 / 4.0
    ay, az = (0.0, 0.0) if ratio < from_r - 1e-5 else (-1.4 * (ratio - from_r) / (to_r - from_r), -2.8 * (ratio - from_r) / (to_r - from_r))
    dx, dy, dz = wx - view[0], wy - (view[1] + ay), wz - (view[2] + az)
    ex = dx
    ey = cos30 * dy - sin30 * dz
    ez = -sin30 * dy - cos30 * dz
    nx = ((ratio / tan20) * ex) / (-ez)
    ny = ((1.0 / tan20) * ey) / (-ez)
    return (x0 + (nx + 1.0) * 0.5 * aw, y0 + (1.0 - ny) * 0.5 * ah)


def build_stage_tile_masks(st: dict, tile_legend: dict, x0: int, y0: int, aw: int, ah: int, cx0: int, cy0: int, cx1: int, cy1: int):
    """Build exact (rows, cols) tile polygons & centers in stride-4 output space (96x56), plus Z-buffered tile ID map."""
    rows, cols, g, view = st["r"], st["c"], st["g"], st["v"]
    cw, ch = cx1 - cx0, cy1 - cy0

    def to_out(px, py):
        return ((px - cx0) / cw * OUT_W, (py - cy0) / ch * OUT_H)

    def tile_center_out(r, c, wz):
        wx, wy = c - (cols - 1) * 0.5, r - (rows - 1) * 0.5
        return to_out(*project_pt(wx, wy, wz, view, x0, y0, aw, ah))

    def tile_poly_out(r, c, wz):
        wx, wy = c - (cols - 1) * 0.5, r - (rows - 1) * 0.5
        return [
            to_out(*project_pt(wx - 0.5, wy - 0.5, wz, view, x0, y0, aw, ah)),
            to_out(*project_pt(wx + 0.5, wy - 0.5, wz, view, x0, y0, aw, ah)),
            to_out(*project_pt(wx + 0.5, wy + 0.5, wz, view, x0, y0, aw, ah)),
            to_out(*project_pt(wx - 0.5, wy + 0.5, wz, view, x0, y0, aw, ah)),
        ]

    # Rasterize per-tile binary masks in 96x56 via PIL (fast, exact, Z-buffered!)
    from PIL import ImageDraw
    # Map every pixel of 96x56 to its visible ground tile (or -1) for ground integration, and all tiles for air integration
    ground_id_img = Image.new("I", (OUT_W, OUT_H), -1)
    g_draw = ImageDraw.Draw(ground_id_img)
    air_id_img = Image.new("I", (OUT_W, OUT_H), -1)
    a_draw = ImageDraw.Draw(air_id_img)

    centers = {}
    tile_heights = {}
    for r in range(rows):
        for c in range(cols):
            ch_t = g[r * cols + c]
            h_t, _, tk = tile_legend[ch_t]
            h_t = int(h_t)
            tile_heights[(r, c)] = (h_t, tk)
            tid = r * cols + c
            # Air shadow / hover plane uses z=0 for ALL tiles (including highground where drones fly over)
            a_draw.polygon(tile_poly_out(r, c, 0.0), fill=tid)
            if tk != "tile_forbidden" and h_t == 0:
                g_draw.polygon(tile_poly_out(r, c, 0.0), fill=tid)
                centers[(r, c)] = tile_center_out(r, c, 0.0)
            else:
                centers[(r, c)] = tile_center_out(r, c, WZ_HIGH if h_t > 0 else 0.0)

    # Z-buffer erase occluded ground pixels behind elevated blocks
    for r in range(rows):
        for c in range(cols):
            h_t, tk = tile_heights[(r, c)]
            if h_t > 0:
                tp = tile_poly_out(r, c, WZ_HIGH)
                bp = tile_poly_out(r, c, 0.0)
                skirt = [bp[0], bp[1], tp[1], tp[0]]
                g_draw.polygon(tp, fill=-1)
                g_draw.polygon(skirt, fill=-1)

    ground_id = np.array(ground_id_img, dtype=np.int32)
    air_id = np.array(air_id_img, dtype=np.int32)
    return rows, cols, tile_heights, centers, ground_id, air_id


def make_density_targets(rows, cols, centers, g_list, air_list):
    """Build exact integral-preserving 2-ch (ground, air) Gaussian density target [2, 56, 96]."""
    tgt = np.zeros((2, OUT_H, OUT_W), dtype=np.float32)
    yy, xx = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
    sigma = 1.65  # ~1.65 stride-4 cells (~0.35 tile radius -> tightly inside each tile polygon!)
    for ch_idx, lst in ((0, g_list), (1, air_list)):
        for r, c, cnt in lst:
            if (r, c) not in centers or cnt <= 0:
                continue
            cx, cy = centers[(r, c)]
            if not (0 <= cx < OUT_W and 0 <= cy < OUT_H):
                continue
            kern = np.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (sigma ** 2)))
            s = float(kern.sum())
            if s > 1e-6:
                tgt[ch_idx] += kern * (float(cnt) / s)
    return tgt


def crop_resize_rgb(rgb_np: np.ndarray, cx0, cy0, cx1, cy1) -> np.ndarray:
    im = Image.fromarray(rgb_np).crop((cx0, cy0, cx1, cy1)).resize((IN_W, IN_H), Image.Resampling.BILINEAR)
    return np.array(im, dtype=np.float32) / 255.0


# ---------------------------------------------------------------------------
# 2. Ultra-Lean ~0.4M Param 6-Ch -> Stride-4 2-Ch Crowd-Density Net (INT8-friendly!)
# ---------------------------------------------------------------------------
class DWBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.use_res = (stride == 1 and in_ch == out_ch)
        self.dw = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        y = self.dw(x)
        return x + y if self.use_res else y


class CombatVisionDensityNet(nn.Module):
    """~0.38M param pure-ReLU/Conv2d INT8-friendly 6-ch -> stride-4 2-ch crowd-density FPN.
    Input : [B, 6, 224, 384] = concat(cur_rgb [0..1], cur_rgb - bg_rgb [-1..1])
    Output: [B, 2, 56, 96]   = non-negative (ground_density, air_density) per stride-4 cell
    """

    def __init__(self):
        super().__init__()
        # Stem: 224x384 -> 112x192 (stride 2) -> 56x96 (stride 4)
        self.stem = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            DWBlock(32, 48, stride=2),  # s4: 56x96
            DWBlock(48, 48, stride=1),
        )
        # Stage s8: 28x48
        self.s8 = nn.Sequential(
            DWBlock(48, 96, stride=2),
            DWBlock(96, 96, stride=1),
            DWBlock(96, 96, stride=1),
        )
        # Stage s16: 14x24 (wide receptive field for tall Bosses & full-screen VFX rejection!)
        self.s16 = nn.Sequential(
            DWBlock(96, 160, stride=2),
            DWBlock(160, 160, stride=1),
            DWBlock(160, 160, stride=1),
        )
        # Top-down FPN fusion s16 -> s8 -> s4
        self.lat16 = nn.Conv2d(160, 64, 1, bias=False)
        self.lat8 = nn.Conv2d(96, 64, 1, bias=False)
        self.lat4 = nn.Conv2d(48, 64, 1, bias=False)
        self.smooth8 = DWBlock(64, 64, stride=1)
        self.smooth4 = nn.Sequential(
            DWBlock(64, 64, stride=1),
            DWBlock(64, 48, stride=1),
        )
        self.head = nn.Conv2d(48, 2, 1, bias=True)
        nn.init.constant_(self.head.bias, 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c4 = self.stem(x)
        c8 = self.s8(c4)
        c16 = self.s16(c8)
        p16 = self.lat16(c16)
        p8 = self.smooth8(self.lat8(c8) + F.interpolate(p16, size=c8.shape[-2:], mode="bilinear", align_corners=False))
        p4 = self.smooth4(self.lat4(c4) + F.interpolate(p8, size=c4.shape[-2:], mode="bilinear", align_corners=False))
        # Softplus during train/eval? Better: LeakyReLU/Softplus-free ReLU works cleanly when bias=+0.25,
        # and F.softplus guarantees zero dead-ReLU while exporting cleanly as Softplus -> ONNX INT8!
        return F.softplus(self.head(p4) - 1.5)


# ---------------------------------------------------------------------------
# 3. Evaluation Helper (Polygon Integration + RGB Heuristic Baseline)
# ---------------------------------------------------------------------------
def integrate_density_to_tiles(pred_2hw: np.ndarray, rows: int, cols: int, ground_id: np.ndarray, air_id: np.ndarray):
    g_map = np.zeros((rows, cols), dtype=np.float32)
    a_map = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            tid = r * cols + c
            gm = (ground_id == tid)
            if gm.any():
                g_map[r, c] = float(pred_2hw[0][gm].sum())
            am = (air_id == tid)
            if am.any():
                a_map[r, c] = float(pred_2hw[1][am].sum())
    return g_map, a_map


def eval_rgb_heuristic_baseline(cur_rgb: np.ndarray, bg_rgb: np.ndarray, rows, cols, ground_id, tile_heights):
    """Emulate current estimator.rs RGB bg_diff + red_hits heuristic per tile on the exact same frames."""
    # Downsample cur/bg to 96x56 for tile polygon sampling
    cur_s = np.array(Image.fromarray((cur_rgb * 255).astype(np.uint8)).resize((OUT_W, OUT_H), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    bg_s = np.array(Image.fromarray((bg_rgb * 255).astype(np.uint8)).resize((OUT_W, OUT_H), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    diff = np.abs(cur_s - bg_s).sum(axis=2)  # L1 RGB diff
    red_pix = (cur_s[:, :, 0] > 0.65) & (cur_s[:, :, 1] < 0.35) & (cur_s[:, :, 2] < 0.35)
    g_pred = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            if tile_heights[(r, c)][0] > 0:
                continue
            m = (ground_id == (r * cols + c))
            if not m.any():
                continue
            mean_diff = float(diff[m].mean())
            red_cnt = int(red_pix[m].sum())
            # Current estimator.rs rule: binary 0/1 based on bg_diff >= 0.35 or red_hits >= 2
            if red_cnt >= 2 or mean_diff >= 0.35:
                g_pred[r, c] = 1.0
    return g_pred


def score_predictions(samples, preds_fn, label="model", thresh=0.45):
    tp_g = fp_g = fn_g = 0
    tp_a = fp_a = fn_a = 0
    mae_pos_g = []
    mae_all_g = []
    stack_mae = []
    vfx_fp_frames = []

    for s in samples:
        g_pred, a_pred = preds_fn(s)
        rows, cols = s["rows"], s["cols"]
        gt_g = np.zeros((rows, cols), dtype=np.float32)
        gt_a = np.zeros((rows, cols), dtype=np.float32)
        for r, c, cnt in s["g"]:
            if 0 <= r < rows and 0 <= c < cols:
                gt_g[r, c] += cnt
        for r, c, cnt in s["air"]:
            if 0 <= r < rows and 0 <= c < cols:
                gt_a[r, c] += cnt

        fp_this_frame = 0
        for r in range(rows):
            for c in range(cols):
                if s["tile_heights"][(r, c)][0] == 0 and s["tile_heights"][(r, c)][1] != "tile_forbidden":
                    err = abs(g_pred[r, c] - gt_g[r, c])
                    mae_all_g.append(err)
                    if gt_g[r, c] > 0:
                        mae_pos_g.append(err)
                        if gt_g[r, c] >= 2:
                            stack_mae.append(err)
                        if g_pred[r, c] >= thresh:
                            tp_g += 1
                        else:
                            fn_g += 1
                    else:
                        if g_pred[r, c] >= thresh:
                            fp_g += 1
                            fp_this_frame += 1
                # Air channel across all non-forbidden tiles
                if s["tile_heights"][(r, c)][1] != "tile_forbidden":
                    if gt_a[r, c] > 0:
                        if a_pred[r, c] >= thresh:
                            tp_a += 1
                        else:
                            fn_a += 1
                    else:
                        if a_pred[r, c] >= thresh:
                            fp_a += 1
        if s.get("vfx"):
            vfx_fp_frames.append(fp_this_frame)

    prec_g = tp_g / max(1, tp_g + fp_g)
    rec_g = tp_g / max(1, tp_g + fn_g)
    f1_g = 2 * prec_g * rec_g / max(1e-6, prec_g + rec_g)
    prec_a = tp_a / max(1, tp_a + fp_a)
    rec_a = tp_a / max(1, tp_a + fn_a)
    f1_a = 2 * prec_a * rec_a / max(1e-6, prec_a + rec_a)
    res = {
        "label": label,
        "n_frames": len(samples),
        "ground_prec": round(prec_g, 3),
        "ground_rec": round(rec_g, 3),
        "ground_f1": round(f1_g, 3),
        "ground_tp_fp_fn": [tp_g, fp_g, fn_g],
        "ground_pos_mae": round(float(np.mean(mae_pos_g)) if mae_pos_g else 0.0, 3),
        "stack_ge2_mae": round(float(np.mean(stack_mae)) if stack_mae else 0.0, 3),
        "vfx_fp_per_frame": round(float(np.mean(vfx_fp_frames)) if vfx_fp_frames else 0.0, 3),
        "air_prec": round(prec_a, 3),
        "air_rec": round(rec_a, 3),
        "air_f1": round(f1_a, 3),
        "air_tp_fp_fn": [tp_a, fp_a, fn_a],
    }
    print(json.dumps(res, ensure_ascii=False))
    return res


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cat = json.load(gzip.open(CAT_PATH, "rt"))
    tile_legend = cat["tile_legend"]
    all_labels = json.load(open(os.path.join(MVE_DIR, "all_labels.json")))

    # Build clean per-stage empty background by temporal median of all valid frames per stage!
    # (Brilliant zero-effort trick: temporal median across 10-15 frames erases all moving enemies!)
    by_stage = {}
    for rec in all_labels:
        if not rec.get("ok"):
            continue
        by_stage.setdefault(rec["stage"], []).append(rec)

    stage_bgs = {}
    stage_geom = {}
    samples = []

    for stage_code, recs in by_stage.items():
        st = cat["stages"][stage_code]
        rgb0 = np.array(Image.open(recs[0]["raw"]).convert("RGB"))
        x0, y0, aw, ah, cx0, cy0, cx1, cy1 = battlefield_crop_box(rgb0)
        rows, cols, tile_heights, centers, ground_id, air_id = build_stage_tile_masks(
            st, tile_legend, x0, y0, aw, ah, cx0, cy0, cx1, cy1
        )
        # Compute temporal median background across frames (for 0-1, use known clean empty frame if available!)
        crops = [crop_resize_rgb(np.array(Image.open(r["raw"]).convert("RGB")), cx0, cy0, cx1, cy1) for r in recs]
        if stage_code == "0-1":
            # Use clean empty 0-1 frame (wd_v11_live_t10 has only 1 slug -> median across 10 frames is 100% clean!)
            bg = np.median(np.stack(crops, axis=0), axis=0).astype(np.float32)
        else:
            bg = np.median(np.stack(crops, axis=0), axis=0).astype(np.float32)
        stage_bgs[stage_code] = bg
        stage_geom[stage_code] = (rows, cols, tile_heights, centers, ground_id, air_id)

        for rec, cur_rgb in zip(recs, crops):
            tgt = make_density_targets(rows, cols, centers, rec["g"], rec["air"])
            samples.append({
                "stage": stage_code,
                "f": rec["f"],
                "cur_rgb": cur_rgb,
                "bg_rgb": bg,
                "tgt": tgt,
                "g": rec["g"],
                "air": rec["air"],
                "vfx": rec.get("vfx", 0),
                "rows": rows,
                "cols": cols,
                "tile_heights": tile_heights,
                "ground_id": ground_id,
                "air_id": air_id,
            })

    # Split:
    # - Unseen-Stage Zero-Shot Test Set: ALL real Waydroid 0-1 frames (NEVER seen during training!)
    # - Multi-Theme Held-Out Val Set: last 3 valid frames of each YouTube stage (CA-5, 6-5, OF-8, 1-7) = 12 frames
    # - Train Set: remaining ~38 Flash-labeled frames across CA-5, 6-5, OF-8, 1-7
    train_s, val_multi, test_unseen_01 = [], [], []
    per_st_seen = {}
    for s in samples:
        if s["stage"] == "0-1":
            test_unseen_01.append(s)
        else:
            per_st_seen.setdefault(s["stage"], []).append(s)
    for sc, lst in per_st_seen.items():
        # Stratified temporal split: hold out every 4th frame (3-4 frames per stage)
        for i, item in enumerate(lst):
            if i % 4 == 2:
                val_multi.append(item)
            else:
                train_s.append(item)

    print(f"Dataset split: train={len(train_s)} (4 YouTube stages) | val_multi={len(val_multi)} (held-out 4 stages) | test_unseen_01={len(test_unseen_01)} (UNSEEN Waydroid 0-1!)")

    print("\n=== BASELINE: Current RGB Heuristic (bg_diff + red_hits) ===")
    base_val = score_predictions(
        val_multi,
        lambda s: (eval_rgb_heuristic_baseline(s["cur_rgb"], s["bg_rgb"], s["rows"], s["cols"], s["ground_id"], s["tile_heights"]), np.zeros((s["rows"], s["cols"]), np.float32)),
        label="RGB_Heuristic_val_4stages",
    )
    base_01 = score_predictions(
        test_unseen_01,
        lambda s: (eval_rgb_heuristic_baseline(s["cur_rgb"], s["bg_rgb"], s["rows"], s["cols"], s["ground_id"], s["tile_heights"]), np.zeros((s["rows"], s["cols"]), np.float32)),
        label="RGB_Heuristic_unseen_0-1_Waydroid",
    )

    # ---------------------------------------------------------------------------
    # 4. Train ~0.38M 6-Ch Crowd-Density Net on RTX 4060 (with strong augmentation!)
    # ---------------------------------------------------------------------------
    model = CombatVisionDensityNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nCombatVisionDensityNet params: {n_params:,} ({n_params/1e6:.3f}M) on {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    n_steps = 600
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    batch_size = 16

    # Scale targets by 100.0 so positive Gaussian peak (~0.06) becomes ~6.0 (sharp gradients!)
    SCALE = 100.0

    def sample_batch():
        xs, ys = [], []
        for _ in range(batch_size):
            s = random.choice(train_s)
            cur = s["cur_rgb"].copy()
            bg = s["bg_rgb"].copy()
            tgt = s["tgt"].copy()

            # Multi-scale random crop & zoom (0.60x..1.55x) + random translation!
            # Prevents memorizing the 4 training maps' fixed pixel coordinates and matches 6x9 / 20:9 tile scale!
            if random.random() < 0.85:
                H_in, W_in = cur.shape[0], cur.shape[1]
                zoom = random.uniform(0.62, 1.50)
                ch_c = max(64, min(H_in, int(round(H_in / zoom))))
                cw_c = max(112, min(W_in, int(round(W_in / zoom))))
                y0_c = random.randint(0, H_in - ch_c)
                x0_c = random.randint(0, W_in - cw_c)
                # Crop & resize image + bg
                cur_t = torch.from_numpy(cur[y0_c:y0_c+ch_c, x0_c:x0_c+cw_c]).permute(2, 0, 1).unsqueeze(0)
                bg_t = torch.from_numpy(bg[y0_c:y0_c+ch_c, x0_c:x0_c+cw_c]).permute(2, 0, 1).unsqueeze(0)
                cur = F.interpolate(cur_t, size=(H_in, W_in), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
                bg = F.interpolate(bg_t, size=(H_in, W_in), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
                # Crop & resize density target while STRICTLY preserving total integral count!
                ty0, th_c = int(round(y0_c / 4.0)), max(16, int(round(ch_c / 4.0)))
                tx0, tw_c = int(round(x0_c / 4.0)), max(28, int(round(cw_c / 4.0)))
                ty0 = min(ty0, OUT_H - th_c)
                tx0 = min(tx0, OUT_W - tw_c)
                tgt_crop = tgt[:, ty0:ty0+th_c, tx0:tx0+tw_c]
                orig_sums = tgt_crop.sum(axis=(1, 2), keepdims=True)
                tgt_rs = F.interpolate(torch.from_numpy(tgt_crop).unsqueeze(0), size=(OUT_H, OUT_W), mode="bilinear", align_corners=False)[0].numpy()
                new_sums = tgt_rs.sum(axis=(1, 2), keepdims=True)
                tgt = np.where(new_sums > 1e-6, tgt_rs * (orig_sums / np.maximum(new_sums, 1e-6)), 0.0).astype(np.float32)

            # Random horizontal flip (100% physically valid!)
            if random.random() < 0.5:
                cur = cur[:, ::-1, :].copy()
                bg = bg[:, ::-1, :].copy()
                tgt = tgt[:, :, ::-1].copy()

            # Photometric jitter (brightness/contrast/color channel shift -> domain generalization!)
            if random.random() < 0.85:
                gain = np.random.uniform(0.80, 1.22, size=(1, 1, 3)).astype(np.float32)
                bias = np.random.uniform(-0.08, 0.08, size=(1, 1, 3)).astype(np.float32)
                cur = np.clip(cur * gain + bias, 0.0, 1.0)
                bg = np.clip(bg * gain + bias, 0.0, 1.0)

            # Random channel permutation (25% prob -> prevents memorizing red=lava or grey=concrete!)
            if random.random() < 0.25:
                perm = np.random.permutation(3)
                cur = cur[:, :, perm]
                bg = bg[:, :, perm]

            # Random synthetic Gaussian noise / compression blur simulation
            if random.random() < 0.4:
                cur = np.clip(cur + np.random.normal(0, 0.015, cur.shape).astype(np.float32), 0.0, 1.0)

            # 10% diff-channel dropout so model relies strongly on |cur-bg| motion/foreground while surviving no-bg
            diff = np.zeros_like(cur) if random.random() < 0.10 else np.abs(cur - bg)
            x6 = np.concatenate([cur, diff], axis=2).transpose(2, 0, 1)  # [6, H, W]
            xs.append(x6)
            ys.append(tgt * SCALE)
        return torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device)

    t0 = time.time()
    model.train()
    for step in range(1, n_steps + 1):
        xb, yb = sample_batch()
        pred = model(xb)
        # Weighted SmoothL1 + global count loss (upweight positive density cells 15x!)
        w = 1.0 + 15.0 * (yb > 0.2).float()
        loss_pix = (w * F.smooth_l1_loss(pred, yb, beta=0.5, reduction="none")).mean()
        loss_cnt = F.smooth_l1_loss(pred.sum(dim=(2, 3)) / SCALE, yb.sum(dim=(2, 3)) / SCALE, beta=0.25)
        loss = loss_pix + 0.15 * loss_cnt
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step in (1, 150, 300, 600):
            print(f"  [train step {step:3d}/{n_steps}] loss={loss.item():.4f} (pix={loss_pix.item():.4f} cnt={loss_cnt.item():.4f}) elapsed={time.time()-t0:.1f}s", flush=True)

    model.eval()

    @torch.no_grad()
    def infer_torch(s, use_diff=True):
        diff = np.abs(s["cur_rgb"] - s["bg_rgb"]) if use_diff else np.zeros_like(s["cur_rgb"])
        x6 = np.concatenate([s["cur_rgb"], diff], axis=2).transpose(2, 0, 1)[None]
        out = model(torch.from_numpy(x6).to(device))[0].cpu().numpy() / SCALE
        return integrate_density_to_tiles(out, s["rows"], s["cols"], s["ground_id"], s["air_id"])

    print("\n=== FP32 PyTorch 0.38M 6-Ch Density Net ===")
    fp32_val = score_predictions(val_multi, lambda s: infer_torch(s, True), label="DensityNet_FP32_val_4stages")
    fp32_01 = score_predictions(test_unseen_01, lambda s: infer_torch(s, True), label="DensityNet_FP32_UNSEEN_0-1_Waydroid")
    fp32_01_nodiff = score_predictions(test_unseen_01, lambda s: infer_torch(s, False), label="DensityNet_FP32_UNSEEN_0-1_NoDiff")

    # ---------------------------------------------------------------------------
    # 5. Export FP32 + Static QDQ INT8 ONNX & Benchmark CPU 4-Thread Latency!
    # ---------------------------------------------------------------------------
    model_cpu = model.cpu().eval()
    fp32_onnx = os.path.join(MVE_DIR, "combat_vision_fp32.onnx")
    int8_onnx = os.path.join(MVE_DIR, "combat_vision_int8.onnx")
    dummy = torch.randn(1, 6, IN_H, IN_W)
    torch.onnx.export(
        model_cpu,
        dummy,
        fp32_onnx,
        input_names=["image6"],
        output_names=["density2"],
        opset_version=17,
        dynamo=False,
    )

    class CalibReader(CalibrationDataReader):
        def __init__(self, items):
            self.data = []
            for s in items[:32]:
                x6 = np.concatenate([s["cur_rgb"], np.abs(s["cur_rgb"] - s["bg_rgb"])], axis=2).transpose(2, 0, 1)[None].astype(np.float32)
                self.data.append({"image6": x6})
            self.idx = 0
        def get_next(self):
            if self.idx >= len(self.data):
                return None
            d = self.data[self.idx]
            self.idx += 1
            return d

    quantize_static(
        model_input=fp32_onnx,
        model_output=int8_onnx,
        calibration_data_reader=CalibReader(train_s),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )

    fp32_kb = os.path.getsize(fp32_onnx) / 1024.0
    int8_kb = os.path.getsize(int8_onnx) / 1024.0
    print(f"\nExported ONNX: FP32={fp32_kb:.1f} KB | INT8={int8_kb:.1f} KB")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess_int8 = ort.InferenceSession(int8_onnx, sess_options=so, providers=["CPUExecutionProvider"])

    def infer_int8(s):
        x6 = np.concatenate([s["cur_rgb"], np.abs(s["cur_rgb"] - s["bg_rgb"])], axis=2).transpose(2, 0, 1)[None].astype(np.float32)
        out = sess_int8.run(None, {"image6": x6})[0][0] / SCALE
        return integrate_density_to_tiles(out, s["rows"], s["cols"], s["ground_id"], s["air_id"])

    print("\n=== INT8 ONNX 0.38M 6-Ch Density Net ===")
    int8_val = score_predictions(val_multi, infer_int8, label="DensityNet_INT8_val_4stages")
    int8_01 = score_predictions(test_unseen_01, infer_int8, label="DensityNet_INT8_UNSEEN_0-1_Waydroid")

    # CPU 4-thread latency benchmark (50 runs after 10 warmup)
    x_bench = np.random.rand(1, 6, IN_H, IN_W).astype(np.float32)
    for _ in range(10):
        sess_int8.run(None, {"image6": x_bench})
    t_lat = []
    for _ in range(50):
        ts = time.perf_counter()
        sess_int8.run(None, {"image6": x_bench})
        t_lat.append((time.perf_counter() - ts) * 1000.0)
    lat_p50 = float(np.median(t_lat))
    lat_p95 = float(np.percentile(t_lat, 95))
    print(f"\nCPU 4-Thread INT8 Latency: p50={lat_p50:.2f} ms | p95={lat_p95:.2f} ms | Size={int8_kb:.1f} KB")

    report = {
        "n_params": n_params,
        "fp32_kb": round(fp32_kb, 1),
        "int8_kb": round(int8_kb, 1),
        "cpu4_int8_p50_ms": round(lat_p50, 2),
        "cpu4_int8_p95_ms": round(lat_p95, 2),
        "baseline_val_4stages": base_val,
        "baseline_unseen_01": base_01,
        "fp32_val_4stages": fp32_val,
        "fp32_unseen_01": fp32_01,
        "fp32_unseen_01_nodiff": fp32_01_nodiff,
        "int8_val_4stages": int8_val,
        "int8_unseen_01": int8_01,
    }
    json.dump(report, open(os.path.join(MVE_DIR, "mve_report.json"), "w"), indent=2)
    print("Saved MVE report ->", os.path.join(MVE_DIR, "mve_report.json"))


if __name__ == "__main__":
    main()
