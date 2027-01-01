#!/usr/bin/env python3
"""Phase-1 Production Training & Quantitative Audit:
ImageNet-Pretrained MobileNetV3-Small (truncated to stride-16, 6-ch -> 3-ch stride-4 FPN)
- Input : [B, 6, 224, 384] = concat(ImageNet-norm cur_RGB, 2.0 * |cur_RGB - t0_bg|)
- Output: [B, 3, 56, 96]   = non-negative (ground_total, air, elite_boss) density * 100.0
- Strict Unseen-Stage Holdout (ZERO frames in training!):
    1. 0-1 Real Waydroid 20:9 half-res
    2. CE-6 (unseen daily farm stage, CN UI)
    3. CA-4 (unseen aerial drone stage)
- Exports FP32 & Static QDQ INT8 ONNX (< 450 KB, ~3 ms CPU 4-thread) and audits every split
  (WithDiff, NoDiff, FP32 vs INT8, and vs RGB Heuristic Baseline).
"""

import copy
import gzip
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from PIL import Image, ImageDraw
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

MVE_DIR = Path("<SCRATCH_DIR>/combat_vision_mve")
P1_DIR = MVE_DIR / "phase1"
CAT_PATH = Path("<REPO_ROOT>/android/app/src/main/assets/combat/gamedata/stages_catalog.json.gz")

IN_W, IN_H = 384, 224
OUT_W, OUT_H = 96, 56  # stride-4
WZ_HIGH = -0.30
SCALE = 100.0

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

UNSEEN_STAGES = {"0-1", "CE-6", "CA-4"}


# ---------------------------------------------------------------------------
# 1. Exact CameraProjection & Z-Buffered Polygon Rasterization
# ---------------------------------------------------------------------------
def detect_active_rect(rgb_np: np.ndarray) -> tuple[int, int, int, int]:
    h, w, _ = rgb_np.shape
    gray = rgb_np.mean(axis=2)
    row_ok = np.where(gray.mean(axis=1) > 8.0)[0]
    col_ok = np.where(gray.mean(axis=0) > 8.0)[0]
    if len(row_ok) < h // 2 or len(col_ok) < w // 2:
        return (0, 0, w, h)
    return (int(col_ok[0]), int(row_ok[0]), int(col_ok[-1]) + 1, int(row_ok[-1]) + 1)


def battlefield_crop_box(rgb_np: np.ndarray):
    x0, y0, x1, y1 = detect_active_rect(rgb_np)
    aw, ah = x1 - x0, y1 - y0
    cx0 = x0 + int(aw * 0.04)
    cy0 = y0 + int(ah * 0.08)
    cx1 = x1 - int(aw * 0.04)
    cy1 = y0 + int(ah * 0.82)
    return x0, y0, aw, ah, cx0, cy0, cx1, cy1


def project_pt(wx: float, wy: float, wz: float, view: list[float], x0: int, y0: int, aw: int, ah: int):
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


def build_stage_tile_masks(st: dict, tile_legend: dict, x0, y0, aw, ah, cx0, cy0, cx1, cy1):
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
            a_draw.polygon(tile_poly_out(r, c, 0.0), fill=tid)
            if tk != "tile_forbidden" and h_t == 0:
                g_draw.polygon(tile_poly_out(r, c, 0.0), fill=tid)
                centers[(r, c)] = tile_center_out(r, c, 0.0)
            else:
                centers[(r, c)] = tile_center_out(r, c, WZ_HIGH if h_t > 0 else 0.0)

    for r in range(rows):
        for c in range(cols):
            h_t, _ = tile_heights[(r, c)]
            if h_t > 0:
                tp = tile_poly_out(r, c, WZ_HIGH)
                bp = tile_poly_out(r, c, 0.0)
                skirt = [bp[0], bp[1], tp[1], tp[0]]
                g_draw.polygon(tp, fill=-1)
                g_draw.polygon(skirt, fill=-1)

    return rows, cols, tile_heights, centers, np.array(ground_id_img, dtype=np.int32), np.array(air_id_img, dtype=np.int32)


def make_density_targets_3ch(rows, cols, centers, g_list, air_list, boss_list):
    """Build integral-preserving 3-ch Gaussian density target [3, 56, 96]:
    ch0 = ground_total (g + boss), ch1 = air, ch2 = elite_boss.
    """
    tgt = np.zeros((3, OUT_H, OUT_W), dtype=np.float32)
    yy, xx = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
    sigma = 1.65

    def splat(ch_idx, lst):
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

    splat(0, g_list)
    splat(0, boss_list)  # Ground total includes bosses/elites!
    splat(1, air_list)
    splat(2, boss_list)
    return tgt


def crop_resize_rgb(rgb_np: np.ndarray, cx0, cy0, cx1, cy1) -> np.ndarray:
    im = Image.fromarray(rgb_np).crop((cx0, cy0, cx1, cy1)).resize((IN_W, IN_H), Image.Resampling.BILINEAR)
    return np.array(im, dtype=np.float32) / 255.0


def build_input_6ch(cur_rgb: np.ndarray, bg_rgb: np.ndarray | None) -> np.ndarray:
    """Normalize cur_rgb with ImageNet mean/std and append 2.0 * |cur - bg| (or zeros)."""
    norm_rgb = (cur_rgb - IMAGENET_MEAN) / IMAGENET_STD
    diff = np.zeros_like(cur_rgb) if bg_rgb is None else (2.0 * np.abs(cur_rgb - bg_rgb))
    return np.concatenate([norm_rgb, diff], axis=2).transpose(2, 0, 1).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. ImageNet-Pretrained MobileNetV3-Small (Truncated Stride-16) + 3-Ch FPN
# ---------------------------------------------------------------------------
class DWBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.use_res = (in_ch == out_ch)
        self.dw = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        y = self.dw(x)
        return x + y if self.use_res else y


class CombatVisionMobileNetV3(nn.Module):
    """~0.27M param ImageNet-pretrained MobileNetV3-Small (blocks 0..3 up to stride-16)
    + pure-ReLU stride-16->8->4 FPN -> 3-channel (ground_total, air, elite_boss) density map.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        base = timm.create_model("mobilenetv3_small_100", pretrained=pretrained, features_only=True, out_indices=(1, 2, 3))

        # Expand 3-ch ImageNet stem to 6-ch [norm_rgb, 2*|cur-bg|]
        old_conv = base.conv_stem
        new_conv = nn.Conv2d(6, old_conv.out_channels, kernel_size=old_conv.kernel_size,
                             stride=old_conv.stride, padding=old_conv.padding, bias=False)
        with torch.no_grad():
            new_conv.weight[:, :3].copy_(old_conv.weight)
            new_conv.weight[:, 3:].copy_(old_conv.weight * 0.25)

        self.conv_stem = new_conv
        self.bn1 = base.bn1
        self.act1 = base.act1
        # Keep ONLY blocks[0..3] (prune 736K unused stride-32 params!)
        self.b0 = base.blocks[0]  # stride-4: 16ch @ 56x96
        self.b1 = base.blocks[1]  # stride-8: 24ch @ 28x48
        self.b2 = base.blocks[2]  # stride-16: 40ch @ 14x24
        self.b3 = base.blocks[3]  # stride-16: 48ch @ 14x24

        # Clean INT8-friendly ReLU FPN neck (width=80)
        W = 80
        self.lat16 = nn.Sequential(nn.Conv2d(48, W, 1, bias=False), nn.BatchNorm2d(W), nn.ReLU(inplace=True))
        self.lat8 = nn.Sequential(nn.Conv2d(24, W, 1, bias=False), nn.BatchNorm2d(W), nn.ReLU(inplace=True))
        self.lat4 = nn.Sequential(nn.Conv2d(16, W, 1, bias=False), nn.BatchNorm2d(W), nn.ReLU(inplace=True))
        self.smooth8 = DWBlock(W, W)
        self.smooth4 = nn.Sequential(
            DWBlock(W, W),
            DWBlock(W, 64),
        )
        self.head = nn.Conv2d(64, 3, 1, bias=True)
        nn.init.constant_(self.head.bias, 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.bn1(self.conv_stem(x)))
        c4 = self.b0(h)
        c8 = self.b1(c4)
        c16 = self.b3(self.b2(c8))

        p16 = self.lat16(c16)
        p8 = self.smooth8(self.lat8(c8) + F.interpolate(p16, size=c8.shape[-2:], mode="bilinear", align_corners=False))
        p4 = self.smooth4(self.lat4(c4) + F.interpolate(p8, size=c4.shape[-2:], mode="bilinear", align_corners=False))
        return F.softplus(self.head(p4) - 1.5)


# ---------------------------------------------------------------------------
# 3. Polygon Integration & Comprehensive 3-Channel Scoring
# ---------------------------------------------------------------------------
def integrate_3ch(pred_3hw: np.ndarray, rows: int, cols: int, ground_id: np.ndarray, air_id: np.ndarray):
    g_map = np.zeros((rows, cols), dtype=np.float32)
    a_map = np.zeros((rows, cols), dtype=np.float32)
    b_map = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            tid = r * cols + c
            gm = (ground_id == tid)
            if gm.any():
                g_map[r, c] = float(pred_3hw[0][gm].sum())
                b_map[r, c] = float(pred_3hw[2][gm].sum())
            am = (air_id == tid)
            if am.any():
                a_map[r, c] = float(pred_3hw[1][am].sum())
    return g_map, a_map, b_map


def eval_rgb_heuristic(cur_rgb: np.ndarray, bg_rgb: np.ndarray, rows, cols, ground_id, tile_heights):
    cur_s = np.array(Image.fromarray((cur_rgb * 255).astype(np.uint8)).resize((OUT_W, OUT_H), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    bg_s = np.array(Image.fromarray((bg_rgb * 255).astype(np.uint8)).resize((OUT_W, OUT_H), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    diff = np.abs(cur_s - bg_s).sum(axis=2)
    red_pix = (cur_s[:, :, 0] > 0.65) & (cur_s[:, :, 1] < 0.35) & (cur_s[:, :, 2] < 0.35)
    g_pred = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            if tile_heights[(r, c)][0] > 0:
                continue
            m = (ground_id == (r * cols + c))
            if not m.any():
                continue
            if int(red_pix[m].sum()) >= 2 or float(diff[m].mean()) >= 0.35:
                g_pred[r, c] = 1.0
    zeros = np.zeros((rows, cols), dtype=np.float32)
    return g_pred, zeros, zeros


def prf1(tp, fp, fn):
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-6, p + r)
    return round(p, 3), round(r, 3), round(f1, 3)


def score_split(samples, preds_fn, label: str, thresh: float = 0.45, boss_thresh: float = 0.40, verbose: bool = True):
    tp_g = fp_g = fn_g = 0
    tp_a = fp_a = fn_a = 0
    tp_b = fp_b = fn_b = 0
    mae_pos_g, stack_mae, vfx_fp_frames = [], [], []

    for s in samples:
        g_pred, a_pred, b_pred = preds_fn(s)
        rows, cols = s["rows"], s["cols"]
        gt_g = np.zeros((rows, cols), dtype=np.float32)
        gt_a = np.zeros((rows, cols), dtype=np.float32)
        gt_b = np.zeros((rows, cols), dtype=np.float32)
        for r, c, cnt in s["g"]:
            if 0 <= r < rows and 0 <= c < cols:
                gt_g[r, c] += cnt
        for r, c, cnt in s["boss"]:
            if 0 <= r < rows and 0 <= c < cols:
                gt_g[r, c] += cnt
                gt_b[r, c] += cnt
        for r, c, cnt in s["air"]:
            if 0 <= r < rows and 0 <= c < cols:
                gt_a[r, c] += cnt

        fp_this_frame = 0
        for r in range(rows):
            for c in range(cols):
                h_t, tk = s["tile_heights"][(r, c)]
                if tk == "tile_forbidden":
                    continue
                if h_t == 0:
                    err = abs(g_pred[r, c] - gt_g[r, c])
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
                    # Boss/Elite channel on ground tiles
                    if gt_b[r, c] > 0:
                        if b_pred[r, c] >= boss_thresh:
                            tp_b += 1
                        else:
                            fn_b += 1
                    else:
                        if b_pred[r, c] >= boss_thresh:
                            fp_b += 1
                # Air channel over ALL non-forbidden tiles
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

    pg, rg, f1g = prf1(tp_g, fp_g, fn_g)
    pa, ra, f1a = prf1(tp_a, fp_a, fn_a)
    pb, rb, f1b = prf1(tp_b, fp_b, fn_b)
    res = {
        "label": label,
        "n_frames": len(samples),
        "ground_prec": pg, "ground_rec": rg, "ground_f1": f1g, "ground_tp_fp_fn": [tp_g, fp_g, fn_g],
        "ground_pos_mae": round(float(np.mean(mae_pos_g)) if mae_pos_g else 0.0, 3),
        "stack_ge2_mae": round(float(np.mean(stack_mae)) if stack_mae else 0.0, 3),
        "vfx_fp_per_frame": round(float(np.mean(vfx_fp_frames)) if vfx_fp_frames else 0.0, 3),
        "air_prec": pa, "air_rec": ra, "air_f1": f1a, "air_tp_fp_fn": [tp_a, fp_a, fn_a],
        "boss_prec": pb, "boss_rec": rb, "boss_f1": f1b, "boss_tp_fp_fn": [tp_b, fp_b, fn_b],
    }
    if verbose:
        print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cat = json.load(gzip.open(CAT_PATH, "rt"))
    tile_legend = cat["tile_legend"]

    # 1. Load Phase-1 16-stage Flash labels + verified 0-1 real Waydroid frames
    p1_labels = json.loads((P1_DIR / "all_labels_phase1.json").read_text())
    old_labels = json.loads((MVE_DIR / "all_labels.json").read_text())
    z01_labels = [
        {**r, "boss": [], "bg": ""}
        for r in old_labels
        if r.get("stage") == "0-1" and r.get("ok")
    ]

    by_stage = {}
    for rec in p1_labels:
        if rec.get("ok"):
            by_stage.setdefault(rec["stage"], []).append(rec)
    if z01_labels:
        by_stage["0-1"] = z01_labels

    # Pre-cache crops, true t=0 bgs, and exact tile masks per stage
    samples = []
    for stage_code, recs in sorted(by_stage.items()):
        st = cat["stages"][stage_code]
        rgb0 = np.array(Image.open(recs[0]["raw"]).convert("RGB"))
        x0, y0, aw, ah, cx0, cy0, cx1, cy1 = battlefield_crop_box(rgb0)
        rows, cols, tile_heights, centers, ground_id, air_id = build_stage_tile_masks(
            st, tile_legend, x0, y0, aw, ah, cx0, cy0, cx1, cy1
        )
        crops = [crop_resize_rgb(np.array(Image.open(r["raw"]).convert("RGB")), cx0, cy0, cx1, cy1) for r in recs]

        # Use TRUE t=0 background for all 16 stages (and median of 0-1 Waydroid frames where allies are minimal)
        bg_path = recs[0].get("bg", "")
        if bg_path and os.path.exists(bg_path):
            bg_raw = np.array(Image.open(bg_path).convert("RGB"))
            bg_rgb = crop_resize_rgb(bg_raw, cx0, cy0, cx1, cy1)
        else:
            bg_rgb = np.median(np.stack(crops, axis=0), axis=0).astype(np.float32)

        for rec, cur_rgb in zip(recs, crops):
            tgt = make_density_targets_3ch(rows, cols, centers, rec["g"], rec["air"], rec.get("boss", []))
            samples.append({
                "stage": stage_code,
                "f": rec["f"],
                "cur_rgb": cur_rgb,
                "bg_rgb": bg_rgb,
                "tgt": tgt,
                "g": rec["g"],
                "air": rec["air"],
                "boss": rec.get("boss", []),
                "vfx": rec.get("vfx", 0),
                "rows": rows, "cols": cols,
                "tile_heights": tile_heights,
                "ground_id": ground_id, "air_id": air_id,
            })

    # Strict Split: 3 UNSEEN test stages (0-1, CE-6, CA-4) NEVER touched during training!
    train_s, val_s = [], []
    test_unseen = {"0-1": [], "CE-6": [], "CA-4": []}
    per_train_stage = {}
    for s in samples:
        if s["stage"] in UNSEEN_STAGES:
            test_unseen[s["stage"]].append(s)
        else:
            per_train_stage.setdefault(s["stage"], []).append(s)

    for sc, lst in sorted(per_train_stage.items()):
        # Stratified holdout: every 6th frame -> ~16% in-dist validation across all 14 themes
        for i, item in enumerate(lst):
            if i % 6 == 3:
                val_s.append(item)
            else:
                train_s.append(item)

    print(
        f"Dataset ready: train={len(train_s)} (14 stages) | val_14={len(val_s)} "
        f"| UNSEEN: 0-1={len(test_unseen['0-1'])}, CE-6={len(test_unseen['CE-6'])}, CA-4={len(test_unseen['CA-4'])}",
        flush=True,
    )

    print("\n=== BASELINE: Current RGB Heuristic (bg_diff + red_hits) ===", flush=True)
    base_results = {}
    for name, split in [
        ("val_14stages", val_s),
        ("UNSEEN_0-1_Waydroid", test_unseen["0-1"]),
        ("UNSEEN_CE-6", test_unseen["CE-6"]),
        ("UNSEEN_CA-4", test_unseen["CA-4"]),
    ]:
        base_results[name] = score_split(
            split,
            lambda s: eval_rgb_heuristic(s["cur_rgb"], s["bg_rgb"], s["rows"], s["cols"], s["ground_id"], s["tile_heights"]),
            label=f"RGB_Heuristic_{name}",
        )

    # ---------------------------------------------------------------------------
    # 4. Train ImageNet-Pretrained MobileNetV3-Small 6-Ch -> 3-Ch Density Net
    # ---------------------------------------------------------------------------
    model = CombatVisionMobileNetV3(pretrained=True).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nCombatVisionMobileNetV3 params: {n_params:,} ({n_params/1e6:.3f}M) on {device}", flush=True)

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if name.startswith(("conv_stem", "bn1", "b0", "b1", "b2", "b3")):
            backbone_params.append(p)
        else:
            head_params.append(p)

    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": 8e-4},
        {"params": head_params, "lr": 2.5e-3},
    ], weight_decay=1e-4)

    n_steps = 2400
    batch_size = 16
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=4e-5)

    # Balanced stage sampling so stages with fewer ok frames or boss/air content aren't drowned out!
    train_by_stage = {}
    for s in train_s:
        train_by_stage.setdefault(s["stage"], []).append(s)
    train_stage_keys = sorted(train_by_stage.keys())

    def sample_batch():
        xs, ys = [], []
        for _ in range(batch_size):
            sc = random.choice(train_stage_keys)
            s = random.choice(train_by_stage[sc])
            cur = s["cur_rgb"].copy()
            bg = s["bg_rgb"].copy()
            tgt = s["tgt"].copy()

            # Multi-scale random crop & zoom (0.60x..1.55x) with strict integral count preservation
            if random.random() < 0.85:
                H_in, W_in = cur.shape[0], cur.shape[1]
                zoom = random.uniform(0.60, 1.55)
                ch_c = max(64, min(H_in, int(round(H_in / zoom))))
                cw_c = max(112, min(W_in, int(round(W_in / zoom))))
                y0_c = random.randint(0, H_in - ch_c)
                x0_c = random.randint(0, W_in - cw_c)
                cur_t = torch.from_numpy(cur[y0_c:y0_c+ch_c, x0_c:x0_c+cw_c]).permute(2, 0, 1).unsqueeze(0)
                bg_t = torch.from_numpy(bg[y0_c:y0_c+ch_c, x0_c:x0_c+cw_c]).permute(2, 0, 1).unsqueeze(0)
                cur = F.interpolate(cur_t, size=(H_in, W_in), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
                bg = F.interpolate(bg_t, size=(H_in, W_in), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()

                ty0, th_c = int(round(y0_c / 4.0)), max(16, int(round(ch_c / 4.0)))
                tx0, tw_c = int(round(x0_c / 4.0)), max(28, int(round(cw_c / 4.0)))
                ty0 = min(ty0, OUT_H - th_c)
                tx0 = min(tx0, OUT_W - tw_c)
                tgt_crop = tgt[:, ty0:ty0+th_c, tx0:tx0+tw_c]
                orig_sums = tgt_crop.sum(axis=(1, 2), keepdims=True)
                tgt_rs = F.interpolate(torch.from_numpy(tgt_crop).unsqueeze(0), size=(OUT_H, OUT_W), mode="bilinear", align_corners=False)[0].numpy()
                new_sums = tgt_rs.sum(axis=(1, 2), keepdims=True)
                tgt = np.where(new_sums > 1e-6, tgt_rs * (orig_sums / np.maximum(new_sums, 1e-6)), 0.0).astype(np.float32)

            # Horizontal flip
            if random.random() < 0.50:
                cur = cur[:, ::-1, :].copy()
                bg = bg[:, ::-1, :].copy()
                tgt = tgt[:, :, ::-1].copy()

            # Photometric brightness/contrast/mild color-balance jitter (preserves red HP bar hue!)
            if random.random() < 0.85:
                gain_g = random.uniform(0.82, 1.18)
                gain_c = np.random.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
                bias = np.random.uniform(-0.06, 0.06, size=(1, 1, 3)).astype(np.float32)
                cur = np.clip(cur * (gain_g * gain_c) + bias, 0.0, 1.0)
                bg = np.clip(bg * (gain_g * gain_c) + bias, 0.0, 1.0)

            # Simulate half-res MediaProjection capture blur / JPEG compression
            if random.random() < 0.35:
                ds_h = random.choice([112, 144, 168])
                ds_w = int(round(ds_h * IN_W / IN_H))
                cur_t = torch.from_numpy(cur).permute(2, 0, 1).unsqueeze(0)
                cur = F.interpolate(F.interpolate(cur_t, size=(ds_h, ds_w), mode="bilinear", align_corners=False),
                                    size=(IN_H, IN_W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()

            # Mild sensor noise
            if random.random() < 0.35:
                cur = np.clip(cur + np.random.normal(0, 0.012, cur.shape).astype(np.float32), 0.0, 1.0)

            # 25% diff-channel dropout (robust to stationary t=0 bosses & mid-battle starts!)
            use_bg = bg if random.random() >= 0.25 else None
            x6 = build_input_6ch(cur, use_bg)
            xs.append(x6)
            ys.append(tgt * SCALE)
        return torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device)

    @torch.no_grad()
    def infer_torch(net, s, use_diff: bool = True):
        x6 = build_input_6ch(s["cur_rgb"], s["bg_rgb"] if use_diff else None)[None]
        out = net(torch.from_numpy(x6).to(device))[0].cpu().numpy() / SCALE
        return integrate_3ch(out, s["rows"], s["cols"], s["ground_id"], s["air_id"])

    ch_weights = torch.tensor([1.0, 1.6, 1.8], device=device).view(1, 3, 1, 1)
    best_val_score = -1.0
    best_state = None
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    t0 = time.time()
    for step in range(1, n_steps + 1):
        model.train()
        xb, yb = sample_batch()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred = model(xb)
            w = (1.0 + 18.0 * (yb > 0.2).float()) * ch_weights
            loss_pix = (w * F.smooth_l1_loss(pred, yb, beta=0.5, reduction="none")).mean()
            loss_cnt = F.smooth_l1_loss(pred.sum(dim=(2, 3)) / SCALE, yb.sum(dim=(2, 3)) / SCALE, beta=0.25)
            loss = loss_pix + 0.20 * loss_cnt
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()

        # EMA update
        ema_decay = min(0.992, 1.0 - 1.0 / (step + 15.0))
        with torch.no_grad():
            for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                p_ema.lerp_(p, 1.0 - ema_decay)
            for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                b_ema.copy_(b)

        if step in (1, 300, 600, 1000, 1400, 1800, 2100, 2400):
            ema_model.eval()
            vr = score_split(val_s, lambda s: infer_torch(ema_model, s, True), label=f"val_step_{step}", verbose=False)
            comp = vr["ground_f1"] + 0.7 * vr["air_f1"] + 0.5 * vr["boss_f1"]
            if comp > best_val_score and step >= 600:
                best_val_score = comp
                best_state = copy.deepcopy(ema_model.state_dict())
            print(
                f"  [step {step:4d}/{n_steps}] loss={loss.item():.4f} | val_14: gF1={vr['ground_f1']:.3f} "
                f"aF1={vr['air_f1']:.3f} bF1={vr['boss_f1']:.3f} stMAE={vr['stack_ge2_mae']:.3f} "
                f"vfxFP={vr['vfx_fp_per_frame']:.2f} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ema_model.eval()

    # Sweep threshold strictly on val_14stages (NEVER on unseen test splits!)
    best_thr, best_thr_f1 = 0.45, -1.0
    for thr in (0.35, 0.40, 0.45, 0.50, 0.55):
        vr = score_split(val_s, lambda s: infer_torch(ema_model, s, True), label="thr_sweep", thresh=thr, verbose=False)
        sc = vr["ground_f1"] + 0.5 * vr["air_f1"]
        if sc > best_thr_f1:
            best_thr_f1, best_thr = sc, thr
    print(f"\nVal-selected threshold = {best_thr:.2f}", flush=True)

    # Save best PyTorch checkpoint
    ckpt_path = P1_DIR / "combat_vision_v1_mobilenetv3.pt"
    torch.save({"state_dict": ema_model.state_dict(), "n_params": n_params, "best_thr": best_thr}, ckpt_path)

    print("\n=== FP32 EMA CombatVisionMobileNetV3 Evaluation ===", flush=True)
    fp32_results = {}
    for name, split in [
        ("val_14stages", val_s),
        ("UNSEEN_0-1_Waydroid", test_unseen["0-1"]),
        ("UNSEEN_CE-6", test_unseen["CE-6"]),
        ("UNSEEN_CA-4", test_unseen["CA-4"]),
    ]:
        fp32_results[name + "_WithDiff"] = score_split(split, lambda s: infer_torch(ema_model, s, True), f"FP32_{name}_WithDiff", thresh=best_thr)
        fp32_results[name + "_NoDiff"] = score_split(split, lambda s: infer_torch(ema_model, s, False), f"FP32_{name}_NoDiff", thresh=best_thr)

    # ---------------------------------------------------------------------------
    # 5. Export FP32 & Static QDQ INT8 ONNX + CPU 4-Thread Benchmark
    # ---------------------------------------------------------------------------
    model_cpu = ema_model.cpu().eval()
    fp32_onnx = str(P1_DIR / "combat_vision_v1_fp32.onnx")
    int8_onnx = str(P1_DIR / "combat_vision_v1_int8.onnx")
    dummy = torch.randn(1, 6, IN_H, IN_W)
    torch.onnx.export(
        model_cpu,
        dummy,
        fp32_onnx,
        input_names=["image6"],
        output_names=["density3"],
        opset_version=17,
        dynamo=False,
    )

    class CalibReader(CalibrationDataReader):
        def __init__(self, items):
            rng = random.Random(2026)
            chosen = items[:]
            rng.shuffle(chosen)
            self.data = []
            for i, s in enumerate(chosen[:80]):
                use_bg = s["bg_rgb"] if (i % 4 != 0) else None
                self.data.append({"image6": build_input_6ch(s["cur_rgb"], use_bg)[None]})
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
    print(f"\nExported ONNX: FP32={fp32_kb:.1f} KB | INT8={int8_kb:.1f} KB", flush=True)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess_int8 = ort.InferenceSession(int8_onnx, sess_options=so, providers=["CPUExecutionProvider"])
    sess_fp32 = ort.InferenceSession(fp32_onnx, sess_options=so, providers=["CPUExecutionProvider"])

    def infer_ort(sess, s, use_diff: bool = True):
        x6 = build_input_6ch(s["cur_rgb"], s["bg_rgb"] if use_diff else None)[None]
        out = sess.run(None, {"image6": x6})[0][0] / SCALE
        return integrate_3ch(out, s["rows"], s["cols"], s["ground_id"], s["air_id"])

    print("\n=== Static QDQ INT8 ONNX Evaluation (Parity vs FP32) ===", flush=True)
    int8_results = {}
    for name, split in [
        ("val_14stages", val_s),
        ("UNSEEN_0-1_Waydroid", test_unseen["0-1"]),
        ("UNSEEN_CE-6", test_unseen["CE-6"]),
        ("UNSEEN_CA-4", test_unseen["CA-4"]),
    ]:
        int8_results[name + "_WithDiff"] = score_split(split, lambda s: infer_ort(sess_int8, s, True), f"INT8_{name}_WithDiff", thresh=best_thr)
        int8_results[name + "_NoDiff"] = score_split(split, lambda s: infer_ort(sess_int8, s, False), f"INT8_{name}_NoDiff", thresh=best_thr)

    # Latency benchmark (CPU 4-thread: INT8 vs FP32)
    x_bench = np.random.randn(1, 6, IN_H, IN_W).astype(np.float32)
    def bench(sess):
        for _ in range(10):
            sess.run(None, {"image6": x_bench})
        ts = []
        for _ in range(60):
            t1 = time.perf_counter()
            sess.run(None, {"image6": x_bench})
            ts.append((time.perf_counter() - t1) * 1000.0)
        return round(float(np.median(ts)), 2), round(float(np.percentile(ts, 95)), 2)

    int8_p50, int8_p95 = bench(sess_int8)
    fp32_p50, fp32_p95 = bench(sess_fp32)
    print(f"\nCPU 4-Thread Latency: INT8 p50={int8_p50:.2f}ms (p95={int8_p95:.2f}ms) | FP32 p50={fp32_p50:.2f}ms (p95={fp32_p95:.2f}ms)", flush=True)

    # Per-stage breakdown on val_14stages for INT8 WithDiff
    per_stage_val = {}
    for sc in sorted(per_train_stage.keys()):
        sub = [s for s in val_s if s["stage"] == sc]
        if sub:
            per_stage_val[sc] = score_split(sub, lambda s: infer_ort(sess_int8, s, True), f"INT8_val_{sc}", thresh=best_thr, verbose=False)

    report = {
        "model": "CombatVisionMobileNetV3_s16_FPN80_3ch",
        "n_params": n_params,
        "best_thr": best_thr,
        "fp32_kb": round(fp32_kb, 1),
        "int8_kb": round(int8_kb, 1),
        "cpu4_int8_p50_ms": int8_p50,
        "cpu4_int8_p95_ms": int8_p95,
        "cpu4_fp32_p50_ms": fp32_p50,
        "cpu4_fp32_p95_ms": fp32_p95,
        "dataset_counts": {
            "train_14stages": len(train_s),
            "val_14stages": len(val_s),
            "unseen_0-1": len(test_unseen["0-1"]),
            "unseen_CE-6": len(test_unseen["CE-6"]),
            "unseen_CA-4": len(test_unseen["CA-4"]),
        },
        "baseline_rgb": base_results,
        "fp32_ema": fp32_results,
        "int8_onnx": int8_results,
        "per_stage_val_int8": per_stage_val,
    }
    rep_path = P1_DIR / "phase1_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved full Phase-1 report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
