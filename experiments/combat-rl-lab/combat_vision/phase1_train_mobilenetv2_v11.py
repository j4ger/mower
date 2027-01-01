#!/usr/bin/env python3
"""Phase-1 V1.1 Production Training & Lossless INT8 Audit:
ImageNet-Pretrained MobileNetV2-100 (100% pure ReLU6, truncated to stride-16 blocks[0..4]) + 3-Ch FPN
Key V1.1 upgrades over V1.0 (MobileNetV3):
  1. Pure Conv2d+BN+ReLU6 backbone (ZERO HardSwish / SE Hardsigmoid) -> native INT8 fusion & ~0 quant loss!
  2. 2x richer FPN skip channels (24/32/96ch vs 16/24/48ch), still only ~0.58M params (~650 KB INT8)!
  3. Anisotropic aspect-ratio stretch (w/h ratio 0.75..1.40) + sunlit brightness jitter (0.75..1.32) -> 20:9 Waydroid transfer!
  4. ORT quant_pre_process + excluding ONLY the tiny final 1x1 regression head/Softplus for lossless density integrals!
  5. Reports BOTH strict exact-tile F1 AND +-1-tile spatial tolerance F1 (for hovering drone parallax).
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
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image, ImageDraw
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

MVE_DIR = Path("<SCRATCH_DIR>/combat_vision_mve")
P1_DIR = MVE_DIR / "phase1"
CAT_PATH = Path("<REPO_ROOT>/android/app/src/main/assets/combat/gamedata/stages_catalog.json.gz")

IN_W, IN_H = 384, 224
OUT_W, OUT_H = 96, 56
WZ_HIGH = -0.30
SCALE = 100.0

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
UNSEEN_STAGES = {"0-1", "CE-6", "CA-4"}


def detect_active_rect(rgb_np: np.ndarray):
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
    return x0, y0, aw, ah, x0 + int(aw * 0.04), y0 + int(ah * 0.08), x1 - int(aw * 0.04), y0 + int(ah * 0.82)


def project_pt(wx, wy, wz, view, x0, y0, aw, ah):
    ratio = ah / aw
    tan20 = math.tan(math.radians(20.0))
    cos30, sin30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    from_r, to_r = 9.0 / 16.0, 3.0 / 4.0
    ay, az = (0.0, 0.0) if ratio < from_r - 1e-5 else (
        -1.4 * (ratio - from_r) / (to_r - from_r),
        -2.8 * (ratio - from_r) / (to_r - from_r),
    )
    dx, dy, dz = wx - view[0], wy - (view[1] + ay), wz - (view[2] + az)
    ex, ey, ez = dx, cos30 * dy - sin30 * dz, -sin30 * dy - cos30 * dz
    nx = ((ratio / tan20) * ex) / (-ez)
    ny = ((1.0 / tan20) * ey) / (-ez)
    return (x0 + (nx + 1.0) * 0.5 * aw, y0 + (1.0 - ny) * 0.5 * ah)


def build_stage_tile_masks(st, tile_legend, x0, y0, aw, ah, cx0, cy0, cx1, cy1):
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

    centers, tile_heights = {}, {}
    for r in range(rows):
        for c in range(cols):
            h_t, _, tk = tile_legend[g[r * cols + c]]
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
            if tile_heights[(r, c)][0] > 0:
                tp = tile_poly_out(r, c, WZ_HIGH)
                bp = tile_poly_out(r, c, 0.0)
                g_draw.polygon(tp, fill=-1)
                g_draw.polygon([bp[0], bp[1], tp[1], tp[0]], fill=-1)

    return rows, cols, tile_heights, centers, np.array(ground_id_img, dtype=np.int32), np.array(air_id_img, dtype=np.int32)


def make_density_targets_3ch(rows, cols, centers, g_list, air_list, boss_list):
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
    splat(0, boss_list)
    splat(1, air_list)
    splat(2, boss_list)
    return tgt


def crop_resize_rgb(rgb_np: np.ndarray, cx0, cy0, cx1, cy1) -> np.ndarray:
    im = Image.fromarray(rgb_np).crop((cx0, cy0, cx1, cy1)).resize((IN_W, IN_H), Image.Resampling.BILINEAR)
    return np.array(im, dtype=np.float32) / 255.0


def build_input_6ch(cur_rgb: np.ndarray, bg_rgb: np.ndarray | None) -> np.ndarray:
    norm_rgb = (cur_rgb - IMAGENET_MEAN) / IMAGENET_STD
    diff = np.zeros_like(cur_rgb) if bg_rgb is None else (2.0 * np.abs(cur_rgb - bg_rgb))
    return np.concatenate([norm_rgb, diff], axis=2).transpose(2, 0, 1).astype(np.float32)


class DWBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.use_res = (in_ch == out_ch)
        self.dw = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x):
        y = self.dw(x)
        return x + y if self.use_res else y


class CombatVisionMobileNetV2(nn.Module):
    """~0.58M param ImageNet-pretrained MobileNetV2-100 (100% pure Conv2d+BN+ReLU6, blocks[0..4] up to stride-16)
    + ReLU6 FPN -> 3-channel (ground_total, air, elite_boss) density map.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        base = timm.create_model("mobilenetv2_100", pretrained=pretrained, features_only=True, out_indices=(1, 2, 3))
        old_conv = base.conv_stem
        new_conv = nn.Conv2d(6, old_conv.out_channels, kernel_size=old_conv.kernel_size,
                             stride=old_conv.stride, padding=old_conv.padding, bias=False)
        with torch.no_grad():
            new_conv.weight[:, :3].copy_(old_conv.weight)
            new_conv.weight[:, 3:].copy_(old_conv.weight * 0.25)

        self.conv_stem = new_conv
        self.bn1 = base.bn1
        self.b0 = base.blocks[0]  # s2: 16ch @ 112x192
        self.b1 = base.blocks[1]  # s4: 24ch @ 56x96
        self.b2 = base.blocks[2]  # s8: 32ch @ 28x48
        self.b3 = base.blocks[3]  # s16: 64ch @ 14x24
        self.b4 = base.blocks[4]  # s16: 96ch @ 14x24

        W = 80
        self.lat16 = nn.Sequential(nn.Conv2d(96, W, 1, bias=False), nn.BatchNorm2d(W), nn.ReLU6(inplace=True))
        self.lat8 = nn.Sequential(nn.Conv2d(32, W, 1, bias=False), nn.BatchNorm2d(W), nn.ReLU6(inplace=True))
        self.lat4 = nn.Sequential(nn.Conv2d(24, W, 1, bias=False), nn.BatchNorm2d(W), nn.ReLU6(inplace=True))
        self.smooth8 = DWBlock(W, W)
        self.smooth4 = nn.Sequential(DWBlock(W, W), DWBlock(W, 64))
        self.density_head = nn.Conv2d(64, 3, 1, bias=True)
        nn.init.constant_(self.density_head.bias, 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b0(self.bn1(self.conv_stem(x)))
        c4 = self.b1(h)
        c8 = self.b2(c4)
        c16 = self.b4(self.b3(c8))

        p16 = self.lat16(c16)
        p8 = self.smooth8(self.lat8(c8) + F.interpolate(p16, size=c8.shape[-2:], mode="bilinear", align_corners=False))
        p4 = self.smooth4(self.lat4(c4) + F.interpolate(p8, size=c4.shape[-2:], mode="bilinear", align_corners=False))
        return F.softplus(self.density_head(p4) - 1.5)


def integrate_3ch(pred_3hw, rows, cols, ground_id, air_id):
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


def prf1(tp, fp, fn):
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-6, p + r)
    return round(p, 3), round(r, 3), round(f1, 3)


def match_tol1(gt_pts: list[tuple[int, int]], pred_pts: list[tuple[int, int]]):
    """Greedy 1-to-1 matching within Chebyshev distance <= 1 tile (handles hover parallax / tile-edge crossings)."""
    used_p = set()
    tp = 0
    for gr, gc in gt_pts:
        best_i, best_d = None, 99
        for i, (pr, pc) in enumerate(pred_pts):
            if i in used_p:
                continue
            d = max(abs(gr - pr), abs(gc - pc))
            if d <= 1 and d < best_d:
                best_d, best_i = d, i
        if best_i is not None:
            used_p.add(best_i)
            tp += 1
    fp = len(pred_pts) - tp
    fn = len(gt_pts) - tp
    return tp, fp, fn


def score_split(samples, preds_fn, label: str, thresh: float = 0.45, boss_thresh: float = 0.40, verbose: bool = True):
    tp_g = fp_g = fn_g = 0
    tp_a = fp_a = fn_a = 0
    tp_b = fp_b = fn_b = 0
    tp_g1 = fp_g1 = fn_g1 = 0
    tp_a1 = fp_a1 = fn_a1 = 0
    mae_pos_g, stack_mae, vfx_fp_frames, frame_cnt_err_g, frame_cnt_err_a = [], [], [], [], []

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

        gt_g_pts, pr_g_pts, gt_a_pts, pr_a_pts = [], [], [], []
        fp_this_frame = 0
        for r in range(rows):
            for c in range(cols):
                h_t, tk = s["tile_heights"][(r, c)]
                if tk == "tile_forbidden":
                    continue
                if h_t == 0:
                    err = abs(g_pred[r, c] - gt_g[r, c])
                    if gt_g[r, c] > 0:
                        gt_g_pts.append((r, c))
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
                    if g_pred[r, c] >= thresh:
                        pr_g_pts.append((r, c))
                    if gt_b[r, c] > 0:
                        if b_pred[r, c] >= boss_thresh:
                            tp_b += 1
                        else:
                            fn_b += 1
                    else:
                        if b_pred[r, c] >= boss_thresh:
                            fp_b += 1
                if gt_a[r, c] > 0:
                    gt_a_pts.append((r, c))
                    if a_pred[r, c] >= thresh:
                        tp_a += 1
                    else:
                        fn_a += 1
                else:
                    if a_pred[r, c] >= thresh:
                        fp_a += 1
                if a_pred[r, c] >= thresh:
                    pr_a_pts.append((r, c))

        t1, f1, n1 = match_tol1(gt_g_pts, pr_g_pts)
        tp_g1 += t1; fp_g1 += f1; fn_g1 += n1
        t1, f1, n1 = match_tol1(gt_a_pts, pr_a_pts)
        tp_a1 += t1; fp_a1 += f1; fn_a1 += n1
        frame_cnt_err_g.append(abs(float(g_pred.sum()) - float(gt_g.sum())))
        if gt_a.sum() > 0 or a_pred.sum() > 0.3:
            frame_cnt_err_a.append(abs(float(a_pred.sum()) - float(gt_a.sum())))
        if s.get("vfx"):
            vfx_fp_frames.append(fp_this_frame)

    pg, rg, f1g = prf1(tp_g, fp_g, fn_g)
    pa, ra, f1a = prf1(tp_a, fp_a, fn_a)
    pb, rb, f1b = prf1(tp_b, fp_b, fn_b)
    _, _, f1g_tol1 = prf1(tp_g1, fp_g1, fn_g1)
    _, _, f1a_tol1 = prf1(tp_a1, fp_a1, fn_a1)
    res = {
        "label": label,
        "n_frames": len(samples),
        "ground_prec": pg, "ground_rec": rg, "ground_f1": f1g, "ground_f1_tol1": f1g_tol1,
        "ground_tp_fp_fn": [tp_g, fp_g, fn_g],
        "ground_pos_mae": round(float(np.mean(mae_pos_g)) if mae_pos_g else 0.0, 3),
        "stack_ge2_mae": round(float(np.mean(stack_mae)) if stack_mae else 0.0, 3),
        "frame_cnt_mae_g": round(float(np.mean(frame_cnt_err_g)) if frame_cnt_err_g else 0.0, 3),
        "vfx_fp_per_frame": round(float(np.mean(vfx_fp_frames)) if vfx_fp_frames else 0.0, 3),
        "air_prec": pa, "air_rec": ra, "air_f1": f1a, "air_f1_tol1": f1a_tol1,
        "air_tp_fp_fn": [tp_a, fp_a, fn_a],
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

    p1_labels = json.loads((P1_DIR / "all_labels_phase1.json").read_text())
    old_labels = json.loads((MVE_DIR / "all_labels.json").read_text())
    z01_labels = [{**r, "boss": [], "bg": ""} for r in old_labels if r.get("stage") == "0-1" and r.get("ok")]

    by_stage = {}
    for rec in p1_labels:
        if rec.get("ok"):
            by_stage.setdefault(rec["stage"], []).append(rec)
    if z01_labels:
        by_stage["0-1"] = z01_labels

    samples = []
    for stage_code, recs in sorted(by_stage.items()):
        st = cat["stages"][stage_code]
        rgb0 = np.array(Image.open(recs[0]["raw"]).convert("RGB"))
        x0, y0, aw, ah, cx0, cy0, cx1, cy1 = battlefield_crop_box(rgb0)
        rows, cols, tile_heights, centers, ground_id, air_id = build_stage_tile_masks(
            st, tile_legend, x0, y0, aw, ah, cx0, cy0, cx1, cy1
        )
        crops = [crop_resize_rgb(np.array(Image.open(r["raw"]).convert("RGB")), cx0, cy0, cx1, cy1) for r in recs]
        bg_path = recs[0].get("bg", "")
        if bg_path and os.path.exists(bg_path):
            bg_rgb = crop_resize_rgb(np.array(Image.open(bg_path).convert("RGB")), cx0, cy0, cx1, cy1)
        else:
            bg_rgb = np.median(np.stack(crops, axis=0), axis=0).astype(np.float32)

        for rec, cur_rgb in zip(recs, crops):
            tgt = make_density_targets_3ch(rows, cols, centers, rec["g"], rec["air"], rec.get("boss", []))
            samples.append({
                "stage": stage_code, "f": rec["f"], "cur_rgb": cur_rgb, "bg_rgb": bg_rgb, "tgt": tgt,
                "g": rec["g"], "air": rec["air"], "boss": rec.get("boss", []), "vfx": rec.get("vfx", 0),
                "rows": rows, "cols": cols, "tile_heights": tile_heights, "ground_id": ground_id, "air_id": air_id,
            })

    train_s, val_s = [], []
    test_unseen = {"0-1": [], "CE-6": [], "CA-4": []}
    per_train_stage = {}
    for s in samples:
        if s["stage"] in UNSEEN_STAGES:
            test_unseen[s["stage"]].append(s)
        else:
            per_train_stage.setdefault(s["stage"], []).append(s)
    for sc, lst in sorted(per_train_stage.items()):
        for i, item in enumerate(lst):
            (val_s if i % 6 == 3 else train_s).append(item)

    model = CombatVisionMobileNetV2(pretrained=True).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CombatVisionMobileNetV2 (pure ReLU6) params: {n_params:,} ({n_params/1e6:.3f}M) on {device}", flush=True)

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        (backbone_params if name.startswith(("conv_stem", "bn1", "b0", "b1", "b2", "b3", "b4")) else head_params).append(p)

    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": 6e-4},
        {"params": head_params, "lr": 2.2e-3},
    ], weight_decay=1e-4)

    n_steps = 3200
    batch_size = 16
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=3e-5)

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

            # ANISOTROPIC multi-scale random crop & aspect-ratio stretch (simulates 16:9 <-> 20:9 / 21:9 phones!)
            if random.random() < 0.88:
                H_in, W_in = cur.shape[0], cur.shape[1]
                zoom_h = random.uniform(0.62, 1.50)
                aspect_stretch = random.uniform(0.75, 1.38)
                zoom_w = max(0.55, min(1.65, zoom_h * aspect_stretch))
                ch_c = max(64, min(H_in, int(round(H_in / zoom_h))))
                cw_c = max(112, min(W_in, int(round(W_in / zoom_w))))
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

            if random.random() < 0.50:
                cur = cur[:, ::-1, :].copy()
                bg = bg[:, ::-1, :].copy()
                tgt = tgt[:, :, ::-1].copy()

            # Stronger sunlit/dark contrast + mild hue balance jitter
            if random.random() < 0.88:
                gain_g = random.uniform(0.75, 1.32)
                gain_c = np.random.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
                bias = np.random.uniform(-0.08, 0.10, size=(1, 1, 3)).astype(np.float32)
                cur = np.clip(cur * (gain_g * gain_c) + bias, 0.0, 1.0)
                bg = np.clip(bg * (gain_g * gain_c) + bias, 0.0, 1.0)

            # Half-res Android MediaProjection blur simulation
            if random.random() < 0.35:
                ds_h = random.choice([112, 144, 168])
                ds_w = int(round(ds_h * IN_W / IN_H))
                cur_t = torch.from_numpy(cur).permute(2, 0, 1).unsqueeze(0)
                cur = F.interpolate(F.interpolate(cur_t, size=(ds_h, ds_w), mode="bilinear", align_corners=False),
                                    size=(IN_H, IN_W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()

            if random.random() < 0.35:
                cur = np.clip(cur + np.random.normal(0, 0.012, cur.shape).astype(np.float32), 0.0, 1.0)

            use_bg = bg if random.random() >= 0.25 else None
            xs.append(build_input_6ch(cur, use_bg))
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
            loss = loss_pix + 0.22 * loss_cnt
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()

        ema_decay = min(0.994, 1.0 - 1.0 / (step + 15.0))
        with torch.no_grad():
            for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                p_ema.lerp_(p, 1.0 - ema_decay)
            for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                b_ema.copy_(b)

        if step in (1, 400, 800, 1200, 1600, 2000, 2400, 2800, 3200):
            ema_model.eval()
            vr = score_split(val_s, lambda s: infer_torch(ema_model, s, True), label=f"val_{step}", verbose=False)
            comp = vr["ground_f1"] + 0.7 * vr["air_f1"] + 0.6 * vr["boss_f1"]
            if comp > best_val_score and step >= 800:
                best_val_score = comp
                best_state = copy.deepcopy(ema_model.state_dict())
            print(
                f"  [step {step:4d}/{n_steps}] loss={loss.item():.4f} | val_14: gF1={vr['ground_f1']:.3f}(t1={vr['ground_f1_tol1']:.3f}) "
                f"aF1={vr['air_f1']:.3f}(t1={vr['air_f1_tol1']:.3f}) bF1={vr['boss_f1']:.3f} stMAE={vr['stack_ge2_mae']:.3f} "
                f"vfxFP={vr['vfx_fp_per_frame']:.2f} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ema_model.eval()

    best_thr, best_thr_sc = 0.45, -1.0
    for thr in (0.35, 0.40, 0.45, 0.50):
        vr = score_split(val_s, lambda s: infer_torch(ema_model, s, True), label="thr", thresh=thr, verbose=False)
        sc = vr["ground_f1"] + 0.5 * vr["air_f1"]
        if sc > best_thr_sc:
            best_thr_sc, best_thr = sc, thr
    print(f"\nVal-selected threshold = {best_thr:.2f}", flush=True)

    torch.save({"state_dict": ema_model.state_dict(), "n_params": n_params, "best_thr": best_thr},
               P1_DIR / "combat_vision_v11_mobilenetv2.pt")

    print("\n=== FP32 EMA CombatVisionMobileNetV2 (V1.1) ===", flush=True)
    fp32_res = {}
    for name, split in [
        ("val_14stages", val_s),
        ("UNSEEN_0-1_Waydroid", test_unseen["0-1"]),
        ("UNSEEN_CE-6", test_unseen["CE-6"]),
        ("UNSEEN_CA-4", test_unseen["CA-4"]),
    ]:
        fp32_res[name + "_WithDiff"] = score_split(split, lambda s: infer_torch(ema_model, s, True), f"FP32_{name}_WithDiff", thresh=best_thr)
        fp32_res[name + "_NoDiff"] = score_split(split, lambda s: infer_torch(ema_model, s, False), f"FP32_{name}_NoDiff", thresh=best_thr)

    # Export FP32 -> quant_pre_process -> Lossless Static QDQ INT8 (excluding ONLY final 1x1 regression head + Softplus!)
    model_cpu = ema_model.cpu().eval()
    fp32_onnx = str(P1_DIR / "combat_vision_v11_fp32.onnx")
    prep_onnx = str(P1_DIR / "combat_vision_v11_prep.onnx")
    int8_onnx = str(P1_DIR / "combat_vision_v11_int8.onnx")
    dummy = torch.randn(1, 6, IN_H, IN_W)
    torch.onnx.export(model_cpu, dummy, fp32_onnx, input_names=["image6"], output_names=["density3"], opset_version=17, dynamo=False)
    quant_pre_process(fp32_onnx, prep_onnx)

    # Find the exact final 1x1 density_head Conv + Sub + Softplus nodes to keep in FP32 for exact density integral
    om = onnx.load(prep_onnx)
    exclude_nodes = [
        n.name for n in om.graph.node
        if ("density_head" in n.name or n.op_type in ("Softplus", "Sub") and any("density" in x or "Softplus" in x for x in list(n.input) + list(n.output)))
    ]
    # Also exclude the last 3 nodes (density_head -> Sub -> Softplus) safely
    for n in om.graph.node[-3:]:
        if n.name not in exclude_nodes:
            exclude_nodes.append(n.name)
    print(f"Excluding {len(exclude_nodes)} tail regression nodes from INT8 quant: {exclude_nodes}", flush=True)

    class CalibReader(CalibrationDataReader):
        def __init__(self, items):
            rng = random.Random(2026)
            chosen = items[:]
            rng.shuffle(chosen)
            self.data = []
            for i, s in enumerate(chosen[:96]):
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
        model_input=prep_onnx,
        model_output=int8_onnx,
        calibration_data_reader=CalibReader(train_s),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=exclude_nodes,
    )

    fp32_kb = os.path.getsize(fp32_onnx) / 1024.0
    int8_kb = os.path.getsize(int8_onnx) / 1024.0
    print(f"\nExported V1.1 ONNX: FP32={fp32_kb:.1f} KB | INT8={int8_kb:.1f} KB", flush=True)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess_int8 = ort.InferenceSession(int8_onnx, sess_options=so, providers=["CPUExecutionProvider"])
    sess_fp32 = ort.InferenceSession(fp32_onnx, sess_options=so, providers=["CPUExecutionProvider"])

    def infer_ort(sess, s, use_diff: bool = True):
        x6 = build_input_6ch(s["cur_rgb"], s["bg_rgb"] if use_diff else None)[None]
        out = sess.run(None, {"image6": x6})[0][0] / SCALE
        return integrate_3ch(out, s["rows"], s["cols"], s["ground_id"], s["air_id"])

    print("\n=== Static QDQ INT8 ONNX (V1.1 Pure ReLU6 Parity Check!) ===", flush=True)
    int8_res = {}
    for name, split in [
        ("val_14stages", val_s),
        ("UNSEEN_0-1_Waydroid", test_unseen["0-1"]),
        ("UNSEEN_CE-6", test_unseen["CE-6"]),
        ("UNSEEN_CA-4", test_unseen["CA-4"]),
    ]:
        int8_res[name + "_WithDiff"] = score_split(split, lambda s: infer_ort(sess_int8, s, True), f"INT8_{name}_WithDiff", thresh=best_thr)
        int8_res[name + "_NoDiff"] = score_split(split, lambda s: infer_ort(sess_int8, s, False), f"INT8_{name}_NoDiff", thresh=best_thr)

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

    rep = {
        "model": "CombatVisionMobileNetV2_s16_PureReLU6_FPN80_3ch",
        "n_params": n_params,
        "best_thr": best_thr,
        "fp32_kb": round(fp32_kb, 1),
        "int8_kb": round(int8_kb, 1),
        "cpu4_int8_p50_ms": int8_p50,
        "cpu4_int8_p95_ms": int8_p95,
        "cpu4_fp32_p50_ms": fp32_p50,
        "cpu4_fp32_p95_ms": fp32_p95,
        "fp32_ema": fp32_res,
        "int8_onnx": int8_res,
    }
    (P1_DIR / "phase1_v11_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print("Saved ->", P1_DIR / "phase1_v11_report.json", flush=True)


if __name__ == "__main__":
    main()
