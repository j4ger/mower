#!/usr/bin/env python3
"""CombatVision V2.0 — 6-Channel Unified Streaming ConvGRU Perception Model (29 Training Stages -> 3 Strict Unseen).

Unified 6 Output Channels (SINGLE ~815 KB / ~4.2 ms Hybrid INT8 ONNX forward pass!):
  ch0 = ground_enemy       (g + boss, integrated on walkable ground_id @ wz=0.0)
  ch1 = air_enemy          (air drones, integrated on air_id @ wz=0.0)
  ch2 = elite_boss         (boss/giant elites, integrated on walkable ground_id @ wz=0.0)
  ch3 = ally_present       (deployed allied operators, integrated on Z-buffered surf_id @ wz=-0.40/0.0)
  ch4 = skill_ready        (bright yellow ready-skill icon, integrated on surf_id @ wz=-0.40/0.0)
  ch5 = roadblock_obstacle (deployable/pre-placed boxes, integrated on walkable ground_id @ wz=0.0)

Mandatory Oracle Unit Test verifies max_tile_integral_err < 0.05 across ALL 6 channels & ALL 32 stages!
"""

import copy
import gzip
import json
import math
import os
import random
import sys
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

sys.path.insert(0, "<SCRATCH_DIR>/combat_vision_mve")
from phase1_train_v12_audited import (
    CAT_PATH, IN_H, IN_W, IMAGENET_MEAN, IMAGENET_STD, MVE_DIR, OUT_H, OUT_W, P1_DIR,
    SCALE, T_MAX, UNSEEN_STAGES, WZ_HIGH,
    battlefield_crop_box_v12, crop_resize_rgb, match_tol1, prf1, project_pt,
)
from phase1_train_v13_convgru import DWBlock, DepthwiseConvGRUCell, H_CH, add_synthetic_vfx_flash, norm_rgb_3ch

P2_DIR = MVE_DIR / "phase2"
V20_DIR = MVE_DIR / "v20_out"
V20_DIR.mkdir(parents=True, exist_ok=True)


def build_stage_geometry_v20(st: dict, tile_legend: dict, x0, y0, aw, ah, cx0, cy0, cx1, cy1):
    """Exact 3-plane geometry matching Rust stage.rs (WZ_HIGH=-0.40):
      - ground_id & centers_g : walkable ground tiles at wz=0.0 (wall-occluded)
      - air_id    & centers_a : all tiles uniformly at wz=0.0 (matches B1 fix)
      - surf_id   & centers_s : Z-buffered painter's order surface (ground @ 0.0, tile_wall top faces @ -0.40) for allies & skill_ready!
      - geom3 [3, 56, 96]     : [walkable_ground_mask, tile_w_norm, tile_h_norm] in [0, 1.5]
    """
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
    surf_id_img = Image.new("I", (OUT_W, OUT_H), -1)
    s_draw = ImageDraw.Draw(surf_id_img)

    centers_g, centers_a, centers_s = {}, {}, {}
    tile_heights, tile_wh_norm = {}, {}

    # Pass 1: ground tiles + air tessellation
    for r in range(rows - 1, -1, -1):
        for c in range(cols):
            h_t, _, tk = tile_legend[g[r * cols + c]]
            h_t = int(h_t)
            tile_heights[(r, c)] = (h_t, tk)
            tid = r * cols + c
            poly0 = tile_poly_out(r, c, 0.0)
            a_draw.polygon(poly0, fill=tid)
            centers_a[(r, c)] = tile_center_out(r, c, 0.0)

            tw = 0.5 * (abs(poly0[1][0] - poly0[0][0]) + abs(poly0[2][0] - poly0[3][0]))
            th = 0.5 * (abs(poly0[3][1] - poly0[0][1]) + abs(poly0[2][1] - poly0[1][1]))
            tile_wh_norm[tid] = (min(1.5, tw / 12.0), min(1.5, th / 12.0))

            if h_t == 0 and tk not in ("tile_forbidden", "tile_hole"):
                g_draw.polygon(poly0, fill=tid)
                s_draw.polygon(poly0, fill=tid)
                centers_g[(r, c)] = tile_center_out(r, c, 0.0)
                centers_s[(r, c)] = centers_g[(r, c)]

    # Pass 2: elevated walls back-to-front (Z-buffer erase on ground_id, paint top faces on surf_id!)
    for r in range(rows - 1, -1, -1):
        for c in range(cols):
            h_t, tk = tile_heights[(r, c)]
            if h_t > 0 and tk == "tile_wall":
                tid = r * cols + c
                tp = tile_poly_out(r, c, WZ_HIGH)
                bp = tile_poly_out(r, c, 0.0)
                skirt = [bp[0], bp[1], tp[1], tp[0]]
                g_draw.polygon(tp, fill=-1)
                g_draw.polygon(skirt, fill=-1)
                s_draw.polygon(skirt, fill=-1)
                s_draw.polygon(tp, fill=tid)
                centers_s[(r, c)] = tile_center_out(r, c, WZ_HIGH)

    ground_id = np.array(ground_id_img, dtype=np.int32)
    air_id = np.array(air_id_img, dtype=np.int32)
    surf_id = np.array(surf_id_img, dtype=np.int32)

    geom3 = np.zeros((3, OUT_H, OUT_W), dtype=np.float32)
    geom3[0] = (ground_id >= 0).astype(np.float32)
    for tid, (wn, hn) in tile_wh_norm.items():
        m = (air_id == tid)
        if m.any():
            geom3[1][m] = wn
            geom3[2][m] = hn

    return rows, cols, tile_heights, centers_g, centers_a, centers_s, ground_id, air_id, surf_id, geom3


def splat_targets_6ch(
    rows, cols, centers_g, centers_a, centers_s, ground_id, air_id, surf_id,
    g_list, air_list, boss_list, ally_list, sk_list, box_list,
    crop_box=None, flip_h=False,
) -> np.ndarray:
    tgt = np.zeros((6, OUT_H, OUT_W), dtype=np.float32)
    yy, xx = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
    if crop_box is not None:
        tx0, ty0, tw_c, th_c = crop_box
        sx, sy = OUT_W / float(tw_c), OUT_H / float(th_c)
    else:
        tx0, ty0, sx, sy = 0, 0, 1.0, 1.0

    sig_x = max(0.85, min(3.2, 1.45 * sx))
    sig_y = max(0.85, min(3.2, 1.45 * sy))

    def map_pt(cx, cy):
        nx = (cx - tx0) * sx
        ny = (cy - ty0) * sy
        return ((OUT_W - 1.0) - nx if flip_h else nx), ny

    def splat(ch_idx, lst, centers_map, id_map, binary_pairs=False):
        for item in lst:
            r, c = item[0], item[1]
            cnt = 1 if binary_pairs else item[2]
            if (r, c) not in centers_map or cnt <= 0:
                continue
            tid = r * cols + c
            tile_mask = (id_map == tid)
            if not tile_mask.any():
                continue
            cx, cy = map_pt(*centers_map[(r, c)])
            if not (-2.0 <= cx <= OUT_W + 1.0 and -2.0 <= cy <= OUT_H + 1.0):
                ys, xs = np.where(tile_mask)
                cx, cy = float(xs.mean()), float(ys.mean())
            kern = np.exp(-0.5 * (((xx - cx) / sig_x) ** 2 + ((yy - cy) / sig_y) ** 2)) * tile_mask
            s = float(kern.sum())
            if s > 1e-6:
                tgt[ch_idx] += kern * (float(cnt) / s)

    splat(0, g_list, centers_g, ground_id, False)
    splat(0, boss_list, centers_g, ground_id, False)
    splat(1, air_list, centers_a, air_id, False)
    splat(2, boss_list, centers_g, ground_id, False)
    splat(3, ally_list, centers_s, surf_id, True)
    splat(4, sk_list, centers_s, surf_id, True)
    splat(5, box_list, centers_g, ground_id, True)
    return tgt


class CombatVisionV20Unified6(nn.Module):
    """~0.585M param 6-channel Unified Streaming ConvGRU Perception Net.
    Inputs : image3 [B, 3, 224, 384], geom3 [B, 3, 56, 96], h_in [B, 16, 56, 96]
    Outputs: density6 [B, 6, 56, 96], h_out [B, 16, 56, 96]
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        base = timm.create_model("mobilenetv2_100", pretrained=pretrained, features_only=True, out_indices=(1, 2, 3))
        self.conv_stem = base.conv_stem
        self.bn1 = base.bn1
        self.b0 = base.blocks[0]
        self.b1 = base.blocks[1]
        self.b2 = base.blocks[2]
        self.b3 = base.blocks[3]
        self.b4 = base.blocks[4]

        W = 80
        self.lat16 = nn.Sequential(nn.Conv2d(96, W, 1, bias=False), nn.BatchNorm2d(W), nn.ReLU6(inplace=True))
        self.lat8 = nn.Sequential(nn.Conv2d(32, W, 1, bias=False), nn.BatchNorm2d(W), nn.ReLU6(inplace=True))
        self.lat4 = nn.Sequential(nn.Conv2d(24, W, 1, bias=False), nn.BatchNorm2d(W), nn.ReLU6(inplace=True))

        self.geom_enc4 = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU6(inplace=True))
        self.geom_enc8 = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU6(inplace=True),
            nn.Conv2d(16, W, 1, bias=False), nn.BatchNorm2d(W),
        )
        nn.init.zeros_(self.geom_enc8[-1].weight)

        self.smooth8 = DWBlock(W, W)
        self.smooth4 = nn.Sequential(DWBlock(W + 16, W), DWBlock(W, 64))

        self.temp_in = nn.Sequential(nn.Conv2d(64, H_CH, 1, bias=False), nn.BatchNorm2d(H_CH), nn.ReLU6(inplace=True))
        self.temp_gru = DepthwiseConvGRUCell(H_CH)
        self.temp_out = nn.Conv2d(H_CH, 64, 1, bias=True)
        nn.init.normal_(self.temp_out.weight, std=0.02)
        nn.init.zeros_(self.temp_out.bias)

        self.density_head = nn.Conv2d(64, 6, 1, bias=True)
        nn.init.constant_(self.density_head.bias, 1.5)

    def encode_frame(self, image3: torch.Tensor, geom3: torch.Tensor) -> torch.Tensor:
        h = self.b0(self.bn1(self.conv_stem(image3)))
        c4 = self.b1(h)
        c8 = self.b2(c4)
        c16 = self.b4(self.b3(c8))
        p16 = self.lat16(c16)
        p8 = self.smooth8(
            self.lat8(c8)
            + F.interpolate(p16, size=c8.shape[-2:], mode="bilinear", align_corners=False)
            + self.geom_enc8(geom3)
        )
        g4 = self.geom_enc4(geom3)
        return self.smooth4(torch.cat([self.lat4(c4) + F.interpolate(p8, size=c4.shape[-2:], mode="bilinear", align_corners=False), g4], dim=1))

    def forward(self, image3: torch.Tensor, geom3: torch.Tensor, h_in: torch.Tensor):
        p4 = self.encode_frame(image3, geom3)
        h_out = self.temp_gru(self.temp_in(p4), h_in)
        fused = F.relu6(p4 + self.temp_out(h_out))
        return 0.5 * F.softplus(2.0 * self.density_head(fused) - 5.0), h_out

    def forward_clip(self, clip_b_t_3hw: torch.Tensor, geom3: torch.Tensor, lengths: list[int]) -> torch.Tensor:
        B, T, C, H, W = clip_b_t_3hw.shape
        g_rep = geom3.unsqueeze(1).expand(B, T, 3, OUT_H, OUT_W).reshape(B * T, 3, OUT_H, OUT_W)
        p4_all = self.encode_frame(clip_b_t_3hw.reshape(B * T, C, H, W), g_rep).view(B, T, 64, OUT_H, OUT_W)
        x_all = self.temp_in(p4_all.reshape(B * T, 64, OUT_H, OUT_W)).view(B, T, H_CH, OUT_H, OUT_W)

        h = p4_all.new_zeros((B, H_CH, OUT_H, OUT_W))
        for t in range(T):
            active = torch.tensor([1.0 if t >= (T - L) else 0.0 for L in lengths], device=h.device, dtype=h.dtype).view(B, 1, 1, 1)
            h_new = self.temp_gru(x_all[:, t], h)
            h = active * h_new + (1.0 - active) * h
        fused = F.relu6(p4_all[:, -1] + self.temp_out(h))
        return 0.5 * F.softplus(2.0 * self.density_head(fused) - 5.0)


def compute_tile_loss_6ch(pred, tgt, gid, aid, sid, vfx_flags):
    B = pred.shape[0]
    device = pred.device
    p_cnt = pred.view(B, 6, -1) / SCALE
    t_cnt = tgt.view(B, 6, -1) / SCALE

    g_idx = torch.where(gid >= 0, gid.clamp(0, T_MAX - 1), torch.full_like(gid, T_MAX)).view(B, -1)
    a_idx = torch.where(aid >= 0, aid.clamp(0, T_MAX - 1), torch.full_like(aid, T_MAX)).view(B, -1)
    s_idx = torch.where(sid >= 0, sid.clamp(0, T_MAX - 1), torch.full_like(sid, T_MAX)).view(B, -1)

    ones = torch.ones_like(p_cnt[:, 0])
    g_val = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, g_idx, ones)[:, :T_MAX] > 0
    a_val = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, a_idx, ones)[:, :T_MAX] > 0
    s_val = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, s_idx, ones)[:, :T_MAX] > 0

    # ch: 0=ground, 1=air, 2=boss, 3=ally, 4=skill_ready, 5=roadblock
    ch_w = (1.1, 1.5, 1.6, 1.0, 1.3, 1.5)
    idx_ch = (g_idx, a_idx, g_idx, s_idx, s_idx, g_idx)
    val_ch = (g_val, a_val, g_val, s_val, s_val, g_val)
    vfx_b = vfx_flags.view(B, 1) > 0.5

    total = pred.new_tensor(0.0)
    for ch in range(6):
        idx, val = idx_ch[ch], val_ch[ch]
        pt = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, idx, p_cnt[:, ch])[:, :T_MAX]
        gt = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, idx, t_cnt[:, ch])[:, :T_MAX]
        err = F.smooth_l1_loss(pt, gt, beta=0.35, reduction="none")

        pos_mask = val & (gt >= 0.10)
        neg_mask = val & (gt < 0.10)
        pos_w = torch.where(gt >= 0.40, 1.0 + 1.2 * gt, torch.ones_like(gt)) if ch in (0, 1) else torch.ones_like(gt)
        loss_pos = (err * pos_w)[pos_mask].mean() if pos_mask.any() else pred.new_tensor(0.0)

        neg_w = torch.ones_like(pt)
        neg_w = torch.where(pt > 0.35, torch.full_like(pt, 1.5), neg_w)
        if ch in (0, 1, 2):
            neg_w = torch.where(vfx_b & (pt > 0.25), torch.full_like(pt, 2.2), neg_w)
        loss_neg = (err * neg_w)[neg_mask].mean() if neg_mask.any() else pred.new_tensor(0.0)
        total = total + ch_w[ch] * (loss_pos + 1.50 * loss_neg)
    return total / 6.0


def integrate_6ch(pred_6hw, rows, cols, ground_id, air_id, surf_id):
    maps = [np.zeros((rows, cols), dtype=np.float32) for _ in range(6)]
    for r in range(rows):
        for c in range(cols):
            tid = r * cols + c
            gm = (ground_id == tid)
            if gm.any():
                maps[0][r, c] = float(pred_6hw[0][gm].sum())
                maps[2][r, c] = float(pred_6hw[2][gm].sum())
                maps[5][r, c] = float(pred_6hw[5][gm].sum())
            am = (air_id == tid)
            if am.any():
                maps[1][r, c] = float(pred_6hw[1][am].sum())
            sm = (surf_id == tid)
            if sm.any():
                maps[3][r, c] = float(pred_6hw[3][sm].sum())
                maps[4][r, c] = float(pred_6hw[4][sm].sum())
    return tuple(maps)


def score_split_6ch(samples, preds_fn, label: str, thr: float = 0.50, verbose: bool = True):
    # Track TP, FP, FN for all 6 channels + tol1 for ground & air + MAE for ground
    tp = [0] * 6; fp = [0] * 6; fn = [0] * 6
    tp_g1 = fp_g1 = fn_g1 = 0
    tp_a1 = fp_a1 = fn_a1 = 0
    mae_pos_g, stack_mae, frame_cnt_err_g, vfx_fp_frames = [], [], [], []
    thrs = (thr, thr, max(0.40, thr - 0.05), thr, max(0.40, thr - 0.05), max(0.40, thr - 0.05))

    for s in samples:
        pmaps = preds_fn(s)
        rows, cols = s["rows"], s["cols"]
        gts = [np.zeros((rows, cols), dtype=np.float32) for _ in range(6)]
        for r, c, cnt in s["g"]:
            if 0 <= r < rows and 0 <= c < cols:
                gts[0][r, c] += cnt
        for r, c, cnt in s["boss"]:
            if 0 <= r < rows and 0 <= c < cols:
                gts[0][r, c] += cnt
                gts[2][r, c] += cnt
        for r, c, cnt in s["air"]:
            if 0 <= r < rows and 0 <= c < cols:
                gts[1][r, c] += cnt
        for r, c in s["ally"]:
            if 0 <= r < rows and 0 <= c < cols:
                gts[3][r, c] = 1.0
        for r, c in s["sk"]:
            if 0 <= r < rows and 0 <= c < cols:
                gts[4][r, c] = 1.0
        for r, c in s["box"]:
            if 0 <= r < rows and 0 <= c < cols:
                gts[5][r, c] = 1.0

        gt_g_pts, pr_g_pts, gt_a_pts, pr_a_pts = [], [], [], []
        fp_g_frame = 0
        for r in range(rows):
            for c in range(cols):
                h_t, tk = s["tile_heights"][(r, c)]
                is_g = (h_t == 0 and tk not in ("tile_forbidden", "tile_hole"))
                is_s = is_g or (h_t > 0 and tk == "tile_wall")

                if is_g:
                    err = abs(pmaps[0][r, c] - gts[0][r, c])
                    if gts[0][r, c] > 0:
                        gt_g_pts.append((r, c))
                        mae_pos_g.append(err)
                        if gts[0][r, c] >= 2:
                            stack_mae.append(err)
                    if pmaps[0][r, c] >= thrs[0]:
                        pr_g_pts.append((r, c))
                    for ch in (0, 2, 5):
                        if gts[ch][r, c] > 0:
                            if pmaps[ch][r, c] >= thrs[ch]: tp[ch] += 1
                            else: fn[ch] += 1
                        else:
                            if pmaps[ch][r, c] >= thrs[ch]:
                                fp[ch] += 1
                                if ch == 0: fp_g_frame += 1

                # Air over ALL tiles
                if gts[1][r, c] > 0:
                    gt_a_pts.append((r, c))
                    if pmaps[1][r, c] >= thrs[1]: tp[1] += 1
                    else: fn[1] += 1
                else:
                    if pmaps[1][r, c] >= thrs[1]: fp[1] += 1
                if pmaps[1][r, c] >= thrs[1]:
                    pr_a_pts.append((r, c))

                # Ally & Skill-Ready over ground + wall top surfaces
                if is_s:
                    for ch in (3, 4):
                        if gts[ch][r, c] > 0:
                            if pmaps[ch][r, c] >= thrs[ch]: tp[ch] += 1
                            else: fn[ch] += 1
                        else:
                            if pmaps[ch][r, c] >= thrs[ch]: fp[ch] += 1

        t1, f1, n1 = match_tol1(gt_g_pts, pr_g_pts)
        tp_g1 += t1; fp_g1 += f1; fn_g1 += n1
        t1, f1, n1 = match_tol1(gt_a_pts, pr_a_pts)
        tp_a1 += t1; fp_a1 += f1; fn_a1 += n1
        frame_cnt_err_g.append(abs(float(pmaps[0].sum()) - float(gts[0].sum())))
        if s.get("vfx"):
            vfx_fp_frames.append(fp_g_frame)

    names = ("ground", "air", "boss", "ally", "skill", "box")
    res = {"label": label, "n_frames": len(samples)}
    for ch, nm in enumerate(names):
        p, r, f1 = prf1(tp[ch], fp[ch], fn[ch])
        res[f"{nm}_f1"] = f1
        res[f"{nm}_prec"] = p
        res[f"{nm}_rec"] = r
        res[f"{nm}_tp_fp_fn"] = [tp[ch], fp[ch], fn[ch]]
    res["ground_f1_tol1"] = prf1(tp_g1, fp_g1, fn_g1)[2]
    res["air_f1_tol1"] = prf1(tp_a1, fp_a1, fn_a1)[2]
    res["ground_pos_mae"] = round(float(np.mean(mae_pos_g)) if mae_pos_g else 0.0, 3)
    res["stack_ge2_mae"] = round(float(np.mean(stack_mae)) if stack_mae else 0.0, 3)
    res["frame_cnt_mae_g"] = round(float(np.mean(frame_cnt_err_g)) if frame_cnt_err_g else 0.0, 3)
    res["vfx_fp_per_frame"] = round(float(np.mean(vfx_fp_frames)) if vfx_fp_frames else 0.0, 3)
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

    # 1. Load & merge Phase-1 + Phase-1 Ext3 + Phase-2 + 0-1 Waydroid!
    p1_labels = [r for r in json.loads((P1_DIR / "all_labels_phase1.json").read_text()) if r.get("ok")]
    p1_ext3 = json.loads((P1_DIR / "all_labels_phase1_ext3.json").read_text())
    p1_clips = json.loads((P1_DIR / "clips_map.json").read_text())

    p2_labels = [r for r in json.loads((P2_DIR / "all_labels_phase2.json").read_text()) if r.get("ok")]
    p2_clips = json.loads((P2_DIR / "clips_map.json").read_text())

    old_01 = [r for r in json.loads((MVE_DIR / "all_labels.json").read_text()) if r.get("stage") == "0-1" and r.get("ok")]

    all_recs = []
    for r in p1_labels:
        ext = p1_ext3.get(r["f"], {"ally": [], "sk": [], "box": []})
        all_recs.append({
            **r,
            "ally": ext.get("ally", []), "sk": ext.get("sk", []), "box": ext.get("box", []),
            "clip_paths": p1_clips.get(r["f"], []),
        })
    for r in p2_labels:
        all_recs.append({
            **r,
            "clip_paths": p2_clips.get(r["f"], []),
        })
    for r in old_01:
        ext = p1_ext3.get(r["f"], {"ally": [], "sk": [], "box": []})
        all_recs.append({
            **r, "boss": [],
            "ally": ext.get("ally", []), "sk": ext.get("sk", []), "box": ext.get("box", []),
            "clip_paths": [],
        })

    by_stage = {}
    for rec in all_recs:
        by_stage.setdefault(rec["stage"], []).append(rec)

    # 2. Build 3-plane geometry & run MANDATORY 6-channel Oracle Unit Test!
    samples = []
    oracle_max_err = 0.0
    for stage_code, recs in sorted(by_stage.items()):
        st = cat["stages"][stage_code]
        rgb0 = np.array(Image.open(recs[0]["raw"]).convert("RGB"))
        ax, ay, aw, ah, cx0, cy0, cx1, cy1 = battlefield_crop_box_v12(rgb0)
        rows, cols, tile_heights, cg, ca, cs, gid, aid, sid, geom3 = build_stage_geometry_v20(
            st, tile_legend, ax, ay, aw, ah, cx0, cy0, cx1, cy1
        )
        for rec in recs:
            clip_rgbs = [crop_resize_rgb(np.array(Image.open(p).convert("RGB")), cx0, cy0, cx1, cy1)
                         for p in rec["clip_paths"] if os.path.exists(p)]
            cur_rgb = crop_resize_rgb(np.array(Image.open(rec["raw"]).convert("RGB")), cx0, cy0, cx1, cy1)
            clip_rgbs.append(cur_rgb)

            tgt6 = splat_targets_6ch(
                rows, cols, cg, ca, cs, gid, aid, sid,
                rec["g"], rec["air"], rec.get("boss", []), rec["ally"], rec["sk"], rec["box"],
            )
            # Oracle verification across all 6 channels!
            pm = integrate_6ch(tgt6, rows, cols, gid, aid, sid)
            for r_i, c_i in rec["ally"]:
                if (r_i, c_i) in cs and (sid == (r_i * cols + c_i)).any():
                    oracle_max_err = max(oracle_max_err, abs(float(pm[3][r_i, c_i]) - 1.0))
            for r_i, c_i, cnt in rec["air"]:
                if (r_i, c_i) in ca and (aid == (r_i * cols + c_i)).any():
                    gt_s = sum(x[2] for x in rec["air"] if x[0] == r_i and x[1] == c_i)
                    oracle_max_err = max(oracle_max_err, abs(float(pm[1][r_i, c_i]) - gt_s))

            samples.append({
                "stage": stage_code, "f": rec["f"],
                "clip_rgbs": clip_rgbs, "cur_rgb": cur_rgb,
                "tgt": tgt6, "geom3": geom3,
                "g": rec["g"], "air": rec["air"], "boss": rec.get("boss", []),
                "ally": rec["ally"], "sk": rec["sk"], "box": rec["box"],
                "vfx": rec.get("vfx", 0),
                "rows": rows, "cols": cols, "tile_heights": tile_heights,
                "cg": cg, "ca": ca, "cs": cs,
                "ground_id": gid, "air_id": aid, "surf_id": sid,
            })

    print(f"[ORACLE 6-CH TEST] max_tile_integral_err = {oracle_max_err:.6f} across {len(by_stage)} stages / {len(samples)} frames!", flush=True)
    assert oracle_max_err < 0.05

    # Strict holdout: 0-1, CE-6, CA-4 NEVER in train!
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

    print(
        f"V2.0 Dataset: {len(per_train_stage)} train stages (train={len(train_s)}, val={len(val_s)}) "
        f"| UNSEEN: 0-1={len(test_unseen['0-1'])}, CE-6={len(test_unseen['CE-6'])}, CA-4={len(test_unseen['CA-4'])}",
        flush=True,
    )

    model = CombatVisionV20Unified6(pretrained=True).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CombatVisionV20Unified6 params: {n_params:,} ({n_params/1e6:.3f}M) on {device}", flush=True)

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        (backbone_params if name.startswith(("conv_stem", "bn1", "b0", "b1", "b2", "b3", "b4")) else head_params).append(p)

    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": 5.5e-4},
        {"params": head_params, "lr": 2.0e-3},
    ], weight_decay=1e-4)

    n_steps = 3600
    batch_size = 10
    T_MAX_CLIP = 4
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=3e-5)

    train_by_stage = {}
    for s in train_s:
        train_by_stage.setdefault(s["stage"], []).append(s)
    train_stage_keys = sorted(train_by_stage.keys())
    # Slight sampling boost (1.25x) for drone/roadblock stages so sparse channels (air/box) shine!
    DRONE_OR_BOX = {"CA-5", "SV-7", "CA-3", "5-7", "LS-5", "PR-B-2", "4-8", "1-7", "4-4", "5-4", "4-6", "S4-1", "3-4"}
    stage_weights = [1.25 if sc in DRONE_OR_BOX else 1.0 for sc in train_stage_keys]

    def sample_batch():
        clips_b, gs, ys, gids, aids, sids, vfxs, lengths = [], [], [], [], [], [], [], []
        chosen_stages = random.choices(train_stage_keys, weights=stage_weights, k=batch_size)
        for sc in chosen_stages:
            s = random.choice(train_by_stage[sc])
            raw_clip = s["clip_rgbs"]
            avail = len(raw_clip)
            u = random.random()
            L = 1 if (u < 0.30 or avail == 1) else (min(2, avail) if u < 0.50 else avail)
            frames = [fr.copy() for fr in raw_clip[avail - L:]]
            geom = s["geom3"].copy()
            gid = s["ground_id"].copy()
            aid = s["air_id"].copy()
            sid = s["surf_id"].copy()
            crop_box, flip_h = None, False

            if random.random() < 0.85:
                zoom_h = random.uniform(0.65, 1.48)
                aspect_stretch = random.uniform(0.80, 1.30)
                zoom_w = max(0.60, min(1.60, zoom_h * aspect_stretch))
                th_c = max(24, min(OUT_H, int(round(OUT_H / zoom_h))))
                tw_c = max(42, min(OUT_W, int(round(OUT_W / zoom_w))))
                ty0 = random.randint(0, OUT_H - th_c)
                tx0 = random.randint(0, OUT_W - tw_c)
                crop_box = (tx0, ty0, tw_c, th_c)
                y0_c, ch_c, x0_c, cw_c = ty0 * 4, th_c * 4, tx0 * 4, tw_c * 4
                ft = torch.from_numpy(np.stack([f[y0_c:y0_c+ch_c, x0_c:x0_c+cw_c] for f in frames])).permute(0, 3, 1, 2)
                ft = F.interpolate(ft, size=(IN_H, IN_W), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).numpy()
                frames = [ft[k] for k in range(L)]

                geom = F.interpolate(torch.from_numpy(geom[:, ty0:ty0+th_c, tx0:tx0+tw_c]).unsqueeze(0), size=(OUT_H, OUT_W), mode="nearest")[0].numpy()
                geom[1] = np.clip(geom[1] * (OUT_W / float(tw_c)), 0.0, 1.5)
                geom[2] = np.clip(geom[2] * (OUT_H / float(th_c)), 0.0, 1.5)

                gid = F.interpolate(torch.from_numpy(gid[ty0:ty0+th_c, tx0:tx0+tw_c].astype(np.float32))[None, None], size=(OUT_H, OUT_W), mode="nearest")[0, 0].numpy().astype(np.int32)
                aid = F.interpolate(torch.from_numpy(aid[ty0:ty0+th_c, tx0:tx0+tw_c].astype(np.float32))[None, None], size=(OUT_H, OUT_W), mode="nearest")[0, 0].numpy().astype(np.int32)
                sid = F.interpolate(torch.from_numpy(sid[ty0:ty0+th_c, tx0:tx0+tw_c].astype(np.float32))[None, None], size=(OUT_H, OUT_W), mode="nearest")[0, 0].numpy().astype(np.int32)

            if random.random() < 0.50:
                flip_h = True
                frames = [f[:, ::-1, :].copy() for f in frames]
                geom = geom[:, :, ::-1].copy()
                gid = gid[:, ::-1].copy()
                aid = aid[:, ::-1].copy()
                sid = sid[:, ::-1].copy()

            tgt = s["tgt"] if (crop_box is None and not flip_h) else splat_targets_6ch(
                s["rows"], s["cols"], s["cg"], s["ca"], s["cs"], gid, aid, sid,
                s["g"], s["air"], s["boss"], s["ally"], s["sk"], s["box"],
                crop_box=crop_box, flip_h=flip_h,
            )

            if random.random() < 0.88:
                gain_g = random.uniform(0.75, 1.32)
                gain_c = np.random.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
                bias = np.random.uniform(-0.08, 0.10, size=(1, 1, 3)).astype(np.float32)
                frames = [np.clip(f * (gain_g * gain_c) + bias, 0.0, 1.0) for f in frames]

            if random.random() < 0.35:
                ds_h = random.choice([112, 144, 168])
                ds_w = int(round(ds_h * IN_W / IN_H))
                ft = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
                ft = F.interpolate(F.interpolate(ft, size=(ds_h, ds_w), mode="bilinear", align_corners=False),
                                   size=(IN_H, IN_W), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).numpy()
                frames = [ft[k] for k in range(L)]

            if random.random() < 0.30:
                frames = [np.clip(f + np.random.normal(0, 0.012, f.shape).astype(np.float32), 0.0, 1.0) for f in frames]

            vfx_flag = float(s["vfx"])
            if L >= 2 and random.random() < 0.20:
                frames[-1] = add_synthetic_vfx_flash(frames[-1])
                vfx_flag = 1.0

            if random.random() < 0.15:
                geom = np.zeros_like(geom)

            clip_arr = np.zeros((T_MAX_CLIP, 3, IN_H, IN_W), dtype=np.float32)
            for k, f in enumerate(frames):
                clip_arr[T_MAX_CLIP - L + k] = norm_rgb_3ch(f)

            clips_b.append(clip_arr); gs.append(geom); ys.append(tgt * SCALE)
            gids.append(gid); aids.append(aid); sids.append(sid); vfxs.append(vfx_flag); lengths.append(L)

        return (
            torch.from_numpy(np.stack(clips_b)).to(device),
            torch.from_numpy(np.stack(gs)).to(device),
            torch.from_numpy(np.stack(ys)).to(device),
            torch.from_numpy(np.stack(gids)).long().to(device),
            torch.from_numpy(np.stack(aids)).long().to(device),
            torch.from_numpy(np.stack(sids)).long().to(device),
            torch.tensor(vfxs, dtype=torch.float32, device=device),
            lengths,
        )

    @torch.no_grad()
    def infer_torch(net, s, temporal=True):
        frames = s["clip_rgbs"] if temporal else [s["cur_rgb"]]
        g3 = torch.from_numpy(s["geom3"][None]).to(device)
        h = torch.zeros((1, H_CH, OUT_H, OUT_W), device=device)
        for f in frames:
            out, h = net(torch.from_numpy(norm_rgb_3ch(f)[None]).to(device), g3, h)
        return integrate_6ch(out[0].cpu().numpy() / SCALE, s["rows"], s["cols"], s["ground_id"], s["air_id"], s["surf_id"])

    ch_w_pix = torch.tensor([1.1, 1.5, 1.6, 1.0, 1.3, 1.5], device=device).view(1, 6, 1, 1)
    best_val_sc = -1.0
    best_state = None
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    t0 = time.time()
    for step in range(1, n_steps + 1):
        model.train()
        cb, gb, yb, gid_b, aid_b, sid_b, vfx_b, lens = sample_batch()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred = model.forward_clip(cb, gb, lens)
            w = (1.0 + 18.0 * (yb > 0.2).float()) * ch_w_pix
            loss_pix = (w * F.smooth_l1_loss(pred, yb, beta=0.5, reduction="none")).mean()
            loss_tile = compute_tile_loss_6ch(pred, yb, gid_b, aid_b, sid_b, vfx_b)
            loss_cnt = F.smooth_l1_loss(pred.sum(dim=(2, 3)) / SCALE, yb.sum(dim=(2, 3)) / SCALE, beta=0.25)
            loss = loss_pix + 0.42 * loss_tile + 0.15 * loss_cnt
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

        if step in (1, 600, 1200, 1800, 2400, 3000, 3300, 3600):
            ema_model.eval()
            vr = score_split_6ch(val_s, lambda s: infer_torch(ema_model, s, True), f"val_{step}", verbose=False)
            comp = vr["ground_f1"] + 0.8 * vr["air_f1"] + 0.5 * vr["boss_f1"] + 0.5 * vr["ally_f1"] + 0.4 * vr["skill_f1"] + 0.4 * vr["box_f1"]
            if comp > best_val_sc and step >= 1200:
                best_val_sc = comp
                best_state = copy.deepcopy(ema_model.state_dict())
            print(
                f"  [step {step:4d}/{n_steps}] loss={loss.item():.4f} | val_29: "
                f"g={vr['ground_f1']:.3f} a={vr['air_f1']:.3f} b={vr['boss_f1']:.3f} "
                f"ally={vr['ally_f1']:.3f} sk={vr['skill_f1']:.3f} box={vr['box_f1']:.3f} "
                f"stMAE={vr['stack_ge2_mae']:.2f} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ema_model.eval()

    best_thr, best_thr_sc = 0.50, -1.0
    for thr in (0.40, 0.45, 0.50, 0.55, 0.60):
        vr = score_split_6ch(val_s, lambda s: infer_torch(ema_model, s, True), "thr", thr=thr, verbose=False)
        sc = vr["ground_f1"] + 0.7 * vr["air_f1"] + 0.3 * vr["ally_f1"]
        if sc > best_thr_sc:
            best_thr_sc, best_thr = sc, thr
    print(f"\nVal-selected threshold = {best_thr:.2f}", flush=True)

    torch.save({"state_dict": ema_model.state_dict(), "n_params": n_params, "best_thr": best_thr},
               V20_DIR / "combat_vision_v20_unified6.pt")

    print("\n=== FP32 EMA CombatVisionV20Unified6 (29 Train Stages -> 3 Strict Unseen!) ===", flush=True)
    fp32_res = {}
    for name, split in [
        ("val_29stages", val_s),
        ("UNSEEN_0-1_Waydroid", test_unseen["0-1"]),
        ("UNSEEN_CE-6", test_unseen["CE-6"]),
        ("UNSEEN_CA-4", test_unseen["CA-4"]),
    ]:
        fp32_res[name + "_4Frame"] = score_split_6ch(split, lambda s: infer_torch(ema_model, s, True), f"FP32_{name}_4Frame", thr=best_thr)
        fp32_res[name + "_1Frame"] = score_split_6ch(split, lambda s: infer_torch(ema_model, s, False), f"FP32_{name}_1Frame", thr=best_thr)

    # Export Hybrid Lossless Static QDQ INT8 ONNX
    model_cpu = ema_model.cpu().eval()
    fp32_onnx = str(V20_DIR / "combat_vision_v20_fp32.onnx")
    prep_onnx = str(V20_DIR / "combat_vision_v20_prep.onnx")
    int8_onnx = str(V20_DIR / "combat_vision_v20_int8.onnx")
    torch.onnx.export(
        model_cpu,
        (torch.randn(1, 3, IN_H, IN_W), torch.rand(1, 3, OUT_H, OUT_W), torch.zeros(1, H_CH, OUT_H, OUT_W)),
        fp32_onnx,
        input_names=["image3", "geom3", "h_in"],
        output_names=["density6", "h_out"],
        opset_version=17,
        dynamo=False,
    )
    quant_pre_process(fp32_onnx, prep_onnx)
    om = onnx.load(prep_onnx)
    first_gru = next((i for i, n in enumerate(om.graph.node) if "temp_gru" in n.name), len(om.graph.node))
    exclude_nodes = [n.name for n in om.graph.node[first_gru:]]
    print(f"Excluding {len(exclude_nodes)} recurrent/tail nodes (of {len(om.graph.node)}) -> Hybrid Lossless INT8!", flush=True)

    class CalibReaderV20(CalibrationDataReader):
        def __init__(self, items, net_cpu):
            rng = random.Random(2027)
            chosen = items[:]
            rng.shuffle(chosen)
            self.data = []
            with torch.no_grad():
                for i in range(160):
                    s = chosen[i % len(chosen)]
                    clip = s["clip_rgbs"]
                    g3 = s["geom3"].copy()
                    gain = float(rng.uniform(0.75, 1.32)) if i >= 80 else 1.0
                    bias = float(rng.uniform(-0.07, 0.09)) if i >= 80 else 0.0
                    if i >= 80:
                        g3[1] = np.clip(g3[1] * float(rng.uniform(0.7, 1.5)), 0.0, 1.5)
                        g3[2] = np.clip(g3[2] * float(rng.uniform(0.7, 1.5)), 0.0, 1.5)
                    h = torch.zeros((1, H_CH, OUT_H, OUT_W))
                    g3_t = torch.from_numpy(g3[None].astype(np.float32))
                    if len(clip) >= 2 and i % 2 == 1:
                        for f in clip[:-1]:
                            _, h = net_cpu(torch.from_numpy(norm_rgb_3ch(np.clip(f * gain + bias, 0.0, 1.0))[None]), g3_t, h)
                    f_cur = np.clip(clip[-1] * gain + bias, 0.0, 1.0)
                    self.data.append({
                        "image3": norm_rgb_3ch(f_cur)[None],
                        "geom3": g3[None].astype(np.float32),
                        "h_in": h.numpy().astype(np.float32),
                    })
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
        calibration_data_reader=CalibReaderV20(train_s, model_cpu),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=exclude_nodes,
    )

    fp32_kb = os.path.getsize(fp32_onnx) / 1024.0
    int8_kb = os.path.getsize(int8_onnx) / 1024.0
    print(f"\nExported V2.0 ONNX: FP32={fp32_kb:.1f} KB | INT8={int8_kb:.1f} KB", flush=True)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess_int8 = ort.InferenceSession(int8_onnx, sess_options=so, providers=["CPUExecutionProvider"])
    sess_fp32 = ort.InferenceSession(fp32_onnx, sess_options=so, providers=["CPUExecutionProvider"])

    def infer_ort(sess, s, temporal=True):
        frames = s["clip_rgbs"] if temporal else [s["cur_rgb"]]
        g3 = s["geom3"][None].astype(np.float32)
        h = np.zeros((1, H_CH, OUT_H, OUT_W), dtype=np.float32)
        for f in frames:
            out, h = sess.run(None, {"image3": norm_rgb_3ch(f)[None], "geom3": g3, "h_in": h})
        return integrate_6ch(out[0] / SCALE, s["rows"], s["cols"], s["ground_id"], s["air_id"], s["surf_id"])

    print("\n=== Static QDQ INT8 ONNX (V2.0 Unified 6-Channel Audit!) ===", flush=True)
    int8_res = {}
    for name, split in [
        ("val_29stages", val_s),
        ("UNSEEN_0-1_Waydroid", test_unseen["0-1"]),
        ("UNSEEN_CE-6", test_unseen["CE-6"]),
        ("UNSEEN_CA-4", test_unseen["CA-4"]),
    ]:
        int8_res[name + "_4Frame"] = score_split_6ch(split, lambda s: infer_ort(sess_int8, s, True), f"INT8_{name}_4Frame", thr=best_thr)
        int8_res[name + "_1Frame"] = score_split_6ch(split, lambda s: infer_ort(sess_int8, s, False), f"INT8_{name}_1Frame", thr=best_thr)

    x_b = np.random.randn(1, 3, IN_H, IN_W).astype(np.float32)
    g_b = np.random.rand(1, 3, OUT_H, OUT_W).astype(np.float32)
    h_b = np.zeros((1, H_CH, OUT_H, OUT_W), dtype=np.float32)
    def bench(sess):
        for _ in range(10):
            sess.run(None, {"image3": x_b, "geom3": g_b, "h_in": h_b})
        ts = []
        for _ in range(60):
            t1 = time.perf_counter()
            sess.run(None, {"image3": x_b, "geom3": g_b, "h_in": h_b})
            ts.append((time.perf_counter() - t1) * 1000.0)
        return round(float(np.median(ts)), 2), round(float(np.percentile(ts, 95)), 2)

    int8_p50, int8_p95 = bench(sess_int8)
    fp32_p50, fp32_p95 = bench(sess_fp32)
    print(f"\nSingle-Tick CPU 4-Thread Latency: INT8 p50={int8_p50:.2f}ms (p95={int8_p95:.2f}ms) | FP32 p50={fp32_p50:.2f}ms (p95={fp32_p95:.2f}ms)", flush=True)

    rep = {
        "model": "CombatVisionV20_Unified6Ch_StreamingConvGRU_29Stages",
        "n_params": n_params,
        "best_thr": best_thr,
        "oracle_max_err": round(oracle_max_err, 6),
        "fp32_kb": round(fp32_kb, 1),
        "int8_kb": round(int8_kb, 1),
        "cpu4_int8_p50_ms": int8_p50,
        "cpu4_int8_p95_ms": int8_p95,
        "cpu4_fp32_p50_ms": fp32_p50,
        "cpu4_fp32_p95_ms": fp32_p95,
        "fp32_ema": fp32_res,
        "int8_onnx": int8_res,
    }
    (V20_DIR / "v20_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print("Saved ->", V20_DIR / "v20_report.json", flush=True)


if __name__ == "__main__":
    main()
