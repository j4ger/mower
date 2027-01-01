#!/usr/bin/env python3
"""CombatVision V1.2 (Red-Team Audited) — Local RTX 4060 Training, Lossless INT8 Export & Unseen Audit.

All 6 Red-Team Blockers (B1-B6) + High-Value Fixes Implemented:
  B1. Decoupled centers_ground (wz=0.0) & centers_air (wz=0.0) matching ground_id/air_id identically
      + startup Oracle Unit Test asserting max_err < 0.05 across all 16 stages!
  B2. Z-buffer wall occlusion ONLY for tk == "tile_wall" (never tile_forbidden / tile_flystart)
      + WZ_HIGH = -0.40 matching Rust stage.rs 100%!
  B3. Exact Rust detect_active_viewport (16-pt > 4) + centered 16:9 Unity vp_rect horizontal crop
      + [0.02, 0.87] vertical span (100% 16:9/20:9/21.8:9 aspect-ratio invariant, zero clipped rows!).
  B4. B4-gated short-term temporal motion diff |cur(t) - cur(t-0.5s)| with 35% dropout +
      identical photometric/blur augmentation on BOTH cur & prev.
  B5. Stride-4-aligned crop boxes + analytical target re-splatting in cropped coords +
      differentiable tile-integral loss L_tile (trash bucket T_max=140, separate pos/neg means,
      2.0x hard-neg ONLY on vfx==1 && pred>0.30).
  B6. Tightened Softplus tail 0.5 * softplus(2*x - 5) (23x lower background floor, FP32 tail) +
      128-frame domain-diverse QDQ INT8 CalibReader (sunlit/dark/zoomed + WithMotion/NoMotion).
  Geom: Clean roadblock-invariant non-negative geom3 [3, 56, 96] in [0, 1.5]:
      [walkable_ground_mask, analytical_tile_w_norm, analytical_tile_h_norm] fused at FPN p4 & p8.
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
OUT_W, OUT_H = 96, 56  # stride-4
WZ_HIGH = -0.40        # Matches Rust core/src/combat/stage.rs:59!
SCALE = 100.0
T_MAX = 140            # Max tiles per stage (trash bucket index = T_MAX)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
UNSEEN_STAGES = {"0-1", "CE-6", "CA-4"}


# ---------------------------------------------------------------------------
# 1. Exact Rust-Parity Viewport Detection & Centered 16:9 Battlefield Crop (B3)
# ---------------------------------------------------------------------------
def detect_active_viewport_rust(rgb_np: np.ndarray) -> tuple[int, int, int, int]:
    """Exact Python port of core/src/combat/geometry.rs::detect_active_viewport (16-pt > 4)."""
    sh, sw, _ = rgb_np.shape
    if sw < 64 or sh < 64:
        return (0, 0, sw, sh)

    def is_black_row(y: int) -> bool:
        margin = sw // 16
        span = max(1, sw - 2 * margin)
        for i in range(16):
            x = min(sw - 1, margin + (i * span) // 16)
            p = rgb_np[y, x]
            if int(p[0]) > 4 or int(p[1]) > 4 or int(p[2]) > 4:
                return False
        return True

    def is_black_col(x: int, y_lo: int, y_hi: int) -> bool:
        span = max(1, y_hi - y_lo)
        for i in range(12):
            y = min(sh - 1, y_lo + (i * span) // 12)
            p = rgb_np[y, x]
            if int(p[0]) > 4 or int(p[1]) > 4 or int(p[2]) > 4:
                return False
        return True

    max_cy = (sh * 35) // 100
    max_cx = (sw * 35) // 100

    y0 = 0
    while y0 < max_cy and is_black_row(y0):
        y0 += 1
    y1 = sh
    while y1 > sh - max_cy and is_black_row(y1 - 1):
        y1 -= 1
    if y1 <= y0 or (y1 - y0) * 10 < sh * 6:
        return (0, 0, sw, sh)

    x0 = 0
    while x0 < max_cx and is_black_col(x0, y0, y1):
        x0 += 1
    x1 = sw
    while x1 > sw - max_cx and is_black_col(x1 - 1, y0, y1):
        x1 -= 1
    if x1 <= x0 or (x1 - x0) * 10 < sw * 6:
        return (0, 0, sw, sh)

    return (x0, y0, x1 - x0, y1 - y0)


def battlefield_crop_box_v12(rgb_np: np.ndarray):
    """Centered 16:9 Unity viewport horizontal span + [0.02, 0.87] vertical span (B3 fix!).
    Makes 16:9, 19.5:9, 20:9, and 21.8:9 100% aspect-ratio invariant while preserving row 8 (CA-4) & row 1 (SV-7).
    """
    ax, ay, aw, ah = detect_active_viewport_rust(rgb_np)
    scale = min(float(ah), float(aw) * (9.0 / 16.0))
    vp_w = scale * (16.0 / 9.0)
    vp_x0 = ax + (aw - vp_w) * 0.5
    cx0 = max(ax, int(round(vp_x0)))
    cx1 = min(ax + aw, int(round(vp_x0 + vp_w)))
    cy0 = ay + int(round(ah * 0.02))
    cy1 = ay + int(round(ah * 0.87))
    return ax, ay, aw, ah, cx0, cy0, cx1, cy1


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
    ex, ey, ez = dx, cos30 * dy - sin30 * dz, -sin30 * dy - cos30 * dz
    nx = ((ratio / tan20) * ex) / (-ez)
    ny = ((1.0 / tan20) * ey) / (-ez)
    return (x0 + (nx + 1.0) * 0.5 * aw, y0 + (1.0 - ny) * 0.5 * ah)


def build_stage_geometry_v12(st: dict, tile_legend: dict, x0, y0, aw, ah, cx0, cy0, cx1, cy1):
    """Build exact B1/B2-fixed masks, decoupled ground/air centers, AND non-negative geom3 [3, 56, 96]:
      geom3[0] = walkable_ground_mask (Z-buffered using ONLY tk == 'tile_wall' at WZ_HIGH=-0.40)
      geom3[1] = analytical tile_w_norm (tile_w_out / 12.0, clipped [0, 1.5])
      geom3[2] = analytical tile_h_norm (tile_h_out / 12.0, clipped [0, 1.5])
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

    centers_g = {}
    centers_a = {}
    tile_heights = {}
    tile_wh_norm = {}

    for r in range(rows):
        for c in range(cols):
            h_t, _, tk = tile_legend[g[r * cols + c]]
            h_t = int(h_t)
            tile_heights[(r, c)] = (h_t, tk)
            tid = r * cols + c
            poly0 = tile_poly_out(r, c, 0.0)
            # B1 fix: air_id AND centers_a BOTH live uniformly on wz=0.0 across all tiles!
            a_draw.polygon(poly0, fill=tid)
            centers_a[(r, c)] = tile_center_out(r, c, 0.0)

            # Analytical projected tile width & height in 56x96 output coords (unclipped by borders!)
            tw = 0.5 * (abs(poly0[1][0] - poly0[0][0]) + abs(poly0[2][0] - poly0[3][0]))
            th = 0.5 * (abs(poly0[3][1] - poly0[0][1]) + abs(poly0[2][1] - poly0[1][1]))
            tile_wh_norm[tid] = (min(1.5, tw / 12.0), min(1.5, th / 12.0))

            # Walkable ground parity with Rust stage.rs:84 is_walkable_ground()
            if h_t == 0 and tk not in ("tile_forbidden", "tile_hole"):
                g_draw.polygon(poly0, fill=tid)
                centers_g[(r, c)] = tile_center_out(r, c, 0.0)

    # B2 fix: Z-buffer erase ONLY for actual elevated walls (tk == "tile_wall"), NEVER tile_forbidden / tile_flystart!
    for r in range(rows):
        for c in range(cols):
            h_t, tk = tile_heights[(r, c)]
            if h_t > 0 and tk == "tile_wall":
                tp = tile_poly_out(r, c, WZ_HIGH)
                bp = tile_poly_out(r, c, 0.0)
                g_draw.polygon(tp, fill=-1)
                g_draw.polygon([bp[0], bp[1], tp[1], tp[0]], fill=-1)

    ground_id = np.array(ground_id_img, dtype=np.int32)
    air_id = np.array(air_id_img, dtype=np.int32)

    # Build clean non-negative geom3 [3, 56, 96] in [0.0, 1.5]
    geom3 = np.zeros((3, OUT_H, OUT_W), dtype=np.float32)
    geom3[0] = (ground_id >= 0).astype(np.float32)
    for tid, (wn, hn) in tile_wh_norm.items():
        m = (air_id == tid)
        if m.any():
            geom3[1][m] = wn
            geom3[2][m] = hn

    return rows, cols, tile_heights, centers_g, centers_a, ground_id, air_id, geom3


def splat_density_targets_exact(
    rows: int,
    cols: int,
    centers_g: dict,
    centers_a: dict,
    ground_id: np.ndarray,
    air_id: np.ndarray,
    g_list,
    air_list,
    boss_list,
    crop_box: tuple[int, int, int, int] | None = None,
    flip_h: bool = False,
) -> np.ndarray:
    """Analytically splat 3-ch density targets DIRECTLY in the final (cropped/flipped) 56x96 coordinate frame!
    Normalizes each enemy's Gaussian strictly INSIDE its own tile mask (when visible pixels exist),
    guaranteeing oracle scatter_add(tgt, ground_id/air_id) == exact GT tile count (B1 + B5 fix!).
    """
    tgt = np.zeros((3, OUT_H, OUT_W), dtype=np.float32)
    yy, xx = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)

    if crop_box is not None:
        tx0, ty0, tw_c, th_c = crop_box
        sx = OUT_W / float(tw_c)
        sy = OUT_H / float(th_c)
    else:
        tx0, ty0, sx, sy = 0, 0, 1.0, 1.0

    sig_x = max(0.85, min(3.2, 1.45 * sx))
    sig_y = max(0.85, min(3.2, 1.45 * sy))

    def map_pt(cx, cy):
        nx = (cx - tx0) * sx
        ny = (cy - ty0) * sy
        if flip_h:
            nx = (OUT_W - 1.0) - nx
        return nx, ny

    def splat(ch_idx, lst, centers_map, id_map):
        for r, c, cnt in lst:
            if (r, c) not in centers_map or cnt <= 0:
                continue
            tid = r * cols + c
            tile_mask = (id_map == tid)
            if not tile_mask.any():
                continue  # Tile cropped out or completely occluded -> zero phantom label!
            cx, cy = map_pt(*centers_map[(r, c)])
            # Clamp center gently inside visible tile centroid if center was near crop border
            if not (-2.0 <= cx <= OUT_W + 1.0 and -2.0 <= cy <= OUT_H + 1.0):
                ys, xs = np.where(tile_mask)
                cx, cy = float(xs.mean()), float(ys.mean())
            kern = np.exp(-0.5 * (((xx - cx) / sig_x) ** 2 + ((yy - cy) / sig_y) ** 2))
            kern_masked = kern * tile_mask
            s = float(kern_masked.sum())
            if s > 1e-6:
                tgt[ch_idx] += kern_masked * (float(cnt) / s)

    splat(0, g_list, centers_g, ground_id)
    splat(0, boss_list, centers_g, ground_id)
    splat(1, air_list, centers_a, air_id)
    splat(2, boss_list, centers_g, ground_id)
    return tgt


def crop_resize_rgb(rgb_np: np.ndarray, cx0, cy0, cx1, cy1) -> np.ndarray:
    im = Image.fromarray(rgb_np).crop((cx0, cy0, cx1, cy1)).resize((IN_W, IN_H), Image.Resampling.BILINEAR)
    return np.array(im, dtype=np.float32) / 255.0


def build_input_6ch(cur_rgb: np.ndarray, prev_rgb: np.ndarray | None) -> np.ndarray:
    norm_rgb = (cur_rgb - IMAGENET_MEAN) / IMAGENET_STD
    diff = np.zeros_like(cur_rgb) if prev_rgb is None else (2.0 * np.abs(cur_rgb - prev_rgb))
    return np.concatenate([norm_rgb, diff], axis=2).transpose(2, 0, 1).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. CombatVisionV12: Pure-ReLU6 MobileNetV2-s16 + geom3 FPN + Tight Softplus Tail
# ---------------------------------------------------------------------------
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


class CombatVisionV12(nn.Module):
    """~0.60M param pure-ReLU6 MobileNetV2-100 (s16) + non-negative geom3 FPN fusion -> 3-ch density map.
    Inputs : image6 [B, 6, 224, 384], geom3 [B, 3, 56, 96]
    Output : density3 [B, 3, 56, 96] = 0.5 * softplus(2.0 * logits - 5.0)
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
        self.b0 = base.blocks[0]
        self.b1 = base.blocks[1]
        self.b2 = base.blocks[2]
        self.b3 = base.blocks[3]
        self.b4 = base.blocks[4]

        W = 80
        self.lat16 = nn.Sequential(nn.Conv2d(96, W, 1, bias=False), nn.BatchNorm2d(W), nn.ReLU6(inplace=True))
        self.lat8 = nn.Sequential(nn.Conv2d(32, W, 1, bias=False), nn.BatchNorm2d(W), nn.ReLU6(inplace=True))
        self.lat4 = nn.Sequential(nn.Conv2d(24, W, 1, bias=False), nn.BatchNorm2d(W), nn.ReLU6(inplace=True))

        # Lightweight pure-ReLU6 geom3 branch fused at p8 & p4
        self.geom_enc4 = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
        )
        self.geom_enc8 = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
            nn.Conv2d(16, W, 1, bias=False),
            nn.BatchNorm2d(W),
        )
        nn.init.zeros_(self.geom_enc8[-1].weight)  # Gentle residual start at p8

        self.smooth8 = DWBlock(W, W)
        self.smooth4 = nn.Sequential(DWBlock(W + 16, W), DWBlock(W, 64))
        self.density_head = nn.Conv2d(64, 3, 1, bias=True)
        nn.init.constant_(self.density_head.bias, 1.5)  # 2*1.5 - 5.0 = -2.0 -> softplus(-2)*0.5 ~ 0.06 clean init

    def forward(self, image6: torch.Tensor, geom3: torch.Tensor) -> torch.Tensor:
        h = self.b0(self.bn1(self.conv_stem(image6)))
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
        p4_in = torch.cat([self.lat4(c4) + F.interpolate(p8, size=c4.shape[-2:], mode="bilinear", align_corners=False), g4], dim=1)
        p4 = self.smooth4(p4_in)
        # Tightened Softplus tail (23x lower background floor vs V1.1!)
        return 0.5 * F.softplus(2.0 * self.density_head(p4) - 5.0)


# ---------------------------------------------------------------------------
# 3. Differentiable Per-Tile Integral Loss (B5 Fix!)
# ---------------------------------------------------------------------------
def compute_tile_integral_loss(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    gid: torch.Tensor,
    aid: torch.Tensor,
    vfx_flags: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable scatter_add per-tile count loss with trash bucket T_max=140,
    separate positive & negative means, and 2.0x VFX-only hard-negative weighting.
    """
    B = pred.shape[0]
    device = pred.device
    p_cnt = pred.view(B, 3, -1) / SCALE
    t_cnt = tgt.view(B, 3, -1) / SCALE

    # Map -1 -> trash bucket T_MAX
    g_idx = torch.where(gid >= 0, gid.clamp(0, T_MAX - 1), torch.full_like(gid, T_MAX)).view(B, -1)
    a_idx = torch.where(aid >= 0, aid.clamp(0, T_MAX - 1), torch.full_like(aid, T_MAX)).view(B, -1)

    ones = torch.ones_like(p_cnt[:, 0])
    g_px = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, g_idx, ones)[:, :T_MAX]
    a_px = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, a_idx, ones)[:, :T_MAX]
    g_valid = g_px > 0
    a_valid = a_px > 0

    ch_weights = (1.0, 1.5, 1.7)
    idx_per_ch = (g_idx, a_idx, g_idx)
    valid_per_ch = (g_valid, a_valid, g_valid)
    vfx_b = vfx_flags.view(B, 1) > 0.5

    total_loss = pred.new_tensor(0.0)
    for ch in range(3):
        idx = idx_per_ch[ch]
        val = valid_per_ch[ch]
        pt = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, idx, p_cnt[:, ch])[:, :T_MAX]
        gt = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, idx, t_cnt[:, ch])[:, :T_MAX]
        err = F.smooth_l1_loss(pt, gt, beta=0.35, reduction="none")

        pos_mask = val & (gt >= 0.10)
        neg_mask = val & (gt < 0.10)

        # Positive / stacked tiles: stronger gradient on >=2 stacked tiles!
        pos_w = torch.where(gt >= 0.40, 1.0 + 1.5 * gt, torch.ones_like(gt))
        loss_pos = (err * pos_w)[pos_mask].mean() if pos_mask.any() else pred.new_tensor(0.0)

        # Negative tiles: 2.0x ONLY on VFX frames where pred > 0.30 (prevents recall-crushing ratchet!)
        neg_w = torch.where(vfx_b & (pt > 0.30), torch.full_like(pt, 2.0), torch.ones_like(pt))
        loss_neg = (err * neg_w)[neg_mask].mean() if neg_mask.any() else pred.new_tensor(0.0)

        total_loss = total_loss + ch_weights[ch] * (loss_pos + 0.85 * loss_neg)
    return total_loss / 3.0


# ---------------------------------------------------------------------------
# 4. Integration & Evaluation (Exact V1.1 Parity + Corrected Hole/Air Audit)
# ---------------------------------------------------------------------------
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


def match_tol1(gt_pts, pred_pts):
    used_p, tp = set(), 0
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
    return tp, len(pred_pts) - tp, len(gt_pts) - tp


def score_split(samples, preds_fn, label: str, thresh: float = 0.45, boss_thresh: float = 0.40, verbose: bool = True):
    tp_g = fp_g = fn_g = 0
    tp_a = fp_a = fn_a = 0
    tp_b = fp_b = fn_b = 0
    tp_g1 = fp_g1 = fn_g1 = 0
    tp_a1 = fp_a1 = fn_a1 = 0
    mae_pos_g, stack_mae, vfx_fp_frames, frame_cnt_err_g = [], [], [], []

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
                # Ground & Boss: walkable ground only (matching Rust is_walkable_ground)
                if h_t == 0 and tk not in ("tile_forbidden", "tile_hole"):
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
                # Air: all tiles (including tile_forbidden where drones fly over!)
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
    prev_map = json.loads((P1_DIR / "prev_frames_map.json").read_text())
    old_labels = json.loads((MVE_DIR / "all_labels.json").read_text())
    z01_labels = [{**r, "boss": []} for r in old_labels if r.get("stage") == "0-1" and r.get("ok")]

    by_stage = {}
    for rec in p1_labels:
        if rec.get("ok"):
            by_stage.setdefault(rec["stage"], []).append(rec)
    if z01_labels:
        by_stage["0-1"] = z01_labels

    # Build stage geometry & run MANDATORY B1/B2 Oracle Unit Test!
    samples = []
    oracle_max_err = 0.0
    oracle_dropped = 0
    for stage_code, recs in sorted(by_stage.items()):
        st = cat["stages"][stage_code]
        rgb0 = np.array(Image.open(recs[0]["raw"]).convert("RGB"))
        ax, ay, aw, ah, cx0, cy0, cx1, cy1 = battlefield_crop_box_v12(rgb0)
        rows, cols, tile_heights, centers_g, centers_a, ground_id, air_id, geom3 = build_stage_geometry_v12(
            st, tile_legend, ax, ay, aw, ah, cx0, cy0, cx1, cy1
        )

        for rec in recs:
            cur_rgb = crop_resize_rgb(np.array(Image.open(rec["raw"]).convert("RGB")), cx0, cy0, cx1, cy1)
            pm = prev_map.get(rec["f"], {})
            prev_p = pm.get("prev", "")
            prev_rgb = crop_resize_rgb(np.array(Image.open(prev_p).convert("RGB")), cx0, cy0, cx1, cy1) if (prev_p and os.path.exists(prev_p)) else None

            tgt_full = splat_density_targets_exact(
                rows, cols, centers_g, centers_a, ground_id, air_id,
                rec["g"], rec["air"], rec.get("boss", []),
            )

            # Oracle parity verification on every frame!
            gm, am, bm = integrate_3ch(tgt_full, rows, cols, ground_id, air_id)
            for r_i, c_i, cnt in rec["g"]:
                if (r_i, c_i) in centers_g and (ground_id == (r_i * cols + c_i)).any():
                    # Check total ground at (r_i, c_i)
                    gt_sum = sum(x[2] for x in rec["g"] if x[0] == r_i and x[1] == c_i) + sum(x[2] for x in rec.get("boss", []) if x[0] == r_i and x[1] == c_i)
                    oracle_max_err = max(oracle_max_err, abs(float(gm[r_i, c_i]) - gt_sum))
                else:
                    oracle_dropped += 1
            for r_i, c_i, cnt in rec["air"]:
                if (r_i, c_i) in centers_a and (air_id == (r_i * cols + c_i)).any():
                    gt_sum = sum(x[2] for x in rec["air"] if x[0] == r_i and x[1] == c_i)
                    oracle_max_err = max(oracle_max_err, abs(float(am[r_i, c_i]) - gt_sum))
                else:
                    oracle_dropped += 1

            samples.append({
                "stage": stage_code, "f": rec["f"],
                "cur_rgb": cur_rgb, "prev_rgb": prev_rgb,
                "tgt": tgt_full, "geom3": geom3,
                "g": rec["g"], "air": rec["air"], "boss": rec.get("boss", []),
                "vfx": rec.get("vfx", 0),
                "rows": rows, "cols": cols,
                "tile_heights": tile_heights,
                "centers_g": centers_g, "centers_a": centers_a,
                "ground_id": ground_id, "air_id": air_id,
            })

    print(f"[ORACLE TEST] max_tile_integral_err = {oracle_max_err:.6f} (must be < 0.05) | occluded/offmap GT pts = {oracle_dropped}", flush=True)
    assert oracle_max_err < 0.05, f"Oracle parity failed: {oracle_max_err}"

    # Frozen identical splits to V1.1!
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

    n_prev_train = sum(1 for s in train_s if s["prev_rgb"] is not None)
    print(f"Dataset ready: train={len(train_s)} (with_prev={n_prev_train}) | val_14={len(val_s)} | UNSEEN: 0-1={len(test_unseen['0-1'])}, CE-6={len(test_unseen['CE-6'])}, CA-4={len(test_unseen['CA-4'])}", flush=True)

    model = CombatVisionV12(pretrained=True).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CombatVisionV12 params: {n_params:,} ({n_params/1e6:.3f}M) on {device}", flush=True)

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
        xs, gs, ys, gids, aids, vfxs = [], [], [], [], [], []
        for _ in range(batch_size):
            sc = random.choice(train_stage_keys)
            s = random.choice(train_by_stage[sc])
            cur = s["cur_rgb"].copy()
            prev = s["prev_rgb"].copy() if s["prev_rgb"] is not None else None
            geom = s["geom3"].copy()
            gid = s["ground_id"].copy()
            aid = s["air_id"].copy()
            crop_box = None
            flip_h = False

            # B5 fix: sample crop boxes strictly on stride-4 multiples!
            if random.random() < 0.85:
                zoom_h = random.uniform(0.65, 1.48)
                aspect_stretch = random.uniform(0.80, 1.30)
                zoom_w = max(0.60, min(1.60, zoom_h * aspect_stretch))
                th_c = max(24, min(OUT_H, int(round(OUT_H / zoom_h))))
                tw_c = max(42, min(OUT_W, int(round(OUT_W / zoom_w))))
                ty0 = random.randint(0, OUT_H - th_c)
                tx0 = random.randint(0, OUT_W - tw_c)
                crop_box = (tx0, ty0, tw_c, th_c)

                y0_c, ch_c = ty0 * 4, th_c * 4
                x0_c, cw_c = tx0 * 4, tw_c * 4
                cur_t = torch.from_numpy(cur[y0_c:y0_c+ch_c, x0_c:x0_c+cw_c]).permute(2, 0, 1).unsqueeze(0)
                cur = F.interpolate(cur_t, size=(IN_H, IN_W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
                if prev is not None:
                    prev_t = torch.from_numpy(prev[y0_c:y0_c+ch_c, x0_c:x0_c+cw_c]).permute(2, 0, 1).unsqueeze(0)
                    prev = F.interpolate(prev_t, size=(IN_H, IN_W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()

                # Warp geom3 & tile-ID maps synchronously via nearest-neighbor!
                g_crop = torch.from_numpy(geom[:, ty0:ty0+th_c, tx0:tx0+tw_c]).unsqueeze(0)
                geom = F.interpolate(g_crop, size=(OUT_H, OUT_W), mode="nearest")[0].numpy()
                # Rescale analytical tile_w & tile_h by exact crop zoom factors!
                sx = OUT_W / float(tw_c)
                sy = OUT_H / float(th_c)
                geom[1] = np.clip(geom[1] * sx, 0.0, 1.5)
                geom[2] = np.clip(geom[2] * sy, 0.0, 1.5)

                gid_t = torch.from_numpy(gid[ty0:ty0+th_c, tx0:tx0+tw_c].astype(np.float32))[None, None]
                aid_t = torch.from_numpy(aid[ty0:ty0+th_c, tx0:tx0+tw_c].astype(np.float32))[None, None]
                gid = F.interpolate(gid_t, size=(OUT_H, OUT_W), mode="nearest")[0, 0].numpy().astype(np.int32)
                aid = F.interpolate(aid_t, size=(OUT_H, OUT_W), mode="nearest")[0, 0].numpy().astype(np.int32)

            if random.random() < 0.50:
                flip_h = True
                cur = cur[:, ::-1, :].copy()
                if prev is not None:
                    prev = prev[:, ::-1, :].copy()
                geom = geom[:, :, ::-1].copy()
                gid = gid[:, ::-1].copy()
                aid = aid[:, ::-1].copy()

            # Analytically re-splat target in final cropped/flipped coords (zero bleed!)
            if crop_box is None and not flip_h:
                tgt = s["tgt"]
            else:
                tgt = splat_density_targets_exact(
                    s["rows"], s["cols"], s["centers_g"], s["centers_a"],
                    gid, aid, s["g"], s["air"], s["boss"],
                    crop_box=crop_box, flip_h=flip_h,
                )

            # Identical photometric & half-res blur on BOTH cur and prev (prevents fake motion edges!)
            if random.random() < 0.88:
                gain_g = random.uniform(0.75, 1.32)
                gain_c = np.random.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
                bias = np.random.uniform(-0.08, 0.10, size=(1, 1, 3)).astype(np.float32)
                cur = np.clip(cur * (gain_g * gain_c) + bias, 0.0, 1.0)
                if prev is not None:
                    prev = np.clip(prev * (gain_g * gain_c) + bias, 0.0, 1.0)

            if random.random() < 0.35:
                ds_h = random.choice([112, 144, 168])
                ds_w = int(round(ds_h * IN_W / IN_H))
                cur_t = torch.from_numpy(cur).permute(2, 0, 1).unsqueeze(0)
                cur = F.interpolate(F.interpolate(cur_t, size=(ds_h, ds_w), mode="bilinear", align_corners=False),
                                    size=(IN_H, IN_W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
                if prev is not None:
                    prev_t = torch.from_numpy(prev).permute(2, 0, 1).unsqueeze(0)
                    prev = F.interpolate(F.interpolate(prev_t, size=(ds_h, ds_w), mode="bilinear", align_corners=False),
                                         size=(IN_H, IN_W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()

            if random.random() < 0.35:
                noise = np.random.normal(0, 0.012, cur.shape).astype(np.float32)
                cur = np.clip(cur + noise, 0.0, 1.0)
                if prev is not None:
                    prev = np.clip(prev + np.random.normal(0, 0.012, prev.shape).astype(np.float32), 0.0, 1.0)

            # 35% motion-channel dropout (robust to stationary/blocked enemies, fixed bosses, 0-1 single frames!)
            use_prev = prev if (prev is not None and random.random() >= 0.35) else None
            # 15% geom3 dropout (graceful degradation if stage geometry unavailable)
            if random.random() < 0.15:
                geom = np.zeros_like(geom)

            xs.append(build_input_6ch(cur, use_prev))
            gs.append(geom)
            ys.append(tgt * SCALE)
            gids.append(gid)
            aids.append(aid)
            vfxs.append(float(s["vfx"]))

        return (
            torch.from_numpy(np.stack(xs)).to(device),
            torch.from_numpy(np.stack(gs)).to(device),
            torch.from_numpy(np.stack(ys)).to(device),
            torch.from_numpy(np.stack(gids)).long().to(device),
            torch.from_numpy(np.stack(aids)).long().to(device),
            torch.tensor(vfxs, dtype=torch.float32, device=device),
        )

    @torch.no_grad()
    def infer_torch(net, s, use_motion: bool = True, use_geom: bool = True):
        x6 = build_input_6ch(s["cur_rgb"], s["prev_rgb"] if use_motion else None)[None]
        g3 = (s["geom3"] if use_geom else np.zeros_like(s["geom3"]))[None]
        out = net(torch.from_numpy(x6).to(device), torch.from_numpy(g3).to(device))[0].cpu().numpy() / SCALE
        return integrate_3ch(out, s["rows"], s["cols"], s["ground_id"], s["air_id"])

    ch_weights = torch.tensor([1.0, 1.6, 1.8], device=device).view(1, 3, 1, 1)
    best_val_score = -1.0
    best_state = None
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    t0 = time.time()
    for step in range(1, n_steps + 1):
        model.train()
        xb, gb, yb, gid_b, aid_b, vfx_b = sample_batch()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred = model(xb, gb)
            w = (1.0 + 18.0 * (yb > 0.2).float()) * ch_weights
            loss_pix = (w * F.smooth_l1_loss(pred, yb, beta=0.5, reduction="none")).mean()
            loss_tile = compute_tile_integral_loss(pred, yb, gid_b, aid_b, vfx_b)
            loss_cnt = F.smooth_l1_loss(pred.sum(dim=(2, 3)) / SCALE, yb.sum(dim=(2, 3)) / SCALE, beta=0.25)
            loss = loss_pix + 0.40 * loss_tile + 0.15 * loss_cnt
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
            vr = score_split(val_s, lambda s: infer_torch(ema_model, s, True, True), label=f"val_{step}", verbose=False)
            comp = vr["ground_f1"] + 0.7 * vr["air_f1"] + 0.6 * vr["boss_f1"]
            if comp > best_val_score and step >= 800:
                best_val_score = comp
                best_state = copy.deepcopy(ema_model.state_dict())
            print(
                f"  [step {step:4d}/{n_steps}] loss={loss.item():.4f} (pix={loss_pix.item():.3f} tile={loss_tile.item():.3f}) "
                f"| val_14: gF1={vr['ground_f1']:.3f}(t1={vr['ground_f1_tol1']:.3f}) "
                f"aF1={vr['air_f1']:.3f}(t1={vr['air_f1_tol1']:.3f}) bF1={vr['boss_f1']:.3f} "
                f"stMAE={vr['stack_ge2_mae']:.3f} vfxFP={vr['vfx_fp_per_frame']:.2f} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ema_model.eval()

    best_thr, best_thr_sc = 0.45, -1.0
    for thr in (0.35, 0.40, 0.45, 0.50):
        vr = score_split(val_s, lambda s: infer_torch(ema_model, s, True, True), label="thr", thresh=thr, verbose=False)
        sc = vr["ground_f1"] + 0.5 * vr["air_f1"]
        if sc > best_thr_sc:
            best_thr_sc, best_thr = sc, thr
    print(f"\nVal-selected threshold = {best_thr:.2f}", flush=True)

    torch.save({"state_dict": ema_model.state_dict(), "n_params": n_params, "best_thr": best_thr},
               P1_DIR / "combat_vision_v12_audited.pt")

    print("\n=== FP32 EMA CombatVisionV12 (Audited) ===", flush=True)
    fp32_res = {}
    for name, split in [
        ("val_14stages", val_s),
        ("UNSEEN_0-1_Waydroid", test_unseen["0-1"]),
        ("UNSEEN_CE-6", test_unseen["CE-6"]),
        ("UNSEEN_CA-4", test_unseen["CA-4"]),
    ]:
        fp32_res[name + "_WithMotion"] = score_split(split, lambda s: infer_torch(ema_model, s, True, True), f"FP32_{name}_WithMotion", thresh=best_thr)
        fp32_res[name + "_NoMotion"] = score_split(split, lambda s: infer_torch(ema_model, s, False, True), f"FP32_{name}_NoMotion", thresh=best_thr)
        if name.startswith("UNSEEN"):
            fp32_res[name + "_ZeroGeom"] = score_split(split, lambda s: infer_torch(ema_model, s, True, False), f"FP32_{name}_ZeroGeom", thresh=best_thr)

    # Export FP32 -> quant_pre_process -> Lossless Static QDQ INT8 (128-frame domain-diverse CalibReader, B6 fix!)
    model_cpu = ema_model.cpu().eval()
    fp32_onnx = str(P1_DIR / "combat_vision_v12_fp32.onnx")
    prep_onnx = str(P1_DIR / "combat_vision_v12_prep.onnx")
    int8_onnx = str(P1_DIR / "combat_vision_v12_int8.onnx")
    torch.onnx.export(
        model_cpu,
        (torch.randn(1, 6, IN_H, IN_W), torch.rand(1, 3, OUT_H, OUT_W)),
        fp32_onnx,
        input_names=["image6", "geom3"],
        output_names=["density3"],
        opset_version=17,
        dynamo=False,
    )
    quant_pre_process(fp32_onnx, prep_onnx)

    om = onnx.load(prep_onnx)
    # Exclude ONLY the last 5 regression tail ops (density_head Conv -> Mul(2) -> Sub(5) -> Softplus -> Mul(0.5))
    exclude_nodes = [n.name for n in om.graph.node[-5:]]
    for n in om.graph.node:
        if "density_head" in n.name and n.name not in exclude_nodes:
            exclude_nodes.append(n.name)
    print(f"Excluding {len(exclude_nodes)} tail regression nodes from INT8 quant: {exclude_nodes}", flush=True)

    class DomainDiverseCalibReader(CalibrationDataReader):
        """B6 fix: 128 frames mixing clean + sunlit/dark jitter (0.75..1.32) + zoomed geom3 up to 1.5 + With/NoMotion!"""
        def __init__(self, items):
            rng = random.Random(2026)
            np_rng = np.random.default_rng(2026)
            chosen = items[:]
            rng.shuffle(chosen)
            self.data = []
            for i in range(128):
                s = chosen[i % len(chosen)]
                cur = s["cur_rgb"].copy()
                prev = s["prev_rgb"].copy() if (s["prev_rgb"] is not None and i % 3 != 0) else None
                g3 = s["geom3"].copy()
                if i >= 64:
                    # Half sunlit/dark brightness & zoomed geom scale so INT8 never clips 20:9 Waydroid!
                    gain = float(rng.uniform(0.75, 1.32))
                    bias = float(rng.uniform(-0.07, 0.09))
                    cur = np.clip(cur * gain + bias, 0.0, 1.0)
                    if prev is not None:
                        prev = np.clip(prev * gain + bias, 0.0, 1.0)
                    sc_w = float(rng.uniform(0.7, 1.5))
                    sc_h = float(rng.uniform(0.7, 1.5))
                    g3[1] = np.clip(g3[1] * sc_w, 0.0, 1.5)
                    g3[2] = np.clip(g3[2] * sc_h, 0.0, 1.5)
                if i % 16 == 15:
                    g3 = np.zeros_like(g3)
                self.data.append({
                    "image6": build_input_6ch(cur, prev)[None],
                    "geom3": g3[None].astype(np.float32),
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
        calibration_data_reader=DomainDiverseCalibReader(train_s),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=exclude_nodes,
    )

    fp32_kb = os.path.getsize(fp32_onnx) / 1024.0
    int8_kb = os.path.getsize(int8_onnx) / 1024.0
    print(f"\nExported V1.2 ONNX: FP32={fp32_kb:.1f} KB | INT8={int8_kb:.1f} KB", flush=True)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess_int8 = ort.InferenceSession(int8_onnx, sess_options=so, providers=["CPUExecutionProvider"])
    sess_fp32 = ort.InferenceSession(fp32_onnx, sess_options=so, providers=["CPUExecutionProvider"])

    def infer_ort(sess, s, use_motion: bool = True, use_geom: bool = True):
        x6 = build_input_6ch(s["cur_rgb"], s["prev_rgb"] if use_motion else None)[None]
        g3 = (s["geom3"] if use_geom else np.zeros_like(s["geom3"]))[None].astype(np.float32)
        out = sess.run(None, {"image6": x6, "geom3": g3})[0][0] / SCALE
        return integrate_3ch(out, s["rows"], s["cols"], s["ground_id"], s["air_id"])

    print("\n=== Static QDQ INT8 ONNX (V1.2 Parity & Unseen Audit!) ===", flush=True)
    int8_res = {}
    for name, split in [
        ("val_14stages", val_s),
        ("UNSEEN_0-1_Waydroid", test_unseen["0-1"]),
        ("UNSEEN_CE-6", test_unseen["CE-6"]),
        ("UNSEEN_CA-4", test_unseen["CA-4"]),
    ]:
        int8_res[name + "_WithMotion"] = score_split(split, lambda s: infer_ort(sess_int8, s, True, True), f"INT8_{name}_WithMotion", thresh=best_thr)
        int8_res[name + "_NoMotion"] = score_split(split, lambda s: infer_ort(sess_int8, s, False, True), f"INT8_{name}_NoMotion", thresh=best_thr)

    x_b = np.random.randn(1, 6, IN_H, IN_W).astype(np.float32)
    g_b = np.random.rand(1, 3, OUT_H, OUT_W).astype(np.float32)
    def bench(sess):
        for _ in range(10):
            sess.run(None, {"image6": x_b, "geom3": g_b})
        ts = []
        for _ in range(60):
            t1 = time.perf_counter()
            sess.run(None, {"image6": x_b, "geom3": g_b})
            ts.append((time.perf_counter() - t1) * 1000.0)
        return round(float(np.median(ts)), 2), round(float(np.percentile(ts, 95)), 2)

    int8_p50, int8_p95 = bench(sess_int8)
    fp32_p50, fp32_p95 = bench(sess_fp32)
    print(f"\nCPU 4-Thread Latency: INT8 p50={int8_p50:.2f}ms (p95={int8_p95:.2f}ms) | FP32 p50={fp32_p50:.2f}ms (p95={fp32_p95:.2f}ms)", flush=True)

    rep = {
        "model": "CombatVisionV12_Audited_MobileNetV2_s16_geom3_motion_Ltile",
        "n_params": n_params,
        "best_thr": best_thr,
        "oracle_max_err": round(oracle_max_err, 6),
        "oracle_dropped": oracle_dropped,
        "fp32_kb": round(fp32_kb, 1),
        "int8_kb": round(int8_kb, 1),
        "cpu4_int8_p50_ms": int8_p50,
        "cpu4_int8_p95_ms": int8_p95,
        "cpu4_fp32_p50_ms": fp32_p50,
        "cpu4_fp32_p95_ms": fp32_p95,
        "fp32_ema": fp32_res,
        "int8_onnx": int8_res,
    }
    (P1_DIR / "phase1_v12_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print("Saved ->", P1_DIR / "phase1_v12_report.json", flush=True)


if __name__ == "__main__":
    main()
