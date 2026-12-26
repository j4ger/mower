"""面向真机域偏移的宽屏 Letterbox 与强数据增强（ADR-0003）。

核心设计目的：
1. 随机宽高比 Letterbox（4:3 ↔ 21:9 强打散）：彻底切断黑边位置/宽度与 `danger_*` 或特定页面的伪相关；
2. 模拟真机硬件与 Mower 壳特征：半分辨率模糊（610×1328）、单侧挖孔条、边缘呼吸边框与底部把手、色温亮度抖动；
3. 模拟主页泛化：中心区域随机遮挡（对应不同看板娘/皮肤/拖动缩放）。
"""

from __future__ import annotations

import random

import cv2
import numpy as np

TARGET_W = 384
TARGET_H = 224


def letterbox_rgb(
    img_rgb: np.ndarray,
    target_w: int = TARGET_W,
    target_h: int = TARGET_H,
    pad_color: tuple[int, int, int] = (0, 0, 0),
    jitter_ratio: bool = False,
) -> np.ndarray:
    """等比缩放并居中填充至 target_w×target_h；训练期开启 jitter_ratio 强打散宽高比黑边。"""
    h, w = img_rgb.shape[:2]
    if jitter_ratio:
        # 在 4:3 (1.33) 与 21:9 (2.33) 间随机模拟额外横向/纵向留边，消除比例捷径
        if random.random() < 0.55:
            scale_x = random.uniform(0.76, 1.0)
            scale_y = random.uniform(0.76, 1.0)
            eff_w = max(32, int(round(target_w * scale_x)))
            eff_h = max(32, int(round(target_h * scale_y)))
        else:
            eff_w, eff_h = target_w, target_h
    else:
        eff_w, eff_h = target_w, target_h

    scale = min(eff_w / float(w), eff_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=interp)

    canvas = np.full((target_h, target_w, 3), pad_color, dtype=np.uint8)
    if jitter_ratio:
        # 居中附近轻微随机平移，防止模型死记固定黑边起止像素列
        max_dx = target_w - nw
        max_dy = target_h - nh
        ox = int(round(max_dx * random.uniform(0.35, 0.65))) if max_dx > 0 else 0
        oy = int(round(max_dy * random.uniform(0.35, 0.65))) if max_dy > 0 else 0
    else:
        ox = (target_w - nw) // 2
        oy = (target_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def simulate_real_phone_aug(img_rgb: np.ndarray, is_home: bool = False) -> np.ndarray:
    """在 Letterbox 之前对真实游戏画面施加贴近真机（HyperOS + 610×1328 + 悬浮层）的域偏移增强。

    为什么必须在 Letterbox 之前执行：
    若先加黑边再画挖孔条/呼吸边框/底部把手，它们会落到 Letterbox 黑边填充区而非真实画面边缘，
    导致 4x3 挖孔变成 no-op、21x9 把手悬空在游戏外，且 0.5× 糊化会污染黑边边界。
    """
    # 先把大图缩放到接近模型尺度（长边 <= 448）再做像素级增强，速度更快且贴近端侧观感
    h0, w0 = img_rgb.shape[:2]
    if max(h0, w0) > 448:
        sc = 448.0 / float(max(h0, w0))
        out = cv2.resize(
            img_rgb,
            (max(32, int(round(w0 * sc))), max(32, int(round(h0 * sc)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        out = img_rgb.copy()
    h, w = out.shape[:2]

    # 1. 半分辨率下采样再上采样（模拟真机 1220×2656 -> 610×1328 捕获清晰度）
    if random.random() < 0.45:
        factor = random.uniform(0.45, 0.72)
        small = cv2.resize(
            out,
            (max(16, int(w * factor)), max(16, int(h * factor))),
            interpolation=cv2.INTER_AREA,
        )
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # 2. 色温 / 护眼模式 / 亮度与伽马抖动
    if random.random() < 0.65:
        arr = out.astype(np.float32) / 255.0
        gamma = random.uniform(0.85, 1.18)
        arr = np.power(np.clip(arr, 1e-6, 1.0), gamma)
        gain = np.array(
            [
                random.uniform(0.92, 1.08),
                random.uniform(0.94, 1.05),
                random.uniform(0.86, 1.06),
            ],
            dtype=np.float32,
        )
        arr = np.clip(arr * gain + random.uniform(-0.04, 0.04), 0.0, 1.0)
        out = (arr * 255.0).astype(np.uint8)

    # 3. 单侧挖孔黑条（紧贴真实游戏画面左右边，不再画进黑边）
    if random.random() < 0.30:
        bar_w = max(3, int(w * random.uniform(0.018, 0.048)))
        if random.random() < 0.5:
            out[:, :bar_w] = 0
        else:
            out[:, w - bar_w :] = 0

    # 4. 模拟 Mower 自身无障碍悬浮呼吸边框与底部 48×24dp 把手（紧贴真实游戏画面边缘）
    if random.random() < 0.35:
        border_px = random.randint(1, 3)
        color = random.choice([(0, 210, 140), (255, 180, 40), (80, 170, 255)])
        out[:border_px, :] = color
        out[h - border_px :, :] = color
        out[:, :border_px] = color
        out[:, w - border_px :] = color
        if random.random() < 0.6:
            hw = max(10, int(w * 0.065))
            hh = max(4, int(h * 0.028))
            hx = (w - hw) // 2
            out[h - hh :, hx : hx + hw] = (30, 34, 42)

    # 5. 低频单色均值块遮挡：主页可做较大立绘区遮挡（模拟换看板娘/拖动），非主页仅小块轻度遮挡免盖死弹窗
    if random.random() < (0.45 if is_home else 0.22):
        ew = int(w * (random.uniform(0.12, 0.24) if is_home else random.uniform(0.06, 0.12)))
        eh = int(h * (random.uniform(0.16, 0.34) if is_home else random.uniform(0.08, 0.16)))
        ex = random.randint(int(w * 0.18), max(int(w * 0.18), int(w * 0.65) - ew))
        ey = random.randint(int(h * 0.18), max(int(h * 0.18), int(h * 0.78) - eh))
        # 用局部平均色微偏移填充，避免高对比纯白彩噪撕裂弹窗特征
        mean_col = out[ey : ey + eh, ex : ex + ew].mean(axis=(0, 1))
        jitter = np.random.uniform(-25.0, 25.0, size=(3,))
        fill_col = np.clip(mean_col + jitter, 0, 255).astype(np.uint8)
        out[ey : ey + eh, ex : ex + ew] = fill_col

    return out


def prepare_tensor_rgb(img_rgb: np.ndarray, train: bool, is_home: bool = False) -> np.ndarray:
    """输出 CHW float32 [0.0, 1.0]，均值方差归一化固化在模型内部。"""
    src = simulate_real_phone_aug(img_rgb, is_home=is_home) if train else img_rgb
    lb = letterbox_rgb(
        src,
        target_w=TARGET_W,
        target_h=TARGET_H,
        pad_color=(random.randint(0, 24),) * 3 if train and random.random() < 0.35 else (0, 0, 0),
        jitter_ratio=train,
    )
    chw = np.transpose(lb.astype(np.float32) / 255.0, (2, 0, 1))
    return np.ascontiguousarray(chw)
