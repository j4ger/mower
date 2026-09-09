#!/usr/bin/env python3
"""锚区候选量化评估：用真实帧对测各候选锚区的 pHash 稳定性。

原则（plan §5.2）：锚区必须在**同屏不同时刻**的帧间保持稳定。
汉明距离越小越稳；>6/64 的候选不可用作锚区。

用法: python training/pick_anchors.py <帧1> <帧2> [帧3 ...]
"""
import itertools
import sys

import cv2
import numpy as np

# 候选锚区（横屏 2656×1220，像素坐标）
CANDIDATES = {
    "top_left_icons": (20, 15, 400, 100),      # 设置/公告/邮件
    "top_right_cap": (2380, 20, 2656, 110),    # 右上封顶条
    "mid_left_level": (30, 500, 320, 620),     # 等级/ID 区
    "bottom_mid_op": (620, 1075, 900, 1175),   # 底部干员图标
    "bottom_left_squad": (200, 1075, 420, 1175),
    "banner": (0, 1040, 600, 1140),
}


def phash(img: np.ndarray, size: int = 32, hf: int = 8) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(g)[:hf, :hf].copy()
    low[0, 0] = 0
    return (low > np.median(low)).flatten()


def ham(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def main():
    frames = [cv2.imread(p) for p in sys.argv[1:]]
    frames = [f for f in frames if f is not None]
    if len(frames) < 2:
        print("需要至少 2 张同屏帧")
        return
    print(f"用 {len(frames)} 帧两两对比，汉明距离（阈值 ≤6 可用）：\n")
    print(f"{'候选锚区':22s} {'最大距离':>8s} {'平均':>6s}  判定")
    for name, (x0, y0, x1, y1) in CANDIDATES.items():
        dists = [
            ham(phash(a[y0:y1, x0:x1]), phash(b[y0:y1, x0:x1]))
            for a, b in itertools.combinations(frames, 2)
        ]
        mx, avg = max(dists), sum(dists) / len(dists)
        verdict = "✅ 可用" if mx <= 6 else "❌ 不可用"
        print(f"{name:22s} {mx:8d} {avg:6.1f}  {verdict}")


if __name__ == "__main__":
    main()
