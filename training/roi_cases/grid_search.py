#!/usr/bin/env python3
"""Phase 1：ROI 预处理配方网格搜索（plan §6.2 路线）。

真值框来自 det 实测坐标（probe_boxes.py），非猜测。
对每组预处理配方跑 rec-only，报告命中率——目标是救回游戏美术字体数字。

用法: python training/roi_cases/grid_search.py [--pad 8]
"""
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np
from rapidocr import RapidOCR

RAW = Path("training/data/raw")

# (帧, 精确框(x0,y0,x1,y1) 来自 det 实测, 真值来自 rec 复核)
CASES = [
    ("tour_back_home7_015317.png", (1653, 214, 1755, 301), "14"),
    ("tour_back_home7_015317.png", (1669, 397, 1733, 437), "210"),
    ("tour_back_home2_014633.png", (1646, 206, 1765, 315), "13"),
    ("tour_back_home3_015005.png", (1644, 210, 1764, 313), "14"),
    ("tour_recruit_slots_015132.png", (360, 503, 589, 561), "06:47:44"),
    ("tour_recruit_slots_015132.png", (1428, 503, 1655, 561), "06:47:37"),
    ("tour_base_manufacturing_014750.png", (246, 1105, 452, 1146), "148:37:48"),
    ("tour_base_overview_014707.png", (1834, 36, 1963, 86), "9/235"),
    ("tour_base_overview_014707.png", (2158, 34, 2328, 88), "810/810"),
]


def crop_with_pad(img, box, pad):
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    return img[y0:y1, x0:x1]


def preprocess(crop, scale, interp, invert, contrast, binarize):
    img = crop
    if scale != 1:
        interp_flag = cv2.INTER_CUBIC if interp == "cubic" else cv2.INTER_LANCZOS4
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp_flag)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if invert:
        gray = 255 - gray
    if contrast == "clahe":
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    elif contrast == "stretch":
        lo, hi = np.percentile(gray, (2, 98))
        if hi > lo:
            gray = np.clip((gray - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    if binarize == "otsu":
        _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif binarize == "adaptive":
        gray = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
        )
    # rec 期望 3 通道
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def rec_text(ocr, img):
    res = ocr(img, use_det=False, use_cls=False)
    if res is None or res.txts is None or len(res.txts) == 0:
        return ""
    return "".join(res.txts)


def main():
    pad = int(sys.argv[sys.argv.index("--pad") + 1]) if "--pad" in sys.argv else 8
    ocr = RapidOCR()
    imgs = {}
    for fname, box, _ in CASES:
        if fname not in imgs:
            imgs[fname] = cv2.imread(str(RAW / fname))

    results = []
    grid = itertools.product(
        [1, 2, 3, 4],           # scale
        ["cubic", "lanczos"],   # interp
        [False, True],          # invert
        [None, "clahe", "stretch"],  # contrast
        [None, "otsu", "adaptive"],  # binarize
    )
    for scale, interp, invert, contrast, binarize in grid:
        hit = 0
        for fname, box, expect in CASES:
            crop = crop_with_pad(imgs[fname], box, pad)
            img = preprocess(crop, scale, interp, invert, contrast, binarize)
            txt = rec_text(ocr, img)
            if expect.replace(" ", "") in txt.replace(" ", ""):
                hit += 1
        results.append((hit, scale, interp, invert, contrast, binarize))

    results.sort(key=lambda r: -r[0])
    print(f"用例 {len(CASES)} 个，pad={pad}，配方 {len(results)} 组\n")
    print("Top 12：")
    for hit, s, i, inv, c, b in results[:12]:
        print(f"  {hit}/{len(CASES)}  scale={s} interp={i:7s} invert={str(inv):5s} "
              f"contrast={str(c):7s} binarize={str(b)}")

    # 基线对照：无预处理
    base = [r for r in results if r[1:] == (1, "cubic", False, None, None)][0]
    print(f"\n无预处理基线：{base[0]}/{len(CASES)}")

    best = results[0]
    print(f"\n最佳配方：{best[0]}/{len(CASES)}  scale={best[1]} interp={best[2]} "
          f"invert={best[3]} contrast={best[4]} binarize={best[5]}")
    print("\n逐用例（最佳配方）：")
    for fname, box, expect in CASES:
        crop = crop_with_pad(imgs[fname], box, pad)
        img = preprocess(crop, best[1], best[2], best[3], best[4], best[5])
        txt = rec_text(ocr, img)
        mark = "OK " if expect.replace(" ", "") in txt.replace(" ", "") else "MISS"
        print(f"  {mark} {expect:10s} ← {txt!r}  ({fname})")


if __name__ == "__main__":
    main()
