#!/usr/bin/env python3
"""Phase 0 探针：用 det 反查数字文本的真实坐标，为 ROI 真值集定框。

用法: python training/roi_cases/probe_boxes.py <frame1> <frame2> ...
输出每个含数字的检测框（坐标 + 文本 + 置信度）。
"""
import re
import sys
from pathlib import Path

from rapidocr import RapidOCR

DIGIT = re.compile(r"\d")


def main():
    ocr = RapidOCR()
    for arg in sys.argv[1:]:
        p = Path(arg)
        res = ocr(str(p))
        print(f"\n=== {p.name} ===")
        if res.boxes is None or res.txts is None or len(res.txts) == 0:
            print("  (no text)")
            continue
        for box, txt, score in zip(res.boxes, res.txts, res.scores):
            if not DIGIT.search(txt):
                continue
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            x0, y0, x1, y1 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
            print(f"  [{x0:4d},{y0:4d},{x1:4d},{y1:4d}] {score:.2f}  {txt!r}")


if __name__ == "__main__":
    main()
