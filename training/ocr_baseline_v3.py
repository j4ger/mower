#!/usr/bin/env python3
"""OCR 基线评测 v3：PP-OCRv6（rapidocr 3.9+）对比 v4 旧基线。

同一真值集（11 帧人工核验 + ROI rec-only），两套引擎都跑：
- v4 基线：82.1%（23/28），历史结果见 git
- v6：rapidocr 3.9 集成的 PP-OCRv6 模型

用法: python ocr_baseline_v3.py [--engine {v6,v4}]
"""
import sys
from pathlib import Path

RAW = Path("training/data/raw")

FRAME_CASES = [
    ("tour_mission_014300.png", ["通关任意关卡8次", "累计歼灭任意300名敌兵", "12/210"]),
    ("tour_recruit_slots_015132.png", ["06:47:44", "06:47:37", "联络次数0"]),
    ("tour_base_overview_014707.png", ["9/235", "810/810", "16241239"]),
    ("tour_recruit_tags_015208.png", ["狙击干员", "医疗干员", "辅助干员", "费用回复", "防护"]),
    ("tour_operator_list_015301.png", ["风笛", "琴柳", "银灰", "陈", "赫拉格", "泥岩"]),
    ("tour_settings_account_015404.png", ["条款查看", "退出登录", "注销游戏账号"]),
    ("tour_terminal_013227.png", ["11"]),
]

ROI_CASES = [
    ("tour_back_home7_015317.png", (1600, 200, 2050, 430), ["15", "210"]),
    ("tour_recruit_slots_015132.png", (300, 380, 660, 580), ["06:47:44"]),
    ("tour_base_manufacturing_014750.png", (200, 970, 660, 1090), ["148:37:48"]),
]


def norm(s: str) -> str:
    return s.replace(" ", "")


def make_engine(name: str):
    if name == "v6":
        from rapidocr import RapidOCR  # 3.9+，默认 PP-OCRv6
        return RapidOCR(), True
    from rapidocr_onnxruntime import RapidOCR  # 1.4.4 legacy，PP-OCRv4
    return RapidOCR(), False


def run(name: str):
    ocr, is_v3 = make_engine(name)

    def infer(img):
        res = ocr(img)
        # v3.x 返回 RapidOCROutput（.txts），legacy 返回 (list, elapsed)
        if is_v3:
            return list(res.txts or [])
        return [t for _, t, _ in (res[0] or [])]

    import cv2
    tf = tt = 0
    misses = []
    for fname, expects in FRAME_CASES:
        texts = infer(str(RAW / fname))
        joined = norm("".join(texts))
        for expect in expects:
            tf += 1
            if norm(expect) in joined:
                tt += 1
            else:
                misses.append((f"frame:{fname}", expect, texts[:6]))

    for fname, (x0, y0, x1, y1), expects in ROI_CASES:
        img = cv2.imread(str(RAW / fname))
        crop = img[y0:y1, x0:x1]
        crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        if is_v3:
            res = ocr(crop, use_det=False, use_cls=False)
            texts = list(res.txts or []) if res is not None and res.txts else []
        else:
            res, _ = ocr(crop, use_det=False, use_cls=False)
            texts = [t for _, t, _ in (res or [])]
        joined = norm("".join(texts))
        for expect in expects:
            tf += 1
            if norm(expect) in joined:
                tt += 1
            else:
                misses.append((f"roi:{fname}", expect, texts[:4]))

    print(f"[{name}] OCR 基线：{tt}/{tf}（{tt/tf*100:.1f}%）")
    for where, expect, near in misses:
        print(f"  MISS {where} 期望[{expect}] 检出: {near}")
    return tt, tf


if __name__ == "__main__":
    engine = sys.argv[sys.argv.index("--engine") + 1] if "--engine" in sys.argv else "v6"
    run(engine)
