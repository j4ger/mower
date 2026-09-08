#!/usr/bin/env python3
# 已被 training/ocr_baseline_v3.py 取代（PP-OCRv6 对比），保留作 v4 历史基线。
"""OCR 基线评测 v2（plan §6.2 决策门前置）。

两类用例：
- 全帧 det+rec：期望文本按「令牌」校验（全部出现即命中，容忍合并/乱序）；
- ROI rec-only：按 plan §5.3 生产用法——裁剪已知区域放大后跳过 det 直接 rec。

真值均为今晚巡航中人工核验的画面。≥95% → 不触发微调。
"""
from rapidocr_onnxruntime import RapidOCR

RAW = "training/data/raw/"

FRAME_CASES = [
    ("tour_mission_014300.png", ["通关任意关卡8次", "累计歼灭任意300名敌兵", "12/210"]),
    ("tour_recruit_slots_015132.png", ["06:47:44", "06:47:37", "联络次数0"]),
    ("tour_base_overview_014707.png", ["9/235", "810/810", "16241239"]),
    ("tour_recruit_tags_015208.png", ["狙击干员", "医疗干员", "辅助干员", "费用回复", "防护"]),
    ("tour_operator_list_015301.png", ["风笛", "琴柳", "银灰", "陈", "赫拉格", "泥岩"]),
    ("tour_settings_account_015404.png", ["条款查看", "退出登录", "注销游戏账号"]),
    ("tour_terminal_013227.png", ["11"]),
]

# (文件, (x0,y0,x1,y1) 横屏像素, [期望令牌]) —— 生产用法：ROI 裁剪 + rec-only
ROI_CASES = [
    ("tour_back_home7_015317.png", (1600, 200, 2050, 430), ["15", "210"]),
    ("tour_recruit_slots_015132.png", (300, 380, 660, 580), ["06:47:44"]),
    ("tour_base_manufacturing_014750.png", (200, 970, 660, 1090), ["148:37:48"]),
]


def norm(s: str) -> str:
    return s.replace(" ", "")


def texts_of(result) -> list[str]:
    """兼容 det+rec（3 元组）与 rec-only（2 元组）返回形状。"""
    out = []
    for item in result or []:
        out.append(item[-2] if len(item) >= 2 else str(item))
    return out


def main():
    ocr = RapidOCR()
    tf = tt = 0
    misses = []

    for fname, expects in FRAME_CASES:
        result, _ = ocr(f"{RAW}{fname}")
        joined = norm("".join(texts_of(result)))
        for expect in expects:
            tf += 1
            if norm(expect) in joined:
                tt += 1
            else:
                misses.append((f"frame:{fname}", expect, texts_of(result)[:6]))

    for fname, (x0, y0, x1, y1), expects in ROI_CASES:
        import cv2
        img = cv2.imread(f"{RAW}{fname}")
        crop = img[y0:y1, x0:x1]
        crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        result, _ = ocr(crop, use_det=False, use_cls=False)
        joined = norm("".join(texts_of(result)))
        for expect in expects:
            tf += 1
            if norm(expect) in joined:
                tt += 1
            else:
                misses.append((f"roi:{fname}", expect, texts_of(result)[:4]))

    print(f"OCR 基线 v2：{tt}/{tf}（{tt/tf*100:.1f}%）")
    if misses:
        print("\n未命中：")
        for where, expect, near in misses:
            print(f"  {where} 期望[{expect}] 检出: {near}")


if __name__ == "__main__":
    main()
