#!/usr/bin/env python3
"""冒烟训练数据集：从真机采集帧构建 1 类迷你 YOLO 数据集。

标注为固定区域伪框（理智环大致位置），仅用于打通
「采集帧 → YOLO 数据集 → GPU 训练」管线，产出不代表模型质量。
"""
import random
import shutil
from pathlib import Path

RAW = Path("training/data/raw")
OUT = Path("training/smoke/dataset")
N_IMAGES = 16

# 横屏 (2656x1220) 中理智环的粗略归一化框，仅作管线占位
BOX = (0.60, 0.08, 0.30, 0.30)  # cx, cy, w, h


def main():
    random.seed(42)
    pngs = sorted(RAW.glob("*.png"))
    assert len(pngs) >= N_IMAGES, f"need {N_IMAGES} frames, found {len(pngs)}"
    picks = random.sample(pngs, N_IMAGES)

    for split, batch in (("train", picks[:12]), ("val", picks[12:])):
        img_dir = OUT / "images" / split
        lbl_dir = OUT / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for p in batch:
            shutil.copy(p, img_dir / p.name)
            cx, cy, w, h = BOX
            (lbl_dir / (p.stem + ".txt")).write_text(f"0 {cx} {cy} {w} {h}\n")

    yaml = OUT / "data.yaml"
    yaml.write_text(
        f"path: {OUT.resolve()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: sanity_roi\n"
    )
    print(f"dataset ready: {N_IMAGES} imgs (12 train / 4 val) → {yaml}")


if __name__ == "__main__":
    main()
