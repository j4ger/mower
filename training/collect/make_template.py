#!/usr/bin/env python3
"""从转储帧裁剪定位模板（.tpl），供 Rust 侧 tap_tpl 现场解算使用（ADR-0003）。

用法：
    uv run --with pillow training/collect/make_template.py \
        <frame.png> <x0> <y0> <x1> <y1> <name> <out.tpl>

流程：dump 帧 → 本工具裁一块「结构性足够 + 不落在动画区」的区域 → 输出 .tpl。
.tpl 格式（mower-core/src/locate.rs::TemplatePack::parse）：
    首行 `name w h rx ry rw rh`，其余为 w*h 原始亮度字节（行主序）。

选材要点（都是真机踩过的坑）：
  * 亮度公式必须与 Rust 一致：(R*299 + G*587 + B*114)/1000，整数除法。
  * 避开动画区：拿两帧做逐像素差值，只选差异小的区域——本次 EP01 卡片左侧
    就被人影扫过（差值 >90），右缘有高光扫过；实际可用的只有中间一块。
  * 避开过曝区：接近 255 的像素在亮度波动下会饱和，破坏偏移补偿的稳定性。
  * 模板是**按当前帧分辨率**裁的，像素级 1:1 比对，换采集分辨率需重裁。
"""
import argparse
import sys

from PIL import Image


def rgba_luma(path):
    im = Image.open(path).convert("RGBA")
    w, h = im.size
    px = im.load()
    return [((px[x, y][0] * 299 + px[x, y][1] * 587 + px[x, y][2] * 114) // 1000)
            for y in range(h) for x in range(w)], w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frame")
    ap.add_argument("x0", type=int)
    ap.add_argument("y0", type=int)
    ap.add_argument("x1", type=int)
    ap.add_argument("y1", type=int)
    ap.add_argument("name")
    ap.add_argument("out")
    args = ap.parse_args()

    luma, w, h = rgba_luma(args.frame)
    x0, y0 = max(0, args.x0), max(0, args.y0)
    x1, y1 = min(w, args.x1), min(h, args.y1)
    if x1 <= x0 or y1 <= y0:
        sys.exit(f"裁剪区域非法: ({x0},{y0})-({x1},{y1}) 帧 {w}x{h}")

    tw, th = x1 - x0, y1 - y0
    crop = [luma[y * w + x] for y in range(y0, y1) for x in range(x0, x1)]
    mean = sum(crop) / len(crop)
    std = (sum((v - mean) ** 2 for v in crop) / len(crop)) ** 0.5
    if std < 4.0:
        sys.exit(f"区域方差过小（std={std:.2f} < 4.0），无法定位；请换一块结构更丰富的区域")
    hot = sum(1 for v in crop if v >= 250) / len(crop)
    if hot > 0.02:
        print(f"警告：{hot:.1%} 像素接近饱和（≥250），亮度波动时可能失配", file=sys.stderr)

    header = (f"{args.name} {tw} {th} "
              f"{x0 / w:.6f} {y0 / h:.6f} {tw / w:.6f} {th / h:.6f}\n")
    with open(args.out, "wb") as f:
        f.write(header.encode())
        f.write(bytes(crop))

    cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
    print(f"写入 {args.out}: {args.name} {tw}x{th} std={std:.1f}")
    print(f"tap_tpl 先验（归一化）: ({cx:.4f}, {cy:.4f})")
    print(f"tap_tpl 先验（基准 2656x1220 像素）: ({round(cx * 2656)}, {round(cy * 1220)})")


if __name__ == "__main__":
    main()
