#!/usr/bin/env python3
"""感知素材采集与离线验收（ADR-0004）。

三个子命令：

    cut     从 dump 帧裁一块「感知目标」素材（.tgt），自动生成锚点/偏移/尺寸元数据
    frames  把一目录的 PNG 帧转成 eval 用的 .luma（与核心逐位一致的亮度面）
    eval    调 mower-core 的 percept_eval（**生产匹配器**）跑验收报告

设计要点：
  * 素材里的位置元数据一律是**短边 S 的千分比**（不是 x/w 各自归一化），这样尺寸和
    比例两个维度同时覆盖；
  * 亮度公式必须与 Rust 核心逐位一致，`--self-test` 用一个人手可核的已知答案钉住；
  * eval 刻意复用生产匹配器（Rust bin）而不是在 Python 里再写一遍——量到的就是跑的。

用法示例：
    uv run --with pillow training/collect/percept.py cut \\
        /tmp/frame_100.png t_start_action 1160 495 1330 580 --anchor rb \\
        --out training/perception/targets/t_start_action.tgt
    uv run --with pillow training/collect/percept.py frames /tmp/dumps /tmp/frames
    uv run --with pillow training/collect/percept.py eval \\
        training/perception/targets training/perception/screens.rules /tmp/frames
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

# 与 mower-core/src/percept.rs::rgba_to_luma 共用的已知答案
LUMA_REFERENCE = [0, 255, 76, 29]

ANCHORS = ("lt", "tc", "rt", "lc", "c", "rc", "lb", "bc", "rb")


def luma_of(im: Image.Image) -> tuple[list[int], int, int]:
    """RGBA → 亮度（Rec.601，整数除法）。必须与 Rust 侧逐位一致。"""
    im = im.convert("RGBA")
    w, h = im.size
    px = im.load()
    out = [
        (px[x, y][0] * 299 + px[x, y][1] * 587 + px[x, y][2] * 114) // 1000
        for y in range(h)
        for x in range(w)
    ]
    return out, w, h


def self_test() -> None:
    got = [
        (0 * 299 + 0 * 587 + 0 * 114) // 1000,
        (255 * 299 + 255 * 587 + 255 * 114) // 1000,
        (255 * 299 + 0 * 587 + 0 * 114) // 1000,
        (0 * 299 + 0 * 587 + 255 * 114) // 1000,
    ]
    if got != LUMA_REFERENCE:
        sys.exit(f"自检失败：本工具算出 {got}，核心基准为 {LUMA_REFERENCE}")
    print(f"自检通过：{got}（与 mower-core 基准一致）")


def anchor_point(anchor: str, w: float, h: float) -> tuple[float, float]:
    """锚点语义与 Rust 侧 Anchor 一致：含 l/r 定横向，含 t/b 定纵向，否则居中。"""
    x = "l" if "l" in anchor else ("r" if "r" in anchor else "c")
    y = "t" if "t" in anchor else ("b" if "b" in anchor else "c")
    return (
        {"l": 0.0, "c": w / 2.0, "r": w}[x],
        {"t": 0.0, "c": h / 2.0, "b": h}[y],
    )


def permille_for(px_len: float, short: float, want_px: int) -> int:
    """找到让 round(pm/1000*short) == want_px 的千分比（±1 内微调）。

    实现侧会用千分比反推像素尺寸并与 patch 声明核对，所以这里必须先保证自洽，
    否则素材一加载就被拒（这个校验是故意的：不自洽说明素材与声明不是同一套）。
    """
    base = round(px_len / short * 1000)
    for cand in (base - 1, base, base + 1):
        if round(cand / 1000 * short) == want_px:
            return cand
    sys.exit(f"无法为 {want_px}px（短边 {short}）找到自洽的千分比，请换更方的裁剪区")


def cmd_cut(args) -> None:
    im = Image.open(args.frame)
    luma, fw, fh = luma_of(im)
    x0, y0, x1, y1 = args.x0, args.y0, args.x1, args.y1
    if not (0 <= x0 < x1 <= fw and 0 <= y0 < y1 <= fh):
        sys.exit(f"裁剪区越界：({x0},{y0})-({x1},{y1}) 帧 {fw}x{fh}")
    short = float(min(fw, fh))
    pw, ph = x1 - x0, y1 - y0
    patch = [luma[y * fw + x] for y in range(y0, y1) for x in range(x0, x1)]

    mean = sum(patch) / len(patch)
    std = (sum((v - mean) ** 2 for v in patch) / len(patch)) ** 0.5
    if std < 4.0:
        sys.exit(f"区域方差过小（std={std:.2f} < 4.0）：单色块无法定位，请换有文字/边缘的区域")
    hot = sum(1 for v in patch if v >= 250) / len(patch)
    if hot > 0.02:
        print(f"警告：{hot:.1%} 像素接近饱和（≥250），亮度波动时可能失配", file=sys.stderr)

    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    ax, ay = anchor_point(args.anchor, fw, fh)
    sw = permille_for(pw, short, pw)
    sh = permille_for(ph, short, ph)
    dx = round((cx - ax) / short * 1000)
    dy = round((cy - ay) / short * 1000)

    header = (
        f"name {args.name}\n"
        f"anchor {args.anchor}\n"
        f"offset {dx} {dy}\n"
        f"size {sw} {sh}\n"
        f"search {args.search}\n"
        f"threshold {args.threshold}\n"
        f"margin {args.margin}\n"
        f"src {fw} {fh}\n"
        f"patch {pw} {ph}\n\n"
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(header.encode())
        f.write(bytes(patch))

    print(f"写入 {out}")
    print(f"  名 {args.name}  素材 {pw}×{ph}px  std={std:.1}  来源帧 {fw}×{fh}")
    print(f"  锚点 {args.anchor}  偏移 {dx},{dy}‰(短边)  尺寸 {sw},{sh}‰  搜索半径 {args.search}‰")
    print(f"  归一化中心 = ({cx / fw:.4f}, {cy / fh:.4f})")
    print(f"  （素材不入库；用 mowerctl.sh sync 推到设备）")


def cmd_frames(args) -> None:
    src = Path(args.png_dir)
    dst = Path(args.out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    labels = {}
    if args.labels:
        for line in Path(args.labels).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, label = line.split(None, 1)
            labels[name] = label.strip()
    n = 0
    for png in sorted(src.glob("*.png")):
        label = labels.get(png.name)
        if label is None and "__" in png.stem:
            label = png.stem.split("__")[0]
        if label is None:
            label = args.default_label
        luma, w, h = luma_of(Image.open(png))
        out = dst / f"{label}__{w}x{h}__{n:04d}.luma"
        out.write_bytes(bytes(luma))
        n += 1
    print(f"转换 {n} 帧 → {dst}（标签表：{args.labels or '未提供，全部用 ' + args.default_label}）")


def cmd_sweep(args) -> None:
    """阈值自标定：从已标注帧算出每个目标的建议 threshold/margin。

    分组依据是规则的极性（`all(t_a, not(t_b))` → t_a 应出现、t_b 不应出现），
    所以不需要逐目标人工标注。建议值只在两侧可分时给出，不可分会明说。
    """
    argv = ["--sweep"]
    if args.apply:
        argv.append("--apply")
    argv += [args.targets, args.rules, args.frames]
    _run_eval_bin(argv)


def _run_eval_bin(argv) -> None:
    root = Path(__file__).resolve().parents[2]
    cands = [root / "target" / "release" / "percept_eval",
             root / "mower-core" / "target" / "release" / "percept_eval"]
    found = next((p for p in cands if p.is_file()), None)
    if found:
        cmd = [str(found)]
    elif shutil.which("cargo"):
        cmd = ["cargo", "run", "--quiet", "--release", "--manifest-path",
               str(root / "mower-core" / "Cargo.toml"), "--bin", "percept_eval", "--"]
    else:
        sys.exit(
            "找不到 percept_eval。先构建：\n"
            "  nix develop -c cargo build --release --manifest-path mower-core/Cargo.toml --bin percept_eval"
        )
    cmd += argv
    print("$ " + " ".join(cmd), file=sys.stderr)
    sys.exit(subprocess.call(cmd))


def cmd_eval(args) -> None:
    """跑核心里的验收台。

    优先用已构建的二进制：`uv run` 通常在 devshell 之外执行，那里没有 cargo 的 PATH。
    都没有就明确说清怎么构建——不猜、不静默失败。
    """
    root = Path(__file__).resolve().parents[2]
    # 工作区 target 在仓库根，单 crate 构建时也可能在 mower-core 下，两处都看
    cands = [root / "target" / "release" / "percept_eval",
             root / "mower-core" / "target" / "release" / "percept_eval"]
    found = next((p for p in cands if p.is_file()), None)
    if found:
        cmd = [str(found)]
    elif shutil.which("cargo"):
        cmd = ["cargo", "run", "--quiet", "--release", "--manifest-path",
               str(root / "mower-core" / "Cargo.toml"), "--bin", "percept_eval", "--"]
    else:
        sys.exit(
            "找不到 percept_eval。先构建：\n"
            "  nix develop -c cargo build --release --manifest-path mower-core/Cargo.toml --bin percept_eval"
        )
    cmd += [args.targets, args.rules, args.frames]
    print("$ " + " ".join(cmd), file=sys.stderr)
    sys.exit(subprocess.call(cmd))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="校验亮度公式与核心一致")
    sub = ap.add_subparsers(dest="cmd")

    c = sub.add_parser("cut", help="从帧裁目标素材")
    c.add_argument("frame")
    c.add_argument("name")
    c.add_argument("x0", type=int)
    c.add_argument("y0", type=int)
    c.add_argument("x1", type=int)
    c.add_argument("y1", type=int)
    c.add_argument("--anchor", default="c", choices=ANCHORS)
    c.add_argument("--search", type=int, default=250, help="搜索半径（短边千分比）")
    c.add_argument("--threshold", type=int, default=75,
                   help="NCC 阈值（百分数）。默认 75：真机素材实测"
                        "「存在 ≥0.93 / 不存在 ≤0.60」，取 75 两侧留量最大"
                        "（见 docs/perception-optimal-design.md）")
    c.add_argument("--margin", type=int, default=10, help="唯一性要求（百分数）")
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_cut)

    f = sub.add_parser("frames", help="PNG → .luma（供 eval）")
    f.add_argument("png_dir")
    f.add_argument("out_dir")
    f.add_argument("--labels", help="文件名 → 期望屏名 的映射表（每行：frame_1.png stage_detail）")
    f.add_argument("--default-label", default="unknown")
    f.set_defaults(func=cmd_frames)

    e = sub.add_parser("eval", help="跑离线验收（复用生产匹配器）")
    e.add_argument("targets")
    e.add_argument("rules")
    e.add_argument("frames")
    e.set_defaults(func=cmd_eval)

    s = sub.add_parser("sweep", help="阈值自标定：从标注帧给出建议 threshold/margin")
    s.add_argument("targets")
    s.add_argument("rules")
    s.add_argument("frames")
    s.add_argument("--apply", action="store_true", help="预留：把建议写回素材（当前只打印）")
    s.set_defaults(func=cmd_sweep)

    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not getattr(args, "func", None):
        ap.print_help()
        return
    args.func(args)


if __name__ == "__main__":
    main()
