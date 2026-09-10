#!/usr/bin/env python3
"""从转储帧生成指纹库条目（多变体），用于补齐/刷新 screen_db.txt。

用法：
    # 只打印条目行（先核对分数再落库）
    uv run --with pillow training/collect/fingerprint.py <frame.png> <screen>

    # 追加进指纹库（同屏多帧 = 多变体，匹配时任一变体命中即算命中）
    uv run --with pillow training/collect/fingerprint.py <frame.png> <screen> \
        --db app/src/main/assets/screen_db.txt --append

为什么需要多变体：锚区与采集条件（分辨率、是否有覆盖层、游戏内动画相位）强相关。
真机实测（2026-09-11）同一屏在不同采集模式下锚区哈希可差 8~33 位，单条目必然漏识；
补变体是既定设计（AnchorEntry::variants），不是权宜之计。

算法与 mower-core/src/perception.rs 逐行对应：整幅亮度面按锚区裁剪 → pHash64。
注意累加必须朴素（不要用 sum()）：Python 3.12 起 sum() 对浮点改用补偿求和，结果
与 Rust 的 `sum += ...` 不一致，会让 DCT 系数跨过中位数阈值、翻掉若干 bit。
`--self-test` 与 Rust 测试 `perception::tests::phash64_reference_fixture` 共用同一
基准值，任何一侧偏离都会被立刻抓住。
"""
import argparse
import math
import sys

from PIL import Image

# 与 mower-core/src/perception.rs::phash64_reference_fixture 共用的已知答案
REFERENCE_INPUT_W = 64
REFERENCE_HASH = 0x5AF0A570A771A571


def phash64(luma, w, h):
    S = 32
    small = [[0.0] * S for _ in range(S)]
    for y in range(S):
        sy0 = y * h // S
        sy1 = max((y + 1) * h // S, sy0 + 1)
        for x in range(S):
            sx0 = x * w // S
            sx1 = max((x + 1) * w // S, sx0 + 1)
            acc = 0
            for sy in range(sy0, sy1):
                base = sy * w
                acc += sum(luma[base + sx0:base + sx1])
            small[y][x] = acc / ((sx1 - sx0) * (sy1 - sy0))

    def lam(u):
        return math.sqrt(1.0 / S) if u == 0 else math.sqrt(2.0 / S)

    c = math.pi / (2.0 * S)
    tmp = [[0.0] * S for _ in range(S)]
    for row in range(S):
        for u in range(S):
            # 必须朴素从左到右累加：Python 3.12 起 sum() 对浮点改用 Neumaier 补偿
            # 求和，结果与 Rust 的 `sum += ...` 不一致，会让个别 DCT 系数跨过中位数
            # 阈值、翻掉几个 bit（实测同一帧差 6 位）。工具的价值就在于复刻 Rust。
            acc = 0.0
            for x in range(S):
                acc += small[row][x] * math.cos((2 * x + 1) * u * c)
            tmp[row][u] = acc * lam(u)
    freq = [[0.0] * S for _ in range(S)]
    for col in range(S):
        for u in range(S):
            acc = 0.0
            for y in range(S):
                acc += tmp[y][col] * math.cos((2 * y + 1) * u * c)
            freq[u][col] = acc * lam(u)

    block = [0.0] * 64
    for i in range(64):
        block[i] = freq[i // 8][i % 8]
    block[0] = 0.0  # DC 不含结构信息
    srt = sorted(block)
    median = (srt[31] + srt[32]) / 2.0
    h = 0
    for i, b in enumerate(block):
        if b > median:
            h |= 1 << i
    return h


def load_anchors(db_path):
    for line in open(db_path):
        line = line.strip()
        if line.startswith("# anchors="):
            out = []
            for part in line[len("# anchors="):].split(";"):
                if part.strip():
                    out.append(tuple(float(v) for v in part.split(",")))
            return out
    sys.exit(f"{db_path} 缺少 # anchors= 头")


def frame_luma(path):
    im = Image.open(path).convert("RGBA")
    w, h = im.size
    px = im.load()
    return [((px[x, y][0] * 299 + px[x, y][1] * 587 + px[x, y][2] * 114) // 1000)
            for y in range(h) for x in range(w)], w, h


def signature(luma, w, h, anchors):
    sig = []
    for (ax, ay, aw, ah) in anchors:
        x0 = min(int(ax * w), w - 1)
        y0 = min(int(ay * h), h - 1)
        x1 = max(min(math.ceil((ax + aw) * w), w), x0 + 1)
        y1 = max(min(math.ceil((ay + ah) * h), h), y0 + 1)
        crop = [luma[y * w + x] for y in range(y0, y1) for x in range(x0, x1)]
        sig.append(phash64(crop, x1 - x0, y1 - y0))
    return sig


def self_test():
    """与 Rust 基准测试共用已知答案：不一致说明本工具已偏离核心实现。"""
    n = REFERENCE_INPUT_W
    img = [((x * 7 + y * 13) % 256) for y in range(n) for x in range(n)]
    got = phash64(img, n, n)
    if got != REFERENCE_HASH:
        sys.exit(
            f"自检失败：本工具算出 {got:#018x}，Rust 基准为 {REFERENCE_HASH:#018x}。\n"
            "说明 pHash 实现已与 mower-core 不一致——用它采出来的指纹会系统性漏识，"
            "先对齐实现再落库。"
        )
    print(f"自检通过：{got:#018x}（与 mower-core 基准一致）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frame", nargs="?")
    ap.add_argument("screen", nargs="?")
    ap.add_argument("--db", default="app/src/main/assets/screen_db.txt")
    ap.add_argument("--append", action="store_true",
                    help="直接追加进指纹库（默认只打印，便于先核对）")
    ap.add_argument("--self-test", action="store_true",
                    help="只跑与 Rust 的基准比对，不读帧")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.frame or not args.screen:
        ap.error("需要 <frame.png> <screen>（或用 --self-test）")

    anchors = load_anchors(args.db)
    luma, w, h = frame_luma(args.frame)
    sig = signature(luma, w, h, anchors)
    entry = "".join(f"{s:016x}" for s in sig) + " " + args.screen
    print(f"帧 {w}x{h} / {len(anchors)} 锚区")
    print(entry)

    if args.append:
        with open(args.db) as f:
            existing = f.read()
        if entry in existing:
            print("已存在同条目，未追加")
            return
        with open(args.db, "a") as f:
            f.write(entry + "\n")
        print(f"已追加到 {args.db}（{args.screen} 新增一个变体）")


if __name__ == "__main__":
    main()
