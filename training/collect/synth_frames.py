#!/usr/bin/env python3
"""生成合成帧 + 规则，用于在没有真机/没有真实素材时回归感知层（ADR-0004）。

为什么需要它：感知层的正确性不能只靠单元测试（那测的是函数），也不能只靠真机
（那要设备、要游戏、要素材）。合成帧补上中间这一层——**同一条链路、真实尺寸、
可复现、无外部依赖**，于是"改了匹配器会不会退化"可以在本地秒级回答。

刻意模仿真实结构：
  * 目标按「锚点 + 短边千分比」摆放（与 percept 的几何一致），所以两套分辨率下
    位置与尺寸都按短边等比缩放——这正是"兼容不同尺寸与比例"要验的性质；
  * 屏幕 A（地图）只有关卡节点；屏幕 B（详情）多一个「开始行动」按钮，
    规则用 `not` 区分（真机上"地图 vs 地图+面板"的同类问题）。

用法：
    uv run --with pillow training/collect/synth_frames.py <out_dir>

产出：out_dir/frames/*.png、out_dir/targets_hint.txt、out_dir/screens.rules
"""
import sys
from pathlib import Path

from PIL import Image

# (宽, 高)：两套尺寸 + 两种比例，用来验证跨尺寸/跨比例识别
RESOLUTIONS = [(1328, 610), (1600, 720)]


def anchor_point(anchor: str, w: float, h: float) -> tuple[float, float]:
    """锚点语义与 Rust 侧 Anchor 一致：含 l/r 定横向，含 t/b 定纵向，否则居中。

    注意别按键位取值（"tc" 是上居中，不是"左上"）——这个坑踩过一次。
    """
    x = "l" if "l" in anchor else ("r" if "r" in anchor else "c")
    y = "t" if "t" in anchor else ("b" if "b" in anchor else "c")
    return (
        {"l": 0.0, "c": w / 2.0, "r": w}[x],
        {"t": 0.0, "c": h / 2.0, "b": h}[y],
    )


def rect_for(w: int, h: int, anchor: str, dx: int, dy: int, sw: int, sh: int):
    """按「锚点 + 千分比偏移/尺寸」算出像素矩形——与 percept 的几何同构。"""
    s = float(min(w, h))
    ax, ay = anchor_point(anchor, float(w), float(h))
    cx = ax + dx / 1000.0 * s
    cy = ay + dy / 1000.0 * s
    pw = max(1, round(sw / 1000.0 * s))
    ph = max(1, round(sh / 1000.0 * s))
    return round(cx - pw / 2.0), round(cy - ph / 2.0), pw, ph


def draw_button(px, w, h, box, unit):
    """「开始行动」类按钮：亮边框 + 内部竖向暗条（模拟文字），方差高、辨识度强。

    `unit` 是笔画的像素宽度，**必须随短边缩放**：真实 UI 放大时笔画也放大，
    固定像素宽会在另一套分辨率下画出"另一种图案"，匹配当然失败（踩过两次）。
    """
    x0, y0, pw, ph = box
    b = max(1, unit)
    for y in range(y0, y0 + ph):
        for x in range(x0, x0 + pw):
            if not (0 <= x < w and 0 <= y < h):
                continue
            edge = x < b or y < b or x >= x0 + pw - b or y >= y0 + ph - b
            bar = ((x - x0) // (b * 2)) % 2 == 0
            px[x, y] = (235, 235, 235) if edge else ((60, 60, 60) if bar else (200, 200, 200))


def draw_node(px, w, h, box, unit):
    """关卡节点：方格棋盘，模拟地图上的小图标（方格边长随短边缩放）。"""
    x0, y0, pw, ph = box
    b = max(1, unit)
    for y in range(y0, y0 + ph):
        for x in range(x0, x0 + pw):
            if not (0 <= x < w and 0 <= y < h):
                continue
            v = 190 if ((x - x0) // b + (y - y0) // b) % 2 == 0 else 40
            px[x, y] = (v, v, v)


def draw_panel_title(px, w, h, box, unit):
    """详情面板标题条：斜条纹，只在详情屏出现（条纹间距随短边缩放）。"""
    x0, y0, pw, ph = box
    b = max(1, unit)
    for y in range(y0, y0 + ph):
        for x in range(x0, x0 + pw):
            if not (0 <= x < w and 0 <= y < h):
                continue
            v = 210 if ((x - x0) + (y - y0)) % (b * 2) < b else 70
            px[x, y] = (v, v, v)


def render(kind: str, w: int, h: int) -> Image.Image:
    im = Image.new("RGBA", (w, h), (30, 30, 30, 255))
    px = im.load()
    # 笔画宽随短边缩放：基准 610 短边下 5px
    unit = max(1, round(5 * min(w, h) / 610))
    # 关卡节点：偏左上，两屏都有
    draw_node(px, w, h, rect_for(w, h, "c", -180, -60, 95, 95), unit)
    if kind == "detail":
        # 「开始行动」：右下角，只在地图+面板这一态出现
        draw_button(px, w, h, rect_for(w, h, "rb", -150, -110, 200, 85), unit)
        # 面板标题条：右侧，只有详情屏有
        draw_panel_title(px, w, h, rect_for(w, h, "rt", -260, 260, 400, 70), unit)
    return im


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("用法: synth_frames.py <out_dir>")
    out = Path(sys.argv[1])
    (out / "frames").mkdir(parents=True, exist_ok=True)
    n = 0
    for (w, h) in RESOLUTIONS:
        for kind in ("map", "detail"):
            im = render(kind, w, h)
            label = "ep01_map" if kind == "map" else "stage_detail"
            im.save(out / "frames" / f"{label}__{w}x{h}__{n:04d}.png")
            n += 1
    (out / "screens.rules").write_text(
        "# 合成回归用规则：详情屏多一个「开始行动」，地图用 not 区分（同屏不同态）\n"
        "stage_detail = all(t_stage_node, t_start_action)\n"
        "ep01_map = all(t_stage_node, not(t_start_action))\n"
    )
    first = out / "frames" / f"stage_detail__{RESOLUTIONS[0][0]}x{RESOLUTIONS[0][1]}__0001.png"
    (out / "targets_hint.txt").write_text(
        "# 从下面这一帧裁素材（另一套尺寸/比例的帧留给 eval 当验收集，不参与采集）：\n"
        f"{first}\n"
        "# 目标名与大致裁剪区（像素，可据此微调）：\n"
        "#   t_stage_node    c   中心附近 95‰ 方块\n"
        "#   t_start_action  rb  右下 200×85‰\n"
        "#   t_panel_title   rt  右侧 400×70‰\n"
    )
    print(f"生成 {n} 帧 → {out/'frames'}")
    print(f"规则 → {out/'screens.rules'}")
    print(f"采集提示 → {out/'targets_hint.txt'}")


if __name__ == "__main__":
    main()
