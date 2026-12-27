"""面向真机域偏移的宽屏 Letterbox 与强数据增强（ADR-0003 / v1.2 结构抗遮挡）。

核心设计目的：
1. 随机宽高比 Letterbox（4:3 ↔ 21:9 强打散）：彻底切断黑边位置/宽度与 `danger_*` 或特定页面的伪相关；
2. 模拟真机硬件与 Mower 壳特征：半分辨率模糊（610×1328）、单侧挖孔条、边缘呼吸边框与底部把手、色温亮度抖动；
3. Center-Poster Structural Augmentation（v1.2 新增）：针对内容高频变动的界面类（活动公告海报、
   活动中心、签到、主页、战斗/结算背景、关卡地图、基建总览），仅在安全内容 ROI 内施加跨样本内容贴块 /
   大面积合成海报擦除 / 大幅 HSV 色相扰动，严格保留顶部返回栏、页签栏、弹窗外框与底部按钮区，
   迫使模型学习 UI 骨架结构而非背诵当期活动海报或单关卡背景。
"""

from __future__ import annotations

import random

import cv2
import numpy as np

TARGET_W = 384
TARGET_H = 224

# 内容高频变动界面类及其归一化安全内容 ROI (x0, y0, x1, y1)。
# 所有边界均在 Letterbox 之前的真实游戏画面坐标系内定义，刻意避开：
# - 顶部返回栏/资源栏/公告页签栏与关闭 X（y < 0.14~0.24）
# - 弹窗外框/左侧导航列表（x < 0.14~0.30, x > 0.84~0.88）
# - 底部操作栏/“点击画面以继续”提示/干员部署栏（y > 0.76~0.87）
CENTER_POSTER_ROIS: dict[str, tuple[float, float, float, float]] = {
    # 资讯速报/活动公告：保留顶部三页签+X(y<0.24)、左侧条目+罗德岛塔(x<0.30)、弹窗深色外框(x>0.84, y>0.87)
    "announcement": (0.30, 0.24, 0.84, 0.87),
    # 活动中心：保留顶部返回栏(y<0.18)与底部入口按钮(y>0.82)
    "event_hub": (0.14, 0.18, 0.86, 0.82),
    # 活动签到弹窗：保留顶部标题/关闭按钮(y<0.24)与外框/底部条(y>0.82)
    "event_checkin": (0.18, 0.24, 0.82, 0.82),
    # 主页：遮挡中间看板娘与主题背景，保留左上信息、右侧主功能卡片(x>0.72)与底栏
    "home": (0.20, 0.16, 0.72, 0.84),
    # 战斗中：遮挡中央战场地图，保留顶部倍速/暂停/费用栏(y<0.16)与底部干员栏(y>0.76)
    "battle_running": (0.12, 0.16, 0.88, 0.76),
    # 战斗失败页：扰动中段模糊战场背景，保留左侧“任务失败”徽标(x<0.28)、右侧提示卡(x>0.58)与底部继续字样(y>0.84)
    "battle_result_fail": (0.28, 0.14, 0.58, 0.84),
    # 战斗胜利结算：扰动中上模糊战场与立绘区，保留左侧评级与底部掉落/继续区(y>0.64)
    "battle_result_win": (0.22, 0.16, 0.80, 0.64),
    # 关卡地图：扰动中部地图节点背景，保留顶部返回栏(y<0.18)与底部章节切换栏(y>0.80)
    "stage_map": (0.14, 0.18, 0.86, 0.80),
    # 基建总览：扰动中部房间布局与进驻干员，保留顶部返回/无人机栏(y<0.18)与底部总览/待办栏(y>0.80)
    "base_overview": (0.14, 0.18, 0.86, 0.80),
}

CONTENT_VOLATILE_STATES: frozenset[str] = frozenset(CENTER_POSTER_ROIS.keys())


def _sample_sub_rect(
    w: int,
    h: int,
    roi: tuple[float, float, float, float],
    min_frac: float = 0.50,
    max_frac: float = 0.96,
) -> tuple[int, int, int, int]:
    """在安全 ROI 内采样一个像素级子矩形 (x0, y0, x1, y1)，保证严格不越界破坏结构锚点。"""
    rx0 = max(0, min(w - 1, int(round(w * roi[0]))))
    ry0 = max(0, min(h - 1, int(round(h * roi[1]))))
    rx1 = max(rx0 + 2, min(w, int(round(w * roi[2]))))
    ry1 = max(ry0 + 2, min(h, int(round(h * roi[3]))))

    rw = rx1 - rx0
    rh = ry1 - ry0
    pw = max(2, int(round(rw * random.uniform(min_frac, max_frac))))
    ph = max(2, int(round(rh * random.uniform(min_frac, max_frac))))
    px0 = rx0 + random.randint(0, max(0, rw - pw))
    py0 = ry0 + random.randint(0, max(0, rh - ph))
    return px0, py0, px0 + pw, py0 + ph


def _make_synthetic_poster_patch(pw: int, ph: int) -> np.ndarray:
    """生成高对比/多色块合成海报贴片，模拟全新活动视觉（如高饱和插画、浅色渐变、大字海报）。"""
    style = random.choice(("gradient", "collage", "solid_noise"))
    if style == "gradient":
        c1 = np.array([random.randint(10, 250) for _ in range(3)], dtype=np.float32)
        c2 = np.array([random.randint(10, 250) for _ in range(3)], dtype=np.float32)
        if random.random() < 0.5:
            t = np.linspace(0.0, 1.0, pw, dtype=np.float32)[None, :, None]
            patch = c1 * (1.0 - t) + c2 * t
            patch = np.broadcast_to(patch, (ph, pw, 3)).copy()
        else:
            t = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None, None]
            patch = c1 * (1.0 - t) + c2 * t
            patch = np.broadcast_to(patch, (ph, pw, 3)).copy()
    elif style == "collage":
        base = np.array([random.randint(15, 245) for _ in range(3)], dtype=np.uint8)
        patch = np.full((ph, pw, 3), base, dtype=np.uint8)
        for _ in range(random.randint(3, 6)):
            bx0 = random.randint(0, max(0, pw - 4))
            by0 = random.randint(0, max(0, ph - 4))
            bx1 = random.randint(bx0 + 2, pw)
            by1 = random.randint(by0 + 2, ph)
            col = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            patch[by0:by1, bx0:bx1] = col
        patch = patch.astype(np.float32)
    else:
        base = np.array([random.randint(20, 240) for _ in range(3)], dtype=np.float32)
        noise = np.random.normal(0.0, random.uniform(6.0, 22.0), size=(ph, pw, 3)).astype(np.float32)
        patch = base + noise
    return np.clip(patch, 0.0, 255.0).astype(np.uint8)


def _jitter_hsv_patch(patch_rgb: np.ndarray) -> np.ndarray:
    """对内容区施加全色轮色相漂移 + 饱和度/明度剧烈抖动（不破坏结构边界）。"""
    hsv = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue_shift = random.uniform(-90.0, 90.0)
    sat_scale = random.uniform(0.35, 1.85)
    val_scale = random.uniform(0.55, 1.45)
    val_bias = random.uniform(-25.0, 25.0)
    hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0.0, 255.0)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * val_scale + val_bias, 0.0, 255.0)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if random.random() < 0.35:
        k = random.choice((3, 5))
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def apply_center_poster_aug(
    img_rgb: np.ndarray,
    state: str | None,
    donor_rgb: np.ndarray | None = None,
    prob: float = 0.75,
    mode: str | None = None,
) -> np.ndarray:
    """Center-Poster Structural Augmentation（仅对高变动内容类生效，严格保留外框/栏位）。

    三种模式（按权重随机选择，也可通过 `mode` 指定用于单测）：
    - `donor_paste`: 从同批次/训练集另一帧随机裁剪内容块贴入中心 ROI（模拟全新活动海报或不同关卡背景）；
    - `poster_erase`: 在中心 ROI 内绘制随机渐变/多色块合成海报（覆盖大面积高饱和图文偏移）；
    - `hsv_shift`: 对中心 ROI 施加大幅色相/饱和度/明度/模糊扰动（模拟不同主题色盘与战场背景模糊）。
    """
    if state is None or state not in CENTER_POSTER_ROIS:
        return img_rgb
    if mode is None and random.random() >= prob:
        return img_rgb

    out = img_rgb.copy()
    h, w = out.shape[:2]
    roi = CENTER_POSTER_ROIS[state]
    px0, py0, px1, py1 = _sample_sub_rect(w, h, roi)
    pw, ph = px1 - px0, py1 - py0

    chosen = mode
    if chosen is None:
        if donor_rgb is not None:
            chosen = random.choices(
                ("donor_paste", "poster_erase", "hsv_shift"),
                weights=(0.45, 0.30, 0.25),
                k=1,
            )[0]
        else:
            chosen = random.choices(
                ("poster_erase", "hsv_shift"),
                weights=(0.55, 0.45),
                k=1,
            )[0]

    if chosen == "donor_paste" and donor_rgb is not None and donor_rgb.size > 0:
        dh, dw = donor_rgb.shape[:2]
        # 从 donor 中随机裁剪一块内容（35%~90% 区域）并缩放到目标 ROI，再轻度抖动色相防止记住 donor 纹理
        cw = max(8, int(round(dw * random.uniform(0.35, 0.90))))
        ch = max(8, int(round(dh * random.uniform(0.35, 0.90))))
        cx0 = random.randint(0, max(0, dw - cw))
        cy0 = random.randint(0, max(0, dh - ch))
        crop = donor_rgb[cy0 : cy0 + ch, cx0 : cx0 + cw]
        interp = cv2.INTER_AREA if (cw > pw or ch > ph) else cv2.INTER_LINEAR
        patch = cv2.resize(crop, (pw, ph), interpolation=interp)
        if random.random() < 0.5:
            patch = _jitter_hsv_patch(patch)
        # 战斗失败/胜利页常见半透明叠层，偶发 alpha 混合以模拟透过半透明蒙版看到的模糊战场
        if state in ("battle_result_fail", "battle_result_win") and random.random() < 0.5:
            alpha = random.uniform(0.55, 0.92)
            orig = out[py0:py1, px0:px1].astype(np.float32)
            blended = np.clip(orig * (1.0 - alpha) + patch.astype(np.float32) * alpha, 0.0, 255.0)
            out[py0:py1, px0:px1] = blended.astype(np.uint8)
        else:
            out[py0:py1, px0:px1] = patch
    elif chosen == "hsv_shift":
        out[py0:py1, px0:px1] = _jitter_hsv_patch(out[py0:py1, px0:px1])
    else:
        out[py0:py1, px0:px1] = _make_synthetic_poster_patch(pw, ph)

    return out


def letterbox_rgb(
    img_rgb: np.ndarray,
    target_w: int = TARGET_W,
    target_h: int = TARGET_H,
    pad_color: tuple[int, int, int] = (0, 0, 0),
    jitter_ratio: bool = False,
) -> np.ndarray:
    """等比缩放并居中填充至 target_w×target_h；训练期开启 jitter_ratio 强打散宽高比黑边。"""
    h, w = img_rgb.shape[:2]
    if jitter_ratio:
        # 在 4:3 (1.33) 与 21:9 (2.33) 间随机模拟额外横向/纵向留边，消除比例捷径
        if random.random() < 0.55:
            scale_x = random.uniform(0.76, 1.0)
            scale_y = random.uniform(0.76, 1.0)
            eff_w = max(32, int(round(target_w * scale_x)))
            eff_h = max(32, int(round(target_h * scale_y)))
        else:
            eff_w, eff_h = target_w, target_h
    else:
        eff_w, eff_h = target_w, target_h

    scale = min(eff_w / float(w), eff_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=interp)

    canvas = np.full((target_h, target_w, 3), pad_color, dtype=np.uint8)
    if jitter_ratio:
        # 居中附近轻微随机平移，防止模型死记固定黑边起止像素列
        max_dx = target_w - nw
        max_dy = target_h - nh
        ox = int(round(max_dx * random.uniform(0.35, 0.65))) if max_dx > 0 else 0
        oy = int(round(max_dy * random.uniform(0.35, 0.65))) if max_dy > 0 else 0
    else:
        ox = (target_w - nw) // 2
        oy = (target_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def simulate_real_phone_aug(
    img_rgb: np.ndarray,
    is_home: bool = False,
    state: str | None = None,
    donor_rgb: np.ndarray | None = None,
    center_poster_aug: bool = True,
    center_poster_prob: float = 0.75,
) -> np.ndarray:
    """在 Letterbox 之前对真实游戏画面施加贴近真机（HyperOS + 610×1328 + 悬浮层）的域偏移增强。

    为什么必须在 Letterbox 之前执行：
    若先加黑边再画挖孔条/呼吸边框/底部把手或裁剪中心海报 ROI，它们会落到 Letterbox 黑边填充区而非真实画面坐标，
    导致 4x3 挖孔变成 no-op、21x9 把手悬空在游戏外，且中心海报增强可能错位裁到弹窗外框。
    """
    # 先把大图缩放到接近模型尺度（长边 <= 448）再做像素级增强，速度更快且贴近端侧观感
    h0, w0 = img_rgb.shape[:2]
    if max(h0, w0) > 448:
        sc = 448.0 / float(max(h0, w0))
        out = cv2.resize(
            img_rgb,
            (max(32, int(round(w0 * sc))), max(32, int(round(h0 * sc)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        out = img_rgb.copy()
    h, w = out.shape[:2]

    # 0. v1.2 Center-Poster Structural Augmentation：先替换/扰动高变动内容区，
    #    让贴入的新海报/背景与原生 UI 外框经历同一套半分辨率模糊与色温管线，消除拼接痕迹
    eff_state = state if state is not None else ("home" if is_home else None)
    if center_poster_aug and eff_state in CONTENT_VOLATILE_STATES:
        out = apply_center_poster_aug(
            out,
            state=eff_state,
            donor_rgb=donor_rgb,
            prob=center_poster_prob,
        )

    # 1. 半分辨率下采样再上采样（模拟真机 1220×2656 -> 610×1328 捕获清晰度）
    if random.random() < 0.45:
        factor = random.uniform(0.45, 0.72)
        small = cv2.resize(
            out,
            (max(16, int(w * factor)), max(16, int(h * factor))),
            interpolation=cv2.INTER_AREA,
        )
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # 2. 色温 / 护眼模式 / 亮度与伽马抖动
    if random.random() < 0.65:
        arr = out.astype(np.float32) / 255.0
        gamma = random.uniform(0.85, 1.18)
        arr = np.power(np.clip(arr, 1e-6, 1.0), gamma)
        gain = np.array(
            [
                random.uniform(0.92, 1.08),
                random.uniform(0.94, 1.05),
                random.uniform(0.86, 1.06),
            ],
            dtype=np.float32,
        )
        arr = np.clip(arr * gain + random.uniform(-0.04, 0.04), 0.0, 1.0)
        out = (arr * 255.0).astype(np.uint8)

    # 3. 单侧挖孔黑条（紧贴真实游戏画面左右边，不再画进黑边）
    if random.random() < 0.30:
        bar_w = max(3, int(w * random.uniform(0.018, 0.048)))
        if random.random() < 0.5:
            out[:, :bar_w] = 0
        else:
            out[:, w - bar_w :] = 0

    # 4. 模拟 Mower 自身无障碍悬浮呼吸边框、底部 48×24dp 把手与边缘圆形悬浮球（紧贴真实游戏画面边缘）
    if random.random() < 0.35:
        border_px = random.randint(1, 3)
        color = random.choice([(0, 210, 140), (255, 180, 40), (80, 170, 255)])
        out[:border_px, :] = color
        out[h - border_px :, :] = color
        out[:, :border_px] = color
        out[:, w - border_px :] = color
        if random.random() < 0.6:
            hw = max(10, int(w * 0.065))
            hh = max(4, int(h * 0.028))
            hx = (w - hw) // 2
            out[h - hh :, hx : hx + hw] = (30, 34, 42)
        if random.random() < 0.45:
            rad = max(5, int(round(min(w, h) * random.uniform(0.032, 0.052))))
            cx = w - rad - random.randint(2, max(2, int(w * 0.03))) if random.random() < 0.75 else rad + 2
            cy = random.randint(int(h * 0.25), max(int(h * 0.25), int(h * 0.72)))
            cv2.circle(out, (cx, cy), rad, (28, 34, 42), -1)
            cv2.circle(out, (cx, cy), rad, color, max(1, border_px))

    # 5. 低频单色均值块遮挡：主页可做较大立绘区遮挡（模拟换看板娘/拖动），非主页仅小块轻度遮挡免盖死弹窗
    if random.random() < (0.45 if is_home else 0.22):
        ew = int(w * (random.uniform(0.12, 0.24) if is_home else random.uniform(0.06, 0.12)))
        eh = int(h * (random.uniform(0.16, 0.34) if is_home else random.uniform(0.08, 0.16)))
        ex = random.randint(int(w * 0.18), max(int(w * 0.18), int(w * 0.65) - ew))
        ey = random.randint(int(h * 0.18), max(int(h * 0.18), int(h * 0.78) - eh))
        # 用局部平均色微偏移填充，避免高对比纯白彩噪撕裂弹窗特征
        mean_col = out[ey : ey + eh, ex : ex + ew].mean(axis=(0, 1))
        jitter = np.random.uniform(-25.0, 25.0, size=(3,))
        fill_col = np.clip(mean_col + jitter, 0, 255).astype(np.uint8)
        out[ey : ey + eh, ex : ex + ew] = fill_col

    return out


def prepare_tensor_rgb(
    img_rgb: np.ndarray,
    train: bool,
    is_home: bool = False,
    state: str | None = None,
    donor_rgb: np.ndarray | None = None,
    center_poster_aug: bool = True,
    center_poster_prob: float = 0.75,
) -> np.ndarray:
    """输出 CHW float32 [0.0, 1.0]，均值方差归一化固化在模型内部。"""
    src = (
        simulate_real_phone_aug(
            img_rgb,
            is_home=is_home,
            state=state,
            donor_rgb=donor_rgb,
            center_poster_aug=center_poster_aug,
            center_poster_prob=center_poster_prob,
        )
        if train
        else img_rgb
    )
    lb = letterbox_rgb(
        src,
        target_w=TARGET_W,
        target_h=TARGET_H,
        pad_color=(random.randint(0, 24),) * 3 if train and random.random() < 0.35 else (0, 0, 0),
        jitter_ratio=train,
    )
    chw = np.transpose(lb.astype(np.float32) / 255.0, (2, 0, 1))
    return np.ascontiguousarray(chw)
