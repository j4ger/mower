"""多规格采集 Profile 与游戏包名配置。"""

from __future__ import annotations

from dataclasses import dataclass

# B服明日方舟包名（官服为 com.hypergryph.arknights）
DEFAULT_PACKAGE_NAME = "com.hypergryph.arknights.bilibili"


@dataclass(frozen=True)
class CaptureProfile:
    """单个采集规格定义。"""

    name: str
    aspect_ratio: str
    width: int | None
    height: int | None
    density: int | None
    cutout_overlay: str | None
    target_valid_frames: int
    is_real_phone: bool = False


PROFILES: dict[str, CaptureProfile] = {
    "16x9": CaptureProfile(
        name="16x9",
        aspect_ratio="16:9",
        width=1920,
        height=1080,
        density=320,
        cutout_overlay=None,
        target_valid_frames=400,
    ),
    "20x9_hole": CaptureProfile(
        name="20x9_hole",
        aspect_ratio="20:9",
        width=2400,
        height=1080,
        density=400,
        cutout_overlay="com.android.internal.display.cutout.emulation.hole",
        target_valid_frames=400,
    ),
    "4x3": CaptureProfile(
        name="4x3",
        aspect_ratio="4:3",
        width=1600,
        height=1200,
        density=240,
        cutout_overlay=None,
        target_valid_frames=350,
    ),
    "21x9": CaptureProfile(
        name="21x9",
        aspect_ratio="21:9",
        # 严格保持 21:9 且宽 <= Waydroid 物理输出上限（实测 2497px），避免超宽 override 触发 Unity ANR
        width=2352,
        height=1008,
        density=390,
        cutout_overlay=None,
        target_valid_frames=350,
    ),
    "real_phone": CaptureProfile(
        name="real_phone",
        aspect_ratio="native",
        width=None,
        height=None,
        density=None,
        cutout_overlay=None,
        target_valid_frames=150,
        is_real_phone=True,
    ),
}

# 切出异形屏或做环境清理时，需要尝试禁用的所有常见 cutout overlay 前缀
CUTOUT_OVERLAY_PREFIX = "com.android.internal.display.cutout.emulation."

# 若镜像内置名称与默认值不一致时的候选降级列表（按贴近打孔屏程度排序）
CUTOUT_FALLBACK_CANDIDATES: tuple[str, ...] = (
    "com.android.internal.display.cutout.emulation.hole",
    "com.android.internal.display.cutout.emulation.punch_hole",
    "com.android.internal.display.cutout.emulation.corner",
    "com.android.internal.display.cutout.emulation.tall",
)


def get_profile(name: str) -> CaptureProfile:
    """按名称获取采集规格，不存在时抛出 ValueError。"""
    if name not in PROFILES:
        valid = ", ".join(PROFILES.keys())
        raise ValueError(f"未知规格 '{name}'，可选值：{valid}")
    return PROFILES[name]
