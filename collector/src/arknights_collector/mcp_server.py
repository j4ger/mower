"""明日方舟通用视觉数据采集专用 MCP Server（MCPServer stdio）。"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from mcp import types
from mcp.server.mcpserver import MCPServer

from .adb import AdbController
from .engine import CollectorEngine
from .profiles import DEFAULT_PACKAGE_NAME, PROFILES
from .storage import DatasetStorage

# 默认将采集数据落盘到已被仓库 .gitignore 忽略的 training/data/arknights_data
_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = _REPO_ROOT / "training" / "data" / "arknights_data"

mcp = MCPServer(
    "arknights-collector",
    instructions=(
        "明日方舟（B服）视觉数据采集专用 MCP。"
        "工作流：1) 先调用 observe 获取稳态预览图；"
        "2) 识别当前界面 state 并决定下一步安全探索动作，调用 act_and_record 执行点击/滑动/返回并自动闭环落盘；"
        "3) 严禁点击抽卡、源石兑换、理智药消耗、商城付费等红线区域，若误入请立刻 action_type='back'；"
        "4) 某规格采满目标有效帧或结束会话时，先调用 finalize_episode 闭环最后一步，再调用 switch_profile 切换规格。"
    ),
)

_ENGINE: CollectorEngine | None = None


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_engine() -> CollectorEngine:
    global _ENGINE
    if _ENGINE is None:
        data_dir = Path(os.environ.get("ARKNIGHTS_DATA_DIR", str(DEFAULT_DATA_DIR)))
        package_name = os.environ.get("ARKNIGHTS_PACKAGE", DEFAULT_PACKAGE_NAME)
        active_profile = os.environ.get("ARKNIGHTS_PROFILE") or None
        storage = DatasetStorage(data_dir=data_dir, cleanup_on_start=True)
        device = AdbController()
        _ENGINE = CollectorEngine(
            device=device,
            storage=storage,
            active_profile=active_profile,
            package_name=package_name,
            enable_ocr_guard=_env_flag("ARKNIGHTS_OCR_GUARD", True),
            readonly=_env_flag("ARKNIGHTS_READONLY", False),
            allow_battle=_env_flag("ARKNIGHTS_ALLOW_BATTLE", False),
        )
    return _ENGINE


def _format_visual_reply(meta: dict[str, Any], preview_jpeg: bytes | None) -> types.CallToolResult:
    content: list[types.ContentBlock] = [
        types.TextContent(type="text", text=json.dumps(meta, ensure_ascii=False, indent=2))
    ]
    if preview_jpeg is not None:
        content.append(
            types.ImageContent(
                type="image",
                data=base64.b64encode(preview_jpeg).decode("ascii"),
                mime_type="image/jpeg",
            )
        )
    return types.CallToolResult(content=content, structured_content=meta)


@mcp.tool()
def observe(force_recapture: bool = False) -> types.CallToolResult:
    """抓取（或复用）当前稳态画面，返回压缩预览图与采集元数据。

    原始无损 PNG 自动落盘到 frames/<profile>/，预览图压缩至长边 <= 960px 以节省上下文。
    """
    engine = _get_engine()
    meta, preview = engine.observe(force_recapture=force_recapture)
    return _format_visual_reply(meta, preview)


@mcp.tool()
def act_and_record(
    state: str,
    goal: str,
    action_type: str,
    target: str,
    thought: str,
    expected_next: str,
    norm_x: float | None = None,
    norm_y: float | None = None,
    norm_end_x: float | None = None,
    norm_end_y: float | None = None,
    swipe_duration_ms: int = 300,
    post_wait_sec: float = 1.5,
) -> types.CallToolResult:
    """执行一次界面交互并记录状态跃迁（单帧复用 + 自动回填上一步真值闭环）。

    参数：
    - state: 当前画面的界面状态标签（如 home / base_overview / terminal / loading）
    - goal: 当前探索目标（如 explore_base_and_themes）
    - action_type: 动作类型，支持 tap / swipe / back / wait
    - target: 目标控件语义名（如 btn_base / btn_back / loading_wait）
    - thought: 简短中文推理说明
    - expected_next: 预期点击后的下一界面状态标签
    - norm_x, norm_y: 归一化坐标 [0.0, 1.0]（tap 和 swipe 起点必填）
    - norm_end_x, norm_end_y: 滑动终点归一化坐标（仅 swipe 必填）
    - post_wait_sec: 动作后等待动画秒数（默认 1.5s）
    """
    engine = _get_engine()
    norm_xy = (norm_x, norm_y) if (norm_x is not None and norm_y is not None) else None
    norm_end_xy = (norm_end_x, norm_end_y) if (norm_end_x is not None and norm_end_y is not None) else None
    meta, preview = engine.act_and_record(
        state=state,
        goal=goal,
        action_type=action_type,
        target=target,
        thought=thought,
        expected_next=expected_next,
        norm_xy=norm_xy,
        norm_end_xy=norm_end_xy,
        swipe_duration_ms=swipe_duration_ms,
        post_wait_sec=post_wait_sec,
    )
    return _format_visual_reply(meta, preview)


@mcp.tool()
def finalize_episode(actual_state: str | None = None) -> str:
    """结束当前采集 episode：用 actual_state 闭环落盘最后一步并推进 ep 编号。"""
    engine = _get_engine()
    res = engine.finalize_episode(actual_state=actual_state)
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
def switch_profile(
    profile_name: str,
    actual_state_before_switch: str | None = None,
    launch_game: bool = True,
) -> str:
    """切换采集分辨率/DPI/异形屏规格（16x9 / 20x9_hole / 4x3 / 21x9 / real_phone）。

    会自动清理旧 cutout overlay 与 DPI、重启 Waydroid session、重连 ADB 并拉起 B服明日方舟。
    """
    engine = _get_engine()
    res = engine.switch_profile(
        profile_name=profile_name,
        actual_state_before_switch=actual_state_before_switch,
        launch_game=launch_game,
    )
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
def recover(strategy: str = "auto", actual_state: str | None = None) -> types.CallToolResult:
    """卡死看门狗恢复：auto / tap_safe_blank / keyevent_back / restart_game。"""
    engine = _get_engine()
    meta, preview = engine.recover(strategy=strategy, actual_state=actual_state)
    return _format_visual_reply(meta, preview)


@mcp.tool()
def dataset_stats() -> str:
    """查看全局及各规格已采集的有效帧数、剩余配额、state 类别分布与推荐下一个规格。"""
    engine = _get_engine()
    summary = engine.storage.summary().to_dict()
    summary["active_profile"] = engine.active_profile
    summary["recommended_next_profile"] = engine.storage.recommend_next_profile()
    summary["paused"] = engine.storage.is_paused()
    summary["available_profiles"] = list(PROFILES.keys())
    summary["safety_guard"] = {
        "ocr_guard_enabled": engine.enable_ocr_guard,
        "readonly": engine.readonly,
        "allow_battle": engine.allow_battle,
    }
    return json.dumps(summary, ensure_ascii=False, indent=2)


@mcp.tool()
def device_info() -> str:
    """检查当前 ADB / Waydroid 连接状态、屏幕分辨率、DPI、前台窗口与 cutout overlay 状态。"""
    engine = _get_engine()
    info = engine.device.get_device_info()
    return json.dumps(info.__dict__, ensure_ascii=False, indent=2)


@mcp.tool()
def set_pause(paused: bool) -> str:
    """创建或删除 .pause 文件，实现软暂停 / 恢复。"""
    engine = _get_engine()
    engine.storage.set_paused(paused)
    return json.dumps(
        {"paused": engine.storage.is_paused(), "pause_file": str(engine.storage.pause_file)},
        ensure_ascii=False,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
