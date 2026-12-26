"""MCP Server 工具注册与返回格式测试（确保 mcp 2.x 协议序列化无误）。"""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw

from arknights_collector import mcp_server
from arknights_collector.adb import DeviceInfo
from arknights_collector.engine import CollectorEngine
from arknights_collector.profiles import CaptureProfile, DEFAULT_PACKAGE_NAME
from arknights_collector.storage import DatasetStorage


def _make_png(color: tuple[int, int, int], pattern: int) -> bytes:
    img = Image.new("RGB", (320, 180), color)
    draw = ImageDraw.Draw(img)
    if pattern == 0:
        draw.rectangle([10, 10, 160, 90], fill=(255, 255, 255))
    else:
        draw.ellipse([100, 10, 300, 170], fill=(20, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _StubDevice:
    def __init__(self, frames: list[bytes]) -> None:
        self._frames = frames
        self._idx = 0

    def ensure_connected(self) -> str:
        return "stub:5555"

    def screencap_png(self) -> bytes:
        data = self._frames[min(self._idx, len(self._frames) - 1)]
        if self._idx < len(self._frames) - 1:
            self._idx += 1
        return data

    def tap(self, x: int, y: int) -> None:
        pass

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        pass

    def keyevent(self, code: int) -> None:
        pass

    def launch_app(self, package_name: str) -> None:
        pass

    def force_stop_app(self, package_name: str) -> None:
        pass

    def get_device_info(self) -> DeviceInfo:
        return DeviceInfo(
            serial="stub:5555",
            is_waydroid=True,
            foreground_window=DEFAULT_PACKAGE_NAME,
            screen_size=(1920, 1080),
            density=320,
            active_cutout_overlays=[],
        )

    def apply_profile(
        self,
        profile: CaptureProfile,
        package_name: str,
        launch_game: bool = True,
    ) -> dict[str, object]:
        return {"profile": profile.name}


def test_mcp_tools_registered_and_callable(tmp_path: Path, monkeypatch) -> None:
    f0 = _make_png((20, 40, 80), pattern=0)
    f1 = _make_png((180, 90, 30), pattern=1)
    dev = _StubDevice([f0, f0, f1, f1])
    storage = DatasetStorage(tmp_path / "arknights_data")
    engine = CollectorEngine(
        device=dev,
        storage=storage,
        active_profile="16x9",
        stable_interval_sec=0.0,
        stable_max_wait_sec=0.1,
        enable_ocr_guard=False,
    )
    monkeypatch.setattr(mcp_server, "_ENGINE", engine)

    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = {t.name for t in tools}
    assert {
        "observe",
        "act_and_record",
        "finalize_episode",
        "switch_profile",
        "recover",
        "dataset_stats",
        "device_info",
        "set_pause",
    }.issubset(names)

    # 走 MCPServer 真实 call_tool 管道，验证 ImageContent 与 structured_content 序列化完整通过
    obs_res = asyncio.run(mcp_server.mcp.call_tool("observe", {}))
    assert len(obs_res.content) == 2
    assert obs_res.content[0].type == "text"
    assert obs_res.content[1].type == "image"
    assert obs_res.content[1].mime_type == "image/jpeg"
    assert obs_res.structured_content["current_frame"] == "frames/16x9/000001.png"

    act_res = asyncio.run(
        mcp_server.mcp.call_tool(
            "act_and_record",
            {
                "state": "home",
                "goal": "explore",
                "action_type": "tap",
                "target": "btn_base",
                "thought": "进基建",
                "expected_next": "base_overview",
                "norm_x": 0.78,
                "norm_y": 0.88,
                "post_wait_sec": 0.0,
            },
        )
    )
    assert len(act_res.content) == 2
    assert act_res.structured_content["executed"] is True

    stats = json.loads(mcp_server.dataset_stats())
    assert stats["active_profile"] == "16x9"
    assert "16x9" in stats["available_profiles"]
