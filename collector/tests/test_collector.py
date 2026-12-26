"""arknights-collector 核心离线单测（不依赖真实 Waydroid / ADB 设备）。"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from arknights_collector.adb import AdbError, DeviceInfo, clean_png_stream
from arknights_collector.engine import CollectorEngine, encode_preview_jpeg, norm_to_px
from arknights_collector.ocr_guard import OcrBox
from arknights_collector.profiles import CaptureProfile, DEFAULT_PACKAGE_NAME
from arknights_collector.safety import StuckWatchdog, check_action_safety
from arknights_collector.storage import DatasetStorage


class _EmptyOcr:
    def scan(self, _img):
        return []


class _StaticOcr:
    def __init__(self, boxes: list[OcrBox]) -> None:
        self._boxes = boxes

    def scan(self, _img):
        return list(self._boxes)


class _BrokenOcr:
    def scan(self, _img):
        raise RuntimeError("mock ocr crash")


def _make_png(color: tuple[int, int, int], pattern: int = 0, size: tuple[int, int] = (320, 180)) -> bytes:
    """生成带显著结构纹理的测试 PNG，确保不同 pattern 间 pHash 差异足够大。"""
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    w, h = size
    if pattern == 0:
        draw.rectangle([10, 10, w // 2, h // 2], fill=(255, 255, 255))
        draw.line([0, h - 1, w - 1, 0], fill=(0, 0, 0), width=8)
    elif pattern == 1:
        draw.ellipse([w // 3, 10, w - 10, h - 10], fill=(20, 20, 20))
        draw.rectangle([10, h // 2, w // 3, h - 10], fill=(250, 220, 40))
    elif pattern == 2:
        for i in range(0, w, 24):
            draw.rectangle([i, 0, i + 10, h], fill=(10, 240, 120))
    else:
        for j in range(0, h, 20):
            draw.rectangle([0, j, w, j + 8], fill=(240, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeDevice:
    """内存伪设备，用于确定性测试稳态截屏、动作执行与规格切换。"""

    def __init__(self, frames: list[bytes]) -> None:
        self._frames = list(frames)
        self._idx = 0
        self.taps: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int, int]] = []
        self.keyevents: list[int] = []
        self.applied_profiles: list[str] = []
        self.launched: list[str] = []
        self.stopped: list[str] = []

    def ensure_connected(self) -> str:
        return "fake:5555"

    def screencap_png(self) -> bytes:
        data = self._frames[min(self._idx, len(self._frames) - 1)]
        if self._idx < len(self._frames) - 1:
            self._idx += 1
        return data

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self.swipes.append((x1, y1, x2, y2, duration_ms))

    def keyevent(self, code: int) -> None:
        self.keyevents.append(code)

    def launch_app(self, package_name: str) -> None:
        self.launched.append(package_name)

    def force_stop_app(self, package_name: str) -> None:
        self.stopped.append(package_name)

    def get_device_info(self) -> DeviceInfo:
        return DeviceInfo(
            serial="fake:5555",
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
        self.applied_profiles.append(profile.name)
        if launch_game:
            self.launched.append(package_name)
        return {"profile": profile.name, "serial": "fake:5555"}


def test_clean_png_stream_strips_dirty_prefix() -> None:
    png = _make_png((10, 20, 30), pattern=0)
    dirty = b"WARNING: some gralloc log\n" + png
    assert clean_png_stream(dirty) == png

    with pytest.raises(AdbError):
        clean_png_stream(b"not a png at all")


def test_norm_to_px_clamps_and_preview_resizes() -> None:
    px, norm = norm_to_px((1.2, -0.1), (2400, 1080))
    assert px == (2399, 0)
    assert norm == (1.0, 0.0)

    big_png = _make_png((30, 40, 50), pattern=1, size=(2400, 1080))
    img = Image.open(io.BytesIO(big_png))
    jpeg = encode_preview_jpeg(img, max_side=960)
    preview_img = Image.open(io.BytesIO(jpeg))
    assert max(preview_img.size) == 960
    assert preview_img.format == "JPEG"


def test_safety_blocks_restricted_state_and_target() -> None:
    d1 = check_action_safety("gacha", "tap", "btn_anything")
    assert not d1.allowed and d1.rule == "restricted_state"

    d2 = check_action_safety("gacha", "back", "system_back")
    assert d2.allowed

    d2_ui = check_action_safety("gacha", "ui_back", "btn_ui_back")
    assert d2_ui.allowed

    d3 = check_action_safety("home", "tap", "btn_confirm_originium")
    assert not d3.allowed and d3.rule == "restricted_target"

    # 几何禁飞区：主页左上角设置齿轮拦截，但二级界面左上角返回箭头放行
    d_gear = check_action_safety("home", "tap", "icon", norm_xy=(0.04, 0.06))
    assert not d_gear.allowed and d_gear.rule == "geofence_home_settings_icon"

    d_back_arrow = check_action_safety("base_overview", "tap", "btn_top_back", norm_xy=(0.04, 0.06))
    assert d_back_arrow.allowed

    # 主页禁止 ui_back（防止左上角点击误触设置齿轮）
    d_ui_back_home = check_action_safety("home", "ui_back", "btn_ui_back")
    assert not d_ui_back_home.allowed and d_ui_back_home.rule == "ui_back_on_home_blocked"

    # 状态漂移防御：即使调用方误报 state='missions'，只要真实画面 OCR 看出在主页，顶部货币条与 ui_back 仍被硬拦
    home_ocr = [
        OcrBox("采购中心", 0.99, 0.6, 0.65, 0.7, 0.72),
        OcrBox("公开招募", 0.99, 0.75, 0.65, 0.85, 0.72),
    ]
    d_drift_top = check_action_safety("missions", "tap", "tab_weekly", norm_xy=(0.68, 0.05), ocr_boxes=home_ocr)
    assert not d_drift_top.allowed and d_drift_top.rule == "geofence_top_currency_bar"
    d_drift_back = check_action_safety("missions", "ui_back", "btn_ui_back", ocr_boxes=home_ocr)
    assert not d_drift_back.allowed and d_drift_back.rule == "ui_back_on_home_blocked"

    # 源石兑换合成玉弹窗全屏硬拦
    exchange_ocr = [OcrBox("是否花费1至纯源石兑换180合成玉", 0.99, 0.3, 0.7, 0.7, 0.76)]
    d_ex = check_action_safety("missions", "tap", "btn_any", norm_xy=(0.5, 0.5), ocr_boxes=exchange_ocr)
    assert not d_ex.allowed and d_ex.rule == "ocr_fullscreen_danger"

    # 顶部状态栏源石/理智加号条全局禁点
    d_top_bar = check_action_safety("terminal", "tap", "unknown", norm_xy=(0.72, 0.04))
    assert not d_top_bar.allowed and d_top_bar.rule == "geofence_top_currency_bar"

    # 只读模式拦截一切 tap，放行 back
    assert not check_action_safety("home", "tap", "btn_base", readonly=True).allowed
    assert check_action_safety("home", "back", "back", readonly=True).allowed


def test_ocr_dual_guard_and_fail_safe(tmp_path: Path) -> None:
    # 场景 1：主页上同时存在「采购中心」「干员寻访」「基建」，点基建放行，点采购中心拦截
    home_boxes = [
        OcrBox(text="采购中心", score=0.98, x1=0.62, y1=0.52, x2=0.74, y2=0.60),
        OcrBox(text="干员寻访", score=0.97, x1=0.76, y1=0.52, x2=0.88, y2=0.60),
        OcrBox(text="基建", score=0.99, x1=0.72, y1=0.80, x2=0.82, y2=0.90),
        OcrBox(text="开始行动", score=0.95, x1=0.80, y1=0.70, x2=0.92, y2=0.78),
    ]
    assert check_action_safety("home", "tap", "btn_base", norm_xy=(0.77, 0.85), ocr_boxes=home_boxes).allowed

    d_shop = check_action_safety("home", "tap", "some_btn", norm_xy=(0.68, 0.56), ocr_boxes=home_boxes)
    assert not d_shop.allowed and d_shop.rule == "ocr_click_point_danger"
    assert "采购" in d_shop.matched_keywords

    # 默认拦截“开始行动”，开启 allow_battle=True 后放行
    assert not check_action_safety("stage_prep", "tap", "btn", norm_xy=(0.86, 0.74), ocr_boxes=home_boxes).allowed
    assert check_action_safety(
        "stage_prep", "tap", "btn", norm_xy=(0.86, 0.74), ocr_boxes=home_boxes, allow_battle=True
    ).allowed

    # 场景 2：哪怕 AI 谎称在 home 且点击安全坐标，只要画面出现「注销账号」或「是否消耗至纯源石」，全屏硬拦截
    danger_boxes = [OcrBox(text="是否消耗至纯源石恢复理智", score=0.96, x1=0.3, y1=0.4, x2=0.7, y2=0.5)]
    d_full = check_action_safety("home", "tap", "btn_base", norm_xy=(0.2, 0.8), ocr_boxes=danger_boxes)
    assert not d_full.allowed and d_full.rule == "ocr_fullscreen_danger"

    # 场景 3：Engine 级 Fail-Safe——OCR 抛异常时绝不发出任何 adb tap
    f0 = _make_png((20, 30, 40), pattern=0)
    dev = FakeDevice([f0, f0])
    storage = DatasetStorage(tmp_path / "fail_safe_data")
    engine = CollectorEngine(
        device=dev,
        storage=storage,
        active_profile="16x9",
        stable_interval_sec=0.0,
        stable_max_wait_sec=0.1,
        ocr_backend=_BrokenOcr(),
        enable_ocr_guard=True,
    )
    meta, _ = engine.act_and_record(
        state="home",
        goal="test",
        action_type="tap",
        target="btn_base",
        thought="点基建",
        expected_next="base_overview",
        norm_xy=(0.78, 0.88),
        post_wait_sec=0.0,
    )
    assert meta["executed"] is False
    assert meta["blocked_by_safety"] is True
    assert meta["rule"] == "ocr_fail_safe"
    assert dev.taps == []


def test_single_frame_reuse_and_delayed_verification(tmp_path: Path) -> None:
    f0 = _make_png((20, 30, 40), pattern=0)
    f1 = _make_png((200, 120, 30), pattern=1)
    f2 = _make_png((30, 200, 120), pattern=2)
    # 每次稳态截屏抓 2 帧相同画面即可判定稳定
    dev = FakeDevice([f0, f0, f1, f1, f2, f2])
    storage = DatasetStorage(tmp_path / "arknights_data")
    engine = CollectorEngine(
        device=dev,
        storage=storage,
        active_profile="16x9",
        stable_interval_sec=0.0,
        stable_max_wait_sec=0.2,
        ocr_backend=_EmptyOcr(),
    )

    obs_meta, obs_preview = engine.observe()
    assert obs_meta["current_frame"] == "frames/16x9/000001.png"
    assert obs_preview is not None

    # 第 1 步：home -> base_overview（预期命中）
    m1, _ = engine.act_and_record(
        state="home",
        goal="explore_base",
        action_type="tap",
        target="btn_base",
        thought="点击基建入口",
        expected_next="base_overview",
        norm_xy=(0.78, 0.88),
        post_wait_sec=0.0,
    )
    assert m1["img_before"] == "frames/16x9/000001.png"
    assert m1["img_after"] == "frames/16x9/000002.png"
    assert m1["phash_diff"] >= 4
    assert m1["committed_previous"] is None  # 第 1 步尚在等待第 2 步闭环

    # 第 2 步：确认到达 base_overview，回填第 1 步并点击下一步
    m2, _ = engine.act_and_record(
        state="base_overview",
        goal="explore_base",
        action_type="tap",
        target="btn_dorm",
        thought="进入宿舍",
        expected_next="dorm_room",
        norm_xy=(0.5, 0.5),
        post_wait_sec=0.0,
    )
    # 单帧复用：第 2 步 img_before 严格等于第 1 步 img_after
    assert m2["img_before"] == "frames/16x9/000002.png"
    assert m2["img_after"] == "frames/16x9/000003.png"
    assert m2["committed_previous"]["verified"] is True
    assert m2["committed_previous"]["actual_next"] == "base_overview"

    # 收尾 episode，用误判状态验证 verified=False
    fin = engine.finalize_episode(actual_state="unexpected_popup")
    assert fin["committed_last"]["verified"] is False
    assert fin["next_episode"] == 2

    lines = (tmp_path / "arknights_data" / "data.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec0 = json.loads(lines[0])
    assert rec0["img_before"] == "frames/16x9/000001.png"
    assert rec0["img_after"] == "frames/16x9/000002.png"
    assert rec0["verified"] is True

    # 重启加载验证断点续传 + 启动清理 .tmp 与孤儿 PNG
    frames_16x9 = tmp_path / "arknights_data" / "frames" / "16x9"
    (frames_16x9 / "000099.png.tmp").write_bytes(b"partial")
    (frames_16x9 / "000098.png").write_bytes(f0)

    reloaded = DatasetStorage(tmp_path / "arknights_data", cleanup_on_start=True)
    summary = reloaded.summary()
    assert summary.cleaned_tmp_files == 1
    assert summary.cleaned_orphan_frames == 1
    assert summary.profiles["16x9"].valid_frames == 1
    assert summary.profiles["16x9"].next_frame_index == 4
    assert not (frames_16x9 / "000099.png.tmp").exists()
    assert not (frames_16x9 / "000098.png").exists()


def test_pause_file_and_watchdog_and_profile_switch(tmp_path: Path) -> None:
    f0 = _make_png((20, 30, 40), pattern=0)
    dev = FakeDevice([f0, f0, f0, f0])
    storage = DatasetStorage(tmp_path / "arknights_data")
    engine = CollectorEngine(
        device=dev,
        storage=storage,
        active_profile="16x9",
        stable_interval_sec=0.0,
        stable_max_wait_sec=0.1,
        ocr_backend=_EmptyOcr(),
    )

    storage.set_paused(True)
    paused_meta, paused_img = engine.observe()
    assert paused_meta["paused"] is True
    assert paused_img is None
    storage.set_paused(False)

    # 切规格
    sw = engine.switch_profile("20x9_hole")
    assert sw["switched_to"] == "20x9_hole"
    assert dev.applied_profiles == ["20x9_hole"]
    assert dev.launched == [DEFAULT_PACKAGE_NAME]

    # 看门狗连续 5 次 noop 触发升级恢复建议
    wd = StuckWatchdog(max_consecutive_noop=5, max_same_state=8, noop_phash_threshold=4)
    recs = [wd.update("home", "tap", 0).recommended_recovery for _ in range(7)]
    assert recs[:4] == [None, None, None, None]
    assert recs[4] == "tap_safe_blank"
    assert recs[5] == "keyevent_back"
    assert recs[6] == "restart_game"


def test_finalize_after_safety_block_preserves_committed_img_after(tmp_path: Path) -> None:
    """安全拦截后收尾 episode 不得误删已被上一步落盘记录引用的 img_after。"""
    f0 = _make_png((20, 30, 40), pattern=0)
    f1 = _make_png((180, 90, 20), pattern=1)
    dev = FakeDevice([f0, f0, f1, f1])
    storage = DatasetStorage(tmp_path / "arknights_data")
    engine = CollectorEngine(
        device=dev,
        storage=storage,
        active_profile="16x9",
        stable_interval_sec=0.0,
        stable_max_wait_sec=0.1,
        ocr_backend=_EmptyOcr(),
    )

    engine.observe()
    m1, _ = engine.act_and_record(
        state="home",
        goal="test",
        action_type="tap",
        target="btn_terminal",
        thought="去终端",
        expected_next="terminal",
        norm_xy=(0.76, 0.22),
        post_wait_sec=0.0,
    )
    assert m1["executed"] is True

    m2, _ = engine.act_and_record(
        state="terminal",
        goal="test",
        action_type="tap",
        target="btn_gacha_pull_10",
        thought="误触拦截测试",
        expected_next="gacha",
        norm_xy=(0.5, 0.5),
        post_wait_sec=0.0,
    )
    assert m2["blocked_by_safety"] is True
    assert m2["committed_previous"] is not None
    committed_after = m2["committed_previous"]["img_after"]

    fin = engine.finalize_episode(actual_state=None)
    assert fin["cleaned_unreferenced_frame"] is None
    assert (tmp_path / "arknights_data" / committed_after).exists()
