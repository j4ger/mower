"""视觉采集引擎：稳态截屏、单帧复用、延迟真值闭环、安全拦截与看门狗。"""

from __future__ import annotations

import io
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imagehash
from PIL import Image

from .adb import DeviceController
from .ocr_guard import OcrBox, RapidOcrBackend, ScreenOcrBackend
from .profiles import DEFAULT_PACKAGE_NAME, get_profile
from .safety import StuckWatchdog, check_action_safety
from .storage import DatasetStorage


@dataclass
class FrameSnapshot:
    """已落盘或内存中的一帧及其感知哈希与缓存 OCR 扫描结果。"""

    rel_path: str
    size: tuple[int, int]
    phash: imagehash.ImageHash
    stable: bool
    frames_checked: int
    preview_jpeg: bytes
    pil_image: Image.Image
    ocr_boxes: list[OcrBox] | None = None


@dataclass
class PendingTransition:
    """等待下一步状态识别以完成 actual_next == expected_next 闭环的挂起记录。"""

    record_id: str
    ep: int
    ts: int
    profile: str
    size: tuple[int, int]
    img_before: str
    img_after: str
    state: str
    goal: str
    action: dict[str, Any]
    thought: str
    expected_next: str
    phash_diff: int
    stable_after: bool


def compute_phash(img: Image.Image) -> imagehash.ImageHash:
    """计算图像感知哈希（64-bit pHash）。"""
    return imagehash.phash(img)


def encode_preview_jpeg(
    img: Image.Image,
    max_side: int = 960,
    quality: int = 80,
) -> bytes:
    """将无损高分辨率截图缩放并编码为轻量 JPEG，节省多模态模型 token。"""
    rgb = img.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / float(longest)
        rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def norm_to_px(norm_xy: tuple[float, float], size: tuple[int, int]) -> tuple[tuple[int, int], tuple[float, float]]:
    """将归一化坐标 [0.0, 1.0] 严格限幅并转换为真实屏幕像素坐标。"""
    nx = max(0.0, min(1.0, float(norm_xy[0])))
    ny = max(0.0, min(1.0, float(norm_xy[1])))
    w, h = size
    px = max(0, min(w - 1, int(round(nx * w))))
    py = max(0, min(h - 1, int(round(ny * h))))
    return (px, py), (round(nx, 4), round(ny, 4))


class CollectorEngine:
    """驱动整套采集闭环的核心引擎，同时服务 MCP Server 与批跑 CLI。"""

    def __init__(
        self,
        device: DeviceController,
        storage: DatasetStorage,
        *,
        active_profile: str | None = None,
        package_name: str = DEFAULT_PACKAGE_NAME,
        stable_interval_sec: float = 0.5,
        stable_phash_threshold: int = 2,
        stable_max_wait_sec: float = 3.5,
        noop_phash_threshold: int = 4,
        preview_max_side: int = 960,
        ocr_backend: ScreenOcrBackend | None = None,
        enable_ocr_guard: bool = True,
        readonly: bool = False,
        allow_battle: bool = False,
    ) -> None:
        self.device = device
        self.storage = storage
        self.package_name = package_name
        self.stable_interval_sec = stable_interval_sec
        self.stable_phash_threshold = stable_phash_threshold
        self.stable_max_wait_sec = stable_max_wait_sec
        self.noop_phash_threshold = noop_phash_threshold
        self.preview_max_side = preview_max_side
        self.enable_ocr_guard = enable_ocr_guard
        self.ocr_backend: ScreenOcrBackend | None = (
            ocr_backend if ocr_backend is not None else (RapidOcrBackend() if enable_ocr_guard else None)
        )
        self.readonly = readonly
        self.allow_battle = allow_battle

        self.active_profile = active_profile or storage.recommend_next_profile() or "16x9"
        get_profile(self.active_profile)  # 校验规格名称有效

        self.watchdog = StuckWatchdog(noop_phash_threshold=noop_phash_threshold)
        self._current_frame: FrameSnapshot | None = None
        self._pending: PendingTransition | None = None
        self._stop_requested = False

    def install_signal_handlers(self) -> None:
        """注册 SIGINT/SIGTERM，确保 CLI 批跑模式在当前步落盘后再优雅退出。"""

        def _handler(_signum: int, _frame: Any) -> None:
            self._stop_requested = True

        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested

    def _capture_stable_to_disk(self, profile: str) -> FrameSnapshot:
        """执行稳态门控截屏并原子落盘，带超时兜底防止动态立绘/基建小人活锁。"""
        deadline = time.monotonic() + self.stable_max_wait_sec
        prev_hash: imagehash.ImageHash | None = None
        last_png: bytes | None = None
        last_img: Image.Image | None = None
        last_hash: imagehash.ImageHash | None = None
        frames_checked = 0
        stable = False

        while True:
            png_bytes = self.device.screencap_png()
            img = Image.open(io.BytesIO(png_bytes))
            img.load()
            cur_hash = compute_phash(img)
            frames_checked += 1

            if prev_hash is not None and (cur_hash - prev_hash) < self.stable_phash_threshold:
                last_png, last_img, last_hash = png_bytes, img, cur_hash
                stable = True
                break

            last_png, last_img, last_hash = png_bytes, img, cur_hash
            prev_hash = cur_hash

            if time.monotonic() >= deadline:
                break
            time.sleep(self.stable_interval_sec)

        assert last_png is not None and last_img is not None and last_hash is not None
        rel_path, size = self.storage.save_frame_atomic(profile, last_png)
        preview = encode_preview_jpeg(last_img, max_side=self.preview_max_side)
        return FrameSnapshot(
            rel_path=rel_path,
            size=size,
            phash=last_hash,
            stable=stable,
            frames_checked=frames_checked,
            preview_jpeg=preview,
            pil_image=last_img,
        )

    def _ensure_ocr_boxes(self, frame: FrameSnapshot) -> list[OcrBox] | None:
        """延迟执行并缓存当前帧的本地 OCR 扫描结果；启用时扫描异常则向上抛出（Fail-Safe）。"""
        if not self.enable_ocr_guard or self.ocr_backend is None:
            return None
        if frame.ocr_boxes is None:
            frame.ocr_boxes = self.ocr_backend.scan(frame.pil_image)
        return frame.ocr_boxes

    def _commit_pending(self, actual_next: str) -> dict[str, Any] | None:
        """用当前步识别出的状态回填上一步挂起记录，并 append 写入 data.jsonl。"""
        if self._pending is None:
            return None

        p = self._pending
        self._pending = None

        action_type = p.action["type"]
        is_noop = action_type == "tap" and p.phash_diff < self.noop_phash_threshold
        outcome = "noop" if is_noop else "changed"

        if action_type == "wait":
            # loading / wait 负样本只要状态匹配即视为有效记录
            verified = actual_next == p.expected_next
        else:
            verified = (actual_next == p.expected_next) and (not is_noop)

        record: dict[str, Any] = {
            "id": p.record_id,
            "ep": p.ep,
            "ts": p.ts,
            "profile": p.profile,
            "size": [p.size[0], p.size[1]],
            "img_before": p.img_before,
            "img_after": p.img_after,
            "state": p.state,
            "goal": p.goal,
            "action": p.action,
            "thought": p.thought,
            "expected_next": p.expected_next,
            "actual_next": actual_next,
            "phash_diff": p.phash_diff,
            "outcome": outcome,
            "stable_after": p.stable_after,
            "verified": verified,
        }
        self.storage.append_record(record)
        return record

    def observe(self, force_recapture: bool = False) -> tuple[dict[str, Any], bytes | None]:
        """观察当前画面（单帧复用：已有当前帧且不强制重抓时直接复用）。"""
        if self.storage.is_paused():
            return (
                {
                    "paused": True,
                    "message": f"检测到暂停标记文件 {self.storage.pause_file}，删除后即可继续采集。",
                    "active_profile": self.active_profile,
                },
                None,
            )

        if force_recapture and self._current_frame is not None and self._pending is None:
            # 旧帧未进入任何记录，删除防止残留孤儿
            self.storage.delete_unreferenced_frame(self._current_frame.rel_path)
            self._current_frame = None

        if self._current_frame is None:
            self._current_frame = self._capture_stable_to_disk(self.active_profile)

        f = self._current_frame
        meta = {
            "paused": False,
            "active_profile": self.active_profile,
            "episode": self.storage.current_episode(),
            "current_frame": f.rel_path,
            "size": [f.size[0], f.size[1]],
            "stable": f.stable,
            "frames_checked": f.frames_checked,
            "has_pending_transition": self._pending is not None,
            "watchdog": self.watchdog.snapshot().__dict__,
            "progress": self.storage.summary().to_dict()["profiles"].get(self.active_profile),
        }
        return meta, f.preview_jpeg

    def act_and_record(
        self,
        *,
        state: str,
        goal: str,
        action_type: str,
        target: str,
        thought: str,
        expected_next: str,
        norm_xy: tuple[float, float] | None = None,
        norm_end_xy: tuple[float, float] | None = None,
        swipe_duration_ms: int = 300,
        post_wait_sec: float = 1.5,
    ) -> tuple[dict[str, Any], bytes | None]:
        """单步采集核心：回填上一步真值 -> 硬安全拦截 -> 执行动作 -> 稳态截屏 -> 单帧复用。"""
        if self.storage.is_paused():
            return (
                {
                    "paused": True,
                    "executed": False,
                    "message": f"检测到暂停标记文件 {self.storage.pause_file}，已跳过执行。",
                },
                None,
            )

        if self._current_frame is None:
            self._current_frame = self._capture_stable_to_disk(self.active_profile)

        # 1. 先用本步确认的 state 完成上一步挂起记录的状态跃迁闭环
        committed_prev = self._commit_pending(actual_next=state)

        # 2. 四重硬安全拦截（只读 / 黑名单 / 几何禁飞区 / 本地 OCR 真实画面文字扫描）
        # 注意：ui_back 也会发出实际点击，必须扫描当前画面以防状态漂移回主页时误点左上角设置齿轮
        norm_action = action_type.strip().lower()
        ocr_boxes: list[OcrBox] | None = None
        if norm_action not in {"back", "wait"} and self.enable_ocr_guard:
            try:
                ocr_boxes = self._ensure_ocr_boxes(self._current_frame)
            except Exception as exc:
                # 宁停不乱点（Fail-Safe）：OCR 防护异常时绝不放行任何点击
                return (
                    {
                        "executed": False,
                        "blocked_by_safety": True,
                        "rule": "ocr_fail_safe",
                        "reason": f"本地 OCR 安全扫描失败（Fail-Safe 已阻断点击）：{exc}",
                        "suggested_action": "请排查本地 OCR 依赖或改发 action_type='back'",
                        "committed_previous": committed_prev,
                        "current_frame": self._current_frame.rel_path,
                    },
                    self._current_frame.preview_jpeg,
                )

        safety = check_action_safety(
            state=state,
            action_type=action_type,
            target=target,
            norm_xy=norm_xy,
            ocr_boxes=ocr_boxes,
            readonly=self.readonly,
            allow_battle=self.allow_battle,
        )
        if not safety.allowed:
            return (
                {
                    "executed": False,
                    "blocked_by_safety": True,
                    "rule": safety.rule,
                    "reason": safety.reason,
                    "matched_keywords": list(safety.matched_keywords),
                    "ocr_hit_text": safety.ocr_hit_text,
                    "suggested_action": safety.suggested_action,
                    "committed_previous": committed_prev,
                    "current_frame": self._current_frame.rel_path,
                },
                self._current_frame.preview_jpeg,
            )

        before = self._current_frame
        action_payload: dict[str, Any]

        # 3. 执行 ADB 动作
        if norm_action == "tap":
            if norm_xy is None:
                raise ValueError("action_type='tap' 时必须提供 norm_xy=[x, y]")
            px, norm = norm_to_px(norm_xy, before.size)
            self.device.tap(px[0], px[1])
            action_payload = {
                "type": "tap",
                "target": target,
                "px": [px[0], px[1]],
                "norm": [norm[0], norm[1]],
            }
        elif norm_action == "swipe":
            if norm_xy is None or norm_end_xy is None:
                raise ValueError("action_type='swipe' 时必须提供 norm_xy 与 norm_end_xy")
            p1, n1 = norm_to_px(norm_xy, before.size)
            p2, n2 = norm_to_px(norm_end_xy, before.size)
            self.device.swipe(p1[0], p1[1], p2[0], p2[1], duration_ms=swipe_duration_ms)
            action_payload = {
                "type": "swipe",
                "target": target,
                "px": [p1[0], p1[1]],
                "px_end": [p2[0], p2[1]],
                "norm": [n1[0], n1[1]],
                "norm_end": [n2[0], n2[1]],
                "duration_ms": swipe_duration_ms,
            }
        elif norm_action == "back":
            self.device.keyevent(4)
            action_payload = {
                "type": "back",
                "target": target or "system_back",
                "keyevent": 4,
            }
        elif norm_action == "ui_back":
            # 明日方舟二级界面按系统 keyevent 4 可能无响应或弹退出框，统一点击左上角 UI 返回箭头
            px, norm = norm_to_px((0.06, 0.05), before.size)
            self.device.tap(px[0], px[1])
            action_payload = {
                "type": "ui_back",
                "target": target or "btn_ui_back",
                "px": [px[0], px[1]],
                "norm": [norm[0], norm[1]],
            }
        elif norm_action == "wait":
            action_payload = {
                "type": "wait",
                "target": target or "loading_wait",
                "wait_sec": post_wait_sec,
            }
        else:
            raise ValueError(f"不支持的 action_type='{action_type}'，支持：tap / swipe / back / ui_back / wait")

        # 4. 等待界面响应并执行稳态截屏
        if post_wait_sec > 0:
            time.sleep(post_wait_sec)
        after = self._capture_stable_to_disk(self.active_profile)

        phash_diff = int(after.phash - before.phash)
        wd_status = self.watchdog.update(state=state, action_type=norm_action, phash_diff=phash_diff)

        # 5. 暂存本步挂起记录，同时把 after 设为下一轮的 current_frame（单帧复用）
        rec_id = self.storage.next_record_id(self.active_profile)
        self._pending = PendingTransition(
            record_id=rec_id,
            ep=self.storage.current_episode(),
            ts=int(time.time()),
            profile=self.active_profile,
            size=before.size,
            img_before=before.rel_path,
            img_after=after.rel_path,
            state=state,
            goal=goal,
            action=action_payload,
            thought=thought,
            expected_next=expected_next,
            phash_diff=phash_diff,
            stable_after=after.stable,
        )
        self._current_frame = after

        meta = {
            "executed": True,
            "blocked_by_safety": False,
            "pending_record_id": rec_id,
            "active_profile": self.active_profile,
            "episode": self.storage.current_episode(),
            "img_before": before.rel_path,
            "img_after": after.rel_path,
            "size": [after.size[0], after.size[1]],
            "phash_diff": phash_diff,
            "likely_noop": norm_action == "tap" and phash_diff < self.noop_phash_threshold,
            "stable_after": after.stable,
            "committed_previous": committed_prev,
            "watchdog": wd_status.__dict__,
            "progress": self.storage.summary().to_dict()["profiles"].get(self.active_profile),
        }
        return meta, after.preview_jpeg

    def finalize_episode(self, actual_state: str | None = None) -> dict[str, Any]:
        """收尾当前 episode：若提供 actual_state 则闭环落盘最后一步，否则清理未入日志帧。"""
        committed: dict[str, Any] | None = None
        cleaned_frame: str | None = None

        if self._pending is not None:
            if actual_state:
                committed = self._commit_pending(actual_next=actual_state)
            else:
                # 无法闭环且主动放弃时，仅删除尚未被日志引用的 img_after
                if self.storage.delete_unreferenced_frame(self._pending.img_after):
                    cleaned_frame = self._pending.img_after
                self._pending = None
        elif self._current_frame is not None:
            # 只有尚未入库的初始帧才可删除，若已被上一步日志引用则必须保留
            if self.storage.delete_unreferenced_frame(self._current_frame.rel_path):
                cleaned_frame = self._current_frame.rel_path

        self._current_frame = None
        self.watchdog.reset()
        new_ep = self.storage.next_episode()
        return {
            "committed_last": committed,
            "cleaned_unreferenced_frame": cleaned_frame,
            "next_episode": new_ep,
        }

    def recover(
        self,
        strategy: str = "auto",
        actual_state: str | None = None,
    ) -> tuple[dict[str, Any], bytes | None]:
        """按看门狗策略执行卡死恢复：tap_safe_blank -> keyevent_back -> restart_game。"""
        chosen = strategy
        if chosen == "auto":
            wd = self.watchdog.snapshot()
            chosen = wd.recommended_recovery or "keyevent_back"

        if chosen == "tap_safe_blank":
            size = self._current_frame.size if self._current_frame else (1920, 1080)
            px, _ = norm_to_px((0.5, 0.04), size)
            self.device.tap(px[0], px[1])
            time.sleep(1.0)
        elif chosen == "keyevent_back":
            self.device.keyevent(4)
            time.sleep(1.0)
        elif chosen == "restart_game":
            self.finalize_episode(actual_state=actual_state)
            profile = get_profile(self.active_profile)
            if profile.is_real_phone:
                self.device.force_stop_app(self.package_name)
                time.sleep(1.0)
                self.device.launch_app(self.package_name)
                time.sleep(3.0)
            else:
                # Waydroid 下 B服 SDK 会遗留 sm-thread-http2 孤儿进程导致 force-stop 后二次启动卡 Splash，
                # 通过重跑 apply_profile 重启 session 保证干净恢复
                self.device.apply_profile(profile, package_name=self.package_name, launch_game=True)
                time.sleep(5.0)
        else:
            raise ValueError(f"未知恢复策略 '{strategy}'，可选：auto / tap_safe_blank / keyevent_back / restart_game")

        meta, preview = self.observe(force_recapture=True)
        meta["recovery_strategy"] = chosen
        return meta, preview

    def switch_profile(
        self,
        profile_name: str,
        *,
        actual_state_before_switch: str | None = None,
        launch_game: bool = True,
    ) -> dict[str, Any]:
        """收尾当前规格并切换到新 Profile。"""
        target = get_profile(profile_name)
        finalize_info = self.finalize_episode(actual_state=actual_state_before_switch)
        apply_info = self.device.apply_profile(
            target,
            package_name=self.package_name,
            launch_game=launch_game,
        )
        self.active_profile = target.name
        return {
            "switched_to": target.name,
            "finalize": finalize_info,
            "device": apply_info,
            "recommended_next_profile": self.storage.recommend_next_profile(),
        }
