"""ADB 与 Waydroid 控制层（兼容 Waydroid 容器与真机）。"""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Protocol

from .profiles import (
    CUTOUT_FALLBACK_CANDIDATES,
    CUTOUT_OVERLAY_PREFIX,
    CaptureProfile,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class AdbError(RuntimeError):
    """ADB 或 Waydroid 命令执行失败。"""


def clean_png_stream(raw: bytes) -> bytes:
    """清洗 adb exec-out screencap -p 可能混入的警告前缀字节。"""
    idx = raw.find(PNG_SIGNATURE)
    if idx == -1:
        preview = raw[:120].decode("utf-8", errors="replace")
        raise AdbError(f"screencap 输出中未找到 PNG 文件头，前 120 字节：{preview!r}")
    return raw[idx:]


@dataclass(frozen=True)
class DeviceInfo:
    """当前连接的设备摘要信息。"""

    serial: str
    is_waydroid: bool
    foreground_window: str
    screen_size: tuple[int, int] | None
    density: int | None
    active_cutout_overlays: list[str]


class DeviceController(Protocol):
    """设备控制抽象协议，便于单测注入 Fake 实现。"""

    def ensure_connected(self) -> str: ...
    def screencap_png(self) -> bytes: ...
    def tap(self, x: int, y: int) -> None: ...
    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None: ...
    def keyevent(self, code: int) -> None: ...
    def get_device_info(self) -> DeviceInfo: ...
    def launch_app(self, package_name: str) -> None: ...
    def force_stop_app(self, package_name: str) -> None: ...
    def apply_profile(
        self,
        profile: CaptureProfile,
        package_name: str,
        launch_game: bool = True,
    ) -> dict[str, object]: ...


class AdbController:
    """面向 Waydroid 与真机的 ADB 控制器。"""

    def __init__(
        self,
        serial: str | None = None,
        adb_bin: str = "adb",
        waydroid_bin: str = "waydroid",
        wayland_display: str | None = None,
    ) -> None:
        self._explicit_serial = serial or os.environ.get("ARKNIGHTS_ADB_SERIAL") or None
        self._active_serial: str | None = self._explicit_serial
        self.adb_bin = adb_bin
        self.waydroid_bin = waydroid_bin
        self.wayland_display = wayland_display or os.environ.get("ARKNIGHTS_WAYLAND_DISPLAY")

    def _run(
        self,
        cmd: list[str],
        *,
        timeout: float = 15.0,
        check: bool = True,
        env_extra: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
                env=env,
            )
        except FileNotFoundError as exc:
            raise AdbError(f"未找到命令 '{cmd[0]}'，请确认已进入 collector devShell 或已安装该工具") from exc
        except subprocess.TimeoutExpired as exc:
            raise AdbError(f"命令执行超时（{timeout}s）：{' '.join(cmd)}") from exc

        if check and proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            out = proc.stdout.decode("utf-8", errors="replace").strip()
            raise AdbError(f"命令失败（rc={proc.returncode}）：{' '.join(cmd)}\nstdout={out}\nstderr={err}")
        return proc

    def detect_waydroid_ip(self) -> str | None:
        """从 waydroid status 输出中解析容器 IP。"""
        try:
            proc = self._run([self.waydroid_bin, "status"], timeout=8.0, check=False)
        except AdbError:
            return None
        text = proc.stdout.decode("utf-8", errors="replace")
        match = re.search(r"IP address:\s*([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)", text)
        return match.group(1) if match else None

    def _list_online_devices(self) -> list[str]:
        proc = self._run([self.adb_bin, "devices"], timeout=10.0, check=True)
        lines = proc.stdout.decode("utf-8", errors="replace").splitlines()[1:]
        devices: list[str] = []
        for line in lines:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "device":
                devices.append(parts[0])
        return devices

    def ensure_connected(self) -> str:
        """确保目标 ADB 设备在线并返回其 serial。"""
        if self._explicit_serial:
            serial = self._explicit_serial
            if ":" in serial and serial not in self._list_online_devices():
                self._run([self.adb_bin, "connect", serial], timeout=10.0, check=False)
            if serial not in self._list_online_devices():
                raise AdbError(f"指定的 ADB 设备不在线：{serial}")
            self._active_serial = serial
            return serial

        # 未显式指定 serial 时，优先连 Waydroid，其次回退到唯一在线设备（如 USB 真机）
        ip = self.detect_waydroid_ip()
        if ip:
            wd_serial = f"{ip}:5555"
            if wd_serial not in self._list_online_devices():
                self._run([self.adb_bin, "connect", wd_serial], timeout=10.0, check=False)
            if wd_serial in self._list_online_devices():
                self._active_serial = wd_serial
                return wd_serial

        online = self._list_online_devices()
        if len(online) == 1:
            self._active_serial = online[0]
            return online[0]
        if len(online) > 1:
            raise AdbError(
                f"发现多个在线 ADB 设备 {online}，请设置环境变量 ARKNIGHTS_ADB_SERIAL 指定目标设备"
            )
        raise AdbError("未发现任何在线 ADB 设备，且 Waydroid 未运行或未分配 IP")

    def _adb(self, *args: str, timeout: float = 15.0, check: bool = True) -> subprocess.CompletedProcess[bytes]:
        serial = self._active_serial or self.ensure_connected()
        return self._run([self.adb_bin, "-s", serial, *args], timeout=timeout, check=check)

    def _shell(self, *args: str, timeout: float = 15.0, check: bool = True) -> str:
        proc = self._adb("shell", *args, timeout=timeout, check=check)
        return proc.stdout.decode("utf-8", errors="replace").strip()

    def screencap_png(self) -> bytes:
        self.ensure_connected()
        proc = self._adb("exec-out", "screencap", "-p", timeout=15.0, check=True)
        return clean_png_stream(proc.stdout)

    def tap(self, x: int, y: int) -> None:
        self.ensure_connected()
        self._shell("input", "tap", str(x), str(y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self.ensure_connected()
        self._shell("input", "swipe", str(x1), str(y1), str(x2), str(y2), str(duration_ms))

    def keyevent(self, code: int) -> None:
        self.ensure_connected()
        self._shell("input", "keyevent", str(code))

    def launch_app(self, package_name: str) -> None:
        self.ensure_connected()
        # Android 13 Waydroid 上 monkey 易因无物理按键报 rc=251，优先解析主 Activity 后用 am start
        resolved = self._shell(
            "cmd", "package", "resolve-activity", "--brief", package_name, check=False
        )
        lines = [ln.strip() for ln in resolved.splitlines() if "/" in ln]
        if lines:
            self._shell("am", "start", "-n", lines[-1])
            return
        self._shell(
            "monkey",
            "-p",
            package_name,
            "-c",
            "android.intent.category.LAUNCHER",
            "1",
        )

    def force_stop_app(self, package_name: str) -> None:
        self.ensure_connected()
        self._shell("am", "force-stop", package_name)

    def list_cutout_overlays(self) -> list[tuple[str, bool]]:
        """返回设备上所有 cutout 模拟 overlay 及其启用状态 [(name, enabled), ...]。"""
        out = self._shell("cmd", "overlay", "list", check=False)
        results: list[tuple[str, bool]] = []
        for line in out.splitlines():
            m = re.match(r"^\s*\[(x| )\]\s+(com\.android\.internal\.display\.cutout\.emulation\.\S+)\s*$", line)
            if m:
                results.append((m.group(2), m.group(1) == "x"))
        return results

    def disable_all_cutout_overlays(self) -> list[str]:
        """禁用所有已开启的异形屏模拟 overlay，避免跨 Profile 残留污染。"""
        disabled: list[str] = []
        for name, enabled in self.list_cutout_overlays():
            if enabled:
                self._shell("cmd", "overlay", "disable", name, check=False)
                disabled.append(name)
        return disabled

    def enable_cutout_overlay(self, preferred: str) -> str | None:
        """按首选名启用 cutout overlay；若镜像名称不同则按候选表降级匹配。"""
        available = {name for name, _ in self.list_cutout_overlays()}
        candidates = [preferred] + [c for c in CUTOUT_FALLBACK_CANDIDATES if c != preferred]
        for cand in candidates:
            if not available or cand in available:
                proc = self._adb("shell", "cmd", "overlay", "enable", cand, check=False)
                if proc.returncode == 0:
                    return cand
        # 最后兜底：若镜像里有任何同前缀 overlay，启用第一个
        for name in sorted(available):
            if name.startswith(CUTOUT_OVERLAY_PREFIX):
                self._shell("cmd", "overlay", "enable", name, check=False)
                return name
        return None

    def get_device_info(self) -> DeviceInfo:
        serial = self.ensure_connected()
        wm_size_out = self._shell("wm", "size", check=False)
        size_matches = re.findall(r"(\d+)x(\d+)", wm_size_out)
        screen_size = (int(size_matches[-1][0]), int(size_matches[-1][1])) if size_matches else None

        wm_density_out = self._shell("wm", "density", check=False)
        density_matches = re.findall(r"(\d+)", wm_density_out)
        density = int(density_matches[-1]) if density_matches else None

        focus_out = self._shell("dumpsys", "window", check=False)
        fg = ""
        for line in focus_out.splitlines():
            if "mCurrentFocus=" in line or "mFocusedApp=" in line:
                fg = line.strip()
                if "mCurrentFocus=" in line:
                    break

        active_cutouts = [name for name, enabled in self.list_cutout_overlays() if enabled]
        wd_ip = self.detect_waydroid_ip()
        is_waydroid = bool(wd_ip and serial == f"{wd_ip}:5555")

        return DeviceInfo(
            serial=serial,
            is_waydroid=is_waydroid,
            foreground_window=fg,
            screen_size=screen_size,
            density=density,
            active_cutout_overlays=active_cutouts,
        )

    def _wait_waydroid_boot(self, timeout_sec: float = 45.0) -> str:
        deadline = time.monotonic() + timeout_sec
        last_err = "等待 Waydroid 启动超时"
        while time.monotonic() < deadline:
            ip = self.detect_waydroid_ip()
            if ip:
                serial = f"{ip}:5555"
                self._run([self.adb_bin, "connect", serial], timeout=8.0, check=False)
                if serial in self._list_online_devices():
                    self._active_serial = serial
                    booted = self._shell("getprop", "sys.boot_completed", check=False)
                    if booted.strip() == "1":
                        # 等待桌面窗口完成焦点初始化，避免 am start 抢跑被 QuickstepLauncher 压入后台
                        focus = self._shell("dumpsys", "window", check=False)
                        if any("mCurrentFocus=Window{" in ln for ln in focus.splitlines()):
                            return serial
                        last_err = f"容器已启动 {serial} 但桌面窗口尚未获焦"
                    else:
                        last_err = f"容器已连接 {serial} 但 sys.boot_completed={booted!r}"
            time.sleep(1.5)
        raise AdbError(last_err)

    def apply_profile(
        self,
        profile: CaptureProfile,
        package_name: str,
        launch_game: bool = True,
    ) -> dict[str, object]:
        """切换到目标采集规格（自动清理旧 overlay/DPI、按需重启 Waydroid 并拉起游戏）。"""
        report: dict[str, object] = {
            "profile": profile.name,
            "is_real_phone": profile.is_real_phone,
        }

        if profile.is_real_phone:
            serial = self.ensure_connected()
            report["serial"] = serial
            if launch_game:
                self.launch_app(package_name)
            return report

        # 1. 重启 Waydroid session（彻底清除 B服 SDK 孤儿进程 sm-thread-http2，
        #    并避免游戏运行时在线改 cutout overlay 卡死 InputDispatcher）
        assert profile.width is not None and profile.height is not None
        self._run([self.waydroid_bin, "session", "stop"], timeout=20.0, check=False)
        time.sleep(1.5)

        env = os.environ.copy()
        if self.wayland_display:
            env["WAYLAND_DISPLAY"] = self.wayland_display
        # 使用 show-full-ui 附着到 Wayland（无头 GL Weston 必须创建 Surface 否则应用不获焦）
        subprocess.Popen(
            [self.waydroid_bin, "show-full-ui"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )

        # 2. 轮询等待容器 boot_completed 并重连 ADB
        serial = self._wait_waydroid_boot(timeout_sec=50.0)
        report["serial"] = serial

        # 3. 在拉起游戏前统一清理旧 cutout/DPI，再应用目标分辨率、DPI 与异形屏 overlay
        report["disabled_cutouts"] = self.disable_all_cutout_overlays()
        self._shell("wm", "density", "reset", check=False)
        self._shell("wm", "size", f"{profile.width}x{profile.height}")
        report["applied_size"] = [profile.width, profile.height]

        if profile.density is not None:
            self._shell("wm", "density", str(profile.density))
            report["applied_density"] = profile.density

        if profile.cutout_overlay:
            enabled = self.enable_cutout_overlay(profile.cutout_overlay)
            report["enabled_cutout"] = enabled
        else:
            report["enabled_cutout"] = None

        # 4. 拉起目标包名让 Unity 从干净环境按新分辨率与安全区初始化
        if launch_game:
            time.sleep(1.0)
            self.launch_app(package_name)
            report["launched_package"] = package_name

        return report
