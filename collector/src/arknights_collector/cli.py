"""采集工具轻量 CLI：检查环境、查看进度、切换 Profile、手动抓稳态截图。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .adb import AdbController
from .engine import CollectorEngine
from .mcp_server import DEFAULT_DATA_DIR
from .profiles import DEFAULT_PACKAGE_NAME, PROFILES
from .storage import DatasetStorage


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="arknights-collector",
        description="明日方舟（B服）视觉数据采集辅助 CLI",
    )
    p.add_argument(
        "--data-dir",
        default=os.environ.get("ARKNIGHTS_DATA_DIR", str(DEFAULT_DATA_DIR)),
        help="数据集根目录（默认 training/data/arknights_data）",
    )
    p.add_argument(
        "--serial",
        default=os.environ.get("ARKNIGHTS_ADB_SERIAL"),
        help="显式指定 ADB serial（如 192.168.240.112:5555 或真机序列号）",
    )
    p.add_argument(
        "--package",
        default=os.environ.get("ARKNIGHTS_PACKAGE", DEFAULT_PACKAGE_NAME),
        help=f"目标游戏包名（默认 {DEFAULT_PACKAGE_NAME}）",
    )

    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats", help="查看当前 data.jsonl 进度与 state 分布（并执行启动自检清理）")
    sub.add_parser("doctor", help="检查 Waydroid / ADB 连接、分辨率、DPI 与 cutout overlay 列表")

    sp_sw = sub.add_parser("switch", help="切换到指定采集 Profile")
    sp_sw.add_argument("profile", choices=list(PROFILES.keys()))
    sp_sw.add_argument("--no-launch", action="store_true", help="切换后不自动拉起游戏")

    sp_cap = sub.add_parser("snap", help="抓取一张稳态无损 PNG 到指定路径用于验收")
    sp_cap.add_argument("-o", "--output", default="snap.png", help="输出 PNG 路径")

    sp_pause = sub.add_parser("pause", help="开启/解除 .pause 软暂停")
    sp_pause.add_argument("mode", choices=["on", "off"])
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    data_dir = Path(args.data_dir)

    if args.cmd == "stats":
        storage = DatasetStorage(data_dir=data_dir, cleanup_on_start=True)
        out = storage.summary().to_dict()
        out["recommended_next_profile"] = storage.recommend_next_profile()
        out["paused"] = storage.is_paused()
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "pause":
        storage = DatasetStorage(data_dir=data_dir, cleanup_on_start=False)
        storage.set_paused(args.mode == "on")
        print(json.dumps({"paused": storage.is_paused(), "file": str(storage.pause_file)}, ensure_ascii=False))
        return 0

    device = AdbController(serial=args.serial)

    if args.cmd == "doctor":
        info = device.get_device_info()
        overlays = device.list_cutout_overlays()
        print(
            json.dumps(
                {
                    "device": info.__dict__,
                    "available_cutout_overlays": [
                        {"name": n, "enabled": en} for n, en in overlays
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.cmd == "switch":
        storage = DatasetStorage(data_dir=data_dir, cleanup_on_start=True)
        engine = CollectorEngine(device=device, storage=storage, package_name=args.package)
        res = engine.switch_profile(args.profile, launch_game=not args.no_launch)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "snap":
        png = device.screencap_png()
        out_path = Path(args.output)
        out_path.write_bytes(png)
        print(f"已保存稳态原始截图：{out_path.resolve()}（{len(png)} bytes）")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
