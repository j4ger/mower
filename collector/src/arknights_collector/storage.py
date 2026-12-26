"""极简数据集存储层：单帧复用、原子落盘、启动孤儿清理、data.jsonl 断点续传。"""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .profiles import PROFILES


@dataclass
class ProfileProgress:
    """单个规格的已采集进度统计。"""

    profile: str
    target_valid_frames: int
    valid_frames: int = 0
    total_records: int = 0
    next_frame_index: int = 1
    next_record_seq: int = 1

    @property
    def remaining(self) -> int:
        return max(0, self.target_valid_frames - self.valid_frames)

    @property
    def completed(self) -> bool:
        return self.valid_frames >= self.target_valid_frames


@dataclass
class DatasetSummary:
    """全局数据集统计与断点信息。"""

    data_dir: str
    total_records: int = 0
    total_valid_frames: int = 0
    max_episode: int = 0
    profiles: dict[str, ProfileProgress] = field(default_factory=dict)
    state_counts: dict[str, int] = field(default_factory=dict)
    cleaned_tmp_files: int = 0
    cleaned_orphan_frames: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_dir": self.data_dir,
            "total_records": self.total_records,
            "total_valid_frames": self.total_valid_frames,
            "max_episode": self.max_episode,
            "profiles": {
                name: {
                    "valid_frames": p.valid_frames,
                    "target_valid_frames": p.target_valid_frames,
                    "remaining": p.remaining,
                    "completed": p.completed,
                    "total_records": p.total_records,
                    "next_frame_index": p.next_frame_index,
                }
                for name, p in self.profiles.items()
            },
            "state_counts": dict(sorted(self.state_counts.items())),
            "cleaned_tmp_files": self.cleaned_tmp_files,
            "cleaned_orphan_frames": self.cleaned_orphan_frames,
        }


def _parse_frame_number(rel_path: str) -> int | None:
    """从类似 frames/16x9/000127.png 提取整型序号。"""
    stem = Path(rel_path).stem
    if stem.isdigit():
        return int(stem)
    return None


class DatasetStorage:
    """管理 frames/、data.jsonl 与 .pause 文件。

    严格遵循方案约束：
    - 无独立 session_state.json，一切进度启动时从 data.jsonl 扫描恢复；
    - 图片先写 .tmp 并校验 PNG 完整性再 os.replace 原子落盘；
    - 启动时自动清理残留 .tmp 和未入 data.jsonl 的孤儿 PNG。
    """

    def __init__(self, data_dir: str | Path, cleanup_on_start: bool = True) -> None:
        self.root = Path(data_dir).expanduser().resolve()
        self.frames_dir = self.root / "frames"
        self.log_path = self.root / "data.jsonl"
        self.pause_file = self.root / ".pause"

        self.root.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)

        self._cleaned_tmp = 0
        self._cleaned_orphans = 0
        self._referenced_rel_paths: set[str] = set()
        self._summary = self._scan_and_optionally_clean(cleanup_on_start)
        # 每次新建采集会话自动开启新 episode，确保跨会话/换主题/切规格按 ep 切分验证集不泄漏
        self._active_episode = self._summary.max_episode + 1

    def next_episode(self) -> int:
        self._active_episode = max(self._active_episode, self._summary.max_episode) + 1
        return self._active_episode

    def current_episode(self) -> int:
        return self._active_episode

    def _scan_and_optionally_clean(self, cleanup: bool) -> DatasetSummary:
        profiles: dict[str, ProfileProgress] = {
            name: ProfileProgress(
                profile=name,
                target_valid_frames=cfg.target_valid_frames,
            )
            for name, cfg in PROFILES.items()
        }
        referenced_rel_paths: set[str] = set()
        state_counts: dict[str, int] = {}
        total_records = 0
        total_valid = 0
        max_ep = 0

        if self.log_path.exists():
            with self.log_path.open("r", encoding="utf-8") as fh:
                for line_no, raw in enumerate(fh, start=1):
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(
                            f"data.jsonl 第 {line_no} 行 JSON 损坏，请先人工检查修复：{exc}"
                        ) from exc

                    total_records += 1
                    prof_name = str(rec.get("profile", "16x9"))
                    if prof_name not in profiles:
                        profiles[prof_name] = ProfileProgress(
                            profile=prof_name,
                            target_valid_frames=400,
                        )
                    prog = profiles[prof_name]
                    prog.total_records += 1
                    prog.next_record_seq += 1

                    if rec.get("verified") is True:
                        prog.valid_frames += 1
                        total_valid += 1

                    ep = rec.get("ep")
                    if isinstance(ep, int) and ep > max_ep:
                        max_ep = ep

                    state = rec.get("state")
                    if isinstance(state, str) and state:
                        state_counts[state] = state_counts.get(state, 0) + 1

                    for key in ("img_before", "img_after"):
                        rel = rec.get(key)
                        if isinstance(rel, str) and rel:
                            norm_rel = Path(rel).as_posix()
                            referenced_rel_paths.add(norm_rel)
                            num = _parse_frame_number(norm_rel)
                            if num is not None and num >= prog.next_frame_index:
                                prog.next_frame_index = num + 1

        self._referenced_rel_paths = set(referenced_rel_paths)
        if cleanup:
            self._cleaned_tmp, self._cleaned_orphans = self._cleanup_disk(
                referenced_rel_paths
            )

        return DatasetSummary(
            data_dir=str(self.root),
            total_records=total_records,
            total_valid_frames=total_valid,
            max_episode=max_ep,
            profiles=profiles,
            state_counts=state_counts,
            cleaned_tmp_files=self._cleaned_tmp,
            cleaned_orphan_frames=self._cleaned_orphans,
        )

    def _cleanup_disk(self, referenced_rel_paths: set[str]) -> tuple[int, int]:
        cleaned_tmp = 0
        cleaned_orphans = 0
        if not self.frames_dir.exists():
            return 0, 0

        for path in self.frames_dir.rglob("*"):
            if not path.is_file():
                continue
            if path.name.endswith(".tmp"):
                path.unlink(missing_ok=True)
                cleaned_tmp += 1
            elif path.suffix.lower() == ".png":
                rel = path.relative_to(self.root).as_posix()
                if rel not in referenced_rel_paths:
                    path.unlink(missing_ok=True)
                    cleaned_orphans += 1
        return cleaned_tmp, cleaned_orphans

    def is_paused(self) -> bool:
        return self.pause_file.exists()

    def set_paused(self, paused: bool) -> None:
        if paused:
            self.pause_file.touch(exist_ok=True)
        else:
            self.pause_file.unlink(missing_ok=True)

    def summary(self) -> DatasetSummary:
        return self._summary

    def next_record_id(self, profile: str) -> str:
        prog = self._ensure_profile_progress(profile)
        rec_id = f"{profile}_{prog.next_record_seq:06d}"
        prog.next_record_seq += 1
        return rec_id

    def _ensure_profile_progress(self, profile: str) -> ProfileProgress:
        if profile not in self._summary.profiles:
            target = PROFILES[profile].target_valid_frames if profile in PROFILES else 400
            self._summary.profiles[profile] = ProfileProgress(
                profile=profile,
                target_valid_frames=target,
            )
        return self._summary.profiles[profile]

    def save_frame_atomic(self, profile: str, png_bytes: bytes) -> tuple[str, tuple[int, int]]:
        """校验 PNG 完整后以 .tmp -> os.replace 原子写入磁盘，返回 (相对路径, (W, H))。"""
        # 先在内存中验证 PNG 合法并获取真实尺寸，避免损坏图进入磁盘
        with Image.open(io.BytesIO(png_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(png_bytes)) as img:
            size = (int(img.width), int(img.height))

        prog = self._ensure_profile_progress(profile)
        prof_dir = self.frames_dir / profile
        prof_dir.mkdir(parents=True, exist_ok=True)

        idx = prog.next_frame_index
        prog.next_frame_index += 1

        final_path = prof_dir / f"{idx:06d}.png"
        tmp_path = prof_dir / f"{idx:06d}.png.tmp"

        with tmp_path.open("wb") as fh:
            fh.write(png_bytes)
            fh.flush()
            os.fsync(fh.fileno())

        os.replace(tmp_path, final_path)
        rel_path = final_path.relative_to(self.root).as_posix()
        return rel_path, size

    def delete_unreferenced_frame(self, rel_path: str) -> bool:
        """丢弃尚未写入 data.jsonl 的临时帧，防止切 Profile 时留下孤儿文件。

        为什么必须先核对 _referenced_rel_paths：当某步触发安全拦截时，上一步已落盘的
        img_after 会与当前帧路径相同，若直接删除会破坏已入库记录的图像引用。
        """
        norm_rel = Path(rel_path).as_posix()
        if norm_rel in self._referenced_rel_paths:
            return False
        full = (self.root / rel_path).resolve()
        if self.frames_dir in full.parents and full.exists():
            full.unlink(missing_ok=True)
            return True
        return False

    def append_record(self, record: dict[str, Any]) -> None:
        """单行追加写入 data.jsonl 并强制刷盘，同时更新内存统计。"""
        line = json.dumps(record, ensure_ascii=False)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

        prof_name = str(record.get("profile", "16x9"))
        prog = self._ensure_profile_progress(prof_name)
        prog.total_records += 1
        self._summary.total_records += 1

        ep = record.get("ep")
        if isinstance(ep, int) and ep > self._summary.max_episode:
            self._summary.max_episode = ep

        if record.get("verified") is True:
            prog.valid_frames += 1
            self._summary.total_valid_frames += 1

        state = record.get("state")
        if isinstance(state, str) and state:
            self._summary.state_counts[state] = self._summary.state_counts.get(state, 0) + 1

        for key in ("img_before", "img_after"):
            rel = record.get(key)
            if isinstance(rel, str) and rel:
                self._referenced_rel_paths.add(Path(rel).as_posix())

    def recommend_next_profile(self) -> str | None:
        """按预设顺序返回第一个尚未采满目标有效帧的规格名称。"""
        for name in PROFILES:
            prog = self._summary.profiles.get(name)
            if prog is None or not prog.completed:
                return name
        return None
