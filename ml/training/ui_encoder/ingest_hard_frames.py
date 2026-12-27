#!/usr/bin/env python3
"""将真机/Waydroid 故障落帧或新活动难例一键入库到 `ml/data/arknights_data`。

为什么需要专用难例入库脚本而不是手工改 `data.jsonl`：
- 强制校验每个标签存在于已知规范屏集合（除非显式 `--allow-new-state`），杜绝拼写错位污染监督信号；
- 按图像 SHA-256 自动去重，避免同一失败帧重复灌入造成过拟合；
- 自动生成规范的 `frames/<profile>/hard_<state>_<sha8>.png` 与合法 `data.jsonl` 字段（含 `size`/`ep`/`verified=True`），
  入库后可直接串联 `audit_dataset.py --check --strict` → `build_manifest.py` → `pack_colab_bundle.py`。

用法：
  python ml/training/ui_encoder/ingest_hard_frames.py \\
    --item announcement=/path/to/new_banner.png \\
    --item battle_result_fail=/path/to/fail.png \\
    --profile 20x9_hole \\
    --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = REPO_ROOT / "ml" / "data" / "arknights_data"
DEFAULT_META_PATH = (
    REPO_ROOT / "android" / "app" / "src" / "main" / "assets" / "models" / "ui_encoder" / "model_meta.json"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_known_states(data_root: Path, meta_path: Path) -> set[str]:
    states: set[str] = set()
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        states.update(meta.get("states", []))
    jsonl = data_root / "data.jsonl"
    if jsonl.exists():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                row = json.loads(line)
                if "state" in row:
                    states.add(row["state"])
    return states


def infer_profile(w: int, h: int) -> str:
    ratio = w / max(1, h)
    if ratio < 1.50:
        return "4x3"
    if ratio < 1.95:
        return "16x9"
    if ratio < 2.28:
        return "20x9_hole"
    return "21x9"


def main() -> None:
    ap = argparse.ArgumentParser(description="将真机/Waydroid 难例截图入库到 arknights_data")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="数据集根目录")
    ap.add_argument("--meta-path", type=Path, default=DEFAULT_META_PATH, help="规范屏名基准 model_meta.json")
    ap.add_argument(
        "--item",
        action="append",
        required=True,
        help="难例条目，格式为 <state>=<image_path>（可重复传入多次）",
    )
    ap.add_argument("--profile", type=str, default=None, help="覆盖宽高比档位（默认按分辨率自动推断）")
    ap.add_argument("--goal", type=str, default="hard_frame_ingest", help="记录 goal 字段")
    ap.add_argument("--thought", type=str, default="实机/Waydroid 难例回采入库", help="记录备注")
    ap.add_argument("--allow-new-state", action="store_true", help="允许新增尚未出现在规范表中的状态名")
    ap.add_argument("--dry-run", action="store_true", help="仅校验并预览，不写入任何文件")
    args = ap.parse_args()

    data_root: Path = args.data_root
    jsonl_path = data_root / "data.jsonl"
    known_states = load_known_states(data_root, args.meta_path)

    existing_rows: list[dict] = []
    existing_hashes: set[str] = set()
    max_ep = 0
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            existing_rows.append(row)
            max_ep = max(max_ep, int(row.get("ep", 0)))
            img_rel = row.get("img_before")
            if img_rel:
                img_abs = data_root / img_rel
                if img_abs.exists():
                    existing_hashes.add(sha256_file(img_abs))

    parsed_items: list[tuple[str, Path]] = []
    for raw in args.item:
        if "=" not in raw:
            raise SystemExit(f"无效 --item 参数（须为 state=path）: {raw}")
        st, p_str = raw.split("=", 1)
        st = st.strip()
        img_path = Path(p_str).expanduser().resolve()
        if not img_path.exists():
            raise SystemExit(f"图片不存在: {img_path}")
        if not args.allow_new_state and known_states and st not in known_states:
            raise SystemExit(f"未知状态名 '{st}'（如需新增请加 --allow-new-state）")
        parsed_items.append((st, img_path))

    next_ep = max_ep + 1
    now_ts = int(time.time())
    to_append: list[tuple[dict, Path, Path]] = []

    for idx, (state, src_path) in enumerate(parsed_items):
        digest = sha256_file(src_path)
        if digest in existing_hashes:
            print(f"[SKIP dup] {state} <- {src_path.name} (sha256={digest[:12]})")
            continue
        existing_hashes.add(digest)

        with Image.open(src_path) as im:
            w, h = im.size
        profile = args.profile or infer_profile(w, h)
        rel_path = f"frames/{profile}/hard_{state}_{digest[:8]}.png"
        dst_path = data_root / rel_path
        rec_id = f"hard_{profile}_{digest[:8]}"
        row = {
            "id": rec_id,
            "ep": next_ep + idx,
            "ts": now_ts + idx,
            "profile": profile,
            "size": [w, h],
            "img_before": rel_path,
            "img_after": rel_path,
            "state": state,
            "goal": args.goal,
            "action": {"type": "none", "target": "hard_frame_ingest"},
            "thought": args.thought,
            "expected_next": state,
            "actual_next": state,
            "phash_diff": 0,
            "outcome": "hard_ingest",
            "stable_after": True,
            "verified": True,
        }
        to_append.append((row, src_path, dst_path))

    if args.dry_run:
        print(f"[DRY-RUN] 将入库 {len(to_append)} 条难例（data_root={data_root}）：")
        for row, src, _ in to_append:
            print(f"  + state={row['state']} profile={row['profile']} size={row['size']} ep={row['ep']} <- {src.name}")
        return

    data_root.mkdir(parents=True, exist_ok=True)
    for row, src, dst in to_append:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    with jsonl_path.open("a", encoding="utf-8") as f:
        for row, _, _ in to_append:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"已入库 {len(to_append)} 条难例 -> {jsonl_path}")
    for row, _, dst in to_append:
        print(f"  + {row['state']} ({row['profile']}, {row['size']}) -> {dst.relative_to(data_root)}")


if __name__ == "__main__":
    main()
