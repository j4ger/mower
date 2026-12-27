#!/usr/bin/env python3
"""将 manifest.jsonl 与训练脚本打包为轻量化 Colab 上传包（mower_ui_v1_bundle.tar.gz）。

为什么预缩放至长边 768px 高质量 JPEG（q=95）而不是直接打包 1.9GB 原始无损 PNG：
- MowerUIEncoder 输入为 384×224，长边 768px 仍保留 2× 超采样余量与完整原始宽高比（4:3/16:9/20:9/21:9）；
- 打包体积可从 ~1.6GB 压缩到 ~45–65MB，Colab 上传与解压只需几秒；
- 仅写临时打包目录，绝不改动仓库原始无损 PNG 与 manifest.jsonl。

用法：
  python ml/training/ui_encoder/pack_colab_bundle.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import tempfile
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = REPO_ROOT / "ml" / "data" / "arknights_data"
UI_DIR = REPO_ROOT / "ml" / "training" / "ui_encoder"
DEFAULT_OUT = REPO_ROOT / "ml" / "data" / "mower_ui_v1_2_bundle.tar.gz"
MAX_SIDE = 512
JPEG_QUALITY = 92


def main() -> None:
    parser = argparse.ArgumentParser(description="打包轻量化 Colab 训练上传包")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="输出 tar.gz 路径")
    args = parser.parse_args()
    out_bundle: Path = args.out

    manifest_src = DATA_ROOT / "manifest.jsonl"
    assert manifest_src.exists(), f"Missing {manifest_src}, run build_manifest.py first"
    records = [json.loads(line) for line in manifest_src.open("r", encoding="utf-8") if line.strip()]

    with tempfile.TemporaryDirectory(prefix="mower_bundle_") as td:
        stage = Path(td)
        code_dst = stage / "ui_encoder"
        data_dst = stage / "arknights_data"
        code_dst.mkdir(parents=True)
        data_dst.mkdir(parents=True)

        # 拷贝完整训练、标定与端侧导出代码
        for fn in (
            "augment.py",
            "model.py",
            "train.py",
            "build_manifest.py",
            "calibrate_thresholds.py",
            "export_release_bundle.py",
        ):
            (code_dst / fn).write_bytes((UI_DIR / fn).read_bytes())

        # 按长边 768px 等比缩放为 q=95 JPEG 并同步 manifest 的 img_path / size / sha256
        packed_records: list[dict] = []
        for r in records:
            src_img = DATA_ROOT / r["img_path"]
            rel_jpg = str(Path(r["img_path"]).with_suffix(".jpg"))
            dst_img = data_dst / rel_jpg
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src_img) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                if max(w, h) > MAX_SIDE:
                    scale = MAX_SIDE / float(max(w, h))
                    rgb = rgb.resize(
                        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                        Image.Resampling.LANCZOS,
                    )
                nw, nh = rgb.size
                rgb.save(dst_img, format="JPEG", quality=JPEG_QUALITY)
            nr = dict(r)
            nr["img_path"] = rel_jpg
            nr["size"] = [nw, nh]
            nr["sha256"] = hashlib.sha256(dst_img.read_bytes()).hexdigest()
            packed_records.append(nr)

        with (data_dst / "manifest.jsonl").open("w", encoding="utf-8") as f:
            for nr in packed_records:
                f.write(json.dumps(nr, ensure_ascii=False) + "\n")

        out_bundle.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_bundle, "w:gz") as tf:
            tf.add(code_dst, arcname="ui_encoder")
            tf.add(data_dst, arcname="arknights_data")

    mb = out_bundle.stat().st_size / (1024 * 1024)
    print(f"Packed {len(packed_records)} images + ui_encoder/ -> {out_bundle} ({mb:.2f} MB)")


if __name__ == "__main__":
    main()
