#!/usr/bin/env python3
"""将训练产出的 MowerUIEncoder ONNX 与无损校准原型库导出为端侧发布包。

为什么把 prototypes.json 转成紧凑二进制 prototypes.bin：
- JSON 文本体积 ~1.3–1.8 MB，Android 冷启动解析慢且占堆内存；
- 裸 FP32 小端二进制（magic=MWPR v1）仅 ~220 KB，Rust 侧可直接零拷贝/线性读入，
  同时通过 model_meta.json 绑定 states 索引表与双文件 SHA-256 校验，杜绝模型与原型库错配。

二进制格式（Little-Endian）：
  Header (20 bytes):
    magic:        4 bytes = b"MWPR"
    version:      u32 = 1
    dim:          u32 = 256
    num_states:   u32
    total_protos: u32
  Records (total_protos × (4 + dim * 4) bytes):
    state_idx:    u16
    reserved:     u16 = 0
    vector:       [f32; dim]  (L2 unit-normalized)

用法：
  python training/ui_encoder/export_release_bundle.py \
    --run-dir training/runs/colab_v1_1/mobilenetv4_conv_small \
    --out-dir android/app/src/main/assets/models/ui_encoder
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

import numpy as np

MAGIC = b"MWPR"
FORMAT_VERSION = 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_prototypes_bin(
    proto_bank: dict[str, list[list[float]]],
    out_path: Path,
) -> tuple[list[str], int, int]:
    states = sorted(proto_bank.keys())
    records: list[tuple[int, np.ndarray]] = []
    dim = 0

    for st_idx, st in enumerate(states):
        for vec in proto_bank[st]:
            arr = np.asarray(vec, dtype=np.float32)
            if arr.ndim != 1:
                raise ValueError(f"Invalid prototype vector shape for {st}: {arr.shape}")
            if dim == 0:
                dim = int(arr.shape[0])
            elif arr.shape[0] != dim:
                raise ValueError(f"Dimension mismatch for {st}: {arr.shape[0]} != {dim}")
            norm = float(np.linalg.norm(arr))
            if norm < 1e-6:
                raise ValueError(f"Zero-norm prototype vector for {st}")
            arr = (arr / norm).astype("<f4", copy=False)
            records.append((st_idx, arr))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<4sIIII", MAGIC, FORMAT_VERSION, dim, len(states), len(records)))
        for st_idx, arr in records:
            f.write(struct.pack("<HH", st_idx, 0))
            f.write(arr.tobytes())

    # 回读校验，确保字节序与范数 100% 精确
    raw = out_path.read_bytes()
    magic, ver, r_dim, r_states, r_total = struct.unpack_from("<4sIIII", raw, 0)
    assert (magic, ver, r_dim, r_states, r_total) == (MAGIC, FORMAT_VERSION, dim, len(states), len(records))
    expected_bytes = 20 + len(records) * (4 + dim * 4)
    assert len(raw) == expected_bytes, f"Unexpected size: {len(raw)} != {expected_bytes}"
    offset = 20
    for st_idx, arr in records:
        got_idx, got_res = struct.unpack_from("<HH", raw, offset)
        assert got_idx == st_idx and got_res == 0
        got_vec = np.frombuffer(raw, dtype="<f4", count=dim, offset=offset + 4)
        assert np.allclose(got_vec, arr, atol=0.0)
        offset += 4 + dim * 4

    return states, dim, len(records)


def main() -> None:
    ap = argparse.ArgumentParser(description="导出端侧 ONNX + prototypes.bin + model_meta.json")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-version", type=str, default="v1.1")
    args = ap.parse_args()

    onnx_src = args.run_dir / "mower_ui_encoder_fp32.onnx"
    proto_src = args.run_dir / "prototypes_onnx_lossless.json"
    if not proto_src.exists():
        proto_src = args.run_dir / "prototypes.json"
    summary_src = args.run_dir / "summary.json"

    for p in (onnx_src, proto_src, summary_src):
        if not p.exists():
            raise FileNotFoundError(f"Missing required artifact: {p}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_dst = args.out_dir / "mower_ui_encoder_fp32.onnx"
    proto_dst = args.out_dir / "prototypes.bin"
    meta_dst = args.out_dir / "model_meta.json"

    shutil.copy2(onnx_src, onnx_dst)
    proto_bank = json.loads(proto_src.read_text(encoding="utf-8"))
    summary = json.loads(summary_src.read_text(encoding="utf-8"))

    states, dim, total_protos = pack_prototypes_bin(proto_bank, proto_dst)
    danger_states = [st for st in states if st.startswith("danger_")]

    meta = {
        "schema_version": 1,
        "model_version": args.model_version,
        "backbone": summary.get("backbone", "mobilenetv4_conv_small"),
        "params_m": summary.get("params_m"),
        "input": {
            "name": "image",
            "layout": "NCHW",
            "dtype": "float32",
            "width": 384,
            "height": 224,
            "color": "RGB",
            "value_range": [0.0, 1.0],
            "letterbox_pad_rgb": [0, 0, 0],
            "norm_baked_in_onnx": True,
        },
        "outputs": {
            "embedding": {"name": "embedding", "dim": dim, "l2_normalized": True},
            "flags": {
                "name": "flags",
                "sigmoid_baked_in_onnx": True,
                "names": [
                    "is_modal_overlay",
                    "is_loading_trans",
                    "is_danger_or_pay",
                    "has_back_bar",
                ],
            },
        },
        "thresholds": {
            "min_sim_accept": 0.74,
            "danger_prob_veto": 0.50,
            "note": "暂定 Waydroid 域内基线阈值（core_sim_p05=0.7902, wrong_sim_p95=0.6998），真机 610x1328 + OOD 盲测后再最终锁定",
        },
        "files": {
            "onnx": {
                "filename": onnx_dst.name,
                "bytes": onnx_dst.stat().st_size,
                "sha256": sha256_file(onnx_dst),
            },
            "prototypes": {
                "filename": proto_dst.name,
                "format": "MWPR_v1_le_f32",
                "bytes": proto_dst.stat().st_size,
                "sha256": sha256_file(proto_dst),
                "num_states": len(states),
                "total_protos": total_protos,
            },
        },
        "states": states,
        "danger_states": danger_states,
    }
    meta_dst.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Exported release bundle -> {args.out_dir}")
    print(f"  ONNX:       {onnx_dst.stat().st_size / (1024 * 1024):.2f} MB (sha256={meta['files']['onnx']['sha256'][:12]})")
    print(f"  Prototypes: {proto_dst.stat().st_size / 1024:.1f} KB ({len(states)} states, {total_protos} protos, dim={dim})")
    print(f"  Meta:       {meta_dst}")


if __name__ == "__main__":
    main()
