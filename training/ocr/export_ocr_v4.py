#!/usr/bin/env python3
"""导出并校验 PP-OCRv4_mobile 离线资产（det + rec + dict + ocr_meta.json）。

职责：
1. 从本地 rapidocr 缓存定位 `ch_PP-OCRv4_det_mobile.onnx` 与 `ch_PP-OCRv4_rec_mobile.onnx`
   并拷贝到 `app/src/main/assets/models/ocr/`；
2. 从 `ch_PP-OCRv4_rec_mobile.onnx` 的 ONNX metadata `character` 提取 `ppocr_keys_v1.txt`，
   末尾追加空格字符 `" "`（对齐 PaddleOCR `use_space_char=True`：index 0 为 CTC blank，
   index 1..=6624 一一对应文件第 1..=6624 行，总类数 6625 == softmax 输出维）；
3. 写出 `ocr_meta.json`（含文件名、字节数、SHA-256、词表长度、通道序与归一化参数）；
4. 用原生 `onnxruntime` 在真实截图上与 `rapidocr` 逐框对拍，同时验证 BGR vs RGB 通道序、
   `rec-only` 理智 ROI、以及纯连通域 `det + rec` 端到端召回。

用法：
  python training/ocr/export_ocr_v4.py
  python training/ocr/export_ocr_v4.py --src-dir /path/to/rapidocr/models
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

DET_NAME = "ch_PP-OCRv4_det_mobile.onnx"
REC_NAME = "ch_PP-OCRv4_rec_mobile.onnx"
DICT_NAME = "ppocr_keys_v1.txt"
META_NAME = "ocr_meta.json"

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "app/src/main/assets/models/ocr"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_source_models(explicit_dir: Path | None) -> tuple[Path, Path]:
    candidates: list[Path] = []
    if explicit_dir is not None:
        candidates.append(explicit_dir)

    try:
        import rapidocr

        candidates.append(Path(rapidocr.__file__).resolve().parent / "models")
    except Exception:
        pass

    # 兼容跨 worktree 的本地缓存（避免离线环境下重复下载）
    sailfish_site = Path("/home/j4ger/orca/workspaces/mower/sailfish/training/.venv/lib")
    if sailfish_site.exists():
        for p in sorted(sailfish_site.glob("python*/site-packages/rapidocr/models")):
            candidates.append(p)

    local_site = REPO_ROOT / "training/.venv/lib"
    if local_site.exists():
        for p in sorted(local_site.glob("python*/site-packages/rapidocr/models")):
            candidates.append(p)

    cache_dir = Path.home() / ".cache"
    if cache_dir.exists():
        for det_hit in cache_dir.rglob(DET_NAME):
            candidates.append(det_hit.parent)

    for d in candidates:
        det_p = d / DET_NAME
        rec_p = d / REC_NAME
        if det_p.is_file() and rec_p.is_file():
            return det_p, rec_p

    searched = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"未找到 {DET_NAME} 与 {REC_NAME}，已搜索：\n  {searched}"
    )


def extract_dict(rec_onnx: Path, dict_out: Path) -> tuple[list[str], int]:
    """从 rec ONNX metadata 提取字符表，并对齐 softmax 输出类数（blank=0, 1..N）。"""
    sess = ort.InferenceSession(str(rec_onnx), providers=["CPUExecutionProvider"])
    out_shape = sess.get_outputs()[0].shape
    num_classes = int(out_shape[-1])
    meta_map = sess.get_modelmeta().custom_metadata_map
    if "character" not in meta_map:
        raise RuntimeError(f"{rec_onnx} 缺少 ONNX metadata 'character' 字段")

    raw_chars = meta_map["character"].splitlines()
    if any(len(ch) == 0 for ch in raw_chars):
        raise RuntimeError("ONNX metadata 'character' 包含空行")

    # PaddleOCR ch_PP-OCRv4_rec 训练时启用 use_space_char=True：
    # index 0 = CTC blank, 1..=len(raw_chars) = raw_chars, last = " "
    chars = list(raw_chars)
    includes_trailing_space = False
    if 1 + len(chars) + 1 == num_classes:
        chars.append(" ")
        includes_trailing_space = True
    elif 1 + len(chars) != num_classes:
        raise RuntimeError(
            f"词表长度与模型输出维度不匹配: raw={len(raw_chars)}, num_classes={num_classes}"
        )

    dict_out.write_text("\n".join(chars) + "\n", encoding="utf-8", newline="\n")
    # 立即回读校验：必须只剥离 \r\n，绝不能把末尾空格 " " strip 掉
    reloaded = [line.rstrip("\r") for line in dict_out.read_text(encoding="utf-8").split("\n")]
    if reloaded and reloaded[-1] == "":
        reloaded.pop()
    assert reloaded == chars, "回读 ppocr_keys_v1.txt 与写入内容不一致"
    assert 1 + len(reloaded) == num_classes
    if includes_trailing_space:
        assert reloaded[-1] == " "
    return chars, num_classes


def load_dict_file(dict_path: Path) -> list[str]:
    lines = [line.rstrip("\r") for line in dict_path.read_text(encoding="utf-8").split("\n")]
    if lines and lines[-1] == "":
        lines.pop()
    return [""] + lines  # index 0 = blank, index 1..N = dict lines


def ctc_greedy_decode(logits: np.ndarray, vocab: list[str]) -> tuple[str, float]:
    probs = logits[0]
    idxs = probs.argmax(axis=1)
    maxp = probs.max(axis=1)
    chars: list[str] = []
    confs: list[float] = []
    prev = -1
    for idx, p in zip(idxs, maxp):
        idx_i = int(idx)
        if idx_i != prev and idx_i != 0:
            chars.append(vocab[idx_i])
            confs.append(float(p))
        prev = idx_i
    score = sum(confs) / len(confs) if confs else 0.0
    return "".join(chars), score


def rec_infer_crop(
    rec_sess: ort.InferenceSession,
    vocab: list[str],
    crop_bgr: np.ndarray,
    color: str = "BGR",
    use_bucket: bool = False,
) -> tuple[str, float]:
    img = crop_bgr if color == "BGR" else cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    target_h = 48
    if use_bucket:
        raw_w = int(math.ceil(target_h * w / float(h)))
        bucket_w = 48 if raw_w <= 48 else min(320, max(48, ((raw_w + 31) // 32) * 32))
        resized_w = min(bucket_w, max(1, raw_w))
    else:
        max_wh = max(320.0 / 48.0, w / float(h))
        bucket_w = int(target_h * max_wh)
        resized_w = min(bucket_w, max(1, int(math.ceil(target_h * w / float(h)))))

    resized = cv2.resize(img, (resized_w, target_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    arr = (resized.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
    padded = np.zeros((3, target_h, bucket_w), dtype=np.float32)
    padded[:, :, :resized_w] = arr
    logits = rec_sess.run(None, {"x": padded[None]})[0]
    return ctc_greedy_decode(logits, vocab)


def det_and_rec_e2e(
    det_sess: ort.InferenceSession,
    rec_sess: ort.InferenceSession,
    vocab: list[str],
    img_bgr: np.ndarray,
    max_side: int = 960,
    thresh: float = 0.3,
    box_thresh: float = 0.5,
    unclip_ratio: float = 1.6,
) -> list[tuple[str, float, tuple[float, float, float, float]]]:
    """与 mower-core/src/ocr.rs 完全同构的纯连通域 det + 桶对齐 rec 管线。"""
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    det_h = max(32, int(round((h * scale) / 32.0)) * 32)
    det_w = max(32, int(round((w * scale) / 32.0)) * 32)
    resized = cv2.resize(img_bgr, (det_w, det_h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = ((resized - mean) / std).transpose(2, 0, 1)[None]
    pmap = det_sess.run(None, {"x": inp})[0][0, 0]

    binary = (pmap > thresh).astype(np.uint8)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
    out: list[tuple[str, float, tuple[float, float, float, float]]] = []
    for lid in range(1, n_labels):
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        if bw < 3 or bh < 3:
            continue
        score_map = float(pmap[by : by + bh, bx : bx + bw].mean())
        if score_map < box_thresh:
            continue
        d = (bw * bh) * unclip_ratio / (2.0 * (bw + bh))
        x0 = max(0, int(round((bx - d) / det_w * w)))
        y0 = max(0, int(round((by - d) / det_h * h)))
        x1 = min(w, int(round((bx + bw + d) / det_w * w)))
        y1 = min(h, int(round((by + bh + d) / det_h * h)))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        txt, sc = rec_infer_crop(rec_sess, vocab, img_bgr[y0:y1, x0:x1], color="BGR", use_bucket=True)
        if txt.strip() and sc >= 0.5:
            out.append((txt, sc, (x0 / w, y0 / h, x1 / w, y1 / h)))
    return out


def verify_exported_assets(out_dir: Path) -> None:
    from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

    det_path = out_dir / DET_NAME
    rec_path = out_dir / REC_NAME
    dict_path = out_dir / DICT_NAME

    det_sess = ort.InferenceSession(str(det_path), providers=["CPUExecutionProvider"])
    rec_sess = ort.InferenceSession(str(rec_path), providers=["CPUExecutionProvider"])
    vocab = load_dict_file(dict_path)

    ocr = RapidOCR(
        params={
            "Global.use_cls": False,
            "Global.use_preprocess_img": False,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.lang_type": LangDet.CH,
            "Det.model_type": ModelType.MOBILE,
            "Det.ocr_version": OCRVersion.PPOCRV4,
            "Det.model_path": str(det_path),
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.lang_type": LangRec.CH,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.ocr_version": OCRVersion.PPOCRV4,
            "Rec.model_path": str(rec_path),
        }
    )

    test_images = [
        (
            REPO_ROOT / "training/data/raw/tour_bf_autodeploy_on_001715.png",
            ["28/210", "1-7", "开始行动", "代理指挥", "暴君"],
            ([0.905, 0.028, 0.982, 0.085], "28/210"),
        ),
        (
            REPO_ROOT / "training/data/raw/tour_bf_chapter_map_000551.png",
            ["0-1", "0-2", "TR-1", "TR-2", "当前进度"],
            None,
        ),
    ]

    total_crops = 0
    bgr_exact = 0
    rgb_exact = 0
    max_diff_bgr = 0.0
    max_diff_rgb = 0.0

    print("\n=== Python ORT vs RapidOCR 对拍校验 ===")
    for img_path, expected_tokens, sanity_roi in test_images:
        if not img_path.is_file():
            raise FileNotFoundError(f"缺少验证截图: {img_path}")
        img_bgr = cv2.imread(str(img_path))
        assert img_bgr is not None, f"无法读取截图: {img_path}"
        h, w = img_bgr.shape[:2]

        res = ocr(img_bgr)
        assert res.boxes is not None and len(res.boxes) > 0
        img_checked = 0
        img_bgr_ok = 0
        img_rgb_ok = 0
        for box in res.boxes:
            xs, ys = box[:, 0], box[:, 1]
            x0, x1 = max(0, int(xs.min())), min(w, int(xs.max()))
            y0, y1 = max(0, int(ys.min())), min(h, int(ys.max()))
            crop = img_bgr[y0:y1, x0:x1]
            if crop.shape[0] <= 2 or crop.shape[1] <= 2 or crop.shape[0] > crop.shape[1]:
                continue
            img_checked += 1
            total_crops += 1
            r_out = ocr.recognize_txt([crop])
            r_txt, r_sc = r_out.txts[0], float(r_out.scores[0])

            t_bgr, s_bgr = rec_infer_crop(rec_sess, vocab, crop, color="BGR", use_bucket=False)
            t_rgb, s_rgb = rec_infer_crop(rec_sess, vocab, crop, color="RGB", use_bucket=False)
            if t_bgr == r_txt:
                img_bgr_ok += 1
                bgr_exact += 1
            if t_rgb == r_txt:
                img_rgb_ok += 1
                rgb_exact += 1
            max_diff_bgr = max(max_diff_bgr, abs(s_bgr - r_sc))
            max_diff_rgb = max(max_diff_rgb, abs(s_rgb - r_sc))

        print(
            f"[rec-parity] {img_path.name} ({w}x{h}, {img_checked} crops): "
            f"BGR={img_bgr_ok}/{img_checked} | RGB={img_rgb_ok}/{img_checked}"
        )

        # 验证 rec-only ROI（桶对齐）
        if sanity_roi is not None:
            roi, exp_txt = sanity_roi
            rx0, ry0 = int(math.floor(roi[0] * w)), int(math.floor(roi[1] * h))
            rx1, ry1 = int(math.ceil(roi[2] * w)), int(math.ceil(roi[3] * h))
            txt, sc = rec_infer_crop(rec_sess, vocab, img_bgr[ry0:ry1, rx0:rx1], color="BGR", use_bucket=True)
            print(f"[rec-roi]    {img_path.name} sanity ROI -> {txt!r} (score={sc:.4f}, expected={exp_txt!r})")
            assert txt == exp_txt, f"理智 ROI 识别不一致: got={txt!r}, expected={exp_txt!r}"

        # 验证纯连通域 det + 桶对齐 rec 端到端召回
        e2e = det_and_rec_e2e(det_sess, rec_sess, vocab, img_bgr)
        txts = [t for t, _, _ in e2e]
        missing = [tok for tok in expected_tokens if tok not in txts]
        print(
            f"[det+rec]    {img_path.name}: {len(e2e)} boxes, "
            f"exact_hits={len(expected_tokens) - len(missing)}/{len(expected_tokens)}, missing={missing}"
        )
        assert not missing, f"端到端 det+rec 漏检关键字段: {missing}, got={txts}"

    print(
        f"\n[SUMMARY] 总计 {total_crops} 裁剪框: "
        f"BGR 精确一致 {bgr_exact}/{total_crops} (max_score_diff={max_diff_bgr:.7f}) vs "
        f"RGB {rgb_exact}/{total_crops} (max_score_diff={max_diff_rgb:.7f})"
    )
    assert bgr_exact == total_crops, f"BGR 与 RapidOCR 未达 100% 一致: {bgr_exact}/{total_crops}"
    assert max_diff_bgr < 1e-4, f"BGR 置信度误差偏大: {max_diff_bgr}"


def main() -> int:
    parser = argparse.ArgumentParser(description="导出并校验 PP-OCRv4_mobile 资产")
    parser.add_argument("--src-dir", type=Path, default=None, help="源 ONNX 模型目录（可选）")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="输出资产目录")
    parser.add_argument("--skip-verify", action="store_true", help="跳过 Python ORT 对拍校验")
    args = parser.parse_args()

    src_det, src_rec = find_source_models(args.src_dir)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    dst_det = out_dir / DET_NAME
    dst_rec = out_dir / REC_NAME
    dst_dict = out_dir / DICT_NAME
    dst_meta = out_dir / META_NAME

    if src_det.resolve() != dst_det.resolve():
        shutil.copy2(src_det, dst_det)
    if src_rec.resolve() != dst_rec.resolve():
        shutil.copy2(src_rec, dst_rec)

    chars, num_classes = extract_dict(dst_rec, dst_dict)

    det_sess = ort.InferenceSession(str(dst_det), providers=["CPUExecutionProvider"])
    rec_sess = ort.InferenceSession(str(dst_rec), providers=["CPUExecutionProvider"])

    meta = {
        "schema_version": 1,
        "model_version": "PP-OCRv4_mobile",
        "files": {
            "det": {
                "filename": DET_NAME,
                "bytes": dst_det.stat().st_size,
                "sha256": sha256_file(dst_det),
                "input_name": det_sess.get_inputs()[0].name,
                "output_name": det_sess.get_outputs()[0].name,
                "color": "BGR",
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "thresh": 0.3,
                "box_thresh": 0.5,
                "unclip_ratio": 1.6,
            },
            "rec": {
                "filename": REC_NAME,
                "bytes": dst_rec.stat().st_size,
                "sha256": sha256_file(dst_rec),
                "input_name": rec_sess.get_inputs()[0].name,
                "output_name": rec_sess.get_outputs()[0].name,
                "color": "BGR",
                "input_height": 48,
                "width_bucket_step": 32,
                "width_bucket_min": 48,
                "width_bucket_max": 320,
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
                "num_classes": num_classes,
            },
            "dict": {
                "filename": DICT_NAME,
                "bytes": dst_dict.stat().st_size,
                "sha256": sha256_file(dst_dict),
                "length": len(chars),
                "blank_index": 0,
                "space_index": len(chars) if chars[-1] == " " else None,
                "includes_trailing_space": chars[-1] == " ",
            },
        },
    }
    dst_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== 导出完成 ===")
    for k, info in meta["files"].items():
        print(f"  {k:4s}: {out_dir / info['filename']}  ({info['bytes']} B, sha256={info['sha256']})")
    print(f"  meta: {dst_meta}  (dict_len={len(chars)}, num_classes={num_classes})")

    if not args.skip_verify:
        verify_exported_assets(out_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())
