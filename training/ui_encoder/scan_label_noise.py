"""利用已训练的 MowerUIEncoder ONNX 模型对全量 manifest 进行 Leave-One-Episode-Out 脏标签扫描。

扫描四类异常：
  - Rule A: 排除同 episode 后，Top-1 最近邻与 gt_state 不同且 sim >= 0.72
  - Rule B: 排除同 episode 后，同类最近邻 sim < 0.65 且异类最近邻 sim > 0.75
  - Rule C: Head B 高危概率与 gt_danger 差异 >= 0.35（专抓漏标高危页）
  - Rule D: 全量两两比对，异类但 cos_sim >= 0.94 或 pHash 汉明距离 <= 4
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from augment import letterbox_rgb


def compute_dhash(gray: np.ndarray) -> np.ndarray:
    """64-bit 差异哈希，避免引入额外依赖即可快速发现跨类近重复帧。"""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).reshape(-1)


def encode_all(
    data_root: Path,
    manifest: list[dict],
    onnx_path: Path,
    cache_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        if len(z["embs"]) == len(manifest):
            return z["embs"], z["probs"], z["dhashes"]

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    embs, probs, dhashes = [], [], []
    for r in manifest:
        bgr = cv2.imread(str(data_root / r["img_path"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(data_root / r["img_path"])
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        dhashes.append(compute_dhash(gray))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = letterbox_rgb(rgb, 384, 224)
        inp = (x.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        e, p = sess.run(None, {"image": inp})
        embs.append(e[0])
        probs.append(p[0])

    embs_arr = np.stack(embs).astype(np.float32)
    probs_arr = np.stack(probs).astype(np.float32)
    dhash_arr = np.stack(dhashes).astype(np.uint8)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, embs=embs_arr, probs=probs_arr, dhashes=dhash_arr)
    return embs_arr, probs_arr, dhash_arr


def make_contact_sheets(
    suspects: list[dict],
    manifest: list[dict],
    data_root: Path,
    out_dir: Path,
    per_sheet: int = 8,
) -> list[Path]:
    """把每条可疑帧与它的冲突最近邻并排拼成检查图，方便一次性人工核图。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("sheet_*.jpg"):
        old.unlink()

    tile_w, tile_h = 480, 270
    header_h = 44
    row_h = tile_h + header_h
    sheet_paths: list[Path] = []

    def load_tile(img_rel: str) -> np.ndarray:
        bgr = cv2.imread(str(data_root / img_rel), cv2.IMREAD_COLOR)
        if bgr is None:
            return np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        h, w = bgr.shape[:2]
        scale = min(tile_w / w, tile_h / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        y0 = (tile_h - nh) // 2
        x0 = (tile_w - nw) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        return canvas

    for s_idx in range(0, len(suspects), per_sheet):
        chunk = suspects[s_idx : s_idx + per_sheet]
        canvas = np.full((len(chunk) * row_h, tile_w * 2 + 12, 3), 24, dtype=np.uint8)
        for ri, item in enumerate(chunk):
            y = ri * row_h
            q = manifest[item["idx"]]
            nn = manifest[item["nn_idx"]]
            q_tile = load_tile(q["img_path"])
            nn_tile = load_tile(nn["img_path"])
            canvas[y + header_h : y + row_h, 0:tile_w] = q_tile
            canvas[y + header_h : y + row_h, tile_w + 12 : tile_w * 2 + 12] = nn_tile
            rules = ",".join(item["rules"])
            left_txt = f"#{item['rank']} [{rules}] {q['img_path']} (ep={q['ep']} {q['split']}) GT={q['state']} pDng={item['p_dng']:.2f}"
            right_txt = f"NN(sim={item['nn_sim']:.3f} dh={item['nn_dhash']}): {nn['img_path']} (ep={nn['ep']}) ST={nn['state']}"
            cv2.putText(canvas, left_txt[:95], (8, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 230, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, right_txt[:95], (8, y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 255, 150), 1, cv2.LINE_AA)
        p = out_dir / f"sheet_{s_idx // per_sheet + 1:02d}.jpg"
        cv2.imwrite(str(p), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        sheet_paths.append(p)
    return sheet_paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    manifest = [
        json.loads(line)
        for line in (args.data_root / "manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    n = len(manifest)
    embs, probs, dhashes = encode_all(args.data_root, manifest, args.onnx, args.cache)

    sims = embs @ embs.T  # [N, N]
    # 64-bit dHash 汉明距离矩阵
    dhash_dist = np.abs(dhashes[:, None, :].astype(np.int16) - dhashes[None, :, :].astype(np.int16)).sum(axis=2)

    eps = np.array([r["ep"] for r in manifest])
    states = [r["state"] for r in manifest]
    state_counts = defaultdict(int)
    for st in states:
        state_counts[st] += 1

    suspects: list[dict] = []
    conflict_pairs: list[dict] = []

    for i in range(n):
        st_i = states[i]
        ep_i = eps[i]
        # 严格 Leave-One-Episode-Out 掩码：排除同 episode 的连续帧
        diff_ep = eps != ep_i
        same_st_loeo = diff_ep & np.array([s == st_i for s in states])
        other_st_loeo = diff_ep & np.array([s != st_i for s in states])

        # 全局异类（含同 ep，供 Rule D 抓近重复异标）
        other_st_all = np.array([s != st_i for s in states])

        # LOEO 最近邻
        loeo_scores = np.where(diff_ep, sims[i], -2.0)
        nn_idx = int(np.argmax(loeo_scores))
        nn_sim = float(loeo_scores[nn_idx])
        nn_state = states[nn_idx]

        own_sim = float(np.max(sims[i][same_st_loeo])) if np.any(same_st_loeo) else -1.0
        other_scores = np.where(other_st_loeo, sims[i], -2.0)
        best_other_idx = int(np.argmax(other_scores))
        best_other_sim = float(other_scores[best_other_idx])

        p_dng = float(probs[i, 2])
        gt_dng = int(manifest[i]["flags"][2])

        rules: list[str] = []
        ref_idx = nn_idx
        ref_sim = nn_sim

        # Rule A
        if nn_state != st_i and nn_sim >= 0.72:
            rules.append("A_loeo_mismatch")
        # Rule B
        if own_sim >= 0 and own_sim < 0.65 and best_other_sim > 0.75:
            rules.append("B_outlier")
            if "A_loeo_mismatch" not in rules:
                ref_idx = best_other_idx
                ref_sim = best_other_sim
        # Rule C
        if abs(p_dng - gt_dng) >= 0.35:
            rules.append("C_danger_gap")
        # Rule D (异类近重复或极高余弦)
        best_all_other_scores = np.where(other_st_all, sims[i], -2.0)
        d_sim_idx = int(np.argmax(best_all_other_scores))
        d_sim = float(best_all_other_scores[d_sim_idx])
        best_all_other_dh = np.where(other_st_all, dhash_dist[i], 999)
        d_dh_idx = int(np.argmin(best_all_other_dh))
        d_dh = int(best_all_other_dh[d_dh_idx])
        if d_sim >= 0.94 or d_dh <= 4:
            rules.append("D_conflict")
            if not rules[:-1]:
                ref_idx = d_sim_idx if d_sim >= 0.94 else d_dh_idx
                ref_sim = float(sims[i, ref_idx])
            if i < d_sim_idx and d_sim >= 0.94:
                conflict_pairs.append({
                    "a": manifest[i]["img_path"],
                    "a_state": st_i,
                    "a_ep": int(ep_i),
                    "b": manifest[d_sim_idx]["img_path"],
                    "b_state": states[d_sim_idx],
                    "b_ep": int(eps[d_sim_idx]),
                    "sim": round(d_sim, 4),
                    "dhash": int(dhash_dist[i, d_sim_idx]),
                })

        if rules:
            suspects.append({
                "idx": i,
                "img_path": manifest[i]["img_path"],
                "split": manifest[i]["split"],
                "ep": int(ep_i),
                "gt_state": st_i,
                "state_count": state_counts[st_i],
                "rules": rules,
                "nn_idx": ref_idx,
                "nn_img": manifest[ref_idx]["img_path"],
                "nn_state": states[ref_idx],
                "nn_ep": int(eps[ref_idx]),
                "nn_sim": round(ref_sim, 4),
                "nn_dhash": int(dhash_dist[i, ref_idx]),
                "own_loeo_sim": round(own_sim, 4),
                "p_dng": round(p_dng, 4),
                "gt_dng": gt_dng,
            })

    # 优先把高危异常与高相似度冲突排在前面
    suspects.sort(key=lambda x: (0 if "C_danger_gap" in x["rules"] else 1, -x["nn_sim"]))
    for rank, s in enumerate(suspects, 1):
        s["rank"] = rank

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "total_frames": n,
        "suspect_count": len(suspects),
        "conflict_pair_count": len(conflict_pairs),
        "suspects": suspects,
        "conflict_pairs": conflict_pairs,
    }
    (args.out_dir / "noise_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    sheets = make_contact_sheets(suspects, manifest, args.data_root, args.out_dir)

    print(f"Scanned {n} frames -> {len(suspects)} suspects, {len(conflict_pairs)} high-sim cross-class pairs")
    print(f"Contact sheets ({len(sheets)}): {[str(p) for p in sheets]}")
    for s in suspects:
        print(
            f"  #{s['rank']:02d} [{','.join(s['rules'])}] {s['img_path']} (ep={s['ep']} {s['split']}) "
            f"GT={s['gt_state']}(n={s['state_count']}) -> NN={s['nn_state']} ({s['nn_img']} ep={s['nn_ep']}) "
            f"sim={s['nn_sim']:.4f} dh={s['nn_dhash']} own={s['own_loeo_sim']:.3f} pDng={s['p_dng']:.3f}/{s['gt_dng']}"
        )


if __name__ == "__main__":
    main()
