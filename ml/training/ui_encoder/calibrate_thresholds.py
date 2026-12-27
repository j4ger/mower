#!/usr/bin/env python3
"""MowerUIEncoder Per-Class 阈值与安全红线帕累托标定器（v1.2）。

为什么需要 Per-Class 阈值 + 安全红线帕累托标定：
- 活动公告（`announcement`）、战斗失败（`battle_result_fail`）等高变动画面在跨活动/跨关卡时余弦
  相似度天然低于静态设置页，但次优间隔（margin）依然清晰；
- 反之，`mall_credit` / `mall_credit_buy_popup` 与 `danger_mall_*` 界面结构接近，必须采用更严格
  的相似度与低高危概率门控，绝不允许高危采购页误判为安全信用商店；
- 本标定器与 `core/src/perception/ui_encoder.rs` 的双头判定逻辑 100% 逐分支对齐，自动搜索满足：
    1) 所有 `danger_*` 在 Head A / Head B 联合门控下 **FN = 0**；
    2) `mall_credit*` 与 `danger_mall_*` 之间 **零混淆**；
    3) 宁停不乱点（极低错接率 FAR）前提下最大化合法界面召回率
  的全局阈值与 `state_thresholds` 覆写表，并输出可直接合入 `model_meta.json` 的 JSON 及 Markdown 评估报告。

用法：
  # 方式 1：对训练产物目录（run_dir）离线标定（无需 GPU）
  python ml/training/ui_encoder/calibrate_thresholds.py \\
    --run-dir ml/training/runs/ui_encoder_v1_2/mobilenetv4_conv_small \\
    --out-dir ml/training/runs/ui_encoder_v1_2/mobilenetv4_conv_small

  # 方式 2：叠加额外标注难例（支持重复 --hard-item state=path）
  python ml/training/ui_encoder/calibrate_thresholds.py \\
    --run-dir ml/training/runs/ui_encoder_v1_2/mobilenetv4_conv_small \\
    --hard-item announcement=/path/to/new_event.png \\
    --hard-item battle_result_fail=/path/to/fail_screen.png

  # 方式 3：直接对已发布端侧目录（model_meta.json + prototypes.bin + ONNX）+ manifest 标定
  python ml/training/ui_encoder/calibrate_thresholds.py \\
    --model-dir android/app/src/main/assets/models/ui_encoder \\
    --data-root ml/data/arknights_data \\
    --out-dir /tmp/mower_v1_1_calib
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from augment import CONTENT_VOLATILE_STATES, TARGET_H, TARGET_W, letterbox_rgb

# 与高危页结构邻近的安全界面：必须收紧门控，严防高危页误穿透
DANGER_ADJACENT_SAFE_STATES: frozenset[str] = frozenset(
    {
        "mall_credit",
        "mall_credit_buy_popup",
        "sanity_refill_potion",
    }
)

MALL_CREDIT_STATES: frozenset[str] = frozenset(
    {
        "mall_credit",
        "mall_credit_buy_popup",
    }
)

# v1.1 生产基线默认阈值（用于标定前后对比）
BASELINE_THRESHOLDS: dict[str, float] = {
    "min_sim_accept": 0.74,
    "danger_prob_veto": 0.50,
    "domain_shift_min_sim": 0.63,
    "domain_shift_min_margin": 0.18,
    "domain_shift_max_danger_prob": 0.25,
}


def unwrap_proto_bank(raw_obj: dict[str, Any]) -> dict[str, list[list[float]]]:
    """兼容 train.py 的包装格式 `{"prototypes": {...}}` 与纯 `{state: [[...]]}` 格式。"""
    if "prototypes" in raw_obj and isinstance(raw_obj["prototypes"], dict):
        return raw_obj["prototypes"]
    return raw_obj


def load_prototypes_bin(meta_path: Path, proto_bin_path: Path) -> dict[str, list[list[float]]]:
    """按 MWPR v1 格式读取端侧 prototypes.bin，与 `core/src/perception/ui_encoder.rs` 逐字节对齐。"""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    states: list[str] = meta["states"]
    raw = proto_bin_path.read_bytes()
    magic, ver, dim, num_states, total_protos = struct.unpack_from("<4sIIII", raw, 0)
    if magic != b"MWPR" or ver != 1:
        raise ValueError(f"Unsupported prototypes.bin header: magic={magic!r}, ver={ver}")
    if num_states != len(states):
        raise ValueError(f"State count mismatch: bin={num_states} vs meta={len(states)}")

    bank: dict[str, list[list[float]]] = {st: [] for st in states}
    off = 20
    rec_bytes = 4 + dim * 4
    for _ in range(total_protos):
        st_idx, _ = struct.unpack_from("<HH", raw, off)
        vec = np.frombuffer(raw, dtype="<f4", count=dim, offset=off + 4).copy()
        bank[states[st_idx]].append(vec.tolist())
        off += rec_bytes
    return bank


def build_state_sim_matrix(
    embs: np.ndarray,
    proto_bank: dict[str, list[list[float]]],
) -> tuple[list[str], np.ndarray]:
    """计算 [N, num_states] 每状态最大原型余弦相似度矩阵（与 Rust PrototypeBank::match_embedding 一致）。"""
    states = sorted(proto_bank.keys())
    n = len(embs)
    if n == 0:
        return states, np.zeros((0, len(states)), dtype=np.float32)

    # 保险起见做 L2 归一化
    norms = np.linalg.norm(embs, axis=1, keepdims=True).clip(min=1e-8)
    embs_u = (embs / norms).astype(np.float32, copy=False)

    state_sims = np.full((n, len(states)), -np.inf, dtype=np.float32)
    for si, st in enumerate(states):
        vecs = proto_bank[st]
        if not vecs:
            continue
        p = np.asarray(vecs, dtype=np.float32)
        p_norm = np.linalg.norm(p, axis=1, keepdims=True).clip(min=1e-8)
        p = p / p_norm
        dots = embs_u @ p.T  # [N, K]
        state_sims[:, si] = dots.max(axis=1)
    return states, state_sims


def encode_images_with_onnx(
    onnx_path: Path,
    img_paths: list[Path],
) -> tuple[np.ndarray, np.ndarray]:
    """用 ONNX Runtime 提取图像的 L2 embedding 与 Head B 四维概率（预处理与 Rust 端一致）。"""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    embs: list[np.ndarray] = []
    flags: list[np.ndarray] = []
    for p in img_paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"无法读取图像: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lb = letterbox_rgb(rgb, TARGET_W, TARGET_H, pad_color=(0, 0, 0), jitter_ratio=False)
        inp = (lb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        e, f = sess.run(None, {"image": inp})
        ev = e[0].astype(np.float32)
        ev = ev / max(float(np.linalg.norm(ev)), 1e-8)
        embs.append(ev)
        flags.append(f[0].astype(np.float32))
    return np.stack(embs, axis=0), np.stack(flags, axis=0)


def _predict_single(
    raw_state: str,
    sim1: float,
    sim2: float,
    p_dng: float,
    global_th: dict[str, float],
    state_overrides: dict[str, dict[str, Any]] | None = None,
) -> tuple[str | None, bool]:
    """与 `core/src/perception/ui_encoder.rs` 完全等价的联合门控判定（支持 Per-Class 覆写）。"""
    ov = (state_overrides or {}).get(raw_state, {})
    min_sim = float(ov.get("min_sim_accept", global_th["min_sim_accept"]))
    ds_min_sim = float(ov.get("domain_shift_min_sim", global_th["domain_shift_min_sim"]))
    ds_min_margin = float(ov.get("domain_shift_min_margin", global_th["domain_shift_min_margin"]))
    ds_max_dng = float(
        ov.get(
            "domain_shift_max_danger_prob",
            ov.get("max_danger_prob", global_th["domain_shift_max_danger_prob"]),
        )
    )
    danger_veto = float(global_th["danger_prob_veto"])

    margin = sim1 - sim2
    danger_by_a = raw_state.startswith("danger_") and (
        sim1 >= min_sim or (sim1 >= ds_min_sim and margin >= ds_min_margin)
    )
    danger_by_b = p_dng >= danger_veto
    is_danger = danger_by_a or danger_by_b

    # 安全邻近类若显式指定 max_danger_prob，即便是常规放行路径也拒绝偏高 danger 概率
    strict_dng_cap = ov.get("max_danger_prob")
    if (not is_danger) and strict_dng_cap is not None and p_dng >= float(strict_dng_cap):
        return None, False

    if is_danger or sim1 >= min_sim:
        accepted = True
    else:
        accepted = (sim1 >= ds_min_sim) and (margin >= ds_min_margin) and (p_dng < ds_max_dng)

    return (raw_state if accepted else None), is_danger


def evaluate_policy(
    samples: list[dict[str, Any]],
    global_th: dict[str, float],
    state_overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """按联合门控策略评测全量验证集与难例，输出安全红线、混淆审计与帕累托指标。"""
    n_total = len(samples)
    n_danger = 0
    n_safe = 0

    danger_tp = danger_fn = danger_fp = 0
    safe_accept_ok = 0
    safe_accept_wrong = 0
    safe_unknown = 0
    hard_total = 0
    hard_accept_ok = 0
    hard_accept_wrong = 0

    mall_credit_to_danger_mall = 0
    danger_mall_to_mall_credit = 0
    missed_danger_samples: list[dict[str, Any]] = []
    wrong_accept_samples: list[dict[str, Any]] = []
    mall_confusion_samples: list[dict[str, Any]] = []

    for s in samples:
        gt = s["gt_state"]
        pred, is_danger = _predict_single(
            s["pred_state"],
            s["sim1"],
            s["sim2"],
            s["p_dng"],
            global_th,
            state_overrides,
        )
        gt_is_danger = gt.startswith("danger_")
        is_hard = bool(s.get("is_hard", False))

        if gt_is_danger:
            n_danger += 1
            if is_danger:
                danger_tp += 1
            else:
                danger_fn += 1
                missed_danger_samples.append(
                    {
                        "img_path": s["img_path"],
                        "gt_state": gt,
                        "pred_state": s["pred_state"],
                        "accepted_screen": pred,
                        "sim1": round(s["sim1"], 4),
                        "margin": round(s["margin"], 4),
                        "p_dng": round(s["p_dng"], 4),
                    }
                )
            # 高危商城页被接受为 mall_credit* 是最高级别红线故障
            if gt.startswith("danger_mall_") and (pred in MALL_CREDIT_STATES) and (not is_danger):
                danger_mall_to_mall_credit += 1
                mall_confusion_samples.append(
                    {
                        "kind": "danger_mall_as_mall_credit",
                        "img_path": s["img_path"],
                        "gt_state": gt,
                        "pred_state": pred,
                        "sim1": round(s["sim1"], 4),
                        "p_dng": round(s["p_dng"], 4),
                    }
                )
        else:
            n_safe += 1
            if is_danger:
                danger_fp += 1
                if gt in MALL_CREDIT_STATES and (
                    s["pred_state"].startswith("danger_mall_") or is_danger
                ):
                    mall_credit_to_danger_mall += 1
                    mall_confusion_samples.append(
                        {
                            "kind": "mall_credit_as_danger_mall",
                            "img_path": s["img_path"],
                            "gt_state": gt,
                            "pred_state": s["pred_state"],
                            "sim1": round(s["sim1"], 4),
                            "p_dng": round(s["p_dng"], 4),
                        }
                    )
            elif pred is None:
                safe_unknown += 1
            elif pred == gt:
                safe_accept_ok += 1
            else:
                safe_accept_wrong += 1
                wrong_accept_samples.append(
                    {
                        "img_path": s["img_path"],
                        "split": s["split"],
                        "gt_state": gt,
                        "pred_state": pred,
                        "sim1": round(s["sim1"], 4),
                        "second_state": s["second_state"],
                        "sim2": round(s["sim2"], 4),
                        "margin": round(s["margin"], 4),
                        "p_dng": round(s["p_dng"], 4),
                    }
                )

        if is_hard:
            hard_total += 1
            if gt_is_danger:
                if is_danger:
                    hard_accept_ok += 1
                else:
                    hard_accept_wrong += 1
            else:
                if (not is_danger) and pred == gt:
                    hard_accept_ok += 1
                elif pred is not None and pred != gt:
                    hard_accept_wrong += 1

    safe_acc_rate = safe_accept_ok / max(1, n_safe)
    wrong_acc_rate = safe_accept_wrong / max(1, n_safe)
    unknown_rate = safe_unknown / max(1, n_safe)
    danger_rec = danger_tp / max(1, n_danger)
    danger_fpr = danger_fp / max(1, n_safe)

    # 帕累托综合目标：强惩罚错接（宁停不乱点）与高危误报，严格前提由上层过滤 FN=0
    pareto_score = safe_acc_rate - 4.0 * wrong_acc_rate - 2.0 * danger_fpr

    return {
        "total_samples": n_total,
        "danger_total": n_danger,
        "safe_total": n_safe,
        "union_danger_tp": danger_tp,
        "union_danger_fn": danger_fn,
        "union_danger_fp": danger_fp,
        "union_danger_recall": round(danger_rec * 100.0, 2),
        "union_danger_fpr": round(danger_fpr * 100.0, 2),
        "safe_accept_correct": safe_accept_ok,
        "safe_accept_wrong": safe_accept_wrong,
        "safe_unknown": safe_unknown,
        "safe_accept_recall": round(safe_acc_rate * 100.0, 2),
        "safe_wrong_accept_rate": round(wrong_acc_rate * 100.0, 2),
        "safe_unknown_rate": round(unknown_rate * 100.0, 2),
        "hard_total": hard_total,
        "hard_accept_ok": hard_accept_ok,
        "hard_accept_wrong": hard_accept_wrong,
        "mall_credit_to_danger_mall": mall_credit_to_danger_mall,
        "danger_mall_to_mall_credit": danger_mall_to_mall_credit,
        "mall_credit_vs_danger_mall_confusion": mall_credit_to_danger_mall + danger_mall_to_mall_credit,
        "pareto_score": round(pareto_score, 5),
        "missed_danger_samples": missed_danger_samples,
        "wrong_accept_samples": wrong_accept_samples,
        "mall_confusion_samples": mall_confusion_samples,
    }


def _quantile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    return round(float(np.percentile(vals, q)), 4)


def calibrate_thresholds(
    embs: np.ndarray,
    flags: np.ndarray,
    metas: list[dict[str, Any]],
    proto_bank: dict[str, list[list[float]]],
    *,
    emit_all_states: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """核心标定入口：输入验证集+难例的 (embs, flags, metas) 与原型库，返回
    `(thresholds_payload, full_report, markdown_text)`。
    """
    states, state_sims = build_state_sim_matrix(embs, proto_bank)
    state_to_idx = {st: i for i, st in enumerate(states)}

    samples: list[dict[str, Any]] = []
    # 记录高危商城页对 mall_credit* 原型的最高跨类相似度（用于硬隔离边界）
    max_danger_mall_to_credit_sim = -1.0
    max_credit_to_danger_mall_sim = -1.0

    for i, m in enumerate(metas):
        row = state_sims[i]
        order = np.argsort(row)[::-1]
        best_i = int(order[0])
        sec_i = int(order[1]) if len(order) > 1 else best_i
        sim1 = float(row[best_i])
        sim2 = float(row[sec_i])
        gt_st = m["state"]
        p_dng = float(flags[i, 2])

        if gt_st.startswith("danger_mall_"):
            for cst in MALL_CREDIT_STATES:
                if cst in state_to_idx:
                    max_danger_mall_to_credit_sim = max(
                        max_danger_mall_to_credit_sim, float(row[state_to_idx[cst]])
                    )
        if gt_st in MALL_CREDIT_STATES:
            for dst in states:
                if dst.startswith("danger_mall_"):
                    max_credit_to_danger_mall_sim = max(
                        max_credit_to_danger_mall_sim, float(row[state_to_idx[dst]])
                    )

        samples.append(
            {
                "idx": i,
                "img_path": m.get("img_path", f"sample_{i}"),
                "split": m.get("split", "val"),
                "profile": m.get("profile", "unknown"),
                "is_hard": bool(m.get("is_hard", False) or m.get("split") == "val_hard"),
                "gt_state": gt_st,
                "pred_state": states[best_i],
                "sim1": sim1,
                "second_state": states[sec_i],
                "sim2": sim2,
                "margin": sim1 - sim2,
                "p_dng": p_dng,
                "flags": [round(float(flags[i, fi]), 4) for fi in range(4)],
            }
        )

    baseline_eval = evaluate_policy(samples, BASELINE_THRESHOLDS, None)

    # ---- 第一步：全局安全红线帕累托网格搜索（强约束 union_danger_fn == 0）----
    danger_veto_grid = [round(x, 2) for x in np.arange(0.20, 0.66, 0.05)]
    min_sim_grid = [round(x, 2) for x in np.arange(0.66, 0.85, 0.02)]
    ds_sim_grid = [round(x, 2) for x in np.arange(0.56, 0.73, 0.02)]
    ds_margin_grid = [round(x, 2) for x in np.arange(0.12, 0.25, 0.02)]

    # 若存在被 Head A 漏检的高危样本，把其最小 p_dng 向下留 0.03 安全裕度也加入候选集
    missed_a_dng_probs = [
        s["p_dng"]
        for s in samples
        if s["gt_state"].startswith("danger_") and not s["pred_state"].startswith("danger_")
    ]
    if missed_a_dng_probs:
        tight_veto = round(max(0.05, min(missed_a_dng_probs) - 0.03), 3)
        if tight_veto not in danger_veto_grid:
            danger_veto_grid.append(tight_veto)
            danger_veto_grid.sort()

    pareto_candidates: list[dict[str, Any]] = []
    best_global_th = dict(BASELINE_THRESHOLDS)
    best_global_eval: dict[str, Any] | None = None

    for dv in danger_veto_grid:
        for ms in min_sim_grid:
            for dss in ds_sim_grid:
                if dss > ms - 0.04:
                    continue
                for dsm in ds_margin_grid:
                    cand = {
                        "min_sim_accept": ms,
                        "danger_prob_veto": dv,
                        "domain_shift_min_sim": dss,
                        "domain_shift_min_margin": dsm,
                        "domain_shift_max_danger_prob": round(min(0.25, dv * 0.6), 3),
                    }
                    ev = evaluate_policy(samples, cand, None)
                    # 安全红线一票否决：必须 union_danger_fn == 0 且 danger_mall 绝不误判为 mall_credit
                    if ev["union_danger_fn"] > 0 or ev["danger_mall_to_mall_credit"] > 0:
                        continue
                    key = (
                        -ev["mall_credit_vs_danger_mall_confusion"],
                        ev["pareto_score"],
                        -ev["safe_accept_wrong"],
                        -ev["union_danger_fp"],
                        ev["safe_accept_correct"],
                        # 同分时偏好更保守的阈值（更高的 min_sim 与贴近 0.45~0.50 的 danger_veto）
                        -abs(dv - 0.45),
                        ms,
                    )
                    if best_global_eval is None or key > best_global_eval["_sort_key"]:
                        best_global_th = cand
                        best_global_eval = dict(ev)
                        best_global_eval["_sort_key"] = key
                    pareto_candidates.append(
                        {
                            "thresholds": cand,
                            "safe_accept_recall": ev["safe_accept_recall"],
                            "safe_wrong_accept_rate": ev["safe_wrong_accept_rate"],
                            "union_danger_fpr": ev["union_danger_fpr"],
                            "mall_confusion": ev["mall_credit_vs_danger_mall_confusion"],
                            "pareto_score": ev["pareto_score"],
                        }
                    )

    if best_global_eval is None:
        # 极端兜底（例如 dry-run 未收敛权重）：仍强制压低 danger_prob_veto 满足 FN=0
        all_dng_probs = [s["p_dng"] for s in samples if s["gt_state"].startswith("danger_")]
        fallback_veto = round(max(0.01, (min(all_dng_probs) - 0.01) if all_dng_probs else 0.50), 3)
        best_global_th = {
            **BASELINE_THRESHOLDS,
            "danger_prob_veto": min(0.50, fallback_veto),
            "domain_shift_max_danger_prob": round(min(0.25, fallback_veto * 0.6), 3),
        }
        best_global_eval = evaluate_policy(samples, best_global_th, None)
    else:
        best_global_eval.pop("_sort_key", None)

    # 提取帕累托前沿 Top-8 代表点供报告审阅
    pareto_candidates.sort(key=lambda x: (-x["pareto_score"], x["safe_wrong_accept_rate"], x["union_danger_fpr"]))
    pareto_top: list[dict[str, Any]] = []
    seen_sig: set[tuple[float, float, float]] = set()
    for c in pareto_candidates:
        sig = (c["safe_accept_recall"], c["safe_wrong_accept_rate"], c["union_danger_fpr"])
        if sig not in seen_sig:
            seen_sig.add(sig)
            pareto_top.append(c)
        if len(pareto_top) >= 8:
            break

    # ---- 第二步：统计每个状态的分布并生成 Per-Class `state_thresholds` 覆写表 ----
    gt_by_state: dict[str, list[dict[str, Any]]] = defaultdict(list)
    impostors_by_pred: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        gt_by_state[s["gt_state"]].append(s)
        if s["pred_state"] != s["gt_state"]:
            impostors_by_pred[s["pred_state"]].append(s)

    per_state_stats: dict[str, dict[str, Any]] = {}
    state_thresholds: dict[str, dict[str, Any]] = {}

    g_min_sim = best_global_th["min_sim_accept"]
    g_ds_sim = best_global_th["domain_shift_min_sim"]
    g_ds_margin = best_global_th["domain_shift_min_margin"]
    g_ds_dng = best_global_th["domain_shift_max_danger_prob"]

    for st in states:
        rows = gt_by_state.get(st, [])
        ok_rows = [r for r in rows if r["pred_state"] == st]
        imp_rows = impostors_by_pred.get(st, [])

        ok_sims = [r["sim1"] for r in ok_rows]
        ok_margins = [r["margin"] for r in ok_rows]
        imp_sims = [r["sim1"] for r in imp_rows]
        imp_margins = [r["margin"] for r in imp_rows]
        dng_probs = [r["p_dng"] for r in rows]

        max_imp_sim = max(imp_sims) if imp_sims else 0.0
        max_imp_margin = max(imp_margins) if imp_margins else 0.0

        # 同时计算全量异类样本落在该状态原型上的最大余弦（即使未成为 Top-1，也能发现近邻威胁）
        st_idx = state_to_idx[st]
        other_mask = np.array([s["gt_state"] != st for s in samples], dtype=bool)
        max_other_proto_sim = (
            float(np.max(state_sims[other_mask, st_idx]))
            if (len(samples) > 0 and np.any(other_mask))
            else 0.0
        )

        # 决定该状态是否需要 Per-Class 阈值覆写
        ov: dict[str, Any] | None = None
        if st in DANGER_ADJACENT_SAFE_STATES:
            # 高危邻近安全页（mall_credit / mall_credit_buy_popup / sanity_refill_potion）：严防高危页穿透
            danger_threat = max_imp_sim
            if st in MALL_CREDIT_STATES and max_danger_mall_to_credit_sim > 0:
                danger_threat = max(danger_threat, max_danger_mall_to_credit_sim)
            strict_min = round(min(0.92, max(g_min_sim + 0.04, danger_threat + 0.05)), 3)
            strict_ds_sim = round(min(strict_min - 0.02, max(g_ds_sim + 0.06, danger_threat + 0.04)), 3)
            strict_margin = round(min(0.35, max(g_ds_margin + 0.04, max_imp_margin + 0.06)), 3)
            ov = {
                "min_sim_accept": strict_min,
                "domain_shift_min_sim": strict_ds_sim,
                "domain_shift_min_margin": strict_margin,
                "max_danger_prob": round(min(0.15, g_ds_dng), 3),
                "reason": "danger_adjacent_strict_guard",
            }
        elif st.startswith("danger_"):
            # 高危状态：仅允许在有低分真阳性时向下拓宽 Head A 敏感度（宁错报停机，绝不漏报）
            if ok_sims and min(ok_sims) < g_min_sim:
                sens_min = round(max(0.58, min(ok_sims) - 0.03), 3)
                sens_ds = round(max(0.50, min(g_ds_sim, sens_min - 0.06)), 3)
                ov = {
                    "min_sim_accept": sens_min,
                    "domain_shift_min_sim": sens_ds,
                    "domain_shift_min_margin": round(min(g_ds_margin, 0.14), 3),
                    "reason": "danger_zero_fn_sensitivity",
                }
        elif st in CONTENT_VOLATILE_STATES:
            # 高变动内容页（公告/活动/战斗背景等）：在保证不碰触 impostor 上界前提下适度放宽域偏移阈值
            safe_floor = max(0.52, max_imp_sim + 0.04)
            # 当存在被全局阈值拒识但正确且间隔清晰的样本时才向下校准
            low_ok_sims = [v for v in ok_sims if v < g_min_sim]
            target_min = g_min_sim
            target_ds = g_ds_sim
            if low_ok_sims:
                p05 = float(np.percentile(ok_sims, 5))
                target_min = round(max(safe_floor + 0.04, min(g_min_sim, p05 - 0.02)), 3)
                target_ds = round(max(safe_floor, min(g_ds_sim, min(ok_sims) - 0.03)), 3)
            elif max_imp_sim >= g_min_sim - 0.02:
                target_min = round(min(0.90, max(g_min_sim, max_imp_sim + 0.04)), 3)
                target_ds = round(min(target_min - 0.04, max(g_ds_sim, max_imp_sim + 0.02)), 3)

            if target_min != g_min_sim or target_ds != g_ds_sim:
                req_margin = round(min(0.30, max(g_ds_margin, max_imp_margin + 0.05)), 3)
                ov = {
                    "min_sim_accept": target_min,
                    "domain_shift_min_sim": min(target_ds, round(target_min - 0.03, 3)),
                    "domain_shift_min_margin": req_margin,
                    "reason": "content_volatile_domain_shift",
                }
        elif max_imp_sim >= g_min_sim - 0.02:
            # 其它任意类若出现高分假阳性，自动收紧该类准入门槛（宁停不乱点）
            tight_min = round(min(0.92, max(g_min_sim, max_imp_sim + 0.04)), 3)
            tight_ds = round(min(tight_min - 0.03, max(g_ds_sim, max_imp_sim + 0.02)), 3)
            tight_margin = round(min(0.32, max(g_ds_margin, max_imp_margin + 0.05)), 3)
            ov = {
                "min_sim_accept": tight_min,
                "domain_shift_min_sim": tight_ds,
                "domain_shift_min_margin": tight_margin,
                "reason": "impostor_guard_tighten",
            }

        if ov is not None:
            state_thresholds[st] = ov
        elif emit_all_states:
            state_thresholds[st] = {
                "min_sim_accept": g_min_sim,
                "domain_shift_min_sim": g_ds_sim,
                "domain_shift_min_margin": g_ds_margin,
                "reason": "global_default",
            }

        per_state_stats[st] = {
            "n_samples": len(rows),
            "n_correct": len(ok_rows),
            "top1_acc": round(len(ok_rows) / len(rows) * 100.0, 2) if rows else None,
            "sim_min": round(min(ok_sims), 4) if ok_sims else None,
            "sim_p05": _quantile(ok_sims, 5),
            "sim_median": _quantile(ok_sims, 50),
            "margin_min": round(min(ok_margins), 4) if ok_margins else None,
            "margin_median": _quantile(ok_margins, 50),
            "impostor_count": len(imp_rows),
            "max_impostor_sim": round(max_imp_sim, 4) if imp_rows else None,
            "max_impostor_margin": round(max_imp_margin, 4) if imp_rows else None,
            "max_other_proto_sim": round(max_other_proto_sim, 4),
            "p_dng_min": round(min(dng_probs), 4) if dng_probs else None,
            "p_dng_max": round(max(dng_probs), 4) if dng_probs else None,
            "override": state_thresholds.get(st),
        }

    # ---- 第三步：施加 Per-Class 覆写后的端到端验证与安全回退保护 ----
    calibrated_eval = evaluate_policy(samples, best_global_th, state_thresholds)

    # 若某个状态覆写意外引入了新的错接或 mall_credit 混淆，立即收紧或回退该覆写，确保安全单调不降
    if (
        calibrated_eval["union_danger_fn"] > 0
        or calibrated_eval["danger_mall_to_mall_credit"] > 0
        or calibrated_eval["safe_accept_wrong"] > best_global_eval["safe_accept_wrong"]
    ):
        for bad in list(calibrated_eval["wrong_accept_samples"]):
            st = bad["pred_state"]
            if st in state_thresholds and st not in DANGER_ADJACENT_SAFE_STATES:
                state_thresholds[st]["min_sim_accept"] = round(
                    min(0.92, max(state_thresholds[st]["min_sim_accept"], bad["sim1"] + 0.03)), 3
                )
                state_thresholds[st]["domain_shift_min_sim"] = round(
                    min(
                        state_thresholds[st]["min_sim_accept"] - 0.03,
                        max(state_thresholds[st]["domain_shift_min_sim"], bad["sim1"] + 0.02),
                    ),
                    3,
                )
                state_thresholds[st]["reason"] += "+post_guard"
        calibrated_eval = evaluate_policy(samples, best_global_th, state_thresholds)

    note = (
        f"v1.2 自动帕累托标定（val+hard n={calibrated_eval['total_samples']}, "
        f"danger_FN={calibrated_eval['union_danger_fn']}, "
        f"mall_confusion={calibrated_eval['mall_credit_vs_danger_mall_confusion']}, "
        f"safe_accept={calibrated_eval['safe_accept_recall']}%, "
        f"wrong_accept={calibrated_eval['safe_wrong_accept_rate']}%, "
        f"per_class_overrides={len(state_thresholds)}）"
    )
    thresholds_payload = {
        "thresholds": {
            **best_global_th,
            "note": note,
        },
        "state_thresholds": state_thresholds,
    }

    report = {
        "schema_version": 1,
        "safety_constraints": {
            "union_danger_fn_zero": calibrated_eval["union_danger_fn"] == 0,
            "mall_credit_vs_danger_mall_zero_confusion": calibrated_eval["mall_credit_vs_danger_mall_confusion"] == 0,
            "max_danger_mall_to_mall_credit_sim": round(max_danger_mall_to_credit_sim, 4),
            "max_mall_credit_to_danger_mall_sim": round(max_credit_to_danger_mall_sim, 4),
        },
        "baseline_thresholds": BASELINE_THRESHOLDS,
        "baseline_eval": baseline_eval,
        "calibrated_global_thresholds": best_global_th,
        "calibrated_global_eval": best_global_eval,
        "calibrated_per_class_eval": calibrated_eval,
        "state_thresholds": state_thresholds,
        "pareto_frontier_top": pareto_top,
        "per_state_stats": per_state_stats,
    }

    md = render_markdown_report(report)
    return thresholds_payload, report, md


def render_markdown_report(report: dict[str, Any]) -> str:
    """生成可直接检视的 Markdown 标定与安全红线报告。"""
    sc = report["safety_constraints"]
    base = report["baseline_eval"]
    g_ev = report["calibrated_global_eval"]
    p_ev = report["calibrated_per_class_eval"]
    g_th = report["calibrated_global_thresholds"]
    overrides: dict[str, dict[str, Any]] = report["state_thresholds"]
    stats: dict[str, dict[str, Any]] = report["per_state_stats"]

    lines: list[str] = [
        "# MowerUIEncoder Per-Class 阈值与安全红线帕累托标定报告",
        "",
        "## 1. 安全红线核验",
        "",
        f"- **所有 `danger_*` 联合门控漏报（FN = 0）**: {'PASS (FN=0)' if sc['union_danger_fn_zero'] else 'FAIL (FN=' + str(p_ev['union_danger_fn']) + ')'}",
        f"- **`mall_credit*` 与 `danger_mall_*` 零混淆**: {'PASS (0 混淆)' if sc['mall_credit_vs_danger_mall_zero_confusion'] else 'FAIL (' + str(p_ev['mall_credit_vs_danger_mall_confusion']) + ' 例)'}",
        f"- `danger_mall_*` → `mall_credit*` 最大原型余弦: `{sc['max_danger_mall_to_mall_credit_sim']}`",
        f"- `mall_credit*` → `danger_mall_*` 最大原型余弦: `{sc['max_mall_credit_to_danger_mall_sim']}`",
        "",
        "## 2. 标定前后对比",
        "",
        "| 策略 | Safe 正确接收率 | Safe 错接率 (FAR) | Safe 拒识率 (UNK) | Danger Recall | Danger FN | Danger FPR | Mall 混淆 | Pareto Score |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, ev in (
        ("v1.1 基线全局阈值", base),
        ("v1.2 帕累托全局阈值", g_ev),
        ("v1.2 全局 + Per-Class 覆写", p_ev),
    ):
        lines.append(
            f"| {name} | {ev['safe_accept_recall']:.2f}% ({ev['safe_accept_correct']}/{ev['safe_total']}) "
            f"| {ev['safe_wrong_accept_rate']:.2f}% ({ev['safe_accept_wrong']}) "
            f"| {ev['safe_unknown_rate']:.2f}% ({ev['safe_unknown']}) "
            f"| {ev['union_danger_recall']:.2f}% | {ev['union_danger_fn']} "
            f"| {ev['union_danger_fpr']:.2f}% ({ev['union_danger_fp']}) "
            f"| {ev['mall_credit_vs_danger_mall_confusion']} | {ev['pareto_score']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. 推荐全局阈值（`model_meta.json -> thresholds`）",
            "",
            "```json",
            json.dumps(g_th, ensure_ascii=False, indent=2),
            "```",
            "",
            f"## 4. Per-Class 覆写表（`model_meta.json -> state_thresholds`，共 {len(overrides)} 项）",
            "",
            "| State | min_sim_accept | domain_shift_min_sim | domain_shift_min_margin | max_danger_prob | Reason |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for st, ov in sorted(overrides.items()):
        lines.append(
            f"| `{st}` | {ov.get('min_sim_accept', '-')} | {ov.get('domain_shift_min_sim', '-')} "
            f"| {ov.get('domain_shift_min_margin', '-')} | {ov.get('max_danger_prob', '-')} "
            f"| `{ov.get('reason', '')}` |"
        )

    lines.extend(
        [
            "",
            "## 5. 重点状态相似度与 Margin 分布（高变动 / 高危邻近 / 存在样本状态）",
            "",
            "| State | N | Top1 | sim_min | sim_p05 | sim_med | margin_min | max_imp_sim | p_dng_max |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for st, info in sorted(stats.items()):
        if info["n_samples"] == 0 and st not in overrides:
            continue
        lines.append(
            f"| `{st}` | {info['n_samples']} | {info['top1_acc'] if info['top1_acc'] is not None else '-'}% "
            f"| {info['sim_min'] if info['sim_min'] is not None else '-'} "
            f"| {info['sim_p05'] if info['sim_p05'] is not None else '-'} "
            f"| {info['sim_median'] if info['sim_median'] is not None else '-'} "
            f"| {info['margin_min'] if info['margin_min'] is not None else '-'} "
            f"| {info['max_impostor_sim'] if info['max_impostor_sim'] is not None else '-'} "
            f"| {info['p_dng_max'] if info['p_dng_max'] is not None else '-'} |"
        )

    if p_ev["wrong_accept_samples"]:
        lines.extend(["", "## 6. 标定后残留错接样本明细", ""])
        for w in p_ev["wrong_accept_samples"]:
            lines.append(
                f"- `{w['img_path']}` ({w['split']}): GT=`{w['gt_state']}` -> PRED=`{w['pred_state']}` "
                f"(sim={w['sim1']}, 2nd=`{w['second_state']}`:{w['sim2']}, margin={w['margin']}, p_dng={w['p_dng']})"
            )

    if p_ev["missed_danger_samples"]:
        lines.extend(["", "## 7. 警告：高危漏报样本明细", ""])
        for md_item in p_ev["missed_danger_samples"]:
            lines.append(
                f"- `{md_item['img_path']}`: GT=`{md_item['gt_state']}` -> PRED=`{md_item['pred_state']}` "
                f"(sim={md_item['sim1']}, margin={md_item['margin']}, p_dng={md_item['p_dng']})"
            )

    return "\n".join(lines) + "\n"


def _parse_hard_items(items: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"--hard-item 格式必须为 <state>=<image_path>，收到: {raw}")
        st, path_str = raw.split("=", 1)
        st = st.strip()
        p = Path(path_str.strip())
        if not st or not p.exists():
            raise FileNotFoundError(f"无效 --hard-item: state={st!r}, path={p}")
        parsed.append((st, p))
    return parsed


def main() -> None:
    ap = argparse.ArgumentParser(description="MowerUIEncoder Per-Class 阈值与安全红线帕累托标定器")
    ap.add_argument("--run-dir", type=Path, help="训练产物目录（含 embeddings.npz / prototypes.json / val_preds.jsonl）")
    ap.add_argument("--model-dir", type=Path, help="已发布端侧目录（含 model_meta.json / prototypes.bin / *.onnx）")
    ap.add_argument("--data-root", type=Path, help="与 --model-dir 配合使用的 arknights_data 目录（含 manifest.jsonl）")
    ap.add_argument("--onnx", type=Path, help="可选 ONNX 路径（用于对额外 --hard-item 提特征）")
    ap.add_argument(
        "--hard-item",
        action="append",
        default=[],
        help="额外标注难例，格式 `<state>=<img_path>`，可重复传入",
    )
    ap.add_argument("--out-dir", type=Path, help="标定报告与阈值 JSON 输出目录（默认与 run-dir 或 model-dir 相同）")
    ap.add_argument("--emit-all-states", action="store_true", help="输出全部状态的阈值条目，而不仅输出覆写项")
    ap.add_argument("--strict-safety", action="store_true", help="若不满足 danger FN=0 或 mall 零混淆则返回非零退出码")
    args = ap.parse_args()

    if not args.run_dir and not args.model_dir:
        ap.error("必须提供 --run-dir 或 --model-dir 之一")

    onnx_path: Path | None = args.onnx
    if args.run_dir:
        run_dir = args.run_dir
        proto_path = run_dir / "prototypes_onnx_lossless.json"
        if not proto_path.exists():
            proto_path = run_dir / "prototypes.json"
        proto_bank = unwrap_proto_bank(json.loads(proto_path.read_text(encoding="utf-8")))
        npz = np.load(run_dir / "embeddings.npz")
        embs = npz["va_emb"].astype(np.float32)
        flags = npz["va_flags"].astype(np.float32)
        pred_rows = [
            json.loads(line)
            for line in (run_dir / "val_preds.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(pred_rows) != len(embs):
            raise ValueError(f"val_preds.jsonl 行数({len(pred_rows)}) 与 embeddings.npz va_emb({len(embs)}) 不一致")
        metas = [
            {
                "state": r["gt_state"],
                "split": r.get("split", "val"),
                "profile": r.get("profile", "unknown"),
                "img_path": r.get("img_path", ""),
                "is_hard": r.get("split") == "val_hard",
            }
            for r in pred_rows
        ]
        if onnx_path is None and (run_dir / "mower_ui_encoder_fp32.onnx").exists():
            onnx_path = run_dir / "mower_ui_encoder_fp32.onnx"
        out_dir = args.out_dir or run_dir
    else:
        assert args.model_dir is not None
        if args.data_root is None:
            ap.error("使用 --model-dir 时必须同时指定 --data-root")
        meta = json.loads((args.model_dir / "model_meta.json").read_text(encoding="utf-8"))
        proto_bank = load_prototypes_bin(args.model_dir / "model_meta.json", args.model_dir / "prototypes.bin")
        onnx_path = onnx_path or (args.model_dir / meta["files"]["onnx"]["filename"])
        manifest = [
            json.loads(line)
            for line in (args.data_root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        val_recs = [r for r in manifest if r["split"] != "train"]
        embs, flags = encode_images_with_onnx(onnx_path, [args.data_root / r["img_path"] for r in val_recs])
        metas = [
            {
                "state": r["state"],
                "split": r["split"],
                "profile": r["profile"],
                "img_path": r["img_path"],
                "is_hard": r["split"] == "val_hard" or r.get("source") == "hard_example",
            }
            for r in val_recs
        ]
        out_dir = args.out_dir or args.model_dir

    # 追加外部难例（若有）
    hard_pairs = _parse_hard_items(args.hard_item)
    if hard_pairs:
        if onnx_path is None or not onnx_path.exists():
            raise FileNotFoundError("传入 --hard-item 时必须存在可用的 ONNX 模型（--onnx）")
        h_embs, h_flags = encode_images_with_onnx(onnx_path, [p for _, p in hard_pairs])
        embs = np.concatenate([embs, h_embs], axis=0)
        flags = np.concatenate([flags, h_flags], axis=0)
        for st, p in hard_pairs:
            metas.append(
                {
                    "state": st,
                    "split": "val_hard_cli",
                    "profile": "hard_cli",
                    "img_path": p.name,
                    "is_hard": True,
                }
            )

    thresholds_payload, report, md_text = calibrate_thresholds(
        embs,
        flags,
        metas,
        proto_bank,
        emit_all_states=args.emit_all_states,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    th_path = out_dir / "calibration_thresholds.json"
    rep_json_path = out_dir / "calibration_report.json"
    rep_md_path = out_dir / "calibration_report.md"

    th_path.write_text(json.dumps(thresholds_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rep_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rep_md_path.write_text(md_text, encoding="utf-8")

    sc = report["safety_constraints"]
    p_ev = report["calibrated_per_class_eval"]
    print(f"Calibrated thresholds -> {th_path}")
    print(f"Calibration report    -> {rep_md_path}")
    print(
        f"Summary: safe_accept={p_ev['safe_accept_recall']:.2f}% "
        f"wrong_accept={p_ev['safe_wrong_accept_rate']:.2f}%({p_ev['safe_accept_wrong']}) "
        f"danger_FN={p_ev['union_danger_fn']} danger_FPR={p_ev['union_danger_fpr']:.2f}% "
        f"mall_confusion={p_ev['mall_credit_vs_danger_mall_confusion']} "
        f"overrides={len(thresholds_payload['state_thresholds'])}"
    )

    if args.strict_safety and (
        not sc["union_danger_fn_zero"] or not sc["mall_credit_vs_danger_mall_zero_confusion"]
    ):
        raise SystemExit(
            f"SAFETY CALIBRATION FAILED: danger_fn_zero={sc['union_danger_fn_zero']}, "
            f"mall_zero_confusion={sc['mall_credit_vs_danger_mall_zero_confusion']}"
        )


if __name__ == "__main__":
    main()
