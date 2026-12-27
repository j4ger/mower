#!/usr/bin/env python3
"""MowerUIEncoder v1.2 训练、原型库构建、评估、阈值标定与 ONNX 导出主脚本（ADR-0003 / v1.2）。

用法：
  # 本地 CPU 快速冒烟测试（验证 DataLoader / Center-Poster 增强 / 前反向 / ONNX 导出与标定）
  python ml/training/ui_encoder/train.py --dry-run

  # Colab A100/L4 GPU 完整训练（v1.2 默认开启 Center-Poster 结构增强 + 自动阈值标定）
  python ml/training/ui_encoder/train.py \\
    --backbone mobilenetv4_conv_small --epochs 45 --batch-size 32 --cache-images

  # 关闭 v1.2 结构增强做消融对照（完全兼容 v1.1 CLI）
  python ml/training/ui_encoder/train.py --no-center-poster-aug --epochs 35 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from augment import CONTENT_VOLATILE_STATES, TARGET_H, TARGET_W, prepare_tensor_rgb
from calibrate_thresholds import calibrate_thresholds
from model import MowerUIEncoder, MowerUIEncoderOnnxWrapper, SubCenterArcFace


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ArknightsUIDataset(Dataset):
    """基于 manifest.jsonl 的数据集（支持按需内存缓存以加速 Colab GPU 训练）。"""

    def __init__(
        self,
        records: list[dict],
        data_root: Path,
        core_to_idx: dict[str, int],
        train: bool,
        cache_images: bool = False,
        center_poster_aug: bool = True,
        center_poster_prob: float = 0.75,
    ) -> None:
        self.records = records
        self.data_root = data_root
        self.core_to_idx = core_to_idx
        self.train = train
        self.center_poster_aug = center_poster_aug
        self.center_poster_prob = center_poster_prob
        self._cache: dict[str, np.ndarray] = {}
        if cache_images:
            for r in records:
                rel = r["img_path"]
                if rel not in self._cache:
                    im = cv2.imread(str(data_root / rel))
                    if im is None:
                        raise FileNotFoundError(data_root / rel)
                    self._cache[rel] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def _load_rgb(self, rel: str) -> np.ndarray:
        if rel in self._cache:
            return self._cache[rel]
        im = cv2.imread(str(self.data_root / rel))
        if im is None:
            raise FileNotFoundError(self.data_root / rel)
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def _sample_donor_rgb(self, cur_idx: int, cur_state: str) -> np.ndarray | None:
        """为 Center-Poster 贴块采样一张不同帧作为跨内容 donor（优先不同状态，杜绝记忆同图海报）。"""
        n = len(self.records)
        if n <= 1:
            return None
        for _ in range(6):
            j = random.randrange(n)
            if j != cur_idx and self.records[j]["state"] != cur_state:
                return self._load_rgb(self.records[j]["img_path"])
        j = (cur_idx + 1) % n
        return self._load_rgb(self.records[j]["img_path"])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        r = self.records[idx]
        rel = r["img_path"]
        rgb = self._load_rgb(rel)
        state = r["state"]

        donor_rgb = None
        if self.train and self.center_poster_aug and state in CONTENT_VOLATILE_STATES:
            donor_rgb = self._sample_donor_rgb(idx, state)

        x = prepare_tensor_rgb(
            rgb,
            train=self.train,
            is_home=(state == "home"),
            state=state,
            donor_rgb=donor_rgb,
            center_poster_aug=self.center_poster_aug,
            center_poster_prob=self.center_poster_prob,
        )
        core_label = self.core_to_idx.get(state, -1)
        flags = np.asarray(r["flags"], dtype=np.float32)
        return {
            "image": torch.from_numpy(x),
            "core_label": torch.tensor(core_label, dtype=torch.long),
            "flags": torch.from_numpy(flags),
            "state": state,
            "split": r["split"],
            "tier": r["tier"],
            "profile": r["profile"],
            "img_path": rel,
        }


@torch.no_grad()
def extract_embeddings(
    model: MowerUIEncoder,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    model.eval()
    all_emb: list[np.ndarray] = []
    all_flags: list[np.ndarray] = []
    metas: list[dict] = []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        emb, flogits = model(x)
        all_emb.append(emb.cpu().numpy())
        all_flags.append(torch.sigmoid(flogits).cpu().numpy())
        bsz = len(batch["state"])
        for i in range(bsz):
            metas.append(
                {
                    "state": batch["state"][i],
                    "split": batch["split"][i],
                    "tier": batch["tier"][i],
                    "profile": batch["profile"][i],
                    "img_path": batch["img_path"][i],
                    "gt_flags": batch["flags"][i].numpy().tolist(),
                }
            )
    return np.concatenate(all_emb, axis=0), np.concatenate(all_flags, axis=0), metas


def build_multi_prototypes(
    embs: np.ndarray,
    metas: list[dict],
    max_protos_per_class: int = 3,
) -> dict[str, list[list[float]]]:
    """为每个类构建 L2-norm 多原型（大类用轻量 k-means/最远点采样，小类全量保留）。"""
    by_state: dict[str, list[np.ndarray]] = defaultdict(list)
    for emb, m in zip(embs, metas):
        by_state[m["state"]].append(emb)

    bank: dict[str, list[list[float]]] = {}
    for st, vecs in sorted(by_state.items()):
        arr = np.stack(vecs, axis=0)
        if len(arr) <= max_protos_per_class:
            protos = arr
        else:
            # 确定性最远点初始化 + 8 轮球面 k-means，覆盖多主题/多比例模态
            k = max_protos_per_class
            mean_v = arr.mean(axis=0)
            mean_v /= max(np.linalg.norm(mean_v), 1e-8)
            centers = [mean_v]
            for _ in range(1, k):
                sims = np.max(arr @ np.stack(centers, axis=1), axis=1)
                centers.append(arr[int(np.argmin(sims))].copy())
            c_arr = np.stack(centers, axis=0)
            for _ in range(8):
                assign = np.argmax(arr @ c_arr.T, axis=1)
                new_c = []
                for ci in range(k):
                    members = arr[assign == ci]
                    if len(members) == 0:
                        new_c.append(c_arr[ci])
                    else:
                        v = members.mean(axis=0)
                        v /= max(np.linalg.norm(v), 1e-8)
                        new_c.append(v)
                c_arr = np.stack(new_c, axis=0)
            protos = c_arr
        # 再次保证单位范数
        norms = np.linalg.norm(protos, axis=1, keepdims=True).clip(min=1e-8)
        protos = protos / norms
        bank[st] = protos.astype(np.float32).tolist()
    return bank


def evaluate_bank(
    val_embs: np.ndarray,
    val_flags: np.ndarray,
    val_metas: list[dict],
    proto_bank: dict[str, list[list[float]]],
    core_states: set[str],
    danger_thresh: float = 0.5,
) -> tuple[dict, list[dict]]:
    """按切分分组评估 Top-1/Top-2 Margin、拆开报告 Head A / Head B / Union 高危指标与全部 4 维 flag。"""
    bank_states = sorted(proto_bank.keys())
    n_val = len(val_embs)
    state_sims = np.full((n_val, len(bank_states)), -np.inf, dtype=np.float32)
    for si, st in enumerate(bank_states):
        p_arr = np.asarray(proto_bank[st], dtype=np.float32)
        dots = val_embs @ p_arr.T
        state_sims[:, si] = dots.max(axis=1)

    order = np.argsort(state_sims, axis=1)[:, ::-1]
    best_st_idx = order[:, 0]
    second_st_idx = order[:, 1] if len(bank_states) > 1 else order[:, 0]
    best_sim = state_sims[np.arange(n_val), best_st_idx]
    second_sim = state_sims[np.arange(n_val), second_st_idx]

    by_split: dict[str, dict[str, int]] = defaultdict(lambda: {"hit": 0, "total": 0})
    # 拆开统计 Head A / Head B / Union 三路高危检出与误报，杜绝 OR 掩盖单头失效
    a_tp = a_fn = a_fp = a_tn = 0
    b_tp = b_fn = b_fp = b_tn = 0
    u_tp = u_fn = u_fp = u_tn = 0
    mall_credit_confusion = 0

    flag_names = ["is_modal_overlay", "is_loading_trans", "is_danger_or_pay", "has_back_bar"]
    flag_cm = [[0, 0, 0, 0] for _ in range(4)]  # tp, fp, fn, tn

    core_sims_ok: list[float] = []
    few_sims_ok: list[float] = []
    wrong_sims: list[float] = []
    pred_rows: list[dict] = []

    for i, m in enumerate(val_metas):
        gt_st = m["state"]
        pred_st = bank_states[int(best_st_idx[i])]
        sec_st = bank_states[int(second_st_idx[i])]
        sim_v = float(best_sim[i])
        sec_v = float(second_sim[i])
        margin_v = sim_v - sec_v
        sp = m["split"]
        in_bank = gt_st in proto_bank
        is_hit = pred_st == gt_st

        if (gt_st in ("mall_credit", "mall_credit_buy_popup") and pred_st.startswith("danger_mall_")) or (
            gt_st.startswith("danger_mall_") and pred_st in ("mall_credit", "mall_credit_buy_popup")
        ):
            mall_credit_confusion += 1

        if in_bank:
            by_split[sp]["total"] += 1
            if is_hit:
                by_split[sp]["hit"] += 1
                if gt_st in core_states:
                    core_sims_ok.append(sim_v)
                else:
                    few_sims_ok.append(sim_v)
            else:
                wrong_sims.append(sim_v)

        gt_flags = [int(x) for x in m["gt_flags"]]
        probs = [round(float(val_flags[i, fi]), 4) for fi in range(4)]
        for fi in range(4):
            p_pos = probs[fi] >= (danger_thresh if fi == 2 else 0.5)
            g_pos = gt_flags[fi] == 1
            if g_pos and p_pos:
                flag_cm[fi][0] += 1
            elif (not g_pos) and p_pos:
                flag_cm[fi][1] += 1
            elif g_pos and (not p_pos):
                flag_cm[fi][2] += 1
            else:
                flag_cm[fi][3] += 1

        gt_d = gt_flags[2] == 1
        pred_a = pred_st.startswith("danger_")
        pred_b = probs[2] >= danger_thresh
        pred_u = pred_a or pred_b

        if gt_d and pred_a: a_tp += 1
        elif gt_d and not pred_a: a_fn += 1
        elif not gt_d and pred_a: a_fp += 1
        else: a_tn += 1

        if gt_d and pred_b: b_tp += 1
        elif gt_d and not pred_b: b_fn += 1
        elif not gt_d and pred_b: b_fp += 1
        else: b_tn += 1

        if gt_d and pred_u: u_tp += 1
        elif gt_d and not pred_u: u_fn += 1
        elif not gt_d and pred_u: u_fp += 1
        else: u_tn += 1

        pred_rows.append(
            {
                "img_path": m["img_path"],
                "split": sp,
                "profile": m["profile"],
                "gt_state": gt_st,
                "pred_state": pred_st,
                "sim": round(sim_v, 4),
                "second_state": sec_st,
                "second_sim": round(sec_v, 4),
                "margin": round(margin_v, 4),
                "correct": is_hit,
                "gt_flags": gt_flags,
                "pred_flags": probs,
            }
        )

    split_report = {
        sp: {
            "hit": d["hit"],
            "total": d["total"],
            "acc": round(d["hit"] / max(1, d["total"]) * 100, 2),
        }
        for sp, d in sorted(by_split.items())
    }
    total_hit = sum(d["hit"] for d in by_split.values())
    total_n = sum(d["total"] for d in by_split.values())

    flags_report = {}
    for fi, fname in enumerate(flag_names):
        tp, fp, fn, tn = flag_cm[fi]
        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        fpr = fp / max(1, fp + tn)
        flags_report[fname] = {
            "recall": round(rec * 100, 2),
            "precision": round(prec * 100, 2),
            "f1": round(f1 * 100, 2),
            "fpr": round(fpr * 100, 2),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    metrics = {
        "overall_top1": round(total_hit / max(1, total_n) * 100, 2),
        "overall_hit": total_hit,
        "overall_total": total_n,
        "by_split": split_report,
        "head_a_danger_rec": round(a_tp / max(1, a_tp + a_fn) * 100, 2),
        "head_a_danger_fpr": round(a_fp / max(1, a_fp + a_tn) * 100, 2),
        "head_a_danger_fp": a_fp,
        "head_b_danger_rec": round(b_tp / max(1, b_tp + b_fn) * 100, 2),
        "head_b_danger_fpr": round(b_fp / max(1, b_fp + b_tn) * 100, 2),
        "head_b_danger_fp": b_fp,
        "union_danger_rec": round(u_tp / max(1, u_tp + u_fn) * 100, 2),
        "union_danger_fpr": round(u_fp / max(1, u_fp + u_tn) * 100, 2),
        "union_danger_fp": u_fp,
        "mall_credit_confusion": mall_credit_confusion,
        "flags_report": flags_report,
        # 同时记录正确样本下分位与误判样本上分位，支撑离线校准拒识阈值
        "core_sim_p05": round(float(np.percentile(core_sims_ok, 5)), 4) if core_sims_ok else None,
        "few_sim_p05": round(float(np.percentile(few_sims_ok, 5)), 4) if few_sims_ok else None,
        "wrong_sim_p95": round(float(np.percentile(wrong_sims, 95)), 4) if wrong_sims else None,
    }
    return metrics, pred_rows


def export_and_verify_onnx(
    model: MowerUIEncoder,
    out_path: Path,
    device: torch.device,
) -> dict:
    """导出 ONNX 并用 ONNX Runtime 逐元素核验与 PyTorch 误差（< 1e-4）及 CPU 延迟。"""
    model.eval()
    wrapper = MowerUIEncoderOnnxWrapper(model).to("cpu").eval()
    dummy = torch.rand(1, 3, TARGET_H, TARGET_W, dtype=torch.float32)

    with torch.no_grad():
        pt_emb, pt_flags = wrapper(dummy)

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["image"],
        output_names=["embedding", "flags"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_path), opts, providers=["CPUExecutionProvider"])

    # Warmup + precision check
    ort_emb, ort_flags = sess.run(None, {"image": dummy.numpy()})
    max_emb_diff = float(np.max(np.abs(pt_emb.numpy() - ort_emb)))
    max_flag_diff = float(np.max(np.abs(pt_flags.numpy() - ort_flags)))

    # 10-run CPU latency bench (2 threads)
    ts = []
    inp = {"image": dummy.numpy()}
    for _ in range(10):
        t0 = time.perf_counter()
        sess.run(None, inp)
        ts.append((time.perf_counter() - t0) * 1000.0)

    model.to(device)
    return {
        "onnx_path": str(out_path),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "max_emb_diff": round(max_emb_diff, 7),
        "max_flag_diff": round(max_flag_diff, 7),
        "cpu_2t_mean_ms": round(float(np.mean(ts)), 2),
    }


def extract_embeddings_onnx(
    onnx_path: Path,
    loader: DataLoader,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """直接用导出的 ONNX Runtime 会话提取特征，彻底消除 PyTorch 与端侧 ORT 的原型数值漂移。"""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])

    all_emb: list[np.ndarray] = []
    all_flags: list[np.ndarray] = []
    metas: list[dict] = []
    for batch in loader:
        xs = batch["image"].numpy().astype(np.float32, copy=False)
        bsz = len(batch["state"])
        for i in range(bsz):
            emb, flg = sess.run(None, {"image": xs[i : i + 1]})
            e = emb[0].astype(np.float32)
            e = e / max(float(np.linalg.norm(e)), 1e-8)
            all_emb.append(e)
            all_flags.append(flg[0].astype(np.float32))
            metas.append(
                {
                    "state": batch["state"][i],
                    "split": batch["split"][i],
                    "tier": batch["tier"][i],
                    "profile": batch["profile"][i],
                    "img_path": batch["img_path"][i],
                    "gt_flags": batch["flags"][i].numpy().tolist(),
                }
            )
    return np.stack(all_emb, axis=0), np.stack(all_flags, axis=0), metas


def main() -> None:
    parser = argparse.ArgumentParser(description="MowerUIEncoder v1.2 训练、标定与导出")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "arknights_data",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runs" / "ui_encoder_v1_2",
    )
    parser.add_argument(
        "--backbone",
        choices=["mobilenetv4_conv_small", "convnext_atto_s3"],
        default="mobilenetv4_conv_small",
    )
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--cache-images", action="store_true")
    parser.add_argument(
        "--center-poster-aug",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="v1.2 默认开启 Center-Poster 结构增强（--no-center-poster-aug 可关闭做消融）",
    )
    parser.add_argument(
        "--center-poster-prob",
        type=float,
        default=0.75,
        help="高变动界面触发 Center-Poster 结构增强的概率（默认 0.75）",
    )
    parser.add_argument(
        "--calibrate-thresholds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="训练结束导出 ONNX 后自动运行 Per-Class 阈值与安全红线帕累托标定",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="在 CUDA GPU（A100/L4）上启用 bf16/fp16 混合精度加速训练（导出仍为 FP32 ONNX）",
    )
    parser.add_argument("--model-version", type=str, default="v1.2")
    parser.add_argument("--dry-run", action="store_true", help="2 步本地快速冒烟测试（不下载预训练权重）")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    out_dir = args.out_dir / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = args.data_root / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"请先运行 build_manifest.py 生成 {manifest_path}")

    records = [json.loads(line) for line in manifest_path.open("r", encoding="utf-8") if line.strip()]
    train_recs = [r for r in records if r["split"] == "train"]
    val_recs = [r for r in records if r["split"] != "train"]

    core_states = sorted({r["state"] for r in train_recs if r["tier"] == "core"})
    core_to_idx = {st: i for i, st in enumerate(core_states)}

    print(
        f"Device={device} | Backbone={args.backbone} | Version={args.model_version} | "
        f"CenterPosterAug={args.center_poster_aug}(p={args.center_poster_prob}) | "
        f"Train={len(train_recs)} Val={len(val_recs)} | CoreClasses={len(core_states)}"
    )

    if args.dry_run:
        train_recs = train_recs[:32]
        val_recs = val_recs[:16]
        args.epochs = 1
        args.batch_size = 8
        args.no_pretrained = True

    train_ds = ArknightsUIDataset(
        train_recs,
        args.data_root,
        core_to_idx,
        train=True,
        cache_images=args.cache_images,
        center_poster_aug=args.center_poster_aug,
        center_poster_prob=args.center_poster_prob,
    )
    train_eval_ds = ArknightsUIDataset(
        train_recs,
        args.data_root,
        core_to_idx,
        train=False,
        cache_images=args.cache_images,
        center_poster_aug=False,
    )
    val_ds = ArknightsUIDataset(
        val_recs,
        args.data_root,
        core_to_idx,
        train=False,
        cache_images=args.cache_images,
        center_poster_aug=False,
    )

    # 类别温和逆平方根重采样（高危 1.3x，实机入库难例 1.5x，避免少量真机难例被常规帧淹没）
    st_counts = Counter(r["state"] for r in train_recs)
    sample_weights = []
    for r in train_recs:
        w = 1.0 / (st_counts[r["state"]] ** 0.5)
        if r["flags"][2] == 1:
            w *= 1.3
        if r.get("source") == "hard_example":
            w *= 1.5
        sample_weights.append(w)
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(train_recs),
        replacement=True,
    )

    n_workers = 0 if args.dry_run else 2
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=n_workers,
        persistent_workers=n_workers > 0,
        drop_last=len(train_recs) >= args.batch_size,
    )
    train_eval_loader = DataLoader(train_eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = MowerUIEncoder(
        backbone_name=args.backbone,
        embed_dim=256,
        num_flags=4,
        pretrained=not args.no_pretrained,
    ).to(device)
    arcface = SubCenterArcFace(256, len(core_states), k_subcenters=2, scale=28.0, margin=0.30).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"MowerUIEncoder params: {n_params / 1e6:.2f}M")

    # Head B 正样本权重保持克制（配合 sampler 温和加权，避免将高危先验扭曲到 >50%）
    pos_weight = torch.tensor([1.2, 1.5, 2.0, 1.0], device=device)
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.lr * 0.35},
            {"params": model.gem.parameters(), "lr": args.lr},
            {"params": model.embed_head.parameters(), "lr": args.lr},
            {"params": model.flags_head.parameters(), "lr": args.lr},
            {"params": arcface.parameters(), "lr": args.lr},
        ],
        weight_decay=1e-2,
    )
    warmup_epochs = min(3, max(1, args.epochs // 8))

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs)
        progress = float(ep_idx - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_score = float("-inf")
    best_metrics: dict = {}
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        arcface.train()
        ep_loss = 0.0
        steps = 0
        for batch in train_loader:
            x = batch["image"].to(device, non_blocking=True)
            y_core = batch["core_label"].to(device, non_blocking=True)
            y_flags = batch["flags"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                emb, flogits = model(x)
                # 仅核心类（含全部 11 类 danger_*）进 Sub-Center ArcFace
                core_mask = y_core >= 0
                loss_metric = (
                    ce_loss(arcface(emb[core_mask], y_core[core_mask]), y_core[core_mask])
                    if core_mask.any()
                    else torch.tensor(0.0, device=device)
                )
                loss_flags = bce_loss(flogits, y_flags)
                loss = loss_metric + 1.5 * loss_flags

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(arcface.parameters()), 2.0
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(arcface.parameters()), 2.0
                )
                optimizer.step()

            ep_loss += float(loss.item())
            steps += 1
            if args.dry_run and steps >= 2:
                break
        scheduler.step()

        # 每轮全量评估并落盘最优权重 + 离线校准所需嵌入与逐样本预测
        tr_emb, _, tr_meta = extract_embeddings(model, train_eval_loader, device)
        va_emb, va_flags, va_meta = extract_embeddings(model, val_loader, device)
        proto_bank = build_multi_prototypes(tr_emb, tr_meta, max_protos_per_class=4)
        metrics, pred_rows = evaluate_bank(va_emb, va_flags, va_meta, proto_bank, set(core_states))
        metrics["epoch"] = epoch
        metrics["train_loss"] = round(ep_loss / max(1, steps), 4)
        history.append(metrics)

        # 强约束误报惩罚 + mall_credit 混淆重罚，避免靠狂报 danger 刷召回率
        score = (
            metrics["overall_top1"] * 0.55
            + metrics["head_b_danger_rec"] * 0.25
            + metrics["head_a_danger_rec"] * 0.20
            - metrics["head_b_danger_fpr"] * 1.5
            - metrics["head_a_danger_fpr"] * 1.0
            - metrics["mall_credit_confusion"] * 5.0
        )
        print(
            f"Ep {epoch:02d}/{args.epochs:02d} | loss={metrics['train_loss']:.4f} | "
            f"top1={metrics['overall_top1']:.2f}% | "
            f"dngA={metrics['head_a_danger_rec']:.0f}%(fp={metrics['head_a_danger_fp']}) "
            f"dngB={metrics['head_b_danger_rec']:.0f}%(fp={metrics['head_b_danger_fp']}) "
            f"mallConf={metrics['mall_credit_confusion']} | "
            f"splits={metrics['by_split']}"
        )
        if score > best_score + 1e-6:
            best_score = score
            best_metrics = metrics
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            np.savez_compressed(
                out_dir / "embeddings.npz",
                tr_emb=tr_emb.astype(np.float32),
                va_emb=va_emb.astype(np.float32),
                va_flags=va_flags.astype(np.float32),
            )
            with (out_dir / "val_preds.jsonl").open("w", encoding="utf-8") as pf:
                for pr in pred_rows:
                    pf.write(json.dumps(pr, ensure_ascii=False) + "\n")
            (out_dir / "prototypes.json").write_text(
                json.dumps(
                    {
                        "backbone": args.backbone,
                        "core_states": core_states,
                        "core_sim_p05": metrics["core_sim_p05"],
                        "few_sim_p05": metrics["few_sim_p05"],
                        "wrong_sim_p95": metrics["wrong_sim_p95"],
                        "prototypes": proto_bank,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    # 加载最佳权重并导出验证 ONNX
    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device, weights_only=True))
    onnx_path = out_dir / "mower_ui_encoder_fp32.onnx"
    onnx_report = export_and_verify_onnx(model, onnx_path, device)

    # 直接用导出的 ONNX 模型重建无损原型库（prototypes_onnx_lossless.json），确保端侧零漂移
    ort_tr_emb, _, ort_tr_meta = extract_embeddings_onnx(onnx_path, train_eval_loader)
    ort_va_emb, ort_va_flags, ort_va_meta = extract_embeddings_onnx(onnx_path, val_loader)
    ort_proto_bank = build_multi_prototypes(ort_tr_emb, ort_tr_meta, max_protos_per_class=4)
    (out_dir / "prototypes_onnx_lossless.json").write_text(
        json.dumps(ort_proto_bank, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    calibration_summary: dict | None = None
    if args.calibrate_thresholds:
        th_payload, calib_report, calib_md = calibrate_thresholds(
            ort_va_emb,
            ort_va_flags,
            ort_va_meta,
            ort_proto_bank,
        )
        (out_dir / "calibration_thresholds.json").write_text(
            json.dumps(th_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "calibration_report.json").write_text(
            json.dumps(calib_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "calibration_report.md").write_text(calib_md, encoding="utf-8")
        calibration_summary = {
            "safety_constraints": calib_report["safety_constraints"],
            "thresholds": th_payload["thresholds"],
            "num_state_overrides": len(th_payload["state_thresholds"]),
            "per_class_eval": {
                k: calib_report["calibrated_per_class_eval"][k]
                for k in (
                    "safe_accept_recall",
                    "safe_wrong_accept_rate",
                    "safe_unknown_rate",
                    "union_danger_recall",
                    "union_danger_fn",
                    "union_danger_fpr",
                    "mall_credit_vs_danger_mall_confusion",
                )
            },
        }

    final_summary = {
        "model_version": args.model_version,
        "backbone": args.backbone,
        "params_m": round(n_params / 1e6, 2),
        "center_poster_aug": args.center_poster_aug,
        "center_poster_prob": args.center_poster_prob,
        "best_metrics": best_metrics,
        "onnx": onnx_report,
        "calibration": calibration_summary,
        "history": history,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(final_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== Export & Verification Summary ===")
    print(
        json.dumps(
            {
                "best_metrics": best_metrics,
                "onnx": onnx_report,
                "calibration": calibration_summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
