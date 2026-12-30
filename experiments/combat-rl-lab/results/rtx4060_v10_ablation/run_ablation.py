"""Scientifically Controlled V10/V9b Critic & Tactical Aux Micro-Ablation on RTX 4060 (8 GB VRAM, BF16).

Compares ZERO-ONNX-LATENCY training-only upgrades on V9-Mini (~14.6M combat params, 100% identical ONNX graph):
  - arm0_mse_baseline:   Scalar MSE Critic MLP
  - arm0b_v9a1_symlog2h: Exact V9a-1 SymlogTwoHot(129) Critic (control anchor vs production V9a-1!)
  - arm1_hl_gauss:       51-bin HL-Gauss Distributional Critic ([-12, +12], sigma=0.75*bw)
  - arm2_hl_gauss_aux:   Arm 1 + Training-Only Tactical Auxiliary Heads (win BCE, leak BCE, rem-enemy MSE; 0.15 weight)

Shared BC warmstart (6 rounds x 32 eps, seed=42, loss_v=0 so backbone is 100% critic-agnostic),
identical frozen FP32 bc_anchor, identical pre-seeded SIL buffer, identical env seeds & schedule!
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
RL_LAB_V9_DIR = os.path.abspath(os.path.join(HERE, "..", "rl_lab_v9"))
AUE_DIR_DEFAULT = os.path.abspath(os.path.join(HERE, "..", "aue"))
for p in (HERE, RL_LAB_V9_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models_ablation import CommanderV9MiniAblation, verify_ablation_models  # noqa: E402
from route_dag_v9 import build_pair_bias_table  # noqa: E402
from sil_buffer_v9 import DualKeySILBufferV9  # noqa: E402
from vec_env_v9 import (  # noqa: E402
    AueVecEnvV9,
    H_PAD,
    W_PAD,
    TILES_PAD,
    N_SLOTS,
    N_ENTITIES,
    N_EVENTS,
    GRID_CH,
    SQUAD_DIM,
    GLOBAL_DIM,
    ENTITY_DIM,
    EVENT_DIM,
    DIR_GEOM_DIMS,
)
from train_v9 import (  # noqa: E402
    UNSEEN_V4_8,
    UNSEEN_NEW_8,
    ALL_UNSEEN_16,
    SEEN_PROBE_16,
    ParallelBCStreamerV8,
    obs_to_torch,
    compute_future_wave_targets,
    compute_gae_and_risk_gpu,
    compute_frontier_stage_weights,
    difficulty_schedule,
    eval_suite_v9,
    _run_vectorized_eval_batch,
    stage_eval_seed,
    _safe_kl,
)


ARM_SPECS = {
    "arm0_mse_baseline": {
        "label": "Arm 0 (Scalar MSE)",
        "critic_type": "mse",
        "use_aux": False,
    },
    "arm0b_v9a1_symlog2h": {
        "label": "Arm 0b (V9a-1 Symlog2Hot-129)",
        "critic_type": "symlog_twohot",
        "use_aux": False,
    },
    "arm1_hl_gauss": {
        "label": "Arm 1 (HL-Gauss-51)",
        "critic_type": "hl_gauss",
        "use_aux": False,
    },
    "arm2_hl_gauss_aux": {
        "label": "Arm 2 (HL-Gauss-51 + Aux 0.15)",
        "critic_type": "hl_gauss",
        "use_aux": True,
        "critic_final_orth_gain": 0.0,
        "aux_start": 0.15,
        "aux_end": 0.15,
    },
    "arm3_v10_combined": {
        "label": "Arm 3 (V10: HL-Gauss + Orth0.01 + Aux 0.08->0.02)",
        "critic_type": "hl_gauss",
        "use_aux": True,
        "critic_final_orth_gain": 0.01,
        "aux_start": 0.08,
        "aux_end": 0.02,
    },
}


def seed_everything(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def compute_aux_tactical_targets_gpu(
    buf_done: torch.Tensor,
    buf_ep_win: torch.Tensor,
    buf_ep_leaked: torch.Tensor,
    buf_ep_kr: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-scan episode outcomes so ONLY completed episodes receive auxiliary supervision.

    Returns:
      aux_tgt:  [T, N, 3] float32 -> (final_win, final_leaked, 1.0 - final_kills_ratio)
      aux_mask: [T, N]    float32 -> 1.0 if step belongs to a completed episode inside rollout, else 0.0
    """
    T, N = buf_done.shape
    dev = buf_done.device
    aux_tgt = torch.zeros((T, N, 3), device=dev, dtype=torch.float32)
    aux_mask = torch.zeros((T, N), device=dev, dtype=torch.float32)

    has_term = torch.zeros(N, device=dev, dtype=torch.float32)
    cur_win = torch.zeros(N, device=dev, dtype=torch.float32)
    cur_leaked = torch.zeros(N, device=dev, dtype=torch.float32)
    cur_rem = torch.zeros(N, device=dev, dtype=torch.float32)

    for t in range(T - 1, -1, -1):
        done_b = buf_done[t] > 0.5
        has_term = torch.where(done_b, torch.ones_like(has_term), has_term)
        cur_win = torch.where(done_b, buf_ep_win[t], cur_win)
        cur_leaked = torch.where(done_b, buf_ep_leaked[t], cur_leaked)
        cur_rem = torch.where(done_b, (1.0 - buf_ep_kr[t]).clamp(0.0, 1.0), cur_rem)

        aux_mask[t] = has_term
        aux_tgt[t, :, 0] = cur_win
        aux_tgt[t, :, 1] = cur_leaked
        aux_tgt[t, :, 2] = cur_rem

    return aux_tgt, aux_mask


def run_shared_bc_warmstart(
    pair_bias_table: torch.Tensor,
    train_stages: list[str],
    train_local_to_global: np.ndarray,
    unseen_op_ids: list[str],
    device: torch.device,
    amp_dtype: torch.dtype,
    bc_rounds: int,
    bc_eps_per_round: int,
    bc_workers: int,
    bc_lr: float,
    chunk_len: int,
    mb_chunks: int,
    moe_bias_rate: float,
    seed: int,
    out_dir: str,
    aue_dir: str,
    stages_file: str,
    verified_file: str,
) -> tuple[str, str]:
    """Run critic-agnostic Stage 1A Sequential-TBPTT BC ONCE and save shared backbone + SIL seed chunks."""
    bc_path = os.path.join(out_dir, "shared_bc_mini.pt")
    sil_seed_path = os.path.join(out_dir, "shared_bc_sil_seed.pt")

    print(
        f"\n=== SHARED STAGE 1A BC ({bc_rounds} rounds x {bc_eps_per_round} eps, loss_v=0 critic-agnostic) ===",
        flush=True,
    )
    seed_everything(seed)
    use_amp = device.type == "cuda"
    obs_dtype = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    policy = CommanderV9MiniAblation(critic_type="mse", use_aux=False).to(device)
    policy.set_pair_bias_table(pair_bias_table)
    for p in policy.draft_head.parameters():
        p.requires_grad_(False)
    for p in policy.value_head.parameters():
        p.requires_grad_(False)

    ev_gate_params, other_params = [], []
    for pn, pr in policy.named_parameters():
        if not pr.requires_grad:
            continue
        if "ev_gate" in pn:
            ev_gate_params.append(pr)
        else:
            other_params.append(pr)

    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": bc_lr, "weight_decay": 1e-4},
            {"params": ev_gate_params, "lr": bc_lr * 2.0, "weight_decay": 0.0},
        ],
        eps=1e-5,
        fused=(device.type == "cuda"),
    )

    bc_worker_js = os.path.join(RL_LAB_V9_DIR, "bc_replay_worker_v8.mjs")
    streamer = ParallelBCStreamerV8(
        bc_worker_js, aue_dir, stages_file, verified_file,
        stage_list=train_stages, exclude_ops=unseen_op_ids,
        n_workers=bc_workers, seed=seed + 555, ev_aug_prob=0.35,
    )

    sil_seed_records = []
    t_bc_start = time.time()
    for rnd in range(1, bc_rounds + 1):
        t0 = time.time()
        episodes = streamer.sample_episodes(bc_eps_per_round, augment=True)
        t_gen = time.time() - t0
        if not episodes:
            continue

        is_cal = (rnd > max(1, bc_rounds - 2)) and (bc_rounds >= 3)
        w_vec = [0.22, 3.0, 2.4, 2.0, 3.2] if is_cal else [0.15, 4.0, 3.0, 2.5, 4.5]
        act5_w_t = torch.tensor(w_vec, device=device, dtype=torch.float32)

        frac = (rnd - 1) / max(1, bc_rounds)
        lr_s = 0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * frac))
        opt.param_groups[0]["lr"] = bc_lr * lr_s
        opt.param_groups[1]["lr"] = bc_lr * 2.0 * lr_s

        t1 = time.time()
        policy.train()
        bc_mb = max(2, min(mb_chunks, 16))
        obs_keys = list(episodes[0][0].keys())

        bc_loss_sum = torch.zeros((), device=device)
        fw_loss_sum = torch.zeros((), device=device)
        fw_cnt = torch.zeros((), device=device)
        acc_sum = torch.zeros((), device=device)
        dep_hit_sum = torch.zeros((), device=device)
        dep_cnt_sum = torch.zeros((), device=device)
        n_steps_opt = 0

        for b_start in range(0, len(episodes), bc_mb):
            batch_eps = episodes[b_start : b_start + bc_mb]
            Bc = len(batch_eps)
            if Bc < 2:
                continue
            max_L = max(len(ep[2]) for ep in batch_eps)
            n_chunks = (max_L + chunk_len - 1) // chunk_len
            h_mem = policy.init_memory(Bc, device)
            rec_h = (
                [np.zeros((len(ep[2]), policy.n_latents, policy.d_model), dtype=np.float16) for ep in batch_eps]
                if rnd == bc_rounds
                else None
            )

            for ci in range(n_chunks):
                s, e = ci * chunk_len, (ci + 1) * chunk_len
                valid_mask = np.zeros((chunk_len, Bc), dtype=np.float32)
                done_np = np.zeros((chunk_len, Bc), dtype=np.float32)
                act_np = np.zeros((chunk_len, Bc, 4), dtype=np.int64)
                si_np = np.zeros((chunk_len, Bc), dtype=np.int32)
                obs_np = {
                    k: np.zeros((chunk_len, Bc, *batch_eps[0][0][k].shape[1:]), dtype=batch_eps[0][0][k].dtype)
                    for k in obs_keys
                }

                for bi, (ep_obs, ep_act, ep_ret, _, ep_si) in enumerate(batch_eps):
                    gsi = int(train_local_to_global[min(max(0, ep_si), len(train_local_to_global) - 1)])
                    si_np[:, bi] = gsi
                    L = len(ep_ret)
                    if s >= L:
                        done_np[:, bi] = 1.0
                        continue
                    end_i = min(e, L)
                    ln = end_i - s
                    valid_mask[:ln, bi] = 1.0
                    act_np[:ln, bi] = ep_act[s:end_i]
                    if end_i == L:
                        done_np[ln - 1 :, bi] = 1.0
                    for k in obs_keys:
                        obs_np[k][:ln, bi] = ep_obs[k][s:end_i]
                        if ln < chunk_len:
                            obs_np[k][ln:, bi] = ep_obs[k][L - 1]

                if valid_mask.sum() < 1:
                    break

                obs_np["stage_idx"] = si_np
                obs_seq = obs_to_torch(obs_np, device, float_dtype=obs_dtype)
                act_seq = torch.from_numpy(act_np).to(device, non_blocking=True)
                done_seq = torch.from_numpy(done_np).to(device, non_blocking=True)
                vm_t = torch.from_numpy(valid_mask).to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    if rec_h is not None:
                        _, ent_seq, _, _, _, fw_logits, moe_counts, parts, h_next_det, _, h_pre_seq = policy.eval_chunk_ablation(
                            obs_seq, act_seq, done_seq, h_mem, return_h_pre=True
                        )
                    else:
                        _, ent_seq, _, _, _, fw_logits, moe_counts, parts, h_next_det, _ = policy.eval_chunk_ablation(
                            obs_seq, act_seq, done_seq, h_mem
                        )
                        h_pre_seq = None

                    lp_a5, lp_sl, lp_td, a5_logits, _, _ = parts
                    a5 = act_seq[:, :, 0]
                    is_act = (a5 > 0).float() * vm_t
                    is_dep = (a5 == 1).float() * vm_t

                    nll_a5 = torch.clamp(-lp_a5, max=15.0)
                    nll_sl = torch.clamp(-lp_sl, max=15.0)
                    nll_td = torch.clamp(-lp_td, max=20.0)
                    cls_w = act5_w_t[a5] * vm_t
                    loss_a5 = (nll_a5 * cls_w).sum() / cls_w.sum().clamp(min=1e-4)
                    loss_sl = (nll_sl * is_act).sum() / is_act.sum().clamp(min=1.0)
                    loss_td = (nll_td * is_dep).sum() / is_dep.sum().clamp(min=1.0)

                    fw_tgt, has_ev = compute_future_wave_targets(obs_seq["events"], obs_seq["global"])
                    fw_m = has_ev * vm_t
                    fw_bce = F.binary_cross_entropy_with_logits(fw_logits, fw_tgt, reduction="none").mean(dim=-1)
                    loss_fw = (fw_bce * fw_m).sum() / fw_m.sum().clamp(min=1.0)

                    # Critic-agnostic BC loss (no value_head grad so all arms start identically!)
                    loss = (
                        loss_a5 + 0.8 * loss_sl + 1.0 * loss_td
                        + 0.15 * loss_fw
                        - 0.01 * (ent_seq * vm_t).sum() / vm_t.sum().clamp(min=1.0)
                    )

                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(other_params + ev_gate_params, 1.0)
                scaler.step(opt)
                scaler.update()

                policy.update_moe_biases(moe_counts, rate=moe_bias_rate)

                if rec_h is not None and h_pre_seq is not None:
                    h_pre_np = h_pre_seq.to(torch.float16).cpu().numpy()
                    for bi, (_, _, ep_ret, _, _) in enumerate(batch_eps):
                        L = len(ep_ret)
                        if s < L:
                            end_i = min(e, L)
                            rec_h[bi][s:end_i] = h_pre_np[: end_i - s, bi]

                h_mem = h_next_det
                with torch.no_grad():
                    bc_loss_sum += (loss_a5 + loss_sl + loss_td).detach()
                    fw_has = (fw_m.sum() > 0.5).float()
                    fw_loss_sum += loss_fw.detach() * fw_has
                    fw_cnt += fw_has
                    pred_a5 = a5_logits.argmax(dim=-1)
                    acc_sum += ((pred_a5 == a5).float() * vm_t).sum() / vm_t.sum().clamp(min=1.0)
                    dep_hit_sum += (((pred_a5 == 1) & (a5 == 1)).float() * vm_t).sum()
                    dep_cnt_sum += is_dep.sum()
                    n_steps_opt += 1

            if rec_h is not None:
                for bi, (ep_obs, ep_act, ep_ret, _, ep_si) in enumerate(batch_eps):
                    if b_start + bi < 32:
                        done_e = np.zeros(len(ep_ret), dtype=np.float32)
                        done_e[-1] = 1.0
                        gsi = int(train_local_to_global[min(max(0, ep_si), len(train_local_to_global) - 1)])
                        sil_seed_records.append({
                            "stage_idx": int(1000 + ep_si),
                            "global_stage_idx": gsi,
                            "obs": ep_obs,
                            "act": ep_act,
                            "done": done_e,
                            "ret": ep_ret,
                            "h_mem": rec_h[bi],
                        })

        denom = max(1, n_steps_opt)
        dep_c = float(dep_cnt_sum.item())
        dep_r = (dep_hit_sum.item() / dep_c * 100.0) if dep_c > 0 else 0.0
        print(
            f"  [SHARED-BC rnd {rnd:2d}/{bc_rounds}{'|CAL' if is_cal else ''}] eps={len(episodes)} "
            f"(gen={t_gen:.1f}s opt={time.time()-t1:.1f}s) | bc_loss={bc_loss_sum.item()/denom:.3f} "
            f"acc={acc_sum.item()/denom*100:5.1f}% dep_rec={dep_r:5.1f}%",
            flush=True,
        )

    streamer.close()
    # Save ONLY shared backbone/actor/memory/router_bias weights (strictly strip value_head & aux_head!)
    shared_sd = {
        k: v.detach().cpu()
        for k, v in policy.state_dict().items()
        if not k.startswith("value_head.") and not k.startswith("aux_head.")
    }
    torch.save(shared_sd, bc_path)
    torch.save(sil_seed_records, sil_seed_path)
    print(
        f"=== SHARED BC DONE in {time.time() - t_bc_start:.1f}s | saved {len(shared_sd)} tensors + {len(sil_seed_records)} SIL seed eps ===",
        flush=True,
    )
    del policy, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return bc_path, sil_seed_path


def eval_unseen_and_try2_fused(
    eval_env: AueVecEnvV9,
    policy: CommanderV9MiniAblation,
    device: torch.device,
    amp_dtype: torch.dtype,
    unseen_v4: list[str],
    unseen_new: list[str],
):
    """Run Try-1 (shared bit-identical U-V4 + U-NEW), Try-2 Real EV, and Try-2 Zero EV in 3 vectorized batches."""
    stage_ids = unseen_v4 + unseen_new
    policy.eval()
    B = eval_env.num_envs
    t1_full, t1_res, t2_real_res, t2_zero_res = {}, {}, {}, {}

    for start in range(0, len(stage_ids), B):
        batch = stage_ids[start : start + B]
        n_real = len(batch)

        specs_t1 = [{"stage_id": sid, "domain_rand": False, "seed": stage_eval_seed(sid)} for sid in batch]
        while len(specs_t1) < B:
            specs_t1.append(specs_t1[0])
        res1, _ = _run_vectorized_eval_batch(eval_env, policy, device, amp_dtype, specs_t1, n_real)

        reports = [eval_env.get_trial_report(i)["trial_info"] for i in range(n_real)]
        for i, sid in enumerate(batch):
            r = res1[i]
            t1_full[sid] = r
            t1_res[sid] = {"win": r["win"], "3s": r["three_star"], "kr": r["kills_ratio"], "ret": r["ret"]}

        specs_t2r = [
            {
                "stage_id": sid, "domain_rand": False, "seed": stage_eval_seed(sid),
                "keep_squad": True, "is_try2": True, "trial_info": reports[i],
            }
            for i, sid in enumerate(batch)
        ]
        while len(specs_t2r) < B:
            specs_t2r.append(specs_t2r[0])
        res2r, _ = _run_vectorized_eval_batch(eval_env, policy, device, amp_dtype, specs_t2r, n_real)
        for i, sid in enumerate(batch):
            r = res2r[i]
            t2_real_res[sid] = {"win": r["win"], "3s": r["three_star"], "kr": r["kills_ratio"], "ret": r["ret"]}

        specs_t2z = []
        for i, sid in enumerate(batch):
            zi = dict(reports[i])
            zi["evFeats"] = [0.0] * len(zi["evFeats"])
            zi["evTiles"] = [0] * len(zi["evTiles"])
            zi["prevFailHeatmap"] = [0.0] * len(zi["prevFailHeatmap"])
            specs_t2z.append({
                "stage_id": sid, "domain_rand": False, "seed": stage_eval_seed(sid),
                "keep_squad": True, "is_try2": True, "trial_info": zi,
            })
        while len(specs_t2z) < B:
            specs_t2z.append(specs_t2z[0])
        res2z, _ = _run_vectorized_eval_batch(eval_env, policy, device, amp_dtype, specs_t2z, n_real)
        for i, sid in enumerate(batch):
            r = res2z[i]
            t2_zero_res[sid] = {"win": r["win"], "3s": r["three_star"], "kr": r["kills_ratio"], "ret": r["ret"]}

    policy.train()

    def agg_suite(sids):
        vals = [t1_full[s] for s in sids]
        return {
            "win_rate": round(float(np.mean([v["win"] for v in vals])), 4),
            "three_star_rate": round(float(np.mean([v["three_star"] for v in vals])), 4),
            "avg_kills_ratio": round(float(np.mean([v["kills_ratio"] for v in vals])), 4),
            "avg_return": round(float(np.mean([v["ret"] for v in vals])), 3),
        }

    def agg_t2(d):
        if not d:
            return {"n": 0, "win": 0.0, "3s": 0.0, "kr": 0.0, "ret": 0.0}
        return {
            "n": len(d),
            "win": round(float(np.mean([v["win"] for v in d.values()])), 3),
            "3s": round(float(np.mean([v["3s"] for v in d.values()])), 3),
            "kr": round(float(np.mean([v["kr"] for v in d.values()])), 3),
            "ret": round(float(np.mean([v["ret"] for v in d.values()])), 2),
        }

    fail_sids = [sid for sid, v in t1_res.items() if v["3s"] == 0]
    e_t2_abl = {
        "try1": agg_t2(t1_res),
        "try2_real_ev": agg_t2(t2_real_res),
        "try2_zero_ev": agg_t2(t2_zero_res),
        "failed_try1_subset": {
            "try1": agg_t2({s: t1_res[s] for s in fail_sids}),
            "try2_real_ev": agg_t2({s: t2_real_res[s] for s in fail_sids}),
            "try2_zero_ev": agg_t2({s: t2_zero_res[s] for s in fail_sids}),
        },
    }
    return agg_suite(unseen_v4), agg_suite(unseen_new), e_t2_abl


def run_full_eval(
    policy: CommanderV9MiniAblation,
    eval_seen_env: AueVecEnvV9,
    eval_unseen_seenops: AueVecEnvV9,
    eval_double_unseen: AueVecEnvV9,
    device: torch.device,
    amp_dtype: torch.dtype,
    probe_seen: list[str],
    unseen_v4: list[str],
    unseen_new: list[str],
    unseen_all: list[str],
) -> dict[str, Any]:
    t0 = time.time()
    e_seen, _ = eval_suite_v9(eval_seen_env, policy, device, amp_dtype, probe_seen)
    e_2x0_all, _ = eval_suite_v9(eval_double_unseen, policy, device, amp_dtype, unseen_all)
    e_uv4, e_unew, e_t2_abl = eval_unseen_and_try2_fused(
        eval_unseen_seenops, policy, device, amp_dtype, unseen_v4, unseen_new
    )
    eval_s = round(time.time() - t0, 1)

    def slim(d):
        return {
            "win_rate": round(float(d["win_rate"]), 4),
            "three_star_rate": round(float(d["three_star_rate"]), 4),
            "avg_kills_ratio": round(float(d["avg_kills_ratio"]), 4),
            "avg_return": round(float(d["avg_return"]), 3),
        }

    return {
        "eval_s": eval_s,
        "SEEN16": slim(e_seen),
        "U_V4_8": e_uv4,
        "U_NEW_8": e_unew,
        "2x0_16": slim(e_2x0_all),
        "TRY2_ABL_16": e_t2_abl,
    }


def ppo_macro_batch_step_ablation(
    policy: CommanderV9MiniAblation,
    active_opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    clip_params: list[torch.nn.Parameter],
    chk_obs: dict[str, torch.Tensor],
    chk_act: torch.Tensor,
    chk_logp: torch.Tensor,
    chk_adv: torch.Tensor,
    chk_ret: torch.Tensor,
    chk_done: torch.Tensor,
    chk_risk: torch.Tensor,
    chk_aux_tgt: torch.Tensor,
    chk_aux_mask: torch.Tensor,
    chk_h_init: torch.Tensor,
    macro_mb: torch.Tensor,
    mb_chunks: int,
    grad_accum: int,
    in_warmup: bool,
    clip_coef: float,
    ent_coef: float,
    fw_coef: float,
    kl_bc_coef: float,
    aux_coef: float,
    moe_bias_rate: float,
    chk_anc_a5: torch.Tensor | None,
    chk_anc_sl: torch.Tensor | None,
    chk_anc_td: torch.Tensor | None,
    use_amp: bool,
    amp_dtype: torch.dtype,
):
    assert macro_mb.numel() == mb_chunks * grad_accum
    ga = grad_accum

    # Fix 1: Macro-batch advantage normalization BEFORE slicing
    macro_adv = chk_adv.index_select(1, macro_mb)
    macro_adv = (macro_adv - macro_adv.mean()) / (macro_adv.std() + 1e-8)

    # Fix 2: Macro-batch denominators BEFORE slicing
    macro_ev_all = chk_obs["events"].index_select(1, macro_mb)
    macro_gl_all = chk_obs["global"].index_select(1, macro_mb)
    _, macro_has_ev_all = compute_future_wave_targets(macro_ev_all, macro_gl_all)
    macro_fw_denom = macro_has_ev_all.sum().clamp(min=1.0)
    macro_has_ev_any = (macro_has_ev_all.sum() > 0.5).float()

    macro_aux_mask_all = chk_aux_mask.index_select(1, macro_mb)
    macro_aux_denom = macro_aux_mask_all.sum().clamp(min=1.0)
    macro_has_aux_any = (macro_aux_mask_all.sum() > 0.5).float()

    has_anc = (not in_warmup) and (chk_anc_a5 is not None)
    if has_anc:
        macro_a5 = chk_act.index_select(1, macro_mb)[:, :, 0]
        macro_is_a = (macro_a5 > 0).float()
        macro_is_d = (macro_a5 == 1).float()
        macro_ev_f = macro_ev_all.float()
        macro_has_fail = ((macro_ev_f[..., 3] > 0.5) | (macro_ev_f[..., 4] > 0.5)).any(dim=-1).float()
        macro_sq_f = chk_obs["squad"].index_select(1, macro_mb).float()
        macro_low_hp = ((macro_sq_f[..., 27] > 0.5) & (macro_sq_f[..., 30] < 0.30)).any(dim=-1).float()
        macro_w_a5_kl = (1.0 - macro_low_hp) * (1.0 - 0.95 * macro_has_fail)
        macro_w_sp_kl = (1.0 - macro_has_fail)
        macro_w_a5_denom = macro_w_a5_kl.sum().clamp(min=1.0)
        macro_w_sl_denom = (macro_is_a * macro_w_sp_kl).sum().clamp(min=1.0)
        macro_w_td_denom = (macro_is_d * macro_w_sp_kl).sum().clamp(min=1.0)
    else:
        macro_w_a5_denom = macro_w_sl_denom = macro_w_td_denom = None

    active_opt.zero_grad(set_to_none=True)
    dev = macro_adv.device
    v_loss_acc = torch.zeros((), device=dev)
    kl_acc = torch.zeros((), device=dev)
    aux_loss_acc = torch.zeros((), device=dev)
    aux_win_hit_acc = torch.zeros((), device=dev)
    aux_leak_hit_acc = torch.zeros((), device=dev)
    macro_moe_counts = None

    for g in range(ga):
        s_g = g * mb_chunks
        e_g = s_g + mb_chunks
        mb = macro_mb[s_g:e_g]

        mb_obs = {k: v.index_select(1, mb) for k, v in chk_obs.items()}
        mb_act = chk_act.index_select(1, mb)
        mb_done = chk_done.index_select(1, mb)
        mb_h0 = chk_h_init.index_select(0, mb)
        mb_ret = chk_ret.index_select(1, mb)
        mb_risk = chk_risk.index_select(1, mb)
        mb_aux_tgt = chk_aux_tgt.index_select(1, mb)
        mb_aux_mask = chk_aux_mask.index_select(1, mb)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            new_logp, ent, _, v_logits, risk_logits, fw_logits, moe_counts, parts, _, aux_logits = (
                policy.eval_chunk_ablation(mb_obs, mb_act, mb_done, mb_h0)
            )
            v_loss = policy.value_head.loss(v_logits.reshape(-1, v_logits.shape[-1]), mb_ret.reshape(-1))
            risk_loss = F.binary_cross_entropy_with_logits(risk_logits, mb_risk)

            fw_tgt, has_ev = compute_future_wave_targets(mb_obs["events"], mb_obs["global"])
            fw_bce = F.binary_cross_entropy_with_logits(fw_logits, fw_tgt, reduction="none").mean(dim=-1)
            fw_loss_contrib = (fw_bce * has_ev).sum() / macro_fw_denom

            # Training-only tactical auxiliary loss on recurrent latent summary (Arm 2)
            aux_loss_contrib = v_loss.new_zeros(())
            if policy.use_aux and aux_logits is not None:
                bce_win = F.binary_cross_entropy_with_logits(aux_logits[..., 0], mb_aux_tgt[..., 0], reduction="none")
                bce_leak = F.binary_cross_entropy_with_logits(aux_logits[..., 1], mb_aux_tgt[..., 1], reduction="none")
                mse_rem = (torch.sigmoid(aux_logits[..., 2]) - mb_aux_tgt[..., 2]).pow(2)
                per_aux = (bce_win + bce_leak + 2.0 * mse_rem) / 3.0
                aux_loss_contrib = (per_aux * mb_aux_mask).sum() / macro_aux_denom

            if in_warmup:
                loss_g = (v_loss + 0.3 * risk_loss) / float(ga) + aux_coef * aux_loss_contrib
                approx_kl_t = v_loss.new_zeros(())
            else:
                mb_adv = macro_adv[:, s_g:e_g]
                log_ratio = new_logp - chk_logp.index_select(1, mb)
                ratio = log_ratio.exp()
                approx_kl_t = ((ratio - 1.0) - log_ratio).detach().mean()
                pg_loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef),
                ).mean()

                ev_mb = mb_obs["events"].float()
                has_fail_ev = ((ev_mb[..., 3] > 0.5) | (ev_mb[..., 4] > 0.5)).any(dim=-1).float()
                ent_scale = 1.0 + 0.5 * has_fail_ev
                loss_g = (
                    (pg_loss + 0.5 * v_loss - (ent_coef * ent_scale * ent).mean() + 0.3 * risk_loss) / float(ga)
                    + fw_coef * fw_loss_contrib
                    + aux_coef * aux_loss_contrib
                )

                if has_anc:
                    _, _, _, cur_a5, cur_sl, cur_td = parts
                    a5_t = mb_act[:, :, 0]
                    is_a = (a5_t > 0).float()
                    is_d = (a5_t == 1).float()
                    sq_mb = mb_obs["squad"].float()
                    low_hp_any = ((sq_mb[..., 27] > 0.5) & (sq_mb[..., 30] < 0.30)).any(dim=-1).float()
                    w_a5_kl = (1.0 - low_hp_any) * (1.0 - 0.95 * has_fail_ev)
                    w_sp_kl = (1.0 - has_fail_ev)

                    kl_a5 = (_safe_kl(cur_a5, chk_anc_a5.index_select(1, mb)) * w_a5_kl).sum() / macro_w_a5_denom
                    kl_sl = (_safe_kl(cur_sl, chk_anc_sl.index_select(1, mb)) * is_a * w_sp_kl).sum() / macro_w_sl_denom
                    kl_td = (_safe_kl(cur_td, chk_anc_td.index_select(1, mb)) * is_d * w_sp_kl).sum() / macro_w_td_denom
                    loss_g = loss_g + kl_bc_coef * (0.10 * kl_a5 + 0.8 * kl_sl + 0.8 * kl_td)

        scaler.scale(loss_g).backward()

        with torch.no_grad():
            v_loss_acc += v_loss.detach() / float(ga)
            kl_acc += approx_kl_t / float(ga)
            aux_loss_acc += aux_loss_contrib.detach()
            if policy.use_aux and aux_logits is not None:
                pred_w = (aux_logits[..., 0] > 0.0).float()
                pred_l = (aux_logits[..., 1] > 0.0).float()
                aux_win_hit_acc += ((pred_w == mb_aux_tgt[..., 0]).float() * mb_aux_mask).sum() / macro_aux_denom
                aux_leak_hit_acc += ((pred_l == mb_aux_tgt[..., 1]).float() * mb_aux_mask).sum() / macro_aux_denom
            if not in_warmup:
                macro_moe_counts = moe_counts if macro_moe_counts is None else (macro_moe_counts + moe_counts)

    scaler.unscale_(active_opt)
    nn.utils.clip_grad_norm_(clip_params, 0.5)
    scaler.step(active_opt)
    scaler.update()

    if (not in_warmup) and (macro_moe_counts is not None):
        policy.update_moe_biases(macro_moe_counts, rate=moe_bias_rate)

    return v_loss_acc, kl_acc, aux_loss_acc, aux_win_hit_acc, aux_leak_hit_acc, macro_has_aux_any


def sil_macro_batch_step_ablation(
    policy: CommanderV9MiniAblation,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    clip_params: list[torch.nn.Parameter],
    s_obs_full: dict[str, torch.Tensor],
    s_act_full: torch.Tensor,
    s_done_full: torch.Tensor,
    s_ret_full: torch.Tensor,
    s_h_full: torch.Tensor,
    mb_chunks: int,
    grad_accum: int,
    use_amp: bool,
    amp_dtype: torch.dtype,
):
    ga = grad_accum
    assert s_act_full.shape[1] == mb_chunks * ga
    macro_sil_act_w = torch.where(s_act_full[:, :, 0] > 0, 4.0, 0.4)
    macro_act_w_denom = macro_sil_act_w.sum().clamp(min=1.0)

    if ga > 1:
        macro_pos_sum = torch.zeros((), device=s_act_full.device, dtype=torch.float32)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            for g in range(ga):
                sl = slice(g * mb_chunks, (g + 1) * mb_chunks)
                so = {k: v[:, sl] for k, v in s_obs_full.items()}
                _, _, s_val0, _, _, _, _, _, _, _ = policy.eval_chunk_ablation(
                    so, s_act_full[:, sl], s_done_full[:, sl], s_h_full[sl]
                )
                sil_adv0 = torch.clamp(s_ret_full[:, sl] - s_val0.detach(), min=0.0, max=6.0)
                macro_pos_sum += (sil_adv0 > 1e-4).float().sum()
        macro_pos_denom = macro_pos_sum.clamp(min=1.0)
    else:
        macro_pos_denom = None

    optimizer.zero_grad(set_to_none=True)
    for g in range(ga):
        sl = slice(g * mb_chunks, (g + 1) * mb_chunks)
        so = {k: v[:, sl] for k, v in s_obs_full.items()}
        sa = s_act_full[:, sl]
        sd = s_done_full[:, sl]
        sr = s_ret_full[:, sl]
        sh = s_h_full[sl]

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            s_lp, _, s_val, s_vl, _, _, _, _, _, _ = policy.eval_chunk_ablation(so, sa, sd, sh)
            sil_adv = torch.clamp(sr - s_val.detach(), min=0.0, max=6.0)
            pos_mask = (sil_adv > 1e-4).float()
            sil_act_w = torch.where(sa[:, :, 0] > 0, 4.0, 0.4)
            sil_pg = -(sil_adv * sil_act_w * torch.clamp(s_lp, min=-15.0)).sum() / macro_act_w_denom
            sil_v = policy.value_head.loss_masked(s_vl, sr, pos_mask, denom_override=macro_pos_denom)
            s_loss_g = 0.4 * sil_pg + 0.1 * sil_v
        scaler.scale(s_loss_g).backward()

    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(clip_params, 0.5)
    scaler.step(optimizer)
    scaler.update()


def run_single_arm(
    arm_key: str,
    shared_bc_sd: dict[str, torch.Tensor],
    sil_seed_records: list[dict],
    pair_bias_table: torch.Tensor,
    stage_to_global: dict[str, int],
    train_stages: list[str],
    train_local_to_global: np.ndarray,
    probe_seen: list[str],
    unseen_v4: list[str],
    unseen_new: list[str],
    unseen_all: list[str],
    upd0_eval_shared: dict[str, Any] | None,
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype,
    out_dir: str,
) -> dict[str, Any]:
    spec = ARM_SPECS[arm_key]
    print(f"\n==========================================================================", flush=True)
    print(f"STARTING {arm_key} ({spec['label']}) | updates={args.updates} | seed={args.seed}", flush=True)
    print(f"==========================================================================", flush=True)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    seed_everything(args.seed)
    use_amp = device.type == "cuda"
    obs_buf_dtype = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32

    policy = CommanderV9MiniAblation(
        critic_type=spec["critic_type"],
        use_aux=spec["use_aux"],
        hl_bins=51,
        hl_vmin=-12.0,
        hl_vmax=12.0,
        hl_sigma_ratio=0.75,
        critic_final_orth_gain=float(spec.get("critic_final_orth_gain", 0.0)),
    ).to(device)
    policy.set_pair_bias_table(pair_bias_table)
    for p in policy.draft_head.parameters():
        p.requires_grad_(False)

    # Load exact shared BC backbone; verify ONLY value_head / aux_head are freshly initialized!
    missing, unexpected = policy.load_state_dict(shared_bc_sd, strict=False)
    bad_missing = [k for k in missing if not (k.startswith("value_head.") or k.startswith("aux_head."))]
    assert not bad_missing, f"Unexpected missing keys in {arm_key}: {bad_missing}"
    assert not unexpected, f"Unexpected extra keys in {arm_key}: {unexpected}"

    # Frozen FP32 bc_anchor (exact same actor weights across ALL arms!)
    bc_anchor = copy.deepcopy(policy).float().eval()
    bc_anchor.set_pair_bias_table(pair_bias_table)
    for pa in bc_anchor.parameters():
        pa.requires_grad_(False)

    # Identical pre-seeded GPU SIL buffer
    sil_buf = DualKeySILBufferV9(
        device=device,
        max_chunks_per_key=16,
        max_total_chunks=args.sil_max_chunks,
        chunk_len=args.chunk_len,
        n_latents=policy.n_latents,
        d_model=policy.d_model,
        store_dtype=obs_buf_dtype if use_amp else torch.float32,
    )
    for rec in sil_seed_records:
        sil_buf.add_episode_chunks(
            stage_idx=rec["stage_idx"],
            is_try2=0,
            obs_dict=rec["obs"],
            act_arr=rec["act"],
            done_arr=rec["done"],
            ret_arr=rec["ret"],
            h_mem_arr=rec["h_mem"],
            global_stage_idx=rec["global_stage_idx"],
        )

    worker_js = os.path.join(RL_LAB_V9_DIR, "sim_worker_v9.mjs")
    N = args.workers * args.envs_per_worker
    T, C = args.rollout_steps, args.chunk_len
    n_chunks_per_env = T // C
    total_chunks = N * n_chunks_per_env
    macro_chunks = args.mb_chunks * args.grad_accum
    assert total_chunks % macro_chunks == 0, f"{total_chunks} not divisible by {macro_chunks}"

    env = AueVecEnvV9(
        worker_js, args.aue, args.stages, args.ops, train_stages, "train",
        n_workers=args.workers, envs_per_worker=args.envs_per_worker, step_frames=30,
        domain_rand=0.08, random_squad=True, seed=args.seed,
        stage_to_global=stage_to_global,
    )
    ew, eepw = args.eval_workers, args.eval_envs_per_worker
    eval_seen_env = AueVecEnvV9(worker_js, args.aue, args.stages, args.ops, probe_seen, "train", ew, eepw, 30, 0.0, False, args.seed + 77777, stage_to_global=stage_to_global)
    eval_unseen_seenops = AueVecEnvV9(worker_js, args.aue, args.stages, args.ops, unseen_all, "train", ew, eepw, 30, 0.0, False, args.seed + 88888, stage_to_global=stage_to_global)
    eval_double_unseen = AueVecEnvV9(worker_js, args.aue, args.stages, args.ops, unseen_all, "unseen", ew, eepw, 30, 0.0, False, args.seed + 99999, stage_to_global=stage_to_global)

    critic_params, ev_gate_params, router_params, actor_params = [], [], [], []
    for pname, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        if pname.startswith("value_head") or pname.startswith("risk_head") or pname.startswith("aux_head"):
            critic_params.append(param)
        elif "ev_gate" in pname:
            ev_gate_params.append(param)
        elif "router" in pname:
            router_params.append(param)
        else:
            actor_params.append(param)

    all_combat_params = critic_params + actor_params + router_params + ev_gate_params
    use_fused = device.type == "cuda"
    critic_warm_opt = torch.optim.AdamW(critic_params, lr=args.lr * 3.0, eps=1e-5, weight_decay=1e-4, fused=use_fused)
    optimizer = torch.optim.AdamW(
        [
            {"params": critic_params, "lr": args.lr * 1.5, "weight_decay": 1e-4},
            {"params": actor_params, "lr": args.lr, "weight_decay": 1e-4},
            {"params": router_params, "lr": args.lr * 0.5, "weight_decay": 1e-4},
            {"params": ev_gate_params, "lr": args.lr * 2.0, "weight_decay": 0.0},
        ],
        eps=1e-5,
        fused=use_fused,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    eval_snapshots: dict[str, Any] = {}
    if upd0_eval_shared is not None:
        eval_snapshots["0"] = upd0_eval_shared
    else:
        eval_snapshots["0"] = run_full_eval(
            policy, eval_seen_env, eval_unseen_seenops, eval_double_unseen,
            device, amp_dtype, probe_seen, unseen_v4, unseen_new, unseen_all,
        )

    stage_win_ema = np.zeros(len(train_stages), dtype=np.float32)
    stage_3s_ema = np.zeros(len(train_stages), dtype=np.float32)
    stage_kr_ema = np.full(len(train_stages), 0.3, dtype=np.float32)
    warmup_done = args.critic_warmup_max <= 0
    warmup_exit_upd = 0 if warmup_done else None

    diff_now = difficulty_schedule(1, args.updates, args.start_diff)
    env.set_config(
        difficulty_scale=diff_now,
        enable_try2=True,
        multi_trial_k=3,
        biased_squad_prob=0.30,
        vision_coarse_prob=0.0,
    )
    obs = env.reset(domain_rand=True)
    h_mem = policy.init_memory(N, device)
    h_anc = policy.init_memory(N, device)
    ep_rets = np.zeros(N, dtype=np.float32)
    recent_wins, recent_3s, recent_kr, recent_rets = [], [], [], []

    # GPU-resident rollout buffers
    buf_obs_gpu = {
        "grid": torch.empty((T, N, GRID_CH, H_PAD, W_PAD), device=device, dtype=obs_buf_dtype),
        "squad": torch.empty((T, N, N_SLOTS, SQUAD_DIM), device=device, dtype=obs_buf_dtype),
        "global": torch.empty((T, N, GLOBAL_DIM), device=device, dtype=obs_buf_dtype),
        "entities": torch.empty((T, N, N_ENTITIES, ENTITY_DIM), device=device, dtype=obs_buf_dtype),
        "entity_tiles": torch.empty((T, N, N_ENTITIES), device=device, dtype=torch.int16),
        "events": torch.empty((T, N, N_EVENTS, EVENT_DIM), device=device, dtype=obs_buf_dtype),
        "event_tiles": torch.empty((T, N, N_EVENTS), device=device, dtype=torch.int16),
        "mask_type": torch.empty((T, N, 4), device=device, dtype=obs_buf_dtype),
        "mask_slot": torch.empty((T, N, 4, N_SLOTS), device=device, dtype=obs_buf_dtype),
        "mask_tile": torch.empty((T, N, N_SLOTS, TILES_PAD), device=device, dtype=obs_buf_dtype),
        "dir_bias": torch.empty((T, N, TILES_PAD, 4, DIR_GEOM_DIMS), device=device, dtype=torch.uint8),
        "stage_idx": torch.empty((T, N), device=device, dtype=torch.int32),
    }
    buf_h_all_gpu = torch.empty((T, N, policy.n_latents, policy.d_model), device=device, dtype=obs_buf_dtype if use_amp else torch.float32)
    buf_act_gpu = torch.empty((T, N, 4), device=device, dtype=torch.long)
    buf_logp_gpu = torch.empty((T, N), device=device, dtype=torch.float32)
    buf_val_gpu = torch.empty((T, N), device=device, dtype=torch.float32)
    gpu_env_arange = torch.arange(N, device=device)

    buf_rew_np = np.empty((T, N), dtype=np.float32)
    buf_done_np = np.empty((T, N), dtype=np.float32)
    buf_op_died_np = np.empty((T, N), dtype=np.float32)
    buf_leaked_np = np.empty((T, N), dtype=np.float32)
    buf_ep_win_np = np.zeros((T, N), dtype=np.float32)
    buf_ep_leaked_np = np.zeros((T, N), dtype=np.float32)
    buf_ep_kr_np = np.zeros((T, N), dtype=np.float32)
    buf_stage_idx_np = np.zeros((T, N), dtype=np.int32)
    buf_is_try2_np = np.zeros((T, N), dtype=np.int32)
    buf_3s_done_np = np.zeros((T, N), dtype=np.float32)

    per_update_log = []
    ret_quantiles_upd1 = None
    t_arm_start = time.time()
    eval_points = set(int(x) for x in args.eval_points.split(",") if x.strip())

    for upd in range(1, args.updates + 1):
        t_u0 = time.time()
        in_warmup = not warmup_done
        diff_now = difficulty_schedule(upd, args.updates, args.start_diff)
        env.set_config(
            difficulty_scale=diff_now,
            enable_try2=True,
            multi_trial_k=3,
            biased_squad_prob=0.30,
            vision_coarse_prob=0.0,
        )

        frac = min(1.0, max(0.0, (upd - 1 - args.critic_warmup_max)) / max(1, args.updates - args.critic_warmup_max))
        lr_scale = 0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * frac))
        if not in_warmup:
            optimizer.param_groups[0]["lr"] = args.lr * 1.5 * lr_scale
            optimizer.param_groups[1]["lr"] = args.lr * lr_scale
            optimizer.param_groups[2]["lr"] = args.lr * 0.5 * lr_scale
            optimizer.param_groups[3]["lr"] = args.lr * 2.0 * lr_scale
        ent_coef = 0.008 + (0.002 - 0.008) * frac
        kl_bc_coef = 0.05 + (0.005 - 0.05) * frac
        fw_coef = 0.15
        if spec["use_aux"]:
            a_s = float(spec.get("aux_start", args.aux_coef))
            a_e = float(spec.get("aux_end", args.aux_coef))
            u_frac = (upd - 1) / max(1, args.updates - 1)
            aux_coef = a_s + (a_e - a_s) * u_frac
        else:
            aux_coef = 0.0

        buf_3s_done_np.fill(0.0)
        buf_ep_win_np.fill(0.0)
        buf_ep_leaked_np.fill(0.0)
        buf_ep_kr_np.fill(0.0)

        t_r0 = time.time()
        policy.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            for t in range(T):
                buf_h_all_gpu[t].copy_(h_mem)
                obs_t = obs_to_torch(obs, device, float_dtype=obs_buf_dtype)
                act, logp, val, h_next = policy.act_step(obs_t, h_mem=h_mem)
                act_np = act.cpu().numpy()

                for k, v in obs_t.items():
                    if k == "dir_bias":
                        chosen_db = v[gpu_env_arange, act[:, 1].clamp(0, N_SLOTS - 1)]
                        buf_obs_gpu[k][t].copy_(chosen_db)
                    else:
                        buf_obs_gpu[k][t].copy_(v)
                buf_act_gpu[t].copy_(act)
                buf_logp_gpu[t].copy_(logp)
                buf_val_gpu[t].copy_(val)

                obs, rew, dones, infos = env.step(act_np, auto_reset=True, domain_rand=True)
                buf_rew_np[t] = rew
                buf_done_np[t] = dones.astype(np.float32)
                buf_op_died_np[t] = (infos["op_died"] > 0.5).astype(np.float32)
                buf_leaked_np[t] = (infos["leaked"] > 0.5).astype(np.float32)
                buf_stage_idx_np[t] = infos["stage_idx"]
                buf_is_try2_np[t] = infos["is_try2"].astype(np.int32)

                keep_t = torch.from_numpy(1.0 - buf_done_np[t]).to(device=device, dtype=torch.float32, non_blocking=True).view(N, 1, 1)
                h_mem = h_next * keep_t

                ep_rets += rew
                for i in np.flatnonzero(dones):
                    si = int(infos["stage_idx"][i])
                    w_i = float(infos["win"][i])
                    ts = float(infos["three_star"][i])
                    kr_i = float(infos["kills_ratio"][i])
                    leaks_i = float(infos["leaks"][i])
                    is_t2 = bool(infos["is_try2"][i])
                    is_bal = bool(infos["is_balanced"][i])
                    buf_3s_done_np[t, i] = ts
                    buf_ep_win_np[t, i] = w_i
                    buf_ep_leaked_np[t, i] = 1.0 if leaks_i > 0.5 else 0.0
                    buf_ep_kr_np[t, i] = kr_i
                    if is_bal and (not is_t2) and 0 <= si < len(stage_3s_ema):
                        stage_win_ema[si] = 0.85 * stage_win_ema[si] + 0.15 * w_i
                        stage_3s_ema[si] = 0.85 * stage_3s_ema[si] + 0.15 * ts
                        stage_kr_ema[si] = 0.85 * stage_kr_ema[si] + 0.15 * kr_i
                    recent_wins.append(w_i)
                    recent_3s.append(ts)
                    recent_kr.append(kr_i)
                    recent_rets.append(float(ep_rets[i]))
                    ep_rets[i] = 0.0
            next_val_gpu = policy.act_step(obs_to_torch(obs, device, float_dtype=obs_buf_dtype), h_mem=h_mem)[2].float()
        t_roll = time.time() - t_r0

        if upd >= 3:
            frontier_w = compute_frontier_stage_weights(stage_win_ema, stage_3s_ema, stage_kr_ema)
            env.set_stage_weights(frontier_w.tolist())

        buf_rew_gpu = torch.from_numpy(buf_rew_np).to(device=device, non_blocking=True)
        buf_done_gpu = torch.from_numpy(buf_done_np).to(device=device, non_blocking=True)
        buf_op_died_gpu = torch.from_numpy(buf_op_died_np).to(device=device, non_blocking=True)
        buf_leaked_gpu = torch.from_numpy(buf_leaked_np).to(device=device, non_blocking=True)
        adv_gpu, returns_gpu, risk_tgt_gpu = compute_gae_and_risk_gpu(
            buf_rew_gpu, buf_val_gpu, buf_done_gpu, buf_op_died_gpu, buf_leaked_gpu, next_val_gpu, gamma=0.995
        )
        aux_tgt_gpu, aux_mask_gpu = compute_aux_tactical_targets_gpu(
            buf_done_gpu,
            torch.from_numpy(buf_ep_win_np).to(device=device, non_blocking=True),
            torch.from_numpy(buf_ep_leaked_np).to(device=device, non_blocking=True),
            torch.from_numpy(buf_ep_kr_np).to(device=device, non_blocking=True),
        )

        if upd == 1:
            r_flat = returns_gpu.detach().float().cpu().numpy().ravel()
            ret_quantiles_upd1 = {
                "min": round(float(np.min(r_flat)), 3),
                "p01": round(float(np.percentile(r_flat, 1)), 3),
                "p05": round(float(np.percentile(r_flat, 5)), 3),
                "p50": round(float(np.percentile(r_flat, 50)), 3),
                "p95": round(float(np.percentile(r_flat, 95)), 3),
                "p99": round(float(np.percentile(r_flat, 99)), 3),
                "max": round(float(np.max(r_flat)), 3),
                "pct_outside_pm12": round(float(np.mean((r_flat < -12.0) | (r_flat > 12.0)) * 100.0), 2),
                "aux_completed_frac": round(float(aux_mask_gpu.mean().item()), 3),
            }

        # Harvest online 3* wins into DualKeySILBufferV9
        if diff_now >= 0.85:
            win_t_arr, win_i_arr = np.nonzero(buf_3s_done_np > 0.5)
            for t_end, i in zip(win_t_arr.tolist(), win_i_arr.tolist()):
                prev_d = np.flatnonzero(buf_done_np[:t_end, i] > 0.5)
                t0_ep = int(prev_d[-1] + 1) if len(prev_d) else 0
                if t_end - t0_ep + 1 >= C:
                    si = int(buf_stage_idx_np[t_end, i])
                    gsi = int(train_local_to_global[min(max(0, si), len(train_local_to_global) - 1)])
                    t2_flag = int(buf_is_try2_np[t_end, i])
                    ep_obs = {k: v[t0_ep : t_end + 1, i] for k, v in buf_obs_gpu.items() if k != "stage_idx"}
                    sil_buf.add_episode_chunks(
                        si, t2_flag, ep_obs, buf_act_gpu[t0_ep : t_end + 1, i],
                        buf_done_gpu[t0_ep : t_end + 1, i], returns_gpu[t0_ep : t_end + 1, i],
                        buf_h_all_gpu[t0_ep : t_end + 1, i], global_stage_idx=gsi,
                    )

        def to_chunks_gpu(x: torch.Tensor) -> torch.Tensor:
            sh = x.shape
            return x.reshape(n_chunks_per_env, C, N, *sh[2:]).transpose(0, 1).reshape(C, total_chunks, *sh[2:]).contiguous()

        chk_obs = {k: to_chunks_gpu(v) for k, v in buf_obs_gpu.items()}
        chk_act = to_chunks_gpu(buf_act_gpu)
        chk_logp = to_chunks_gpu(buf_logp_gpu)
        chk_adv = to_chunks_gpu(adv_gpu)
        chk_ret = to_chunks_gpu(returns_gpu)
        chk_done = to_chunks_gpu(buf_done_gpu)
        chk_risk = to_chunks_gpu(risk_tgt_gpu)
        chk_aux_tgt = to_chunks_gpu(aux_tgt_gpu)
        chk_aux_mask = to_chunks_gpu(aux_mask_gpu)
        chk_h_init = buf_h_all_gpu[0::C].reshape(total_chunks, policy.n_latents, policy.d_model).float().contiguous()

        t_o0 = time.time()
        chk_anc_a5 = chk_anc_sl = chk_anc_td = None
        if not in_warmup and kl_bc_coef > 1e-4:
            a5_l_all, sl_l_all, td_l_all = [], [], []
            sub_bs = min(N, args.mb_chunks)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                for ci in range(n_chunks_per_env):
                    s_c = ci * N
                    a5_parts, sl_parts, td_parts, h_anc_next_parts = [], [], [], []
                    for off_e in range(0, N, sub_bs):
                        end_e = min(N, off_e + sub_bs)
                        mo = {k: v[:, s_c + off_e : s_c + end_e] for k, v in chk_obs.items()}
                        a5_l, sl_l, td_l, h_sub = bc_anchor.anchor_logits_chunk(
                            mo, chk_act[:, s_c + off_e : s_c + end_e], chk_done[:, s_c + off_e : s_c + end_e],
                            h_anc[off_e:end_e],
                        )
                        a5_parts.append(a5_l.float())
                        sl_parts.append(sl_l.float())
                        td_parts.append(td_l.float())
                        h_anc_next_parts.append(h_sub)
                    h_anc = torch.cat(h_anc_next_parts, dim=0)
                    a5_l_all.append(torch.cat(a5_parts, dim=1))
                    sl_l_all.append(torch.cat(sl_parts, dim=1))
                    td_l_all.append(torch.cat(td_parts, dim=1))
            chk_anc_a5 = torch.cat(a5_l_all, dim=1)
            chk_anc_sl = torch.cat(sl_l_all, dim=1)
            chk_anc_td = torch.cat(td_l_all, dim=1)

        for p_ar in actor_params + router_params + ev_gate_params:
            p_ar.requires_grad_(not in_warmup)
        active_opt = critic_warm_opt if in_warmup else optimizer
        clip_params = critic_params if in_warmup else all_combat_params

        policy.train()
        vl_sum = torch.zeros((), device=device)
        kl_sum = torch.zeros((), device=device)
        aux_sum = torch.zeros((), device=device)
        aux_w_acc_sum = torch.zeros((), device=device)
        aux_l_acc_sum = torch.zeros((), device=device)
        aux_cnt = torch.zeros((), device=device)
        n_macro_done = 0
        stop_early = False

        for _ in range(args.epochs):
            if stop_early:
                break
            perm_gpu = torch.randperm(total_chunks, device=device)
            ep_kl_sum = torch.zeros((), device=device)
            ep_macro_cnt = 0
            for start in range(0, total_chunks, macro_chunks):
                macro_mb = perm_gpu[start : start + macro_chunks]
                v_l, kl_t, a_l, a_wa, a_la, has_a = ppo_macro_batch_step_ablation(
                    policy=policy, active_opt=active_opt, scaler=scaler, clip_params=clip_params,
                    chk_obs=chk_obs, chk_act=chk_act, chk_logp=chk_logp, chk_adv=chk_adv,
                    chk_ret=chk_ret, chk_done=chk_done, chk_risk=chk_risk,
                    chk_aux_tgt=chk_aux_tgt, chk_aux_mask=chk_aux_mask, chk_h_init=chk_h_init,
                    macro_mb=macro_mb, mb_chunks=args.mb_chunks, grad_accum=args.grad_accum,
                    in_warmup=in_warmup, clip_coef=0.2, ent_coef=ent_coef,
                    fw_coef=fw_coef, kl_bc_coef=kl_bc_coef, aux_coef=aux_coef,
                    moe_bias_rate=1e-3, chk_anc_a5=chk_anc_a5, chk_anc_sl=chk_anc_sl, chk_anc_td=chk_anc_td,
                    use_amp=use_amp, amp_dtype=amp_dtype,
                )
                with torch.no_grad():
                    vl_sum += v_l
                    kl_sum += kl_t
                    ep_kl_sum += kl_t
                    aux_sum += a_l * has_a
                    aux_w_acc_sum += a_wa * has_a
                    aux_l_acc_sum += a_la * has_a
                    aux_cnt += has_a
                    n_macro_done += 1
                    ep_macro_cnt += 1

            if not in_warmup and ep_macro_cnt > 0 and (ep_kl_sum / ep_macro_cnt).item() > 0.02 * 1.5:
                stop_early = True

        if not in_warmup and not stop_early and args.sil_steps > 0 and sil_buf.can_sample(min_chunks=max(16, macro_chunks)):
            for _ in range(args.sil_steps):
                s_obs, s_act, s_done, s_ret, s_h = sil_buf.sample_batch(macro_chunks, device, obs_dtype=obs_buf_dtype)
                sil_macro_batch_step_ablation(
                    policy=policy, optimizer=optimizer, scaler=scaler, clip_params=all_combat_params,
                    s_obs_full=s_obs, s_act_full=s_act, s_done_full=s_done, s_ret_full=s_ret, s_h_full=s_h,
                    mb_chunks=args.mb_chunks, grad_accum=args.grad_accum, use_amp=use_amp, amp_dtype=amp_dtype,
                )

        t_opt = time.time() - t_o0
        t_upd = time.time() - t_u0
        with torch.no_grad():
            y_var = returns_gpu.var().item()
            exp_var = float(1.0 - (returns_gpu - buf_val_gpu).var().item() / (y_var + 1e-8)) if y_var > 1e-8 else 0.0
            val_rmse = float(torch.sqrt(((returns_gpu - buf_val_gpu) ** 2).mean()).item())
            mean_vl = (vl_sum / max(1, n_macro_done)).item()
            mean_kl = (kl_sum / max(1, n_macro_done)).item()
            ac = max(1.0, aux_cnt.item())
            mean_aux = (aux_sum / ac).item() if spec["use_aux"] else 0.0
            aux_w_acc = (aux_w_acc_sum / ac).item() if spec["use_aux"] else 0.0
            aux_l_acc = (aux_l_acc_sum / ac).item() if spec["use_aux"] else 0.0

        if in_warmup and (exp_var >= 0.75 or upd >= args.critic_warmup_max):
            warmup_done = True
            warmup_exit_upd = upd
            for p_ar in actor_params + router_params + ev_gate_params:
                p_ar.requires_grad_(True)
            h_anc.zero_()
            print(f"  >>> [{arm_key}] CRITIC WARMUP DONE at upd {upd} (ev={exp_var:+.3f}, rmse={val_rmse:.2f}) -> PPO!", flush=True)

        rw = float(np.mean(recent_wins[-64:])) if recent_wins else 0.0
        r3 = float(np.mean(recent_3s[-64:])) if recent_3s else 0.0
        rk = float(np.mean(recent_kr[-64:])) if recent_kr else 0.0
        rr = float(np.mean(recent_rets[-64:])) if recent_rets else 0.0
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1) if device.type == "cuda" else 0.0

        rec = {
            "upd": upd,
            "phase": "WARM" if in_warmup else "PPO",
            "ev": round(exp_var, 4),
            "val_rmse": round(val_rmse, 3),
            "vloss": round(mean_vl, 4),
            "kl": round(mean_kl, 5),
            "aux_loss": round(mean_aux, 4),
            "aux_win_acc": round(aux_w_acc, 4),
            "aux_leak_acc": round(aux_l_acc, 4),
            "train_win": round(rw, 4),
            "train_3s": round(r3, 4),
            "train_kr": round(rk, 4),
            "train_ret": round(rr, 3),
            "sim_s": round(t_roll, 2),
            "opt_s": round(t_opt, 2),
            "upd_s": round(t_upd, 2),
            "peak_vram_mb": peak_mb,
            "sil": sil_buf.total_chunks,
        }
        per_update_log.append(rec)

        if upd in (1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 60) or upd == args.updates:
            aux_s = f" aux={mean_aux:.3f}(w={aux_w_acc*100:.0f}%,l={aux_l_acc*100:.0f}%)" if spec["use_aux"] else ""
            print(
                f"  [{arm_key}|{rec['phase']}] upd {upd:2d}/{args.updates} | "
                f"t={t_upd:.1f}s(sim={t_roll:.1f}s opt={t_opt:.1f}s) vram={peak_mb:.0f}MB | "
                f"ev={exp_var:+.3f} rmse={val_rmse:.2f} vloss={mean_vl:.3f} kl={mean_kl:.4f}{aux_s} | "
                f"tr_win={rw*100:4.1f}% 3*={r3*100:4.1f}% ret={rr:+5.2f} sil={sil_buf.total_chunks}",
                flush=True,
            )

        if upd in eval_points or upd == args.updates:
            ev_res = run_full_eval(
                policy, eval_seen_env, eval_unseen_seenops, eval_double_unseen,
                device, amp_dtype, probe_seen, unseen_v4, unseen_new, unseen_all,
            )
            eval_snapshots[str(upd)] = ev_res
            t2 = ev_res["TRY2_ABL_16"]
            print(
                f"  >>> [EVAL {arm_key} upd {upd:2d} in {ev_res['eval_s']:.1f}s] "
                f"SEEN16={ev_res['SEEN16']['win_rate']*100:.0f}%/{ev_res['SEEN16']['three_star_rate']*100:.0f}%({ev_res['SEEN16']['avg_return']:+.2f}) | "
                f"U-V4={ev_res['U_V4_8']['win_rate']*100:.0f}%({ev_res['U_V4_8']['avg_return']:+.2f}) | "
                f"U-NEW={ev_res['U_NEW_8']['win_rate']*100:.0f}%({ev_res['U_NEW_8']['avg_return']:+.2f}) | "
                f"2x0={ev_res['2x0_16']['win_rate']*100:.0f}%({ev_res['2x0_16']['avg_return']:+.2f}) | "
                f"TRY2: t1={t2['try1']['ret']:+.2f} t2_ev={t2['try2_real_ev']['ret']:+.2f}({t2['try2_real_ev']['win']*100:.0f}%) t2_z={t2['try2_zero_ev']['ret']:+.2f}",
                flush=True,
            )

    wall_s = round(time.time() - t_arm_start, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1) if device.type == "cuda" else 0.0
    env.close()
    eval_seen_env.close()
    eval_unseen_seenops.close()
    eval_double_unseen.close()

    # Save arm checkpoint & arm result JSON incrementally (crash-safe!)
    torch.save(policy.state_dict(), os.path.join(out_dir, f"{arm_key}_final.pt"))
    arm_result = {
        "arm": arm_key,
        "label": spec["label"],
        "critic_type": spec["critic_type"],
        "use_aux": spec["use_aux"],
        "wall_s": wall_s,
        "avg_upd_s": round(float(np.mean([r["upd_s"] for r in per_update_log])), 2),
        "peak_vram_mb": peak_vram_mb,
        "warmup_exit_upd": warmup_exit_upd,
        "ret_quantiles_upd1": ret_quantiles_upd1,
        "ev_milestones": {
            str(u): next((r["ev"] for r in per_update_log if r["upd"] == u), None)
            for u in (1, 5, 10, 15, 20, 30, 40, 50, 60)
            if any(r["upd"] == u for r in per_update_log)
        },
        "rmse_milestones": {
            str(u): next((r["val_rmse"] for r in per_update_log if r["upd"] == u), None)
            for u in (1, 5, 10, 20, 30, 60)
            if any(r["upd"] == u for r in per_update_log)
        },
        "evals": eval_snapshots,
        "per_update": per_update_log,
    }
    with open(os.path.join(out_dir, f"{arm_key}_result.json"), "w") as f:
        json.dump(arm_result, f, indent=2)

    del policy, bc_anchor, optimizer, critic_warm_opt, sil_buf, buf_obs_gpu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return arm_result


def generate_markdown_report(summary: dict[str, Any], report_path: str):
    arms = summary["arms"]
    arm_order = list(arms.keys())
    cfg = summary["config"]
    ver = summary["model_verification"]

    lines = [
        "# V10 / V9b RL Architecture Micro-Ablation Report (RTX 4060 8 GB, BF16)",
        "",
        "## 1. Experimental Protocol & Strict Controls",
        "",
        f"- **Model**: `V9-Mini` (`d_model=256, n_heads=4, stem=128, d_ff_dense=512, d_ff_shared=256, d_ff_moe=384, n_routed=8, top_k=2, n_latents=16`, Route-DAG `pair_bias`, Continuous Leaky `8F+8S` GRU)",
        f"- **Zero-ONNX-Latency Guarantee**: All arms compile to the **exact same `14.569M`-param mobile ONNX combat graph** (0.0 ms mobile latency overhead; Critic & Tactical Aux heads are strictly stripped at ONNX export).",
        f"- **Shared Warmstart**: Single critic-agnostic Stage 1A BC (`{cfg['bc_rounds']} rounds x {cfg['bc_eps_per_round']} eps`, `loss_v=0`, `seed={cfg['seed']}`) -> identical backbone weights, identical frozen FP32 `bc_anchor`, identical pre-seeded SIL buffer; fresh Critic (and Aux) head per arm.",
        f"- **PPO Budget**: `{cfg['updates']} updates`, `Envs={cfg['workers']}x{cfg['envs_per_worker']}={cfg['workers']*cfg['envs_per_worker']}`, `rollout_steps={cfg['rollout_steps']}`, `chunk_len={cfg['chunk_len']}`, `mb={cfg['mb_chunks']}x{cfg['grad_accum']}={cfg['mb_chunks']*cfg['grad_accum']}`, `epochs={cfg['epochs']}`, `sil_steps={cfg['sil_steps']}`, `critic_warmup_max={cfg['critic_warmup_max']}`, `BF16` AMP, eager mode.",
        f"- **Important Codebase Discovery**: Production `V9a-1` (`model_v9.py:747`) actually uses `SymlogTwoHotValueHead(n_bins=129, v_min=-4.0, v_max=4.0)` rather than scalar MSE! "
        + ("We therefore ran **both** requested `Arm 0 (Scalar MSE)` AND `Arm 0b (V9a-1 SymlogTwoHot-129)` as controls alongside `Arm 1 (HL-Gauss-51)` and `Arm 2 (HL-Gauss-51 + Aux)`!" if "arm0b_v9a1_symlog2h" in arms else "See arms below."),
        "",
        "## 2. Critic Convergence Speed & Resource Profile",
        "",
        "| Arm | ONNX Params | Warmup Exit | EV @10 | EV @20 | EV @30 | EV @60 | RMSE @10 | RMSE @60 | Avg s/upd | Wall Time | Peak VRAM |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ak in arm_order:
        a = arms[ak]
        evm = a["ev_milestones"]
        rm = a["rmse_milestones"]
        def _f(d, k, fmt="+.3f"):
            v = d.get(str(k))
            return format(v, fmt) if v is not None else "—"
        we = str(a["warmup_exit_upd"]) if a["warmup_exit_upd"] is not None else f">{cfg['critic_warmup_max']}"
        onnx_m = ver["arms_params"].get(ak.replace("_baseline", "").replace("_v9a1", ""), {}).get("onnx_combat_M", 14.569)
        lines.append(
            f"| **{a['label']}** | {onnx_m:.3f}M | upd {we} | {_f(evm, 10)} | {_f(evm, 20)} | {_f(evm, 30)} | {_f(evm, 60)} "
            f"| {_f(rm, 10, '.2f')} | {_f(rm, 60, '.2f')} | {a['avg_upd_s']:.2f}s | {a['wall_s']/60.0:.1f}m | {a['peak_vram_mb']:.0f} MB |"
        )

    # Return distribution sanity check
    first_arm = arms[arm_order[0]]
    rq = first_arm.get("ret_quantiles_upd1")
    if rq:
        lines += [
            "",
            f"> **Empirical GAE Return Distribution (upd 1)**: min=`{rq['min']}`, p01=`{rq['p01']}`, p05=`{rq['p05']}`, "
            f"p50=`{rq['p50']}`, p95=`{rq['p95']}`, p99=`{rq['p99']}`, max=`{rq['max']}` "
            f"(`{rq['pct_outside_pm12']}%` outside `[-12, +12]`; completed-ep Aux mask coverage=`{rq['aux_completed_frac']*100:.1f}%`).",
        ]

    # Eval tables at upd 0, 30, 60
    for eval_u in ("0", "30", "60"):
        if not any(eval_u in arms[ak]["evals"] for ak in arm_order):
            continue
        lines += [
            "",
            f"## 3.{eval_u} Benchmark Suite at Update {eval_u}",
            "",
            "| Arm | SEEN16 win / 3* / ret | U-V4(8) win / 3* / ret | U-NEW(8) win / kr / ret | 2x0(16) win / kr / ret | TRY2-ABL(16) t1 -> t2_ev (t2_zero) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for ak in arm_order:
            a = arms[ak]
            ev = a["evals"].get(eval_u)
            if not ev:
                continue
            s16 = ev["SEEN16"]
            uv4 = ev["U_V4_8"]
            unw = ev["U_NEW_8"]
            d16 = ev["2x0_16"]
            t2 = ev["TRY2_ABL_16"]
            lines.append(
                f"| **{a['label']}** "
                f"| {s16['win_rate']*100:.0f}% / {s16['three_star_rate']*100:.0f}% / {s16['avg_return']:+.2f} "
                f"| {uv4['win_rate']*100:.0f}% / {uv4['three_star_rate']*100:.0f}% / {uv4['avg_return']:+.2f} "
                f"| {unw['win_rate']*100:.0f}% / {unw['avg_kills_ratio']*100:.1f}% / {unw['avg_return']:+.2f} "
                f"| {d16['win_rate']*100:.0f}% / {d16['avg_kills_ratio']*100:.1f}% / {d16['avg_return']:+.2f} "
                f"| {t2['try1']['ret']:+.2f} -> **{t2['try2_real_ev']['ret']:+.2f}** ({t2['try2_real_ev']['win']*100:.0f}%) [z={t2['try2_zero_ev']['ret']:+.2f}] |"
            )

    # Composite final ranking & verdict
    final_u = str(cfg["updates"])
    scores = {}
    for ak in arm_order:
        ev = arms[ak]["evals"].get(final_u)
        if not ev:
            continue
        # Composite score balancing seen, unseen, double-unseen, and Try-2 adaptive delta
        comp = (
            ev["SEEN16"]["avg_return"]
            + ev["U_V4_8"]["avg_return"]
            + ev["U_NEW_8"]["avg_return"]
            + ev["2x0_16"]["avg_return"]
            + ev["TRY2_ABL_16"]["try2_real_ev"]["ret"]
        ) / 5.0
        scores[ak] = round(comp, 3)

    lines += [
        "",
        "## 4. Composite Score & Go/No-Go Verdict for V9b / V10",
        "",
        "Composite = mean `avg_return` across `{SEEN16, U-V4(8), U-NEW(8), 2x0(16), TRY2-ABL(16) t2_ev}` at final update:",
        "",
    ]
    for ak, sc in sorted(scores.items(), key=lambda kv: -kv[1]):
        ev60 = arms[ak]["evals"].get(final_u, {})
        lines.append(
            f"- **{arms[ak]['label']}**: Composite = **{sc:+.3f}** "
            f"(EV@10=`{arms[ak]['ev_milestones'].get('10')}`, EV@60=`{arms[ak]['ev_milestones'].get('60')}`, "
            f"SEEN16 win=`{ev60.get('SEEN16', {}).get('win_rate', 0)*100:.0f}%`, "
            f"U-V4 win=`{ev60.get('U_V4_8', {}).get('win_rate', 0)*100:.0f}%`, "
            f"2x0 win=`{ev60.get('2x0_16', {}).get('win_rate', 0)*100:.0f}%`)"
        )

    if "verdict" in summary:
        lines += ["", f"### Verdict", "", summary["verdict"], ""]

    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def compute_verdict(arms: dict[str, Any], final_u: str) -> str:
    def comp(ak):
        ev = arms[ak]["evals"].get(final_u)
        if not ev:
            return -999.0
        return (
            ev["SEEN16"]["avg_return"]
            + ev["U_V4_8"]["avg_return"]
            + ev["U_NEW_8"]["avg_return"]
            + ev["2x0_16"]["avg_return"]
            + ev["TRY2_ABL_16"]["try2_real_ev"]["ret"]
        ) / 5.0

    parts = []
    if "arm1_hl_gauss" in arms and "arm0_mse_baseline" in arms:
        d_mse = comp("arm1_hl_gauss") - comp("arm0_mse_baseline")
        ev10_1 = arms["arm1_hl_gauss"]["ev_milestones"].get("10", 0) or 0
        ev10_0 = arms["arm0_mse_baseline"]["ev_milestones"].get("10", 0) or 0
        verdict_hl_vs_mse = "GO" if (d_mse > 0.2 or ev10_1 > ev10_0 + 0.05) else ("NEUTRAL" if d_mse > -0.2 else "NO-GO")
        parts.append(f"- **HL-Gauss-51 vs Scalar MSE**: `{verdict_hl_vs_mse}` (Composite Δ = `{d_mse:+.3f}`, EV@10: `{ev10_0:+.3f}` -> `{ev10_1:+.3f}`).")
    if "arm1_hl_gauss" in arms and "arm0b_v9a1_symlog2h" in arms:
        d_s2h = comp("arm1_hl_gauss") - comp("arm0b_v9a1_symlog2h")
        ev10_1 = arms["arm1_hl_gauss"]["ev_milestones"].get("10", 0) or 0
        ev10_b = arms["arm0b_v9a1_symlog2h"]["ev_milestones"].get("10", 0) or 0
        verdict_hl_vs_v9 = "GO (Replace Symlog2Hot-129)" if d_s2h > 0.25 else ("TIE/MARGINAL" if d_s2h > -0.25 else "NO-GO (Keep V9a-1 Symlog2Hot-129)")
        parts.append(f"- **HL-Gauss-51 vs Production V9a-1 SymlogTwoHot-129**: `{verdict_hl_vs_v9}` (Composite Δ = `{d_s2h:+.3f}`, EV@10: `{ev10_b:+.3f}` -> `{ev10_1:+.3f}`).")
    if "arm2_hl_gauss_aux" in arms and "arm1_hl_gauss" in arms:
        d_aux = comp("arm2_hl_gauss_aux") - comp("arm1_hl_gauss")
        verdict_aux = "GO (Add 0.15 Tactical Aux Heads)" if d_aux > 0.20 else ("NEUTRAL/MARGINAL" if d_aux > -0.20 else "NO-GO (Drop Aux Heads)")
        parts.append(f"- **Tactical Aux Heads (+0.15 L_aux) on top of HL-Gauss-51**: `{verdict_aux}` (Composite Δ = `{d_aux:+.3f}`).")
    return "\n".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--arms", default="arm0_mse_baseline,arm1_hl_gauss,arm2_hl_gauss_aux")
    p.add_argument("--out", default=HERE)
    p.add_argument("--aue", default=AUE_DIR_DEFAULT)
    p.add_argument("--stages", default=os.path.join(RL_LAB_V9_DIR, "extracted_stages_v8_clean.json"))
    p.add_argument("--ops", default=os.path.join(RL_LAB_V9_DIR, "ops_v8_200.json"))
    p.add_argument("--verified", default=os.path.join(RL_LAB_V9_DIR, "verified_v8_master.json"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--envs-per-worker", type=int, default=6)
    p.add_argument("--eval-workers", type=int, default=2)
    p.add_argument("--eval-envs-per-worker", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--chunk-len", type=int, default=16)
    p.add_argument("--mb-chunks", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--sil-steps", type=int, default=1)
    p.add_argument("--sil-max-chunks", type=int, default=1200)
    p.add_argument("--updates", type=int, default=60)
    p.add_argument("--critic-warmup-max", type=int, default=10)
    p.add_argument("--bc-rounds", type=int, default=6)
    p.add_argument("--bc-eps-per-round", type=int, default=32)
    p.add_argument("--bc-workers", type=int, default=8)
    p.add_argument("--bc-lr", type=float, default=3.0e-4)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--aux-coef", type=float, default=0.15)
    p.add_argument("--start-diff", type=float, default=0.85)
    p.add_argument("--eval-points", default="30,60")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reuse-bc", action="store_true")
    p.add_argument("--merge-existing", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    ver = verify_ablation_models()
    print(f"MODEL SELF-TEST PASSED: hl_prob_err={ver['hl_prob_sum_err']:.2e}, hl_ev_err={ver['hl_interior_ev_err']:.2e}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0) if use_amp else 'CPU'} | AMP={amp_dtype}", flush=True)

    all_stages_dict = json.load(open(args.stages))
    all_stage_ids = list(all_stages_dict.keys())
    unseen_v4 = [s for s in UNSEEN_V4_8 if s in all_stage_ids]
    unseen_new = [s for s in UNSEEN_NEW_8 if s in all_stage_ids]
    unseen_all = unseen_v4 + unseen_new
    train_stages = [s for s in all_stage_ids if s not in set(unseen_all)]
    probe_seen = [s for s in SEEN_PROBE_16 if s in train_stages]

    all_ops = json.load(open(args.ops))
    unseen_op_ids = [o["id"] for o in all_ops if o.get("unseen")]

    pb_dtype = torch.float16 if use_amp else torch.float32
    pair_bias_table, stage_to_global = build_pair_bias_table(all_stages_dict, all_stage_ids, dtype=pb_dtype)
    train_local_to_global = np.array([stage_to_global[sid] for sid in train_stages], dtype=np.int32)

    if args.mode == "smoke":
        args.bc_rounds = 1
        args.bc_eps_per_round = 16
        args.updates = 2
        args.critic_warmup_max = 1
        args.eval_points = "2"
        arm_list = ["arm2_hl_gauss_aux"]  # exercises HL-Gauss + Aux + PPO + SIL + Eval in 1 smoke run!
    else:
        arm_list = [x.strip() for x in args.arms.split(",") if x.strip()]

    bc_path = os.path.join(args.out, "shared_bc_mini.pt")
    sil_seed_path = os.path.join(args.out, "shared_bc_sil_seed.pt")
    if args.reuse_bc and os.path.exists(bc_path) and os.path.exists(sil_seed_path):
        print(f"Reusing cached shared BC weights: {bc_path}", flush=True)
    else:
        bc_path, sil_seed_path = run_shared_bc_warmstart(
            pair_bias_table=pair_bias_table,
            train_stages=train_stages,
            train_local_to_global=train_local_to_global,
            unseen_op_ids=unseen_op_ids,
            device=device,
            amp_dtype=amp_dtype,
            bc_rounds=args.bc_rounds,
            bc_eps_per_round=args.bc_eps_per_round,
            bc_workers=args.bc_workers,
            bc_lr=args.bc_lr,
            chunk_len=args.chunk_len,
            mb_chunks=args.mb_chunks,
            moe_bias_rate=1e-3,
            seed=args.seed,
            out_dir=args.out,
            aue_dir=args.aue,
            stages_file=args.stages,
            verified_file=args.verified,
        )

    shared_bc_sd = torch.load(bc_path, map_location="cpu", weights_only=True)
    sil_seed_records = torch.load(sil_seed_path, map_location="cpu", weights_only=False)

    existing_summary = None
    existing_json_path = os.path.join(args.out, "ablation_summary.json")
    if args.merge_existing and os.path.exists(existing_json_path):
        existing_summary = json.load(open(existing_json_path))
        upd0_eval_shared = existing_summary["shared_upd0_eval"]
        print(f"\n=== REUSING SHARED UPD 0 EVAL FROM {existing_json_path} ===", flush=True)
    else:
        # Evaluate shared upd 0 (PURE BC) ONCE since all arms share identical actor weights!
        print("\n=== EVALUATING SHARED UPD 0 (PURE BC) ===", flush=True)
        tmp_p = CommanderV9MiniAblation(critic_type="mse", use_aux=False).to(device)
        tmp_p.set_pair_bias_table(pair_bias_table)
        tmp_p.load_state_dict(shared_bc_sd, strict=False)
        worker_js = os.path.join(RL_LAB_V9_DIR, "sim_worker_v9.mjs")
        ew, eepw = args.eval_workers, args.eval_envs_per_worker
        e_s = AueVecEnvV9(worker_js, args.aue, args.stages, args.ops, probe_seen, "train", ew, eepw, 30, 0.0, False, args.seed + 77777, stage_to_global=stage_to_global)
        e_u = AueVecEnvV9(worker_js, args.aue, args.stages, args.ops, unseen_all, "train", ew, eepw, 30, 0.0, False, args.seed + 88888, stage_to_global=stage_to_global)
        e_d = AueVecEnvV9(worker_js, args.aue, args.stages, args.ops, unseen_all, "unseen", ew, eepw, 30, 0.0, False, args.seed + 99999, stage_to_global=stage_to_global)
        upd0_eval_shared = run_full_eval(tmp_p, e_s, e_u, e_d, device, amp_dtype, probe_seen, unseen_v4, unseen_new, unseen_all)
        e_s.close(); e_u.close(); e_d.close()
        del tmp_p
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    t2_0 = upd0_eval_shared["TRY2_ABL_16"]
    print(
        f"  >>> [SHARED UPD 0 PURE BC in {upd0_eval_shared['eval_s']:.1f}s] "
        f"SEEN16={upd0_eval_shared['SEEN16']['win_rate']*100:.0f}%/{upd0_eval_shared['SEEN16']['three_star_rate']*100:.0f}%({upd0_eval_shared['SEEN16']['avg_return']:+.2f}) | "
        f"U-V4={upd0_eval_shared['U_V4_8']['win_rate']*100:.0f}%({upd0_eval_shared['U_V4_8']['avg_return']:+.2f}) | "
        f"U-NEW={upd0_eval_shared['U_NEW_8']['win_rate']*100:.0f}%({upd0_eval_shared['U_NEW_8']['avg_return']:+.2f}) | "
        f"2x0={upd0_eval_shared['2x0_16']['win_rate']*100:.0f}%({upd0_eval_shared['2x0_16']['avg_return']:+.2f}) | "
        f"TRY2: t1={t2_0['try1']['ret']:+.2f} t2_ev={t2_0['try2_real_ev']['ret']:+.2f}",
        flush=True,
    )

    t_all0 = time.time()
    arms_out = dict(existing_summary["arms"]) if existing_summary is not None else {}
    for ak in arm_list:
        arms_out[ak] = run_single_arm(
            arm_key=ak,
            shared_bc_sd=shared_bc_sd,
            sil_seed_records=sil_seed_records,
            pair_bias_table=pair_bias_table,
            stage_to_global=stage_to_global,
            train_stages=train_stages,
            train_local_to_global=train_local_to_global,
            probe_seen=probe_seen,
            unseen_v4=unseen_v4,
            unseen_new=unseen_new,
            unseen_all=unseen_all,
            upd0_eval_shared=upd0_eval_shared,
            args=args,
            device=device,
            amp_dtype=amp_dtype,
            out_dir=args.out,
        )

    summary = {
        "mode": args.mode,
        "total_arms_wall_s": round(time.time() - t_all0, 1),
        "gpu": torch.cuda.get_device_name(0) if use_amp else "CPU",
        "config": vars(args),
        "model_verification": ver,
        "shared_upd0_eval": upd0_eval_shared,
        "arms": arms_out,
        "verdict": compute_verdict(arms_out, str(args.updates)),
    }

    if args.mode == "smoke":
        out_json = os.path.join(args.out, "smoke_summary.json")
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSMOKE TEST COMPLETE -> {out_json}", flush=True)
    else:
        out_json = os.path.join(args.out, "ablation_summary.json")
        out_md = os.path.join(args.out, "ablation_report.md")
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
        generate_markdown_report(summary, out_md)
        print(f"\nFULL ABLATION COMPLETE -> {out_json} & {out_md}", flush=True)


if __name__ == "__main__":
    main()
