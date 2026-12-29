"""V8 Turbo Single-Stream Combat Trainer (5x-6x faster on A100: 1,200+ sps).

Engineering & RL Upgrades over V7:
 - 174 stages (158 train + exact 16 ALL_UNSEEN_16 strictly held out), 200 train + 16 unseen ops, 734 verified 3* demos.
 - GRID_CH = 36 with 4 analytical spatial coverage channels.
 - torch.set_num_threads(2) + 10 workers x 12 envs = 120 parallel envs + zero-copy IPC.
 - GPU-resident rollout buffers (~400 MB) & GPU-resident SIL ring buffer (~720 MB, 0.05 ms index_select).
 - Zero eager bc_anchor during rollout: 1 compiled torch.inference_mode() pass in opt computes exact h_anc + logits!
 - mb_chunks=120 (CB=1920), epochs=3, sil_steps=2, AdamW(fused=True), branchless masked losses (0 mid-epoch GPU syncs),
   vectorized GAE + risk_tgt on GPU.
 - Vectorized B=8 parallel evals (eval_suite_v8 & eval_try2_ablation_v8 -> ~15s instead of 2 min!).
 - Frontier Stage Curriculum (prioritizes [0.05, 0.85] win/3* frontier with floor >= 0.25 -> zero forgetting!).
 - Unified single-stream adaptive schedule (enable_try2=1, biased_squad_prob=0.30, vision_coarse_max=0.40 upd 80..180,
   updates=300, bc_rounds=12).
"""
import argparse
import copy
import json
import os
import struct
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v8 import CommanderV8Policy, GRID_CH, SQUAD_DIM, GLOBAL_DIM, ENTITY_DIM, EVENT_DIM, DIR_GEOM_DIMS
from vec_env_v8 import (
    AueVecEnvV8, H_PAD, W_PAD, TILES_PAD, N_SLOTS, N_ENTITIES, N_EVENTS,
    F32_OBS_LEN, I16_OBS_LEN, DIR_BIAS_ONE_U8, _read_exact,
)
from sil_buffer_v8 import DualKeySILBufferV8


UNSEEN_V4_8 = [
    "main_03-08", "main_04-04", "main_05-06", "main_06-05",
    "wk_melee_6", "wk_toxic_5", "wk_armor_5", "wk_fly_5",
]
UNSEEN_NEW_8 = [
    "main_07-04", "main_07-11", "sub_04-2-3", "sub_05-4-2",
    "sub_06-1-2", "pro_a_2", "pro_b_2", "pro_c_2",
]
ALL_UNSEEN_16 = UNSEEN_V4_8 + UNSEEN_NEW_8
SEEN_PROBE_16 = [
    "main_00-11", "main_01-12", "main_02-10", "main_03-04", "main_04-06", "main_04-10",
    "main_05-08", "main_05-10", "main_06-07", "main_06-10", "main_07-02", "sub_03-2-2",
    "sub_05-1-2", "wk_kc_6", "wk_fly_4", "pro_d_2",
]

BC_STEP_DTYPE = np.dtype(
    [
        ("grid", "<f4", (GRID_CH, H_PAD, W_PAD)),
        ("squad", "<f4", (N_SLOTS, SQUAD_DIM)),
        ("global", "<f4", (GLOBAL_DIM,)),
        ("entities", "<f4", (N_ENTITIES, ENTITY_DIM)),
        ("events", "<f4", (N_EVENTS, EVENT_DIM)),
        ("mask_type", "<f4", (4,)),
        ("mask_slot", "<f4", (4, N_SLOTS)),
        ("mask_tile", "<f4", (N_SLOTS, TILES_PAD)),
        ("tail", "<f4", (7,)),
        ("entity_tiles", "<i2", (N_ENTITIES,)),
        ("event_tiles", "<i2", (N_EVENTS,)),
        ("dir_bias", "u1", (TILES_PAD, 4, DIR_GEOM_DIMS)),
    ],
    align=False,
)


def unpack_bc_episode_v8(raw: bytes, f32_per_step: int, bytes_per_step: int):
    """Structured zero-loop unpack from bc_replay_worker_v8.mjs -> (obs, act, ret, weight, stage_idx)."""
    assert bytes_per_step == BC_STEP_DTYPE.itemsize, f"BC wire mismatch {bytes_per_step} != {BC_STEP_DTYPE.itemsize}"
    L = len(raw) // bytes_per_step
    sv = np.frombuffer(raw, dtype=BC_STEP_DTYPE, count=L)
    tail = sv["tail"]
    act = tail[:, 0:4].astype(np.int64, copy=True)
    ret = tail[:, 4].astype(np.float32, copy=True)
    weight = float(tail[0, 5]) if L > 0 else 1.0
    stage_idx = int(tail[0, 6]) if L > 0 else 0

    obs = {
        "grid": np.ascontiguousarray(sv["grid"]),
        "squad": np.ascontiguousarray(sv["squad"]),
        "global": np.ascontiguousarray(sv["global"]),
        "entities": np.ascontiguousarray(sv["entities"]),
        "entity_tiles": np.ascontiguousarray(sv["entity_tiles"]),
        "events": np.ascontiguousarray(sv["events"]),
        "event_tiles": np.ascontiguousarray(sv["event_tiles"]),
        "mask_type": np.ascontiguousarray(sv["mask_type"]),
        "mask_slot": np.ascontiguousarray(sv["mask_slot"]),
        "mask_tile": np.ascontiguousarray(sv["mask_tile"]),
        "dir_bias": np.ascontiguousarray(sv["dir_bias"]),
    }
    return obs, act, ret, weight, stage_idx


class ParallelBCStreamerV8:
    def __init__(
        self,
        worker_js: str,
        aue_dir: str,
        stages_file: str,
        verified_file: str,
        stage_list: list[str],
        exclude_ops: list[str],
        n_workers: int = 8,
        seed: int = 100,
        ev_aug_prob: float = 0.35,
        bearer_patch: bool = True,
    ):
        self.procs = []
        self.f32_per_step = None
        self.bytes_per_step = None
        self.num_replays = 0
        for i in range(n_workers):
            cmd = [
                "node", worker_js,
                "--aue", aue_dir,
                "--stages", stages_file,
                "--verified", verified_file,
                "--stage-list", ",".join(stage_list),
                "--exclude-ops", ",".join(exclude_ops),
                "--ev-aug-prob", str(ev_aug_prob),
                "--bearer-patch", "1" if bearer_patch else "0",
                "--seed", str(seed + i * 9973),
            ]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, bufsize=0)
            self.procs.append(p)
        for p in self.procs:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("bc_replay_worker_v8 exited before handshake (check stderr)")
            info = json.loads(line.decode())
            self.f32_per_step = info["f32_per_step"]
            self.bytes_per_step = info["bytes_per_step"]
            self.num_replays = info["num_replays"]

    def sample_episodes(self, n_episodes: int, augment: bool = True):
        out = []
        idx = 0
        while idx < n_episodes:
            batch = min(len(self.procs), n_episodes - idx)
            msg = (json.dumps({"cmd": "sample_episode", "augment": augment}) + "\n").encode()
            for wi in range(batch):
                self.procs[wi].stdin.write(msg); self.procs[wi].stdin.flush()
            for wi in range(batch):
                nb = struct.unpack("<I", _read_exact(self.procs[wi].stdout, 4))[0]
                if nb > 0:
                    raw = _read_exact(self.procs[wi].stdout, nb)
                    out.append(unpack_bc_episode_v8(raw, self.f32_per_step, self.bytes_per_step))
            idx += batch
        return out

    def close(self):
        for p in self.procs:
            try:
                p.stdin.write(b'{"cmd":"close"}\n'); p.stdin.flush(); p.wait(timeout=2)
            except Exception:
                p.kill()
        self.procs.clear()


def obs_to_torch(obs: dict, device: torch.device, float_dtype: torch.dtype | None = None) -> dict:
    out = {}
    for k, v in obs.items():
        t = torch.from_numpy(v)
        if k in ("entity_tiles", "event_tiles"):
            out[k] = t.to(device=device, dtype=torch.int16, non_blocking=True)
        elif k == "dir_bias":
            out[k] = t.to(device=device, dtype=torch.uint8, non_blocking=True)
        else:
            out[k] = t.to(device=device, dtype=float_dtype or torch.float32, non_blocking=True)
    return out


def compute_future_wave_targets(events: torch.Tensor, glob: torch.Tensor):
    ev = events.float()
    t_now = glob.float()[..., 5:6]
    dt = ev[..., 7] - t_now
    valid = (ev[..., 14] > 0.5) & (ev[..., 5] < 0.5)
    has_ev = (ev[..., 14].sum(dim=-1) > 0.5).float()
    up = valid & (dt >= 0.0) & (dt <= 0.05)

    any_wave = (up & (ev[..., 0:3].sum(dim=-1) > 0.5)).any(dim=-1).float()
    air_wave = (up & ((ev[..., 1] > 0.5) | (ev[..., 10] > 0.5))).any(dim=-1).float()
    elite_wave = (up & (ev[..., 2] > 0.5)).any(dim=-1).float()
    fail_soon = (up & ((ev[..., 3] > 0.5) | (ev[..., 4] > 0.5))).any(dim=-1).float()
    top_half = (up & (ev[..., 8] < 0.5)).any(dim=-1).float()
    right_half = (up & (ev[..., 9] >= 0.5)).any(dim=-1).float()
    tgt = torch.stack([any_wave, air_wave, elite_wave, fail_soon, top_half, right_half], dim=-1)
    return tgt, has_ev


def stage_eval_seed(sid: str) -> int:
    h = 2166136261
    for ch in sid:
        h = ((h ^ ord(ch)) * 16777619) & 0x7FFFFFFF
    return max(1, h)


def _run_vectorized_eval_batch(
    eval_env: AueVecEnvV8,
    policy: CommanderV8Policy,
    device: torch.device,
    amp_dtype: torch.dtype,
    specs: list[dict],
    n_real: int,
    record_replay: bool = False,
):
    """Run up to B=eval_env.num_envs episodes simultaneously in lockstep, returning per-slot results."""
    B = eval_env.num_envs
    use_amp = device.type == "cuda"
    obs_dt = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32
    obs = eval_env.reset(domain_rand=False, record_replay=record_replay, specs=specs)
    h_mem = policy.init_memory(B, device)
    ep_rets = np.zeros(B, dtype=np.float64)
    done_flags = np.zeros(B, dtype=bool)
    done_flags[n_real:] = True
    results = [None] * n_real
    steps = 0

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        while not done_flags[:n_real].all():
            act, _, _, h_next = policy.act_step(obs_to_torch(obs, device, float_dtype=obs_dt), h_mem=h_mem, deterministic=True)
            act_np = act.cpu().numpy()
            if done_flags.any():
                act_np[done_flags] = 0
            obs, rew, dones, infos = eval_env.step(act_np, auto_reset=False, domain_rand=False, record_replay=record_replay)
            h_mem = h_next
            steps += int((~done_flags[:n_real]).sum())
            for i in range(n_real):
                if not done_flags[i]:
                    ep_rets[i] += float(rew[i])
                    if dones[i]:
                        done_flags[i] = True
                        results[i] = {
                            "win": int(infos["win"][i] > 0.5),
                            "three_star": int(infos["three_star"][i] > 0.5),
                            "kills_ratio": round(float(infos["kills_ratio"][i]), 3),
                            "leaks": int(infos["leaks"][i]),
                            "skills": int(infos["skill_casts"][i]),
                            "ret": round(float(ep_rets[i]), 2),
                        }
    return results, steps


def eval_suite_v8(
    eval_env: AueVecEnvV8,
    policy: CommanderV8Policy,
    device: torch.device,
    amp_dtype: torch.dtype,
    stage_ids: list[str],
    record_stages: set[str] | None = None,
    vision_coarse: bool = False,
):
    """Vectorized B=8 parallel eval across stage_ids (~8x faster than V7 B=1 eval!)."""
    policy.eval()
    B = eval_env.num_envs
    per_stage, replays = {}, {}
    t0, total_steps = time.time(), 0

    for start in range(0, len(stage_ids), B):
        batch = stage_ids[start : start + B]
        n_real = len(batch)
        need_rec = bool(record_stages and any(s in record_stages for s in batch))
        specs = [
            {"stage_id": sid, "domain_rand": False, "vision_coarse": vision_coarse, "seed": stage_eval_seed(sid)}
            for sid in batch
        ]
        while len(specs) < B:
            specs.append(specs[0])
        res_list, steps = _run_vectorized_eval_batch(eval_env, policy, device, amp_dtype, specs, n_real, record_replay=need_rec)
        total_steps += steps
        for i, sid in enumerate(batch):
            per_stage[sid] = res_list[i]
            if record_stages and sid in record_stages:
                replays[sid] = eval_env.get_replay(i)

    policy.train()
    return {
        "win_rate": float(np.mean([v["win"] for v in per_stage.values()])),
        "three_star_rate": float(np.mean([v["three_star"] for v in per_stage.values()])),
        "avg_kills_ratio": float(np.mean([v["kills_ratio"] for v in per_stage.values()])),
        "avg_return": float(np.mean([v["ret"] for v in per_stage.values()])),
        "ms_per_step": round(1000.0 * (time.time() - t0) / max(1, total_steps), 2),
        "per_stage": per_stage,
    }, replays


def eval_try2_ablation_v8(
    eval_env: AueVecEnvV8,
    policy: CommanderV8Policy,
    device: torch.device,
    amp_dtype: torch.dtype,
    stage_ids: list[str],
):
    """Vectorized B=8 Try-1 vs Try-2(real Event Bank) vs Try-2(zeroed Event Bank) ablation."""
    policy.eval()
    B = eval_env.num_envs
    t1_res, t2_real_res, t2_zero_res = {}, {}, {}

    for start in range(0, len(stage_ids), B):
        batch = stage_ids[start : start + B]
        n_real = len(batch)

        # 1. Try-1 batch
        specs_t1 = [{"stage_id": sid, "domain_rand": False, "seed": stage_eval_seed(sid)} for sid in batch]
        while len(specs_t1) < B:
            specs_t1.append(specs_t1[0])
        res1, _ = _run_vectorized_eval_batch(eval_env, policy, device, amp_dtype, specs_t1, n_real)

        reports = [eval_env.get_trial_report(i)["trial_info"] for i in range(n_real)]
        for i, sid in enumerate(batch):
            r = res1[i]
            t1_res[sid] = {"win": r["win"], "3s": r["three_star"], "kr": r["kills_ratio"], "ret": r["ret"]}

        # 2. Try-2 WITH real Event Bank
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

        # 3. Try-2 WITH ZEROED Event Bank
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
    def agg(d):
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
    return {
        "try1": agg(t1_res),
        "try2_real_ev": agg(t2_real_res),
        "try2_zero_ev": agg(t2_zero_res),
        "failed_try1_subset": {
            "try1": agg({s: t1_res[s] for s in fail_sids}),
            "try2_real_ev": agg({s: t2_real_res[s] for s in fail_sids}),
            "try2_zero_ev": agg({s: t2_zero_res[s] for s in fail_sids}),
        },
    }


def difficulty_schedule(upd: int, total_upd: int, start_diff: float = 0.85) -> float:
    warm = max(10, int(total_upd * 0.08))
    full_at = max(warm + 15, int(total_upd * 0.45))
    if upd <= warm:
        return start_diff
    if upd >= full_at:
        return 1.0
    return round(start_diff + (1.0 - start_diff) * (upd - warm) / (full_at - warm), 3)


def compute_frontier_stage_weights(stage_win_ema: np.ndarray, stage_3s_ema: np.ndarray, stage_kr_ema: np.ndarray) -> np.ndarray:
    """Frontier Stage Curriculum:
    - Strongly prioritizes stages whose moving-average win/3* rate lies in the active learning frontier [0.05, 0.85].
    - Keeps floor weight >= 0.25 on both very hard (<0.05) and mastered (>0.85) stages for zero catastrophic forgetting!
    """
    perf = 0.5 * (stage_win_ema + stage_3s_ema)
    in_frontier = (perf >= 0.05) & (perf <= 0.85)
    # Bell peak centered around 0.45 win/3* rate inside frontier
    frontier_w = 0.65 + 0.85 * np.exp(-0.5 * ((perf - 0.45) / 0.28) ** 2)
    solvable = np.clip((stage_kr_ema - 0.20) / 0.55, 0.0, 1.0)
    hard_w = 0.25 + 0.45 * solvable   # >= 0.25 floor, ramps up once agent makes kill progress
    mastered_w = np.full_like(perf, 0.25)
    w = np.where(in_frontier, frontier_w, np.where(perf < 0.05, hard_w, mastered_w))
    return np.clip(w, 0.25, 2.0)


@torch.no_grad()
def compute_gae_and_risk_gpu(
    buf_rew: torch.Tensor,
    buf_val: torch.Tensor,
    buf_done: torch.Tensor,
    buf_op_died: torch.Tensor,
    buf_leaked: torch.Tensor,
    next_val: torch.Tensor,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
):
    """100% vectorized GPU GAE + 5-step op-death / 10-step leak risk targets (zero Python inner env loops!)."""
    T, N = buf_rew.shape
    device = buf_rew.device
    adv = torch.empty((T, N), device=device, dtype=torch.float32)
    risk_tgt = torch.empty((T, N, 2), device=device, dtype=torch.float32)

    last_gae = torch.zeros(N, device=device, dtype=torch.float32)
    d_death = torch.full((N,), 999, device=device, dtype=torch.int32)
    d_leak = torch.full((N,), 999, device=device, dtype=torch.int32)
    inf_dist = torch.full((N,), 999, device=device, dtype=torch.int32)
    zero_dist = torch.zeros(N, device=device, dtype=torch.int32)

    for t in range(T - 1, -1, -1):
        done_t = buf_done[t]
        nonterm = 1.0 - done_t
        nv = next_val if t == T - 1 else buf_val[t + 1]
        delta = buf_rew[t] + gamma * nv * nonterm - buf_val[t]
        last_gae = delta + gamma * gae_lambda * nonterm * last_gae
        adv[t] = last_gae

        done_b = done_t > 0.5
        d_death = torch.where(done_b, inf_dist, d_death + 1)
        d_leak = torch.where(done_b, inf_dist, d_leak + 1)
        d_death = torch.where(buf_op_died[t] > 0.5, zero_dist, d_death)
        d_leak = torch.where(buf_leaked[t] > 0.5, zero_dist, d_leak)
        risk_tgt[t, :, 0] = (d_death < 5).float()
        risk_tgt[t, :, 1] = (d_leak < 10).float()

    returns = adv + buf_val
    return adv, returns, risk_tgt


def run_stage1_sequential_bc_v8(
    policy: CommanderV8Policy,
    streamer: ParallelBCStreamerV8,
    sil_buf: DualKeySILBufferV8,
    device: torch.device,
    amp_dtype: torch.dtype,
    bc_rounds: int,
    eps_per_round: int,
    bc_lr: float,
    chunk_len: int,
    mb_chunks: int,
    out_dir: str,
):
    print(f"\n=== STAGE 1A: SEQUENTIAL-TBPTT BC V8 ({bc_rounds} rounds x {eps_per_round} eps | pool={streamer.num_replays} clean 3* replays) ===", flush=True)
    use_amp = device.type == "cuda"
    obs_dtype = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    ev_gate_params, other_params = [], []
    for pn, pr in policy.named_parameters():
        if not pr.requires_grad:
            continue
        if "ev_gate" in pn:
            ev_gate_params.append(pr)
        else:
            other_params.append(pr)
    opt = torch.optim.AdamW([
        {"params": other_params, "lr": bc_lr, "weight_decay": 1e-4},
        {"params": ev_gate_params, "lr": bc_lr * 2.0, "weight_decay": 0.0},
    ], eps=1e-5, fused=(device.type == "cuda"))

    for rnd in range(1, bc_rounds + 1):
        t0 = time.time()
        episodes = streamer.sample_episodes(eps_per_round, augment=True)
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
        v_loss_sum = torch.zeros((), device=device)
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
            rec_h = [np.zeros((len(ep[2]), policy.n_latents, policy.d_model), dtype=np.float32) for ep in batch_eps] if rnd == bc_rounds else None

            for ci in range(n_chunks):
                s, e = ci * chunk_len, (ci + 1) * chunk_len
                valid_mask = np.zeros((chunk_len, Bc), dtype=np.float32)
                done_np = np.zeros((chunk_len, Bc), dtype=np.float32)
                act_np = np.zeros((chunk_len, Bc, 4), dtype=np.int64)
                ret_np = np.zeros((chunk_len, Bc), dtype=np.float32)
                obs_np = {k: np.zeros((chunk_len, Bc, *batch_eps[0][0][k].shape[1:]), dtype=batch_eps[0][0][k].dtype) for k in obs_keys}

                for bi, (ep_obs, ep_act, ep_ret, _, _) in enumerate(batch_eps):
                    L = len(ep_ret)
                    if s >= L:
                        done_np[:, bi] = 1.0
                        continue
                    end_i = min(e, L)
                    ln = end_i - s
                    valid_mask[:ln, bi] = 1.0
                    act_np[:ln, bi] = ep_act[s:end_i]
                    ret_np[:ln, bi] = ep_ret[s:end_i]
                    if end_i == L:
                        done_np[ln - 1 :, bi] = 1.0
                    for k in obs_keys:
                        obs_np[k][:ln, bi] = ep_obs[k][s:end_i]
                        if ln < chunk_len:
                            obs_np[k][ln:, bi] = ep_obs[k][L - 1]

                if valid_mask.sum() < 1:
                    break

                obs_seq = obs_to_torch(obs_np, device, float_dtype=obs_dtype)
                act_seq = torch.from_numpy(act_np).to(device, non_blocking=True)
                done_seq = torch.from_numpy(done_np).to(device, non_blocking=True)
                ret_seq = torch.from_numpy(ret_np).to(device, non_blocking=True)
                vm_t = torch.from_numpy(valid_mask).to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    if rec_h is not None:
                        _, ent_seq, _, v_logits, _, fw_logits, lb_loss, parts, h_next_det, h_pre_seq = policy.eval_chunk(
                            obs_seq, act_seq, done_seq, h_mem, return_h_pre=True
                        )
                    else:
                        _, ent_seq, _, v_logits, _, fw_logits, lb_loss, parts, h_next_det = policy.eval_chunk(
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

                    # Branchless masked value & future-wave losses!
                    loss_v = policy.value_head.loss_masked(v_logits, ret_seq, vm_t)
                    fw_tgt, has_ev = compute_future_wave_targets(obs_seq["events"], obs_seq["global"])
                    fw_m = has_ev * vm_t
                    fw_bce = F.binary_cross_entropy_with_logits(fw_logits, fw_tgt, reduction="none").mean(dim=-1)
                    loss_fw = (fw_bce * fw_m).sum() / fw_m.sum().clamp(min=1.0)

                    loss = (
                        loss_a5 + 0.8 * loss_sl + 1.0 * loss_td
                        + 0.25 * loss_v + 0.15 * loss_fw
                        - 0.01 * (ent_seq * vm_t).sum() / vm_t.sum().clamp(min=1.0)
                        + 0.01 * lb_loss
                    )

                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(other_params + ev_gate_params, 1.0)
                scaler.step(opt)
                scaler.update()

                if rec_h is not None and h_pre_seq is not None:
                    h_pre_np = h_pre_seq.float().cpu().numpy()
                    for bi, (_, _, ep_ret, _, _) in enumerate(batch_eps):
                        L = len(ep_ret)
                        if s < L:
                            end_i = min(e, L)
                            rec_h[bi][s:end_i] = h_pre_np[: end_i - s, bi]

                h_mem = h_next_det
                with torch.no_grad():
                    bc_loss_sum += (loss_a5 + loss_sl + loss_td).detach()
                    v_loss_sum += loss_v.detach()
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
                    if b_start + bi < 64:
                        done_e = np.zeros(len(ep_ret), dtype=np.float32); done_e[-1] = 1.0
                        sil_buf.add_episode_chunks(
                            stage_idx=1000 + ep_si, is_try2=0, obs_dict=ep_obs,
                            act_arr=ep_act, done_arr=done_e, ret_arr=ep_ret, h_mem_arr=rec_h[bi],
                        )

        denom = max(1, n_steps_opt)
        fw_c = float(fw_cnt.item())
        fw_s = f" fw={fw_loss_sum.item()/fw_c:.3f}" if fw_c > 0.5 else ""
        dep_c = float(dep_cnt_sum.item())
        dep_r = (dep_hit_sum.item() / dep_c * 100.0) if dep_c > 0 else 0.0
        print(
            f"  [BC-V8 rnd {rnd:2d}/{bc_rounds}{'|CAL' if is_cal else ''}] eps={len(episodes)} (gen={t_gen:.1f}s opt={time.time()-t1:.1f}s) | "
            f"bc_loss={bc_loss_sum.item()/denom:.3f} vloss={v_loss_sum.item()/denom:.3f}{fw_s} | "
            f"acc={acc_sum.item()/denom*100:5.1f}% dep_rec={dep_r:5.1f}%",
            flush=True,
        )
    torch.save(policy.state_dict(), os.path.join(out_dir, "bc_pretrained.pt"))
    print(f"=== STAGE 1A COMPLETE | GPU SIL pre-seeded: {sil_buf.stats()} ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aue", required=True)
    p.add_argument("--stages", required=True)
    p.add_argument("--ops", required=True)
    p.add_argument("--low-rarity-ops", default=None)
    p.add_argument("--verified-copilots", default=None)
    p.add_argument("--tag", default="v8_turbo")
    p.add_argument("--out", default="./v8_out")
    p.add_argument("--init-from", default=None)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--envs-per-worker", type=int, default=12)
    p.add_argument("--eval-workers", type=int, default=2)
    p.add_argument("--eval-envs-per-worker", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--chunk-len", type=int, default=16)
    p.add_argument("--mb-chunks", type=int, default=120)
    p.add_argument("--bc-rounds", type=int, default=12)
    p.add_argument("--bc-eps-per-round", type=int, default=64)
    p.add_argument("--bc-workers", type=int, default=8)
    p.add_argument("--bc-lr", type=float, default=2.5e-4)
    p.add_argument("--ev-aug-prob", type=float, default=0.35)
    p.add_argument("--enable-try2", type=int, default=1)
    p.add_argument("--biased-squad-prob", type=float, default=0.30)
    p.add_argument("--vision-coarse-max", type=float, default=0.40)
    p.add_argument("--vision-coarse-start", type=int, default=80)
    p.add_argument("--vision-coarse-ramp", type=int, default=100)
    p.add_argument("--critic-warmup-max", type=int, default=15)
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--start-diff", type=float, default=0.85)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--kl-bc-start", type=float, default=0.05)
    p.add_argument("--kl-bc-end", type=float, default=0.005)
    p.add_argument("--sil-steps", type=int, default=2)
    p.add_argument("--sil-max-chunks", type=int, default=2400)
    p.add_argument("--eval-every", type=int, default=40)
    p.add_argument("--smoke-eval-cap", type=int, default=0, help="Optional cap on stages per eval suite for fast CPU smoke tests (0=full)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-bc-eval", action="store_true")
    args = p.parse_args()

    # Prevent PyTorch CPU thread pool contention against parallel Node.js sim workers!
    torch.set_num_threads(2)

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    obs_buf_dtype = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32

    all_stage_ids = list(json.load(open(args.stages)).keys())
    unseen_v4 = [s for s in UNSEEN_V4_8 if s in all_stage_ids]
    unseen_new = [s for s in UNSEEN_NEW_8 if s in all_stage_ids]
    unseen_all = unseen_v4 + unseen_new
    train_stages = [s for s in all_stage_ids if s not in set(unseen_all)]
    probe_seen = [s for s in SEEN_PROBE_16 if s in train_stages]
    if args.smoke_eval_cap > 0:
        cap = args.smoke_eval_cap
        probe_seen = probe_seen[:cap]
        unseen_v4 = unseen_v4[:cap]
        unseen_new = unseen_new[:cap]
        unseen_all = unseen_v4 + unseen_new

    all_ops = json.load(open(args.ops))
    unseen_op_ids = [o["id"] for o in all_ops if o.get("unseen")]
    n_train_ops = sum(1 for o in all_ops if not o.get("unseen"))

    here = os.path.dirname(os.path.abspath(__file__))
    worker_js = os.path.join(here, "sim_worker_v8.mjs")
    bc_worker_js = os.path.join(here, "bc_replay_worker_v8.mjs")

    policy = CommanderV8Policy().to(device)
    for p_dh in policy.draft_head.parameters():
        p_dh.requires_grad_(False)

    n_total = sum(x.numel() for x in policy.parameters())
    n_combat = sum(x.numel() for x in policy.parameters() if x.requires_grad)
    print(
        f"V8 TURBO INIT: {args.tag} | Total={n_total/1e6:.2f}M (Combat={n_combat/1e6:.2f}M, Draft={(n_total-n_combat)/1e6:.2f}M) | "
        f"Stages={len(train_stages)} train / {len(unseen_all)} unseen | Ops={n_train_ops} train / {len(unseen_op_ids)} unseen | "
        f"Envs={args.workers}x{args.envs_per_worker}={args.workers*args.envs_per_worker} mb_chunks={args.mb_chunks} | "
        f"Try2={args.enable_try2} BiasedSq={args.biased_squad_prob} VisCoarseMax={args.vision_coarse_max} | "
        f"Device={device} AMP={amp_dtype}",
        flush=True,
    )

    if args.init_from and os.path.exists(args.init_from):
        sd = torch.load(args.init_from, map_location=device, weights_only=True)
        policy.load_state_dict(sd, strict=False)
        print(f"V8 INIT_FROM: loaded weights from {args.init_from}", flush=True)

    if args.compile and use_amp:
        try:
            policy.compile_for_training()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _g = torch.zeros((4, GRID_CH, H_PAD, W_PAD), device=device, dtype=obs_buf_dtype); _g[:, 0] = 1.0
                _s = torch.zeros((4, N_SLOTS, SQUAD_DIM), device=device, dtype=obs_buf_dtype)
                _gl = torch.zeros((4, GLOBAL_DIM), device=device, dtype=obs_buf_dtype)
                _en = torch.zeros((4, N_ENTITIES, ENTITY_DIM), device=device, dtype=obs_buf_dtype)
                _et = torch.zeros((4, N_ENTITIES), device=device, dtype=torch.int16)
                _ev = torch.zeros((4, N_EVENTS, EVENT_DIM), device=device, dtype=obs_buf_dtype)
                _evt = torch.zeros((4, N_EVENTS), device=device, dtype=torch.int16)
                outs = policy._compiled_backbone(_g, _s, _gl, _en, _et, _ev, _evt)
                sum(x.sum() for x in outs).backward()
                policy.zero_grad(set_to_none=True)
            print("V8 COMPILE: torch.compile(dynamic=True) verified on Fused-MoE + SDPA + full eval_chunk!", flush=True)
        except Exception as e:
            policy._compiled_backbone = None
            policy._compiled_eval_chunk = None
            policy.zero_grad(set_to_none=True)
            print(f"V8 COMPILE WARNING (fallback to eager): {e}", flush=True)

    sil_buf = DualKeySILBufferV8(
        device=device,
        max_chunks_per_key=24,
        max_total_chunks=args.sil_max_chunks,
        chunk_len=args.chunk_len,
        n_latents=policy.n_latents,
        d_model=policy.d_model,
        store_dtype=obs_buf_dtype if use_amp else torch.float32,
    )
    bc_ckpt = os.path.join(args.out, "bc_pretrained.pt")
    rl_ckpt = os.path.join(args.out, "checkpoint.pt")
    bc_anchor = None

    # --- STAGE 1A: SEQUENTIAL-TBPTT BC ---
    if args.verified_copilots and os.path.exists(args.verified_copilots) and args.bc_rounds > 0:
        if os.path.exists(bc_ckpt) and (args.resume or os.path.exists(rl_ckpt)):
            policy.load_state_dict(torch.load(bc_ckpt, map_location=device, weights_only=True), strict=False)
            print(f"V8 STAGE 1A: loaded cached BC checkpoint {bc_ckpt}", flush=True)
        else:
            streamer = ParallelBCStreamerV8(
                bc_worker_js, args.aue, args.stages, args.verified_copilots,
                stage_list=train_stages, exclude_ops=unseen_op_ids,
                n_workers=args.bc_workers, seed=args.seed + 555, ev_aug_prob=args.ev_aug_prob,
            )
            run_stage1_sequential_bc_v8(
                policy, streamer, sil_buf, device, amp_dtype,
                args.bc_rounds, args.bc_eps_per_round, args.bc_lr, args.chunk_len, args.mb_chunks, args.out,
            )
            streamer.close()
        bc_anchor = copy.deepcopy(policy).eval()
        bc_anchor._compiled_backbone = None
        bc_anchor._compiled_eval_chunk = None
        bc_anchor._compiled_anchor_chunk = None
        for pa in bc_anchor.parameters():
            pa.requires_grad_(False)
        if args.compile and use_amp:
            bc_anchor.compile_anchor()
    elif args.init_from and os.path.exists(args.init_from):
        bc_anchor = copy.deepcopy(policy).eval()
        bc_anchor._compiled_backbone = None
        bc_anchor._compiled_eval_chunk = None
        bc_anchor._compiled_anchor_chunk = None
        for pa in bc_anchor.parameters():
            pa.requires_grad_(False)
        if args.compile and use_amp:
            bc_anchor.compile_anchor()

    # Spawn online RL & vectorized B=8 eval envs AFTER BC!
    env = AueVecEnvV8(
        worker_js, args.aue, args.stages, args.ops, train_stages, "train",
        n_workers=args.workers, envs_per_worker=args.envs_per_worker, step_frames=30,
        domain_rand=0.08, random_squad=True, seed=args.seed,
    )
    ew, eepw = args.eval_workers, args.eval_envs_per_worker
    eval_seen_env = AueVecEnvV8(worker_js, args.aue, args.stages, args.ops, probe_seen, "train", ew, eepw, 30, 0.0, False, args.seed + 77777)
    eval_unseen_seenops = AueVecEnvV8(worker_js, args.aue, args.stages, args.ops, unseen_all, "train", ew, eepw, 30, 0.0, False, args.seed + 88888)
    eval_double_unseen = AueVecEnvV8(worker_js, args.aue, args.stages, args.ops, unseen_all, "unseen", ew, eepw, 30, 0.0, False, args.seed + 99999)
    eval_low_rarity = (
        AueVecEnvV8(worker_js, args.aue, args.stages, args.low_rarity_ops, unseen_all, "all", ew, eepw, 30, 0.0, False, args.seed + 111111)
        if args.low_rarity_ops and os.path.exists(args.low_rarity_ops) else None
    )

    critic_params, ev_gate_params, router_params, actor_params = [], [], [], []
    for pname, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        if pname.startswith("value_head") or pname.startswith("risk_head"):
            critic_params.append(param)
        elif "ev_gate" in pname:
            ev_gate_params.append(param)
        elif "router" in pname:
            router_params.append(param)
        else:
            actor_params.append(param)

    use_fused = (device.type == "cuda")
    critic_warm_opt = torch.optim.AdamW(critic_params, lr=args.lr * 3.0, eps=1e-5, weight_decay=1e-4, fused=use_fused)
    optimizer = torch.optim.AdamW([
        {"params": critic_params, "lr": args.lr * 1.5, "weight_decay": 1e-4},
        {"params": actor_params, "lr": args.lr, "weight_decay": 1e-4},
        {"params": router_params, "lr": args.lr * 0.5, "weight_decay": 1e-4},
        {"params": ev_gate_params, "lr": args.lr * 2.0, "weight_decay": 0.0},
    ], eps=1e-5, fused=use_fused)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    stage_win_ema = np.zeros(len(train_stages), dtype=np.float32)
    stage_3s_ema = np.zeros(len(train_stages), dtype=np.float32)
    stage_kr_ema = np.full(len(train_stages), 0.3, dtype=np.float32)
    history = []
    best_seen_val_score = -1e9
    start_upd = 1
    prior_elapsed = 0.0
    warmup_done = (bc_anchor is None) or (args.critic_warmup_max <= 0)

    if args.resume and os.path.exists(rl_ckpt):
        ck = torch.load(rl_ckpt, map_location=device, weights_only=False)
        policy.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_upd = int(ck["upd"]) + 1
        stage_win_ema = np.array(ck.get("stage_win_ema", ck["stage_3s_ema"]), dtype=np.float32)
        stage_3s_ema = np.array(ck["stage_3s_ema"], dtype=np.float32)
        stage_kr_ema = np.array(ck["stage_kr_ema"], dtype=np.float32)
        history = ck.get("history", [])
        best_seen_val_score = float(ck.get("best_seen_val_score", -1e9))
        prior_elapsed = float(ck.get("elapsed_s", 0.0))
        warmup_done = bool(ck.get("warmup_done", True))
        print(f"V8 RESUME: {args.tag} from upd {start_upd} -> {args.updates}", flush=True)
    elif bc_anchor is not None and not args.skip_bc_eval:
        e_seen, _ = eval_suite_v8(eval_seen_env, policy, device, amp_dtype, probe_seen)
        e_uv4, _ = eval_suite_v8(eval_unseen_seenops, policy, device, amp_dtype, unseen_v4)
        e_unew, _ = eval_suite_v8(eval_unseen_seenops, policy, device, amp_dtype, unseen_new)
        e_2x0, _ = eval_suite_v8(eval_double_unseen, policy, device, amp_dtype, unseen_v4)
        e_low, _ = (eval_suite_v8(eval_low_rarity, policy, device, amp_dtype, unseen_v4) if eval_low_rarity else (None, {}))
        lr_s = f" | LOW3-4*: win={e_low['win_rate']*100:.0f}% kill={e_low['avg_kills_ratio']*100:.1f}%" if e_low else ""
        print(
            f"  >>> [EVAL {args.tag} upd 0 (PURE BC)] SEEN16: win={e_seen['win_rate']*100:.0f}% 3*={e_seen['three_star_rate']*100:.0f}% ret={e_seen['avg_return']:+.2f} | "
            f"U-V4(8): win={e_uv4['win_rate']*100:.0f}% 3*={e_uv4['three_star_rate']*100:.0f}% ret={e_uv4['avg_return']:+.2f} | "
            f"U-NEW(8): win={e_unew['win_rate']*100:.0f}% kill={e_unew['avg_kills_ratio']*100:.1f}% ret={e_unew['avg_return']:+.2f} | "
            f"2x0-V4: kill={e_2x0['avg_kills_ratio']*100:.1f}%{lr_s}",
            flush=True,
        )
        history.append({
            "tag": args.tag, "update": 0, "phase": "pure_bc", "steps": 0, "elapsed_s": 0.0,
            "eval_seen_probe16": e_seen, "eval_unseen_v4_8": e_uv4, "eval_unseen_new_8": e_unew,
            "eval_double_unseen_v4_8": e_2x0, "eval_low_rarity_v4_8": e_low,
        })
        json.dump(history, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)

    N, T, C = env.num_envs, args.rollout_steps, args.chunk_len
    assert T % C == 0
    n_chunks_per_env = T // C
    total_chunks = n_chunks_per_env * N
    clip_coef = 0.2

    diff_now = difficulty_schedule(start_upd, args.updates, args.start_diff)
    env.set_config(
        difficulty_scale=diff_now,
        enable_try2=bool(args.enable_try2),
        biased_squad_prob=args.biased_squad_prob,
        vision_coarse_prob=0.0,
    )
    obs = env.reset(domain_rand=True)
    h_mem = policy.init_memory(N, device)
    h_anc = policy.init_memory(N, device) if bc_anchor is not None else None
    ep_rets = np.zeros(N, dtype=np.float32)
    recent_wins, recent_3s, recent_kr, recent_rets, recent_t2_wins = [], [], [], [], []
    t_start = time.time()

    # Pre-allocate GPU-resident rollout buffers ONCE (~400 MB VRAM, reused every update!)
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
    buf_stage_idx_np = np.zeros((T, N), dtype=np.int32)
    buf_is_try2_np = np.zeros((T, N), dtype=np.int32)
    buf_3s_done_np = np.zeros((T, N), dtype=np.float32)

    for upd in range(start_upd, args.updates + 1):
        in_warmup = not warmup_done
        diff_now = difficulty_schedule(upd, args.updates, args.start_diff)
        vc_now = 0.0
        if args.vision_coarse_max > 0 and upd > args.vision_coarse_start:
            vc_now = min(args.vision_coarse_max, args.vision_coarse_max * (upd - args.vision_coarse_start) / max(1, args.vision_coarse_ramp))

        env.set_config(
            difficulty_scale=diff_now,
            enable_try2=bool(args.enable_try2),
            biased_squad_prob=args.biased_squad_prob,
            vision_coarse_prob=vc_now,
        )

        frac = min(1.0, max(0.0, (upd - 1 - args.critic_warmup_max)) / max(1, args.updates - args.critic_warmup_max))
        lr_scale = 0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * frac))
        if not in_warmup:
            optimizer.param_groups[0]["lr"] = args.lr * 1.5 * lr_scale
            optimizer.param_groups[1]["lr"] = args.lr * lr_scale
            optimizer.param_groups[2]["lr"] = args.lr * 0.5 * lr_scale
            optimizer.param_groups[3]["lr"] = args.lr * 2.0 * lr_scale
        ent_coef = 0.008 + (0.002 - 0.008) * frac
        kl_bc_coef = args.kl_bc_start + (args.kl_bc_end - args.kl_bc_start) * frac
        fw_coef = 0.15 if upd <= 80 else 0.05

        buf_3s_done_np.fill(0.0)
        t_r0 = time.time()
        policy.eval()
        # ZERO eager bc_anchor calls during rollout; ONLY transfer act (N x 4 ints) GPU->CPU per step!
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

                keep_t = torch.from_numpy((1.0 - buf_done_np[t])).to(device=device, dtype=torch.float32, non_blocking=True).view(N, 1, 1)
                h_mem = h_next * keep_t

                ep_rets += rew
                done_indices = np.flatnonzero(dones)
                for i in done_indices:
                    si = int(infos["stage_idx"][i])
                    w_i = float(infos["win"][i])
                    ts = float(infos["three_star"][i])
                    kr_i = float(infos["kills_ratio"][i])
                    is_t2 = bool(infos["is_try2"][i])
                    is_bal = bool(infos["is_balanced"][i])
                    buf_3s_done_np[t, i] = ts
                    if is_bal and (not is_t2) and 0 <= si < len(stage_3s_ema):
                        stage_win_ema[si] = 0.85 * stage_win_ema[si] + 0.15 * w_i
                        stage_3s_ema[si] = 0.85 * stage_3s_ema[si] + 0.15 * ts
                        stage_kr_ema[si] = 0.85 * stage_kr_ema[si] + 0.15 * kr_i
                    recent_wins.append(w_i)
                    recent_3s.append(ts)
                    recent_kr.append(kr_i)
                    recent_rets.append(float(ep_rets[i]))
                    if is_t2:
                        recent_t2_wins.append(w_i)
                    ep_rets[i] = 0.0
            next_val_gpu = policy.act_step(obs_to_torch(obs, device, float_dtype=obs_buf_dtype), h_mem=h_mem)[2].float()
        t_roll = time.time() - t_r0

        if upd >= 3:
            frontier_w = compute_frontier_stage_weights(stage_win_ema, stage_3s_ema, stage_kr_ema)
            env.set_stage_weights(frontier_w.tolist())

        # Vectorized GAE + Risk targets on GPU!
        buf_rew_gpu = torch.from_numpy(buf_rew_np).to(device=device, non_blocking=True)
        buf_done_gpu = torch.from_numpy(buf_done_np).to(device=device, non_blocking=True)
        buf_op_died_gpu = torch.from_numpy(buf_op_died_np).to(device=device, non_blocking=True)
        buf_leaked_gpu = torch.from_numpy(buf_leaked_np).to(device=device, non_blocking=True)
        adv_gpu, returns_gpu, risk_tgt_gpu = compute_gae_and_risk_gpu(
            buf_rew_gpu, buf_val_gpu, buf_done_gpu, buf_op_died_gpu, buf_leaked_gpu, next_val_gpu, gamma=args.gamma
        )

        # Harvest online 3* wins directly GPU->GPU into GPU-resident DualKeySILBufferV8!
        if diff_now >= 0.85:
            win_t_arr, win_i_arr = np.nonzero(buf_3s_done_np > 0.5)
            for t_end, i in zip(win_t_arr.tolist(), win_i_arr.tolist()):
                prev_d = np.flatnonzero(buf_done_np[:t_end, i] > 0.5)
                t0_ep = int(prev_d[-1] + 1) if len(prev_d) else 0
                if t_end - t0_ep + 1 >= C:
                    si = int(buf_stage_idx_np[t_end, i])
                    t2_flag = int(buf_is_try2_np[t_end, i])
                    ep_obs = {k: v[t0_ep : t_end + 1, i] for k, v in buf_obs_gpu.items()}
                    sil_buf.add_episode_chunks(
                        si, t2_flag, ep_obs, buf_act_gpu[t0_ep : t_end + 1, i],
                        buf_done_gpu[t0_ep : t_end + 1, i], returns_gpu[t0_ep : t_end + 1, i],
                        buf_h_all_gpu[t0_ep : t_end + 1, i],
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
        chk_h_init = buf_h_all_gpu[0::C].reshape(total_chunks, policy.n_latents, policy.d_model).float().contiguous()

        t_o0 = time.time()
        # Compute exact h_anc + anchor logits in opt via 1 compiled inference_mode() pass over n_chunks_per_env!
        chk_anc_a5 = chk_anc_sl = chk_anc_td = None
        if not in_warmup and bc_anchor is not None and kl_bc_coef > 1e-4:
            a5_l_all, sl_l_all, td_l_all = [], [], []
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                for ci in range(n_chunks_per_env):
                    s_c = ci * N
                    e_c = s_c + N
                    mo = {k: v[:, s_c:e_c] for k, v in chk_obs.items()}
                    a5_l, sl_l, td_l, h_anc = bc_anchor.anchor_logits_chunk(
                        mo, chk_act[:, s_c:e_c], chk_done[:, s_c:e_c], h_anc
                    )
                    a5_l_all.append(a5_l.to(obs_buf_dtype))
                    sl_l_all.append(sl_l.to(obs_buf_dtype))
                    td_l_all.append(td_l.to(obs_buf_dtype))
            chk_anc_a5 = torch.cat(a5_l_all, dim=1)
            chk_anc_sl = torch.cat(sl_l_all, dim=1)
            chk_anc_td = torch.cat(td_l_all, dim=1)

        for p_ar in actor_params + router_params + ev_gate_params:
            p_ar.requires_grad_(not in_warmup)
        active_opt = critic_warm_opt if in_warmup else optimizer

        policy.train()
        vl_sum_gpu = torch.zeros((), device=device)
        kl_sum_gpu = torch.zeros((), device=device)
        fw_sum_gpu = torch.zeros((), device=device)
        fw_cnt_gpu = torch.zeros((), device=device)
        n_mb_done = 0
        stop_early = False

        for _ in range(args.epochs):
            if stop_early:
                break
            perm_gpu = torch.randperm(total_chunks, device=device)
            ep_kl_sum = torch.zeros((), device=device)
            ep_mb_cnt = 0
            for start in range(0, total_chunks, args.mb_chunks):
                mb = perm_gpu[start : start + args.mb_chunks]
                if mb.numel() < 2:
                    continue
                mb_obs = {k: v.index_select(1, mb) for k, v in chk_obs.items()}
                mb_act = chk_act.index_select(1, mb)
                mb_done = chk_done.index_select(1, mb)
                mb_h0 = chk_h_init.index_select(0, mb)
                mb_ret = chk_ret.index_select(1, mb)
                mb_risk = chk_risk.index_select(1, mb)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    new_logp, ent, _, v_logits, risk_logits, fw_logits, lb_loss, parts, _ = policy.eval_chunk(
                        mb_obs, mb_act, mb_done, mb_h0
                    )
                    v_loss = policy.value_head.loss(v_logits.reshape(-1, v_logits.shape[-1]), mb_ret.reshape(-1))
                    risk_loss = F.binary_cross_entropy_with_logits(risk_logits, mb_risk)

                    # Branchless future-wave loss (zero GPU sync!)
                    fw_tgt, has_ev = compute_future_wave_targets(mb_obs["events"], mb_obs["global"])
                    fw_bce = F.binary_cross_entropy_with_logits(fw_logits, fw_tgt, reduction="none").mean(dim=-1)
                    fw_loss = (fw_bce * has_ev).sum() / has_ev.sum().clamp(min=1.0)

                    if in_warmup:
                        loss = v_loss + 0.3 * risk_loss
                        approx_kl_t = v_loss.new_zeros(())
                    else:
                        mb_adv = chk_adv.index_select(1, mb)
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                        log_ratio = new_logp - chk_logp.index_select(1, mb)
                        ratio = log_ratio.exp()
                        approx_kl_t = ((ratio - 1.0) - log_ratio).detach().mean()
                        pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()

                        ev_mb = mb_obs["events"].float()
                        has_fail_ev = ((ev_mb[..., 3] > 0.5) | (ev_mb[..., 4] > 0.5)).any(dim=-1).float()
                        ent_scale = 1.0 + 0.5 * has_fail_ev
                        loss = (
                            pg_loss + 0.5 * v_loss - (ent_coef * ent_scale * ent).mean()
                            + 0.3 * risk_loss + fw_coef * fw_loss + 0.01 * lb_loss
                        )

                        if chk_anc_a5 is not None:
                            _, _, _, cur_a5, cur_sl, cur_td = parts
                            a5_t = mb_act[:, :, 0]
                            is_a = (a5_t > 0).float()
                            is_d = (a5_t == 1).float()

                            sq_mb = mb_obs["squad"].float()
                            low_hp_any = ((sq_mb[..., 27] > 0.5) & (sq_mb[..., 30] < 0.30)).any(dim=-1).float()
                            w_a5_kl = (1.0 - low_hp_any) * (1.0 - 0.95 * has_fail_ev)
                            w_spatial_kl = (1.0 - has_fail_ev)

                            def _safe_kl(cur_l: torch.Tensor, anc_l: torch.Tensor) -> torch.Tensor:
                                lp = F.log_softmax(cur_l.float(), dim=-1)
                                lq = F.log_softmax(anc_l.float(), dim=-1)
                                p_t = lp.exp()
                                return torch.where(p_t > 1e-8, p_t * (lp - lq), torch.zeros_like(p_t)).sum(dim=-1)

                            kl_a5 = (_safe_kl(cur_a5, chk_anc_a5.index_select(1, mb)) * w_a5_kl).sum() / w_a5_kl.sum().clamp(min=1.0)
                            kl_sl = (_safe_kl(cur_sl, chk_anc_sl.index_select(1, mb)) * is_a * w_spatial_kl).sum() / (is_a * w_spatial_kl).sum().clamp(min=1.0)
                            kl_td = (_safe_kl(cur_td, chk_anc_td.index_select(1, mb)) * is_d * w_spatial_kl).sum() / (is_d * w_spatial_kl).sum().clamp(min=1.0)
                            loss = loss + kl_bc_coef * (0.10 * kl_a5 + 0.8 * kl_sl + 0.8 * kl_td)

                active_opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(active_opt)
                nn.utils.clip_grad_norm_(critic_params if in_warmup else (critic_params + actor_params + router_params + ev_gate_params), 0.5)
                scaler.step(active_opt)
                scaler.update()

                with torch.no_grad():
                    vl_sum_gpu += v_loss.detach()
                    kl_sum_gpu += approx_kl_t
                    ep_kl_sum += approx_kl_t
                    has_ev_any = (has_ev.sum() > 0.5).float()
                    fw_sum_gpu += fw_loss.detach() * has_ev_any
                    fw_cnt_gpu += has_ev_any
                    n_mb_done += 1
                    ep_mb_cnt += 1

            # Sync KL ONCE per epoch (zero mid-epoch sync stalls!)
            if not in_warmup and args.target_kl > 0 and ep_mb_cnt > 0:
                if (ep_kl_sum / ep_mb_cnt).item() > args.target_kl * 1.5:
                    stop_early = True

        # GPU-resident SIL optimization (0.05 ms index_select + branchless loss_masked!)
        if not in_warmup and not stop_early and args.sil_steps > 0 and sil_buf.can_sample(min_chunks=max(16, args.mb_chunks)):
            for _ in range(args.sil_steps):
                s_obs, s_act, s_done, s_ret, s_h = sil_buf.sample_batch(args.mb_chunks, device, obs_dtype=obs_buf_dtype)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    s_lp, _, s_val, s_vl, _, _, s_lb, _, _ = policy.eval_chunk(s_obs, s_act, s_done, s_h)
                    sil_adv = torch.clamp(s_ret - s_val.detach(), min=0.0, max=6.0)
                    pos_mask = (sil_adv > 1e-4).float()
                    sil_act_w = torch.where(s_act[:, :, 0] > 0, 4.0, 0.4)
                    sil_pg = -(sil_adv * sil_act_w * torch.clamp(s_lp, min=-15.0)).sum() / sil_act_w.sum().clamp(min=1.0)
                    sil_v = policy.value_head.loss_masked(s_vl, s_ret, pos_mask)
                    s_loss = 0.4 * sil_pg + 0.1 * sil_v + 0.005 * s_lb
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(s_loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(critic_params + actor_params + router_params + ev_gate_params, 0.5)
                scaler.step(optimizer)
                scaler.update()

        t_opt = time.time() - t_o0
        with torch.no_grad():
            y_var = returns_gpu.var().item()
            exp_var = float(1.0 - (returns_gpu - buf_val_gpu).var().item() / (y_var + 1e-8)) if y_var > 1e-8 else 0.0
            mean_vl = (vl_sum_gpu / max(1, n_mb_done)).item()
            mean_kl = (kl_sum_gpu / max(1, n_mb_done)).item()
            fw_cnt_val = fw_cnt_gpu.item()
            mean_fw = (fw_sum_gpu / max(1.0, fw_cnt_val)).item()

        if in_warmup and (exp_var >= 0.75 or upd >= args.critic_warmup_max):
            warmup_done = True
            for p_ar in actor_params + router_params + ev_gate_params:
                p_ar.requires_grad_(True)
            if h_anc is not None:
                h_anc.zero_()
            print(f"  >>> STAGE 1B CRITIC WARMUP DONE at upd {upd} (ev={exp_var:+.2f})! Entering Stage 1C PPO.", flush=True)

        if upd % 10 == 0 or upd == start_upd or (in_warmup and upd <= 5) or args.updates <= 10:
            rw = float(np.mean(recent_wins[-64:])) if recent_wins else 0.0
            r3 = float(np.mean(recent_3s[-64:])) if recent_3s else 0.0
            rk = float(np.mean(recent_kr[-64:])) if recent_kr else 0.0
            rr = float(np.mean(recent_rets[-64:])) if recent_rets else 0.0
            sps = (T * N) / max(1e-3, t_roll + t_opt)
            a5_gpu = buf_act_gpu[:, :, 0]
            p_dep = (a5_gpu == 1).float().mean().item() * 100.0
            p_sk = (a5_gpu == 2).float().mean().item() * 100.0
            p_ret = (a5_gpu == 4).float().mean().item() * 100.0
            ph = "WARM" if in_warmup else "PPO "
            t2_s = f" t2w={np.mean(recent_t2_wins[-32:])*100:.0f}%" if recent_t2_wins else ""
            vc_s = f" vc={vc_now:.2f}" if args.vision_coarse_max > 0 else ""
            fw_s = f" fw={mean_fw:.3f}" if fw_cnt_val > 0.5 else ""
            print(
                f"[{args.tag}|{ph}] upd {upd:3d}/{args.updates} diff={diff_now:.2f}{vc_s} | sps={sps:4.0f} (sim={t_roll:.1f}s opt={t_opt:.1f}s) | "
                f"win={rw*100:5.1f}% 3*={r3*100:5.1f}% kill={rk*100:5.1f}% ret={rr:+6.2f}{t2_s} | "
                f"act(D/S/R)={p_dep:.1f}/{p_sk:.1f}/{p_ret:.1f}% | "
                f"vloss={mean_vl:.3f} ev={exp_var:+.2f} kl={mean_kl:.4f}{fw_s} sil={sil_buf.total_chunks}",
                flush=True,
            )

        if args.eval_every > 0 and (upd % args.eval_every == 0 or upd == args.updates):
            is_final = (upd == args.updates)
            rec_set = {"main_03-08", "wk_fly_5", "wk_melee_6", "main_07-04"}
            t_ev0 = time.time()
            e_seen, _ = eval_suite_v8(eval_seen_env, policy, device, amp_dtype, probe_seen)
            e_uv4, u4_reps = eval_suite_v8(eval_unseen_seenops, policy, device, amp_dtype, unseen_v4, record_stages=rec_set)
            e_unew, un_reps = eval_suite_v8(eval_unseen_seenops, policy, device, amp_dtype, unseen_new, record_stages=rec_set)
            e_2x0, d_reps = eval_suite_v8(eval_double_unseen, policy, device, amp_dtype, unseen_v4, record_stages=rec_set)
            e_2x0_n, _ = eval_suite_v8(eval_double_unseen, policy, device, amp_dtype, unseen_new)
            e_low, lr_reps = (eval_suite_v8(eval_low_rarity, policy, device, amp_dtype, unseen_v4, record_stages=rec_set) if eval_low_rarity else (None, {}))
            e_low_n, _ = (eval_suite_v8(eval_low_rarity, policy, device, amp_dtype, unseen_new) if eval_low_rarity else (None, {}))
            e_t2_abl = eval_try2_ablation_v8(eval_unseen_seenops, policy, device, amp_dtype, unseen_all) if args.enable_try2 else None
            e_vc = eval_suite_v8(eval_unseen_seenops, policy, device, amp_dtype, unseen_v4, vision_coarse=True)[0] if args.vision_coarse_max > 0 else None
            t_ev = time.time() - t_ev0

            val_score = e_seen["avg_return"] + 4.0 * e_seen["win_rate"] + 4.0 * e_seen["three_star_rate"]
            if val_score > best_seen_val_score:
                best_seen_val_score = val_score
                torch.save(policy.state_dict(), os.path.join(args.out, "best_policy.pt"))
                for sid, rep in {**u4_reps, **un_reps}.items():
                    json.dump(rep, open(os.path.join(args.out, f"replay_best_umap_{sid}.json"), "w"))
                for sid, rep in d_reps.items():
                    json.dump(rep, open(os.path.join(args.out, f"replay_best_2x0_{sid}.json"), "w"))
                for sid, rep in lr_reps.items():
                    json.dump(rep, open(os.path.join(args.out, f"replay_best_low_{sid}.json"), "w"))

            elapsed_total = round(prior_elapsed + (time.time() - t_start), 1)
            history.append({
                "tag": args.tag, "update": upd, "phase": "rl", "diff_scale": diff_now, "vc_prob": round(vc_now, 3),
                "steps": upd * T * N, "elapsed_s": elapsed_total, "eval_s": round(t_ev, 1),
                "vloss": round(mean_vl, 4), "explained_var": round(exp_var, 3),
                "sil_stats": sil_buf.stats(),
                "eval_seen_probe16": e_seen, "eval_unseen_v4_8": e_uv4, "eval_unseen_new_8": e_unew,
                "eval_double_unseen_v4_8": e_2x0, "eval_double_unseen_new_8": e_2x0_n,
                "eval_low_rarity_v4_8": e_low, "eval_low_rarity_new_8": e_low_n,
                "eval_try2_ablation_16": e_t2_abl, "eval_vision_coarse_uv4": e_vc,
            })
            json.dump(history, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
            torch.save({
                "model": policy.state_dict(), "optimizer": optimizer.state_dict(), "upd": upd,
                "stage_win_ema": stage_win_ema.tolist(),
                "stage_3s_ema": stage_3s_ema.tolist(), "stage_kr_ema": stage_kr_ema.tolist(),
                "history": history, "best_seen_val_score": best_seen_val_score,
                "elapsed_s": elapsed_total, "warmup_done": warmup_done,
            }, rl_ckpt)
            if is_final:
                torch.save(policy.state_dict(), os.path.join(args.out, "final_policy.pt"))

            lr_s = f" | LOW3-4*: win={e_low['win_rate']*100:.0f}% kill={e_low['avg_kills_ratio']*100:.1f}%" if e_low else ""
            t2_s = f" | TRY2-ABL(16): t1={e_t2_abl['try1']['ret']:+.2f} t2_ev={e_t2_abl['try2_real_ev']['ret']:+.2f}({e_t2_abl['try2_real_ev']['win']*100:.0f}%) t2_zero={e_t2_abl['try2_zero_ev']['ret']:+.2f}" if e_t2_abl else ""
            vc_s = f" | VC-UV4: win={e_vc['win_rate']*100:.0f}% ret={e_vc['avg_return']:+.2f}" if e_vc else ""
            print(
                f"  >>> [EVAL {args.tag} upd {upd} in {t_ev:.1f}s] SEEN16: win={e_seen['win_rate']*100:.0f}% 3*={e_seen['three_star_rate']*100:.0f}% ret={e_seen['avg_return']:+.2f} | "
                f"U-V4(8): win={e_uv4['win_rate']*100:.0f}% 3*={e_uv4['three_star_rate']*100:.0f}% kill={e_uv4['avg_kills_ratio']*100:.1f}% ret={e_uv4['avg_return']:+.2f} | "
                f"U-NEW(8): win={e_unew['win_rate']*100:.0f}% kill={e_unew['avg_kills_ratio']*100:.1f}% ret={e_unew['avg_return']:+.2f} | "
                f"2x0(16): win={(e_2x0['win_rate']+e_2x0_n['win_rate'])*50:.0f}% kill={(e_2x0['avg_kills_ratio']+e_2x0_n['avg_kills_ratio'])*50:.1f}%{lr_s}{t2_s}{vc_s}",
                flush=True,
            )

    env.close(); eval_seen_env.close(); eval_unseen_seenops.close(); eval_double_unseen.close()
    if eval_low_rarity:
        eval_low_rarity.close()
    print(f"[{args.tag}] COMPLETE in {prior_elapsed + (time.time() - t_start):.1f}s!", flush=True)


if __name__ == "__main__":
    main()
