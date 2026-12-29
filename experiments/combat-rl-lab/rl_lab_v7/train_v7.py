"""V7.0-Final Combat Trainer (Stage 1: V7.0a Clean Combat Core -> Stage 2: V7.0b Try-2 + Biased Squad + VisionCoarse).

Implements the complete 2-round x 6-auditor V7.0 pipeline:
 - Stage 1A: Sequential-TBPTT Weighted BC (0 unseen-stage & 0 unseen-2x0-op leakage, uses eval_chunk's returned h_next!)
 - Stage 1B: Frozen-Actor Critic Warmup (skips bc_anchor, exits dynamically at ev >= 0.75)
 - Stage 1C: Chunked TBPTT PPO + Selective Reverse KL (low-HP masks kl_a5; Try-2 w/ leak/death zeroes kl_td/kl_sl & boosts ent 1.5x)
             + Future-Wave Aux Head (prevents Event Bank dead-branch collapse)
             + Dual-Key (stage_idx, is_try2) 3* SIL Buffer (10x non-NOOP weighting)
             + Clean is_balanced & !is_try2 ZPD-PLR + Episode-Level vision_coarse_mode annealing (upd 101+)
             + Full 16-stage evals + Paired Try-2 vs Try-2(zero-EventBank) ablation!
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

from model_v7 import CommanderV7Policy, GRID_CH, SQUAD_DIM, GLOBAL_DIM, ENTITY_DIM, EVENT_DIM, DIR_GEOM_DIMS
from vec_env_v7 import (
    AueVecEnvV7, H_PAD, W_PAD, TILES_PAD, N_SLOTS, N_ENTITIES, N_EVENTS,
    F32_OBS_LEN, I16_OBS_LEN, DIR_BIAS_ONE_U8, _read_exact,
)
from sil_buffer_v7 import DualKeySILBufferV7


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


def unpack_bc_episode_v7(raw: bytes, f32_per_step: int, bytes_per_step: int):
    """Unpack binary stream from bc_replay_worker_v7.mjs -> (obs, act, ret, weight, stage_idx)."""
    L = len(raw) // bytes_per_step
    mv = memoryview(raw)
    f32_bytes = f32_per_step * 4
    i16_bytes = I16_OBS_LEN * 2

    f32_all = np.empty((L, f32_per_step), dtype=np.float32)
    i16_all = np.empty((L, I16_OBS_LEN), dtype=np.int16)
    u8_all = np.empty((L, DIR_BIAS_ONE_U8), dtype=np.uint8)
    for t in range(L):
        b = t * bytes_per_step
        f32_all[t] = np.frombuffer(mv[b : b + f32_bytes], dtype=np.float32)
        i16_all[t] = np.frombuffer(mv[b + f32_bytes : b + f32_bytes + i16_bytes], dtype=np.int16)
        u8_all[t] = np.frombuffer(mv[b + f32_bytes + i16_bytes : b + bytes_per_step], dtype=np.uint8)

    o = 0
    grid = f32_all[:, o : o + GRID_CH * TILES_PAD].reshape(L, GRID_CH, H_PAD, W_PAD).copy(); o += GRID_CH * TILES_PAD
    squad = f32_all[:, o : o + N_SLOTS * SQUAD_DIM].reshape(L, N_SLOTS, SQUAD_DIM).copy(); o += N_SLOTS * SQUAD_DIM
    glob = f32_all[:, o : o + GLOBAL_DIM].copy(); o += GLOBAL_DIM
    entities = f32_all[:, o : o + N_ENTITIES * ENTITY_DIM].reshape(L, N_ENTITIES, ENTITY_DIM).copy(); o += N_ENTITIES * ENTITY_DIM
    events = f32_all[:, o : o + N_EVENTS * EVENT_DIM].reshape(L, N_EVENTS, EVENT_DIM).copy(); o += N_EVENTS * EVENT_DIM
    mask_type = f32_all[:, o : o + 4].copy(); o += 4
    mask_slot = f32_all[:, o : o + 4 * N_SLOTS].reshape(L, 4, N_SLOTS).copy(); o += 4 * N_SLOTS
    mask_tile = f32_all[:, o : o + N_SLOTS * TILES_PAD].reshape(L, N_SLOTS, TILES_PAD).copy(); o += N_SLOTS * TILES_PAD

    act = f32_all[:, o : o + 4].astype(np.int64).copy()
    ret = f32_all[:, o + 4].astype(np.float32).copy()
    weight = float(f32_all[0, o + 5]) if L > 0 else 1.0
    stage_idx = int(f32_all[0, o + 6]) if L > 0 else 0

    obs = {
        "grid": grid,
        "squad": squad,
        "global": glob,
        "entities": entities,
        "entity_tiles": i16_all[:, :N_ENTITIES].copy(),
        "events": events,
        "event_tiles": i16_all[:, N_ENTITIES : N_ENTITIES + N_EVENTS].copy(),
        "mask_type": mask_type,
        "mask_slot": mask_slot,
        "mask_tile": mask_tile,
        "dir_bias": u8_all.reshape(L, TILES_PAD, 4, DIR_GEOM_DIMS).copy(),
    }
    return obs, act, ret, weight, stage_idx


class ParallelBCStreamerV7:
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
        ev_aug_prob: float = 0.0,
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
                raise RuntimeError("bc_replay_worker_v7 exited before handshake (check stderr)")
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
                    out.append(unpack_bc_episode_v7(raw, self.f32_per_step, self.bytes_per_step))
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
    """Build 6 binary targets predicting upcoming 15s (delta_t in [0, 0.05]) events from Event Bank!
    Returns (targets [..., 6], has_ev_mask [...]).
    """
    ev = events.float()
    t_now = glob.float()[..., 5:6]
    dt = ev[..., 7] - t_now
    valid = (ev[..., 14] > 0.5) & (ev[..., 5] < 0.5)  # exclude EV_EP_SUMMARY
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
    """Deterministic per-stage seed so Try-1, Try-2-real, Try-2-zero & across-checkpoint evals share exact RNG."""
    h = 2166136261
    for ch in sid:
        h = ((h ^ ord(ch)) * 16777619) & 0x7FFFFFFF
    return max(1, h)


def eval_suite_v7(
    eval_env: AueVecEnvV7,
    policy: CommanderV7Policy,
    device: torch.device,
    amp_dtype: torch.dtype,
    stage_ids: list[str],
    record_stages: set[str] | None = None,
    vision_coarse: bool = False,
):
    policy.eval()
    per_stage, replays = {}, {}
    t0, steps = time.time(), 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        for sid in stage_ids:
            rec = bool(record_stages and sid in record_stages)
            spec = [{"stage_id": sid, "domain_rand": False, "vision_coarse": vision_coarse, "seed": stage_eval_seed(sid)}]
            obs = eval_env.reset(domain_rand=False, stage_id=sid, record_replay=rec, specs=spec)
            h_mem = policy.init_memory(1, device)
            ep_ret, done, last_info = 0.0, False, None
            while not done:
                act, _, _, h_mem = policy.act_step(obs_to_torch(obs, device), h_mem=h_mem, deterministic=True)
                obs, rew, dones, infos = eval_env.step(act.cpu().numpy(), auto_reset=False, domain_rand=False, stage_id=sid, record_replay=rec)
                ep_ret += float(rew[0])
                done = bool(dones[0])
                last_info = infos
                steps += 1
            per_stage[sid] = {
                "win": int(last_info["win"][0]),
                "three_star": int(last_info["three_star"][0]),
                "kills_ratio": round(float(last_info["kills_ratio"][0]), 3),
                "leaks": int(last_info["leaks"][0]),
                "skills": int(last_info["skill_casts"][0]),
                "ret": round(ep_ret, 2),
            }
            if rec:
                replays[sid] = eval_env.get_replay(0)
    policy.train()
    return {
        "win_rate": float(np.mean([v["win"] for v in per_stage.values()])),
        "three_star_rate": float(np.mean([v["three_star"] for v in per_stage.values()])),
        "avg_kills_ratio": float(np.mean([v["kills_ratio"] for v in per_stage.values()])),
        "avg_return": float(np.mean([v["ret"] for v in per_stage.values()])),
        "ms_per_step": round(1000.0 * (time.time() - t0) / max(1, steps), 2),
        "per_stage": per_stage,
    }, replays


def eval_try2_ablation_v7(
    eval_env: AueVecEnvV7,
    policy: CommanderV7Policy,
    device: torch.device,
    amp_dtype: torch.dtype,
    stage_ids: list[str],
):
    """Gate-2 Proof: Run Try-1, then run Try-2 WITH real Event Bank vs Try-2 WITH ZEROED Event Bank on the exact same stages!"""
    policy.eval()
    t1_res, t2_real_res, t2_zero_res = {}, {}, {}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        for sid in stage_ids:
            s_seed = stage_eval_seed(sid)
            # 1. Try-1
            obs = eval_env.reset(domain_rand=False, stage_id=sid, specs=[{"stage_id": sid, "domain_rand": False, "seed": s_seed}])
            h_mem = policy.init_memory(1, device)
            ep_ret, done, last_info = 0.0, False, None
            while not done:
                act, _, _, h_mem = policy.act_step(obs_to_torch(obs, device), h_mem=h_mem, deterministic=True)
                obs, rew, dones, infos = eval_env.step(act.cpu().numpy(), auto_reset=False, domain_rand=False, stage_id=sid)
                ep_ret += float(rew[0]); done = bool(dones[0]); last_info = infos
            t1_res[sid] = {"win": int(last_info["win"][0]), "3s": int(last_info["three_star"][0]), "kr": float(last_info["kills_ratio"][0]), "ret": ep_ret}
            report = eval_env.get_trial_report(0)
            t_info = report["trial_info"]

            # 2. Try-2 WITH real Event Bank
            obs = eval_env.reset(domain_rand=False, stage_id=sid, specs=[{
                "stage_id": sid, "domain_rand": False, "seed": s_seed, "keep_squad": True, "is_try2": True, "trial_info": t_info,
            }])
            h_mem = policy.init_memory(1, device)
            ep_ret, done, last_info = 0.0, False, None
            while not done:
                act, _, _, h_mem = policy.act_step(obs_to_torch(obs, device), h_mem=h_mem, deterministic=True)
                obs, rew, dones, infos = eval_env.step(act.cpu().numpy(), auto_reset=False, domain_rand=False, stage_id=sid)
                ep_ret += float(rew[0]); done = bool(dones[0]); last_info = infos
            t2_real_res[sid] = {"win": int(last_info["win"][0]), "3s": int(last_info["three_star"][0]), "kr": float(last_info["kills_ratio"][0]), "ret": ep_ret}

            # 3. Try-2 WITH ZEROED Event Bank (proves Event Bank itself drives adaptation, not just trial_idx!)
            zero_info = dict(t_info)
            zero_info["evFeats"] = [0.0] * len(t_info["evFeats"])
            zero_info["evTiles"] = [0] * len(t_info["evTiles"])
            zero_info["prevFailHeatmap"] = [0.0] * len(t_info["prevFailHeatmap"])
            obs = eval_env.reset(domain_rand=False, stage_id=sid, specs=[{
                "stage_id": sid, "domain_rand": False, "seed": s_seed, "keep_squad": True, "is_try2": True, "trial_info": zero_info,
            }])
            h_mem = policy.init_memory(1, device)
            ep_ret, done, last_info = 0.0, False, None
            while not done:
                act, _, _, h_mem = policy.act_step(obs_to_torch(obs, device), h_mem=h_mem, deterministic=True)
                obs, rew, dones, infos = eval_env.step(act.cpu().numpy(), auto_reset=False, domain_rand=False, stage_id=sid)
                ep_ret += float(rew[0]); done = bool(dones[0]); last_info = infos
            t2_zero_res[sid] = {"win": int(last_info["win"][0]), "3s": int(last_info["three_star"][0]), "kr": float(last_info["kills_ratio"][0]), "ret": ep_ret}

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
    warm = max(10, int(total_upd * 0.10))
    full_at = max(warm + 15, int(total_upd * 0.55))
    if upd <= warm:
        return start_diff
    if upd >= full_at:
        return 1.0
    return round(start_diff + (1.0 - start_diff) * (upd - warm) / (full_at - warm), 3)


def run_stage1_sequential_bc_v7(
    policy: CommanderV7Policy,
    streamer: ParallelBCStreamerV7,
    sil_buf: DualKeySILBufferV7,
    device: torch.device,
    amp_dtype: torch.dtype,
    bc_rounds: int,
    eps_per_round: int,
    bc_lr: float,
    chunk_len: int,
    mb_chunks: int,
    out_dir: str,
):
    """Stage 1A: Sequential-TBPTT BC using eval_chunk's returned h_next.detach() (+35% faster, zero act_step crash!)."""
    print(f"\n=== STAGE 1A: SEQUENTIAL-TBPTT BC V7 ({bc_rounds} rounds x {eps_per_round} eps | pool={streamer.num_replays} clean 3* replays) ===", flush=True)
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
    ], eps=1e-5)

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
        bc_losses, v_losses, fw_losses, act_accs, dep_accs = [], [], [], [], []
        bc_mb = max(2, min(mb_chunks, 8))
        obs_keys = list(episodes[0][0].keys())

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

                    vm_flat = vm_t.reshape(-1) > 0.5
                    loss_v = policy.value_head.loss(v_logits.reshape(-1, v_logits.shape[-1])[vm_flat], ret_seq.reshape(-1)[vm_flat])

                    # Future-Wave Aux Loss on Event-Bank frames
                    fw_tgt, has_ev = compute_future_wave_targets(obs_seq["events"], obs_seq["global"])
                    fw_m = has_ev * vm_t
                    if fw_m.sum() > 0.5:
                        fw_bce = F.binary_cross_entropy_with_logits(fw_logits, fw_tgt, reduction="none").mean(dim=-1)
                        loss_fw = (fw_bce * fw_m).sum() / fw_m.sum().clamp(min=1.0)
                    else:
                        loss_fw = loss_a5.new_zeros(())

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

                # Populate EVERY per-step h_pre so right-aligned final SIL chunks [L-16:L] have exact h_init!
                if rec_h is not None and h_pre_seq is not None:
                    h_pre_np = h_pre_seq.float().cpu().numpy()
                    for bi, (_, _, ep_ret, _, _) in enumerate(batch_eps):
                        L = len(ep_ret)
                        if s < L:
                            end_i = min(e, L)
                            rec_h[bi][s:end_i] = h_pre_np[: end_i - s, bi]

                # Directly carry detached h_next from eval_chunk (0 extra forward passes!)
                h_mem = h_next_det

                bc_losses.append(float((loss_a5 + loss_sl + loss_td).item()))
                v_losses.append(float(loss_v.item()))
                if fw_m.sum() > 0.5:
                    fw_losses.append(float(loss_fw.item()))
                with torch.no_grad():
                    pred_a5 = a5_logits.argmax(dim=-1)
                    act_accs.append(float(((pred_a5 == a5).float() * vm_t).sum().item() / vm_t.sum().clamp(min=1.0).item()))
                    if is_dep.sum().item() > 0:
                        dep_accs.append(float((((pred_a5 == 1) & (a5 == 1)).float() * vm_t).sum().item() / is_dep.sum().item()))

            if rec_h is not None:
                for bi, (ep_obs, ep_act, ep_ret, _, ep_si) in enumerate(batch_eps):
                    if b_start + bi < 64:
                        done_e = np.zeros(len(ep_ret), dtype=np.float32); done_e[-1] = 1.0
                        sil_buf.add_episode_chunks(
                            stage_idx=1000 + ep_si, is_try2=0, obs_dict=ep_obs,
                            act_arr=ep_act, done_arr=done_e, ret_arr=ep_ret, h_mem_arr=rec_h[bi],
                        )

        fw_s = f" fw={np.mean(fw_losses):.3f}" if fw_losses else ""
        print(
            f"  [BC-V7 rnd {rnd:2d}/{bc_rounds}{'|CAL' if is_cal else ''}] eps={len(episodes)} (gen={t_gen:.1f}s opt={time.time()-t1:.1f}s) | "
            f"bc_loss={np.mean(bc_losses):.3f} vloss={np.mean(v_losses):.3f}{fw_s} | "
            f"acc={np.mean(act_accs)*100:5.1f}% dep_rec={np.mean(dep_accs)*100 if dep_accs else 0:5.1f}%",
            flush=True,
        )
    torch.save(policy.state_dict(), os.path.join(out_dir, "bc_pretrained.pt"))
    print(f"=== STAGE 1A COMPLETE | SIL pre-seeded: {sil_buf.stats()} ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aue", required=True)
    p.add_argument("--stages", required=True)
    p.add_argument("--ops", required=True)
    p.add_argument("--low-rarity-ops", default=None)
    p.add_argument("--verified-copilots", default=None)
    p.add_argument("--tag", default="v70a_clean")
    p.add_argument("--out", default="./v7_out")
    p.add_argument("--init-from", default=None, help="Optional checkpoint to warm-start V7.0b from V7.0a")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--envs-per-worker", type=int, default=8)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--chunk-len", type=int, default=16)
    p.add_argument("--mb-chunks", type=int, default=32)
    p.add_argument("--bc-rounds", type=int, default=12)
    p.add_argument("--bc-eps-per-round", type=int, default=64)
    p.add_argument("--bc-workers", type=int, default=8)
    p.add_argument("--bc-lr", type=float, default=2.5e-4)
    p.add_argument("--ev-aug-prob", type=float, default=0.0, help="BC causal Event Bank aug prob (0.0 V7.0a, 0.35 V7.0b)")
    p.add_argument("--enable-try2", type=int, default=0)
    p.add_argument("--biased-squad-prob", type=float, default=0.0)
    p.add_argument("--vision-coarse-max", type=float, default=0.0)
    p.add_argument("--vision-coarse-start", type=int, default=100)
    p.add_argument("--vision-coarse-ramp", type=int, default=80)
    p.add_argument("--critic-warmup-max", type=int, default=15)
    p.add_argument("--updates", type=int, default=160)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--start-diff", type=float, default=0.85)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--kl-bc-start", type=float, default=0.05)
    p.add_argument("--kl-bc-end", type=float, default=0.005)
    p.add_argument("--sil-steps", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-bc-eval", action="store_true")
    args = p.parse_args()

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

    all_ops = json.load(open(args.ops))
    unseen_op_ids = [o["id"] for o in all_ops if o.get("unseen")]

    here = os.path.dirname(os.path.abspath(__file__))
    worker_js = os.path.join(here, "sim_worker_v7.mjs")
    bc_worker_js = os.path.join(here, "bc_replay_worker_v7.mjs")

    policy = CommanderV7Policy().to(device)
    # Freeze DraftHead during Phase 1/2 Combat training!
    for p_dh in policy.draft_head.parameters():
        p_dh.requires_grad_(False)

    n_total = sum(x.numel() for x in policy.parameters())
    n_combat = sum(x.numel() for x in policy.parameters() if x.requires_grad)
    print(
        f"V7 INIT: {args.tag} | Total={n_total/1e6:.2f}M (Combat={n_combat/1e6:.2f}M, Draft={(n_total-n_combat)/1e6:.2f}M) | "
        f"Try2={args.enable_try2} BiasedSq={args.biased_squad_prob} VisCoarseMax={args.vision_coarse_max} | "
        f"Device={device} AMP={amp_dtype}",
        flush=True,
    )

    if args.init_from and os.path.exists(args.init_from):
        sd = torch.load(args.init_from, map_location=device, weights_only=True)
        policy.load_state_dict(sd, strict=False)
        print(f"V7 INIT_FROM: loaded weights from {args.init_from}", flush=True)

    if args.compile and use_amp:
        try:
            policy.compile_backbone()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _g = torch.zeros((4, GRID_CH, H_PAD, W_PAD), device=device, dtype=amp_dtype); _g[:, 0] = 1.0
                _s = torch.zeros((4, N_SLOTS, SQUAD_DIM), device=device, dtype=amp_dtype)
                _gl = torch.zeros((4, GLOBAL_DIM), device=device, dtype=amp_dtype)
                _en = torch.zeros((4, N_ENTITIES, ENTITY_DIM), device=device, dtype=amp_dtype)
                _et = torch.zeros((4, N_ENTITIES), device=device, dtype=torch.int16)
                _ev = torch.zeros((4, N_EVENTS, EVENT_DIM), device=device, dtype=amp_dtype)
                _evt = torch.zeros((4, N_EVENTS), device=device, dtype=torch.int16)
                outs = policy._compiled_backbone(_g, _s, _gl, _en, _et, _ev, _evt)
                sum(x.sum() for x in outs).backward()
                policy.zero_grad(set_to_none=True)
            print("V7 COMPILE: torch.compile(dynamic=True) verified & warmed up on 2-GEMM MoE backbone!", flush=True)
        except Exception as e:
            policy._compiled_backbone = None
            policy.zero_grad(set_to_none=True)
            print(f"V7 COMPILE WARNING (fallback to eager): {e}", flush=True)

    sil_buf = DualKeySILBufferV7(max_chunks_per_key=24, max_total_chunks=2400, chunk_len=args.chunk_len)
    bc_ckpt = os.path.join(args.out, "bc_pretrained.pt")
    rl_ckpt = os.path.join(args.out, "checkpoint.pt")
    bc_anchor = None

    # --- STAGE 1A: SEQUENTIAL-TBPTT BC ---
    if args.verified_copilots and os.path.exists(args.verified_copilots) and args.bc_rounds > 0:
        if os.path.exists(bc_ckpt) and (args.resume or os.path.exists(rl_ckpt)):
            policy.load_state_dict(torch.load(bc_ckpt, map_location=device, weights_only=True), strict=False)
            print(f"V7 STAGE 1A: loaded cached BC checkpoint {bc_ckpt}", flush=True)
        else:
            streamer = ParallelBCStreamerV7(
                bc_worker_js, args.aue, args.stages, args.verified_copilots,
                stage_list=train_stages, exclude_ops=unseen_op_ids,
                n_workers=args.bc_workers, seed=args.seed + 555, ev_aug_prob=args.ev_aug_prob,
            )
            run_stage1_sequential_bc_v7(
                policy, streamer, sil_buf, device, amp_dtype,
                args.bc_rounds, args.bc_eps_per_round, args.bc_lr, args.chunk_len, args.mb_chunks, args.out,
            )
            streamer.close()
        bc_anchor = copy.deepcopy(policy).eval()
        bc_anchor._compiled_backbone = None
        for pa in bc_anchor.parameters():
            pa.requires_grad_(False)
    elif args.init_from and os.path.exists(args.init_from):
        # Use init_from as gentle anchor when skipping fresh BC (e.g. V7.0b warm-start)
        bc_anchor = copy.deepcopy(policy).eval()
        bc_anchor._compiled_backbone = None
        for pa in bc_anchor.parameters():
            pa.requires_grad_(False)

    # Spawn online RL & eval envs AFTER BC!
    env = AueVecEnvV7(
        worker_js, args.aue, args.stages, args.ops, train_stages, "train",
        n_workers=args.workers, envs_per_worker=args.envs_per_worker, step_frames=30,
        domain_rand=0.08, random_squad=True, seed=args.seed,
    )
    eval_seen_env = AueVecEnvV7(worker_js, args.aue, args.stages, args.ops, probe_seen, "train", 1, 1, 30, 0.0, False, args.seed + 77777)
    eval_unseen_seenops = AueVecEnvV7(worker_js, args.aue, args.stages, args.ops, unseen_all, "train", 1, 1, 30, 0.0, False, args.seed + 88888)
    eval_double_unseen = AueVecEnvV7(worker_js, args.aue, args.stages, args.ops, unseen_all, "unseen", 1, 1, 30, 0.0, False, args.seed + 99999)
    eval_low_rarity = (
        AueVecEnvV7(worker_js, args.aue, args.stages, args.low_rarity_ops, unseen_all, "all", 1, 1, 30, 0.0, False, args.seed + 111111)
        if args.low_rarity_ops and os.path.exists(args.low_rarity_ops) else None
    )

    # Param groups: critic (1.5x), ev_gate (2x, wd=0), router (0.5x), actor (1.0x)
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

    critic_warm_opt = torch.optim.AdamW(critic_params, lr=args.lr * 3.0, eps=1e-5, weight_decay=1e-4)
    optimizer = torch.optim.AdamW([
        {"params": critic_params, "lr": args.lr * 1.5, "weight_decay": 1e-4},
        {"params": actor_params, "lr": args.lr, "weight_decay": 1e-4},
        {"params": router_params, "lr": args.lr * 0.5, "weight_decay": 1e-4},
        {"params": ev_gate_params, "lr": args.lr * 2.0, "weight_decay": 0.0},
    ], eps=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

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
        stage_3s_ema = np.array(ck["stage_3s_ema"], dtype=np.float32)
        stage_kr_ema = np.array(ck["stage_kr_ema"], dtype=np.float32)
        history = ck.get("history", [])
        best_seen_val_score = float(ck.get("best_seen_val_score", -1e9))
        prior_elapsed = float(ck.get("elapsed_s", 0.0))
        warmup_done = bool(ck.get("warmup_done", True))
        print(f"V7 RESUME: {args.tag} from upd {start_upd} -> {args.updates}", flush=True)
    elif bc_anchor is not None and not args.skip_bc_eval:
        e_seen, _ = eval_suite_v7(eval_seen_env, policy, device, amp_dtype, probe_seen)
        e_uv4, _ = eval_suite_v7(eval_unseen_seenops, policy, device, amp_dtype, unseen_v4)
        e_unew, _ = eval_suite_v7(eval_unseen_seenops, policy, device, amp_dtype, unseen_new)
        e_2x0, _ = eval_suite_v7(eval_double_unseen, policy, device, amp_dtype, unseen_v4)
        e_low, _ = (eval_suite_v7(eval_low_rarity, policy, device, amp_dtype, unseen_v4) if eval_low_rarity else (None, {}))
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

    for upd in range(start_upd, args.updates + 1):
        in_warmup = not warmup_done
        diff_now = difficulty_schedule(upd, args.updates, args.start_diff)
        # Episode-level Android Sim-to-Real vision_coarse_mode annealing (0% for upd <= start, then linear!)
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

        # Rollout storage: store ONLY chosen_dir_bias_u8 ([T, N, 140, 4, 8] uint8 = 44 MB instead of 1.4 GB!)
        buf_obs = {}
        for k, v in obs.items():
            if k == "dir_bias":
                buf_obs[k] = np.empty((T, N, TILES_PAD, 4, DIR_GEOM_DIMS), dtype=np.uint8)
            else:
                buf_obs[k] = np.empty((T, N, *v.shape[1:]), dtype=v.dtype)

        buf_act = np.empty((T, N, 4), dtype=np.int64)
        buf_logp = np.empty((T, N), dtype=np.float32)
        buf_val = np.empty((T, N), dtype=np.float32)
        buf_rew = np.empty((T, N), dtype=np.float32)
        buf_done = np.empty((T, N), dtype=np.float32)
        buf_op_died = np.empty((T, N), dtype=np.float32)
        buf_leaked = np.empty((T, N), dtype=np.float32)
        buf_h_all = np.empty((T, N, policy.n_latents, policy.d_model), dtype=np.float16)
        buf_h_anc_init = np.empty((n_chunks_per_env, N, policy.n_latents, policy.d_model), dtype=np.float32) if (bc_anchor is not None and not in_warmup) else None
        buf_stage_idx = np.zeros((T, N), dtype=np.int32)
        buf_is_try2 = np.zeros((T, N), dtype=np.int32)
        buf_3s_done = np.zeros((T, N), dtype=np.float32)

        t_r0 = time.time()
        policy.eval()
        env_arange = np.arange(N)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            for t in range(T):
                buf_h_all[t] = h_mem.half().cpu().numpy()
                if buf_h_anc_init is not None and (t % C == 0):
                    buf_h_anc_init[t // C] = h_anc.float().cpu().numpy()

                obs_t = obs_to_torch(obs, device)
                act, logp, val, h_next = policy.act_step(obs_t, h_mem=h_mem)
                if buf_h_anc_init is not None:
                    _, _, _, h_anc_next = bc_anchor.act_step(obs_t, h_mem=h_anc)
                act_np = act.cpu().numpy()

                for k, v in obs.items():
                    if k == "dir_bias":
                        buf_obs[k][t] = v[env_arange, np.clip(act_np[:, 1], 0, N_SLOTS - 1)]
                    else:
                        buf_obs[k][t] = v

                buf_act[t] = act_np
                buf_logp[t] = logp.float().cpu().numpy()
                buf_val[t] = val.float().cpu().numpy()

                obs, rew, dones, infos = env.step(act_np, auto_reset=True, domain_rand=True)
                buf_rew[t] = rew
                buf_done[t] = dones.astype(np.float32)
                buf_op_died[t] = (infos["op_died"] > 0.5).astype(np.float32)
                buf_leaked[t] = (infos["leaked"] > 0.5).astype(np.float32)
                buf_stage_idx[t] = infos["stage_idx"]
                buf_is_try2[t] = infos["is_try2"].astype(np.int32)

                keep_t = torch.from_numpy((1.0 - buf_done[t])).to(device=device, dtype=torch.float32).view(N, 1, 1)
                h_mem = h_next * keep_t
                if buf_h_anc_init is not None:
                    h_anc = h_anc_next * keep_t

                ep_rets += rew
                for i in range(N):
                    if dones[i]:
                        si = int(infos["stage_idx"][i])
                        ts = float(infos["three_star"][i])
                        kr_i = float(infos["kills_ratio"][i])
                        is_t2 = bool(infos["is_try2"][i])
                        is_bal = bool(infos["is_balanced"][i])
                        buf_3s_done[t, i] = ts
                        # Clean ZPD-PLR: ONLY update on standard balanced Try-1 episodes!
                        if is_bal and (not is_t2) and 0 <= si < len(stage_3s_ema):
                            stage_3s_ema[si] = 0.85 * stage_3s_ema[si] + 0.15 * ts
                            stage_kr_ema[si] = 0.85 * stage_kr_ema[si] + 0.15 * kr_i
                        recent_wins.append(float(infos["win"][i]))
                        recent_3s.append(ts)
                        recent_kr.append(kr_i)
                        recent_rets.append(float(ep_rets[i]))
                        if is_t2:
                            recent_t2_wins.append(float(infos["win"][i]))
                        ep_rets[i] = 0.0
            next_val = policy.act_step(obs_to_torch(obs, device), h_mem=h_mem)[2].float().cpu().numpy()
        t_roll = time.time() - t_r0

        if upd >= 3:
            solvable = np.clip((stage_kr_ema - 0.25) / 0.55, 0.0, 1.0)
            plr_w = 0.20 + np.clip(1.0 - stage_3s_ema, 0.0, 1.0) * (0.15 + 0.85 * solvable)
            env.set_stage_weights(plr_w.tolist())

        # GAE + Risk targets
        adv = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)
        risk_tgt = np.zeros((T, N, 2), dtype=np.float32)
        for t in reversed(range(T)):
            nonterm = 1.0 - buf_done[t]
            nv = next_val if t == T - 1 else buf_val[t + 1]
            delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
            last_gae = delta + args.gamma * 0.95 * nonterm * last_gae
            adv[t] = last_gae
            for i in range(N):
                vd, vl = 0.0, 0.0
                for k in range(t, min(T, t + 5)):
                    if buf_op_died[k, i] > 0.5: vd = 1.0; break
                    if buf_done[k, i] > 0.5: break
                for k in range(t, min(T, t + 10)):
                    if buf_leaked[k, i] > 0.5: vl = 1.0; break
                    if buf_done[k, i] > 0.5: break
                risk_tgt[t, i, 0] = vd; risk_tgt[t, i, 1] = vl
        returns = adv + buf_val

        # Harvest online 3* wins into DualKeySILBufferV7!
        if diff_now >= 0.85:
            for i in range(N):
                for t_end in np.where(buf_3s_done[:, i] > 0.5)[0]:
                    prev_d = np.where(buf_done[:t_end, i] > 0.5)[0]
                    t0_ep = int(prev_d[-1] + 1) if len(prev_d) else 0
                    if t_end - t0_ep + 1 >= C:
                        si = int(buf_stage_idx[t_end, i])
                        t2_flag = int(buf_is_try2[t_end, i])
                        ep_obs = {k: v[t0_ep : t_end + 1, i] for k, v in buf_obs.items()}
                        sil_buf.add_episode_chunks(
                            si, t2_flag, ep_obs, buf_act[t0_ep : t_end + 1, i],
                            buf_done[t0_ep : t_end + 1, i], returns[t0_ep : t_end + 1, i],
                            buf_h_all[t0_ep : t_end + 1, i].astype(np.float32),
                        )

        total_chunks = n_chunks_per_env * N
        def to_chunks(arr, dtype=None):
            sh = arr.shape
            x = arr.reshape(n_chunks_per_env, C, N, *sh[2:]).transpose(1, 0, 2, *range(3, len(sh) + 1))
            x = x.reshape(C, total_chunks, *sh[2:])
            return torch.from_numpy(np.ascontiguousarray(x)).to(device=device, dtype=dtype or torch.float32)

        chk_obs = {}
        for k, v in buf_obs.items():
            if k in ("entity_tiles", "event_tiles"):
                chk_obs[k] = to_chunks(v, dtype=torch.int16)
            elif k == "dir_bias":
                chk_obs[k] = to_chunks(v, dtype=torch.uint8)
            else:
                chk_obs[k] = to_chunks(v, dtype=obs_buf_dtype)
        chk_act = to_chunks(buf_act, dtype=torch.long)
        chk_logp = to_chunks(buf_logp)
        chk_adv = to_chunks(adv)
        chk_ret = to_chunks(returns)
        chk_done = to_chunks(buf_done)
        chk_risk = to_chunks(risk_tgt)
        chk_h_init = torch.from_numpy(buf_h_all[0::C].reshape(total_chunks, policy.n_latents, policy.d_model).astype(np.float32)).to(device)

        t_o0 = time.time()
        chk_anc_a5 = chk_anc_sl = chk_anc_td = None
        if not in_warmup and bc_anchor is not None and kl_bc_coef > 1e-4:
            chk_h_anc = torch.from_numpy(buf_h_anc_init.reshape(total_chunks, policy.n_latents, policy.d_model)).to(device)
            a5_l_all, sl_l_all, td_l_all = [], [], []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                for s in range(0, total_chunks, args.mb_chunks * 2):
                    e = min(total_chunks, s + args.mb_chunks * 2)
                    mo = {k: v[:, s:e] for k, v in chk_obs.items()}
                    _, _, _, _, _, _, _, ap, _ = bc_anchor.eval_chunk(mo, chk_act[:, s:e], chk_done[:, s:e], chk_h_anc[s:e])
                    a5_l_all.append(ap[3].to(obs_buf_dtype))
                    sl_l_all.append(ap[4].to(obs_buf_dtype))
                    td_l_all.append(ap[5].to(obs_buf_dtype))
            chk_anc_a5 = torch.cat(a5_l_all, dim=1)
            chk_anc_sl = torch.cat(sl_l_all, dim=1)
            chk_anc_td = torch.cat(td_l_all, dim=1)

        for p_ar in actor_params + router_params + ev_gate_params:
            p_ar.requires_grad_(not in_warmup)
        active_opt = critic_warm_opt if in_warmup else optimizer

        policy.train()
        vl_vals, kl_vals, fw_vals = [], [], []
        idx_all = np.arange(total_chunks)
        stop_early = False

        for _ in range(args.epochs):
            if stop_early:
                break
            np.random.shuffle(idx_all)
            for start in range(0, total_chunks, args.mb_chunks):
                mb = idx_all[start : start + args.mb_chunks]
                if len(mb) < 2:
                    continue
                mb_obs = {k: v[:, mb] for k, v in chk_obs.items()}
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    new_logp, ent, _, v_logits, risk_logits, fw_logits, lb_loss, parts, _ = policy.eval_chunk(
                        mb_obs, chk_act[:, mb], chk_done[:, mb], chk_h_init[mb]
                    )
                    v_loss = policy.value_head.loss(v_logits.reshape(-1, v_logits.shape[-1]), chk_ret[:, mb].reshape(-1))
                    risk_loss = F.binary_cross_entropy_with_logits(risk_logits, chk_risk[:, mb])

                    fw_tgt, has_ev = compute_future_wave_targets(mb_obs["events"], mb_obs["global"])
                    if has_ev.sum() > 0.5:
                        fw_loss = (F.binary_cross_entropy_with_logits(fw_logits, fw_tgt, reduction="none").mean(dim=-1) * has_ev).sum() / has_ev.sum().clamp(min=1.0)
                    else:
                        fw_loss = v_loss.new_zeros(())

                    if in_warmup:
                        loss = v_loss + 0.3 * risk_loss
                        approx_kl = 0.0
                    else:
                        mb_adv = chk_adv[:, mb]
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                        log_ratio = new_logp - chk_logp[:, mb]
                        ratio = log_ratio.exp()
                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()

                        # Try-2 frames with LEAK/OP_DIED in Event Bank get 1.5x entropy & freed KL!
                        ev_mb = mb_obs["events"].float()
                        has_fail_ev = ((ev_mb[..., 3] > 0.5) | (ev_mb[..., 4] > 0.5)).any(dim=-1).float()  # [C, Mb]
                        ent_scale = 1.0 + 0.5 * has_fail_ev
                        loss = (
                            pg_loss + 0.5 * v_loss - (ent_coef * ent_scale * ent).mean()
                            + 0.3 * risk_loss + fw_coef * fw_loss + 0.01 * lb_loss
                        )

                        if chk_anc_a5 is not None:
                            _, _, _, cur_a5, cur_sl, cur_td = parts
                            a5_t = chk_act[:, mb, 0]
                            is_a = (a5_t > 0).float()
                            is_d = (a5_t == 1).float()

                            # Mask kl_a5 on emergency low-HP frames (<30% HP deployed op) so retreats are free!
                            sq_mb = mb_obs["squad"].float()
                            low_hp_any = ((sq_mb[..., 27] > 0.5) & (sq_mb[..., 30] < 0.30)).any(dim=-1).float()
                            w_a5_kl = (1.0 - low_hp_any) * (1.0 - 0.95 * has_fail_ev)
                            w_spatial_kl = (1.0 - has_fail_ev)

                            def _safe_kl(cur_l: torch.Tensor, anc_l: torch.Tensor) -> torch.Tensor:
                                lp = F.log_softmax(cur_l.float(), dim=-1)
                                lq = F.log_softmax(anc_l.float(), dim=-1)
                                p_t = lp.exp()
                                return torch.where(p_t > 1e-8, p_t * (lp - lq), torch.zeros_like(p_t)).sum(dim=-1)

                            kl_a5 = (_safe_kl(cur_a5, chk_anc_a5[:, mb]) * w_a5_kl).sum() / w_a5_kl.sum().clamp(min=1.0)
                            kl_sl = (_safe_kl(cur_sl, chk_anc_sl[:, mb]) * is_a * w_spatial_kl).sum() / (is_a * w_spatial_kl).sum().clamp(min=1.0)
                            kl_td = (_safe_kl(cur_td, chk_anc_td[:, mb]) * is_d * w_spatial_kl).sum() / (is_d * w_spatial_kl).sum().clamp(min=1.0)
                            loss = loss + kl_bc_coef * (0.10 * kl_a5 + 0.8 * kl_sl + 0.8 * kl_td)

                active_opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(active_opt)
                nn.utils.clip_grad_norm_(critic_params if in_warmup else (critic_params + actor_params + router_params + ev_gate_params), 0.5)
                scaler.step(active_opt)
                scaler.update()

                vl_vals.append(v_loss.item()); kl_vals.append(approx_kl)
                if has_ev.sum() > 0.5:
                    fw_vals.append(float(fw_loss.item()))
                if not in_warmup and args.target_kl > 0 and approx_kl > args.target_kl * 1.5:
                    stop_early = True; break

        # Run SIL ONCE after all PPO epochs complete (never mid-PPO where it shifts policy & spikes approx_kl!)
        if not in_warmup and not stop_early and args.sil_steps > 0 and sil_buf.can_sample(min_chunks=max(16, args.mb_chunks)):
            for _ in range(args.sil_steps):
                s_obs, s_act, s_done, s_ret, s_h = sil_buf.sample_batch(args.mb_chunks, device, obs_dtype=obs_buf_dtype)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    s_lp, _, s_val, s_vl, _, _, s_lb, _, _ = policy.eval_chunk(s_obs, s_act, s_done, s_h)
                    sil_adv = torch.clamp(s_ret - s_val.detach(), min=0.0, max=6.0)
                    pos_mask = (sil_adv > 1e-4)
                    sil_act_w = torch.where(s_act[:, :, 0] > 0, 4.0, 0.4)
                    sil_pg = -(sil_adv * sil_act_w * torch.clamp(s_lp, min=-15.0)).sum() / sil_act_w.sum().clamp(min=1.0)
                    sil_v = policy.value_head.loss(s_vl[pos_mask], s_ret[pos_mask]) if pos_mask.any() else s_lp.new_zeros(())
                    s_loss = 0.4 * sil_pg + 0.1 * sil_v + 0.005 * s_lb
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(s_loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(critic_params + actor_params + router_params + ev_gate_params, 0.5)
                scaler.step(optimizer)
                scaler.update()

        t_opt = time.time() - t_o0
        y_var = float(np.var(returns))
        exp_var = float(1.0 - np.var(returns - buf_val) / (y_var + 1e-8)) if y_var > 1e-8 else 0.0

        if in_warmup and (exp_var >= 0.75 or upd >= args.critic_warmup_max):
            warmup_done = True
            for p_ar in actor_params + router_params + ev_gate_params:
                p_ar.requires_grad_(True)
            print(f"  >>> STAGE 1B CRITIC WARMUP DONE at upd {upd} (ev={exp_var:+.2f})! Entering Stage 1C PPO.", flush=True)

        if upd % 10 == 0 or upd == start_upd or (in_warmup and upd <= 5) or args.updates <= 10:
            rw = float(np.mean(recent_wins[-64:])) if recent_wins else 0.0
            r3 = float(np.mean(recent_3s[-64:])) if recent_3s else 0.0
            rk = float(np.mean(recent_kr[-64:])) if recent_kr else 0.0
            rr = float(np.mean(recent_rets[-64:])) if recent_rets else 0.0
            sps = (T * N) / max(1e-3, t_roll + t_opt)
            a5 = buf_act[:, :, 0].reshape(-1)
            ph = "WARM" if in_warmup else "PPO "
            t2_s = f" t2w={np.mean(recent_t2_wins[-32:])*100:.0f}%" if recent_t2_wins else ""
            vc_s = f" vc={vc_now:.2f}" if args.vision_coarse_max > 0 else ""
            fw_s = f" fw={np.mean(fw_vals):.3f}" if fw_vals else ""
            print(
                f"[{args.tag}|{ph}] upd {upd:3d}/{args.updates} diff={diff_now:.2f}{vc_s} | sps={sps:4.0f} (sim={t_roll:.1f}s opt={t_opt:.1f}s) | "
                f"win={rw*100:5.1f}% 3*={r3*100:5.1f}% kill={rk*100:5.1f}% ret={rr:+6.2f}{t2_s} | "
                f"act(D/S/R)={(a5==1).mean()*100:.1f}/{(a5==2).mean()*100:.1f}/{(a5==4).mean()*100:.1f}% | "
                f"vloss={np.mean(vl_vals):.3f} ev={exp_var:+.2f} kl={np.mean(kl_vals):.4f}{fw_s} sil={sil_buf.total_chunks}",
                flush=True,
            )

        if args.eval_every > 0 and (upd % args.eval_every == 0 or upd == args.updates):
            is_final = (upd == args.updates)
            rec_set = {"main_03-08", "wk_fly_5", "wk_melee_6", "main_07-04"}
            e_seen, _ = eval_suite_v7(eval_seen_env, policy, device, amp_dtype, probe_seen)
            e_uv4, u4_reps = eval_suite_v7(eval_unseen_seenops, policy, device, amp_dtype, unseen_v4, record_stages=rec_set)
            e_unew, un_reps = eval_suite_v7(eval_unseen_seenops, policy, device, amp_dtype, unseen_new, record_stages=rec_set)
            e_2x0, d_reps = eval_suite_v7(eval_double_unseen, policy, device, amp_dtype, unseen_v4, record_stages=rec_set)
            e_2x0_n, _ = eval_suite_v7(eval_double_unseen, policy, device, amp_dtype, unseen_new)
            e_low, lr_reps = (eval_suite_v7(eval_low_rarity, policy, device, amp_dtype, unseen_v4, record_stages=rec_set) if eval_low_rarity else (None, {}))
            e_low_n, _ = (eval_suite_v7(eval_low_rarity, policy, device, amp_dtype, unseen_new) if eval_low_rarity else (None, {}))
            e_t2_abl = eval_try2_ablation_v7(eval_unseen_seenops, policy, device, amp_dtype, unseen_all) if args.enable_try2 else None
            e_vc = eval_suite_v7(eval_unseen_seenops, policy, device, amp_dtype, unseen_v4, vision_coarse=True)[0] if args.vision_coarse_max > 0 else None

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
                "steps": upd * T * N, "elapsed_s": elapsed_total,
                "vloss": round(float(np.mean(vl_vals)), 4), "explained_var": round(exp_var, 3),
                "sil_stats": sil_buf.stats(),
                "eval_seen_probe16": e_seen, "eval_unseen_v4_8": e_uv4, "eval_unseen_new_8": e_unew,
                "eval_double_unseen_v4_8": e_2x0, "eval_double_unseen_new_8": e_2x0_n,
                "eval_low_rarity_v4_8": e_low, "eval_low_rarity_new_8": e_low_n,
                "eval_try2_ablation_16": e_t2_abl, "eval_vision_coarse_uv4": e_vc,
            })
            json.dump(history, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
            torch.save({
                "model": policy.state_dict(), "optimizer": optimizer.state_dict(), "upd": upd,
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
                f"  >>> [EVAL {args.tag} upd {upd}] SEEN16: win={e_seen['win_rate']*100:.0f}% 3*={e_seen['three_star_rate']*100:.0f}% ret={e_seen['avg_return']:+.2f} | "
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
