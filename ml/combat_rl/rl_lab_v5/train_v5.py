"""V5 Mega-Generalist Trainer:
132 Train Stages + 16 Unseen Stages (8 V4 Unseen + 8 New Ch7/SUB/Chip Unseen)
x 67 Operators (51 Train + 16 Unseen) + Pure 3*-4* Low-Rarity Exam
+ Progressive Difficulty Curriculum (0.72 -> 1.00) + ZPD-PLR + CondMoE Large (31.5M) / XL (60.2M) / XL88 (87.7M).
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vec_env_v5 import AueVecEnvV5
from model_v5 import ScalingGridSquadPolicy


# Exact V4.4 Unseen 8 stages (for 100% apples-to-apples comparison!)
UNSEEN_V4_8 = [
    "main_03-08", "main_04-04", "main_05-06", "main_06-05",
    "wk_melee_6", "wk_toxic_5", "wk_armor_5", "wk_fly_5",
]
# 8 New harder/diverse unseen stages across Ch7, SUB, and Chip PR-2!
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


def obs_to_torch(obs: dict, device: torch.device) -> dict:
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in obs.items()}


def eval_suite(eval_env: AueVecEnvV5, policy: ScalingGridSquadPolicy, device: torch.device, stage_ids: list[str], record_stages: set[str] | None = None):
    policy.eval()
    per_stage = {}
    replays = {}
    t0 = time.time()
    steps = 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=(torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16), enabled=(device.type == "cuda")):
        for sid in stage_ids:
            rec = bool(record_stages and sid in record_stages)
            obs = eval_env.reset(domain_rand=False, stage_id=sid, record_replay=rec)
            ep_ret, done, last_info = 0.0, False, None
            while not done:
                act, _, _, _, _, _, _ = policy.act_and_eval(obs_to_torch(obs, device), deterministic=True)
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
                replays[sid] = eval_env.get_replay()
    policy.train()
    return {
        "win_rate": float(np.mean([v["win"] for v in per_stage.values()])),
        "three_star_rate": float(np.mean([v["three_star"] for v in per_stage.values()])),
        "avg_kills_ratio": float(np.mean([v["kills_ratio"] for v in per_stage.values()])),
        "avg_return": float(np.mean([v["ret"] for v in per_stage.values()])),
        "ms_per_step": round(1000.0 * (time.time() - t0) / max(1, steps), 2),
        "per_stage": per_stage,
    }, replays


def difficulty_schedule(upd: int, total_upd: int, start_diff: float = 0.72) -> float:
    """Progressive Power-Down Curriculum: gentle ramp reaching 1.00 at 75% progress so Ch6-8 don't shock the policy mid-training."""
    warm = max(20, int(total_upd * 0.15))
    full_at = max(warm + 20, int(total_upd * 0.75))
    if upd <= warm:
        return start_diff
    if upd >= full_at:
        return 1.0
    alpha = (upd - warm) / (full_at - warm)
    return round(start_diff + (1.0 - start_diff) * alpha, 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aue", required=True)
    p.add_argument("--stages", required=True)
    p.add_argument("--ops", required=True)
    p.add_argument("--low-rarity-ops", default=None)
    p.add_argument("--arch", choices=["perceiver_dense", "perceiver_condmoe", "loop_condmoe"], default="perceiver_condmoe")
    p.add_argument("--scale", choices=["small", "large", "xl", "xl88"], default="large")
    p.add_argument("--out", default="./v5_out")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--envs-per-worker", type=int, default=4)
    p.add_argument("--step-frames", type=int, default=30)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--start-diff", type=float, default=0.72)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--target-kl", type=float, default=0.025)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    # Optional per-scale runtime override (e.g. boosting XL workers/envs/compile cleanly between queued runs)
    override_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", f"{args.scale}_overrides.json")
    if os.path.exists(override_path):
        ov = json.load(open(override_path))
        for k, v in ov.items():
            if hasattr(args, k):
                setattr(args, k, v)
        print(f"V5 OVERRIDE ({args.scale}): {ov}", flush=True)

    if args.lr is None:
        args.lr = {"small": 2e-4, "large": 1.5e-4, "xl": 1.2e-4, "xl88": 1.0e-4}[args.scale]

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    all_stage_ids = list(json.load(open(args.stages)).keys())
    unseen_v4 = [s for s in UNSEEN_V4_8 if s in all_stage_ids]
    unseen_new = [s for s in UNSEEN_NEW_8 if s in all_stage_ids]
    unseen_all = unseen_v4 + unseen_new
    train_stages = [s for s in all_stage_ids if s not in set(unseen_all)]
    probe_seen = [s for s in SEEN_PROBE_16 if s in train_stages]

    worker_js = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_worker_v5.mjs")
    env = AueVecEnvV5(
        worker_js=worker_js, aue_dir=args.aue, stages_file=args.stages, ops_file=args.ops,
        stage_list=train_stages, op_split="train", n_workers=args.workers, envs_per_worker=args.envs_per_worker,
        step_frames=args.step_frames, domain_rand=0.08, random_squad=True, seed=args.seed,
    )
    # All eval envs stay fixed at difficulty_scale = 1.00 (100% official stats!)
    eval_seen_env = AueVecEnvV5(
        worker_js=worker_js, aue_dir=args.aue, stages_file=args.stages, ops_file=args.ops,
        stage_list=probe_seen, op_split="train", n_workers=1, envs_per_worker=1,
        step_frames=args.step_frames, domain_rand=0.0, random_squad=False, seed=args.seed + 77777,
    )
    eval_unseen_seenops = AueVecEnvV5(
        worker_js=worker_js, aue_dir=args.aue, stages_file=args.stages, ops_file=args.ops,
        stage_list=unseen_all, op_split="train", n_workers=1, envs_per_worker=1,
        step_frames=args.step_frames, domain_rand=0.0, random_squad=False, seed=args.seed + 88888,
    )
    eval_double_unseen = AueVecEnvV5(
        worker_js=worker_js, aue_dir=args.aue, stages_file=args.stages, ops_file=args.ops,
        stage_list=unseen_all, op_split="unseen", n_workers=1, envs_per_worker=1,
        step_frames=args.step_frames, domain_rand=0.0, random_squad=False, seed=args.seed + 99999,
    )
    eval_low_rarity = None
    if args.low_rarity_ops and os.path.exists(args.low_rarity_ops):
        eval_low_rarity = AueVecEnvV5(
            worker_js=worker_js, aue_dir=args.aue, stages_file=args.stages, ops_file=args.low_rarity_ops,
            stage_list=unseen_v4, op_split="all", n_workers=1, envs_per_worker=1,
            step_frames=args.step_frames, domain_rand=0.0, random_squad=False, seed=args.seed + 111111,
        )

    policy = ScalingGridSquadPolicy(
        H=env.H, W=env.W, n_slots=env.N_SLOTS, dir_dims=env.DIR_DIMS, arch=args.arch, scale=args.scale
    ).to(device)
    n_params = sum(x.numel() for x in policy.parameters())
    tag = f"v5_{args.arch}_{args.scale}"

    router_params, main_params = [], []
    for pname, param in policy.named_parameters():
        (router_params if "router" in pname else main_params).append(param)
    optimizer = torch.optim.AdamW([
        {"params": main_params, "lr": args.lr},
        {"params": router_params, "lr": args.lr * 0.5},
    ], eps=1e-5, weight_decay=1e-4)

    N, T, clip_coef = env.num_envs, args.rollout_steps, 0.2
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    if args.compile and use_amp:
        try:
            import torch._dynamo as _dynamo
            _dynamo.config.suppress_errors = True
            policy.compile_encoder()
            # Warmup dummy compile right now so any Inductor/Triton issue falls back cleanly before training starts!
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _dg = torch.zeros((4, 26, env.H, env.W), device=device, dtype=amp_dtype)
                _dg[:, 0] = 1.0
                _ds = torch.zeros((4, env.N_SLOTS, 24), device=device, dtype=amp_dtype)
                _dgl = torch.zeros((4, 12), device=device, dtype=amp_dtype)
                _o1, _o2, _o3 = policy._compiled_static_encode(_dg, _ds, _dgl)
                (_o1.sum() + _o2.sum() + _o3.sum()).backward()
                policy.zero_grad(set_to_none=True)
            print("V5 COMPILE: torch.compile(dynamic=True) verified & warmed up on encoder!", flush=True)
        except Exception as e:
            policy._compiled_static_encode = None
            policy.zero_grad(set_to_none=True)
            print(f"V5 COMPILE WARNING (auto-fallback to eager): {e}", flush=True)

    stage_3s_ema = np.zeros(len(train_stages), dtype=np.float32)
    stage_kr_ema = np.full(len(train_stages), 0.3, dtype=np.float32)
    history = []
    best_unseen_score = -1e9
    start_upd = 1
    prior_elapsed = 0.0
    ckpt_path = os.path.join(args.out, "checkpoint.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        policy.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if use_amp and "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        start_upd = int(ck["upd"]) + 1
        stage_3s_ema = np.array(ck["stage_3s_ema"], dtype=np.float32)
        stage_kr_ema = np.array(ck.get("stage_kr_ema", np.full(len(train_stages), 0.3)), dtype=np.float32)
        history = ck.get("history", [])
        prior_elapsed = float(ck.get("elapsed_s", 0.0))
        print(f"V5 RESUME: {tag} from upd {start_upd} -> {args.updates}", flush=True)
    else:
        print(
            f"V5 RUN: {tag} | Params: {n_params/1e6:.2f}M | LR: {args.lr} | Device: {device} | "
            f"TrainStages: {len(train_stages)} | UnseenV4: {len(unseen_v4)} + New: {len(unseen_new)} | StartDiff: {args.start_diff}",
            flush=True,
        )

    diff_now = difficulty_schedule(start_upd, args.updates, args.start_diff)
    env.set_difficulty_scale(diff_now)
    obs = env.reset(domain_rand=True)
    ep_rets = np.zeros(N, dtype=np.float32)
    recent_wins, recent_3s, recent_kr, recent_rets = [], [], [], []
    t_start = time.time()

    for upd in range(start_upd, args.updates + 1):
        diff_now = difficulty_schedule(upd, args.updates, args.start_diff)
        env.set_difficulty_scale(diff_now)

        frac = min(1.0, (upd - 1) / max(1, args.updates))
        lr_scale = 0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * frac))
        optimizer.param_groups[0]["lr"] = args.lr * lr_scale
        optimizer.param_groups[1]["lr"] = args.lr * 0.5 * lr_scale
        ent_coef = 0.012 + (0.002 - 0.012) * frac

        buf_obs = {k: np.empty((T, N, *v.shape[1:]), dtype=np.float32) for k, v in obs.items()}
        buf_act = np.empty((T, N, 4), dtype=np.int64)
        buf_logp = np.empty((T, N), dtype=np.float32)
        buf_val = np.empty((T, N), dtype=np.float32)
        buf_rew = np.empty((T, N), dtype=np.float32)
        buf_done = np.empty((T, N), dtype=np.float32)
        buf_op_died = np.empty((T, N), dtype=np.float32)
        buf_leaked = np.empty((T, N), dtype=np.float32)

        t_r0 = time.time()
        policy.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            for t in range(T):
                for k, v in obs.items():
                    buf_obs[k][t] = v
                act, logp, _, val, _, _, _ = policy.act_and_eval(obs_to_torch(obs, device))
                act_np = act.cpu().numpy()
                buf_act[t] = act_np
                buf_logp[t] = logp.float().cpu().numpy()
                buf_val[t] = val.float().cpu().numpy()

                obs, rew, dones, infos = env.step(act_np, auto_reset=True, domain_rand=True)
                buf_rew[t] = rew
                buf_done[t] = dones.astype(np.float32)
                buf_op_died[t] = (infos["op_died"] > 0.5).astype(np.float32)
                buf_leaked[t] = (infos["leaked"] > 0.5).astype(np.float32)

                ep_rets += rew
                for i in range(N):
                    if dones[i]:
                        si = int(infos["stage_idx"][i])
                        ts = float(infos["three_star"][i])
                        kr_i = float(infos["kills_ratio"][i])
                        if 0 <= si < len(stage_3s_ema):
                            stage_3s_ema[si] = 0.85 * stage_3s_ema[si] + 0.15 * ts
                            stage_kr_ema[si] = 0.85 * stage_kr_ema[si] + 0.15 * kr_i
                        recent_wins.append(float(infos["win"][i]))
                        recent_3s.append(ts)
                        recent_kr.append(kr_i)
                        recent_rets.append(float(ep_rets[i]))
                        ep_rets[i] = 0.0
            next_val = policy.act_and_eval(obs_to_torch(obs, device))[3].float().cpu().numpy()
        t_roll = time.time() - t_r0

        if upd >= 3:
            # True ZPD-PLR: focus on near-misses (high kill ratio, <100% 3*) and down-weight hopeless walls (kr < 0.25)
            # so impossible Ch7-8 maps at diff=1.00 cannot flood the batch and trigger retreat-churn forgetting!
            solvable = np.clip((stage_kr_ema - 0.25) / 0.55, 0.0, 1.0)
            plr_w = 0.20 + np.clip(1.0 - stage_3s_ema, 0.0, 1.0) * (0.15 + 0.85 * solvable)
            env.set_stage_weights(plr_w.tolist())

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
                risk_tgt[t, i, 0] = vd
                risk_tgt[t, i, 1] = vl

        returns = adv + buf_val
        B_tot = T * N
        # Keep float buffers in amp_dtype (bf16 on L4) to halve VRAM and PPO HBM bandwidth!
        obs_buf_dtype = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32
        flat_obs_t = {k: torch.from_numpy(v.reshape(B_tot, *v.shape[2:])).to(device=device, dtype=obs_buf_dtype) for k, v in buf_obs.items()}
        flat_act = torch.from_numpy(buf_act.reshape(B_tot, 4)).to(device)
        flat_logp = torch.from_numpy(buf_logp.reshape(B_tot)).to(device)
        flat_adv = torch.from_numpy(adv.reshape(B_tot)).to(device)
        flat_ret = torch.from_numpy(returns.reshape(B_tot)).to(device)
        flat_val = torch.from_numpy(buf_val.reshape(B_tot)).to(device)
        flat_risk = torch.from_numpy(risk_tgt.reshape(B_tot, 2)).to(device)

        t_o0 = time.time()
        policy.train()
        ent_vals, vl_vals, kl_vals = [], [], []
        idx_all = np.arange(B_tot)
        stop_early = False
        for _ in range(args.epochs):
            if stop_early: break
            np.random.shuffle(idx_all)
            for start in range(0, B_tot, args.minibatch):
                mb = idx_all[start : start + args.minibatch]
                mb_obs = {k: v[mb] for k, v in flat_obs_t.items()}
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    _, new_logp, ent, new_val, risk_logits, inter_vals, _ = policy.act_and_eval(mb_obs, actions=flat_act[mb])
                    mb_adv = flat_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    log_ratio = new_logp - flat_logp[mb]
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
                    v_clipped = flat_val[mb] + torch.clamp(new_val - flat_val[mb], -clip_coef, clip_coef)
                    v_loss = 0.5 * torch.max((new_val - flat_ret[mb]) ** 2, (v_clipped - flat_ret[mb]) ** 2).mean()
                    deep_v = sum(0.5 * F.mse_loss(iv, flat_ret[mb]) for iv in inter_vals) / len(inter_vals) if inter_vals else 0.0
                    ent_loss = ent.mean()
                    risk_loss = F.binary_cross_entropy_with_logits(risk_logits, flat_risk[mb])
                    loss = pg_loss + 0.5 * v_loss + 0.15 * deep_v - ent_coef * ent_loss + 0.3 * risk_loss

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                scaler.step(optimizer)
                scaler.update()

                ent_vals.append(ent_loss.item()); vl_vals.append(v_loss.item()); kl_vals.append(approx_kl)
                if args.target_kl > 0 and approx_kl > args.target_kl * 1.5:
                    stop_early = True; break
        t_opt = time.time() - t_o0

        y_var = float(np.var(returns))
        exp_var = float(1.0 - np.var(returns - buf_val) / (y_var + 1e-8)) if y_var > 1e-8 else 0.0

        if upd % 10 == 0 or upd == start_upd:
            rw = float(np.mean(recent_wins[-64:])) if recent_wins else 0.0
            r3 = float(np.mean(recent_3s[-64:])) if recent_3s else 0.0
            rk = float(np.mean(recent_kr[-64:])) if recent_kr else 0.0
            rr = float(np.mean(recent_rets[-64:])) if recent_rets else 0.0
            sps = B_tot / max(1e-3, t_roll + t_opt)
            a5 = buf_act[:, :, 0].reshape(-1)
            print(
                f"[{tag}] upd {upd:3d}/{args.updates} diff={diff_now:.2f} | sps={sps:4.0f} (sim={t_roll:.1f}s opt={t_opt:.1f}s) | "
                f"win={rw*100:5.1f}% 3*={r3*100:5.1f}% kill={rk*100:5.1f}% ret={rr:+6.2f} | "
                f"act(D/S/R)={(a5==1).mean()*100:.1f}/{(a5==2).mean()*100:.1f}/{(a5==4).mean()*100:.1f}% | "
                f"vloss={np.mean(vl_vals):.3f} ev={exp_var:+.2f} kl={np.mean(kl_vals):.4f}",
                flush=True,
            )

        if upd % args.eval_every == 0 or upd == args.updates:
            is_final = (upd == args.updates)
            rec_set = {"main_03-08", "wk_fly_5", "wk_melee_6", "main_07-04"}
            e_seen, _ = eval_suite(eval_seen_env, policy, device, probe_seen)
            e_umap_v4, u4_reps = eval_suite(eval_unseen_seenops, policy, device, unseen_v4, record_stages=rec_set)
            e_umap_new, un_reps = eval_suite(eval_unseen_seenops, policy, device, unseen_new, record_stages=rec_set)
            e_2x0_v4, d_reps = eval_suite(eval_double_unseen, policy, device, unseen_v4, record_stages=rec_set)
            e_2x0_new, _ = eval_suite(eval_double_unseen, policy, device, unseen_new)
            e_low, lr_reps = (eval_suite(eval_low_rarity, policy, device, unseen_v4, record_stages=rec_set) if eval_low_rarity else (None, {}))

            unseen_score = (
                0.5 * (e_umap_v4["avg_return"] + e_umap_new["avg_return"])
                + 4.0 * (e_umap_v4["win_rate"] + e_umap_new["win_rate"])
                + 4.0 * (e_umap_v4["three_star_rate"] + e_umap_new["three_star_rate"])
            )
            is_best = unseen_score > best_unseen_score
            if is_best:
                best_unseen_score = unseen_score
                torch.save(policy.state_dict(), os.path.join(args.out, "best_policy.pt"))
                for sid, rep in {**u4_reps, **un_reps}.items():
                    json.dump(rep, open(os.path.join(args.out, f"replay_best_umap_{sid}.json"), "w"))
                for sid, rep in d_reps.items():
                    json.dump(rep, open(os.path.join(args.out, f"replay_best_2x0_{sid}.json"), "w"))
                for sid, rep in lr_reps.items():
                    json.dump(rep, open(os.path.join(args.out, f"replay_best_low_{sid}.json"), "w"))

            elapsed_total = round(prior_elapsed + (time.time() - t_start), 1)
            row = {
                "arch": args.arch, "scale": args.scale, "params_m": round(n_params / 1e6, 2),
                "update": upd, "diff_scale": diff_now, "steps": upd * B_tot, "elapsed_s": elapsed_total,
                "vloss": round(float(np.mean(vl_vals)), 4), "explained_var": round(exp_var, 3),
                "eval_seen_probe16": e_seen,
                "eval_unseen_v4_8": e_umap_v4,
                "eval_unseen_new_8": e_umap_new,
                "eval_double_unseen_v4_8": e_2x0_v4,
                "eval_double_unseen_new_8": e_2x0_new,
                "eval_low_rarity_v4_8": e_low,
            }
            history.append(row)
            with open(os.path.join(args.out, "metrics.json"), "w") as f:
                json.dump(history, f, indent=2)
            torch.save({
                "model": policy.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "upd": upd, "stage_3s_ema": stage_3s_ema.tolist(), "stage_kr_ema": stage_kr_ema.tolist(),
                "history": history, "elapsed_s": elapsed_total,
            }, ckpt_path)
            if is_final:
                torch.save(policy.state_dict(), os.path.join(args.out, "final_policy.pt"))
                for sid, rep in {**u4_reps, **un_reps}.items():
                    json.dump(rep, open(os.path.join(args.out, f"replay_umap_{sid}.json"), "w"))
                for sid, rep in d_reps.items():
                    json.dump(rep, open(os.path.join(args.out, f"replay_2x0_{sid}.json"), "w"))
                for sid, rep in lr_reps.items():
                    json.dump(rep, open(os.path.join(args.out, f"replay_low_{sid}.json"), "w"))

            lr_str = f" | LOW3-4*(8): win={e_low['win_rate']*100:.0f}% 3*={e_low['three_star_rate']*100:.0f}% kill={e_low['avg_kills_ratio']*100:.1f}%" if e_low else ""
            print(
                f"  >>> [EVAL {tag} upd {upd} @100%stats] SEEN16: win={e_seen['win_rate']*100:.0f}% 3*={e_seen['three_star_rate']*100:.0f}% ret={e_seen['avg_return']:+.2f} | "
                f"U-V4(8): win={e_umap_v4['win_rate']*100:.0f}% 3*={e_umap_v4['three_star_rate']*100:.0f}% ret={e_umap_v4['avg_return']:+.2f} | "
                f"U-NEW(8): win={e_umap_new['win_rate']*100:.0f}% ret={e_umap_new['avg_return']:+.2f} | "
                f"2x0-V4(8): win={e_2x0_v4['win_rate']*100:.0f}% kill={e_2x0_v4['avg_kills_ratio']*100:.1f}%{lr_str}",
                flush=True,
            )

    env.close(); eval_seen_env.close(); eval_unseen_seenops.close(); eval_double_unseen.close()
    if eval_low_rarity: eval_low_rarity.close()
    print(f"[{tag}] Done in {prior_elapsed + (time.time() - t_start):.1f}s!", flush=True)


if __name__ == "__main__":
    main()
