"""V4.1 Scaling Law Trainer:
30 Tactical Train Stages + 8 Unseen Stages x 32 Balanced Ops (24 Train + 8 Unseen)
+ Axis 4 Pure 3*-4* E1 Lv55 Low-Rarity Exam
+ PLR Curriculum + Loss/KL Telemetry + Full Optimizer Resume Checkpointing.
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vec_env_v4 import AueVecEnvV4
from model_v4 import ScalingGridSquadPolicy


DROP_BABY_STAGES = {"main_00-01", "main_00-04", "main_00-07", "main_01-03"}

UNSEEN_STAGES = [
    "main_03-08", "main_04-04", "main_05-06", "main_06-05",
    "wk_melee_6", "wk_toxic_5", "wk_armor_5", "wk_fly_5",
]

# Fast 10-stage stratified seen probe for intermediate evals (full 30 stages run at final eval!)
SEEN_PROBE_10 = [
    "main_00-11", "main_01-12", "main_02-10", "main_03-04", "main_04-06",
    "main_04-10", "main_05-10", "main_06-10", "wk_kc_6", "wk_fly_4",
]


def obs_to_torch(obs: dict, device: torch.device) -> dict:
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in obs.items()}


def eval_suite(
    eval_env: AueVecEnvV4,
    policy: ScalingGridSquadPolicy,
    device: torch.device,
    stage_ids: list[str],
    n_loops: int | None = None,
    record_stages: set[str] | None = None,
):
    policy.eval()
    per_stage = {}
    replays = {}
    t0 = time.time()
    steps = 0
    with torch.no_grad():
        for sid in stage_ids:
            rec = bool(record_stages and sid in record_stages)
            obs = eval_env.reset(domain_rand=False, stage_id=sid, record_replay=rec)
            ep_ret, done, last_info = 0.0, False, None
            while not done:
                act, _, _, _, _, _, _ = policy.act_and_eval(obs_to_torch(obs, device), deterministic=True, n_loops=n_loops)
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aue", required=True)
    p.add_argument("--stages", required=True)
    p.add_argument("--ops", required=True)
    p.add_argument("--low-rarity-ops", default=None, help="Optional 3*-4* E1 Lv55 exam ops JSON")
    p.add_argument("--arch", choices=["perceiver_dense", "perceiver_condmoe", "loop_condmoe"], required=True)
    p.add_argument("--scale", choices=["small", "large"], required=True)
    p.add_argument("--out", default="./v4_out")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--envs-per-worker", type=int, default=4)
    p.add_argument("--step-frames", type=int, default=30)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--updates", type=int, default=160)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--target-kl", type=float, default=0.025)
    p.add_argument("--eval-every", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Resume from out/checkpoint.pt if present")
    args = p.parse_args()

    if args.lr is None:
        args.lr = 2e-4 if args.scale == "small" else 1.5e-4

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_stage_ids = list(json.load(open(args.stages)).keys())
    train_stages = [s for s in all_stage_ids if s not in UNSEEN_STAGES and s not in DROP_BABY_STAGES]
    probe_seen = [s for s in SEEN_PROBE_10 if s in train_stages]

    worker_js = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_worker_v4.mjs")
    env = AueVecEnvV4(
        worker_js=worker_js, aue_dir=args.aue, stages_file=args.stages, ops_file=args.ops,
        stage_list=train_stages, op_split="train", n_workers=args.workers, envs_per_worker=args.envs_per_worker,
        step_frames=args.step_frames, domain_rand=0.08, random_squad=True, seed=args.seed,
    )
    eval_seen_env = AueVecEnvV4(
        worker_js=worker_js, aue_dir=args.aue, stages_file=args.stages, ops_file=args.ops,
        stage_list=train_stages, op_split="train", n_workers=1, envs_per_worker=1,
        step_frames=args.step_frames, domain_rand=0.0, random_squad=False, seed=args.seed + 77777,
    )
    eval_unseen_seenops = AueVecEnvV4(
        worker_js=worker_js, aue_dir=args.aue, stages_file=args.stages, ops_file=args.ops,
        stage_list=UNSEEN_STAGES, op_split="train", n_workers=1, envs_per_worker=1,
        step_frames=args.step_frames, domain_rand=0.0, random_squad=False, seed=args.seed + 88888,
    )
    eval_double_unseen = AueVecEnvV4(
        worker_js=worker_js, aue_dir=args.aue, stages_file=args.stages, ops_file=args.ops,
        stage_list=UNSEEN_STAGES, op_split="unseen", n_workers=1, envs_per_worker=1,
        step_frames=args.step_frames, domain_rand=0.0, random_squad=False, seed=args.seed + 99999,
    )
    eval_low_rarity = None
    if args.low_rarity_ops and os.path.exists(args.low_rarity_ops):
        eval_low_rarity = AueVecEnvV4(
            worker_js=worker_js, aue_dir=args.aue, stages_file=args.stages, ops_file=args.low_rarity_ops,
            stage_list=UNSEEN_STAGES, op_split="all", n_workers=1, envs_per_worker=1,
            step_frames=args.step_frames, domain_rand=0.0, random_squad=False, seed=args.seed + 111111,
        )

    policy = ScalingGridSquadPolicy(
        H=env.H, W=env.W, n_slots=env.N_SLOTS, dir_dims=env.DIR_DIMS, arch=args.arch, scale=args.scale
    ).to(device)
    n_params = sum(x.numel() for x in policy.parameters())
    tag = f"{args.arch}_{args.scale}"

    router_params, main_params = [], []
    for pname, param in policy.named_parameters():
        if "router" in pname:
            router_params.append(param)
        else:
            main_params.append(param)
    optimizer = torch.optim.AdamW([
        {"params": main_params, "lr": args.lr},
        {"params": router_params, "lr": args.lr * 0.5},
    ], eps=1e-5, weight_decay=1e-4)
    N, T, clip_coef = env.num_envs, args.rollout_steps, 0.2
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    stage_3s_ema = np.zeros(len(train_stages), dtype=np.float32)
    stage_kr_ema = np.full(len(train_stages), 0.3, dtype=np.float32)
    history = []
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
        print(f"V4.3 RESUME: {tag} from upd {start_upd} -> {args.updates} (prior {prior_elapsed:.0f}s)", flush=True)
    else:
        print(
            f"V4.3 RUN: {tag} | Params: {n_params/1e6:.2f}M | LR: {args.lr} | Device: {device} | "
            f"TrainStages: {len(train_stages)} | Unseen: {len(UNSEEN_STAGES)} | LowRarityExam: {eval_low_rarity is not None}",
            flush=True,
        )

    obs = env.reset(domain_rand=True)
    ep_rets = np.zeros(N, dtype=np.float32)
    recent_wins, recent_3s, recent_kr, recent_rets = [], [], [], []
    t_start = time.time()

    if start_upd > 3:
        plr_w = 0.35 + np.clip(1.0 - stage_3s_ema, 0.0, 1.0) * (0.35 + np.clip(stage_kr_ema, 0.0, 1.0))
        env.set_stage_weights(plr_w.tolist())

    for upd in range(start_upd, args.updates + 1):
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

        roll_loops = int(np.random.choice([2, 3, 4])) if policy.is_loop else None
        t_r0 = time.time()
        policy.eval()
        with torch.no_grad():
            for t in range(T):
                for k, v in obs.items():
                    buf_obs[k][t] = v
                act, logp, _, val, _, _, _ = policy.act_and_eval(obs_to_torch(obs, device), n_loops=roll_loops)
                act_np = act.cpu().numpy()
                buf_act[t] = act_np
                buf_logp[t] = logp.cpu().numpy()
                buf_val[t] = val.cpu().numpy()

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
            next_val = policy.act_and_eval(obs_to_torch(obs, device), n_loops=roll_loops)[3].cpu().numpy()
        t_roll = time.time() - t_r0

        # ZPD-PLR: focus highest weight on learning frontier (high kills, not yet 3*), keep floor on both mastered & hard
        if upd >= 3:
            plr_w = 0.35 + np.clip(1.0 - stage_3s_ema, 0.0, 1.0) * (0.35 + np.clip(stage_kr_ema, 0.0, 1.0))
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
        flat_obs_t = {k: torch.from_numpy(v.reshape(B_tot, *v.shape[2:])).to(device) for k, v in buf_obs.items()}
        flat_act = torch.from_numpy(buf_act.reshape(B_tot, 4)).to(device)
        flat_logp = torch.from_numpy(buf_logp.reshape(B_tot)).to(device)
        flat_adv = torch.from_numpy(adv.reshape(B_tot)).to(device)
        flat_ret = torch.from_numpy(returns.reshape(B_tot)).to(device)
        flat_val = torch.from_numpy(buf_val.reshape(B_tot)).to(device)
        flat_risk = torch.from_numpy(risk_tgt.reshape(B_tot, 2)).to(device)

        t_o0 = time.time()
        policy.train()
        ent_vals, vl_vals, pg_vals, kl_vals = [], [], [], []
        idx_all = np.arange(B_tot)
        stop_early = False
        for _ in range(args.epochs):
            if stop_early: break
            np.random.shuffle(idx_all)
            for start in range(0, B_tot, args.minibatch):
                mb = idx_all[start : start + args.minibatch]
                mb_obs = {k: v[mb] for k, v in flat_obs_t.items()}
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    _, new_logp, ent, new_val, risk_logits, inter_vals, _ = policy.act_and_eval(
                        mb_obs, actions=flat_act[mb], n_loops=roll_loops
                    )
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

                ent_vals.append(ent_loss.item())
                vl_vals.append(v_loss.item())
                pg_vals.append(pg_loss.item())
                kl_vals.append(approx_kl)
                if args.target_kl > 0 and approx_kl > args.target_kl * 1.5:
                    stop_early = True
                    break
        t_opt = time.time() - t_o0

        # Explained variance for critic health telemetry
        y_var = float(np.var(returns))
        exp_var = float(1.0 - np.var(returns - buf_val) / (y_var + 1e-8)) if y_var > 1e-8 else 0.0

        if upd % 10 == 0 or upd == start_upd:
            rw = float(np.mean(recent_wins[-64:])) if recent_wins else 0.0
            r3 = float(np.mean(recent_3s[-64:])) if recent_3s else 0.0
            rk = float(np.mean(recent_kr[-64:])) if recent_kr else 0.0
            rr = float(np.mean(recent_rets[-64:])) if recent_rets else 0.0
            sps = B_tot / max(1e-3, t_roll + t_opt)
            a5_flat = buf_act[:, :, 0].reshape(-1)
            r_pct = float((a5_flat == 4).mean() * 100.0)
            s_pct = float((a5_flat == 2).mean() * 100.0)
            d_pct = float((a5_flat == 1).mean() * 100.0)
            print(
                f"[{tag}] upd {upd:3d}/{args.updates} | sps={sps:4.0f} (sim={t_roll:.1f}s opt={t_opt:.1f}s) | "
                f"win={rw*100:5.1f}% 3*={r3*100:5.1f}% kill={rk*100:5.1f}% ret={rr:+6.2f} | "
                f"act(D/S/R)={d_pct:.1f}/{s_pct:.1f}/{r_pct:.1f}% | "
                f"vloss={np.mean(vl_vals):.3f} ev={exp_var:+.2f} kl={np.mean(kl_vals):.4f} ent={np.mean(ent_vals):.3f}",
                flush=True,
            )

        if upd % args.eval_every == 0 or upd == args.updates:
            is_final = (upd == args.updates)
            seen_list = train_stages if is_final else probe_seen
            n_lp = 4 if policy.is_loop else None
            rec_set = {"main_03-08", "wk_fly_5", "wk_melee_6"} if is_final else None

            e_seen, _ = eval_suite(eval_seen_env, policy, device, seen_list, n_loops=n_lp)
            e_unseen_map, _ = eval_suite(eval_unseen_seenops, policy, device, UNSEEN_STAGES, n_loops=n_lp)
            e_double_unseen, d_reps = eval_suite(eval_double_unseen, policy, device, UNSEEN_STAGES, n_loops=n_lp, record_stages=rec_set)
            e_low, lr_reps = (eval_suite(eval_low_rarity, policy, device, UNSEEN_STAGES, n_loops=n_lp, record_stages=rec_set) if eval_low_rarity else (None, {}))

            elapsed_total = round(prior_elapsed + (time.time() - t_start), 1)
            row = {
                "arch": args.arch, "scale": args.scale, "params_m": round(n_params / 1e6, 2),
                "update": upd, "steps": upd * B_tot, "elapsed_s": elapsed_total,
                "train_sample_win": float(np.mean(recent_wins[-64:])) if recent_wins else 0.0,
                "train_sample_3star": float(np.mean(recent_3s[-64:])) if recent_3s else 0.0,
                "vloss": round(float(np.mean(vl_vals)), 4),
                "explained_var": round(exp_var, 3),
                "entropy": round(float(np.mean(ent_vals)), 4),
                "eval_seen": e_seen,
                "eval_unseen_maps": e_unseen_map,
                "eval_double_unseen": e_double_unseen,
            }
            if e_low is not None:
                row["eval_low_rarity"] = e_low

            if is_final and policy.is_loop:
                ttc = {}
                for k_t in [2, 4, 6]:
                    um, _ = eval_suite(eval_unseen_seenops, policy, device, UNSEEN_STAGES, n_loops=k_t)
                    du, _ = eval_suite(eval_double_unseen, policy, device, UNSEEN_STAGES, n_loops=k_t)
                    entry = {
                        "unseen_map_win": um["win_rate"], "unseen_map_3s": um["three_star_rate"], "unseen_map_kill": um["avg_kills_ratio"], "unseen_map_ret": um["avg_return"],
                        "double_unseen_win": du["win_rate"], "double_unseen_3s": du["three_star_rate"], "double_unseen_kill": du["avg_kills_ratio"], "double_unseen_ret": du["avg_return"],
                    }
                    lr_msg = ""
                    if eval_low_rarity is not None:
                        lr_e, _ = eval_suite(eval_low_rarity, policy, device, UNSEEN_STAGES, n_loops=k_t)
                        entry["low_rarity_win"] = lr_e["win_rate"]
                        entry["low_rarity_3s"] = lr_e["three_star_rate"]
                        entry["low_rarity_kill"] = lr_e["avg_kills_ratio"]
                        entry["low_rarity_ret"] = lr_e["avg_return"]
                        lr_msg = f" | LOW3-4*: win={lr_e['win_rate']*100:.0f}% 3*={lr_e['three_star_rate']*100:.0f}% ret={lr_e['avg_return']:+.2f}"
                    ttc[f"K={k_t}"] = entry
                    print(
                        f"  >>> [TTC {tag} K={k_t}] U-MAP: win={um['win_rate']*100:.0f}% 3*={um['three_star_rate']*100:.0f}% ret={um['avg_return']:+.2f} | "
                        f"2x0SHOT: win={du['win_rate']*100:.0f}% 3*={du['three_star_rate']*100:.0f}% ret={du['avg_return']:+.2f}{lr_msg}",
                        flush=True,
                    )
                row["test_time_scaling"] = ttc

            history.append(row)
            with open(os.path.join(args.out, "metrics.json"), "w") as f:
                json.dump(history, f, indent=2)
            # Save resumable checkpoint at every eval!
            torch.save({
                "model": policy.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "upd": upd,
                "stage_3s_ema": stage_3s_ema.tolist(),
                "stage_kr_ema": stage_kr_ema.tolist(),
                "history": history,
                "elapsed_s": elapsed_total,
            }, ckpt_path)

            if is_final:
                torch.save(policy.state_dict(), os.path.join(args.out, "final_policy.pt"))
                for sid, rep in d_reps.items():
                    with open(os.path.join(args.out, f"replay_double0shot_{sid}.json"), "w") as f:
                        json.dump(rep, f)
                for sid, rep in lr_reps.items():
                    with open(os.path.join(args.out, f"replay_lowrarity_{sid}.json"), "w") as f:
                        json.dump(rep, f)

            lr_str = ""
            if e_low is not None:
                lr_str = f" | LOW3-4*(8): win={e_low['win_rate']*100:.0f}% 3*={e_low['three_star_rate']*100:.0f}% kill={e_low['avg_kills_ratio']*100:.1f}% ret={e_low['avg_return']:+.2f}"
            print(
                f"  >>> [EVAL {tag} upd {upd}] SEEN({len(seen_list)}): win={e_seen['win_rate']*100:.0f}% 3*={e_seen['three_star_rate']*100:.0f}% kill={e_seen['avg_kills_ratio']*100:.1f}% ret={e_seen['avg_return']:+.2f} | "
                f"U-MAP(8): win={e_unseen_map['win_rate']*100:.0f}% 3*={e_unseen_map['three_star_rate']*100:.0f}% ret={e_unseen_map['avg_return']:+.2f} | "
                f"2x0SHOT(8): win={e_double_unseen['win_rate']*100:.0f}% 3*={e_double_unseen['three_star_rate']*100:.0f}% kill={e_double_unseen['avg_kills_ratio']*100:.1f}% ret={e_double_unseen['avg_return']:+.2f}{lr_str}",
                flush=True,
            )

    env.close(); eval_seen_env.close(); eval_unseen_seenops.close(); eval_double_unseen.close()
    if eval_low_rarity is not None:
        eval_low_rarity.close()
    print(f"[{tag}] Done in {prior_elapsed + (time.time() - t_start):.1f}s!", flush=True)


if __name__ == "__main__":
    main()
