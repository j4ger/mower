"""V6 AlphaStar-Style Arknights Generalist Trainer:
Stage 1: Multi-Worker Weighted Behavior Cloning + Value Pretraining on 268 @aue/sim 3*-verified human replays
Stage 2: Critic Warmup (5 updates, Actor frozen) to align V(s) with online 132-stage rollouts
Stage 3: Offline-to-Online Chunked BPTT PPO + Fading BC KL Anchor + Stratified 3* SIL Buffer + True ZPD-PLR
         on Parallel-Backbone RecurrentPerceiverCondMoE (XL88 ~91M / XXL130 ~116M, constant 4 FPS active compute!).
"""
import argparse
import copy
import json
import os
import struct
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rl_lab_v5"))
from vec_env_v5 import AueVecEnvV5  # noqa: E402
from model_v6 import RecurrentCondMoEPolicy  # noqa: E402
from sil_buffer import GoldenSILBuffer  # noqa: E402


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

# Action-class weights for Stage 1 BC (counteracts ~86% WAIT frame dominance!)
ACT5_BC_WEIGHTS = [0.25, 2.5, 1.5, 1.8, 3.0]


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        c = stream.read(n - got)
        if not c:
            raise EOFError("worker stdout closed")
        mv[got : got + len(c)] = c
        got += len(c)
    return bytes(buf)


def unpack_bc_episode(arr: np.ndarray, H: int = 10, W: int = 14, S: int = 8, dd: int = 6):
    """Unpack [L, STEP_FLOATS] from bc_replay_worker.mjs into obs dict + (act, ret, weight)."""
    T = arr.shape[0]
    tiles = H * W
    o = 0
    grid = arr[:, o : o + 26 * tiles].reshape(T, 26, H, W).copy(); o += 26 * tiles
    squad = arr[:, o : o + S * 24].reshape(T, S, 24).copy(); o += S * 24
    glob = arr[:, o : o + 12].copy(); o += 12
    dir_bias = arr[:, o : o + S * tiles * 4 * dd].reshape(T, S, tiles, 4, dd).copy(); o += S * tiles * 4 * dd
    mask_type = arr[:, o : o + 4].copy(); o += 4
    mask_slot = arr[:, o : o + 4 * S].reshape(T, 4, S).copy(); o += 4 * S
    mask_tile = arr[:, o : o + S * tiles].reshape(T, S, tiles).copy(); o += S * tiles
    act = arr[:, o : o + 4].astype(np.int64).copy()
    ret = arr[:, o + 4].astype(np.float32).copy()
    weight = float(arr[0, o + 5]) if T > 0 else 1.0
    obs = {
        "grid": grid, "squad": squad, "global": glob, "dir_bias": dir_bias,
        "mask_type": mask_type, "mask_slot": mask_slot, "mask_tile": mask_tile,
    }
    return obs, act, ret, weight


class ParallelBCStreamer:
    """Spawns K bc_replay_worker.mjs processes to stream augmented 3* human episodes at ~1,500+ frames/s."""
    def __init__(self, worker_js: str, aue_dir: str, stages_file: str, verified_file: str, n_workers: int = 8, seed: int = 100):
        self.procs = []
        self.step_floats = None
        for i in range(n_workers):
            p = subprocess.Popen(
                ["node", worker_js, "--aue", aue_dir, "--stages", stages_file, "--verified", verified_file, "--seed", str(seed + i * 9973)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
            )
            self.procs.append(p)
        for p in self.procs:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("bc_replay_worker failed: " + p.stderr.read().decode(errors="replace"))
            info = json.loads(line.decode())
            self.step_floats = info["step_floats"]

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
                    arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, self.step_floats)
                    out.append(unpack_bc_episode(arr))
            idx += batch
        return out

    def close(self):
        for p in self.procs:
            try:
                p.stdin.write(b'{"cmd":"close"}\n'); p.stdin.flush(); p.wait(timeout=2)
            except Exception:
                p.kill()
        self.procs.clear()


def obs_to_torch(obs: dict, device: torch.device, dtype: torch.dtype | None = None) -> dict:
    return {k: torch.from_numpy(v).to(device=device, dtype=dtype or torch.float32, non_blocking=True) for k, v in obs.items()}


def eval_suite_v6(eval_env: AueVecEnvV5, policy: RecurrentCondMoEPolicy, device: torch.device, amp_dtype: torch.dtype, stage_ids: list[str], record_stages: set[str] | None = None):
    policy.eval()
    per_stage, replays = {}, {}
    t0, steps = time.time(), 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        for sid in stage_ids:
            rec = bool(record_stages and sid in record_stages)
            obs = eval_env.reset(domain_rand=False, stage_id=sid, record_replay=rec)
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


def difficulty_schedule(upd: int, total_upd: int, start_diff: float = 0.80) -> float:
    """With BC pretraining, we start higher (0.80) and smoothly reach 1.00 by 65% of RL updates!"""
    warm = max(15, int(total_upd * 0.12))
    full_at = max(warm + 20, int(total_upd * 0.65))
    if upd <= warm:
        return start_diff
    if upd >= full_at:
        return 1.0
    return round(start_diff + (1.0 - start_diff) * (upd - warm) / (full_at - warm), 3)


def run_stage1_bc(
    policy: RecurrentCondMoEPolicy,
    streamer: ParallelBCStreamer,
    sil_buf: GoldenSILBuffer,
    device: torch.device,
    amp_dtype: torch.dtype,
    bc_rounds: int,
    eps_per_round: int,
    bc_lr: float,
    chunk_len: int,
    mb_chunks: int,
    out_dir: str,
):
    """Stage 1: Weighted Factorized Behavior Cloning + MC Value Pretraining on verified 3* human replays."""
    print(f"\n=== STAGE 1: WEIGHTED BC PRETRAINING ({bc_rounds} rounds x {eps_per_round} augmented 3* human eps) ===", flush=True)
    use_amp = device.type == "cuda"
    obs_dtype = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    opt = torch.optim.AdamW(policy.parameters(), lr=bc_lr, weight_decay=1e-4, eps=1e-5)
    act5_w_t = torch.tensor(ACT5_BC_WEIGHTS, device=device, dtype=torch.float32)

    policy.train()
    for rnd in range(1, bc_rounds + 1):
        t0 = time.time()
        episodes = streamer.sample_episodes(eps_per_round, augment=True)
        # Slice into continuous chunk_len chunks (preserving GRU order!) + seed GoldenSILBuffer on last round
        chunks = []
        for ei, (obs, act, ret, w_rep) in enumerate(episodes):
            L = len(ret)
            done = np.zeros(L, dtype=np.float32)
            done[-1] = 1.0
            if rnd == bc_rounds and ei < 60:
                sil_buf.add_episode_chunks(
                    stage_idx=1000 + ei, obs_dict=obs, act_arr=act, done_arr=done, ret_arr=ret,
                    h_mem_arr=np.zeros((L, policy.n_latents, policy.d_model), dtype=np.float32),
                )
            for s in range(0, L - chunk_len + 1, chunk_len):
                e = s + chunk_len
                chunks.append((
                    {k: torch.from_numpy(v[s:e]).to(obs_dtype) for k, v in obs.items()},
                    torch.from_numpy(act[s:e]),
                    torch.from_numpy(done[s:e]),
                    torch.from_numpy(ret[s:e]),
                    w_rep,
                ))
        t_gen = time.time() - t0
        if not chunks:
            continue

        # Cosine LR across BC rounds
        frac = (rnd - 1) / max(1, bc_rounds)
        for pg in opt.param_groups:
            pg["lr"] = bc_lr * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * frac)))

        t1 = time.time()
        perm = np.random.permutation(len(chunks))
        bc_losses, v_losses, act_accs, dep_accs = [], [], [], []
        for start in range(0, len(chunks), mb_chunks):
            sel = perm[start : start + mb_chunks]
            if len(sel) < 2:
                continue
            Bc = len(sel)
            obs_keys = list(chunks[0][0].keys())
            obs_seq = {k: torch.stack([chunks[i][0][k] for i in sel], dim=1).to(device, non_blocking=True) for k in obs_keys}
            act_seq = torch.stack([chunks[i][1] for i in sel], dim=1).to(device, non_blocking=True)
            done_seq = torch.stack([chunks[i][2] for i in sel], dim=1).to(device, non_blocking=True)
            ret_seq = torch.stack([chunks[i][3] for i in sel], dim=1).to(device, non_blocking=True)
            w_rep_t = torch.tensor([chunks[i][4] for i in sel], device=device, dtype=torch.float32).view(1, Bc)
            h_init = policy.init_memory(Bc, device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _, ent_seq, val_seq, _, lb_loss, parts = policy.eval_chunk(obs_seq, act_seq, done_seq, h_init)
                lp_a5, lp_sl, lp_ti, lp_di, a5_logits = parts
                a5 = act_seq[:, :, 0]
                is_act = (a5 > 0).float()
                is_dep = (a5 == 1).float()

                # Exact NLL on valid legal actions (never apply label_smoothing over -1e9 masked logits!) + mild entropy reg!
                nll_a5 = torch.clamp(-lp_a5, max=15.0)
                nll_sl = torch.clamp(-lp_sl, max=15.0)
                nll_ti = torch.clamp(-(lp_ti + lp_di), max=20.0)
                cls_w = act5_w_t[a5] * w_rep_t
                loss_a5 = (nll_a5 * cls_w).sum() / cls_w.sum().clamp(min=1e-4)
                loss_sl = (nll_sl * is_act * w_rep_t).sum() / (is_act * w_rep_t).sum().clamp(min=1.0)
                loss_ti = (nll_ti * is_dep * w_rep_t).sum() / (is_dep * w_rep_t).sum().clamp(min=1.0)
                loss_v = F.mse_loss(val_seq, ret_seq)
                loss = loss_a5 + 0.8 * loss_sl + 1.0 * loss_ti + 0.15 * loss_v - 0.015 * ent_seq.mean() + 0.01 * lb_loss

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            bc_losses.append(float((loss_a5 + loss_sl + loss_ti).item()))
            v_losses.append(float(loss_v.item()))
            with torch.no_grad():
                pred_a5 = a5_logits.argmax(dim=-1)
                act_accs.append(float((pred_a5 == a5).float().mean().item()))
                if is_dep.sum().item() > 0:
                    dep_accs.append(float(((pred_a5 == 1) & (a5 == 1)).float().sum().item() / is_dep.sum().item()))

        print(
            f"  [BC rnd {rnd:2d}/{bc_rounds}] chunks={len(chunks):4d} (gen={t_gen:.1f}s opt={time.time()-t1:.1f}s) | "
            f"bc_loss={np.mean(bc_losses):.3f} vloss={np.mean(v_losses):.3f} | "
            f"acc_all={np.mean(act_accs)*100:5.1f}% deploy_rec={np.mean(dep_accs)*100 if dep_accs else 0:5.1f}%",
            flush=True,
        )
    torch.save(policy.state_dict(), os.path.join(out_dir, "bc_pretrained.pt"))
    print(f"=== STAGE 1 COMPLETE | SIL pre-seeded: {sil_buf.stats()} ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aue", required=True)
    p.add_argument("--stages", required=True)
    p.add_argument("--ops", required=True)
    p.add_argument("--low-rarity-ops", default=None)
    p.add_argument("--verified-copilots", default=None, help="Path to verified_132.json for Stage 1 BC + SIL seeding")
    p.add_argument("--scale", choices=["xl", "xl88", "xxl130"], default="xl88")
    p.add_argument("--no-memory", action="store_true")
    p.add_argument("--out", default="./v6_out")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--envs-per-worker", type=int, default=6)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--chunk-len", type=int, default=16)
    p.add_argument("--mb-chunks", type=int, default=16, help="Chunks per minibatch (16 x 16 = 256 transitions)")
    p.add_argument("--bc-rounds", type=int, default=10)
    p.add_argument("--bc-eps-per-round", type=int, default=64)
    p.add_argument("--bc-workers", type=int, default=8)
    p.add_argument("--bc-lr", type=float, default=2.5e-4)
    p.add_argument("--critic-warmup", type=int, default=5)
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--start-diff", type=float, default=0.80)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--kl-bc-start", type=float, default=0.05)
    p.add_argument("--kl-bc-end", type=float, default=0.005)
    p.add_argument("--sil-steps", type=int, default=4, help="SIL gradient steps per PPO epoch")
    p.add_argument("--eval-every", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-bc-eval", action="store_true")
    args = p.parse_args()

    if args.lr is None:
        args.lr = {"xl": 1.0e-4, "xl88": 8.5e-5, "xxl130": 7.5e-5}[args.scale]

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

    here = os.path.dirname(os.path.abspath(__file__))
    worker_js = os.path.join(here, "sim_worker_v6.mjs")
    bc_worker_js = os.path.join(here, "bc_replay_worker.mjs")

    policy = RecurrentCondMoEPolicy(10, 14, 8, 6, scale=args.scale, use_memory=(not args.no_memory)).to(device)
    n_params = sum(x.numel() for x in policy.parameters())
    tag = f"v6_{args.scale}_{'mem' if not args.no_memory else 'nomem'}"
    print(f"V6 INIT: {tag} | Params: {n_params/1e6:.2f}M | LR: {args.lr} | Device: {device} | AMP: {amp_dtype}", flush=True)

    if args.compile and use_amp:
        try:
            import torch._dynamo as _dynamo
            _dynamo.config.suppress_errors = True
            policy.compile_backbone()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _dg = torch.zeros((4, 26, 10, 14), device=device, dtype=amp_dtype); _dg[:, 0] = 1.0
                _ds = torch.zeros((4, 8, 24), device=device, dtype=amp_dtype)
                _dgl = torch.zeros((4, 12), device=device, dtype=amp_dtype)
                _a, _b, _c, _d = policy._compiled_backbone(_dg, _ds, _dgl)
                (_a.sum() + _b.sum() + _c.sum() + _d.sum()).backward()
                policy.zero_grad(set_to_none=True)
            print("V6 COMPILE: torch.compile(dynamic=True) verified & warmed up on parallel backbone!", flush=True)
        except Exception as e:
            policy._compiled_backbone = None
            policy.zero_grad(set_to_none=True)
            print(f"V6 COMPILE WARNING (fallback to eager): {e}", flush=True)

    sil_buf = GoldenSILBuffer(max_chunks_per_stage=10, max_total_chunks=1000, chunk_len=args.chunk_len)
    bc_ckpt = os.path.join(args.out, "bc_pretrained.pt")
    rl_ckpt = os.path.join(args.out, "checkpoint.pt")
    bc_anchor = None

    # --- STAGE 1: WEIGHTED BC PRETRAINING ---
    if args.verified_copilots and os.path.exists(args.verified_copilots) and args.bc_rounds > 0:
        if os.path.exists(bc_ckpt) and (args.resume or os.path.exists(rl_ckpt)):
            policy.load_state_dict(torch.load(bc_ckpt, map_location=device, weights_only=True))
            print(f"V6 STAGE 1: loaded cached BC checkpoint {bc_ckpt}", flush=True)
        else:
            streamer = ParallelBCStreamer(bc_worker_js, args.aue, args.stages, args.verified_copilots, n_workers=args.bc_workers, seed=args.seed + 555)
            run_stage1_bc(policy, streamer, sil_buf, device, amp_dtype, args.bc_rounds, args.bc_eps_per_round, args.bc_lr, args.chunk_len, args.mb_chunks, args.out)
            streamer.close()
        # Keep frozen BC anchor on device (autocast handles bf16 compute cleanly while keeping GRUCell in fp32)
        bc_anchor = copy.deepcopy(policy).eval()
        bc_anchor._compiled_backbone = None
        for p_anc in bc_anchor.parameters():
            p_anc.requires_grad_(False)

    # Spawn online RL & Eval envs AFTER Stage 1 BC so BC workers & RL workers don't fight for CPU/RAM!
    env = AueVecEnvV5(
        worker_js=worker_js, aue_dir=args.aue, stages_file=args.stages, ops_file=args.ops,
        stage_list=train_stages, op_split="train", n_workers=args.workers, envs_per_worker=args.envs_per_worker,
        step_frames=30, domain_rand=0.08, random_squad=True, seed=args.seed,
    )
    eval_seen_env = AueVecEnvV5(worker_js, args.aue, args.stages, args.ops, probe_seen, "train", 1, 1, 30, 0.0, False, args.seed + 77777)
    eval_unseen_seenops = AueVecEnvV5(worker_js, args.aue, args.stages, args.ops, unseen_all, "train", 1, 1, 30, 0.0, False, args.seed + 88888)
    eval_double_unseen = AueVecEnvV5(worker_js, args.aue, args.stages, args.ops, unseen_all, "unseen", 1, 1, 30, 0.0, False, args.seed + 99999)
    eval_low_rarity = (
        AueVecEnvV5(worker_js, args.aue, args.stages, args.low_rarity_ops, unseen_v4, "all", 1, 1, 30, 0.0, False, args.seed + 111111)
        if args.low_rarity_ops and os.path.exists(args.low_rarity_ops) else None
    )

    # Separate param groups: critic/risk heads vs main actor vs router (0.5x LR)
    critic_params, router_params, actor_params = [], [], []
    for pname, param in policy.named_parameters():
        if pname.startswith("value_head") or pname.startswith("risk_head"):
            critic_params.append(param)
        elif "router" in pname:
            router_params.append(param)
        else:
            actor_params.append(param)
    optimizer = torch.optim.AdamW([
        {"params": critic_params, "lr": args.lr * 2.0},
        {"params": actor_params, "lr": args.lr},
        {"params": router_params, "lr": args.lr * 0.5},
    ], eps=1e-5, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    stage_3s_ema = np.zeros(len(train_stages), dtype=np.float32)
    stage_kr_ema = np.full(len(train_stages), 0.3, dtype=np.float32)
    history = []
    best_unseen_score = -1e9
    start_upd = 1
    prior_elapsed = 0.0

    if args.resume and os.path.exists(rl_ckpt):
        ck = torch.load(rl_ckpt, map_location=device, weights_only=False)
        policy.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_upd = int(ck["upd"]) + 1
        stage_3s_ema = np.array(ck["stage_3s_ema"], dtype=np.float32)
        stage_kr_ema = np.array(ck["stage_kr_ema"], dtype=np.float32)
        history = ck.get("history", [])
        best_unseen_score = float(ck.get("best_unseen_score", -1e9))
        prior_elapsed = float(ck.get("elapsed_s", 0.0))
        print(f"V6 RESUME: {tag} from upd {start_upd} -> {args.updates}", flush=True)
    elif bc_anchor is not None and not args.skip_bc_eval:
        # Evaluate Pure Stage-1 BC Zero-Shot baseline BEFORE any RL update!
        e_seen, _ = eval_suite_v6(eval_seen_env, policy, device, amp_dtype, probe_seen)
        e_uv4, _ = eval_suite_v6(eval_unseen_seenops, policy, device, amp_dtype, unseen_v4)
        e_unew, _ = eval_suite_v6(eval_unseen_seenops, policy, device, amp_dtype, unseen_new)
        e_2x0, _ = eval_suite_v6(eval_double_unseen, policy, device, amp_dtype, unseen_v4)
        e_low, _ = (eval_suite_v6(eval_low_rarity, policy, device, amp_dtype, unseen_v4) if eval_low_rarity else (None, {}))
        lr_s = f" | LOW3-4*: win={e_low['win_rate']*100:.0f}% kill={e_low['avg_kills_ratio']*100:.1f}%" if e_low else ""
        print(
            f"  >>> [EVAL {tag} upd 0 (PURE BC) @100%stats] SEEN16: win={e_seen['win_rate']*100:.0f}% 3*={e_seen['three_star_rate']*100:.0f}% ret={e_seen['avg_return']:+.2f} | "
            f"U-V4(8): win={e_uv4['win_rate']*100:.0f}% 3*={e_uv4['three_star_rate']*100:.0f}% ret={e_uv4['avg_return']:+.2f} | "
            f"U-NEW(8): win={e_unew['win_rate']*100:.0f}% ret={e_unew['avg_return']:+.2f} | "
            f"2x0-V4: kill={e_2x0['avg_kills_ratio']*100:.1f}%{lr_s}",
            flush=True,
        )
        history.append({
            "scale": args.scale, "params_m": round(n_params / 1e6, 2), "update": 0, "phase": "pure_bc",
            "diff_scale": 1.0, "steps": 0, "elapsed_s": 0.0,
            "eval_seen_probe16": e_seen, "eval_unseen_v4_8": e_uv4, "eval_unseen_new_8": e_unew,
            "eval_double_unseen_v4_8": e_2x0, "eval_low_rarity_v4_8": e_low,
        })
        json.dump(history, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)

    N, T, C = env.num_envs, args.rollout_steps, args.chunk_len
    assert T % C == 0, f"rollout_steps ({T}) must be divisible by chunk_len ({C})"
    n_chunks_per_env = T // C
    clip_coef = 0.2

    diff_now = difficulty_schedule(start_upd, args.updates, args.start_diff)
    env.set_difficulty_scale(diff_now)
    obs = env.reset(domain_rand=True)
    h_mem = policy.init_memory(N, device)
    ep_rets = np.zeros(N, dtype=np.float32)
    recent_wins, recent_3s, recent_kr, recent_rets = [], [], [], []
    t_start = time.time()

    for upd in range(start_upd, args.updates + 1):
        in_warmup = (bc_anchor is not None) and (upd <= args.critic_warmup)
        diff_now = difficulty_schedule(upd, args.updates, args.start_diff)
        env.set_difficulty_scale(diff_now)

        frac = min(1.0, max(0.0, (upd - 1 - args.critic_warmup)) / max(1, args.updates - args.critic_warmup))
        lr_scale = 0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * frac))
        if in_warmup:
            optimizer.param_groups[0]["lr"] = args.lr * 3.0
            optimizer.param_groups[1]["lr"] = 0.0
            optimizer.param_groups[2]["lr"] = 0.0
        else:
            optimizer.param_groups[0]["lr"] = args.lr * 1.5 * lr_scale
            optimizer.param_groups[1]["lr"] = args.lr * lr_scale
            optimizer.param_groups[2]["lr"] = args.lr * 0.5 * lr_scale
        ent_coef = 0.008 + (0.002 - 0.008) * frac
        kl_bc_coef = args.kl_bc_start + (args.kl_bc_end - args.kl_bc_start) * frac

        buf_obs = {k: np.empty((T, N, *v.shape[1:]), dtype=np.float32) for k, v in obs.items()}
        buf_act = np.empty((T, N, 4), dtype=np.int64)
        buf_logp = np.empty((T, N), dtype=np.float32)
        buf_val = np.empty((T, N), dtype=np.float32)
        buf_rew = np.empty((T, N), dtype=np.float32)
        buf_done = np.empty((T, N), dtype=np.float32)
        buf_op_died = np.empty((T, N), dtype=np.float32)
        buf_leaked = np.empty((T, N), dtype=np.float32)
        buf_h_init = np.empty((n_chunks_per_env, N, policy.n_latents, policy.d_model), dtype=np.float32)
        buf_stage_idx = np.zeros((T, N), dtype=np.int32)
        buf_3s_done = np.zeros((T, N), dtype=np.float32)

        t_r0 = time.time()
        policy.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            for t in range(T):
                if t % C == 0:
                    buf_h_init[t // C] = h_mem.float().cpu().numpy()
                for k, v in obs.items():
                    buf_obs[k][t] = v
                act, logp, val, h_next = policy.act_step(obs_to_torch(obs, device), h_mem=h_mem)
                act_np = act.cpu().numpy()
                buf_act[t] = act_np
                buf_logp[t] = logp.float().cpu().numpy()
                buf_val[t] = val.float().cpu().numpy()

                obs, rew, dones, infos = env.step(act_np, auto_reset=True, domain_rand=True)
                buf_rew[t] = rew
                buf_done[t] = dones.astype(np.float32)
                buf_op_died[t] = (infos["op_died"] > 0.5).astype(np.float32)
                buf_leaked[t] = (infos["leaked"] > 0.5).astype(np.float32)
                buf_stage_idx[t] = infos["stage_idx"]

                # Reset GRU hidden memory cleanly for finished episodes
                keep_t = torch.from_numpy((1.0 - buf_done[t])).to(device=device, dtype=torch.float32).view(N, 1, 1)
                h_mem = h_next * keep_t

                ep_rets += rew
                for i in range(N):
                    if dones[i]:
                        si = int(infos["stage_idx"][i])
                        ts = float(infos["three_star"][i])
                        kr_i = float(infos["kills_ratio"][i])
                        buf_3s_done[t, i] = ts
                        if 0 <= si < len(stage_3s_ema):
                            stage_3s_ema[si] = 0.85 * stage_3s_ema[si] + 0.15 * ts
                            stage_kr_ema[si] = 0.85 * stage_kr_ema[si] + 0.15 * kr_i
                        recent_wins.append(float(infos["win"][i]))
                        recent_3s.append(ts)
                        recent_kr.append(kr_i)
                        recent_rets.append(float(ep_rets[i]))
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

        # Harvest online 3* wins at diff >= 0.85 into GoldenSILBuffer!
        if diff_now >= 0.85:
            for i in range(N):
                ts_steps = np.where(buf_3s_done[:, i] > 0.5)[0]
                for t_end in ts_steps:
                    # Find start of this episode inside rollout
                    prev_dones = np.where(buf_done[:t_end, i] > 0.5)[0]
                    t0_ep = int(prev_dones[-1] + 1) if len(prev_dones) else 0
                    if t_end - t0_ep + 1 >= C:
                        si = int(buf_stage_idx[t_end, i])
                        ep_obs = {k: v[t0_ep : t_end + 1, i] for k, v in buf_obs.items()}
                        sil_buf.add_episode_chunks(
                            stage_idx=si, obs_dict=ep_obs, act_arr=buf_act[t0_ep : t_end + 1, i],
                            done_arr=buf_done[t0_ep : t_end + 1, i], ret_arr=returns[t0_ep : t_end + 1, i],
                            h_mem_arr=np.repeat(buf_h_init[:, i], C, axis=0)[t0_ep : t_end + 1],
                        )

        # Reshape [T, N, ...] -> [C, total_chunks, ...] on GPU in bf16!
        total_chunks = n_chunks_per_env * N
        def to_chunks(arr, dtype=None):
            # [n_chunks_per_env, C, N, ...] -> [C, n_chunks_per_env * N, ...]
            sh = arr.shape
            x = arr.reshape(n_chunks_per_env, C, N, *sh[2:]).transpose(1, 0, 2, *range(3, len(sh) + 1))
            x = x.reshape(C, total_chunks, *sh[2:])
            return torch.from_numpy(np.ascontiguousarray(x)).to(device=device, dtype=dtype or torch.float32)

        chk_obs = {k: to_chunks(v, dtype=obs_buf_dtype) for k, v in buf_obs.items()}
        chk_act = to_chunks(buf_act, dtype=torch.long)
        chk_logp = to_chunks(buf_logp)
        chk_adv = to_chunks(adv)
        chk_ret = to_chunks(returns)
        chk_val = to_chunks(buf_val)
        chk_done = to_chunks(buf_done)
        chk_risk = to_chunks(risk_tgt)
        chk_h_init = torch.from_numpy(buf_h_init.reshape(total_chunks, policy.n_latents, policy.d_model)).to(device)

        t_o0 = time.time()
        policy.train()
        vl_vals, kl_vals, sil_vals = [], [], []
        idx_all = np.arange(total_chunks)
        stop_early = False

        for _ in range(args.epochs):
            if stop_early: break
            np.random.shuffle(idx_all)
            for start in range(0, total_chunks, args.mb_chunks):
                mb = idx_all[start : start + args.mb_chunks]
                if len(mb) < 2: continue
                mb_obs = {k: v[:, mb] for k, v in chk_obs.items()}
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    new_logp, ent, new_val, risk_logits, lb_loss, parts = policy.eval_chunk(mb_obs, chk_act[:, mb], chk_done[:, mb], chk_h_init[mb])
                    v_clipped = chk_val[:, mb] + torch.clamp(new_val - chk_val[:, mb], -clip_coef, clip_coef)
                    v_loss = 0.5 * torch.max((new_val - chk_ret[:, mb]) ** 2, (v_clipped - chk_ret[:, mb]) ** 2).mean()
                    risk_loss = F.binary_cross_entropy_with_logits(risk_logits, chk_risk[:, mb])

                    if in_warmup:
                        loss = 0.5 * v_loss + 0.3 * risk_loss
                        approx_kl = 0.0
                    else:
                        mb_adv = chk_adv[:, mb]
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                        log_ratio = new_logp - chk_logp[:, mb]
                        ratio = log_ratio.exp()
                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
                        loss = pg_loss + 0.5 * v_loss - ent_coef * ent.mean() + 0.3 * risk_loss + 0.01 * lb_loss

                        # Fading AlphaStar Teacher KL Anchor (prevents drifting away from verified human fundamentals!)
                        if bc_anchor is not None and kl_bc_coef > 1e-4:
                            with torch.no_grad():
                                _, _, _, _, _, anc_parts = bc_anchor.eval_chunk(mb_obs, chk_act[:, mb], chk_done[:, mb], chk_h_init[mb])
                                anc_a5_logits = anc_parts[4].float()
                            cur_a5_logits = parts[4].float()
                            kl_bc = F.kl_div(
                                F.log_softmax(cur_a5_logits.reshape(-1, 5), dim=-1),
                                F.softmax(anc_a5_logits.reshape(-1, 5), dim=-1),
                                reduction="batchmean",
                            )
                            loss = loss + kl_bc_coef * kl_bc

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                scaler.step(optimizer)
                scaler.update()

                vl_vals.append(v_loss.item()); kl_vals.append(approx_kl)
                if not in_warmup and args.target_kl > 0 and approx_kl > args.target_kl * 1.5:
                    stop_early = True; break

            # Stratified 3* Self-Imitation Learning (SIL) steps per epoch!
            if not in_warmup and args.sil_steps > 0 and sil_buf.can_sample(min_chunks=max(16, args.mb_chunks)):
                for _ in range(args.sil_steps):
                    s_obs, s_act, s_done, s_ret, s_h = sil_buf.sample_batch(args.mb_chunks, device, obs_dtype=obs_buf_dtype)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        s_lp, _, s_val, _, s_lb, _ = policy.eval_chunk(s_obs, s_act, s_done, s_h)
                        sil_adv = torch.clamp(s_ret - s_val.detach(), min=0.0)
                        sil_pg = -(sil_adv * s_lp).mean()
                        sil_v = 0.5 * ((s_ret - s_val) ** 2).mean()
                        s_loss = 0.5 * (sil_pg + 0.25 * sil_v) + 0.005 * s_lb
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(s_loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    scaler.step(optimizer)
                    scaler.update()
                    sil_vals.append(float(sil_pg.item()))

        t_opt = time.time() - t_o0
        y_var = float(np.var(returns))
        exp_var = float(1.0 - np.var(returns - buf_val) / (y_var + 1e-8)) if y_var > 1e-8 else 0.0

        if upd % 10 == 0 or upd == start_upd or upd == args.critic_warmup + 1:
            rw = float(np.mean(recent_wins[-64:])) if recent_wins else 0.0
            r3 = float(np.mean(recent_3s[-64:])) if recent_3s else 0.0
            rk = float(np.mean(recent_kr[-64:])) if recent_kr else 0.0
            rr = float(np.mean(recent_rets[-64:])) if recent_rets else 0.0
            sps = (T * N) / max(1e-3, t_roll + t_opt)
            a5 = buf_act[:, :, 0].reshape(-1)
            ph = "WARM" if in_warmup else "PPO "
            print(
                f"[{tag}|{ph}] upd {upd:3d}/{args.updates} diff={diff_now:.2f} | sps={sps:4.0f} (sim={t_roll:.1f}s opt={t_opt:.1f}s) | "
                f"win={rw*100:5.1f}% 3*={r3*100:5.1f}% kill={rk*100:5.1f}% ret={rr:+6.2f} | "
                f"act(D/S/R)={(a5==1).mean()*100:.1f}/{(a5==2).mean()*100:.1f}/{(a5==4).mean()*100:.1f}% | "
                f"vloss={np.mean(vl_vals):.3f} ev={exp_var:+.2f} kl={np.mean(kl_vals):.4f} sil={sil_buf.total_chunks}",
                flush=True,
            )

        if upd % args.eval_every == 0 or upd == args.updates:
            is_final = (upd == args.updates)
            rec_set = {"main_03-08", "wk_fly_5", "wk_melee_6", "main_07-04"}
            e_seen, _ = eval_suite_v6(eval_seen_env, policy, device, amp_dtype, probe_seen)
            e_uv4, u4_reps = eval_suite_v6(eval_unseen_seenops, policy, device, amp_dtype, unseen_v4, record_stages=rec_set)
            e_unew, un_reps = eval_suite_v6(eval_unseen_seenops, policy, device, amp_dtype, unseen_new, record_stages=rec_set)
            e_2x0, d_reps = eval_suite_v6(eval_double_unseen, policy, device, amp_dtype, unseen_v4, record_stages=rec_set)
            e_2x0_n, _ = eval_suite_v6(eval_double_unseen, policy, device, amp_dtype, unseen_new)
            e_low, lr_reps = (eval_suite_v6(eval_low_rarity, policy, device, amp_dtype, unseen_v4, record_stages=rec_set) if eval_low_rarity else (None, {}))

            unseen_score = (
                0.5 * (e_uv4["avg_return"] + e_unew["avg_return"])
                + 4.0 * (e_uv4["win_rate"] + e_unew["win_rate"])
                + 4.0 * (e_uv4["three_star_rate"] + e_unew["three_star_rate"])
                + (2.0 * e_low["avg_kills_ratio"] if e_low else 0.0)
            )
            if unseen_score > best_unseen_score:
                best_unseen_score = unseen_score
                torch.save(policy.state_dict(), os.path.join(args.out, "best_policy.pt"))
                for sid, rep in {**u4_reps, **un_reps}.items():
                    json.dump(rep, open(os.path.join(args.out, f"replay_best_umap_{sid}.json"), "w"))
                for sid, rep in d_reps.items():
                    json.dump(rep, open(os.path.join(args.out, f"replay_best_2x0_{sid}.json"), "w"))
                for sid, rep in lr_reps.items():
                    json.dump(rep, open(os.path.join(args.out, f"replay_best_low_{sid}.json"), "w"))

            elapsed_total = round(prior_elapsed + (time.time() - t_start), 1)
            history.append({
                "scale": args.scale, "params_m": round(n_params / 1e6, 2), "update": upd, "phase": "rl",
                "diff_scale": diff_now, "steps": upd * T * N, "elapsed_s": elapsed_total,
                "vloss": round(float(np.mean(vl_vals)), 4), "explained_var": round(exp_var, 3),
                "sil_stats": sil_buf.stats(),
                "eval_seen_probe16": e_seen, "eval_unseen_v4_8": e_uv4, "eval_unseen_new_8": e_unew,
                "eval_double_unseen_v4_8": e_2x0, "eval_double_unseen_new_8": e_2x0_n, "eval_low_rarity_v4_8": e_low,
            })
            json.dump(history, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
            torch.save({
                "model": policy.state_dict(), "optimizer": optimizer.state_dict(), "upd": upd,
                "stage_3s_ema": stage_3s_ema.tolist(), "stage_kr_ema": stage_kr_ema.tolist(),
                "history": history, "best_unseen_score": best_unseen_score, "elapsed_s": elapsed_total,
            }, rl_ckpt)
            if is_final:
                torch.save(policy.state_dict(), os.path.join(args.out, "final_policy.pt"))

            lr_s = f" | LOW3-4*: win={e_low['win_rate']*100:.0f}% 3*={e_low['three_star_rate']*100:.0f}% kill={e_low['avg_kills_ratio']*100:.1f}%" if e_low else ""
            print(
                f"  >>> [EVAL {tag} upd {upd} @100%stats] SEEN16: win={e_seen['win_rate']*100:.0f}% 3*={e_seen['three_star_rate']*100:.0f}% ret={e_seen['avg_return']:+.2f} | "
                f"U-V4(8): win={e_uv4['win_rate']*100:.0f}% 3*={e_uv4['three_star_rate']*100:.0f}% ret={e_uv4['avg_return']:+.2f} | "
                f"U-NEW(8): win={e_unew['win_rate']*100:.0f}% ret={e_unew['avg_return']:+.2f} | "
                f"2x0-V4: kill={e_2x0['avg_kills_ratio']*100:.1f}%{lr_s}",
                flush=True,
            )

    env.close(); eval_seen_env.close(); eval_unseen_seenops.close(); eval_double_unseen.close()
    if eval_low_rarity: eval_low_rarity.close()
    print(f"[{tag}] Done in {prior_elapsed + (time.time() - t_start):.1f}s!", flush=True)


if __name__ == "__main__":
    main()
