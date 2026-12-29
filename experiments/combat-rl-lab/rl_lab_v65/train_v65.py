"""V6.5 Clean AlphaStar-Style Arknights Generalist Trainer (All 4-Pillar Audit Fixes Baked In!):
- Stage 1: Sequential-TBPTT BC on PBRS-aligned 3* human replays + Unbiased final calibration -> exact h_mem & real stage_idx into SIL!
- Stage 2: Clean Critic Warmup (requires_grad=False on actor/router, Symlog Two-Hot loss, dynamic ev>=0.75 exit!)
- Stage 3: Ultra-Fast Chunked BPTT PPO + ONCE-per-update Precomputed Full-Factorized Reverse KL (with independent anchor h_mem!)
           + Advantage-Gated Tail-Preserving SIL + Clean 119-stage ZPD-PLR (no tr_* tutorials)!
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
from model_v65 import CommanderV65Policy  # noqa: E402
from sil_buffer_v65 import GoldenSILBufferV65  # noqa: E402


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
SKIP_TRAIN_STAGES = {"main_01-11"}  # plus any stage starting with "tr_"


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


def unpack_bc_episode_v65(arr: np.ndarray, H: int = 10, W: int = 14, S: int = 8, dd: int = 6):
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
    stage_idx = int(arr[0, o + 6]) if T > 0 else 0
    obs = {
        "grid": grid, "squad": squad, "global": glob, "dir_bias": dir_bias,
        "mask_type": mask_type, "mask_slot": mask_slot, "mask_tile": mask_tile,
    }
    return obs, act, ret, stage_idx


class ParallelBCStreamerV65:
    def __init__(self, worker_js: str, aue_dir: str, stages_file: str, verified_file: str, stage_list: list[str], n_workers: int = 8, seed: int = 100):
        self.procs = []
        self.step_floats = None
        sl_arg = ",".join(stage_list)
        for i in range(n_workers):
            p = subprocess.Popen(
                [
                    "node", worker_js, "--aue", aue_dir, "--stages", stages_file,
                    "--verified", verified_file, "--stage-list", sl_arg, "--seed", str(seed + i * 9973),
                ],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
            )
            self.procs.append(p)
        for p in self.procs:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("bc_replay_worker_v65 failed: " + p.stderr.read().decode(errors="replace"))
            info = json.loads(line.decode())
            self.step_floats = info["step_floats"]

    def sample_episodes(self, n_episodes: int, augment: bool = True):
        out, idx = [], 0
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
                    out.append(unpack_bc_episode_v65(arr))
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


def eval_suite_v65(eval_env: AueVecEnvV5, policy: CommanderV65Policy, device: torch.device, amp_dtype: torch.dtype, stage_ids: list[str], record_stages: set[str] | None = None):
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
    warm = max(15, int(total_upd * 0.12))
    full_at = max(warm + 20, int(total_upd * 0.65))
    if upd <= warm:
        return start_diff
    if upd >= full_at:
        return 1.0
    return round(start_diff + (1.0 - start_diff) * (upd - warm) / (full_at - warm), 3)


def run_stage1_sequential_bc(
    policy: CommanderV65Policy,
    streamer: ParallelBCStreamerV65,
    sil_buf: GoldenSILBufferV65,
    device: torch.device,
    amp_dtype: torch.dtype,
    bc_rounds: int,
    eps_per_round: int,
    bc_lr: float,
    chunk_len: int,
    mb_chunks: int,
    out_dir: str,
):
    """Stage 1: Sequential-TBPTT BC across full episodes (carries real h_mem across chunks!) + Unbiased final 2 rounds."""
    print(f"\n=== STAGE 1: SEQUENTIAL-TBPTT BC ({bc_rounds} rounds x {eps_per_round} PBRS-aligned 3* human eps) ===", flush=True)
    use_amp = device.type == "cuda"
    obs_dtype = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    opt = torch.optim.AdamW(policy.parameters(), lr=bc_lr, weight_decay=1e-4, eps=1e-5)

    for rnd in range(1, bc_rounds + 1):
        t0 = time.time()
        episodes = streamer.sample_episodes(eps_per_round, augment=True)
        t_gen = time.time() - t0
        if not episodes:
            continue

        # Balanced action weights (NO [1,1,1,1,1] collapse to 96% NOOP -> cures f=1110 AFK / 0-skill paralysis!)
        is_cal = (rnd > max(1, bc_rounds - 2)) and (bc_rounds >= 3)
        w_vec = [0.22, 3.0, 2.4, 2.0, 3.2] if is_cal else [0.15, 4.0, 3.0, 2.5, 4.5]
        act5_w_t = torch.tensor(w_vec, device=device, dtype=torch.float32)

        frac = (rnd - 1) / max(1, bc_rounds)
        for pg in opt.param_groups:
            pg["lr"] = bc_lr * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * frac)))

        t1 = time.time()
        policy.train()
        bc_losses, v_losses, act_accs, dep_accs = [], [], [], []

        # Group episodes into parallel streams of size bc_mb (2x more grad steps/round!) and march SEQUENTIALLY!
        bc_mb = max(2, min(mb_chunks, 8))
        obs_keys = list(episodes[0][0].keys())
        for b_start in range(0, len(episodes), bc_mb):
            batch_eps = episodes[b_start : b_start + bc_mb]
            Bc = len(batch_eps)
            if Bc < 2:
                continue
            max_L = max(len(ep[2]) for ep in batch_eps)
            # Round up to multiple of chunk_len
            n_chunks = (max_L + chunk_len - 1) // chunk_len
            h_mem = policy.init_memory(Bc, device)
            # Record exact forward h_mem on the last round to seed GoldenSILBufferV65!
            rec_h = [np.zeros((len(ep[2]), policy.n_latents, policy.d_model), dtype=np.float32) for ep in batch_eps] if rnd == bc_rounds else None

            for ci in range(n_chunks):
                s, e = ci * chunk_len, (ci + 1) * chunk_len
                # Build [C, Bc, ...] tensors with valid step mask for shorter episodes
                valid_mask = np.zeros((chunk_len, Bc), dtype=np.float32)
                done_np = np.zeros((chunk_len, Bc), dtype=np.float32)
                act_np = np.zeros((chunk_len, Bc, 4), dtype=np.int64)
                ret_np = np.zeros((chunk_len, Bc), dtype=np.float32)
                obs_np = {k: np.zeros((chunk_len, Bc, *batch_eps[0][0][k].shape[1:]), dtype=np.float32) for k in obs_keys}

                for bi, (ep_obs, ep_act, ep_ret, _) in enumerate(batch_eps):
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
                            obs_np[k][ln:, bi] = ep_obs[k][L - 1]  # safe valid padding

                if valid_mask.sum() < 1:
                    break

                obs_seq = {k: torch.from_numpy(v).to(device=device, dtype=obs_dtype, non_blocking=True) for k, v in obs_np.items()}
                act_seq = torch.from_numpy(act_np).to(device, non_blocking=True)
                done_seq = torch.from_numpy(done_np).to(device, non_blocking=True)
                ret_seq = torch.from_numpy(ret_np).to(device, non_blocking=True)
                vm_t = torch.from_numpy(valid_mask).to(device, non_blocking=True)

                # Save exact h_init for SIL seeding on last round
                if rec_h is not None:
                    h_cpu = h_mem.detach().cpu().numpy()
                    for bi, (_, _, ep_ret, _) in enumerate(batch_eps):
                        if s < len(ep_ret):
                            rec_h[bi][s] = h_cpu[bi]

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    _, ent_seq, _, v_logits, _, lb_loss, parts = policy.eval_chunk(obs_seq, act_seq, done_seq, h_mem)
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
                    # Symlog Two-Hot loss only on valid frames!
                    vm_flat = vm_t.reshape(-1) > 0.5
                    loss_v = policy.value_head.loss(v_logits.reshape(-1, v_logits.shape[-1])[vm_flat], ret_seq.reshape(-1)[vm_flat])
                    loss = loss_a5 + 0.8 * loss_sl + 1.0 * loss_td + 0.25 * loss_v - 0.01 * (ent_seq * vm_t).sum() / vm_t.sum().clamp(min=1.0) + 0.01 * lb_loss

                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

                # Roll h_mem forward cleanly across sequential chunks (detached TBPTT!)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    for t in range(chunk_len):
                        obs_t = {k: v[t] for k, v in obs_seq.items()}
                        _, _, _, h_next = policy.act_step(obs_t, h_mem=h_mem, deterministic=True)
                        h_mem = h_next * (1.0 - done_seq[t]).view(Bc, 1, 1)
                        if rec_h is not None and (s + t + 1) < max_L:
                            h_c = h_mem.cpu().numpy()
                            for bi, (_, _, ep_ret, _) in enumerate(batch_eps):
                                if (s + t + 1) < len(ep_ret):
                                    rec_h[bi][s + t + 1] = h_c[bi]

                bc_losses.append(float((loss_a5 + loss_sl + loss_td).item()))
                v_losses.append(float(loss_v.item()))
                with torch.no_grad():
                    pred_a5 = a5_logits.argmax(dim=-1)
                    act_accs.append(float(((pred_a5 == a5).float() * vm_t).sum().item() / vm_t.sum().clamp(min=1.0).item()))
                    if is_dep.sum().item() > 0:
                        dep_accs.append(float((((pred_a5 == 1) & (a5 == 1)).float() * vm_t).sum().item() / is_dep.sum().item()))

            # Seed GoldenSILBufferV65 with REAL stage_idx, PBRS returns, and REAL h_mem!
            if rec_h is not None:
                for bi, (ep_obs, ep_act, ep_ret, real_si) in enumerate(batch_eps):
                    dn = np.zeros(len(ep_ret), dtype=np.float32); dn[-1] = 1.0
                    sil_buf.add_episode_chunks(real_si, ep_obs, ep_act, dn, ep_ret, rec_h[bi])

        cal_tag = "CAL" if is_cal else "WGT"
        print(
            f"  [BC {cal_tag} {rnd:2d}/{bc_rounds}] eps={len(episodes):2d} (gen={t_gen:.1f}s opt={time.time()-t1:.1f}s) | "
            f"bc_loss={np.mean(bc_losses):.3f} sym_vloss={np.mean(v_losses):.3f} | "
            f"acc_all={np.mean(act_accs)*100:5.1f}% dep_rec={np.mean(dep_accs)*100 if dep_accs else 0:5.1f}%",
            flush=True,
        )

    torch.save(policy.state_dict(), os.path.join(out_dir, "bc_pretrained.pt"))
    print(f"=== STAGE 1 COMPLETE | SIL pre-seeded (REAL stages + PBRS + real h_mem): {sil_buf.stats()} ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aue", required=True)
    p.add_argument("--stages", required=True)
    p.add_argument("--ops", required=True)
    p.add_argument("--low-rarity-ops", default=None)
    p.add_argument("--verified-copilots", default=None)
    p.add_argument("--preset", choices=["base", "deep", "moe28"], default="deep")
    p.add_argument("--no-memory", action="store_true")
    p.add_argument("--out", default="./v65_out")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--envs-per-worker", type=int, default=6)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--chunk-len", type=int, default=16)
    p.add_argument("--mb-chunks", type=int, default=16)
    p.add_argument("--bc-rounds", type=int, default=12)
    p.add_argument("--bc-eps-per-round", type=int, default=64)
    p.add_argument("--bc-workers", type=int, default=8)
    p.add_argument("--bc-lr", type=float, default=3e-4)
    p.add_argument("--critic-warmup-max", type=int, default=8)
    p.add_argument("--updates", type=int, default=240)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--start-diff", type=float, default=0.80)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--kl-bc-start", type=float, default=0.04)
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
    unseen_set = set(unseen_v4 + unseen_new)
    # Clean combat-only train pool: exclude 12 tr_* tutorials and main_01-11 NPC stage!
    train_stages = [s for s in all_stage_ids if s not in unseen_set and not s.startswith("tr_") and s not in SKIP_TRAIN_STAGES]
    probe_seen = [s for s in SEEN_PROBE_16 if s in train_stages]

    here = os.path.dirname(os.path.abspath(__file__))
    worker_js = os.path.join(here, "sim_worker_v65.mjs")
    bc_worker_js = os.path.join(here, "bc_replay_worker_v65.mjs")

    policy = CommanderV65Policy(10, 14, 8, 6, preset=args.preset, use_memory=(not args.no_memory)).to(device)
    n_params = sum(x.numel() for x in policy.parameters())
    tag = f"v65_{args.preset}"
    print(f"V6.5 INIT: {tag} | Params: {n_params/1e6:.2f}M | TrainStages: {len(train_stages)} (no tr_*) | LR: {args.lr} | AMP: {amp_dtype}", flush=True)

    if args.compile and use_amp:
        try:
            import torch._dynamo as _dynamo
            _dynamo.config.suppress_errors = True
            policy.compile_backbone()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _dg = torch.zeros((4, 26, 10, 14), device=device, dtype=amp_dtype); _dg[:, 0] = 1.0
                _ds = torch.zeros((4, 8, 24), device=device, dtype=amp_dtype)
                _dgl = torch.zeros((4, 12), device=device, dtype=amp_dtype)
                _o = policy._compiled_backbone(_dg, _ds, _dgl)
                (_o[0].sum() + _o[1].sum() + _o[2].sum() + _o[3].sum()).backward()
                policy.zero_grad(set_to_none=True)
            print("V6.5 COMPILE: torch.compile(dynamic=True) verified & warmed up!", flush=True)
        except Exception as e:
            policy._compiled_backbone = None
            policy.zero_grad(set_to_none=True)
            print(f"V6.5 COMPILE WARNING (eager fallback): {e}", flush=True)

    sil_buf = GoldenSILBufferV65(max_chunks_per_stage=10, max_total_chunks=1200, chunk_len=args.chunk_len)
    bc_ckpt = os.path.join(args.out, "bc_pretrained.pt")
    rl_ckpt = os.path.join(args.out, "checkpoint.pt")
    bc_anchor = None

    if args.verified_copilots and os.path.exists(args.verified_copilots) and args.bc_rounds > 0:
        if os.path.exists(bc_ckpt) and (args.resume or os.path.exists(rl_ckpt)):
            policy.load_state_dict(torch.load(bc_ckpt, map_location=device, weights_only=True))
            print(f"V6.5 STAGE 1: loaded cached BC checkpoint {bc_ckpt}", flush=True)
        else:
            streamer = ParallelBCStreamerV65(bc_worker_js, args.aue, args.stages, args.verified_copilots, train_stages, n_workers=args.bc_workers, seed=args.seed + 555)
            run_stage1_sequential_bc(policy, streamer, sil_buf, device, amp_dtype, args.bc_rounds, args.bc_eps_per_round, args.bc_lr, args.chunk_len, args.mb_chunks, args.out)
            streamer.close()
        bc_anchor = copy.deepcopy(policy).eval()
        bc_anchor._compiled_backbone = None
        for pa in bc_anchor.parameters():
            pa.requires_grad_(False)

    env = AueVecEnvV5(worker_js, args.aue, args.stages, args.ops, train_stages, "train", args.workers, args.envs_per_worker, 30, 0.08, True, args.seed)
    eval_seen_env = AueVecEnvV5(worker_js, args.aue, args.stages, args.ops, probe_seen, "train", 1, 1, 30, 0.0, False, args.seed + 77777)
    eval_unseen_seenops = AueVecEnvV5(worker_js, args.aue, args.stages, args.ops, unseen_v4 + unseen_new, "train", 1, 1, 30, 0.0, False, args.seed + 88888)
    eval_double_unseen = AueVecEnvV5(worker_js, args.aue, args.stages, args.ops, unseen_v4 + unseen_new, "unseen", 1, 1, 30, 0.0, False, args.seed + 99999)
    eval_low_rarity = (
        AueVecEnvV5(worker_js, args.aue, args.stages, args.low_rarity_ops, unseen_v4, "all", 1, 1, 30, 0.0, False, args.seed + 111111)
        if args.low_rarity_ops and os.path.exists(args.low_rarity_ops) else None
    )

    critic_params, router_params, actor_params = [], [], []
    for pname, param in policy.named_parameters():
        if pname.startswith("value_head") or pname.startswith("risk_head"):
            critic_params.append(param)
        elif "router" in pname:
            router_params.append(param)
        else:
            actor_params.append(param)
    # Separate critic optimizer during warmup so ZERO dirty AdamW momentum ever touches actor/router!
    critic_warm_opt = torch.optim.AdamW(critic_params, lr=args.lr * 3.0, eps=1e-5, weight_decay=1e-4)
    optimizer = torch.optim.AdamW([
        {"params": critic_params, "lr": args.lr * 1.5},
        {"params": actor_params, "lr": args.lr},
        {"params": router_params, "lr": args.lr * 0.5},
    ], eps=1e-5, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    stage_3s_ema = np.zeros(len(train_stages), dtype=np.float32)
    stage_kr_ema = np.full(len(train_stages), 0.3, dtype=np.float32)
    history = []
    best_seen_val_score = -1e9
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
        prior_elapsed = float(ck.get("elapsed_s", 0.0))
        print(f"V6.5 RESUME: {tag} from upd {start_upd} -> {args.updates}", flush=True)
    elif bc_anchor is not None and not args.skip_bc_eval:
        e_seen, _ = eval_suite_v65(eval_seen_env, policy, device, amp_dtype, probe_seen)
        e_uv4, _ = eval_suite_v65(eval_unseen_seenops, policy, device, amp_dtype, unseen_v4)
        e_unew, _ = eval_suite_v65(eval_unseen_seenops, policy, device, amp_dtype, unseen_new)
        e_2x0, _ = eval_suite_v65(eval_double_unseen, policy, device, amp_dtype, unseen_v4)
        e_low, _ = (eval_suite_v65(eval_low_rarity, policy, device, amp_dtype, unseen_v4) if eval_low_rarity else (None, {}))
        lr_s = f" | LOW3-4*: win={e_low['win_rate']*100:.0f}% kill={e_low['avg_kills_ratio']*100:.1f}%" if e_low else ""
        print(
            f"  >>> [EVAL {tag} upd 0 (PURE BC) @100%stats] SEEN16: win={e_seen['win_rate']*100:.0f}% 3*={e_seen['three_star_rate']*100:.0f}% ret={e_seen['avg_return']:+.2f} | "
            f"U-V4(8): win={e_uv4['win_rate']*100:.0f}% 3*={e_uv4['three_star_rate']*100:.0f}% ret={e_uv4['avg_return']:+.2f} | "
            f"U-NEW(8): win={e_unew['win_rate']*100:.0f}% ret={e_unew['avg_return']:+.2f} | "
            f"2x0-V4: kill={e_2x0['avg_kills_ratio']*100:.1f}%{lr_s}",
            flush=True,
        )
        history.append({
            "preset": args.preset, "params_m": round(n_params / 1e6, 2), "update": 0, "phase": "pure_bc",
            "diff_scale": 1.0, "steps": 0, "elapsed_s": 0.0,
            "eval_seen_probe16": e_seen, "eval_unseen_v4_8": e_uv4, "eval_unseen_new_8": e_unew,
            "eval_double_unseen_v4_8": e_2x0, "eval_low_rarity_v4_8": e_low,
        })
        json.dump(history, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)

    N, T, C = env.num_envs, args.rollout_steps, args.chunk_len
    n_chunks_per_env = T // C
    clip_coef = 0.2

    diff_now = difficulty_schedule(start_upd, args.updates, args.start_diff)
    prev_diff = diff_now
    env.set_difficulty_scale(diff_now)
    obs = env.reset(domain_rand=True)
    h_mem = policy.init_memory(N, device)
    h_mem_anc = bc_anchor.init_memory(N, device) if bc_anchor is not None else None
    ep_rets = np.zeros(N, dtype=np.float32)
    recent_wins, recent_3s, recent_kr, recent_rets = [], [], [], []
    warmup_done = (bc_anchor is None) or (start_upd > args.critic_warmup_max)
    t_start = time.time()

    for upd in range(start_upd, args.updates + 1):
        in_warmup = (not warmup_done) and (upd <= args.critic_warmup_max)
        diff_now = difficulty_schedule(upd, args.updates, args.start_diff)
        if diff_now - prev_diff >= 0.04:
            # Gently soften stale ZPD EMA when difficulty ramps so impossible stages don't linger!
            stage_kr_ema = 0.7 * stage_kr_ema + 0.3 * 0.3
            prev_diff = diff_now
        env.set_difficulty_scale(diff_now)

        frac = min(1.0, max(0.0, (upd - 1 - args.critic_warmup_max)) / max(1, args.updates - args.critic_warmup_max))
        lr_scale = 0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * frac))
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
        # Store exact per-step h_mem (tiny: 128 x 72 x 16 x 384 x 2B = 113 MB CPU RAM!) for bug-free SIL!
        buf_h_all = np.empty((T, N, policy.n_latents, policy.d_model), dtype=np.float16)
        buf_h_anc_init = np.empty((n_chunks_per_env, N, policy.n_latents, policy.d_model), dtype=np.float32) if bc_anchor is not None else None
        buf_stage_idx = np.zeros((T, N), dtype=np.int32)
        buf_3s_done = np.zeros((T, N), dtype=np.float32)

        t_r0 = time.time()
        policy.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            for t in range(T):
                buf_h_all[t] = h_mem.half().cpu().numpy()
                if bc_anchor is not None and t % C == 0:
                    buf_h_anc_init[t // C] = h_mem_anc.float().cpu().numpy()
                for k, v in obs.items():
                    buf_obs[k][t] = v
                t_obs = obs_to_torch(obs, device)
                act, logp, val, h_next = policy.act_step(t_obs, h_mem=h_mem)
                if bc_anchor is not None:
                    _, _, _, h_anc_next = bc_anchor.act_step(t_obs, h_mem=h_mem_anc, deterministic=True)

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

                keep_t = torch.from_numpy((1.0 - buf_done[t])).to(device=device, dtype=torch.float32).view(N, 1, 1)
                h_mem = h_next * keep_t
                if bc_anchor is not None:
                    h_mem_anc = h_anc_next * keep_t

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
                        recent_3s.append(ts); recent_kr.append(kr_i); recent_rets.append(float(ep_rets[i]))
                        ep_rets[i] = 0.0
            next_val = policy.act_step(obs_to_torch(obs, device), h_mem=h_mem)[2].float().cpu().numpy()
        t_roll = time.time() - t_r0

        if upd >= 3:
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
                risk_tgt[t, i, 0] = vd; risk_tgt[t, i, 1] = vl
        returns = adv + buf_val

        # Harvest online 3* victories at diff >= 0.85 with EXACT per-step h_mem & right-aligned tail!
        if diff_now >= 0.85:
            for i in range(N):
                for t_end in np.where(buf_3s_done[:, i] > 0.5)[0]:
                    prev_d = np.where(buf_done[:t_end, i] > 0.5)[0]
                    t0_ep = int(prev_d[-1] + 1) if len(prev_d) else 0
                    if t_end - t0_ep + 1 >= C:
                        si = int(buf_stage_idx[t_end, i])
                        ep_obs = {k: v[t0_ep : t_end + 1, i] for k, v in buf_obs.items()}
                        sil_buf.add_episode_chunks(
                            si, ep_obs, buf_act[t0_ep : t_end + 1, i], buf_done[t0_ep : t_end + 1, i],
                            returns[t0_ep : t_end + 1, i], buf_h_all[t0_ep : t_end + 1, i].astype(np.float32),
                        )

        total_chunks = n_chunks_per_env * N
        def to_chunks(arr, dtype=None):
            sh = arr.shape
            x = arr.reshape(n_chunks_per_env, C, N, *sh[2:]).transpose(1, 0, 2, *range(3, len(sh) + 1))
            x = x.reshape(C, total_chunks, *sh[2:])
            return torch.from_numpy(np.ascontiguousarray(x)).to(device=device, dtype=dtype or torch.float32)

        chk_obs = {k: to_chunks(v, dtype=obs_buf_dtype) for k, v in buf_obs.items()}
        chk_act = to_chunks(buf_act, dtype=torch.long)
        chk_logp = to_chunks(buf_logp)
        chk_adv = to_chunks(adv)
        chk_ret = to_chunks(returns)
        chk_done = to_chunks(buf_done)
        chk_risk = to_chunks(risk_tgt)
        chk_h_init = torch.from_numpy(buf_h_all[0::C].reshape(total_chunks, policy.n_latents, policy.d_model).astype(np.float32)).to(device)

        t_o0 = time.time()
        # ONCE-per-update precomputation of frozen bc_anchor factorized logits (cuts 75% teacher compute!)
        chk_anc_a5, chk_anc_sl, chk_anc_td = None, None, None
        if not in_warmup and bc_anchor is not None and kl_bc_coef > 1e-4:
            chk_h_anc = torch.from_numpy(buf_h_anc_init.reshape(total_chunks, policy.n_latents, policy.d_model)).to(device)
            a5_l_all, sl_l_all, td_l_all = [], [], []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                for s in range(0, total_chunks, args.mb_chunks * 2):
                    e = min(total_chunks, s + args.mb_chunks * 2)
                    mo = {k: v[:, s:e] for k, v in chk_obs.items()}
                    _, _, _, _, _, _, ap = bc_anchor.eval_chunk(mo, chk_act[:, s:e], chk_done[:, s:e], chk_h_anc[s:e])
                    a5_l_all.append(ap[3].to(obs_buf_dtype))
                    sl_l_all.append(ap[4].to(obs_buf_dtype))
                    td_l_all.append(ap[5].to(obs_buf_dtype))
            chk_anc_a5 = torch.cat(a5_l_all, dim=1)
            chk_anc_sl = torch.cat(sl_l_all, dim=1)
            chk_anc_td = torch.cat(td_l_all, dim=1)

        # True freeze of actor+router during Stage 2 Critic Warmup (ZERO dirty momentum!)
        for p_ar in actor_params + router_params:
            p_ar.requires_grad_(not in_warmup)
        active_opt = critic_warm_opt if in_warmup else optimizer

        policy.train()
        vl_vals, kl_vals = [], []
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
                    new_logp, ent, _, v_logits, risk_logits, lb_loss, parts = policy.eval_chunk(mb_obs, chk_act[:, mb], chk_done[:, mb], chk_h_init[mb])
                    v_loss = policy.value_head.loss(v_logits.reshape(-1, v_logits.shape[-1]), chk_ret[:, mb].reshape(-1))
                    risk_loss = F.binary_cross_entropy_with_logits(risk_logits, chk_risk[:, mb])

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
                        loss = pg_loss + 0.5 * v_loss - ent_coef * ent.mean() + 0.3 * risk_loss + 0.01 * lb_loss

                        # Full-Factorized Reverse KL(pi_cur || pi_anc) over act5 + slot + joint (tile, dir)!
                        # Mask-safe torch.where prevents 0 * (-inf - (-inf)) = NaN on masked logits!
                        if chk_anc_a5 is not None:
                            _, _, _, cur_a5, cur_sl, cur_td = parts
                            a5_t = chk_act[:, mb, 0]
                            is_a = (a5_t > 0).float()
                            is_d = (a5_t == 1).float()
                            def _safe_kl(cur_l: torch.Tensor, anc_l: torch.Tensor) -> torch.Tensor:
                                lp = F.log_softmax(cur_l.float(), dim=-1)
                                lq = F.log_softmax(anc_l.float(), dim=-1)
                                p = lp.exp()
                                return torch.where(p > 1e-8, p * (lp - lq), torch.zeros_like(p)).sum(dim=-1)
                            kl_a5 = _safe_kl(cur_a5, chk_anc_a5[:, mb]).mean()
                            kl_sl = (_safe_kl(cur_sl, chk_anc_sl[:, mb]) * is_a).sum() / is_a.sum().clamp(min=1.0)
                            kl_td = (_safe_kl(cur_td, chk_anc_td[:, mb]) * is_d).sum() / is_d.sum().clamp(min=1.0)
                            # Anchor WHO (kl_sl) & WHERE/DIR (kl_td) strongly while keeping tempo (kl_a5) free for PPO!
                            loss = loss + kl_bc_coef * (0.10 * kl_a5 + 0.8 * kl_sl + 0.8 * kl_td)

                active_opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(active_opt)
                nn.utils.clip_grad_norm_(critic_params if in_warmup else policy.parameters(), 0.5)
                scaler.step(active_opt)
                scaler.update()

                vl_vals.append(v_loss.item()); kl_vals.append(approx_kl)
                if not in_warmup and args.target_kl > 0 and approx_kl > args.target_kl * 1.5:
                    stop_early = True; break

            # Advantage-Gated Policy SIL ONLY when PPO didn't early-stop (and NEVER pulls Critic down!)
            if not in_warmup and not stop_early and args.sil_steps > 0 and sil_buf.can_sample(min_chunks=max(16, args.mb_chunks)):
                for _ in range(args.sil_steps):
                    s_obs, s_act, s_done, s_ret, s_h = sil_buf.sample_batch(args.mb_chunks, device, obs_dtype=obs_buf_dtype)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        s_lp, _, s_val, s_vl, _, s_lb, _ = policy.eval_chunk(s_obs, s_act, s_done, s_h)
                        sil_adv = torch.clamp(s_ret - s_val.detach(), min=0.0, max=6.0)
                        pos_mask = (sil_adv > 1e-4)
                        # Weight decisive actions (Deploy/Skill/Retreat) 10x vs NOOP so 95% NOOP frames don't suppress actions!
                        sil_act_w = torch.where(s_act[:, :, 0] > 0, 4.0, 0.4)
                        sil_pg = -(sil_adv * sil_act_w * torch.clamp(s_lp, min=-15.0)).sum() / sil_act_w.sum().clamp(min=1.0)
                        # Only update Critic on SIL if s_ret > s_val (strictly upward anchor!)
                        if pos_mask.any():
                            sil_v = policy.value_head.loss(s_vl[pos_mask], s_ret[pos_mask])
                        else:
                            sil_v = s_lp.new_zeros(())
                        s_loss = 0.4 * sil_pg + 0.1 * sil_v + 0.005 * s_lb
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(s_loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    scaler.step(optimizer)
                    scaler.update()

        t_opt = time.time() - t_o0
        y_var = float(np.var(returns))
        exp_var = float(1.0 - np.var(returns - buf_val) / (y_var + 1e-8)) if y_var > 1e-8 else 0.0

        # Dynamic Critic Warmup exit once ev >= 0.75 (or at critic_warmup_max)!
        if in_warmup and (exp_var >= 0.75 or upd >= args.critic_warmup_max):
            warmup_done = True
            for p_ar in actor_params + router_params:
                p_ar.requires_grad_(True)
            print(f"  >>> STAGE 2 CRITIC WARMUP DONE at upd {upd} (ev={exp_var:+.2f})! Entering Stage 3 PPO.", flush=True)

        if upd % 10 == 0 or upd == start_upd or (in_warmup and upd <= 5) or args.updates <= 10:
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

        if args.eval_every > 0 and (upd % args.eval_every == 0 or upd == args.updates):
            is_final = (upd == args.updates)
            rec_set = {"main_03-08", "wk_fly_5", "wk_melee_6", "main_07-04"}
            e_seen, _ = eval_suite_v65(eval_seen_env, policy, device, amp_dtype, probe_seen)
            e_uv4, u4_reps = eval_suite_v65(eval_unseen_seenops, policy, device, amp_dtype, unseen_v4, record_stages=rec_set)
            e_unew, un_reps = eval_suite_v65(eval_unseen_seenops, policy, device, amp_dtype, unseen_new, record_stages=rec_set)
            e_2x0, d_reps = eval_suite_v65(eval_double_unseen, policy, device, amp_dtype, unseen_v4, record_stages=rec_set)
            e_2x0_n, _ = eval_suite_v65(eval_double_unseen, policy, device, amp_dtype, unseen_new)
            e_low, lr_reps = (eval_suite_v65(eval_low_rarity, policy, device, amp_dtype, unseen_v4, record_stages=rec_set) if eval_low_rarity else (None, {}))

            # Select best checkpoint via SEEN_PROBE (no unseen test-set selection leakage!), record replays on best!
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
                "preset": args.preset, "params_m": round(n_params / 1e6, 2), "update": upd, "phase": "rl",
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
                "history": history, "elapsed_s": elapsed_total,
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
