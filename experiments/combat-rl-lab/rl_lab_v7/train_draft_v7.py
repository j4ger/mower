"""Stage 3 (V7.1): Unified DraftHead Trainer (Stage 2A Order-Invariant Set-BC + Stage 2B Sync-Slot-Refill Paired G=4 RLOO + 3-Tier Blind Eval).

Freezes the trained V7.0b Combat Backbone and trains ONLY `policy.draft_head` (~7.7M params):
 - Stage 2A: Order-Invariant Set-BC on filtered clean 3* MAA copilots (>=5 ops, 0 blind stages, 0 unseen 2x0 ops).
 - Stage 2B: Synchronous Slot-Refill on N=72/96 parallel envs (N/4 paired groups of G=4 sharing exact stage/box/seed):
     * 50% Constrained Low-6* Boxes (M in [10..20]) forcing map & stage-preview reasoning!
     * Paired Try-1 -> Try-2 Adaptive Re-Draft feeding real Event Bank + per-op `could_afford_unused` / `died`!
     * Paired G=4 RLOO advantages (global running std) + per-step PPO Clip + Reverse KL to Stage 2A Set-BC anchor!
 - 3-Tier Blind Eval on ALL 16 unseen stages x (Train-51, 2x0-Unseen-16, LOW3-4*-13):
     * Tier 1: Fixed Balanced Squad
     * Tier 2: Try-1 Self-Draft
     * Tier 3: Try-2 Adaptive Re-Draft + Event Bank
"""
import argparse
from collections import deque
import copy
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from model_v7 import CommanderV7Policy, GRID_CH, OP_STATIC_DIM, DRAFT_PERF_DIM, STAGE_PREVIEW_DIM, EVENT_DIM
from vec_env_v7 import AueVecEnvV7, H_PAD, W_PAD, N_SLOTS, N_EVENTS
from train_v7 import UNSEEN_V4_8, UNSEEN_NEW_8, ALL_UNSEEN_16, obs_to_torch, stage_eval_seed

# Explicit 6* carry operator IDs in ops_64_v5.json (since ops_64_v5.json has no `rarity` field!)
SIX_STAR_CARRY_IDS = frozenset({
    "char_222_bpipe", "char_172_svrash", "char_264_f12yin", "char_293_thorns", "char_350_surtr",
    "char_202_demkni", "char_136_hsguma", "char_103_angel", "char_1013_chen2", "char_113_cqbw",
    "char_180_amgoat", "char_377_gdglow", "char_147_shining", "char_291_aglina", "char_112_siege",
    "char_010_chen", "char_263_skadi", "char_358_lisa",
})


def build_stage_context_cache(env: AueVecEnvV7, stage_ids: list[str]) -> dict:
    """Query t=0 static grid[32,10,14], stage_preview[8], and op_static_feats[M,26] once per stage."""
    cache = {}
    for sid in stage_ids:
        raw = env.get_stage_draft_context(sid)
        grid0 = np.array(raw["grid0"], dtype=np.float32).reshape(GRID_CH, H_PAD, W_PAD)
        preview = np.array(raw["stage_preview"], dtype=np.float32)
        op_ids = [o["id"] for o in raw["ops"]]
        op_feats = np.stack([np.array(o["feats"], dtype=np.float32) for o in raw["ops"]], axis=0)
        cache[sid] = {
            "grid0": grid0,
            "preview": preview,
            "op_ids": op_ids,
            "id_to_idx": {oid: i for i, oid in enumerate(op_ids)},
            "op_feats": op_feats,
        }
    return cache


def sample_box_indices(
    n_ops: int,
    op_meta_raw: list[dict],
    stage_ctx_entry: dict,
    constrained: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample candidate Box indices; when constrained=True, drop 75% of 6* carries while enforcing stage feasibility!"""
    if n_ops <= N_SLOTS:
        return np.arange(n_ops, dtype=np.int64)
    if not constrained:
        M = int(rng.integers(min(16, n_ops), n_ops + 1))
        return np.sort(rng.choice(n_ops, size=M, replace=False))

    feats = stage_ctx_entry["op_feats"]
    air_ratio = float(stage_ctx_entry["preview"][4])
    high_idx = [i for i, o in enumerate(op_meta_raw) if o["id"] in SIX_STAR_CARRY_IDS]
    low_idx = [i for i in range(n_ops) if i not in set(high_idx)]
    keep_high = [i for i in high_idx if rng.random() < 0.25]
    pool = low_idx + keep_high
    if len(pool) < min(12, n_ops):
        pool = list(range(n_ops))
    M = int(rng.integers(min(10, len(pool)), min(20, len(pool)) + 1))
    chosen = set(rng.choice(pool, size=M, replace=False).tolist())

    # Enforce stage-aware map-feasibility floor so constrained boxes stay solvable:
    # >=3 melee (feat[1]), >=2 ranged (feat[2]), >=1 healer (feat[4] or feat[19]), and >=3 anti-air (feat[16]) if airRatio > 0.15!
    def ensure_min(pred, min_cnt):
        cur = [i for i in chosen if pred(i)]
        if len(cur) >= min_cnt:
            return
        cands = [i for i in pool if i not in chosen and pred(i)]
        if len(cands) < min_cnt - len(cur):
            cands += [i for i in range(n_ops) if i not in chosen and i not in cands and pred(i)]
        rng.shuffle(cands)
        for i in cands[: max(0, min_cnt - len(cur))]:
            chosen.add(i)

    ensure_min(lambda i: feats[i, 1] > 0.5, 3)
    ensure_min(lambda i: feats[i, 2] > 0.5, 2)
    ensure_min(lambda i: feats[i, 4] > 0.5 or feats[i, 19] > 0.5, 1)
    if air_ratio > 0.15:
        ensure_min(lambda i: feats[i, 16] > 0.5, 3)
    return np.sort(np.array(list(chosen), dtype=np.int64))


def apply_fail_heatmap_to_grid0(grid0: np.ndarray, trial_info: dict | None) -> np.ndarray:
    """Copy static grid0 and stamp Try-1 prevFailHeatmap into channel 31 when present."""
    g = grid0.copy()
    if trial_info is not None and trial_info.get("prevFailHeatmap") is not None:
        g[31] = np.array(trial_info["prevFailHeatmap"], dtype=np.float32).reshape(H_PAD, W_PAD)
    return g


def rollout_draft_batch(
    policy: CommanderV7Policy,
    grid0: torch.Tensor,
    preview: torch.Tensor,
    cand_feats: torch.Tensor,
    cand_valid: torch.Tensor,
    events: torch.Tensor | None = None,
    event_tiles: torch.Tensor | None = None,
    deterministic: bool = False,
    n_picks: int = N_SLOTS,
):
    """Autoregressively pick n_picks distinct ops; returns (picked_idx [B, K], step_logps [B, K], step_ents [B, K])."""
    B, M, _ = cand_feats.shape
    device = cand_feats.device
    b_idx = torch.arange(B, device=device)

    h_cand, ctx_tokens = policy.draft_encode(grid0, preview, cand_feats, cand_valid, events=events, event_tiles=event_tiles)
    avail = cand_valid.clone()
    sel_embs = torch.zeros((B, n_picks, policy.d_model), device=device, dtype=h_cand.dtype)
    sel_valid = torch.zeros((B, n_picks), device=device, dtype=h_cand.dtype)

    picks, logps, ents = [], [], []
    for k in range(n_picks):
        logits = policy.draft_step(h_cand, ctx_tokens, sel_embs, sel_valid, avail)
        dist = Categorical(logits=logits)
        a = logits.argmax(dim=-1) if deterministic else dist.sample()
        lp = dist.log_prob(a)
        ent = dist.entropy()
        picks.append(a)
        logps.append(lp)
        ents.append(ent)

        sel_embs = sel_embs.clone()
        sel_embs[:, k] = h_cand[b_idx, a]
        sel_valid = sel_valid.clone()
        sel_valid[:, k] = 1.0
        avail = avail.clone()
        avail[b_idx, a] = 0.0

    return torch.stack(picks, dim=1), torch.stack(logps, dim=1), torch.stack(ents, dim=1)


def eval_draft_batch(
    policy: CommanderV7Policy,
    grid0: torch.Tensor,
    preview: torch.Tensor,
    cand_feats: torch.Tensor,
    cand_valid: torch.Tensor,
    picked: torch.Tensor,
    events: torch.Tensor | None = None,
    event_tiles: torch.Tensor | None = None,
):
    """Evaluate logp & entropy of a previously sampled picked sequence [B, K] for PPO-Clip & Reverse KL."""
    B, K = picked.shape
    device = cand_feats.device
    b_idx = torch.arange(B, device=device)
    h_cand, ctx_tokens = policy.draft_encode(grid0, preview, cand_feats, cand_valid, events=events, event_tiles=event_tiles)

    avail = cand_valid.clone()
    sel_embs = torch.zeros((B, K, policy.d_model), device=device, dtype=h_cand.dtype)
    sel_valid = torch.zeros((B, K), device=device, dtype=h_cand.dtype)
    logps, ents, all_logits = [], [], []
    for k in range(K):
        logits = policy.draft_step(h_cand, ctx_tokens, sel_embs, sel_valid, avail)
        dist = Categorical(logits=logits)
        a = picked[:, k]
        logps.append(dist.log_prob(a))
        ents.append(dist.entropy())
        all_logits.append(logits)
        sel_embs = sel_embs.clone()
        sel_embs[:, k] = h_cand[b_idx, a]
        sel_valid = sel_valid.clone()
        sel_valid[:, k] = 1.0
        avail = avail.clone()
        avail[b_idx, a] = 0.0
    return torch.stack(logps, dim=1), torch.stack(ents, dim=1), torch.stack(all_logits, dim=1)


def run_stage2a_set_bc(
    policy: CommanderV7Policy,
    env: AueVecEnvV7,
    stage_ctx: dict,
    verified_file: str,
    train_stages: set[str],
    unseen_op_ids: set[str],
    op_meta_train: list[dict],
    device: torch.device,
    amp_dtype: torch.dtype,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 3e-4,
    out_dir: str = "./v71_out",
):
    """Stage 2A: Order-Invariant Set-BC on filtered clean MAA copilots (3..8 ops, 0 blind leakage, all non-unseen @aue ops!)."""
    manifest = json.load(open(verified_file))
    # Build extended operator static feature table covering train_ops + all non-unseen @aue/content ops in verified copilots!
    sample_sc = next(iter(stage_ctx.values()))
    ext_op_feats: dict[str, np.ndarray] = {oid: sample_sc["op_feats"][i] for i, oid in enumerate(sample_sc["op_ids"])}
    missing_specs: dict[str, dict] = {}
    for rec in manifest.get("verified", []):
        sid = rec.get("stageId")
        if sid not in train_stages or sid not in stage_ctx:
            continue
        dspecs = rec.get("deckSpecs", [])
        if len(dspecs) < 3 or len(dspecs) > N_SLOTS:
            continue
        if any(sp["id"] in unseen_op_ids for sp in dspecs):
            continue
        for sp in dspecs:
            if sp["id"] not in ext_op_feats and sp["id"] not in missing_specs:
                missing_specs[sp["id"]] = sp

    if missing_specs:
        fetched = env.extract_op_feats(list(missing_specs.values()))
        for oid, fvec in fetched.items():
            ext_op_feats[oid] = np.array(fvec, dtype=np.float32)

    examples = []
    for rec in manifest.get("verified", []):
        sid = rec.get("stageId")
        if sid not in train_stages or sid not in stage_ctx:
            continue
        deck_ids = list(dict.fromkeys(sp["id"] for sp in rec.get("deckSpecs", [])))
        if len(deck_ids) < 3 or len(deck_ids) > N_SLOTS:
            continue
        if any(oid in unseen_op_ids for oid in deck_ids):
            continue
        if not all(oid in ext_op_feats for oid in deck_ids):
            continue
        examples.append((sid, deck_ids))

    print(f"\n=== STAGE 2A: ORDER-INVARIANT SET-BC ({len(examples)} clean 3..8-op copilots, {len(ext_op_feats)} unique ops x {epochs} epochs) ===", flush=True)
    if not examples:
        print("WARNING: 0 valid Set-BC examples found, skipping Stage 2A!", flush=True)
        return

    use_amp = device.type == "cuda"
    rng = np.random.default_rng(42)
    draft_params = [p for p in policy.draft_head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(draft_params, lr=lr, weight_decay=1e-4, eps=1e-5)
    distractor_pool = list(ext_op_feats.keys())
    M_max = min(64, max(len(op_meta_train), 56))

    policy.eval()  # keep frozen combat backbone deterministic
    policy.draft_head.train()

    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(examples))
        losses, top1_hits = [], []
        frac = (ep - 1) / max(1, epochs)
        for pg in opt.param_groups:
            pg["lr"] = lr * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * frac)))

        for s in range(0, len(examples), batch_size):
            batch_ids = perm[s : s + batch_size]
            if len(batch_ids) < 2:
                continue
            B = len(batch_ids)
            g_arr = np.zeros((B, GRID_CH, H_PAD, W_PAD), dtype=np.float32)
            p_arr = np.zeros((B, STAGE_PREVIEW_DIM), dtype=np.float32)
            cf_arr = np.zeros((B, M_max, OP_STATIC_DIM + DRAFT_PERF_DIM), dtype=np.float32)
            cv_arr = np.zeros((B, M_max), dtype=np.float32)
            gold_seqs = []

            for bi, idx in enumerate(batch_ids):
                sid, gold_oids = examples[idx]
                sc = stage_ctx[sid]
                g_arr[bi] = sc["grid0"]
                p_arr[bi] = sc["preview"]
                # Construct Box B = S* U distractors (50% tight constrained boxes M in [10..20]!)
                M_target = int(rng.integers(max(len(gold_oids) + 4, 10), min(21, M_max + 1))) if rng.random() < 0.5 else int(rng.integers(min(20, M_max), M_max + 1))
                gold_set = set(gold_oids)
                distractors = [oid for oid in distractor_pool if oid not in gold_set]
                n_dist = max(0, min(len(distractors), M_target - len(gold_oids)))
                dist_pick = rng.choice(distractors, size=n_dist, replace=False).tolist() if n_dist > 0 else []
                box = list(gold_oids) + dist_pick
                rng.shuffle(box)
                for pos, oid in enumerate(box):
                    cf_arr[bi, pos, :OP_STATIC_DIM] = ext_op_feats[oid]
                    cv_arr[bi, pos] = 1.0
                pos_map = {oid: pos for pos, oid in enumerate(box)}
                g_pos = [pos_map[oid] for oid in gold_oids]
                rng.shuffle(g_pos)  # random order -> pure order-invariant Set-BC!
                gold_seqs.append(g_pos)

            g_t = torch.from_numpy(g_arr).to(device)
            p_t = torch.from_numpy(p_arr).to(device)
            cf_t = torch.from_numpy(cf_arr).to(device)
            cv_t = torch.from_numpy(cv_arr).to(device)
            max_k = max(len(x) for x in gold_seqs)
            b_idx = torch.arange(B, device=device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                h_cand, ctx_tokens = policy.draft_encode(g_t, p_t, cf_t, cv_t)
                avail = cv_t.clone()
                sel_embs = torch.zeros((B, max_k, policy.d_model), device=device, dtype=h_cand.dtype)
                sel_valid = torch.zeros((B, max_k), device=device, dtype=h_cand.dtype)

                step_losses = []
                for k in range(max_k):
                    logits = policy.draft_step(h_cand, ctx_tokens, sel_embs, sel_valid, avail)
                    log_probs = F.log_softmax(logits.float(), dim=-1)
                    # Exact Set-Marginal NLL: logsumexp over ALL remaining gold ops!
                    rem_gold_mask = torch.zeros((B, M_max), device=device, dtype=torch.bool)
                    active_b = torch.zeros(B, device=device, dtype=torch.bool)
                    chosen_k = torch.zeros(B, device=device, dtype=torch.long)
                    for bi, gseq in enumerate(gold_seqs):
                        if k < len(gseq):
                            active_b[bi] = True
                            chosen_k[bi] = gseq[k]
                            for gp in gseq[k:]:
                                rem_gold_mask[bi, gp] = True
                    if active_b.any():
                        gold_lp = torch.where(rem_gold_mask, log_probs, torch.full_like(log_probs, -1e9))
                        set_nll = -torch.logsumexp(gold_lp[active_b], dim=-1)
                        step_losses.append(set_nll.mean())
                        with torch.no_grad():
                            pred = logits[active_b].argmax(dim=-1)
                            hits = rem_gold_mask[active_b].gather(1, pred.unsqueeze(1)).squeeze(1).float().mean().item()
                            top1_hits.append(hits)
                    sel_embs = sel_embs.clone()
                    sel_embs[:, k] = torch.where(active_b.view(B, 1), h_cand[b_idx, chosen_k], sel_embs[:, k])
                    sel_valid = sel_valid.clone()
                    sel_valid[:, k] = active_b.to(sel_valid.dtype)
                    avail = avail.clone()
                    avail[b_idx[active_b], chosen_k[active_b]] = 0.0

                loss = torch.stack(step_losses).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(draft_params, 1.0)
            opt.step()
            losses.append(float(loss.item()))

        if ep % 5 == 0 or ep == 1 or ep == epochs:
            print(f"  [Set-BC ep {ep:2d}/{epochs}] loss={np.mean(losses):.3f} | set_top1_acc={np.mean(top1_hits)*100:5.1f}%", flush=True)

    torch.save(policy.state_dict(), os.path.join(out_dir, "draft_setbc.pt"))
    print("=== STAGE 2A SET-BC COMPLETE ===", flush=True)


def run_3tier_eval(
    eval_env: AueVecEnvV7,
    policy: CommanderV7Policy,
    stage_ids: list[str],
    device: torch.device,
    amp_dtype: torch.dtype,
    label: str = "POOL",
):
    """3-Tier (+ Tier 2.5 control) Blind Eval on 16 unseen stages:
    Tier 1 (Fixed) vs Tier 2 (Try-1 Self-Draft) vs Tier 2.5 (Same Squad + Try-2 Event Bank) vs Tier 3 (Try-2 Re-Draft + Event Bank).
    """
    policy.eval()
    ctx_cache = build_stage_context_cache(eval_env, stage_ids)
    t1_list, t2_list, t25_list, t3_list = [], [], [], []
    use_amp = device.type == "cuda"

    def run_episode(spec: dict):
        obs = eval_env.reset(domain_rand=False, stage_id=spec["stage_id"], specs=[spec])
        h_mem = policy.init_memory(1, device)
        ep_ret, done, last_info = 0.0, False, None
        while not done:
            act, _, _, h_mem = policy.act_step(obs_to_torch(obs, device), h_mem=h_mem, deterministic=True)
            obs, rew, dones, infos = eval_env.step(act.cpu().numpy(), auto_reset=False, domain_rand=False, stage_id=spec["stage_id"])
            ep_ret += float(rew[0]); done = bool(dones[0]); last_info = infos
        return {
            "win": int(last_info["win"][0]),
            "3s": int(last_info["three_star"][0]),
            "kr": float(last_info["kills_ratio"][0]),
            "ret": ep_ret,
        }

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        for sid in stage_ids:
            sc = ctx_cache[sid]
            s_seed = stage_eval_seed(sid)
            M = len(sc["op_ids"])
            n_pick = min(N_SLOTS, M)

            # Tier 1: Fixed balanced squad
            r1 = run_episode({"stage_id": sid, "domain_rand": False, "seed": s_seed})
            t1_list.append(r1)

            # Tier 2: Try-1 Self-Draft from full pool
            g_t = torch.from_numpy(sc["grid0"]).unsqueeze(0).to(device)
            p_t = torch.from_numpy(sc["preview"]).unsqueeze(0).to(device)
            cf = np.zeros((1, M, OP_STATIC_DIM + DRAFT_PERF_DIM), dtype=np.float32)
            cf[0, :, :OP_STATIC_DIM] = sc["op_feats"]
            cv_t = torch.ones((1, M), device=device)
            picks2, _, _ = rollout_draft_batch(policy, g_t, p_t, torch.from_numpy(cf).to(device), cv_t, deterministic=True, n_picks=n_pick)
            sq2 = [sc["op_ids"][int(i)] for i in picks2[0].cpu().tolist()]
            r2 = run_episode({"stage_id": sid, "domain_rand": False, "seed": s_seed, "squad_ids": sq2})
            t2_list.append(r2)

            # Tier 2.5 (same Try-1 squad + Try-2 Event Bank) & Tier 3 (Try-2 Re-Draft + Event Bank)
            if r2["3s"] == 1:
                t25_list.append(r2)
                t3_list.append(r2)
            else:
                rep = eval_env.get_trial_report(0)
                t_info = rep["trial_info"]
                r25 = run_episode({"stage_id": sid, "domain_rand": False, "seed": s_seed, "squad_ids": sq2, "is_try2": True, "trial_info": t_info})
                t25_list.append(r25)

                perf_by_id = {x["id"]: x for x in rep["op_perf"]}
                cf3 = np.zeros((1, M, OP_STATIC_DIM + DRAFT_PERF_DIM), dtype=np.float32)
                cf3[0, :, :OP_STATIC_DIM] = sc["op_feats"]
                for i, oid in enumerate(sc["op_ids"]):
                    if oid in perf_by_id:
                        pf = perf_by_id[oid]
                        cf3[0, i, OP_STATIC_DIM + 0] = 1.0  # was_in_try1
                        cf3[0, i, OP_STATIC_DIM + 1] = float(pf["deployed_ratio"])
                        cf3[0, i, OP_STATIC_DIM + 2] = float(pf["could_afford_unused"])
                        cf3[0, i, OP_STATIC_DIM + 3] = float(pf["died"])
                g3_t = torch.from_numpy(apply_fail_heatmap_to_grid0(sc["grid0"], t_info)).unsqueeze(0).to(device)
                ev_t = torch.tensor(t_info["evFeats"], dtype=torch.float32, device=device).view(1, N_EVENTS, EVENT_DIM)
                evt_t = torch.tensor(t_info["evTiles"], dtype=torch.int16, device=device).view(1, N_EVENTS)
                picks3, _, _ = rollout_draft_batch(policy, g3_t, p_t, torch.from_numpy(cf3).to(device), cv_t, events=ev_t, event_tiles=evt_t, deterministic=True, n_picks=n_pick)
                sq3 = [sc["op_ids"][int(i)] for i in picks3[0].cpu().tolist()]
                r3 = run_episode({"stage_id": sid, "domain_rand": False, "seed": s_seed, "squad_ids": sq3, "is_try2": True, "trial_info": t_info})
                t3_list.append(r3)

    def agg(lst):
        return {
            "win": round(float(np.mean([x["win"] for x in lst])), 3),
            "3s": round(float(np.mean([x["3s"] for x in lst])), 3),
            "kr": round(float(np.mean([x["kr"] for x in lst])), 3),
            "ret": round(float(np.mean([x["ret"] for x in lst])), 2),
        }
    res = {
        "tier1_fixed": agg(t1_list),
        "tier2_self_draft": agg(t2_list),
        "tier25_same_sq_try2": agg(t25_list),
        "tier3_try2_redraft": agg(t3_list),
    }
    print(
        f"  >>> [3-TIER {label} (16 blind)] "
        f"T1-Fixed: win={res['tier1_fixed']['win']*100:.0f}% 3*={res['tier1_fixed']['3s']*100:.0f}% ret={res['tier1_fixed']['ret']:+.2f} | "
        f"T2-Draft: win={res['tier2_self_draft']['win']*100:.0f}% 3*={res['tier2_self_draft']['3s']*100:.0f}% ret={res['tier2_self_draft']['ret']:+.2f} | "
        f"T2.5-SameSqT2: win={res['tier25_same_sq_try2']['win']*100:.0f}% ret={res['tier25_same_sq_try2']['ret']:+.2f} | "
        f"T3-ReDraft+Ev: win={res['tier3_try2_redraft']['win']*100:.0f}% 3*={res['tier3_try2_redraft']['3s']*100:.0f}% ret={res['tier3_try2_redraft']['ret']:+.2f}",
        flush=True,
    )
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aue", required=True)
    p.add_argument("--stages", required=True)
    p.add_argument("--ops", required=True)
    p.add_argument("--low-rarity-ops", default=None)
    p.add_argument("--verified-copilots", required=True)
    p.add_argument("--combat-ckpt", required=True, help="Trained V7.0b best_policy.pt")
    p.add_argument("--out", default="./out_v71_draft")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--envs-per-worker", type=int, default=6)  # 72 envs = 18 paired G=4 groups
    p.add_argument("--setbc-epochs", type=int, default=25)
    p.add_argument("--rloo-updates", type=int, default=40)
    p.add_argument("--groups-per-upd", type=int, default=36)  # 36 groups x 4 = 144 drafted rollouts per update!
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--kl-coef", type=float, default=0.03)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    all_stage_ids = list(json.load(open(args.stages)).keys())
    unseen_all = [s for s in ALL_UNSEEN_16 if s in all_stage_ids]
    train_stages = [s for s in all_stage_ids if s not in set(unseen_all)]
    all_ops = json.load(open(args.ops))
    train_ops = [o for o in all_ops if not o.get("unseen")]
    unseen_op_ids = {o["id"] for o in all_ops if o.get("unseen")}

    policy = CommanderV7Policy().to(device)
    policy.load_state_dict(torch.load(args.combat_ckpt, map_location=device, weights_only=True), strict=False)
    # Freeze 100% of Combat Backbone, train ONLY DraftHead!
    for pn, pr in policy.named_parameters():
        pr.requires_grad_(pn.startswith("draft_head."))
    n_dh = sum(x.numel() for x in policy.draft_head.parameters())
    print(f"V7.1 DRAFT INIT: loaded combat backbone from {args.combat_ckpt} | Trainable DraftHead={n_dh/1e6:.2f}M", flush=True)

    here = os.path.dirname(os.path.abspath(__file__))
    worker_js = os.path.join(here, "sim_worker_v7.mjs")
    env = AueVecEnvV7(worker_js, args.aue, args.stages, args.ops, train_stages, "train", args.workers, args.envs_per_worker, 30, 0.05, False, args.seed)
    assert env.num_envs % 4 == 0, "Total envs must be divisible by G=4!"
    n_groups_par = env.num_envs // 4

    stage_ctx = build_stage_context_cache(env, train_stages)
    n_ops_total = len(train_ops)

    # --- STAGE 2A: ORDER-INVARIANT SET-BC ---
    if args.setbc_epochs > 0:
        run_stage2a_set_bc(policy, env, stage_ctx, args.verified_copilots, set(train_stages), unseen_op_ids, train_ops, device, amp_dtype, epochs=args.setbc_epochs, out_dir=args.out)

    draft_anchor = copy.deepcopy(policy).eval()
    for pa in draft_anchor.parameters():
        pa.requires_grad_(False)

    # Eval envs for 3-Tier Blind Eval
    eval_t51 = AueVecEnvV7(worker_js, args.aue, args.stages, args.ops, unseen_all, "train", 1, 1, 30, 0.0, False, args.seed + 1001)
    eval_2x0 = AueVecEnvV7(worker_js, args.aue, args.stages, args.ops, unseen_all, "unseen", 1, 1, 30, 0.0, False, args.seed + 2002)
    eval_low = AueVecEnvV7(worker_js, args.aue, args.stages, args.low_rarity_ops, unseen_all, "all", 1, 1, 30, 0.0, False, args.seed + 3003) if (args.low_rarity_ops and os.path.exists(args.low_rarity_ops)) else None

    history = []
    # Baseline 3-Tier Eval after Set-BC (upd 0)
    ev0 = {
        "upd": 0, "phase": "set_bc",
        "train51": run_3tier_eval(eval_t51, policy, unseen_all, device, amp_dtype, "Train-51"),
        "unseen2x0": run_3tier_eval(eval_2x0, policy, unseen_all, device, amp_dtype, "2x0-16"),
        "low_rarity": run_3tier_eval(eval_low, policy, unseen_all, device, amp_dtype, "LOW3-4*") if eval_low else None,
    }
    history.append(ev0)
    json.dump(history, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)

    # --- STAGE 2B: SYNC-SLOT-REFILL PAIRED G=4 RLOO ---
    draft_params = [x for x in policy.draft_head.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(draft_params, lr=args.lr, weight_decay=1e-4, eps=1e-5)
    running_adv_var = 1.0
    failed_try1_pool = deque(maxlen=64)  # bounded FIFO ring of (sid, box_idx, trial_info, op_perf) for paired Try-2 Re-Draft!
    best_eval_score = (
        ev0["train51"]["tier2_self_draft"]["ret"] + ev0["train51"]["tier3_try2_redraft"]["ret"]
        + 4.0 * (ev0["train51"]["tier2_self_draft"]["win"] + ev0["train51"]["tier3_try2_redraft"]["win"])
    )
    torch.save(policy.state_dict(), os.path.join(args.out, "best_v71_policy.pt"))

    def spawn_group_specs(g_idx: int):
        """Sample a paired G=4 group (same stage, same box, same seed; 35% Try-2 adaptive Re-Draft when pool has failures)."""
        use_try2 = (len(failed_try1_pool) > 0) and (rng.random() < 0.35)
        if use_try2:
            pick_pos = int(rng.integers(len(failed_try1_pool)))
            failed_try1_pool.rotate(-pick_pos)
            sid, box_idx, t_info, perf_by_id = failed_try1_pool.popleft()
        else:
            sid = train_stages[int(rng.integers(len(train_stages)))]
            box_idx = sample_box_indices(n_ops_total, train_ops, stage_ctx[sid], constrained=(rng.random() < 0.50), rng=rng)
            t_info, perf_by_id = None, {}

        sc = stage_ctx[sid]
        g0_use = apply_fail_heatmap_to_grid0(sc["grid0"], t_info)
        g_t = torch.from_numpy(g0_use).unsqueeze(0).expand(4, -1, -1, -1).to(device)
        p_t = torch.from_numpy(sc["preview"]).unsqueeze(0).expand(4, -1).to(device)
        cf_np = np.zeros((4, n_ops_total, OP_STATIC_DIM + DRAFT_PERF_DIM), dtype=np.float32)
        cv_np = np.zeros((4, n_ops_total), dtype=np.float32)
        for pos, oi in enumerate(box_idx):
            cf_np[:, pos, :OP_STATIC_DIM] = sc["op_feats"][oi]
            cv_np[:, pos] = 1.0
            oid = sc["op_ids"][oi]
            if oid in perf_by_id:
                pf = perf_by_id[oid]
                cf_np[:, pos, OP_STATIC_DIM + 0] = 1.0
                cf_np[:, pos, OP_STATIC_DIM + 1] = float(pf["deployed_ratio"])
                cf_np[:, pos, OP_STATIC_DIM + 2] = float(pf["could_afford_unused"])
                cf_np[:, pos, OP_STATIC_DIM + 3] = float(pf["died"])

        ev_t = evt_t = None
        if t_info is not None:
            ev_t = torch.tensor(t_info["evFeats"], dtype=torch.float32, device=device).view(1, N_EVENTS, EVENT_DIM).expand(4, -1, -1)
            evt_t = torch.tensor(t_info["evTiles"], dtype=torch.int16, device=device).view(1, N_EVENTS).expand(4, -1)

        policy.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            picked, old_lps, _ = rollout_draft_batch(
                policy, g_t, p_t, torch.from_numpy(cf_np).to(device), torch.from_numpy(cv_np).to(device),
                events=ev_t, event_tiles=evt_t, deterministic=False, n_picks=N_SLOTS,
            )

        seed_g = int(rng.integers(1, 2_000_000_000))
        specs = []
        for gi in range(4):
            sq_ids = [sc["op_ids"][int(box_idx[pos])] for pos in picked[gi].cpu().tolist()]
            sp = {"stage_id": sid, "squad_ids": sq_ids, "seed": seed_g, "domain_rand": True}
            if t_info is not None:
                sp["is_try2"] = True
                sp["trial_info"] = t_info
            specs.append(sp)

        meta = {
            "sid": sid, "box_idx": box_idx, "is_try2": (t_info is not None),
            "g0": g0_use, "cf0": cf_np[0], "cv0": cv_np[0],
            "ev0": np.array(t_info["evFeats"], dtype=np.float32).reshape(N_EVENTS, EVENT_DIM) if t_info else np.zeros((N_EVENTS, EVENT_DIM), dtype=np.float32),
            "evt0": np.array(t_info["evTiles"], dtype=np.int16) if t_info else np.zeros((N_EVENTS,), dtype=np.int16),
            "picked": picked.cpu().numpy(),
            "old_lps": old_lps.float().cpu().numpy(),
            "done": [False] * 4,
            "scores": [0.0] * 4,
            "wins": [0] * 4,
            "three_stars": [0] * 4,
            "harvested_try1": False,
        }
        return specs, meta

    print(f"\n=== STAGE 2B: SYNC-SLOT-REFILL PAIRED G=4 RLOO ({args.rloo_updates} upd x {args.groups_per_upd} groups, N={env.num_envs} envs) ===", flush=True)
    init_specs, active_groups = [], []
    for gi in range(n_groups_par):
        sps, gm = spawn_group_specs(gi)
        init_specs.extend(sps)
        active_groups.append(gm)

    obs = env.reset(domain_rand=True, specs=init_specs)
    h_mem = policy.init_memory(env.num_envs, device)

    for upd in range(1, args.rloo_updates + 1):
        t0 = time.time()
        completed_groups = []

        # Synchronous Slot-Refill rollout loop until we gather `groups_per_upd` finished G=4 groups!
        while len(completed_groups) < args.groups_per_upd:
            policy.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                act, _, _, h_next = policy.act_step(obs_to_torch(obs, device), h_mem=h_mem, deterministic=True)
            act_np = act.cpu().numpy()
            # Frozen waiting slots do NOOP until all 4 in their group finish
            for gi, gm in enumerate(active_groups):
                for mi in range(4):
                    if gm["done"][mi]:
                        act_np[gi * 4 + mi] = [0, 0, 0, 0]

            obs, rew, dones, infos = env.step(act_np, auto_reset=False, domain_rand=True)
            keep_t = torch.from_numpy((1.0 - dones.astype(np.float32))).to(device).view(env.num_envs, 1, 1)
            h_mem = h_next * keep_t

            refill_specs = [None] * env.num_envs
            any_refill = False
            for gi, gm in enumerate(active_groups):
                for mi in range(4):
                    ei = gi * 4 + mi
                    if not gm["done"][mi] and dones[ei]:
                        gm["done"][mi] = True
                        w_i = int(infos["win"][ei] > 0.5)
                        ts_i = int(infos["three_star"][ei] > 0.5)
                        gm["wins"][mi] = w_i
                        gm["three_stars"][mi] = ts_i
                        gm["scores"][mi] = float(infos["trial_ret"][ei]) + 4.0 * w_i + 4.0 * ts_i
                        # Harvest at most 1 failed Try-1 report per G=4 group for paired Try-2 Re-Draft training!
                        if (not gm["is_try2"]) and (not gm["harvested_try1"]) and (ts_i == 0) and (float(infos["kills_ratio"][ei]) >= 0.20):
                            gm["harvested_try1"] = True
                            rep = env.get_trial_report(ei)
                            failed_try1_pool.append((gm["sid"], gm["box_idx"], rep["trial_info"], {x["id"]: x for x in rep["op_perf"]}))

                if all(gm["done"]):
                    completed_groups.append(gm)
                    sps, new_gm = spawn_group_specs(gi)
                    active_groups[gi] = new_gm
                    for mi in range(4):
                        refill_specs[gi * 4 + mi] = sps[mi]
                        h_mem[gi * 4 + mi].zero_()
                    any_refill = True

            if any_refill:
                # Dedicated cmd="reset_slots": resets ONLY refilled slots without stepping ANY running or waiting env!
                obs = env.reset_slots(refill_specs, domain_rand=True)

        t_sim = time.time() - t0

        # Compute Paired G=4 RLOO advantages with global running std!
        all_advs = []
        for gm in completed_groups:
            sc_arr = np.array(gm["scores"], dtype=np.float32)
            # Leave-one-out baseline: A_i = R_i - mean_{j!=i}(R_j) = (4/3) * (R_i - mean(R))
            loo = (sc_arr - sc_arr.mean()) * (4.0 / 3.0)
            gm["advs"] = loo
            all_advs.append(loo)
        flat_adv = np.concatenate(all_advs)
        running_adv_var = 0.90 * running_adv_var + 0.10 * float(np.var(flat_adv) + 1e-6)
        adv_std = float(np.sqrt(max(running_adv_var, 1e-4)))

        # Build training tensors [B_tot = groups * 4, ...]
        B_tot = len(completed_groups) * 4
        g_b = np.stack([gm["g0"] for gm in completed_groups for _ in range(4)], axis=0)
        p_b = np.stack([stage_ctx[gm["sid"]]["preview"] for gm in completed_groups for _ in range(4)], axis=0)
        cf_b = np.stack([gm["cf0"] for gm in completed_groups for _ in range(4)], axis=0)
        cv_b = np.stack([gm["cv0"] for gm in completed_groups for _ in range(4)], axis=0)
        ev_b = np.stack([gm["ev0"] for gm in completed_groups for _ in range(4)], axis=0)
        evt_b = np.stack([gm["evt0"] for gm in completed_groups for _ in range(4)], axis=0)
        t1_mask_b = np.array([0.0 if gm["is_try2"] else 1.0 for gm in completed_groups for _ in range(4)], dtype=np.float32)
        pk_b = np.concatenate([gm["picked"] for gm in completed_groups], axis=0)
        olp_b = np.concatenate([gm["old_lps"] for gm in completed_groups], axis=0)
        adv_b = np.clip(flat_adv / adv_std, -3.0, 3.0)

        g_t = torch.from_numpy(g_b).to(device)
        p_t = torch.from_numpy(p_b).to(device)
        cf_t = torch.from_numpy(cf_b).to(device)
        cv_t = torch.from_numpy(cv_b).to(device)
        ev_t = torch.from_numpy(ev_b).to(device)
        evt_t = torch.from_numpy(evt_b).to(device)
        t1_mask_t = torch.from_numpy(t1_mask_b).to(device).unsqueeze(1)  # [B_tot, 1]
        pk_t = torch.from_numpy(pk_b).long().to(device)
        olp_t = torch.from_numpy(olp_b).to(device)
        adv_t = torch.from_numpy(adv_b).to(device).unsqueeze(1)  # [B_tot, 1]

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _, _, anc_logits_all = eval_draft_batch(draft_anchor, g_t, p_t, cf_t, cv_t, pk_t, events=ev_t, event_tiles=evt_t)

        t1 = time.time()
        policy.draft_head.train()
        pg_losses, kl_vals, ent_vals = [], [], []
        idx_perm = np.arange(B_tot)
        mb_sz = 32
        for _ in range(3):
            rng.shuffle(idx_perm)
            for s in range(0, B_tot, mb_sz):
                mb = idx_perm[s : s + mb_sz]
                if len(mb) < 2:
                    continue
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    new_lps, ents, cur_logits = eval_draft_batch(
                        policy, g_t[mb], p_t[mb], cf_t[mb], cv_t[mb], pk_t[mb], events=ev_t[mb], event_tiles=evt_t[mb]
                    )
                    log_r = new_lps - olp_t[mb]
                    ratio = log_r.exp()
                    pg = torch.max(-adv_t[mb] * ratio, -adv_t[mb] * torch.clamp(ratio, 0.8, 1.2)).mean()
                    # Reverse KL to Stage 2A Set-BC anchor ONLY on Try-1 samples (Set-BC anchor never saw Try-2 Event Bank/op_perf!)
                    lp = F.log_softmax(cur_logits.float(), dim=-1)
                    lq = F.log_softmax(anc_logits_all[mb].float(), dim=-1)
                    p_cur = lp.exp()
                    kl_step = torch.where(p_cur > 1e-8, p_cur * (lp - lq), torch.zeros_like(p_cur)).sum(dim=-1)
                    kl_w = t1_mask_t[mb].expand_as(kl_step)
                    kl_anc = (kl_step * kl_w).sum() / kl_w.sum().clamp(min=1.0)
                    loss = pg + args.kl_coef * kl_anc - 0.01 * ents.mean()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(draft_params, 1.0)
                opt.step()
                pg_losses.append(float(pg.item())); kl_vals.append(float(kl_anc.item())); ent_vals.append(float(ents.mean().item()))

        mean_w = float(np.mean([w for gm in completed_groups for w in gm["wins"]]))
        mean_3s = float(np.mean([x for gm in completed_groups for x in gm["three_stars"]]))
        mean_sc = float(np.mean([x for gm in completed_groups for x in gm["scores"]]))
        t2_cnt = sum(1 for gm in completed_groups if gm["is_try2"])
        print(
            f"[V7.1-RLOO] upd {upd:2d}/{args.rloo_updates} (sim={t_sim:.1f}s opt={time.time()-t1:.1f}s t2={t2_cnt}/{len(completed_groups)}) | "
            f"win={mean_w*100:5.1f}% 3*={mean_3s*100:5.1f}% score={mean_sc:+6.2f} | pg={np.mean(pg_losses):+.4f} kl={np.mean(kl_vals):.3f} ent={np.mean(ent_vals):.3f}",
            flush=True,
        )

        if upd % args.eval_every == 0 or upd == args.rloo_updates:
            ev = {
                "upd": upd, "phase": "rloo",
                "train51": run_3tier_eval(eval_t51, policy, unseen_all, device, amp_dtype, "Train-51"),
                "unseen2x0": run_3tier_eval(eval_2x0, policy, unseen_all, device, amp_dtype, "2x0-16"),
                "low_rarity": run_3tier_eval(eval_low, policy, unseen_all, device, amp_dtype, "LOW3-4*") if eval_low else None,
            }
            history.append(ev)
            json.dump(history, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
            torch.save(policy.state_dict(), os.path.join(args.out, f"v71_policy_upd{upd}.pt"))
            ev_score = (
                ev["train51"]["tier2_self_draft"]["ret"] + ev["train51"]["tier3_try2_redraft"]["ret"]
                + 4.0 * (ev["train51"]["tier2_self_draft"]["win"] + ev["train51"]["tier3_try2_redraft"]["win"])
            )
            if ev_score > best_eval_score:
                best_eval_score = ev_score
                torch.save(policy.state_dict(), os.path.join(args.out, "best_v71_policy.pt"))
                print(f"  >>> [V7.1] New best_v71_policy.pt saved (score={ev_score:+.2f})", flush=True)

    env.close(); eval_t51.close(); eval_2x0.close()
    if eval_low:
        eval_low.close()
    print("STAGE 3 (V7.1 DRAFTER) COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
