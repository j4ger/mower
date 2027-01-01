"""V12.0 Standalone 3-Tier Fair Evaluation Ladder — 100% Real Official Stages ONLY!

Evaluates any V12 checkpoint on `ALL_UNSEEN_16` (`U-V4(8) + U-NEW(8)`) across:
  - Baseline: Longitudinal `T1-Fixed` (default fixed 12-op squad on real unseen stages).
  - Tier 1a (Primary Headline): Rarity-Budget 24-op Box
      (max 2x6* excluding T0 powercreep `{char_1035_wisdel, char_4133_logos, char_2025_shu,
      char_4145_ulpia, char_4138_narant, char_1028_texas2, char_1029_yato2}`, 4x5*, rest 3*-4*,
      ALL normalized to `E2-30 Pot1 SL7`), averaged over `n_seeds=3` fixed box seeds/stage,
      `DraftSkillHeadV12` picks 12 ops + skills (`K=1` single-shot AND `K=2` Practice-EventBank re-draft + combat!).
  - Tier 1b: Unrestricted 24-op Box (`E2-30 Pot1 SL7`, `K=1` & `K=2`, `n_seeds=3`).
  - Tier 2 (Tactical Purity): Full 3*-4* pool free draft (`E2-30 Pot1 SL7`, `K=1` & `K=2`).
  - Tier 3 (`2x0` Balanced Double-Zero-Shot): 24 balanced unseen ops (`E2-30 Pot1 SL7`, `K=1` & `K=2`)
      + optional legacy 16-op E1 stress test (`--legacy-ops`).

Passes `cand_range_grid` (`[B, M, 3, 2, 9, 11]` uint8) and `cand_role_cov` (`[B, M, 3, 10]` float32)
throughout K=1 and K=2 drafting, with `pbrs_scale=0.80` and `op_remix_prob=0.0`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from draft_skill_v12 import (
    N_SLOTS,
    N_EVENTS,
    EVENT_DIM,
    DRAFT_PERF_DIM,
    extract_role_cov_vec,
)
from model_v12 import CommanderV12Policy, build_v12_policy
from symmetry_v12 import (
    stage_to_global_1based,
    encode_sym_stage_idx,
    build_klein4_pair_bias_table,
)
from vec_env_v12 import AueVecEnvV12
from async_appo_v12 import strip_orig_mod_prefix
from train_v12 import (
    UNSEEN_V4_8,
    UNSEEN_NEW_8,
    ALL_UNSEEN_16,
    T0_POWERCREEP_IDS,
    load_op_rarities,
    infer_rarities_from_ops,
    sample_rarity_budget_box_mask,
    sample_unrestricted_box_mask,
    stage_eval_seed,
    obs_to_torch,
    eval_suite_v12,
    split_eval_suite_metrics,
    _build_draft_perf_from_report,
)


def _ensure_ctx(env: AueVecEnvV12, ctx_cache: dict[tuple[str, bool], dict], sid: str) -> dict:
    key = (sid, bool(getattr(env, "eval_e2_30", False)))
    if key not in ctx_cache:
        ctx = env.get_stage_draft_context(sid)
        ctx["role_cov_by_skill"] = extract_role_cov_vec(
            torch.from_numpy(ctx["op_static_by_skill"])
        ).numpy()
        ctx_cache[key] = ctx
    return ctx_cache[key]


@torch.no_grad()
def _draft_and_eval_k1_k2(
    eval_env: AueVecEnvV12,
    policy: CommanderV12Policy,
    stage_to_global_sym0: dict[str, int],
    ctx_cache: dict[tuple[str, bool], dict],
    items: list[tuple[str, int, np.ndarray]],
    device: torch.device,
    amp_dtype: torch.dtype,
    max_combat_steps: int = 320,
) -> dict:
    """Run vectorized K=1 (single-shot) AND K=2 (Practice-EventBank re-draft + combat) on `(sid, seed_i, cand_mask)` items."""
    policy.eval()
    use_amp = device.type == "cuda"
    obs_dt = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32
    B = eval_env.num_envs

    k1_records = []
    k2_records = []
    t2_fail_convs = []

    def _run_combat_batch(specs: list[dict], n_real: int):
        obs = eval_env.reset(domain_rand=False, specs=specs)
        h_mem = policy.init_memory(B, device)
        ep_rets = np.zeros(B, dtype=np.float64)
        done_f = np.zeros(B, dtype=bool)
        done_f[n_real:] = True
        out_res = [None] * n_real
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            for _ in range(max_combat_steps):
                if done_f[:n_real].all():
                    break
                obs_t = obs_to_torch(obs, device, float_dtype=obs_dt)
                act, _, _, h_next = policy.act_step(obs_t, h_mem=h_mem, deterministic=True)
                act_np = act.cpu().numpy()
                if done_f.any():
                    act_np[done_f] = 0
                obs, rew, dones, infos = eval_env.step(act_np, auto_reset=False, domain_rand=False)
                h_mem = h_next
                for i in range(n_real):
                    if not done_f[i]:
                        ep_rets[i] += float(rew[i])
                        if dones[i]:
                            done_f[i] = True
                            out_res[i] = {
                                "win": int(infos["win"][i] > 0.5),
                                "three_star": int(infos["three_star"][i] > 0.5),
                                "kills_ratio": round(float(infos["kills_ratio"][i]), 3),
                                "leaks": int(infos["leaks"][i]),
                                "ret": round(float(ep_rets[i]), 2),
                            }
        for i in range(n_real):
            if out_res[i] is None:
                out_res[i] = {
                    "win": 0, "three_star": 0, "kills_ratio": 0.0,
                    "leaks": 99, "ret": round(float(ep_rets[i]), 2),
                }
        return out_res

    for start in range(0, len(items), B):
        batch = items[start : start + B]
        n_real = len(batch)
        batch_ctxs = [_ensure_ctx(eval_env, ctx_cache, sid) for sid, _, _ in batch]

        M = len(batch_ctxs[0]["op_ids"])
        g0_b = torch.stack([torch.from_numpy(c["grid"]) for c in batch_ctxs], dim=0).to(device=device, dtype=obs_dt)
        pv_b = torch.stack([torch.from_numpy(c["stage_preview"]) for c in batch_ctxs], dim=0).to(device=device, dtype=obs_dt)
        os_b = torch.stack([torch.from_numpy(c["op_static"]) for c in batch_ctxs], dim=0).to(device=device, dtype=obs_dt)
        cf_b = torch.cat([os_b, torch.zeros((n_real, M, DRAFT_PERF_DIM), device=device, dtype=obs_dt)], dim=-1)
        cv_b = torch.stack([torch.from_numpy(cm) for _, _, cm in batch], dim=0).to(device=device, dtype=obs_dt)
        sf_b = torch.stack([torch.from_numpy(c["skill_feats"]) for c in batch_ctxs], dim=0).to(device=device, dtype=obs_dt)
        sm_b = torch.stack([torch.from_numpy(c["skill_mask"]) for c in batch_ctxs], dim=0).to(device=device, dtype=obs_dt)
        rg_b = torch.stack([torch.from_numpy(c["range_grids"]) for c in batch_ctxs], dim=0).to(device=device, dtype=torch.uint8)
        rc_b = torch.stack([torch.from_numpy(c["role_cov_by_skill"]) for c in batch_ctxs], dim=0).to(device=device, dtype=torch.float32)
        si_b = torch.tensor([stage_to_global_sym0[sid] for sid, _, _ in batch], device=device, dtype=torch.int32)
        n_pick = min(N_SLOTS, max(1, int(cv_b.sum(dim=-1).min().item())))

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            h_g, gv, _ = policy.encode_grid_only(g0_b, stage_idx=si_b)
            hc, hs, ct = policy.draft_head.encode_context_with_skills(
                h_g, gv, pv_b, cf_b, cv_b, sf_b, sm_b, cand_range_grid=rg_b
            )
            d1 = policy.draft_head.draft_squad(
                hc, hs, ct, cv_b, sm_b, n_slots=n_pick, deterministic=True, cand_role_cov=rc_b
            )
        op1_np = d1["op_idx"].cpu().numpy()
        sk1_np = d1["skill_idx"].cpu().numpy()

        specs1 = []
        for i, (sid, seed_i, _) in enumerate(batch):
            oids = batch_ctxs[i]["op_ids"]
            specs1.append({
                "stage_id": sid,
                "squad_ids": [oids[int(oi)] for oi in op1_np[i]],
                "squad_skills": [int(si) for si in sk1_np[i]],
                "strict_skills": True,
                "domain_rand": False,
                "seed": stage_eval_seed(sid) + seed_i * 1009,
            })
        while len(specs1) < B:
            specs1.append(specs1[0])

        res1 = _run_combat_batch(specs1, n_real)

        fail_local = [i for i in range(n_real) if res1[i]["three_star"] == 0]
        res2_map: dict[int, dict] = {}
        if fail_local:
            reps = eval_env.get_last_trial_reports(fail_local, live=True)
            n_f = len(fail_local)
            f_sids = [batch[i][0] for i in fail_local]
            f_ctxs = [_ensure_ctx(eval_env, ctx_cache, s) for s in f_sids]
            oid_to_idx = {oid: j for j, oid in enumerate(f_ctxs[0]["op_ids"])}

            ev_f_l, ev_t_l, dp_l = [], [], []
            for rep in reps:
                ev_f_l.append(torch.from_numpy(np.asarray(rep.get("ev_feats", np.zeros((N_EVENTS, EVENT_DIM))), dtype=np.float32).reshape(N_EVENTS, EVENT_DIM)))
                ev_t_l.append(torch.from_numpy(np.asarray(rep.get("ev_tiles", np.zeros((N_EVENTS,))), dtype=np.int16).reshape(N_EVENTS)))
                dp_l.append(torch.from_numpy(_build_draft_perf_from_report(rep, oid_to_idx, M)))

            g2 = torch.stack([torch.from_numpy(c["grid"]) for c in f_ctxs], dim=0).to(device=device, dtype=obs_dt)
            p2 = torch.stack([torch.from_numpy(c["stage_preview"]) for c in f_ctxs], dim=0).to(device=device, dtype=obs_dt)
            os2 = torch.stack([torch.from_numpy(c["op_static"]) for c in f_ctxs], dim=0).to(device=device, dtype=obs_dt)
            dp2 = torch.stack(dp_l, dim=0).to(device=device, dtype=obs_dt)
            cf2 = torch.cat([os2, dp2], dim=-1)
            cv2 = torch.stack([torch.from_numpy(batch[i][2]) for i in fail_local], dim=0).to(device=device, dtype=obs_dt)
            sf2 = torch.stack([torch.from_numpy(c["skill_feats"]) for c in f_ctxs], dim=0).to(device=device, dtype=obs_dt)
            sm2 = torch.stack([torch.from_numpy(c["skill_mask"]) for c in f_ctxs], dim=0).to(device=device, dtype=obs_dt)
            rg2 = torch.stack([torch.from_numpy(c["range_grids"]) for c in f_ctxs], dim=0).to(device=device, dtype=torch.uint8)
            rc2 = torch.stack([torch.from_numpy(c["role_cov_by_skill"]) for c in f_ctxs], dim=0).to(device=device, dtype=torch.float32)
            evf2 = torch.stack(ev_f_l, dim=0).to(device=device, dtype=obs_dt)
            evt2 = torch.stack(ev_t_l, dim=0).to(device=device, dtype=torch.int16)
            si2 = torch.tensor([stage_to_global_sym0[s] for s in f_sids], device=device, dtype=torch.int32)
            n_pick2 = min(N_SLOTS, max(1, int(cv2.sum(dim=-1).min().item())))

            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                hg2, gv2, tpos2 = policy.encode_grid_only(g2, stage_idx=si2)
                t_zero = torch.zeros((n_f,), device=device, dtype=hg2.dtype)
                hev2, sev2, hevon2 = policy.encode_events(evf2, evt2, t_zero, tpos2)
                hc2, hs2, ct2 = policy.draft_head.encode_context_with_skills(
                    hg2, gv2, p2, cf2, cv2, sf2, sm2,
                    cand_range_grid=rg2,
                    h_ev=hev2, safe_ev_valid=sev2, has_ev=hevon2,
                )
                d2 = policy.draft_head.draft_squad(
                    hc2, hs2, ct2, cv2, sm2, n_slots=n_pick2, deterministic=True, cand_role_cov=rc2
                )
            op2_np = d2["op_idx"].cpu().numpy()
            sk2_np = d2["skill_idx"].cpu().numpy()

            specs2 = []
            for j, loc_i in enumerate(fail_local):
                sid, seed_i, _ = batch[loc_i]
                oids = f_ctxs[j]["op_ids"]
                specs2.append({
                    "stage_id": sid,
                    "squad_ids": [oids[int(oi)] for oi in op2_np[j]],
                    "squad_skills": [int(si) for si in sk2_np[j]],
                    "strict_skills": True,
                    "domain_rand": False,
                    "is_try2": True,
                    "trial_info": reps[j].get("trial_info"),
                    "seed": stage_eval_seed(sid) + seed_i * 1009,
                })
            while len(specs2) < B:
                specs2.append(specs2[0])
            res2 = _run_combat_batch(specs2, n_f)
            for j, loc_i in enumerate(fail_local):
                res2_map[loc_i] = res2[j]
                t2_fail_convs.append(res2[j])

        for i, (sid, seed_i, _) in enumerate(batch):
            r1 = res1[i]
            k1_records.append((sid, seed_i, r1))
            if i in res2_map:
                r2 = res2_map[i]
                best = r2 if (r2["three_star"], r2["win"], r2["ret"]) > (r1["three_star"], r1["win"], r1["ret"]) else r1
                k2_records.append((sid, seed_i, best))
            else:
                k2_records.append((sid, seed_i, r1))

    def _agg(recs, subset: set[str] | None = None) -> dict:
        filt = [r for s, _, r in recs if subset is None or s in subset]
        if not filt:
            return {"n": 0, "win_rate": 0.0, "three_star_rate": 0.0, "avg_kills_ratio": 0.0, "avg_return": 0.0}
        return {
            "n": len(filt),
            "win_rate": round(float(np.mean([r["win"] for r in filt])), 4),
            "three_star_rate": round(float(np.mean([r["three_star"] for r in filt])), 4),
            "avg_kills_ratio": round(float(np.mean([r["kills_ratio"] for r in filt])), 4),
            "avg_return": round(float(np.mean([r["ret"] for r in filt])), 2),
        }

    uv4_set = set(UNSEEN_V4_8)
    unew_set = set(UNSEEN_NEW_8)
    return {
        "K1": {
            "all16": _agg(k1_records),
            "u_v4": _agg(k1_records, uv4_set),
            "u_new": _agg(k1_records, unew_set),
        },
        "K2": {
            "all16": _agg(k2_records),
            "u_v4": _agg(k2_records, uv4_set),
            "u_new": _agg(k2_records, unew_set),
        },
        "try2_on_failed_k1": {
            "n_failed_k1": len(t2_fail_convs),
            "t2_win_rate": round(float(np.mean([r["win"] for r in t2_fail_convs])), 4) if t2_fail_convs else 0.0,
            "t2_3s_rate": round(float(np.mean([r["three_star"] for r in t2_fail_convs])), 4) if t2_fail_convs else 0.0,
        },
    }


def format_summary_table(report: dict) -> str:
    lines = [
        "",
        "| Tier | Mode | ALL-16 Win% | ALL-16 3*% | ALL-16 KR% | ALL-16 Ret | U-V4 3*% | U-NEW Win% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def _row(label: str, mode: str, d_all: dict, d_v4: dict, d_new: dict):
        lines.append(
            f"| {label} | {mode} | {d_all['win_rate']*100:5.1f}% | {d_all['three_star_rate']*100:5.1f}% | "
            f"{d_all['avg_kills_ratio']*100:5.1f}% | {d_all['avg_return']:+6.2f} | "
            f"{d_v4['three_star_rate']*100:5.1f}% | {d_new['win_rate']*100:5.1f}% |"
        )

    b = report["baseline_t1_fixed"]
    _row("Baseline T1-Fixed", "T1", b["all16"], b["u_v4"], b["u_new"])
    for key, title in (
        ("tier1a_rarity_budget_24", "Tier 1a (Budget 24, no T0)"),
        ("tier1b_unrestricted_24", "Tier 1b (Unrestricted 24)"),
        ("tier2_tactical_purity_34", "Tier 2 (3*-4* Purity)"),
        ("tier3_2x0_balanced_24", "Tier 3 (2x0 24 Unseen)"),
    ):
        if key in report:
            for mk in ("K1", "K2"):
                sub = report[key][mk]
                _row(title, mk, sub["all16"], sub["u_v4"], sub["u_new"])
    if "tier3_legacy_16_e1" in report:
        lg = report["tier3_legacy_16_e1"]
        _row("Tier 3 Legacy 16 E1", "T1", lg["t1_fixed"]["all16"], lg["t1_fixed"]["u_v4"], lg["t1_fixed"]["u_new"])
        for mk in ("K1", "K2"):
            sub = lg["draft"][mk]
            _row("Tier 3 Legacy 16 E1", mk, sub["all16"], sub["u_v4"], sub["u_new"])
    lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="V12.0 Standalone 3-Tier Fair Evaluation Ladder (Real Official Stages Only)")
    p.add_argument("--preset", choices=["mini", "full"], default="full")
    p.add_argument("--ckpt", default=None, help="Path to V12 checkpoint (.pt); if omitted, evaluates random init")
    p.add_argument("--aue", required=True)
    p.add_argument("--stages", required=True, help="Real official stages JSON (extracted_stages_v8_clean.json)")
    p.add_argument("--ops", required=True, help="V12 ops JSON (ops_v12.json)")
    p.add_argument("--ops-skills", default=None, help="V12 ops_skills JSON (ops_skills_v12.json)")
    p.add_argument("--legacy-ops", default=None, help="Optional legacy 16-op E1 stress test ops JSON (ops_v8_200.json)")
    p.add_argument("--pbrs-scale", type=float, default=0.80, help="PBRS reward scale (V12 default 0.80)")
    p.add_argument("--n-seeds", type=int, default=3, help="Fixed 24-op box seeds per stage for Tier 1a/1b")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--envs-per-worker", type=int, default=4)
    p.add_argument("--max-stages", type=int, default=0, help="Cap total unseen stages evaluated (e.g. 2 -> 1 U-V4 + 1 U-NEW)")
    p.add_argument("--smoke-eval-cap", type=int, default=0, help="Cap unseen stages per split (e.g. 1 -> 1 U-V4 + 1 U-NEW)")
    p.add_argument("--out-json", default=None)
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    all_stages_dict = json.load(open(args.stages))
    all_stage_ids = list(all_stages_dict.keys())
    unseen_v4 = [s for s in UNSEEN_V4_8 if s in all_stage_ids]
    unseen_new = [s for s in UNSEEN_NEW_8 if s in all_stage_ids]
    if args.max_stages > 0:
        n_v4 = min(len(unseen_v4), math.ceil(args.max_stages / 2))
        n_new = min(len(unseen_new), args.max_stages - n_v4)
        unseen_v4 = unseen_v4[:n_v4]
        unseen_new = unseen_new[:n_new]
    elif args.smoke_eval_cap > 0:
        cap = args.smoke_eval_cap
        unseen_v4 = unseen_v4[:cap]
        unseen_new = unseen_new[:cap]
    unseen_all = unseen_v4 + unseen_new

    pb_dtype = torch.float16 if use_amp else torch.float32
    pair_bias_table = build_klein4_pair_bias_table(all_stages_dict, all_stage_ids, dtype=pb_dtype)
    stage_to_global_base = stage_to_global_1based(all_stage_ids)
    stage_to_global_sym0 = {sid: encode_sym_stage_idx(g, 0) for sid, g in stage_to_global_base.items()}

    policy = build_v12_policy(args.preset).to(device).eval()
    if args.ckpt:
        raw = torch.load(args.ckpt, map_location=device, weights_only=False)
        sd = raw["model"] if (isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict)) else raw
        policy.load_state_dict(strip_orig_mod_prefix(sd), strict=True)
    policy.set_pair_bias_table(pair_bias_table)

    worker_js = os.path.join(HERE, "sim_worker_v12.mjs")
    ops_skills_path = args.ops_skills or os.path.join(HERE, "ops_skills_v12.json")
    if not os.path.exists(ops_skills_path):
        ops_skills_path = None
    rarity_map = load_op_rarities(args.ops, ops_skills_path)

    # 1. Baseline T1-Fixed (real unseen stages, train ops, standard build)
    env_t1 = AueVecEnvV12(
        worker_js, args.aue, args.stages, args.ops, unseen_all, "train",
        n_workers=args.workers, envs_per_worker=args.envs_per_worker, step_frames=30,
        domain_rand=0.0, random_squad=False, random_skill_prob=0.0, mini_roster_prob=0.0,
        low_rarity_sim_prob=0.0, pbrs_scale=args.pbrs_scale, level_tier_dr_prob=0.0, eval_e2_30=False,
        eval_mode=True, remix_stages_file=None, remix_prob=0.0, op_remix_prob=0.0, ops_skills_file=ops_skills_path,
        seed=10001, stage_to_global=stage_to_global_sym0,
    )
    e_t1, _ = eval_suite_v12(env_t1, policy, device, amp_dtype, unseen_all)
    env_t1.close()

    # 2. Uniform E2-30 Pot1 SL7 Train-Ops Env for Tier 1a, Tier 1b, Tier 2
    env_e2_train = AueVecEnvV12(
        worker_js, args.aue, args.stages, args.ops, unseen_all, "train",
        n_workers=args.workers, envs_per_worker=args.envs_per_worker, step_frames=30,
        domain_rand=0.0, random_squad=False, random_skill_prob=0.0, mini_roster_prob=0.0,
        low_rarity_sim_prob=0.0, pbrs_scale=args.pbrs_scale, level_tier_dr_prob=0.0, eval_e2_30=True,
        eval_mode=True, remix_stages_file=None, remix_prob=0.0, op_remix_prob=0.0, ops_skills_file=None,
        seed=20001, stage_to_global=stage_to_global_sym0,
    )
    ctx_train: dict[tuple[str, bool], dict] = {}
    ref_ctx = _ensure_ctx(env_e2_train, ctx_train, unseen_all[0])
    train_op_ids = ref_ctx["op_ids"]
    train_sk_mask = ref_ctx["skill_mask"]
    train_rar = infer_rarities_from_ops(train_op_ids, train_sk_mask, rarity_map)

    # Tier 1a: Rarity-Budget 24-op Box (no T0, max 2x6*, 4x5*, rest 3*-4*), n_seeds per stage
    items_1a = []
    for sid in unseen_all:
        for s_i in range(args.n_seeds):
            rng = np.random.default_rng(stage_eval_seed(sid) + 4001 * (s_i + 1))
            cm = sample_rarity_budget_box_mask(rng, train_op_ids, train_rar, train_sk_mask, box_size=24, max_6star=2, n_5star=4)
            items_1a.append((sid, s_i, cm))
    tier1a = _draft_and_eval_k1_k2(env_e2_train, policy, stage_to_global_sym0, ctx_train, items_1a, device, amp_dtype)

    # Tier 1b: Unrestricted 24-op Box, n_seeds per stage
    items_1b = []
    for sid in unseen_all:
        for s_i in range(args.n_seeds):
            rng = np.random.default_rng(stage_eval_seed(sid) + 8009 * (s_i + 1))
            cm = sample_unrestricted_box_mask(rng, train_sk_mask, box_size=24)
            items_1b.append((sid, s_i, cm))
    tier1b = _draft_and_eval_k1_k2(env_e2_train, policy, stage_to_global_sym0, ctx_train, items_1b, device, amp_dtype)

    # Tier 2: Tactical Purity (full 3*-4* pool free draft)
    mask_34 = ((train_rar <= 4) & (train_sk_mask.sum(axis=-1) > 0.5)).astype(np.float32)
    if int(mask_34.sum()) < N_SLOTS:
        mask_34 = (train_sk_mask.sum(axis=-1) > 0.5).astype(np.float32)
    items_2 = [(sid, 0, mask_34) for sid in unseen_all]
    tier2 = _draft_and_eval_k1_k2(env_e2_train, policy, stage_to_global_sym0, ctx_train, items_2, device, amp_dtype)
    env_e2_train.close()

    # 3. Tier 3: 2x0 Balanced Double-Zero-Shot (24 balanced unseen ops, E2-30 Pot1 SL7)
    env_2x0 = AueVecEnvV12(
        worker_js, args.aue, args.stages, args.ops, unseen_all, "unseen",
        n_workers=args.workers, envs_per_worker=args.envs_per_worker, step_frames=30,
        domain_rand=0.0, random_squad=False, random_skill_prob=0.0, mini_roster_prob=0.0,
        low_rarity_sim_prob=0.0, pbrs_scale=args.pbrs_scale, level_tier_dr_prob=0.0, eval_e2_30=True,
        eval_mode=True, remix_stages_file=None, remix_prob=0.0, op_remix_prob=0.0, ops_skills_file=None,
        seed=30001, stage_to_global=stage_to_global_sym0,
    )
    ctx_u: dict[tuple[str, bool], dict] = {}
    ref_u = _ensure_ctx(env_2x0, ctx_u, unseen_all[0])
    mask_u = (ref_u["skill_mask"].sum(axis=-1) > 0.5).astype(np.float32)
    items_3 = [(sid, 0, mask_u) for sid in unseen_all]
    tier3 = _draft_and_eval_k1_k2(env_2x0, policy, stage_to_global_sym0, ctx_u, items_3, device, amp_dtype)
    tier3["n_unseen_ops"] = len(ref_u["op_ids"])
    env_2x0.close()

    report = {
        "version": "v12.0",
        "preset": args.preset,
        "ckpt": args.ckpt,
        "n_slots": N_SLOTS,
        "pbrs_scale": args.pbrs_scale,
        "n_stages": len(unseen_all),
        "n_seeds": args.n_seeds,
        "t0_excluded_ids": sorted(T0_POWERCREEP_IDS),
        "baseline_t1_fixed": {
            "all16": {k: round(e_t1[k], 4) if isinstance(e_t1[k], float) else e_t1[k] for k in ("win_rate", "three_star_rate", "avg_kills_ratio", "avg_return")},
            "u_v4": {k: round(split_eval_suite_metrics(e_t1, unseen_v4)[k], 4) for k in ("win_rate", "three_star_rate", "avg_kills_ratio", "avg_return")},
            "u_new": {k: round(split_eval_suite_metrics(e_t1, unseen_new)[k], 4) for k in ("win_rate", "three_star_rate", "avg_kills_ratio", "avg_return")},
        },
        "tier1a_rarity_budget_24": tier1a,
        "tier1b_unrestricted_24": tier1b,
        "tier2_tactical_purity_34": tier2,
        "tier3_2x0_balanced_24": tier3,
    }

    # Optional Legacy 16-op E1 Stress Test
    legacy_ops = args.legacy_ops
    if legacy_ops is None:
        cand_leg = os.path.join(HERE, "ops_v8_200.json")
        if os.path.exists(cand_leg):
            legacy_ops = cand_leg
    if legacy_ops and os.path.exists(legacy_ops):
        env_leg = AueVecEnvV12(
            worker_js, args.aue, args.stages, legacy_ops, unseen_all, "unseen",
            n_workers=args.workers, envs_per_worker=args.envs_per_worker, step_frames=30,
            domain_rand=0.0, random_squad=False, random_skill_prob=0.0, mini_roster_prob=0.0,
            low_rarity_sim_prob=0.0, pbrs_scale=args.pbrs_scale, level_tier_dr_prob=0.0, eval_e2_30=False,
            eval_mode=True, remix_stages_file=None, remix_prob=0.0, op_remix_prob=0.0, ops_skills_file=None,
            seed=40001, stage_to_global=stage_to_global_sym0,
        )
        e_leg_t1, _ = eval_suite_v12(env_leg, policy, device, amp_dtype, unseen_all)
        ctx_leg: dict[tuple[str, bool], dict] = {}
        ref_leg = _ensure_ctx(env_leg, ctx_leg, unseen_all[0])
        mask_leg = (ref_leg["skill_mask"].sum(axis=-1) > 0.5).astype(np.float32)
        leg_draft = _draft_and_eval_k1_k2(
            env_leg, policy, stage_to_global_sym0, ctx_leg, [(sid, 0, mask_leg) for sid in unseen_all], device, amp_dtype
        )
        env_leg.close()
        report["tier3_legacy_16_e1"] = {
            "n_unseen_ops": len(ref_leg["op_ids"]),
            "t1_fixed": {
                "all16": {k: round(e_leg_t1[k], 4) for k in ("win_rate", "three_star_rate", "avg_kills_ratio", "avg_return")},
                "u_v4": {k: round(split_eval_suite_metrics(e_leg_t1, unseen_v4)[k], 4) for k in ("win_rate", "three_star_rate", "avg_kills_ratio", "avg_return")},
                "u_new": {k: round(split_eval_suite_metrics(e_leg_t1, unseen_new)[k], 4) for k in ("win_rate", "three_star_rate", "avg_kills_ratio", "avg_return")},
            },
            "draft": leg_draft,
        }

    report["elapsed_s"] = round(time.time() - t0, 1)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(report, f, indent=2)

    print(f"=== V12.0 3-TIER FAIR EVALUATION LADDER ({len(unseen_all)} Real Official Unseen Stages, {report['elapsed_s']}s) ===")
    print(format_summary_table(report), flush=True)
    if args.out_json:
        print(f"Report saved to: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
