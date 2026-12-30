"""V11 Standalone 3-Tier Fair Evaluation Ladder — 100% Real Official Stages ONLY!

Evaluates any V11 checkpoint on `ALL_UNSEEN_16` (`U-V4(8) + U-NEW(8)`) across:
  - Baseline: Longitudinal `T1-Fixed` (default fixed squad on real unseen stages).
  - Tier 1a (Primary Headline): Rarity-Budget 24-op Box
      (max 2x6* excluding T0 powercreep `{char_1035_wisdel, char_4133_logos, char_2025_shu,
      char_4145_ulpia, char_4138_narant, char_1028_texas2, char_1029_yato2}`, 4x5*, rest 3*-4*,
      ALL normalized to `E2-30 Pot1 SL7`), averaged over `n_seeds=3` fixed box seeds/stage,
      `DraftSkillHeadV11` picks 8 ops + skills (`K=1` single-shot AND `K=2` Practice-EventBank re-draft + combat!).
  - Tier 1b: Unrestricted 24-op Box (`E2-30 Pot1 SL7`, `K=1` & `K=2`, `n_seeds=3`).
  - Tier 2 (Tactical Purity): Full 3*-4* pool free draft (`E2-30 Pot1 SL7`, `K=1` & `K=2`).
  - Tier 3 (`2x0` Balanced Double-Zero-Shot): 24 balanced unseen ops (`E2-30 Pot1 SL7`, `K=1` & `K=2`)
      + optional legacy 16-op E1 stress test (`--legacy-ops`).

Outputs crisp JSON report + Markdown summary table!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from draft_skill_v11 import (
    N_SLOTS,
    N_EVENTS,
    EVENT_DIM,
    DRAFT_PERF_DIM,
)
from model_v11 import CommanderV11Policy, build_v11_policy
from symmetry_v11 import (
    stage_to_global_1based,
    encode_sym_stage_idx,
    build_klein4_pair_bias_table,
)
from vec_env_v11 import AueVecEnvV11
from train_v11 import (
    UNSEEN_V4_8,
    UNSEEN_NEW_8,
    ALL_UNSEEN_16,
    stage_eval_seed,
    obs_to_torch,
    eval_suite_v11,
    split_eval_suite_metrics,
    _build_draft_perf_from_report,
)


T0_POWERCREEP_IDS = frozenset({
    "char_1035_wisdel",
    "char_4133_logos",
    "char_2025_shu",
    "char_4145_ulpia",
    "char_4138_narant",
    "char_1028_texas2",
    "char_1029_yato2",
})


def _load_op_rarities(ops_path: str, ops_skills_path: str | None) -> dict[str, int]:
    rar: dict[str, int] = {}
    if ops_skills_path and os.path.exists(ops_skills_path):
        sk_data = json.load(open(ops_skills_path))
        for o in sk_data.get("operators", []):
            if "rarity" in o:
                rar[o["id"]] = int(o["rarity"])
    if os.path.exists(ops_path):
        ops_data = json.load(open(ops_path))
        for o in ops_data:
            if o["id"] not in rar and "rarity" in o:
                rar[o["id"]] = int(o["rarity"])
    return rar


def _infer_rarities_from_ops(
    op_ids: list[str],
    skill_mask: np.ndarray,
    rarity_map: dict[str, int],
) -> np.ndarray:
    out = np.zeros((len(op_ids),), dtype=np.int32)
    for i, oid in enumerate(op_ids):
        if oid in rarity_map and rarity_map[oid] > 0:
            out[i] = rarity_map[oid]
        else:
            # Fallback heuristic from unlocked skill count (3*->1, 4*-5*->2, 6*->3)
            n_sk = int(round(float(skill_mask[i].sum())))
            out[i] = 6 if n_sk >= 3 else (4 if n_sk == 2 else 3)
    return out


def sample_rarity_budget_box_mask(
    rng: np.random.Generator,
    op_ids: list[str],
    rarities: np.ndarray,
    skill_mask: np.ndarray,
    box_size: int = 24,
    max_6star: int = 2,
    n_5star: int = 4,
    exclude_ids: frozenset[str] = T0_POWERCREEP_IDS,
) -> np.ndarray:
    """Sample a deterministic Rarity-Budget 24-op Box: max 2x6* (no T0), 4x5*, rest 3*-4*."""
    M = len(op_ids)
    valid = skill_mask.sum(axis=-1) > 0.5
    pool_6 = [i for i in range(M) if valid[i] and rarities[i] >= 6 and op_ids[i] not in exclude_ids]
    pool_5 = [i for i in range(M) if valid[i] and rarities[i] == 5 and op_ids[i] not in exclude_ids]
    pool_34 = [i for i in range(M) if valid[i] and rarities[i] <= 4 and op_ids[i] not in exclude_ids]

    chosen: list[int] = []
    used: set[int] = set()

    def _take(pool: list[int], k: int):
        avail = [i for i in pool if i not in used]
        if not avail or k <= 0:
            return
        k_eff = min(k, len(avail))
        picks = rng.choice(avail, size=k_eff, replace=False).tolist()
        for idx in picks:
            used.add(int(idx))
            chosen.append(int(idx))

    _take(pool_6, max_6star)
    _take(pool_5, n_5star)
    _take(pool_34, box_size - len(chosen))
    # Fallback pad if pool_34 < 18 (e.g. smaller test roster)
    if len(chosen) < box_size:
        _take(pool_5, box_size - len(chosen))
    if len(chosen) < box_size:
        _take(pool_6, box_size - len(chosen))
    if len(chosen) < box_size:
        rest = [i for i in range(M) if valid[i] and i not in used]
        _take(rest, box_size - len(chosen))

    mask = np.zeros((M,), dtype=np.float32)
    mask[chosen] = 1.0
    return mask


def sample_unrestricted_box_mask(
    rng: np.random.Generator,
    skill_mask: np.ndarray,
    box_size: int = 24,
) -> np.ndarray:
    """Sample a deterministic Unrestricted 24-op Box uniformly from valid operators."""
    M = skill_mask.shape[0]
    valid = np.flatnonzero(skill_mask.sum(axis=-1) > 0.5)
    k = min(box_size, len(valid))
    picks = rng.choice(valid, size=k, replace=False)
    mask = np.zeros((M,), dtype=np.float32)
    mask[picks] = 1.0
    return mask


@torch.no_grad()
def _draft_and_eval_k1_k2(
    eval_env: AueVecEnvV11,
    policy: CommanderV11Policy,
    stage_to_global_sym0: dict[str, int],
    ctx_cache: dict[str, dict],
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
        for sid, _, _ in batch:
            if sid not in ctx_cache:
                ctx_cache[sid] = eval_env.get_stage_draft_context(sid)

        M = len(ctx_cache[batch[0][0]]["op_ids"])
        g0_b = torch.stack([torch.from_numpy(ctx_cache[sid]["grid"]) for sid, _, _ in batch], dim=0).to(device=device, dtype=obs_dt)
        pv_b = torch.stack([torch.from_numpy(ctx_cache[sid]["stage_preview"]) for sid, _, _ in batch], dim=0).to(device=device, dtype=obs_dt)
        os_b = torch.stack([torch.from_numpy(ctx_cache[sid]["op_static"]) for sid, _, _ in batch], dim=0).to(device=device, dtype=obs_dt)
        cf_b = torch.cat([os_b, torch.zeros((n_real, M, DRAFT_PERF_DIM), device=device, dtype=obs_dt)], dim=-1)
        cv_b = torch.stack([torch.from_numpy(cm) for _, _, cm in batch], dim=0).to(device=device, dtype=obs_dt)
        sf_b = torch.stack([torch.from_numpy(ctx_cache[sid]["skill_feats"]) for sid, _, _ in batch], dim=0).to(device=device, dtype=obs_dt)
        sm_b = torch.stack([torch.from_numpy(ctx_cache[sid]["skill_mask"]) for sid, _, _ in batch], dim=0).to(device=device, dtype=obs_dt)
        si_b = torch.tensor([stage_to_global_sym0[sid] for sid, _, _ in batch], device=device, dtype=torch.int32)

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            h_g, gv, _ = policy.encode_grid_only(g0_b, stage_idx=si_b)
            hc, hs, ct = policy.draft_head.encode_context_with_skills(h_g, gv, pv_b, cf_b, cv_b, sf_b, sm_b)
            d1 = policy.draft_head.draft_squad(hc, hs, ct, cv_b, sm_b, n_slots=N_SLOTS, deterministic=True)
        op1_np = d1["op_idx"].cpu().numpy()
        sk1_np = d1["skill_idx"].cpu().numpy()

        specs1 = []
        for i, (sid, seed_i, _) in enumerate(batch):
            oids = ctx_cache[sid]["op_ids"]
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

        # Fetch Try-1 telemetry for failed Try-1 slots (three_star == 0)
        fail_local = [i for i in range(n_real) if res1[i]["three_star"] == 0]
        res2_map: dict[int, dict] = {}
        if fail_local:
            reps = eval_env.get_last_trial_reports(fail_local, live=True)
            n_f = len(fail_local)
            f_sids = [batch[i][0] for i in fail_local]
            oid_to_idx = {oid: j for j, oid in enumerate(ctx_cache[f_sids[0]]["op_ids"])}

            ev_f_l, ev_t_l, dp_l = [], [], []
            for rep in reps:
                ev_f_l.append(torch.from_numpy(np.asarray(rep.get("ev_feats", np.zeros((N_EVENTS, EVENT_DIM))), dtype=np.float32).reshape(N_EVENTS, EVENT_DIM)))
                ev_t_l.append(torch.from_numpy(np.asarray(rep.get("ev_tiles", np.zeros((N_EVENTS,))), dtype=np.int16).reshape(N_EVENTS)))
                dp_l.append(torch.from_numpy(_build_draft_perf_from_report(rep, oid_to_idx, M)))

            g2 = torch.stack([torch.from_numpy(ctx_cache[s]["grid"]) for s in f_sids], dim=0).to(device=device, dtype=obs_dt)
            p2 = torch.stack([torch.from_numpy(ctx_cache[s]["stage_preview"]) for s in f_sids], dim=0).to(device=device, dtype=obs_dt)
            os2 = torch.stack([torch.from_numpy(ctx_cache[s]["op_static"]) for s in f_sids], dim=0).to(device=device, dtype=obs_dt)
            dp2 = torch.stack(dp_l, dim=0).to(device=device, dtype=obs_dt)
            cf2 = torch.cat([os2, dp2], dim=-1)
            cv2 = torch.stack([torch.from_numpy(batch[i][2]) for i in fail_local], dim=0).to(device=device, dtype=obs_dt)
            sf2 = torch.stack([torch.from_numpy(ctx_cache[s]["skill_feats"]) for s in f_sids], dim=0).to(device=device, dtype=obs_dt)
            sm2 = torch.stack([torch.from_numpy(ctx_cache[s]["skill_mask"]) for s in f_sids], dim=0).to(device=device, dtype=obs_dt)
            evf2 = torch.stack(ev_f_l, dim=0).to(device=device, dtype=obs_dt)
            evt2 = torch.stack(ev_t_l, dim=0).to(device=device, dtype=torch.int16)
            si2 = torch.tensor([stage_to_global_sym0[s] for s in f_sids], device=device, dtype=torch.int32)

            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                hg2, gv2, tpos2 = policy.encode_grid_only(g2, stage_idx=si2)
                t_zero = torch.zeros((n_f,), device=device, dtype=hg2.dtype)
                hev2, sev2, hevon2 = policy.encode_events(evf2, evt2, t_zero, tpos2)
                hc2, hs2, ct2 = policy.draft_head.encode_context_with_skills(
                    hg2, gv2, p2, cf2, cv2, sf2, sm2, h_ev=hev2, safe_ev_valid=sev2, has_ev=hevon2
                )
                d2 = policy.draft_head.draft_squad(hc2, hs2, ct2, cv2, sm2, n_slots=N_SLOTS, deterministic=True)
            op2_np = d2["op_idx"].cpu().numpy()
            sk2_np = d2["skill_idx"].cpu().numpy()

            specs2 = []
            for j, loc_i in enumerate(fail_local):
                sid, seed_i, _ = batch[loc_i]
                oids = ctx_cache[sid]["op_ids"]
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
    p = argparse.ArgumentParser(description="V11 Standalone 3-Tier Fair Evaluation Ladder (Real Official Stages Only)")
    p.add_argument("--preset", choices=["mini", "full", "full_xl"], default="full")
    p.add_argument("--ckpt", default=None, help="Path to V11 checkpoint (.pt); if omitted, evaluates random init")
    p.add_argument("--aue", required=True)
    p.add_argument("--stages", required=True, help="Real official stages JSON (extracted_stages_v8_clean.json)")
    p.add_argument("--ops", required=True, help="V11 ops JSON (ops_v11.json)")
    p.add_argument("--ops-skills", default=None, help="V11 ops_skills JSON (ops_skills_v11.json)")
    p.add_argument("--legacy-ops", default=None, help="Optional legacy 16-op E1 stress test ops JSON (ops_v8_200.json)")
    p.add_argument("--n-seeds", type=int, default=3, help="Fixed 24-op box seeds per stage for Tier 1a/1b")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--envs-per-worker", type=int, default=4)
    p.add_argument("--smoke-eval-cap", type=int, default=0, help="Cap unseen stages (e.g. 2) for quick smoke test")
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
    if args.smoke_eval_cap > 0:
        cap = args.smoke_eval_cap
        unseen_v4 = unseen_v4[:cap]
        unseen_new = unseen_new[:cap]
    unseen_all = unseen_v4 + unseen_new

    pb_dtype = torch.float16 if use_amp else torch.float32
    pair_bias_table = build_klein4_pair_bias_table(all_stages_dict, all_stage_ids, dtype=pb_dtype)
    stage_to_global_base = stage_to_global_1based(all_stage_ids)
    stage_to_global_sym0 = {sid: encode_sym_stage_idx(g, 0) for sid, g in stage_to_global_base.items()}

    policy = build_v11_policy(args.preset).to(device).eval()
    if args.ckpt:
        raw = torch.load(args.ckpt, map_location=device, weights_only=False)
        sd = raw["model"] if (isinstance(raw, dict) and "model" in raw) else raw
        policy.load_state_dict(sd, strict=True)
    policy.set_pair_bias_table(pair_bias_table)

    worker_js = os.path.join(HERE, "sim_worker_v11.mjs")
    ops_skills_path = args.ops_skills or os.path.join(HERE, "ops_skills_v11.json")
    if not os.path.exists(ops_skills_path):
        ops_skills_path = None
    rarity_map = _load_op_rarities(args.ops, ops_skills_path)

    # 1. Baseline T1-Fixed (real unseen stages, train ops, standard build — apples-to-apples w/ V9/V10)
    env_t1 = AueVecEnvV11(
        worker_js, args.aue, args.stages, args.ops, unseen_all, "train",
        n_workers=args.workers, envs_per_worker=args.envs_per_worker, step_frames=30,
        domain_rand=0.0, random_squad=False, random_skill_prob=0.0, mini_roster_prob=0.0,
        low_rarity_sim_prob=0.0, pbrs_scale=1.0, level_tier_dr_prob=0.0, eval_e2_30=False,
        remix_stages_file=None, remix_prob=0.0, ops_skills_file=ops_skills_path,
        seed=10001, stage_to_global=stage_to_global_sym0,
    )
    e_t1, _ = eval_suite_v11(env_t1, policy, device, amp_dtype, unseen_all)
    env_t1.close()

    # 2. Uniform E2-30 Pot1 SL7 Train-Ops Env for Tier 1a, Tier 1b, Tier 2
    env_e2_train = AueVecEnvV11(
        worker_js, args.aue, args.stages, args.ops, unseen_all, "train",
        n_workers=args.workers, envs_per_worker=args.envs_per_worker, step_frames=30,
        domain_rand=0.0, random_squad=False, random_skill_prob=0.0, mini_roster_prob=0.0,
        low_rarity_sim_prob=0.0, pbrs_scale=1.0, level_tier_dr_prob=0.0, eval_e2_30=True,
        remix_stages_file=None, remix_prob=0.0, ops_skills_file=None,
        seed=20001, stage_to_global=stage_to_global_sym0,
    )
    ctx_train: dict[str, dict] = {}
    ref_ctx = env_e2_train.get_stage_draft_context(unseen_all[0])
    ctx_train[unseen_all[0]] = ref_ctx
    train_op_ids = ref_ctx["op_ids"]
    train_sk_mask = ref_ctx["skill_mask"]
    train_rar = _infer_rarities_from_ops(train_op_ids, train_sk_mask, rarity_map)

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
    env_2x0 = AueVecEnvV11(
        worker_js, args.aue, args.stages, args.ops, unseen_all, "unseen",
        n_workers=args.workers, envs_per_worker=args.envs_per_worker, step_frames=30,
        domain_rand=0.0, random_squad=False, random_skill_prob=0.0, mini_roster_prob=0.0,
        low_rarity_sim_prob=0.0, pbrs_scale=1.0, level_tier_dr_prob=0.0, eval_e2_30=True,
        remix_stages_file=None, remix_prob=0.0, ops_skills_file=None,
        seed=30001, stage_to_global=stage_to_global_sym0,
    )
    ctx_u: dict[str, dict] = {}
    ref_u = env_2x0.get_stage_draft_context(unseen_all[0])
    ctx_u[unseen_all[0]] = ref_u
    mask_u = (ref_u["skill_mask"].sum(axis=-1) > 0.5).astype(np.float32)
    items_3 = [(sid, 0, mask_u) for sid in unseen_all]
    tier3 = _draft_and_eval_k1_k2(env_2x0, policy, stage_to_global_sym0, ctx_u, items_3, device, amp_dtype)
    tier3["n_unseen_ops"] = len(ref_u["op_ids"])
    env_2x0.close()

    report = {
        "preset": args.preset,
        "ckpt": args.ckpt,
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
        env_leg = AueVecEnvV11(
            worker_js, args.aue, args.stages, legacy_ops, unseen_all, "unseen",
            n_workers=args.workers, envs_per_worker=args.envs_per_worker, step_frames=30,
            domain_rand=0.0, random_squad=False, random_skill_prob=0.0, mini_roster_prob=0.0,
            low_rarity_sim_prob=0.0, pbrs_scale=1.0, level_tier_dr_prob=0.0, eval_e2_30=False,
            remix_stages_file=None, remix_prob=0.0, ops_skills_file=None,
            seed=40001, stage_to_global=stage_to_global_sym0,
        )
        e_leg_t1, _ = eval_suite_v11(env_leg, policy, device, amp_dtype, unseen_all)
        ctx_leg: dict[str, dict] = {}
        ref_leg = env_leg.get_stage_draft_context(unseen_all[0])
        ctx_leg[unseen_all[0]] = ref_leg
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

    print(f"=== V11 3-TIER FAIR EVALUATION LADDER ({len(unseen_all)} Real Official Unseen Stages, {report['elapsed_s']}s) ===")
    print(format_summary_table(report), flush=True)
    if args.out_json:
        print(f"Report saved to: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
