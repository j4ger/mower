"""Experiment A (V9a-1): Infinite-Practice Test-Time Scaling Benchmark for CommanderV9Policy.

Apples-to-apples port of V7.1's Experiment A (`rl_lab_expA/run_expA_tts.py`) to V9a-1
(`CommanderV9Policy`, 77.6M / 68.7M combat, 2L Route-DAG GridSA, 4L Frame-Gated Aux-Loss-Free MoE,
Continuous Leaky 8F+8S GRU memory, O(M) ISAB-16 DraftHead) with ALL 4 Red-Team Audit Fixes:

  Fix 1 (Route-DAG pair_bias routing):
    - Precomputes [N_stages+1, 140, 140, 4] pair_bias_table via `build_pair_bias_table()` and
      attaches it via `policy.set_pair_bias_table()`, passing `stage_to_global=stage_to_idx` to
      `AueVecEnvV9`.
    - Routes `stage_idx` (int32) through EVERY forward path: `policy_act_step_custom`,
      `score_squads_with_critic_v0`, `sample_draft_candidates_batch` (`draft_encode`), AND
      `run_parallel_ttt_batch` -> `run_micro_ttt_update` (`eval_chunk` reference & adapted passes).
  Fix 2 (Exact 8F+8S GRU memory reset & step boundaries):
    - Explicitly resets all 16 memory slots (8 Fast + 8 Slow, `[B, 16, 448]`) via `init_memory()`
      before every trial across all 4 strategies; includes `adapter.delta_h_mem_0` consistently in
      both combat rollouts and `score_squads_with_critic_v0`.
    - Properly masks `h_mem = h_next * (1 - done)` and freezes completed envs inside parallel batches.
  Fix 3 (Strict Zero-Leakage & Bit-Identical Base Weight + Router-Bias Invariant):
    - Rank-8 ~144K-param exact-identity `MicroTTTAdapterV9` attached strictly via temporary forward
      hooks; asserts exact-identity output parity (`diff == 0.0`) at init, destroys adapter/optimizer
      in `finally:`, asserts `all(p.grad is None)` on frozen base, and verifies per-stage & global
      `base_sha256_identical == True` (covering all weights + all 4 MoE `router_bias` buffers).
  Fix 4 (Strict RFC-8259 JSON, Safe Checkpoint Unwrapping, & k_max=2 Micro-TTT Coverage):
    - Never emits `NaN` into JSON (`None` instead of `float("nan")`, `json.dump(..., allow_nan=False)`).
    - Auto-unwraps raw `state_dict` (`best_policy.pt`) or dict checkpoints (`latest_ckpt.pt["model"]`)
      with strict key verification, plus `--ckpt none` for random-init smoke testing.
    - Cleanly exercises Micro-TTT gradient updates even under `--k-max 2` smoke tests while preserving
      the exact `4 + 4 + 3 + 1 = 12` schedule at `--k-max 12`.

Evaluates the exact 4 matched strategies on the exact same 32 blind stages (`Train-51`: 16 unseen
stages x seen ops; `2x0-16`: 16 unseen stages x 16 unseen ops; optional `LOW3-4*`):
  1) T1-Fixed        — 1 trial deterministic greedy baseline with fixed balanced squad
  2) Pass@12-Naive   — K stochastic trials (Draft T=0.85, single-trial overwrite, combat T=0.35)
  3) ExpA1-Search    — K=1..12 zero-weight-change search: cumulative failure-priority Event Bank +
                       Critic V(s_0) draft reranking + late-wave clutch + Best-of-K selection
  4) ExpA2-MicroTTT  — Per-stage ~144K rank-8 LoRA + FiLM + delta_h_mem_0 adapter with episodic
                       reset, RLOO+GAE+reverse-KL updates, and bit-identical base SHA256 assertion
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from model_v9 import (
    CommanderV9Policy,
    DIR_GEOM_DIMS,
    DRAFT_PERF_DIM,
    ENTITY_DIM,
    EVENT_DIM,
    GLOBAL_DIM,
    GRID_CH,
    OP_STATIC_DIM,
    SQUAD_DIM,
    STAGE_PREVIEW_DIM,
    masked_logits,
)
from route_dag_v9 import build_pair_bias_table
from vec_env_v9 import (
    AueVecEnvV9,
    H_PAD,
    N_ENTITIES,
    N_EVENTS,
    N_SLOTS,
    TILES_PAD,
    W_PAD,
)


UNSEEN_V4_8 = [
    "main_03-08", "main_04-04", "main_05-06", "main_06-05",
    "wk_melee_6", "wk_toxic_5", "wk_armor_5", "wk_fly_5",
]
UNSEEN_NEW_8 = [
    "main_07-04", "main_07-11", "sub_04-2-3", "sub_05-4-2",
    "sub_06-1-2", "pro_a_2", "pro_b_2", "pro_c_2",
]
ALL_UNSEEN_16 = UNSEEN_V4_8 + UNSEEN_NEW_8

# Event types matching obs_encoder_v8.mjs
EV_WAVE_SPAWN = 0
EV_AIR_WAVE = 1
EV_ELITE_SPAWN = 2
EV_LEAK = 3
EV_OP_DIED = 4
EV_EP_SUMMARY = 5


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------

def resolve_device(device_arg: str) -> torch.device:
    if device_arg.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def stage_eval_seed(sid: str) -> int:
    """Deterministic per-stage FNV-1a seed (exact match to train_v9.py & V7.1 ExpA)."""
    h = 2166136261
    for ch in sid:
        h = ((h ^ ord(ch)) * 16777619) & 0x7FFFFFFF
    return max(1, h)


def obs_to_torch(obs: dict, device: torch.device, float_dtype: torch.dtype | None = None) -> dict:
    """Convert numpy/tensor observation dict to torch on `device` (preserving exact stage_idx int32!)."""
    out = {}
    for k, v in obs.items():
        t = torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else v
        if k in ("entity_tiles", "event_tiles"):
            out[k] = t.to(device=device, dtype=torch.int16, non_blocking=True)
        elif k == "dir_bias":
            out[k] = t.to(device=device, dtype=torch.uint8, non_blocking=True)
        elif k == "stage_idx":
            out[k] = t.to(device=device, dtype=torch.int32, non_blocking=True)
        else:
            out[k] = t.to(device=device, dtype=float_dtype or torch.float32, non_blocking=True)
    return out


def compute_state_dict_sha256(model: nn.Module) -> str:
    """Bit-exact SHA256 digest of every tensor in model.state_dict() (weights + persistent buffers)."""
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        if t.dtype == torch.bfloat16:
            h.update(t.view(torch.uint16).numpy().tobytes())
        else:
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def build_stage_context_cache(
    env: AueVecEnvV9,
    stage_ids: list[str],
    stage_to_idx: dict[str, int],
) -> dict[str, dict]:
    """Query t=0 static grid[36,10,14], stage_preview[8], op_static_feats[M,26], and global stage_idx."""
    cache = {}
    for sid in stage_ids:
        raw = env.get_stage_draft_context(sid)
        grid0 = np.array(raw["grid0"], dtype=np.float32).reshape(GRID_CH, H_PAD, W_PAD)
        preview = np.array(raw["stage_preview"], dtype=np.float32)
        op_ids = [o["id"] for o in raw["ops"]]
        op_feats = np.stack([np.array(o["feats"], dtype=np.float32) for o in raw["ops"]], axis=0)
        assert sid in stage_to_idx, f"Stage {sid!r} missing from Route-DAG stage_to_idx!"
        cache[sid] = {
            "stage_id": sid,
            "stage_idx": int(stage_to_idx[sid]),
            "grid0": grid0,
            "preview": preview,
            "op_ids": op_ids,
            "id_to_idx": {oid: i for i, oid in enumerate(op_ids)},
            "op_feats": op_feats,
        }
    return cache


def apply_fail_heatmap_to_grid0(grid0: np.ndarray, trial_info: dict | None) -> np.ndarray:
    """Copy static grid0 and stamp prevFailHeatmap into channel 31."""
    g = grid0.copy()
    if trial_info is not None and trial_info.get("prevFailHeatmap") is not None:
        g[31] = np.array(trial_info["prevFailHeatmap"], dtype=np.float32).reshape(H_PAD, W_PAD)
    return g


def sample_masked_logits_batch(
    logits: torch.Tensor,
    temps: list[float] | np.ndarray,
    top_ps: list[float] | np.ndarray,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row temperature + nucleus (top-p) sampling over -1e4 masked logits.

    Returns:
        actions:   [B] int64 chosen indices
        logp_base: [B] float32 log-probability under UNTEMPERED (T=1.0) logits
    """
    B = logits.shape[0]
    device = logits.device
    logits_f = logits.float()
    base_lp_all = F.log_softmax(logits_f, dim=-1)
    actions = torch.empty(B, dtype=torch.long, device=device)

    for i in range(B):
        T = float(temps[i])
        p_nuc = float(top_ps[i])
        row = logits_f[i]
        if T <= 1e-6:
            actions[i] = row.argmax(dim=-1)
            continue
        valid = row > -5e3
        if not bool(valid.any()):
            actions[i] = row.argmax(dim=-1)
            continue
        scaled = torch.where(valid, row / T, torch.full_like(row, -1e9))
        probs = F.softmax(scaled, dim=-1)
        if p_nuc < 0.9999:
            sp, sidx = torch.sort(probs, descending=True)
            cp = torch.cumsum(sp, dim=-1)
            rm = (cp - sp) > p_nuc
            rm[0] = False
            sp = torch.where(rm, torch.zeros_like(sp), sp)
            sp = sp / sp.sum().clamp(min=1e-8)
            k = (
                torch.multinomial(sp, 1, generator=generator).squeeze(-1)
                if generator is not None
                else torch.multinomial(sp, 1).squeeze(-1)
            )
            actions[i] = sidx[k]
        else:
            actions[i] = (
                torch.multinomial(probs, 1, generator=generator).squeeze(-1)
                if generator is not None
                else torch.multinomial(probs, 1).squeeze(-1)
            )

    logp_base = base_lp_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    return actions, logp_base


def policy_act_step_custom(
    policy: CommanderV9Policy,
    obs: dict,
    h_mem: torch.Tensor | None,
    temps: list[float],
    top_ps: list[float],
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact V9 forward pass matching CommanderV9Policy.act_step with per-env (T, top_p) sampling.

    Fix 1: Explicitly passes `stage_idx=obs["stage_idx"]` into `_backbone_tensors()` for exact
    Route-DAG `pair_bias_table` routing!
    Calls all policy submodules directly so MicroTTTAdapterV9 forward hooks fire identically.
    Returns (act [B,4], logp_base [B], val [B], next_mem [B,16,448]).
    """
    B = obs["grid"].shape[0]
    device = obs["grid"].device
    if h_mem is None:
        h_mem = policy.init_memory(B, device)

    stage_idx = obs.get("stage_idx")
    assert stage_idx is not None, "Missing `stage_idx` in obs (required for V9 Route-DAG pair_bias routing)!"

    h_glob, h_squad, h_grid, h_lat, _, _ = policy._backbone_tensors(
        obs["grid"], obs["squad"], obs["global"],
        obs["entities"], obs["entity_tiles"], obs["events"], obs["event_tiles"],
        stage_idx=stage_idx,
    )
    h_glob, h_squad, next_mem = policy._apply_memory_step(h_glob, h_squad, h_lat, h_mem)

    T = h_grid.shape[1]
    b_idx = torch.arange(B, device=device)

    value, _ = policy.value_head(h_glob)
    risk_probs = torch.sigmoid(policy.risk_head(h_glob).float())

    mask_type = obs["mask_type"]
    mask_slot_all = obs["mask_slot"]
    mask_tile_all = obs["mask_tile"]
    dir_bias_in = obs["dir_bias"]

    mask_act5 = torch.cat([torch.ones((B, 1), device=device, dtype=mask_type.dtype), mask_type], dim=-1)
    act5_logits = masked_logits(
        policy.action_head(torch.cat([h_glob, risk_probs.detach().to(h_glob.dtype)], dim=-1)),
        mask_act5,
    )
    a_act5, lp_act5 = sample_masked_logits_batch(act5_logits, temps, top_ps, generator=generator)
    a_type = (a_act5 - 1).clamp(min=0)

    q_slot = policy.slot_q(h_glob + policy.type_emb(a_type))
    slot_raw = torch.einsum("bd,bsd->bs", q_slot, policy.slot_k(h_squad)) / math.sqrt(policy.d_model)
    slot_logits = masked_logits(slot_raw, mask_slot_all[b_idx, a_type])
    a_slot, lp_slot = sample_masked_logits_batch(slot_logits, temps, top_ps, generator=generator)

    chosen_squad = h_squad[b_idx, a_slot]
    if dir_bias_in.ndim == 5:
        slot_dir_geom = dir_bias_in[b_idx, a_slot]
    else:
        slot_dir_geom = dir_bias_in
    if slot_dir_geom.dtype == torch.uint8:
        slot_dir_geom = slot_dir_geom.to(h_glob.dtype) * (1.0 / 64.0)
    else:
        slot_dir_geom = slot_dir_geom.to(h_glob.dtype)

    tile_base = torch.einsum(
        "bd,btd->bt", policy.tile_q(chosen_squad + h_glob), policy.tile_k(h_grid)
    ) / math.sqrt(policy.d_model)
    sq_p = policy.td_sq_proj(chosen_squad).view(B, 1, 1, 64)
    gr_p = policy.td_gr_proj(h_grid).view(B, T, 1, 64)
    geom_p = policy.td_geom_proj(slot_dir_geom)
    td_delta = policy.td_out(F.silu(sq_p + gr_p + policy.td_dir_emb.to(h_glob.dtype) + geom_p)).squeeze(-1)
    td_raw = (tile_base.unsqueeze(-1) + td_delta + policy.td_geom_skip(slot_dir_geom).squeeze(-1)).reshape(B, T * 4)

    mask_td = mask_tile_all[b_idx, a_slot].unsqueeze(-1).expand(B, T, 4).reshape(B, T * 4)
    td_logits = masked_logits(td_raw, mask_td)
    a_td, lp_td = sample_masked_logits_batch(td_logits, temps, top_ps, generator=generator)
    a_tile = a_td // 4
    a_dir = a_td % 4

    is_act = (a_act5 > 0).float()
    is_deploy = (a_act5 == 1).float()
    logp_base = lp_act5 + is_act * lp_slot + is_deploy * lp_td
    act = torch.stack([a_act5, a_slot, a_tile, a_dir], dim=-1)
    return act, logp_base, value, next_mem


def trial_rank_key(tr: dict) -> tuple:
    """Strict lexicographic trial ranking: 3* > win > kills_ratio > ep_ret."""
    return (int(tr["3s"]), int(tr["win"]), float(tr["kr"]), float(tr["ret"]))


def trial_rloo_score(tr: dict) -> float:
    """Scalar RL return matching V7.1 / V9 combat & draft objective."""
    return float(tr["ret"]) + 4.0 * float(tr["win"]) + 4.0 * float(tr["3s"])


# ---------------------------------------------------------------------------
# Cumulative Failure-Priority Event Bank Merging (ExpA1 & ExpA2)
# ---------------------------------------------------------------------------

def _event_type_from_row(row: np.ndarray) -> int:
    return int(np.argmax(row[:6]))


def _event_priority(ev_type: int, weight: float, from_best: bool) -> float:
    """Priority order: [leak > op_death > boss > elite > air > spawn], tie-boost for best trial."""
    if ev_type == EV_LEAK:
        base = 60.0
    elif ev_type == EV_OP_DIED:
        base = 50.0
    elif ev_type == EV_ELITE_SPAWN:
        base = 40.0 if weight >= 2.9 else 30.0
    elif ev_type == EV_AIR_WAVE:
        base = 20.0
    else:
        base = 10.0
    return base + (2.0 if from_best else 0.0)


def extract_first_leak_sec(trial_info: dict | None) -> float | None:
    """Return earliest EV_LEAK timestamp (seconds) in trial_info, or None if no leaks."""
    if not trial_info or not trial_info.get("evFeats"):
        return None
    feats = np.asarray(trial_info["evFeats"], dtype=np.float32).reshape(N_EVENTS, EVENT_DIM)
    t_min = None
    for i in range(N_EVENTS):
        if feats[i, 14] < 0.5:
            continue
        if _event_type_from_row(feats[i]) == EV_LEAK:
            t_sec = float(feats[i, 7]) * 300.0
            if t_min is None or t_sec < t_min:
                t_min = t_sec
    return t_min


def merge_trial_reports(reports: list[dict], best_idx: int) -> tuple[dict, dict[str, dict]]:
    """Merge Event Banks & prevFailHeatmaps across trials 1..k-1 without losing critical failures."""
    assert len(reports) > 0
    best_rep = reports[best_idx]
    latest_rep = reports[-1]
    best_ti = best_rep["trial_info"]
    latest_ti = latest_rep["trial_info"]

    dedup: dict[tuple[int, int, int], tuple[float, float, np.ndarray, int]] = {}
    for r_idx, rep in enumerate(reports):
        ti = rep["trial_info"]
        feats = np.asarray(ti["evFeats"], dtype=np.float32).reshape(N_EVENTS, EVENT_DIM)
        tiles = np.asarray(ti["evTiles"], dtype=np.int16).reshape(N_EVENTS)
        is_best = (r_idx == best_idx)
        for s in range(N_EVENTS):
            row = feats[s]
            if row[14] < 0.5:
                continue
            ev_type = _event_type_from_row(row)
            if ev_type == EV_EP_SUMMARY:
                continue
            tile_i = int(tiles[s])
            t_sec = float(row[7]) * 300.0
            t_bin = int(round(t_sec / 3.0))
            key = (tile_i, ev_type, t_bin)
            prio = _event_priority(ev_type, float(row[13]), is_best)
            prev = dedup.get(key)
            if prev is None or (prio, float(row[13])) > (prev[0], prev[1]):
                dedup[key] = (prio, float(row[13]), row.copy(), tile_i)

    ranked = sorted(dedup.values(), key=lambda x: (-x[0], -x[1], float(x[2][7])))
    kept = sorted(ranked[: N_EVENTS - 1], key=lambda x: float(x[2][7]))

    ev_feats = np.zeros((N_EVENTS, EVENT_DIM), dtype=np.float32)
    ev_tiles = np.zeros((N_EVENTS,), dtype=np.int16)
    for i, (_, _, row, tile_i) in enumerate(kept):
        ev_feats[i] = row
        ev_tiles[i] = tile_i

    sum_slot = len(kept)
    if sum_slot < N_EVENTS:
        max_t_end = max(float(r["trial_info"].get("tTry1EndNorm", 0.0)) for r in reports)
        ev_feats[sum_slot, EV_EP_SUMMARY] = 1.0
        ev_feats[sum_slot, 6] = 0.0
        ev_feats[sum_slot, 7] = min(1.5, max_t_end)
        ev_feats[sum_slot, 10] = float(best_ti.get("prevAirRatio", 0.0))
        ev_feats[sum_slot, 11] = min(2.0, float(best_ti.get("prevHighDefRatio", 0.0)))
        ev_feats[sum_slot, 12] = min(1.0, float(best_ti.get("prevLeaksNorm", 0.0)))
        ev_feats[sum_slot, 13] = min(3.0, float(best_ti.get("prevKillsRatio", 0.0)))
        ev_feats[sum_slot, 14] = 1.0
        ev_tiles[sum_slot] = 0

    best_hm = np.asarray(best_ti["prevFailHeatmap"], dtype=np.float32)
    latest_hm = np.asarray(latest_ti["prevFailHeatmap"], dtype=np.float32)
    merged_hm = np.clip(np.maximum(best_hm, latest_hm), 0.0, 2.0)

    merged_tinfo = {
        "trialIdx": min(3, len(reports)),
        "prevWin": float(best_ti.get("prevWin", 0.0)),
        "prevLeaksNorm": float(best_ti.get("prevLeaksNorm", 0.0)),
        "prevKillsRatio": float(best_ti.get("prevKillsRatio", 0.0)),
        "prevAirRatio": float(best_ti.get("prevAirRatio", 0.0)),
        "prevHighDefRatio": float(best_ti.get("prevHighDefRatio", 0.0)),
        "tTry1EndNorm": max(float(r["trial_info"].get("tTry1EndNorm", 0.0)) for r in reports),
        "prevFailHeatmap": merged_hm.tolist(),
        "evFeats": ev_feats.reshape(-1).tolist(),
        "evTiles": ev_tiles.tolist(),
    }

    merged_perf: dict[str, dict] = {}
    for rep in reports:
        for item in rep.get("op_perf", []):
            oid = item["id"]
            if oid not in merged_perf:
                merged_perf[oid] = dict(item)
            else:
                prev = merged_perf[oid]
                merged_perf[oid] = {
                    "id": oid,
                    "deployed_ratio": 0.5 * prev["deployed_ratio"] + 0.5 * float(item["deployed_ratio"]),
                    "could_afford_unused": max(float(prev["could_afford_unused"]), float(item["could_afford_unused"])),
                    "died": max(float(prev["died"]), float(item["died"])),
                }
    for item in best_rep.get("op_perf", []):
        oid = item["id"]
        merged_perf[oid] = {
            "id": oid,
            "deployed_ratio": 0.5 * merged_perf[oid]["deployed_ratio"] + 0.5 * float(item["deployed_ratio"]),
            "could_afford_unused": float(item["could_afford_unused"]),
            "died": max(float(merged_perf[oid]["died"]), float(item["died"])),
        }

    return merged_tinfo, merged_perf


# ---------------------------------------------------------------------------
# DraftHead Sampling & Critic V(s_0) Value-Guided Draft Reranking
# ---------------------------------------------------------------------------

def build_draft_inputs(
    sc: dict,
    trial_info: dict | None,
    perf_by_id: dict[str, dict] | None,
    device: torch.device,
):
    """Build [1, ...] DraftHead input tensors including global stage_idx for Route-DAG pair_bias."""
    M = len(sc["op_ids"])
    g0 = apply_fail_heatmap_to_grid0(sc["grid0"], trial_info)
    g_t = torch.from_numpy(g0).unsqueeze(0).to(device)
    p_t = torch.from_numpy(sc["preview"]).unsqueeze(0).to(device)
    cf = np.zeros((1, M, OP_STATIC_DIM + DRAFT_PERF_DIM), dtype=np.float32)
    cf[0, :, :OP_STATIC_DIM] = sc["op_feats"]
    if perf_by_id:
        for i, oid in enumerate(sc["op_ids"]):
            if oid in perf_by_id:
                pf = perf_by_id[oid]
                cf[0, i, OP_STATIC_DIM + 0] = 1.0
                cf[0, i, OP_STATIC_DIM + 1] = float(pf["deployed_ratio"])
                cf[0, i, OP_STATIC_DIM + 2] = float(pf["could_afford_unused"])
                cf[0, i, OP_STATIC_DIM + 3] = float(pf["died"])
    cf_t = torch.from_numpy(cf).to(device)
    cv_t = torch.ones((1, M), device=device)
    si_t = torch.tensor([sc["stage_idx"]], dtype=torch.int32, device=device)

    ev_t = evt_t = None
    if trial_info is not None and trial_info.get("evFeats") is not None:
        ev_t = torch.tensor(trial_info["evFeats"], dtype=torch.float32, device=device).view(1, N_EVENTS, EVENT_DIM)
        evt_t = torch.tensor(trial_info["evTiles"], dtype=torch.int16, device=device).view(1, N_EVENTS)
    return g_t, p_t, cf_t, cv_t, ev_t, evt_t, si_t


@torch.no_grad()
def sample_draft_candidates_batch(
    policy: CommanderV9Policy,
    sc: dict,
    trial_info: dict | None,
    perf_by_id: dict[str, dict] | None,
    temps: list[float],
    top_ps: list[float],
    device: torch.device,
    amp_dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> tuple[list[list[str]], np.ndarray]:
    """Encode stage context ONCE with exact Route-DAG stage_idx, then sample len(temps) squads."""
    B = len(temps)
    M = len(sc["op_ids"])
    n_pick = min(N_SLOTS, M)
    use_amp = device.type == "cuda"

    g_t, p_t, cf_t, cv_t, ev_t, evt_t, si_t = build_draft_inputs(sc, trial_info, perf_by_id, device)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
        h_cand1, ctx1 = policy.draft_encode(
            g_t, p_t, cf_t, cv_t, events=ev_t, event_tiles=evt_t, stage_idx=si_t
        )
        h_cand = h_cand1.expand(B, -1, -1).contiguous()
        ctx_tokens = ctx1.expand(B, -1, -1).contiguous()
        avail = cv_t.expand(B, -1).clone()
        sel_embs = torch.zeros((B, n_pick, policy.d_model), device=device, dtype=h_cand.dtype)
        sel_valid = torch.zeros((B, n_pick), device=device, dtype=h_cand.dtype)
        b_idx = torch.arange(B, device=device)

        picks = []
        first_logits = None
        for k in range(n_pick):
            logits = policy.draft_step(h_cand, ctx_tokens, sel_embs, sel_valid, avail)
            if k == 0:
                first_logits = logits[0].float().cpu().numpy()
            a, _ = sample_masked_logits_batch(logits, temps, top_ps, generator=generator)
            picks.append(a)
            sel_embs = sel_embs.clone()
            sel_embs[:, k] = h_cand[b_idx, a]
            sel_valid = sel_valid.clone()
            sel_valid[:, k] = 1.0
            avail = avail.clone()
            avail[b_idx, a] = 0.0

    picks_np = torch.stack(picks, dim=1).cpu().numpy()
    squads = [[sc["op_ids"][int(idx)] for idx in row] for row in picks_np]
    return squads, first_logits


def generate_targeted_mutations(
    base_squad: list[str],
    op_perf: list[dict],
    sc: dict,
    first_logits: np.ndarray,
    n_mutants: int,
    rng: np.random.Generator,
) -> list[list[str]]:
    """Generate 1-2 op targeted mutations swapping out lowest-deployed/unused/died ops."""
    pool_ids = sc["op_ids"]
    if len(pool_ids) <= len(base_squad):
        return []

    perf_map = {x["id"]: x for x in op_perf}
    scored = []
    for pos, oid in enumerate(base_squad):
        pf = perf_map.get(oid, {"deployed_ratio": 0.5, "could_afford_unused": 0.0, "died": 0.0})
        badness = (
            2.0 * float(pf.get("could_afford_unused", 0.0))
            + 1.2 * (1.0 - float(pf.get("deployed_ratio", 0.5)))
            + 0.8 * float(pf.get("died", 0.0))
        )
        scored.append((badness, pos, oid))
    scored.sort(key=lambda x: -x[0])

    in_sq = set(base_squad)
    unused_idx = [i for i, oid in enumerate(pool_ids) if oid not in in_sq]
    if not unused_idx:
        return []

    u_logits = np.array([first_logits[i] for i in unused_idx], dtype=np.float64)
    u_logits = u_logits - u_logits.max()
    u_probs = np.exp(u_logits / 1.1)
    u_probs = u_probs / max(1e-12, u_probs.sum())

    mutants = []
    for m_i in range(n_mutants):
        n_swap = 1 if (m_i % 2 == 0 or len(unused_idx) < 2) else 2
        sq = list(base_squad)
        if m_i < 2:
            drop_positions = [scored[j][1] for j in range(min(n_swap, len(scored)))]
        else:
            top_bad = [x[1] for x in scored[: min(4, len(scored))]]
            drop_positions = rng.choice(top_bad, size=min(n_swap, len(top_bad)), replace=False).tolist()
        repl_choices = rng.choice(len(unused_idx), size=len(drop_positions), replace=False, p=u_probs)
        for dp, rc in zip(drop_positions, repl_choices):
            sq[dp] = pool_ids[unused_idx[int(rc)]]
        mutants.append(sq)
    return mutants


@torch.no_grad()
def score_squads_with_critic_v0(
    vec_env: AueVecEnvV9,
    policy: CommanderV9Policy,
    stage_id: str,
    stage_seed: int,
    candidates: list[list[str]],
    trial_info: dict | None,
    device: torch.device,
    amp_dtype: torch.dtype,
    adapter: MicroTTTAdapterV9 | None = None,
) -> np.ndarray:
    """Evaluate exact t=0 combat Critic V(s_0) for every candidate squad with Route-DAG pair_bias
    and exact initial 8F+8S GRU memory (+ adapter.delta_h_mem_0 if active).
    """
    n_cands = len(candidates)
    if n_cands == 0:
        return np.zeros((0,), dtype=np.float32)

    n_envs = vec_env.num_envs
    use_amp = device.type == "cuda"
    values = np.zeros((n_cands,), dtype=np.float32)

    for start in range(0, n_cands, n_envs):
        chunk = candidates[start : start + n_envs]
        real_n = len(chunk)
        specs = []
        for sq in chunk:
            sp = {"stage_id": stage_id, "domain_rand": False, "seed": stage_seed, "squad_ids": sq}
            if trial_info is not None:
                sp["is_try2"] = True
                sp["trial_info"] = trial_info
            specs.append(sp)
        while len(specs) < n_envs:
            specs.append(dict(specs[-1]))

        obs = vec_env.reset(domain_rand=False, stage_id=stage_id, specs=specs)
        obs_slice = {k: v[:real_n].copy() for k, v in obs.items()}
        obs_t = obs_to_torch(obs_slice, device)
        h0 = policy.init_memory(real_n, device)
        if adapter is not None:
            h0 = h0 + adapter.delta_h_mem_0.detach().to(device=device, dtype=h0.dtype).expand(real_n, -1, -1)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            h_glob, h_squad, _, h_lat, _, _ = policy._backbone_tensors(
                obs_t["grid"], obs_t["squad"], obs_t["global"],
                obs_t["entities"], obs_t["entity_tiles"], obs_t["events"], obs_t["event_tiles"],
                stage_idx=obs_t["stage_idx"],
            )
            h_glob, _, _ = policy._apply_memory_step(h_glob, h_squad, h_lat, h0)
            v0, _ = policy.value_head(h_glob)
        values[start : start + real_n] = v0.float().cpu().numpy()

    return values


def select_value_guided_squad(
    vec_env: AueVecEnvV9,
    policy: CommanderV9Policy,
    stage_id: str,
    stage_seed: int,
    sc: dict,
    trial_info: dict | None,
    perf_by_id: dict[str, dict] | None,
    best_squad: list[str] | None,
    best_op_perf: list[dict] | None,
    tried_squad_sets: list[frozenset[str]],
    n_candidates: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    rng: np.random.Generator,
    torch_gen: torch.Generator,
    adapter: MicroTTTAdapterV9 | None = None,
) -> tuple[list[str], float, int]:
    """Generate M diverse squads (greedy + nucleus + 1-2 op targeted mutations), filter for
    >=2 ops distinct from tried squads, and pick highest Critic V(s_0).
    """
    n_mut = 5 if (best_squad is not None and best_op_perf is not None) else 0
    n_draft = max(4, n_candidates - n_mut)
    temps = [0.0] + [0.70 + 0.35 * (i / max(1, n_draft - 2)) for i in range(n_draft - 1)]
    top_ps = [1.0] + [0.90] * (n_draft - 1)

    raw_cands, first_logits = sample_draft_candidates_batch(
        policy, sc, trial_info, perf_by_id, temps, top_ps, device, amp_dtype, generator=torch_gen
    )
    if n_mut > 0 and best_squad is not None and best_op_perf is not None:
        raw_cands.extend(generate_targeted_mutations(best_squad, best_op_perf, sc, first_logits, n_mut, rng))

    unique_cands: list[list[str]] = []
    seen_sets: set[frozenset[str]] = set()
    for sq in raw_cands:
        fs = frozenset(sq)
        if fs not in seen_sets:
            seen_sets.add(fs)
            unique_cands.append(sq)

    def filter_by_min_diff(min_diff: int) -> list[list[str]]:
        if not tried_squad_sets:
            return unique_cands
        return [sq for sq in unique_cands if all(len(frozenset(sq) - ts) >= min_diff for ts in tried_squad_sets)]

    pool_cands = filter_by_min_diff(2) or filter_by_min_diff(1) or unique_cands
    v0s = score_squads_with_critic_v0(
        vec_env, policy, stage_id, stage_seed, pool_cands, trial_info, device, amp_dtype, adapter=adapter
    )
    best_i = int(np.argmax(v0s))
    return pool_cands[best_i], float(v0s[best_i]), len(pool_cands)


# ---------------------------------------------------------------------------
# Micro-TTT-RLOO Adapter (~144K Params, Rank-8 LoRA, Exact Identity Init, Zero Base Mutation)
# ---------------------------------------------------------------------------

class LoRARankHook(nn.Module):
    """Rank-r zero-init LoRA residual (B=0 -> exact identity at init) attached via forward hook."""

    def __init__(self, in_features: int, out_features: int, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = float(alpha) / float(rank)

    def hook_fn(self, _module: nn.Module, inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        x = inputs[0]
        delta = F.linear(F.linear(x.to(self.A.dtype), self.A), self.B) * self.scale
        return output + delta.to(output.dtype)


class FiLMNormHook(nn.Module):
    """LayerNorm output FiLM residual: y * (1 + gamma) + beta, zero-init -> exact identity."""

    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def hook_fn(self, _module: nn.Module, _inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        return output * (1.0 + self.gamma.to(output.dtype)) + self.beta.to(output.dtype)


class ScaleOutputHook(nn.Module):
    """Per-channel residual scale on attention output: y * (1 + s), zero-init -> exact identity."""

    def __init__(self, dim: int):
        super().__init__()
        self.delta = nn.Parameter(torch.zeros(dim))

    def hook_fn(self, _module: nn.Module, _inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        return output * (1.0 + self.delta.to(output.dtype))


class MicroTTTAdapterV9(nn.Module):
    """~144K-param per-stage exact-identity Test-Time Training adapter for CommanderV9Policy (d=448).

    Attached strictly through temporary PyTorch forward hooks inside `with adapter.attach(policy):`
    so the frozen ~77.6M base model weights & MoE router_bias buffers are NEVER mutated!

    Default rank=8 budget breakdown (143,864 trainable params, ~0.185% of V9a-1):
      1. delta_h_mem_0 [1, 16, 448] = 0 (8F+8S initial memory offset)       7,168
      2. LayerNorm FiLM (gamma=0, beta=0) on blocks[4..5] + output/mem      8,064
      3. Event-Bank cross-attn residual scales (blocks[2,5].cross_ev)         896
      4. Rank-8 zero-init LoRA on selected linear layers:
         - Event-Bank: event_enc.{0,3}, blocks.{2,5}.cross_ev.{q,v,o}      53,880
         - Late backbone & memory: blocks.5.self_attn.{q,v,o},
           mem_sa.{q,o}, mem_to_glob.2                                     43,008
         - Action/Slot/Tile-Dir heads: action_head.{0,2}, slot_q, tile_q,
           td_sq_proj, td_gr_proj, td_geom_proj, td_out                    30,848
    Total = 143,864 trainable params!
    """

    def __init__(self, policy: CommanderV9Policy, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        D = policy.d_model
        self.rank = rank
        self.alpha = alpha
        self.delta_h_mem_0 = nn.Parameter(torch.zeros(1, policy.n_latents, D))

        self.loras = nn.ModuleDict()
        self.films = nn.ModuleDict()
        self.scales = nn.ModuleDict()
        self._lora_targets: list[tuple[str, str]] = []
        self._film_targets: list[tuple[str, str]] = []
        self._scale_targets: list[tuple[str, str]] = []

        def add_lora(key: str, mod_path: str):
            mod = self._resolve(policy, mod_path)
            assert isinstance(mod, nn.Linear), f"{mod_path} is not nn.Linear"
            self.loras[key] = LoRARankHook(mod.in_features, mod.out_features, rank=rank, alpha=alpha)
            self._lora_targets.append((key, mod_path))

        def add_film(key: str, mod_path: str):
            mod = self._resolve(policy, mod_path)
            assert isinstance(mod, nn.LayerNorm), f"{mod_path} is not nn.LayerNorm"
            dim = mod.normalized_shape[0]
            self.films[key] = FiLMNormHook(dim)
            self._film_targets.append((key, mod_path))

        def add_scale(key: str, mod_path: str, dim: int):
            self._resolve(policy, mod_path)
            self.scales[key] = ScaleOutputHook(dim)
            self._scale_targets.append((key, mod_path))

        # 1. LayerNorm FiLM on final 2 Perceiver blocks + output/memory norms
        add_film("b4_sa", "blocks.4.sa_norm")
        add_film("b4_ffn", "blocks.4.ffn_norm")
        add_film("b5_ceq", "blocks.5.ce_norm_q")
        add_film("b5_cekv", "blocks.5.ce_norm_kv")
        add_film("b5_sa", "blocks.5.sa_norm")
        add_film("b5_ffn", "blocks.5.ffn_norm")
        add_film("core_out", "core_out_norm")
        add_film("grid_out", "grid_out_norm")
        add_film("mem_out", "mem_norm")

        # 2. Event-Bank encoder & cross-attention Rank-8 LoRA + residual scales
        add_lora("ev_enc0", "event_enc.0")
        add_lora("ev_enc3", "event_enc.3")
        for bi in (2, 5):
            for proj in ("q_proj", "v_proj", "o_proj"):
                add_lora(f"b{bi}_cev_{proj}", f"blocks.{bi}.cross_ev.{proj}")
            add_scale(f"b{bi}_cev_scale", f"blocks.{bi}.cross_ev", D)

        # 3. Late Perceiver & 8F+8S working memory Rank-8 LoRA
        for proj in ("q_proj", "v_proj", "o_proj"):
            add_lora(f"b5_sa_{proj}", f"blocks.5.self_attn.{proj}")
        for proj in ("q_proj", "o_proj"):
            add_lora(f"msa_{proj}", f"mem_sa.{proj}")
        add_lora("m2g_2", "mem_to_glob.2")

        # 4. Action, Slot, and Joint (Tile, Dir) Head Rank-8 LoRA
        add_lora("act5_0", "action_head.0")
        add_lora("act5_2", "action_head.2")
        add_lora("slot_q", "slot_q")
        add_lora("tile_q", "tile_q")
        add_lora("td_sq", "td_sq_proj")
        add_lora("td_gr", "td_gr_proj")
        add_lora("td_geom", "td_geom_proj")
        add_lora("td_out", "td_out")

    @staticmethod
    def _resolve(root: nn.Module, path: str) -> nn.Module:
        cur: Any = root
        for part in path.split("."):
            cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
        return cur

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @contextmanager
    def attach(self, policy: nn.Module):
        """Attach all adapter forward hooks to `policy` and guarantee clean removal on exit."""
        handles = []
        try:
            for key, path in self._lora_targets:
                mod = self._resolve(policy, path)
                handles.append(mod.register_forward_hook(self.loras[key].hook_fn))
            for key, path in self._film_targets:
                mod = self._resolve(policy, path)
                handles.append(mod.register_forward_hook(self.films[key].hook_fn))
            for key, path in self._scale_targets:
                mod = self._resolve(policy, path)
                handles.append(mod.register_forward_hook(self.scales[key].hook_fn))
            yield
        finally:
            for h in handles:
                h.remove()


@contextmanager
def _null_context():
    yield


# ---------------------------------------------------------------------------
# Episode Rollout Runners (Single-Env, Clutch, and Parallel G-Env Trajectory)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_single_combat_episode(
    env: AueVecEnvV9,
    policy: CommanderV9Policy,
    spec: dict,
    device: torch.device,
    amp_dtype: torch.dtype,
    temp: float = 0.0,
    top_p: float = 1.0,
    clutch_step: int | None = None,
    clutch_temp: float = 0.65,
    clutch_top_p: float = 0.85,
    adapter: MicroTTTAdapterV9 | None = None,
    generator: torch.Generator | None = None,
) -> tuple[dict, dict]:
    """Run 1 complete episode on slot 0 of `env` with fresh 8F+8S GRU reset."""
    n_envs = env.num_envs
    specs = [spec] * n_envs
    obs = env.reset(domain_rand=False, stage_id=spec["stage_id"], specs=specs)

    # Fix 2: Explicit zero reset of all 16 (8F + 8S) GRU memory slots at trial start
    h_mem = policy.init_memory(1, device)
    if adapter is not None:
        h_mem = h_mem + adapter.delta_h_mem_0.detach().to(device=device, dtype=h_mem.dtype)

    use_amp = device.type == "cuda"
    ep_ret = 0.0
    steps = 0
    done = False
    last_info = None

    ctx = adapter.attach(policy) if adapter is not None else _null_context()
    with ctx, torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
        while not done:
            cur_t, cur_p = temp, top_p
            if clutch_step is not None and steps >= clutch_step:
                cur_t, cur_p = clutch_temp, clutch_top_p
            obs0 = {k: v[:1].copy() for k, v in obs.items()}
            act_t, _, _, h_mem = policy_act_step_custom(
                policy, obs_to_torch(obs0, device), h_mem, [cur_t], [cur_p], generator=generator
            )
            act_np = np.zeros((n_envs, 4), dtype=np.int64)
            act_np[0] = act_t[0].cpu().numpy()
            obs, rew, dones, infos = env.step(act_np, auto_reset=False, domain_rand=False, stage_id=spec["stage_id"])
            ep_ret += float(rew[0])
            done = bool(dones[0])
            last_info = infos
            steps += 1

    rep = env.get_trial_report(0)
    res = {
        "win": int(last_info["win"][0] > 0.5),
        "3s": int(last_info["three_star"][0] > 0.5),
        "kr": float(last_info["kills_ratio"][0]),
        "leaks": int(round(float(last_info["leaks"][0]))),
        "ret": float(ep_ret),
        "steps": int(steps),
        "squad_ids": list(spec.get("squad_ids", [])),
    }
    return res, rep


@torch.no_grad()
def run_parallel_ttt_batch(
    vec_env: AueVecEnvV9,
    policy: CommanderV9Policy,
    adapter: MicroTTTAdapterV9,
    specs: list[dict],
    temps: list[float],
    top_ps: list[float],
    device: torch.device,
    amp_dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """Run G parallel practice episodes on `vec_env` and record exact trajectories including `stage_idx`."""
    G = len(specs)
    n_envs = vec_env.num_envs
    assert G <= n_envs, f"G={G} exceeds vec_env.num_envs={n_envs}"

    full_specs = list(specs) + [specs[-1]] * (n_envs - G)
    obs = vec_env.reset(domain_rand=False, stage_id=specs[0]["stage_id"], specs=full_specs)

    # Fix 2: Fresh 8F+8S GRU reset + adapter delta_h_mem_0
    h_mem = policy.init_memory(G, device) + adapter.delta_h_mem_0.detach().to(device=device, dtype=torch.float32).expand(G, -1, -1)
    use_amp = device.type == "cuda"

    active = np.ones(G, dtype=bool)
    ep_rets = np.zeros(G, dtype=np.float64)
    ep_steps = np.zeros(G, dtype=np.int32)
    final_infos: list[dict | None] = [None] * G

    # Fix 1: Include `stage_idx` in trajectory buffer so eval_chunk() routes exact Route-DAG pair_bias!
    buf_obs = {
        k: [] for k in (
            "grid", "squad", "global", "entities", "entity_tiles",
            "events", "event_tiles", "mask_type", "mask_slot", "mask_tile", "dir_bias", "stage_idx",
        )
    }
    buf_act, buf_logp, buf_val, buf_rew, buf_done, buf_valid = [], [], [], [], [], []
    g_arange = np.arange(G)

    with adapter.attach(policy), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
        while bool(active.any()):
            valid_now = active.copy()
            obs_g = {k: v[:G].copy() for k, v in obs.items()}
            act_t, logp_t, val_t, h_next = policy_act_step_custom(
                policy, obs_to_torch(obs_g, device), h_mem, temps, top_ps, generator=generator
            )
            act_g = act_t.cpu().numpy()
            act_g[~valid_now] = 0

            for k in buf_obs:
                if k == "dir_bias":
                    buf_obs[k].append(obs_g["dir_bias"][g_arange, act_g[:, 1]].copy())
                else:
                    buf_obs[k].append(obs_g[k])
            buf_act.append(act_g.copy())
            buf_logp.append(logp_t.float().cpu().numpy())
            buf_val.append(val_t.float().cpu().numpy())
            buf_valid.append(valid_now.astype(np.float32))

            act_full = np.zeros((n_envs, 4), dtype=np.int64)
            act_full[:G] = act_g
            obs, rew, dones, infos = vec_env.step(
                act_full, auto_reset=False, domain_rand=False, stage_id=specs[0]["stage_id"]
            )

            rew_g = rew[:G].copy()
            done_g = dones[:G].copy()
            rew_g[~valid_now] = 0.0
            # Ensure completed envs remain marked done=1.0 so GRU stays zeroed after episode end
            done_g[~valid_now] = True
            buf_rew.append(rew_g)
            buf_done.append(done_g.astype(np.float32))

            for i in range(G):
                if valid_now[i]:
                    ep_rets[i] += float(rew_g[i])
                    ep_steps[i] += 1
                    if done_g[i]:
                        active[i] = False
                        final_infos[i] = {
                            "win": int(infos["win"][i] > 0.5),
                            "3s": int(infos["three_star"][i] > 0.5),
                            "kr": float(infos["kills_ratio"][i]),
                            "leaks": int(round(float(infos["leaks"][i]))),
                            "ret": float(ep_rets[i]),
                            "steps": int(ep_steps[i]),
                            "squad_ids": list(specs[i].get("squad_ids", [])),
                        }

            keep_t = torch.from_numpy((1.0 - done_g.astype(np.float32))).to(device).view(G, 1, 1)
            h_mem = h_next * keep_t

    reports = [vec_env.get_trial_report(i) for i in range(G)]
    results = [fi for fi in final_infos]
    traj = {
        "obs": {k: np.stack(v, axis=0) for k, v in buf_obs.items()},
        "act": np.stack(buf_act, axis=0),
        "old_logp": np.stack(buf_logp, axis=0),
        "val": np.stack(buf_val, axis=0),
        "rew": np.stack(buf_rew, axis=0),
        "done": np.stack(buf_done, axis=0),
        "valid": np.stack(buf_valid, axis=0),
    }
    return results, reports, traj


# ---------------------------------------------------------------------------
# Micro-TTT-RLOO Gradient Update (5 Steps, KL=0.15, Frozen Base)
# ---------------------------------------------------------------------------

def safe_kl_categorical(cur_logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    """Exact reverse KL(pi_cur || pi_ref) safe for -1e4 masked logits."""
    lp = F.log_softmax(cur_logits.float(), dim=-1)
    lq = F.log_softmax(ref_logits.float(), dim=-1)
    p = lp.exp()
    return torch.where(p > 1e-8, p * (lp - lq), torch.zeros_like(p)).sum(dim=-1)


def compute_rloo_blended_advantages(
    results: list[dict],
    traj: dict,
    gamma: float = 0.995,
    gae_lam: float = 0.95,
    rloo_weight: float = 0.60,
) -> np.ndarray:
    """Compute blended advantage: 0.60 * RLOO_group_norm + 0.40 * Critic_GAE_norm -> [L, G]."""
    L, G = traj["rew"].shape
    scores = np.array([trial_rloo_score(r) for r in results], dtype=np.float32)

    if G > 1:
        rloo_raw = (scores - scores.mean()) * (float(G) / float(G - 1))
        r_std = float(np.std(rloo_raw))
        scale = r_std / (r_std + 0.05) if r_std < 0.05 else 1.0
        rloo_norm = (rloo_raw / (r_std + 1e-4)) * scale
        eff_rloo_w = rloo_weight
    else:
        rloo_norm = np.zeros(G, dtype=np.float32)
        eff_rloo_w = 0.0

    rew = traj["rew"]
    val = traj["val"]
    done = traj["done"]
    valid = traj["valid"]
    gae = np.zeros((L, G), dtype=np.float32)
    last_adv = np.zeros(G, dtype=np.float32)
    for t in range(L - 1, -1, -1):
        next_v = val[t + 1] if (t + 1 < L) else np.zeros(G, dtype=np.float32)
        non_term = 1.0 - done[t]
        delta = rew[t] + gamma * next_v * non_term - val[t]
        last_adv = delta + gamma * gae_lam * non_term * last_adv
        gae[t] = last_adv * valid[t]

    v_mask = valid > 0.5
    if v_mask.any():
        g_vals = gae[v_mask]
        gae_norm = (gae - float(g_vals.mean())) / (float(g_vals.std()) + 1e-4)
    else:
        gae_norm = gae

    blended = eff_rloo_w * rloo_norm.reshape(1, G) + (1.0 - eff_rloo_w) * gae_norm
    blended = np.clip(blended, -4.0, 4.0) * valid
    return blended.astype(np.float32)


def run_micro_ttt_update(
    policy: CommanderV9Policy,
    adapter: MicroTTTAdapterV9,
    opt: torch.optim.Optimizer,
    results: list[dict],
    traj: dict,
    device: torch.device,
    amp_dtype: torch.dtype,
    grad_steps: int = 5,
    kl_coef: float = 0.15,
    ent_coef: float = 0.005,
    chunk_len: int = 16,
) -> dict:
    """Run `grad_steps` AdamW updates on ONLY `adapter` params using chunked TBPTT + RLOO + KL."""
    L, G = traj["rew"].shape
    adv_np = compute_rloo_blended_advantages(results, traj)
    total_valid = float(max(1.0, traj["valid"].sum()))
    use_amp = device.type == "cuda"

    # Precompute frozen base policy reference logits for exact KL(pi_adapted || pi_base) (hooks detached!)
    base_chunks = []
    policy.eval()
    with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
        h_base = policy.init_memory(G, device)
        for s in range(0, L, chunk_len):
            e = min(L, s + chunk_len)
            c_obs = obs_to_torch({k: v[s:e] for k, v in traj["obs"].items()}, device)
            c_act = torch.from_numpy(traj["act"][s:e]).long().to(device)
            c_done = torch.from_numpy(traj["done"][s:e]).float().to(device)
            _, _, _, _, _, _, _, parts, h_base = policy.eval_chunk(c_obs, c_act, c_done, h_base)
            _, _, _, a5_ref, sl_ref, td_ref = parts
            base_chunks.append((a5_ref.detach(), sl_ref.detach(), td_ref.detach()))

    adapter.train()
    adapter_params = [p for p in adapter.parameters() if p.requires_grad]
    stats = {"pg": [], "kl": [], "ent": [], "grad_norm": [], "finite": True}

    for _step in range(grad_steps):
        opt.zero_grad(set_to_none=True)
        step_pg = 0.0
        step_kl = 0.0
        step_ent = 0.0

        with adapter.attach(policy):
            h_cur = policy.init_memory(G, device) + adapter.delta_h_mem_0.to(dtype=torch.float32).expand(G, -1, -1)

            for ci, s in enumerate(range(0, L, chunk_len)):
                e = min(L, s + chunk_len)
                c_obs = obs_to_torch({k: v[s:e] for k, v in traj["obs"].items()}, device)
                c_act = torch.from_numpy(traj["act"][s:e]).long().to(device)
                c_done = torch.from_numpy(traj["done"][s:e]).float().to(device)
                c_old_lp = torch.from_numpy(traj["old_logp"][s:e]).float().to(device)
                c_adv = torch.from_numpy(adv_np[s:e]).float().to(device)
                c_val_m = torch.from_numpy(traj["valid"][s:e]).float().to(device)
                a5_ref, sl_ref, td_ref = base_chunks[ci]

                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    new_lp, ent, _, _, _, _, _, parts, h_next = policy.eval_chunk(c_obs, c_act, c_done, h_cur)
                    _, _, _, a5_cur, sl_cur, td_cur = parts

                    log_r = (new_lp.float() - c_old_lp).clamp(-5.0, 5.0)
                    ratio = log_r.exp()
                    pg = torch.max(-c_adv * ratio, -c_adv * torch.clamp(ratio, 0.8, 1.2))

                    is_act = (c_act[..., 0] > 0).float()
                    is_dep = (c_act[..., 0] == 1).float()
                    kl_step = (
                        safe_kl_categorical(a5_cur, a5_ref)
                        + is_act * safe_kl_categorical(sl_cur, sl_ref)
                        + is_dep * safe_kl_categorical(td_cur, td_ref)
                    )

                    chunk_loss = ((pg + kl_coef * kl_step - ent_coef * ent.float()) * c_val_m).sum() / total_valid

                chunk_loss.backward()
                h_cur = h_next  # eval_chunk returns h_next.detach() -> exact chunked TBPTT!

                step_pg += float((pg.detach() * c_val_m).sum().item()) / total_valid
                step_kl += float((kl_step.detach() * c_val_m).sum().item()) / total_valid
                step_ent += float((ent.detach().float() * c_val_m).sum().item()) / total_valid

        for p in adapter_params:
            if p.grad is not None and not torch.isfinite(p.grad).all():
                stats["finite"] = False
                raise RuntimeError("Non-finite gradient detected in MicroTTTAdapterV9!")

        gnorm = float(nn.utils.clip_grad_norm_(adapter_params, 1.0).item())
        if not math.isfinite(gnorm):
            stats["finite"] = False
            raise RuntimeError(f"Non-finite grad norm in MicroTTTAdapterV9: {gnorm}")
        opt.step()

        stats["pg"].append(step_pg)
        stats["kl"].append(step_kl)
        stats["ent"].append(step_ent)
        stats["grad_norm"].append(gnorm)

    adapter.eval()
    return {
        "pg": round(float(np.mean(stats["pg"])), 4),
        "kl": round(float(np.mean(stats["kl"])), 4),
        "ent": round(float(np.mean(stats["ent"])), 4),
        "grad_norm_mean": round(float(np.mean(stats["grad_norm"])), 4),
        "grad_norm_max": round(float(np.max(stats["grad_norm"])), 4),
        "finite": stats["finite"],
    }


# ---------------------------------------------------------------------------
# The 4 Strictly Matched Evaluation Methods
# ---------------------------------------------------------------------------

def eval_stage_t1_fixed(
    env: AueVecEnvV9,
    policy: CommanderV9Policy,
    stage_id: str,
    stage_seed: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict:
    """Method 1 (T1-Fixed): 1 trial deterministic greedy baseline with fixed balanced squad."""
    spec = {"stage_id": stage_id, "domain_rand": False, "seed": stage_seed}
    res, _ = run_single_combat_episode(env, policy, spec, device, amp_dtype, temp=0.0, top_p=1.0)
    return {"trials": [res], "extra": {}}


def eval_stage_passk_naive(
    env: AueVecEnvV9,
    policy: CommanderV9Policy,
    stage_id: str,
    stage_seed: int,
    sc: dict,
    k_max: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
) -> dict:
    """Method 2 (Pass@12-Naive): Equal-budget control (stochastic Draft T=0.85, single-trial overwrite, combat T=0.35)."""
    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(seed)

    trials = []
    prev_rep = None

    for k in range(1, k_max + 1):
        t_info = prev_rep["trial_info"] if prev_rep is not None else None
        perf_by_id = {x["id"]: x for x in prev_rep["op_perf"]} if prev_rep is not None else None

        squads, _ = sample_draft_candidates_batch(
            policy, sc, t_info, perf_by_id, temps=[0.85], top_ps=[1.0],
            device=device, amp_dtype=amp_dtype, generator=torch_gen,
        )
        sq = squads[0]
        spec = {"stage_id": stage_id, "domain_rand": False, "seed": stage_seed, "squad_ids": sq}
        if t_info is not None:
            spec["is_try2"] = True
            spec["trial_info"] = t_info

        combat_t = 0.0 if k == 1 else 0.35
        res, rep = run_single_combat_episode(
            env, policy, spec, device, amp_dtype,
            temp=combat_t, top_p=1.0, generator=torch_gen,
        )
        trials.append(res)
        prev_rep = rep  # Single-trial overwrite ONLY (no cumulative merging!)
        if res["3s"] == 1:
            break

    return {"trials": trials, "extra": {}}


def eval_stage_expA1_search(
    vec_env: AueVecEnvV9,
    policy: CommanderV9Policy,
    stage_id: str,
    stage_seed: int,
    sc: dict,
    k_max: int,
    n_draft_cands: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
) -> dict:
    """Method 3 (ExpA1-Search): Cumulative Failure-Priority Event Bank + V(s_0) Draft Beam + Late-Wave Clutch."""
    rng = np.random.default_rng(seed)
    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(seed + 17)

    trials: list[dict] = []
    reports: list[dict] = []
    tried_sets: list[frozenset[str]] = []
    clutch_retries_on_best: dict[frozenset[str], int] = {}
    v0_log: list[float | None] = []
    best_idx = -1

    for k in range(1, k_max + 1):
        merged_tinfo = None
        merged_perf = None
        best_sq = None
        best_op_perf = None
        if reports:
            merged_tinfo, merged_perf = merge_trial_reports(reports, best_idx)
            best_sq = trials[best_idx]["squad_ids"]
            best_op_perf = reports[best_idx]["op_perf"]

        near_miss = (best_idx >= 0) and (trials[best_idx]["kr"] >= 0.75)
        best_fs = frozenset(best_sq) if best_sq is not None else None
        do_clutch_same_sq = (
            near_miss
            and best_fs is not None
            and clutch_retries_on_best.get(best_fs, 0) < 1
        )

        if do_clutch_same_sq:
            sq = list(best_sq)
            clutch_retries_on_best[best_fs] = clutch_retries_on_best.get(best_fs, 0) + 1
            v0_log.append(None)  # Fix 4: strict JSON null instead of NaN
        else:
            sq, v0_sel, _ = select_value_guided_squad(
                vec_env, policy, stage_id, stage_seed, sc,
                merged_tinfo, merged_perf, best_sq, best_op_perf,
                tried_sets, n_draft_cands, device, amp_dtype, rng, torch_gen,
            )
            tried_sets.append(frozenset(sq))
            v0_log.append(round(v0_sel, 3))

        spec = {"stage_id": stage_id, "domain_rand": False, "seed": stage_seed, "squad_ids": sq}
        if merged_tinfo is not None:
            spec["is_try2"] = True
            spec["trial_info"] = merged_tinfo

        clutch_step = None
        base_temp, base_top_p = 0.0, 1.0
        if near_miss:
            t_leak = extract_first_leak_sec(reports[best_idx]["trial_info"])
            prev_len = max(1, int(trials[best_idx]["steps"]))
            step_65 = int(round(0.65 * prev_len))
            if t_leak is not None:
                clutch_step = min(max(0, int(round(t_leak - 20.0))), step_65)
            else:
                clutch_step = step_65
            base_temp, base_top_p = 0.0, 1.0
        elif k >= 2:
            base_temp = 0.25 if (k % 2 == 0) else 0.0
            base_top_p = 0.90 if (k % 2 == 0) else 1.0

        res, rep = run_single_combat_episode(
            vec_env, policy, spec, device, amp_dtype,
            temp=base_temp, top_p=base_top_p,
            clutch_step=clutch_step, clutch_temp=0.65, clutch_top_p=0.85,
            generator=torch_gen,
        )
        trials.append(res)
        reports.append(rep)
        if best_idx < 0 or trial_rank_key(res) > trial_rank_key(trials[best_idx]):
            best_idx = len(trials) - 1

        if res["3s"] == 1:
            break

    return {"trials": trials, "extra": {"v0_scores": v0_log}}


def eval_stage_expA2_micro_ttt(
    vec_env: AueVecEnvV9,
    policy: CommanderV9Policy,
    stage_id: str,
    stage_seed: int,
    sc: dict,
    k_max: int,
    n_draft_cands: int,
    ttt_group: int,
    ttt_grad_steps: int,
    ttt_lr: float,
    ttt_kl_coef: float,
    ttt_rank: int,
    base_sha256: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
) -> dict:
    """Method 4 (ExpA2-MicroTTT): Per-Stage Rank-8 ~144K Adapter + Episodic Reset + SHA256 Guard."""
    rng = np.random.default_rng(seed)
    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(seed + 31)

    adapter = MicroTTTAdapterV9(policy, rank=ttt_rank, alpha=16.0).to(device)
    adapter_params_count = adapter.num_trainable_params()
    opt = torch.optim.AdamW(adapter.parameters(), lr=ttt_lr, weight_decay=1e-4, eps=1e-5)

    trials: list[dict] = []
    reports: list[dict] = []
    tried_sets: list[frozenset[str]] = []
    ttt_round_logs: list[dict] = []
    best_idx = -1
    active_sq: list[str] | None = None

    try:
        while len(trials) < k_max:
            rem = k_max - len(trials)
            merged_tinfo = None
            merged_perf = None
            best_sq = None
            best_op_perf = None
            if reports:
                merged_tinfo, merged_perf = merge_trial_reports(reports, best_idx)
                best_sq = trials[best_idx]["squad_ids"]
                best_op_perf = reports[best_idx]["op_perf"]

            if active_sq is None or (best_idx >= 0 and trials[best_idx]["kr"] < 0.75 and rem > 1):
                with adapter.attach(policy):
                    sq_new, _, _ = select_value_guided_squad(
                        vec_env, policy, stage_id, stage_seed, sc,
                        merged_tinfo, merged_perf, best_sq, best_op_perf,
                        tried_sets, n_draft_cands, device, amp_dtype, rng, torch_gen,
                        adapter=adapter,
                    )
                active_sq = sq_new
                tried_sets.append(frozenset(active_sq))

            base_spec = {"stage_id": stage_id, "domain_rand": False, "seed": stage_seed, "squad_ids": active_sq}
            if merged_tinfo is not None:
                base_spec["is_try2"] = True
                base_spec["trial_info"] = merged_tinfo

            if rem == 1:
                res, rep = run_single_combat_episode(
                    vec_env, policy, base_spec, device, amp_dtype,
                    temp=0.0, top_p=1.0, adapter=adapter, generator=torch_gen,
                )
                trials.append(res)
                reports.append(rep)
                if best_idx < 0 or trial_rank_key(res) > trial_rank_key(trials[best_idx]):
                    best_idx = len(trials) - 1
                break

            # Leave 1 slot for the final deterministic greedy evaluation (works cleanly for k_max=2 AND k_max=12!)
            if rem > ttt_group:
                G_cur = ttt_group
            else:
                G_cur = max(1, rem - 1)
            G_cur = min(G_cur, vec_env.num_envs, rem)

            if G_cur == 1:
                exp_temps = [0.40]
                exp_top_ps = [0.90]
            else:
                exp_temps = [0.0] + [0.40 + 0.35 * (i / max(1, G_cur - 2)) for i in range(G_cur - 1)]
                exp_top_ps = [1.0] + [0.90] * (G_cur - 1)
            specs_batch = [dict(base_spec) for _ in range(G_cur)]

            batch_res, batch_reps, traj = run_parallel_ttt_batch(
                vec_env, policy, adapter, specs_batch, exp_temps, exp_top_ps,
                device, amp_dtype, generator=torch_gen,
            )

            hit_3s = False
            for r_i, rep_i in zip(batch_res, batch_reps):
                trials.append(r_i)
                reports.append(rep_i)
                if best_idx < 0 or trial_rank_key(r_i) > trial_rank_key(trials[best_idx]):
                    best_idx = len(trials) - 1
                if r_i["3s"] == 1:
                    hit_3s = True
                    break

            if hit_3s or len(trials) >= k_max:
                break

            upd_stats = run_micro_ttt_update(
                policy, adapter, opt, batch_res, traj, device, amp_dtype,
                grad_steps=ttt_grad_steps, kl_coef=ttt_kl_coef,
            )
            upd_stats["round"] = len(ttt_round_logs) + 1
            upd_stats["batch_G"] = G_cur
            upd_stats["batch_rets"] = [round(r["ret"], 2) for r in batch_res]
            ttt_round_logs.append(upd_stats)

    finally:
        del opt
        del adapter
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Fix 3: Strict per-stage zero-leakage & bit-identical base weight + router_bias verification!
    assert all(p.grad is None for p in policy.parameters()), (
        f"ZERO-LEAKAGE VIOLATION on {stage_id}: frozen base policy received gradients!"
    )
    after_sha256 = compute_state_dict_sha256(policy)
    assert after_sha256 == base_sha256, (
        f"ZERO-LEAKAGE VIOLATION on {stage_id}: base policy weights mutated! "
        f"{base_sha256[:16]} != {after_sha256[:16]}"
    )

    return {
        "trials": trials,
        "extra": {
            "adapter_params": adapter_params_count,
            "adapter_rank": ttt_rank,
            "ttt_rounds": ttt_round_logs,
            "base_sha256_verified": True,
        },
    }


# ---------------------------------------------------------------------------
# Startup Self-Checks (Route-DAG + Exact Identity Adapter + 8F+8S GRU)
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_v9_invariants(
    policy: CommanderV9Policy,
    stage_ids: list[str],
    stage_to_idx: dict[str, int],
    ttt_rank: int,
    device: torch.device,
) -> dict:
    """Verify Route-DAG pair_bias table routing, 8F+8S GRU config, and exact-identity MicroTTT init."""
    # 1. Verify Route-DAG pair_bias_table is populated & non-zero for evaluated stages
    si_check = torch.tensor([stage_to_idx[s] for s in stage_ids], dtype=torch.int32, device=device)
    pb_check = policy._gather_pair_bias(si_check, H_PAD, W_PAD)
    assert pb_check is not None, "pair_bias_table gather returned None!"
    assert torch.isfinite(pb_check).all().item(), "Non-finite value in gathered pair_bias!"
    assert float(pb_check.abs().sum().item()) > 0.0, "Gathered pair_bias is all zeros!"

    # 2. Verify 8F+8S MultiTimescaleGRUCell shape
    assert policy.n_latents == 16 and policy.d_model == 448
    h_zero = policy.init_memory(1, device)
    assert tuple(h_zero.shape) == (1, 16, 448) and float(h_zero.abs().max().item()) == 0.0

    # 3. Verify MicroTTTAdapterV9 exact-identity init (max abs diff == 0.0!)
    probe = MicroTTTAdapterV9(policy, rank=ttt_rank, alpha=16.0).to(device).eval()
    adapter_params = probe.num_trainable_params()
    g = torch.Generator().manual_seed(777)
    syn_obs = {
        "grid": torch.randn((1, GRID_CH, H_PAD, W_PAD), generator=g).to(device),
        "squad": torch.randn((1, N_SLOTS, SQUAD_DIM), generator=g).to(device),
        "global": torch.rand((1, GLOBAL_DIM), generator=g).to(device),
        "entities": torch.randn((1, N_ENTITIES, ENTITY_DIM), generator=g).to(device),
        "entity_tiles": torch.randint(0, TILES_PAD, (1, N_ENTITIES), dtype=torch.int16, generator=g).to(device),
        "events": torch.zeros((1, N_EVENTS, EVENT_DIM), device=device),
        "event_tiles": torch.zeros((1, N_EVENTS), dtype=torch.int16, device=device),
        "mask_type": torch.ones((1, 4), device=device),
        "mask_slot": torch.ones((1, 4, N_SLOTS), device=device),
        "mask_tile": torch.ones((1, N_SLOTS, TILES_PAD), device=device),
        "dir_bias": torch.randint(0, 64, (1, N_SLOTS, TILES_PAD, 4, DIR_GEOM_DIMS), dtype=torch.uint8, generator=g).to(device),
        "stage_idx": si_check[:1],
    }
    syn_obs["grid"][:, 0] = 1.0
    a0, lp0, v0, m0 = policy_act_step_custom(policy, syn_obs, h_zero, [0.0], [1.0])
    with probe.attach(policy):
        h_ad = h_zero + probe.delta_h_mem_0.detach().to(device=device, dtype=h_zero.dtype)
        a1, lp1, v1, m1 = policy_act_step_custom(policy, syn_obs, h_ad, [0.0], [1.0])
    id_diff = max(
        float((lp0 - lp1).abs().max().item()),
        float((v0 - v1).abs().max().item()),
        float((m0 - m1).abs().max().item()),
    )
    assert id_diff == 0.0 and torch.equal(a0, a1), f"MicroTTTAdapterV9 init is NOT exact identity! diff={id_diff}"
    del probe

    return {
        "pair_bias_verified": True,
        "pair_bias_shape": list(policy.pair_bias_table.shape),
        "adapter_params": adapter_params,
        "adapter_identity_diff": id_diff,
    }


# ---------------------------------------------------------------------------
# Scaling Curve Aggregation & Reporting
# ---------------------------------------------------------------------------

def summarize_stage_trials(trials: list[dict], k_grid: list[int]) -> dict:
    """Compute best@K for every K in k_grid plus k_to_win and k_to_3star."""
    k_to_win = next((i + 1 for i, t in enumerate(trials) if t["win"] == 1), None)
    k_to_3s = next((i + 1 for i, t in enumerate(trials) if t["3s"] == 1), None)
    by_k = {}
    for K in k_grid:
        sub = trials[:K]
        best = max(sub, key=trial_rank_key)
        by_k[str(K)] = {
            "win": best["win"],
            "3s": best["3s"],
            "kr": round(best["kr"], 4),
            "ret": round(best["ret"], 2),
        }
    return {
        "n_trials_used": len(trials),
        "k_to_win": k_to_win,
        "k_to_3star": k_to_3s,
        "by_k": by_k,
    }


def aggregate_pool_method(stage_records: dict[str, dict], k_grid: list[int]) -> dict:
    sids = list(stage_records.keys())
    by_k = {}
    for K in k_grid:
        ks = str(K)
        by_k[ks] = {
            "win": round(float(np.mean([stage_records[s]["summary"]["by_k"][ks]["win"] for s in sids])), 4),
            "3s": round(float(np.mean([stage_records[s]["summary"]["by_k"][ks]["3s"] for s in sids])), 4),
            "kr": round(float(np.mean([stage_records[s]["summary"]["by_k"][ks]["kr"] for s in sids])), 4),
            "ret": round(float(np.mean([stage_records[s]["summary"]["by_k"][ks]["ret"] for s in sids])), 2),
        }
    k_wins = [stage_records[s]["summary"]["k_to_win"] for s in sids if stage_records[s]["summary"]["k_to_win"] is not None]
    k_3s = [stage_records[s]["summary"]["k_to_3star"] for s in sids if stage_records[s]["summary"]["k_to_3star"] is not None]
    return {
        "n_stages": len(sids),
        "avg_trials_used": round(float(np.mean([stage_records[s]["summary"]["n_trials_used"] for s in sids])), 2),
        "mean_k_to_win": round(float(np.mean(k_wins)), 2) if k_wins else None,
        "mean_k_to_3star": round(float(np.mean(k_3s)), 2) if k_3s else None,
        "by_k": by_k,
    }


def print_scaling_table(pool_label: str, agg_methods: dict[str, dict], k_grid: list[int]):
    print(f"\n================ V9a-1 TEST-TIME SCALING CURVE: {pool_label} ================", flush=True)
    header = f"{'Method':<16} | " + " | ".join(f"K={K:<2} (win / 3* / ret)" for K in k_grid) + " | avgK"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for m_name, agg in agg_methods.items():
        cols = []
        for K in k_grid:
            d = agg["by_k"][str(K)]
            cols.append(f"{d['win']*100:4.0f}%/{d['3s']*100:4.0f}%/{d['ret']:+6.2f}")
        print(f"{m_name:<16} | " + " | ".join(f"{c:<20}" for c in cols) + f" | {agg['avg_trials_used']:4.1f}", flush=True)


def try_save_scaling_plot(out_dir: str, results_by_pool: dict, k_grid: list[int]):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    pools = list(results_by_pool.keys())
    if not pools:
        return
    fig, axes = plt.subplots(1, len(pools), figsize=(6 * len(pools), 4.5), squeeze=False)
    for pi, plabel in enumerate(pools):
        ax = axes[0, pi]
        agg_m = results_by_pool[plabel]["summary"]
        for m_name, agg in agg_m.items():
            ys_w = [agg["by_k"][str(K)]["win"] * 100.0 for K in k_grid]
            ys_3 = [agg["by_k"][str(K)]["3s"] * 100.0 for K in k_grid]
            color = (
                "#7f8c8d" if m_name == "T1-Fixed"
                else "#e67e22" if m_name.startswith("Pass@")
                else "#2980b9" if m_name == "ExpA1-Search"
                else "#27ae60"
            )
            ax.plot(k_grid, ys_w, marker="o", linewidth=2.2, label=f"{m_name} (Win%)", color=color)
            ax.plot(k_grid, ys_3, marker="s", linewidth=1.4, linestyle="--", alpha=0.75, label=f"{m_name} (3*%)", color=color)
        ax.set_title(f"V9a-1 {plabel} (Blind Stages)")
        ax.set_xlabel("Practice Trials (K)")
        ax.set_ylabel("Clear Rate (%)")
        ax.set_xticks(k_grid)
        ax.set_ylim(-3, 105)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="best")
    plt.tight_layout()
    out_png = os.path.join(out_dir, "expA_v9_scaling_curve.png")
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved scaling curve plot -> {out_png}", flush=True)


def load_v9_policy(ckpt_arg: str | None, device: torch.device) -> tuple[CommanderV9Policy, dict]:
    """Instantiate CommanderV9Policy and load checkpoint (supports raw state_dict, latest_ckpt['model'], or random-init)."""
    policy = CommanderV9Policy().to(device)
    info = {"ckpt": ckpt_arg, "random_init": False, "missing": 0, "unexpected": 0}

    if ckpt_arg is None or ckpt_arg.lower() in ("", "none", "random"):
        info["random_init"] = True
    else:
        raw = torch.load(ckpt_arg, map_location=device, weights_only=False)
        sd = raw["model"] if (isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict)) else raw
        sd = {k: v for k, v in sd.items() if k != "pair_bias_table"}
        missing, unexpected = policy.load_state_dict(sd, strict=False)
        missing = [k for k in missing if k != "pair_bias_table"]
        assert len(missing) == 0 and len(unexpected) == 0, (
            f"Strict V9 checkpoint load failed! missing={missing[:8]} unexpected={unexpected[:8]}"
        )
        info["missing"] = len(missing)
        info["unexpected"] = len(unexpected)

    policy.eval()
    for pr in policy.parameters():
        pr.requires_grad_(False)
    return policy, info


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Experiment A (V9a-1): Infinite-Practice Test-Time Scaling Benchmark")
    p.add_argument("--ckpt", default=None, help="Trained V9a-1 checkpoint (.pt), or omit/'none' for random-init smoke test")
    p.add_argument("--stages", default=os.path.join(SCRIPT_DIR, "extracted_stages_v8_clean.json"), help="Path to stages JSON")
    p.add_argument("--ops", default=os.path.join(SCRIPT_DIR, "ops_v8_200.json"), help="Path to ops JSON")
    p.add_argument("--low-rarity-ops", default=os.path.join(SCRIPT_DIR, "ops_low_rarity_13.json"), help="Optional low-rarity ops JSON")
    p.add_argument("--aue", default=os.path.abspath(os.path.join(SCRIPT_DIR, "..", "aue")), help="Path to @aue/sim repo directory")
    p.add_argument("--out", default="./out_expA_v9", help="Output directory for JSON metrics and plots")
    p.add_argument("--pools", default="train,unseen", help="Comma-separated pools: train,unseen,low")
    p.add_argument("--stages-subset", default=None, help="Optional comma-separated subset of blind stages")
    p.add_argument("--max-stages", type=int, default=None, help="Limit number of stages per pool (e.g. 2 for fast smoke test)")
    p.add_argument("--methods", default="t1,passk,expa1,expa2", help="Comma-separated methods: t1,passk,expa1,expa2")
    p.add_argument("--k-max", type=int, default=12, help="Max trial budget K (default: 12)")
    p.add_argument("--k-grid", default="1,2,4,8,12", help="Comma-separated K checkpoints to report")
    p.add_argument("--draft-cands", type=int, default=16, help="M candidate squads for Value-Guided Draft Reranking")
    p.add_argument("--ttt-group", type=int, default=4, help="Parallel practice rollout group size G for Micro-TTT")
    p.add_argument("--ttt-grad-steps", type=int, default=5, help="AdamW gradient steps per Micro-TTT round")
    p.add_argument("--ttt-lr", type=float, default=5e-4, help="AdamW learning rate for Micro-TTT adapter")
    p.add_argument("--ttt-kl-coef", type=float, default=0.15, help="Reverse KL regularization weight to frozen base")
    p.add_argument("--ttt-rank", type=int, default=8, help="LoRA rank for MicroTTTAdapterV9 (default: 8 -> ~144K params)")
    p.add_argument("--env-workers", type=int, default=4, help="Parallel Node workers for G=4 rollouts & batched V(s_0)")
    p.add_argument("--device", default="auto", help="Compute device: auto|cuda|cpu")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = resolve_device(args.device)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else (torch.float16 if use_amp else torch.float32)

    worker_js = os.path.join(SCRIPT_DIR, "sim_worker_v9.mjs")
    assert os.path.isfile(worker_js), f"sim_worker_v9.mjs not found at {worker_js}"
    assert os.path.isdir(args.aue), f"@aue/sim directory not found at {args.aue}"

    with open(args.stages, "r") as f:
        all_stages_dict = json.load(f)
    all_stage_ids = set(all_stages_dict.keys())
    if args.stages_subset:
        stage_ids = [s.strip() for s in args.stages_subset.split(",") if s.strip()]
    else:
        stage_ids = [s for s in ALL_UNSEEN_16 if s in all_stage_ids]
    if args.max_stages is not None:
        stage_ids = stage_ids[: max(1, args.max_stages)]
    assert len(stage_ids) > 0, "No valid evaluation stages found!"

    k_grid = sorted({int(x) for x in args.k_grid.split(",") if x.strip() and int(x) <= args.k_max})
    if 1 not in k_grid:
        k_grid.insert(0, 1)
    if args.k_max not in k_grid:
        k_grid.append(args.k_max)

    methods_req = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    pools_req = [x.strip().lower() for x in args.pools.split(",") if x.strip()]

    # Load frozen V9 policy + precompute Route-DAG pair_bias_table
    policy, ckpt_info = load_v9_policy(args.ckpt, device)
    pb_dtype = torch.float16 if device.type == "cuda" else torch.float32
    pb_table, stage_to_idx = build_pair_bias_table(all_stages_dict, dtype=pb_dtype)
    policy.set_pair_bias_table(pb_table)

    total_params = sum(pr.numel() for pr in policy.parameters())
    base_sha256 = compute_state_dict_sha256(policy)
    inv_stats = verify_v9_invariants(policy, stage_ids, stage_to_idx, args.ttt_rank, device)
    adapter_params = inv_stats["adapter_params"]
    adapter_pct = 100.0 * adapter_params / max(1, total_params)

    passk_display = f"Pass@{args.k_max}-Naive"
    print(
        f"=== EXPERIMENT A (V9a-1): INFINITE-PRACTICE TEST-TIME SCALING (device={device}, amp={amp_dtype}) ===\n"
        f"  ckpt:           {args.ckpt or '<random-init>'} (random_init={ckpt_info['random_init']})\n"
        f"  base params:    {total_params:,} ({total_params/1e6:.2f}M) | base SHA256={base_sha256[:16]}...\n"
        f"  Route-DAG PB:   shape={inv_stats['pair_bias_shape']} verified={inv_stats['pair_bias_verified']}\n"
        f"  MicroTTT params:{adapter_params:,} ({adapter_pct:.3f}% of model, rank={args.ttt_rank}, init_diff={inv_stats['adapter_identity_diff']:.1e})\n"
        f"  stages ({len(stage_ids)}):    {stage_ids}\n"
        f"  K_max={args.k_max} | K_grid={k_grid} | methods={methods_req} | pools={pools_req}",
        flush=True,
    )

    pool_configs = []
    if "train" in pools_req:
        pool_configs.append(("Train-51", args.ops, "train"))
    if "unseen" in pools_req:
        pool_configs.append(("2x0-16", args.ops, "unseen"))
    if "low" in pools_req and args.low_rarity_ops and os.path.exists(args.low_rarity_ops):
        pool_configs.append(("LOW3-4*", args.low_rarity_ops, "all"))

    n_workers = max(1, min(args.env_workers, max(args.ttt_group, 1)))
    envs_per_worker = max(1, math.ceil(args.ttt_group / n_workers))
    if args.env_workers >= args.ttt_group:
        n_workers = args.ttt_group
        envs_per_worker = 1

    all_results: dict[str, Any] = {
        "meta": {
            "version": "v9a1",
            "ckpt": args.ckpt,
            "random_init": ckpt_info["random_init"],
            "device": str(device),
            "amp_dtype": str(amp_dtype),
            "base_params": total_params,
            "adapter_params": adapter_params,
            "adapter_rank": args.ttt_rank,
            "adapter_pct": round(adapter_pct, 4),
            "adapter_identity_diff": inv_stats["adapter_identity_diff"],
            "pair_bias_verified": inv_stats["pair_bias_verified"],
            "pair_bias_shape": inv_stats["pair_bias_shape"],
            "base_sha256_initial": base_sha256,
            "stages": stage_ids,
            "k_max": args.k_max,
            "k_grid": k_grid,
            "draft_cands": args.draft_cands,
            "ttt_group": args.ttt_group,
            "ttt_grad_steps": args.ttt_grad_steps,
            "ttt_lr": args.ttt_lr,
            "ttt_kl_coef": args.ttt_kl_coef,
        },
        "pools": {},
    }

    out_json = os.path.join(args.out, "expA_v9_results.json")
    t_global = time.time()

    for p_idx, (pool_label, ops_path, op_split) in enumerate(pool_configs):
        print(f"\n-------------------- POOL: {pool_label} (split={op_split}) --------------------", flush=True)
        vec_env = AueVecEnvV9(
            worker_js, args.aue, args.stages, ops_path, stage_ids, op_split,
            n_workers=n_workers, envs_per_worker=envs_per_worker,
            step_frames=30, domain_rand=0.0, random_squad=False,
            seed=args.seed + 5000 * (p_idx + 1),
            stage_to_global=stage_to_idx,
        )
        try:
            ctx_cache = build_stage_context_cache(vec_env, stage_ids, stage_to_idx)
            method_map = [
                ("t1", "T1-Fixed"),
                ("passk", passk_display),
                ("expa1", "ExpA1-Search"),
                ("expa2", "ExpA2-MicroTTT"),
            ]
            per_method_records: dict[str, dict[str, dict]] = {
                disp: {} for key, disp in method_map if key in methods_req
            }

            for s_idx, sid in enumerate(stage_ids):
                sc = ctx_cache[sid]
                s_seed = stage_eval_seed(sid)
                t_st = time.time()
                stage_line_parts = []

                for m_key, m_disp in method_map:
                    if m_key not in methods_req:
                        continue
                    m_seed = (
                        args.seed
                        + 100_000 * (p_idx + 1)
                        + 1000 * s_idx
                        + (17 if m_key == "passk" else 53 if m_key == "expa1" else 97)
                    )
                    if m_key == "t1":
                        out = eval_stage_t1_fixed(vec_env, policy, sid, s_seed, device, amp_dtype)
                    elif m_key == "passk":
                        out = eval_stage_passk_naive(vec_env, policy, sid, s_seed, sc, args.k_max, device, amp_dtype, m_seed)
                    elif m_key == "expa1":
                        out = eval_stage_expA1_search(
                            vec_env, policy, sid, s_seed, sc, args.k_max, args.draft_cands, device, amp_dtype, m_seed
                        )
                    elif m_key == "expa2":
                        out = eval_stage_expA2_micro_ttt(
                            vec_env, policy, sid, s_seed, sc, args.k_max, args.draft_cands,
                            args.ttt_group, args.ttt_grad_steps, args.ttt_lr, args.ttt_kl_coef, args.ttt_rank,
                            base_sha256, device, amp_dtype, m_seed,
                        )
                    else:
                        continue

                    summ = summarize_stage_trials(out["trials"], k_grid)
                    per_method_records[m_disp][sid] = {
                        "summary": summ,
                        "trials": out["trials"],
                        "extra": out["extra"],
                    }
                    bk = summ["by_k"][str(args.k_max)]
                    tag = "3*" if bk["3s"] else ("WIN" if bk["win"] else f"kr={bk['kr']:.2f}")
                    stage_line_parts.append(f"{m_disp}:{tag}({bk['ret']:+.1f},k={summ['n_trials_used']})")

                print(f"  [{pool_label}] {sid:<12} ({time.time()-t_st:4.1f}s) | " + " | ".join(stage_line_parts), flush=True)

            agg_methods = {
                m_disp: aggregate_pool_method(recs, k_grid)
                for m_disp, recs in per_method_records.items()
            }
            print_scaling_table(pool_label, agg_methods, k_grid)

            all_results["pools"][pool_label] = {
                "n_ops": len(ctx_cache[stage_ids[0]]["op_ids"]),
                "summary": agg_methods,
                "per_stage": per_method_records,
            }
            with open(out_json, "w") as f:
                json.dump(all_results, f, indent=2, allow_nan=False)
        finally:
            vec_env.close()

    # Final global SHA256 zero-leakage verification
    final_sha256 = compute_state_dict_sha256(policy)
    assert final_sha256 == base_sha256, f"FINAL ZERO-LEAKAGE CHECK FAILED: {base_sha256} != {final_sha256}"
    all_results["meta"]["base_sha256_final"] = final_sha256
    all_results["meta"]["base_sha256_identical"] = (final_sha256 == base_sha256)
    all_results["meta"]["elapsed_sec"] = round(time.time() - t_global, 1)

    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2, allow_nan=False)
    try_save_scaling_plot(args.out, all_results["pools"], k_grid)

    print(
        f"\n=== EXPERIMENT A (V9a-1) COMPLETE in {all_results['meta']['elapsed_sec']:.1f}s ===\n"
        f"  Base SHA256 before == after: {final_sha256[:16]}... (BIT-IDENTICAL = {all_results['meta']['base_sha256_identical']})\n"
        f"  Results JSON: {out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
