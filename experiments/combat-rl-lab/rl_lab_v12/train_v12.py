"""V12.0 Unified Adaptive Commander Trainer (`train_v12.py`).

Upgrades `train_v11.py` with V12.0 architecture + all 6 V11 Post-Mortem fixes:
  - Frozen V12.0 contract: `N_SLOTS=12`, `N_ENTITIES=16`, `GRID_CH=38`, `OP_STATIC_DIM=60`,
    `SQUAD_DIM=74` (`SQ_DEPLOYED_IDX=61`), `RANGE_GRID=[12, 2, 9, 11]` uint8,
    `STAGE_PREVIEW_DIM=16`, `GLOBAL_DIM=36` (`glob[19]=is_vision_coarse`),
    `ENTITY_DIM=18`, `DIR_GEOM_DIMS=12`, `SKILL_FEAT_DIM=32`, `ROLE_COV_DIM=10`.
  - Mandatory V12 Post-Mortem Fixes baked in:
      1. Constant `pbrs_scale = 0.80` (`--pbrs-scale-start 0.80 --pbrs-scale-end 0.80`).
      2. Fixed BC/Anchor Floor + EMA Evaluation:
         - `DualKeySILBufferV12(min_bc_chunks=160)` protects BC floor (never drops to 0%!).
         - Fixed BC KL floor (`--kl-bc-floor 0.008`, NEVER deletes `bc_anchor` at upd 60!).
         - Periodic Stage 1 eval evaluates BOTH raw `policy` and `ema_policy` (`--eval-ema`, default True),
           selecting the better one for `best_policy.pt`.
      3. Constant `fw_coef = 0.15` throughout Stage 1 (no 3x slash at upd 80).
      4. Async APPO `--vtrace-rho-bar 1.4` + `--lr-floor 0.25`.
      5. Bounded Operator Remix (`--op-remix-prob 0.20` during RL, `0.0` in eval/Stage 2)
         + controlled Vision-Coarse (`--vc-prob-end 0.25`) + optional `--vc-distill-updates`
         clean-teacher -> coarse-student KL distillation stage.
      6. Fair-Ladder-Matched Stage 2 DraftSkill Curriculum + Safe Stage 3 Co-Ev:
         - Stage 2 defaults: `--stage2-e2-30` (True), `--kl-draft-bc 0.18`, `--draft-op-ent 0.015`,
           `--draft-sk-ent 0.02`, `--stage2-remix-prob 0.35`.
         - Stage 2 roster curriculum: 30% Rarity-Budget 24 (no-T0), 25% Pure 3*-4*,
           25% Unrestricted 24-48 subset, 20% Full Roster.
         - Stage 2 probe & best-checkpoint selection strictly on UNSEEN stages with Rarity-Budget 24 boxes.
         - Stage 3 Co-Ev: 25% Fair-Ladder drafted + 75% random/mini-roster/remix, NO LR shock
           (`--stage3-lr 1.5e-5` cosine to `--stage3-lr-end 5e-6`), active SIL win harvesting.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import signal
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(torch, "_dynamo"):
    torch._dynamo.config.cache_size_limit = 32

from draft_skill_v12 import (
    H_PAD,
    W_PAD,
    TILES_PAD,
    N_SLOTS,
    GRID_CH,
    OP_STATIC_DIM,
    SQUAD_DIM,
    SQ_DEPLOYED_IDX,
    RANGE_CH,
    RANGE_H,
    RANGE_W,
    GLOBAL_DIM,
    N_ENTITIES,
    ENTITY_DIM,
    N_EVENTS,
    EVENT_DIM,
    DIR_GEOM_DIMS,
    PRIV_DIM,
    DRAFT_PERF_DIM,
    SKILL_FEAT_DIM,
    MAX_SKILLS,
    ROLE_COV_DIM,
    extract_role_cov_vec,
    grpo_draft_loss,
)
from model_v12 import CommanderV12Policy, build_v12_policy
from route_dag_v9 import build_pair_bias_table
from sil_buffer_v12 import DualKeySILBufferV12
from vec_env_v12 import AueVecEnvV12, BCReplayStreamerV12
from async_appo_v12 import (
    AsyncRolloutPipeline,
    compute_vtrace_gae_risk_and_slow_aux_gpu,
    eval_current_policy_logp_val,
    resolve_vtrace_sub_bs,
    strip_orig_mod_prefix,
)

try:
    from symmetry_v12 import (
        stage_to_global_1based,
        encode_sym_stage_idx,
        decode_sym_stage_idx,
        build_klein4_stage_meta,
        build_klein4_pair_bias_table,
        apply_klein4_grid_torch,
        apply_klein4_range_grid_torch,
        apply_klein4_obs_torch,
        apply_klein4_act_torch,
        apply_klein4_bc_episode,
    )
    HAS_KLEIN4 = True
except ImportError:
    stage_to_global_1based = None
    encode_sym_stage_idx = None
    decode_sym_stage_idx = None
    build_klein4_stage_meta = None
    build_klein4_pair_bias_table = None
    apply_klein4_grid_torch = None
    apply_klein4_range_grid_torch = None
    apply_klein4_obs_torch = None
    apply_klein4_act_torch = None
    apply_klein4_bc_episode = None
    HAS_KLEIN4 = False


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

T0_POWERCREEP_IDS = frozenset({
    "char_1035_wisdel",
    "char_4133_logos",
    "char_2025_shu",
    "char_4145_ulpia",
    "char_4138_narant",
    "char_1028_texas2",
    "char_1029_yato2",
})

# Dynamic squad feature indices inside SQUAD_DIM=74 (`OP_STATIC_DIM=60` + offset)
SQ_DEPLOYED_IDX = OP_STATIC_DIM + 1      # 61
SQ_REDEPLOYING_IDX = OP_STATIC_DIM + 2   # 62
SQ_HP_IDX = OP_STATIC_DIM + 4            # 64
SQ_SKILL_ACTIVE_IDX = OP_STATIC_DIM + 6  # 66
SQ_BLOCK_LOAD_IDX = OP_STATIC_DIM + 10   # 70

# Continuous static op columns subject to multiplicative +-12% Op-Stat DR (strictly continuous only!)
# Matches obs_encoder_v12.mjs feats[0..59] 100%: binary flags [43..53, 55..58] are strictly untouched.
OP_STAT_DR_CONT_COLS = (0, 7, 8, 9, 10, 11, 14, 15, 22, 23, 24, 26, 27, 28, 36, 38, 39, 54, 59)


# ---------------------------------------------------------------------------
# Fair-Ladder Rarity & Box Samplers (Shared by Stage 2, Stage 3, and eval_fair_ladder_v12)
# ---------------------------------------------------------------------------
def load_op_rarities(ops_path: str | None, ops_skills_path: str | None = None) -> dict[str, int]:
    rar: dict[str, int] = {}
    if ops_skills_path and os.path.exists(ops_skills_path):
        sk_data = json.load(open(ops_skills_path))
        for o in sk_data.get("operators", []):
            if "rarity" in o:
                rar[o["id"]] = int(o["rarity"])
    if ops_path and os.path.exists(ops_path):
        ops_data = json.load(open(ops_path))
        for o in ops_data:
            if o["id"] not in rar and "rarity" in o:
                rar[o["id"]] = int(o["rarity"])
    return rar


def infer_rarities_from_ops(
    op_ids: list[str],
    skill_mask: np.ndarray,
    rarity_map: dict[str, int],
) -> np.ndarray:
    out = np.zeros((len(op_ids),), dtype=np.int32)
    for i, oid in enumerate(op_ids):
        if oid in rarity_map and rarity_map[oid] > 0:
            out[i] = rarity_map[oid]
        else:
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
    """Sample a Rarity-Budget 24-op Box: max 2x6* (no T0), 4x5*, rest 3*-4*."""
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
    """Sample an Unrestricted `box_size`-op Box uniformly from valid operators."""
    M = skill_mask.shape[0]
    valid = np.flatnonzero(skill_mask.sum(axis=-1) > 0.5)
    k = min(max(N_SLOTS, int(box_size)), len(valid))
    picks = rng.choice(valid, size=k, replace=False)
    mask = np.zeros((M,), dtype=np.float32)
    mask[picks] = 1.0
    return mask


def sample_fair_ladder_curriculum_mask(
    rng: np.random.Generator,
    op_ids: list[str],
    rarities: np.ndarray,
    skill_mask: np.ndarray,
    probs: tuple[float, float, float, float] = (0.30, 0.25, 0.25, 0.20),
) -> tuple[np.ndarray, str]:
    """V12 Fair-Ladder-matched Stage 2 roster curriculum:
      30% Rarity-Budget 24 (no-T0) | 25% Pure 3*-4* | 25% Unrestricted 24-48 subset | 20% Full Roster.
    """
    M = len(op_ids)
    valid = skill_mask.sum(axis=-1) > 0.5
    n_valid = int(valid.sum())
    u = float(rng.random())
    p0, p1, p2, _ = probs
    if u < p0 and n_valid >= N_SLOTS:
        return sample_rarity_budget_box_mask(
            rng, op_ids, rarities, skill_mask, box_size=min(24, n_valid), max_6star=2, n_5star=4
        ), "budget24"
    if u < p0 + p1:
        mask_34 = ((rarities <= 4) & valid).astype(np.float32)
        if int(mask_34.sum()) >= N_SLOTS:
            return mask_34, "pure34"
    if u < p0 + p1 + p2 and n_valid > N_SLOTS:
        hi = min(49, n_valid + 1)
        lo = min(24, hi - 1)
        m_sub = int(rng.integers(max(N_SLOTS, lo), max(N_SLOTS + 1, hi)))
        return sample_unrestricted_box_mask(rng, skill_mask, box_size=m_sub), "unrest24_48"
    return valid.astype(np.float32), "full"


def _ensure_ctx_cached(
    env: AueVecEnvV12,
    ctx_cache: dict[tuple[str, bool], dict],
    sid: str,
    use_e2_30: bool | None = None,
) -> dict:
    e2_flag = bool(getattr(env, "eval_e2_30", False) if use_e2_30 is None else use_e2_30)
    key = (sid, e2_flag)
    if key not in ctx_cache:
        ctx = env.get_stage_draft_context(sid)
        ctx["role_cov_by_skill"] = extract_role_cov_vec(
            torch.from_numpy(ctx["op_static_by_skill"])
        ).numpy()
        ctx_cache[key] = ctx
    return ctx_cache[key]


# ---------------------------------------------------------------------------
# Infrastructure Utilities
# ---------------------------------------------------------------------------
def _same_file_as_stdout(primary, log_path: str) -> bool:
    try:
        if not os.path.exists(log_path):
            return False
        st_out = os.fstat(primary.fileno())
        st_log = os.stat(log_path)
        return (st_out.st_ino == st_log.st_ino) and (st_out.st_dev == st_log.st_dev)
    except Exception:
        return False


class TeeStream:
    """Duplicate stdout to run_v12.log so Colab + GDrive sync always have full logs."""

    def __init__(self, primary, log_path: str):
        self.primary = primary
        self.log_file = open(log_path, "a", buffering=1)

    def write(self, data):
        self.primary.write(data)
        try:
            self.log_file.write(data)
        except Exception:
            pass

    def flush(self):
        self.primary.flush()
        try:
            self.log_file.flush()
        except Exception:
            pass


def _atomic_json_dump(obj, path: str) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp_path, path)


def resolve_gpu_profile(profile: str, device: torch.device) -> str:
    if profile in ("a100", "l4"):
        return profile
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
        return "l4" if vram_gb < 32.0 else "a100"
    return "l4"


def _gdrive_mount_ok(gdrive_dir: str) -> bool:
    if not gdrive_dir:
        return False
    norm = os.path.normpath(gdrive_dir)
    if norm == "/content/drive" or norm.startswith("/content/drive/"):
        return os.path.ismount("/content/drive")
    return True


def _atomic_torch_save(obj, path: str) -> None:
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def atomic_sync_to_gdrive(out_dir: str, gdrive_dir: str, filenames: list[str]) -> bool:
    if not gdrive_dir:
        return False
    if not _gdrive_mount_ok(gdrive_dir):
        print(f"  [GDRIVE GUARD] /content/drive is NOT mounted; refusing sync to {gdrive_dir}.", flush=True)
        return False
    try:
        os.makedirs(gdrive_dir, exist_ok=True)
        copied = []
        for fn in filenames:
            src = os.path.join(out_dir, fn)
            if not os.path.exists(src):
                continue
            dst = os.path.join(gdrive_dir, fn)
            tmp = dst + ".tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            copied.append(fn)
        if copied:
            print(f"  [GDRIVE SYNC] atomically synced {copied} -> {gdrive_dir}", flush=True)
        return True
    except Exception as e:
        print(f"  [GDRIVE WARN] sync skipped ({e}); continuing locally.", flush=True)
        return False


def pick_best_resume_checkpoint(
    out_dir: str,
    gdrive_dir: str,
    ckpt_name: str = "latest_ckpt.pt",
) -> tuple[str | None, int]:
    candidates = [os.path.join(out_dir, ckpt_name)]
    if gdrive_dir:
        if _gdrive_mount_ok(gdrive_dir):
            candidates.append(os.path.join(gdrive_dir, ckpt_name))
        else:
            print(f"  [GDRIVE GUARD] /content/drive is NOT mounted; ignoring {gdrive_dir} during resume.", flush=True)

    best_path = None
    best_upd = -1
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            upd = int(ck.get("upd", -1))
            if upd > best_upd:
                best_upd = upd
                best_path = path
        except Exception as e:
            print(f"  [RESUME WARN] ignoring unreadable checkpoint {path}: {e}", flush=True)
    return best_path, best_upd


def obs_to_torch(obs: dict, device: torch.device, float_dtype: torch.dtype | None = None) -> dict:
    out = {}
    for k, v in obs.items():
        t = torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else v
        if k in ("entity_tiles", "event_tiles", "squad_tiles"):
            out[k] = t.to(device=device, dtype=torch.int16, non_blocking=True)
        elif k in ("dir_bias", "range_grid"):
            out[k] = t.to(device=device, dtype=torch.uint8, non_blocking=True)
        elif k == "stage_idx":
            out[k] = t.to(device=device, dtype=torch.int32, non_blocking=True)
        else:
            out[k] = t.to(device=device, dtype=float_dtype or torch.float32, non_blocking=True)
    return out


class OpStatDR:
    """Per-env, per-episode GPU Op-Stat Domain Randomization for actor `squad[..., OP_STAT_DR_CONT_COLS]`.

    Applies BOTH +-12% multiplicative jitter AND 5% dropout EXCLUSIVELY to the 19 continuous static
    operator columns in V12's 60D static block — NEVER corrupts binary role/class/mechanic flags!
    """

    def __init__(
        self,
        num_envs: int,
        device: torch.device,
        jitter: float = 0.12,
        drop_prob: float = 0.05,
        enabled: bool = True,
    ):
        self.num_envs = num_envs
        self.device = device
        self.jitter = float(jitter)
        self.drop_prob = float(drop_prob)
        self.enabled = bool(enabled)
        self.cont_idx = torch.tensor(OP_STAT_DR_CONT_COLS, device=device, dtype=torch.long)
        self.scale = torch.ones((num_envs, N_SLOTS, OP_STATIC_DIM), device=device, dtype=torch.float32)
        self.reset_all()

    @torch.no_grad()
    def _sample_scale(self, count: int) -> torch.Tensor:
        sc = torch.ones((count, N_SLOTS, OP_STATIC_DIM), device=self.device, dtype=torch.float32)
        if not self.enabled or count <= 0:
            return sc
        n_cont = len(OP_STAT_DR_CONT_COLS)
        if self.jitter > 0.0:
            j = 1.0 + (torch.rand((count, N_SLOTS, n_cont), device=self.device) * 2.0 - 1.0) * self.jitter
            sc[:, :, self.cont_idx] = j
        if self.drop_prob > 0.0:
            keep = (torch.rand((count, N_SLOTS, n_cont), device=self.device) >= self.drop_prob).float()
            sc[:, :, self.cont_idx] = sc[:, :, self.cont_idx] * keep
        return sc

    @torch.no_grad()
    def reset_all(self):
        self.scale.copy_(self._sample_scale(self.num_envs))

    @torch.no_grad()
    def reset_envs(self, done_mask: torch.Tensor):
        if not self.enabled:
            return
        idx = torch.nonzero(done_mask > 0.5, as_tuple=False).squeeze(-1)
        if idx.numel() > 0:
            self.scale.index_copy_(0, idx, self._sample_scale(idx.numel()))

    @torch.no_grad()
    def reset_env_indices(self, env_indices: torch.Tensor):
        if not self.enabled or env_indices.numel() == 0:
            return
        self.scale.index_copy_(0, env_indices, self._sample_scale(env_indices.numel()))

    @torch.no_grad()
    def apply(self, squad: torch.Tensor, env_indices: torch.Tensor | None = None) -> torch.Tensor:
        if not self.enabled:
            return squad
        out = squad.clone()
        sc = self.scale if env_indices is None else self.scale.index_select(0, env_indices)
        out[:, :, :OP_STATIC_DIM] = out[:, :, :OP_STATIC_DIM] * sc.to(dtype=squad.dtype)
        return out


@torch.no_grad()
def update_ema_policy(ema_policy: nn.Module, policy: nn.Module, tau: float = 0.96):
    """Vectorized FP32 EMA self-anchor update via `torch._foreach_lerp_` (call ONCE per PPO update!)."""
    one_m_tau = 1.0 - float(tau)
    ema_params = [p.data for p in ema_policy.parameters()]
    cur_params = [p.data if p.dtype == torch.float32 else p.data.float() for p in policy.parameters()]
    if ema_params:
        torch._foreach_lerp_(ema_params, cur_params, one_m_tau)
    ema_rb = [b.data for n, b in ema_policy.named_buffers() if "router_bias" in n]
    cur_rb = [b.data if b.dtype == torch.float32 else b.data.float() for n, b in policy.named_buffers() if "router_bias" in n]
    if ema_rb:
        torch._foreach_lerp_(ema_rb, cur_rb, one_m_tau)


def _make_amp_anchor(
    policy: CommanderV12Policy,
    pair_bias_table: torch.Tensor,
    amp_dtype: torch.dtype,
    use_amp: bool,
    do_compile: bool,
    compile_mode: str = "default",
) -> CommanderV12Policy:
    saved_pb = policy.pair_bias_table
    saved_cb = getattr(policy, "_compiled_backbone_noaux", None)
    saved_ce = getattr(policy, "_compiled_eval_chunk", None)
    saved_ca = getattr(policy, "_compiled_anchor_chunk", None)
    policy.pair_bias_table = None
    policy._compiled_backbone_noaux = None
    policy._compiled_eval_chunk = None
    policy._compiled_anchor_chunk = None
    try:
        anchor = copy.deepcopy(policy).eval()
    finally:
        policy.pair_bias_table = saved_pb
        policy._compiled_backbone_noaux = saved_cb
        policy._compiled_eval_chunk = saved_ce
        policy._compiled_anchor_chunk = saved_ca
    if use_amp and amp_dtype == torch.bfloat16:
        anchor.to(dtype=amp_dtype)
        anchor.mem_gru.float()
        anchor.mem_norm.float()
        for blk in anchor.blocks:
            if blk.use_moe:
                blk.ffn.router.float()
                blk.ffn.router_bias.data = blk.ffn.router_bias.data.float()
    else:
        anchor.float()
    anchor.set_pair_bias_table(pair_bias_table)
    anchor._compiled_backbone_noaux = None
    anchor._compiled_eval_chunk = None
    anchor._compiled_anchor_chunk = None
    for p in anchor.parameters():
        p.requires_grad_(False)
    if do_compile and use_amp:
        anchor.compile_anchor(mode=compile_mode)
    return anchor


def _make_fp32_ema_policy(
    policy: CommanderV12Policy,
    pair_bias_table: torch.Tensor,
    use_amp: bool,
    do_compile: bool,
    compile_mode: str = "default",
) -> CommanderV12Policy:
    saved_pb = policy.pair_bias_table
    saved_cb = getattr(policy, "_compiled_backbone_noaux", None)
    saved_ce = getattr(policy, "_compiled_eval_chunk", None)
    saved_ca = getattr(policy, "_compiled_anchor_chunk", None)
    policy.pair_bias_table = None
    policy._compiled_backbone_noaux = None
    policy._compiled_eval_chunk = None
    policy._compiled_anchor_chunk = None
    try:
        ema = copy.deepcopy(policy).float().eval()
    finally:
        policy.pair_bias_table = saved_pb
        policy._compiled_backbone_noaux = saved_cb
        policy._compiled_eval_chunk = saved_ce
        policy._compiled_anchor_chunk = saved_ca
    ema.set_pair_bias_table(pair_bias_table)
    ema._compiled_backbone_noaux = None
    ema._compiled_eval_chunk = None
    ema._compiled_anchor_chunk = None
    for p in ema.parameters():
        p.requires_grad_(False)
    if do_compile and use_amp:
        ema.compile_anchor(mode=compile_mode)
    return ema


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


@torch.no_grad()
def compute_gae_risk_and_slow_aux_gpu(
    buf_rew: torch.Tensor,
    buf_val: torch.Tensor,
    buf_done: torch.Tensor,
    buf_op_died: torch.Tensor,
    buf_leaked: torch.Tensor,
    buf_ep_win: torch.Tensor,
    buf_ep_leaked: torch.Tensor,
    buf_ep_kr: torch.Tensor,
    next_val: torch.Tensor,
    gamma: float = 0.995,
    gae_lambda: float = 0.97,
    horizon_tail: int = 10,
):
    T, N = buf_rew.shape
    dev = buf_rew.device
    adv = torch.empty((T, N), device=dev, dtype=torch.float32)
    risk_tgt = torch.empty((T, N, 2), device=dev, dtype=torch.float32)
    risk_mask = torch.empty((T, N), device=dev, dtype=torch.float32)
    aux_slow_tgt = torch.zeros((T, N, 3), device=dev, dtype=torch.float32)
    aux_slow_mask = torch.zeros((T, N), device=dev, dtype=torch.float32)

    last_gae = torch.zeros(N, device=dev, dtype=torch.float32)
    d_death = torch.full((N,), 999, device=dev, dtype=torch.int32)
    d_leak = torch.full((N,), 999, device=dev, dtype=torch.int32)
    inf_dist = torch.full((N,), 999, device=dev, dtype=torch.int32)
    zero_dist = torch.zeros(N, device=dev, dtype=torch.int32)

    has_term = torch.zeros(N, device=dev, dtype=torch.float32)
    cur_win = torch.zeros(N, device=dev, dtype=torch.float32)
    cur_leaked = torch.zeros(N, device=dev, dtype=torch.float32)
    cur_rem = torch.zeros(N, device=dev, dtype=torch.float32)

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

        has_term = torch.where(done_b, torch.ones_like(has_term), has_term)
        cur_win = torch.where(done_b, buf_ep_win[t], cur_win)
        cur_leaked = torch.where(done_b, buf_ep_leaked[t], cur_leaked)
        cur_rem = torch.where(done_b, (1.0 - buf_ep_kr[t]).clamp(0.0, 1.0), cur_rem)

        if t < T - horizon_tail:
            risk_mask[t] = 1.0
        else:
            risk_mask[t] = has_term

        aux_slow_mask[t] = has_term
        aux_slow_tgt[t, :, 0] = cur_win
        aux_slow_tgt[t, :, 1] = cur_leaked
        aux_slow_tgt[t, :, 2] = cur_rem

    returns = adv + buf_val
    return adv, returns, risk_tgt, risk_mask, aux_slow_tgt, aux_slow_mask


@torch.no_grad()
def compute_tile_and_op_aux_targets_gpu(
    grid_seq: torch.Tensor,
    squad_seq: torch.Tensor,
    act_seq: torch.Tensor,
    done_seq: torch.Tensor,
    risk_mask: torch.Tensor,
    horizon: int = 10,
    vision_coarse_seq: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-only `<0.5 ms` Strict-Future `[t+1, t+horizon]` Per-Tile & Per-Op Aux Target Builders (12 slots)."""
    T, N = done_seq.shape
    dev = grid_seq.device
    g_flat = grid_seq.reshape(T, N, GRID_CH, TILES_PAD)

    valid_tile = g_flat[:, :, 0] > 0.5
    on_path = (g_flat[:, :, 5] > 0.01) | (g_flat[:, :, 28] > 0.01)
    tile_mask = (valid_tile & on_path).float() * risk_mask.unsqueeze(-1)

    enemy_now = (g_flat[:, :, 15] > 0.05) | (g_flat[:, :, 16] > 0.05)
    uncov_now = g_flat[:, :, 30] > 0.15

    tile_tgt = torch.empty((T, N, TILES_PAD, 2), device=dev, dtype=torch.float32)
    d_occ = torch.full((N, TILES_PAD), 99, device=dev, dtype=torch.int16)
    d_unc = torch.full((N, TILES_PAD), 99, device=dev, dtype=torch.int16)

    deployed = squad_seq[:, :, :, SQ_DEPLOYED_IDX] > 0.5
    redeploying = squad_seq[:, :, :, SQ_REDEPLOYING_IDX] > 0.5
    sk_active = squad_seq[:, :, :, SQ_SKILL_ACTIVE_IDX] > 0.5
    blocking = squad_seq[:, :, :, SQ_BLOCK_LOAD_IDX] > 0.05

    died_now = torch.zeros((T, N, N_SLOTS), device=dev, dtype=torch.bool)
    if T > 1:
        same_ep = done_seq[:-1] < 0.5
        slot_arange = torch.arange(N_SLOTS, device=dev).view(1, 1, N_SLOTS)
        was_retreat = (act_seq[:-1, :, 0:1] == 4) & (act_seq[:-1, :, 1:2] == slot_arange)
        died_now[1:] = deployed[:-1] & redeploying[1:] & same_ep.unsqueeze(-1) & (~was_retreat)

    op_mask_base = deployed.float() * risk_mask.unsqueeze(-1)
    op_mask = op_mask_base.unsqueeze(-1).expand(T, N, N_SLOTS, 3).clone()
    if vision_coarse_seq is not None:
        vc_keep = (1.0 - vision_coarse_seq.float()).clamp(0.0, 1.0).unsqueeze(-1)
        op_mask[..., 1] = op_mask[..., 1] * vc_keep

    op_tgt = torch.empty((T, N, N_SLOTS, 3), device=dev, dtype=torch.float32)
    d_die = torch.full((N, N_SLOTS), 99, device=dev, dtype=torch.int16)
    d_sk = torch.full((N, N_SLOTS), 99, device=dev, dtype=torch.int16)
    d_blk = torch.full((N, N_SLOTS), 99, device=dev, dtype=torch.int16)

    for t in range(T - 1, -1, -1):
        done_b = (done_seq[t] > 0.5).unsqueeze(-1)
        d_occ = torch.where(done_b, 99, (d_occ + 1).clamp(max=99))
        d_unc = torch.where(done_b, 99, (d_unc + 1).clamp(max=99))
        tile_tgt[t, :, :, 0] = (d_occ <= horizon).float()
        tile_tgt[t, :, :, 1] = (d_unc <= horizon).float()
        d_occ = torch.where(enemy_now[t], 0, d_occ)
        d_unc = torch.where(uncov_now[t], 0, d_unc)

        d_die = torch.where(done_b, 99, (d_die + 1).clamp(max=99))
        d_sk = torch.where(done_b, 99, (d_sk + 1).clamp(max=99))
        d_blk = torch.where(done_b, 99, (d_blk + 1).clamp(max=99))
        op_tgt[t, :, :, 0] = (d_die <= horizon).float()
        op_tgt[t, :, :, 1] = (d_sk <= horizon).float()
        op_tgt[t, :, :, 2] = (d_blk <= horizon).float()
        d_die = torch.where(died_now[t], 0, d_die)
        d_sk = torch.where(sk_active[t], 0, d_sk)
        d_blk = torch.where(blocking[t], 0, d_blk)

    return tile_tgt, tile_mask, op_tgt, op_mask


def _safe_kl(cur_l: torch.Tensor, anc_l: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(cur_l.float(), dim=-1)
    lq = F.log_softmax(anc_l.float(), dim=-1)
    p_t = lp.exp()
    return torch.where(p_t > 1e-8, p_t * (lp - lq), torch.zeros_like(p_t)).sum(dim=-1)


def _v_obs_distill_loss(
    v_obs_1: torch.Tensor,
    v_obs_2: torch.Tensor,
    v_target: torch.Tensor,
    stage_idx: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    klein4_div: int = 1,
) -> torch.Tensor:
    tgt = v_target.detach().float()
    if stage_idx is not None:
        si = stage_idx.long()
        if klein4_div > 1:
            si = torch.where(si > 0, 1 + (si - 1) // klein4_div, torch.zeros_like(si))
        h = (si * 2654435761) >> 16
        b1 = ((h + 0) & 1).float()
        b2 = ((h + 1) & 1).float()
    else:
        b1 = (torch.rand_like(tgt) < 0.5).float()
        b2 = (torch.rand_like(tgt) < 0.5).float()
    if mask is not None:
        m = mask.float()
        b1 = b1 * m
        b2 = b2 * m
    l1 = (F.smooth_l1_loss(v_obs_1.float(), tgt, beta=2.0, reduction="none") * b1).sum() / b1.sum().clamp(min=1.0)
    l2 = (F.smooth_l1_loss(v_obs_2.float(), tgt, beta=2.0, reduction="none") * b2).sum() / b2.sum().clamp(min=1.0)
    return 0.5 * (l1 + l2)


def make_hindsight_try1_obs(ep_obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Create a Hindsight Try-1 relabeled copy of a Try-2/3 winning episode (preserves `range_grid`, zeroes Try-2 info)."""
    out = {k: v for k, v in ep_obs.items()}
    g_copy = ep_obs["grid"].clone()
    g_copy[:, 31].zero_()  # zero prevFailHeatmap
    out["grid"] = g_copy

    gl_copy = ep_obs["global"].clone()
    gl_copy[:, 12:19].zero_()  # zero trialIdx + prev* summary fields (leaves glob[19]=is_vision_coarse intact!)
    out["global"] = gl_copy

    if "dir_bias" in ep_obs:
        db_copy = ep_obs["dir_bias"].clone()
        db_copy[..., 9].zero_()  # zero failHeatmapCov (dir_bias[9]) to prevent Try-2 leak
        out["dir_bias"] = db_copy

    out["events"] = torch.zeros_like(ep_obs["events"])
    out["event_tiles"] = torch.zeros_like(ep_obs["event_tiles"])
    return out


@torch.inference_mode()
def recompute_clean_h_mem(
    policy: CommanderV12Policy,
    hs_obs: dict[str, torch.Tensor],
    global_stage_idx: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    """Recompute leak-free Try-1 recurrent `h_mem [L, 16, D]` over `hs_obs` (including `range_grid`)."""
    L = hs_obs["grid"].shape[0]
    use_amp = device.type == "cuda"
    si = torch.full((L,), int(global_stage_idx), device=device, dtype=torch.int32)
    was_training = policy.training
    policy.eval()
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        _, _, _, _, h_lat, _, _, _ = policy._backbone_tensors_noaux(
            hs_obs["grid"],
            hs_obs["squad"],
            hs_obs["global"],
            hs_obs["entities"],
            hs_obs["entity_tiles"],
            hs_obs["events"],
            hs_obs["event_tiles"],
            hs_obs.get("squad_tiles"),
            hs_obs.get("range_grid"),
            si,
        )
    h = policy.init_memory(1, device)
    h_pre = torch.empty((L, policy.n_latents, policy.d_model), device=device, dtype=h_lat.dtype)
    h_lat_f = h_lat.float()
    for t in range(L):
        h_pre[t].copy_(h[0].to(h_lat.dtype))
        h = policy.mem_gru(h_lat_f[t : t + 1], h)
    if was_training:
        policy.train()
    return h_pre


# ---------------------------------------------------------------------------
# PPO & SIL Macro-Batch Steps (V12)
# ---------------------------------------------------------------------------
def ppo_macro_batch_step_v12(
    policy: CommanderV12Policy,
    active_opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    actor_clip_params: list[torch.nn.Parameter],
    critic_clip_params: list[torch.nn.Parameter],
    chk_obs: dict[str, torch.Tensor],
    chk_act: torch.Tensor,
    chk_logp: torch.Tensor,
    chk_adv: torch.Tensor,
    chk_ret: torch.Tensor,
    chk_done: torch.Tensor,
    chk_risk: torch.Tensor,
    chk_risk_mask: torch.Tensor,
    chk_aux_slow_tgt: torch.Tensor,
    chk_aux_slow_mask: torch.Tensor,
    chk_tile_tgt: torch.Tensor,
    chk_tile_mask: torch.Tensor,
    chk_op_tgt: torch.Tensor,
    chk_op_mask: torch.Tensor,
    chk_h_init: torch.Tensor,
    macro_mb: torch.Tensor,
    mb_chunks: int,
    grad_accum: int,
    in_warmup: bool,
    clip_coef: float,
    ent_coef: float,
    fw_coef: float,
    aux_coef: float,
    tile_aux_coef: float,
    op_aux_coef: float,
    kl_bc_coef: float,
    kl_ema_coef: float,
    moe_bias_rate: float,
    chk_anc_a5: torch.Tensor | None,
    chk_anc_sl: torch.Tensor | None,
    chk_anc_td: torch.Tensor | None,
    chk_ema_a5: torch.Tensor | None,
    chk_ema_sl: torch.Tensor | None,
    chk_ema_td: torch.Tensor | None,
    use_amp: bool,
    amp_dtype: torch.dtype,
    klein4_div: int = 1,
    step_optimizer: bool = True,
) -> dict[str, torch.Tensor]:
    """Execute ONE exact V12 PPO macro-batch with full macro-batch normalization & mask denominators."""
    assert macro_mb.numel() == mb_chunks * grad_accum
    ga = grad_accum
    dev = chk_adv.device

    macro_adv = chk_adv.index_select(1, macro_mb)
    macro_adv = (macro_adv - macro_adv.mean()) / (macro_adv.std() + 1e-8)

    macro_ev_all = chk_obs["events"].index_select(1, macro_mb)
    macro_gl_all = chk_obs["global"].index_select(1, macro_mb)
    _, macro_has_ev_all = compute_future_wave_targets(macro_ev_all, macro_gl_all)
    macro_fw_denom = macro_has_ev_all.sum().clamp(min=1.0)

    macro_risk_denom = chk_risk_mask.index_select(1, macro_mb).sum().clamp(min=1.0)
    macro_slow_denom = chk_aux_slow_mask.index_select(1, macro_mb).sum().clamp(min=1.0)
    macro_tile_denom = chk_tile_mask.index_select(1, macro_mb).sum().clamp(min=1.0)
    macro_op_denom = chk_op_mask.index_select(1, macro_mb).sum().clamp(min=1.0)

    has_bc_anc = (not in_warmup) and (chk_anc_a5 is not None) and (kl_bc_coef > 1e-6)
    has_ema_anc = (not in_warmup) and (chk_ema_a5 is not None) and (kl_ema_coef > 1e-6)
    if has_bc_anc or has_ema_anc:
        macro_a5 = chk_act.index_select(1, macro_mb)[:, :, 0]
        macro_is_a = (macro_a5 > 0).float()
        macro_is_d = (macro_a5 == 1).float()
        macro_ev_f = macro_ev_all.float()
        macro_has_fail = ((macro_ev_f[..., 3] > 0.5) | (macro_ev_f[..., 4] > 0.5)).any(dim=-1).float()
        macro_sq_f = chk_obs["squad"].index_select(1, macro_mb).float()
        macro_low_hp = ((macro_sq_f[..., SQ_DEPLOYED_IDX] > 0.5) & (macro_sq_f[..., SQ_HP_IDX] < 0.30)).any(dim=-1).float()
        macro_w_a5_kl = (1.0 - macro_low_hp) * (1.0 - 0.95 * macro_has_fail)
        macro_w_sp_kl = 1.0 - macro_has_fail
        macro_w_a5_denom = macro_w_a5_kl.sum().clamp(min=1.0)
        macro_w_sl_denom = (macro_is_a * macro_w_sp_kl).sum().clamp(min=1.0)
        macro_w_td_denom = (macro_is_d * macro_w_sp_kl).sum().clamp(min=1.0)
    else:
        macro_w_a5_denom = macro_w_sl_denom = macro_w_td_denom = None

    tile_pos_w = torch.tensor([4.0, 4.0], device=dev, dtype=torch.float32)
    op_pos_w = torch.tensor([4.0, 1.5, 1.5], device=dev, dtype=torch.float32)

    active_opt.zero_grad(set_to_none=True)
    v_loss_acc = torch.zeros((), device=dev)
    v_obs_loss_acc = torch.zeros((), device=dev)
    kl_acc = torch.zeros((), device=dev)
    aux_fast_acc = torch.zeros((), device=dev)
    aux_slow_acc = torch.zeros((), device=dev)
    tile_aux_acc = torch.zeros((), device=dev)
    op_aux_acc = torch.zeros((), device=dev)
    macro_moe_counts = None

    for g in range(ga):
        s_g = g * mb_chunks
        e_g = s_g + mb_chunks
        mb = macro_mb[s_g:e_g]

        mb_obs = {k: v.index_select(1, mb) for k, v in chk_obs.items()}
        mb_act = chk_act.index_select(1, mb)
        mb_done = chk_done.index_select(1, mb)
        mb_h0 = chk_h_init.index_select(0, mb)
        mb_ret = chk_ret.index_select(1, mb)
        mb_risk = chk_risk.index_select(1, mb)
        mb_risk_m = chk_risk_mask.index_select(1, mb)
        mb_slow_tgt = chk_aux_slow_tgt.index_select(1, mb)
        mb_slow_m = chk_aux_slow_mask.index_select(1, mb)
        mb_tile_tgt = chk_tile_tgt.index_select(1, mb)
        mb_tile_m = chk_tile_mask.index_select(1, mb)
        mb_op_tgt = chk_op_tgt.index_select(1, mb)
        mb_op_m = chk_op_mask.index_select(1, mb)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = policy.eval_chunk(mb_obs, mb_act, mb_done, mb_h0)
            v_priv = out["v_priv"]
            v_logits = out["v_priv_logits"]
            v_loss = policy.value_head.loss(v_logits.reshape(-1, v_logits.shape[-1]), mb_ret.reshape(-1))
            v_obs_tgt = 0.5 * mb_ret + 0.5 * v_priv.detach()
            v_obs_loss = _v_obs_distill_loss(
                out["v_obs_1"], out["v_obs_2"], v_obs_tgt,
                stage_idx=mb_obs.get("stage_idx"), klein4_div=klein4_div,
            )

            risk_bce = F.binary_cross_entropy_with_logits(out["risk_logits"], mb_risk, reduction="none").mean(dim=-1)
            risk_loss_c = (risk_bce * mb_risk_m).sum() / macro_risk_denom

            af_bce = F.binary_cross_entropy_with_logits(out["aux_fast_logits"], mb_risk, reduction="none").mean(dim=-1)
            aux_fast_c = (af_bce * mb_risk_m).sum() / macro_risk_denom

            as_l = out["aux_slow_logits"]
            bce_w = F.binary_cross_entropy_with_logits(as_l[..., 0], mb_slow_tgt[..., 0], reduction="none")
            bce_l = F.binary_cross_entropy_with_logits(as_l[..., 1], mb_slow_tgt[..., 1], reduction="none")
            mse_r = (torch.sigmoid(as_l[..., 2]) - mb_slow_tgt[..., 2]).pow(2)
            aux_slow_c = (((bce_w + bce_l + 2.0 * mse_r) / 3.0) * mb_slow_m).sum() / macro_slow_denom

            t_bce = F.binary_cross_entropy_with_logits(
                out["tile_aux_logits"], mb_tile_tgt, pos_weight=tile_pos_w, reduction="none"
            ).mean(dim=-1)
            tile_aux_c = (t_bce * mb_tile_m).sum() / macro_tile_denom

            o_bce = F.binary_cross_entropy_with_logits(
                out["op_aux_logits"], mb_op_tgt, pos_weight=op_pos_w, reduction="none"
            )
            op_aux_c = (o_bce * mb_op_m).sum() / macro_op_denom

            fw_tgt, has_ev = compute_future_wave_targets(mb_obs["events"], mb_obs["global"])
            fw_bce = F.binary_cross_entropy_with_logits(out["fw_logits"], fw_tgt, reduction="none").mean(dim=-1)
            fw_loss_c = (fw_bce * has_ev).sum() / macro_fw_denom

            if in_warmup:
                loss_g = (
                    (v_loss + 0.3 * v_obs_loss) / float(ga)
                    + 0.3 * risk_loss_c
                    + 0.5 * aux_coef * (aux_fast_c + aux_slow_c)
                    + tile_aux_coef * tile_aux_c
                    + op_aux_coef * op_aux_c
                )
                approx_kl_t = v_loss.new_zeros(())
            else:
                mb_adv = macro_adv[:, s_g:e_g]
                log_ratio = out["logp"] - chk_logp.index_select(1, mb)
                ratio = log_ratio.exp()
                approx_kl_t = ((ratio - 1.0) - log_ratio).detach().mean()
                pg_loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef),
                ).mean()

                ev_mb = mb_obs["events"].float()
                has_fail_ev = ((ev_mb[..., 3] > 0.5) | (ev_mb[..., 4] > 0.5)).any(dim=-1).float()
                ent_scale = 1.0 + 0.5 * has_fail_ev
                loss_g = (
                    (pg_loss + 0.5 * v_loss + 0.25 * v_obs_loss - (ent_coef * ent_scale * out["ent"]).mean()) / float(ga)
                    + 0.3 * risk_loss_c
                    + fw_coef * fw_loss_c
                    + aux_coef * (0.5 * aux_fast_c + 0.5 * aux_slow_c)
                    + tile_aux_coef * tile_aux_c
                    + op_aux_coef * op_aux_c
                )

                if has_bc_anc or has_ema_anc:
                    cur_a5, cur_sl, cur_td = out["a5_logits"], out["sl_logits"], out["td_logits"]
                    a5_t = mb_act[:, :, 0]
                    is_a = (a5_t > 0).float()
                    is_d = (a5_t == 1).float()
                    sq_mb = mb_obs["squad"].float()
                    low_hp_any = ((sq_mb[..., SQ_DEPLOYED_IDX] > 0.5) & (sq_mb[..., SQ_HP_IDX] < 0.30)).any(dim=-1).float()
                    w_a5_kl = (1.0 - low_hp_any) * (1.0 - 0.95 * has_fail_ev)
                    w_sp_kl = 1.0 - has_fail_ev

                    if has_bc_anc:
                        kl_a5 = (_safe_kl(cur_a5, chk_anc_a5.index_select(1, mb)) * w_a5_kl).sum() / macro_w_a5_denom
                        kl_sl = (_safe_kl(cur_sl, chk_anc_sl.index_select(1, mb)) * is_a * w_sp_kl).sum() / macro_w_sl_denom
                        kl_td = (_safe_kl(cur_td, chk_anc_td.index_select(1, mb)) * is_d * w_sp_kl).sum() / macro_w_td_denom
                        loss_g = loss_g + kl_bc_coef * (0.10 * kl_a5 + 0.8 * kl_sl + 0.8 * kl_td)

                    if has_ema_anc:
                        eka5 = (_safe_kl(cur_a5, chk_ema_a5.index_select(1, mb)) * w_a5_kl).sum() / macro_w_a5_denom
                        eksl = (_safe_kl(cur_sl, chk_ema_sl.index_select(1, mb)) * is_a * w_sp_kl).sum() / macro_w_sl_denom
                        ektd = (_safe_kl(cur_td, chk_ema_td.index_select(1, mb)) * is_d * w_sp_kl).sum() / macro_w_td_denom
                        loss_g = loss_g + kl_ema_coef * (0.10 * eka5 + 0.8 * eksl + 0.8 * ektd)

        scaler.scale(loss_g).backward()

        with torch.no_grad():
            v_loss_acc += v_loss.detach() / float(ga)
            v_obs_loss_acc += v_obs_loss.detach() / float(ga)
            kl_acc += approx_kl_t / float(ga)
            aux_fast_acc += aux_fast_c.detach()
            aux_slow_acc += aux_slow_c.detach()
            tile_aux_acc += tile_aux_c.detach()
            op_aux_acc += op_aux_c.detach()
            if not in_warmup:
                mc = out["moe_counts"]
                macro_moe_counts = mc if macro_moe_counts is None else (macro_moe_counts + mc)

    if step_optimizer:
        scaler.unscale_(active_opt)
        if in_warmup:
            nn.utils.clip_grad_norm_(critic_clip_params, 2.0)
        else:
            nn.utils.clip_grad_norm_(actor_clip_params, 0.5)
            nn.utils.clip_grad_norm_(critic_clip_params, 2.0)
        scaler.step(active_opt)
        scaler.update()
        if (not in_warmup) and (macro_moe_counts is not None):
            policy.update_moe_biases(macro_moe_counts, rate=moe_bias_rate)

    return {
        "v_loss": v_loss_acc,
        "v_obs_loss": v_obs_loss_acc,
        "kl": kl_acc,
        "aux_fast": aux_fast_acc,
        "aux_slow": aux_slow_acc,
        "tile_aux": tile_aux_acc,
        "op_aux": op_aux_acc,
    }


def sil_macro_batch_step_v12(
    policy: CommanderV12Policy,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    actor_clip_params: list[torch.nn.Parameter],
    critic_clip_params: list[torch.nn.Parameter],
    s_obs_full: dict[str, torch.Tensor],
    s_act_full: torch.Tensor,
    s_done_full: torch.Tensor,
    s_ret_full: torch.Tensor,
    s_h_full: torch.Tensor,
    s_weight_full: torch.Tensor,
    mb_chunks: int,
    grad_accum: int,
    use_amp: bool,
    amp_dtype: torch.dtype,
    sil_pg_coef: float = 0.2,
    step_optimizer: bool = True,
):
    """V12 SIL step (including `range_grid`): single-pass clipped AWR, NO `aux_slow`, NO `update_moe_biases()`."""
    ga = grad_accum
    if s_act_full.numel() == 0 or s_act_full.shape[1] < mb_chunks * ga:
        return
    assert s_act_full.shape[1] == mb_chunks * ga
    w_seq_full = s_weight_full.view(1, -1)
    macro_sil_act_w = torch.where(s_act_full[:, :, 0] > 0, 2.0, 0.5) * w_seq_full
    macro_act_w_denom = macro_sil_act_w.sum().clamp(min=1.0)

    optimizer.zero_grad(set_to_none=True)
    for g in range(ga):
        sl = slice(g * mb_chunks, (g + 1) * mb_chunks)
        so = {k: v[:, sl] for k, v in s_obs_full.items()}
        sa = s_act_full[:, sl]
        sd = s_done_full[:, sl]
        sr = s_ret_full[:, sl]
        sh = s_h_full[sl]
        sw = w_seq_full[:, sl]

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = policy.eval_chunk(so, sa, sd, sh)
            sil_adv = torch.clamp(sr - out["v_priv"].detach(), min=0.0, max=4.0)
            pos_mask = (sil_adv > 1e-4).float() * sw
            sil_act_w = torch.where(sa[:, :, 0] > 0, 2.0, 0.5) * sw
            sil_pg = -(sil_adv * sil_act_w * torch.clamp(out["logp"], min=-15.0)).sum() / macro_act_w_denom
            sil_v = policy.value_head.loss_masked(out["v_priv_logits"], sr, pos_mask) / float(ga)
            s_loss_g = float(sil_pg_coef) * sil_pg + 0.1 * sil_v
        scaler.scale(s_loss_g).backward()

    if step_optimizer:
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(actor_clip_params, 0.5)
        nn.utils.clip_grad_norm_(critic_clip_params, 2.0)
        scaler.step(optimizer)
        scaler.update()


# ---------------------------------------------------------------------------
# Evaluation Utilities (V12 12-slot + range_grid)
# ---------------------------------------------------------------------------
def stage_eval_seed(sid: str) -> int:
    h = 2166136261
    for ch in sid:
        h = ((h ^ ord(ch)) * 16777619) & 0x7FFFFFFF
    return max(1, h)


def _run_vectorized_eval_batch(
    eval_env: AueVecEnvV12,
    policy: CommanderV12Policy,
    device: torch.device,
    amp_dtype: torch.dtype,
    specs: list[dict],
    n_real: int,
    record_replay: bool = False,
    deterministic: bool = True,
    temperature: float = 1.0,
):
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
            act, _, _, h_next = policy.act_step(
                obs_to_torch(obs, device, float_dtype=obs_dt),
                h_mem=h_mem,
                deterministic=deterministic,
                temperature=temperature,
            )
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


def eval_suite_v12(
    eval_env: AueVecEnvV12,
    policy: CommanderV12Policy,
    device: torch.device,
    amp_dtype: torch.dtype,
    stage_ids: list[str],
    record_stages: set[str] | None = None,
    vision_coarse: bool = False,
):
    was_training = policy.training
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

    if was_training:
        policy.train()
    return {
        "win_rate": float(np.mean([v["win"] for v in per_stage.values()])),
        "three_star_rate": float(np.mean([v["three_star"] for v in per_stage.values()])),
        "avg_kills_ratio": float(np.mean([v["kills_ratio"] for v in per_stage.values()])),
        "avg_return": float(np.mean([v["ret"] for v in per_stage.values()])),
        "ms_per_step": round(1000.0 * (time.time() - t0) / max(1, total_steps), 2),
        "per_stage": per_stage,
    }, replays


def split_eval_suite_metrics(full_eval: dict, sub_stage_ids: list[str]) -> dict:
    per = {sid: full_eval["per_stage"][sid] for sid in sub_stage_ids if sid in full_eval["per_stage"]}
    if not per:
        return {
            "win_rate": 0.0,
            "three_star_rate": 0.0,
            "avg_kills_ratio": 0.0,
            "avg_return": 0.0,
            "ms_per_step": full_eval.get("ms_per_step", 0.0),
            "per_stage": {},
        }
    return {
        "win_rate": float(np.mean([v["win"] for v in per.values()])),
        "three_star_rate": float(np.mean([v["three_star"] for v in per.values()])),
        "avg_kills_ratio": float(np.mean([v["kills_ratio"] for v in per.values()])),
        "avg_return": float(np.mean([v["ret"] for v in per.values()])),
        "ms_per_step": full_eval.get("ms_per_step", 0.0),
        "per_stage": per,
    }


def _sample_distinct_valid_squad(
    rng: np.random.Generator,
    op_ids: list[str],
    op_static: np.ndarray,
    skill_mask: np.ndarray,
    default_skill: np.ndarray,
    seen_sigs: set[tuple],
    n_slots: int = N_SLOTS,
) -> tuple[list[str], list[int]]:
    M = len(op_ids)
    melee_idx = np.flatnonzero(op_static[:, 1] > 0.5)
    ranged_idx = np.flatnonzero(op_static[:, 2] > 0.5)
    heal_idx = np.flatnonzero((op_static[:, 4] > 0.5) | (op_static[:, 19] > 0.5))
    dp_idx = np.flatnonzero(op_static[:, 21] > 0.5)
    all_idx = np.arange(M)

    for attempt in range(32):
        chosen: list[int] = []
        used: set[int] = set()

        def _pick(pool: np.ndarray, count: int):
            avail = [int(i) for i in pool if int(i) not in used]
            if not avail:
                return
            rng.shuffle(avail)
            for i in avail[:count]:
                if len(chosen) < n_slots:
                    used.add(i)
                    chosen.append(i)

        if M >= n_slots:
            _pick(dp_idx, 2)
            _pick(heal_idx, 2)
            _pick(melee_idx, 3)
            _pick(ranged_idx, 3)
            _pick(all_idx, n_slots - len(chosen))
        else:
            _pick(all_idx, M)

        rng.shuffle(chosen)
        sq_ids = [op_ids[i] for i in chosen]
        sq_sks = []
        for i in chosen:
            unlocked = np.flatnonzero(skill_mask[i] > 0.5)
            if len(unlocked) == 0:
                sq_sks.append(int(default_skill[i]))
            elif attempt > 16 or rng.random() < 0.5:
                sq_sks.append(int(rng.choice(unlocked)))
            else:
                sq_sks.append(int(default_skill[i]))

        sig = tuple(sorted(zip(sq_ids, sq_sks)))
        if sig not in seen_sigs or attempt == 31:
            seen_sigs.add(sig)
            return sq_ids, sq_sks
    return [op_ids[i] for i in range(min(M, n_slots))], [int(default_skill[i]) for i in range(min(M, n_slots))]


def eval_v_obs_lcb_rerank_v12(
    eval_env: AueVecEnvV12,
    policy: CommanderV12Policy,
    device: torch.device,
    amp_dtype: torch.dtype,
    stage_ids: list[str],
    k_candidates: int = 4,
    beta: float = 1.0,
) -> dict:
    was_training = policy.training
    policy.eval()
    B = eval_env.num_envs
    use_amp = device.type == "cuda"
    obs_dt = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32
    per_stage = {}
    lcb_gaps = []
    vobs_stds = []

    if not stage_ids:
        if was_training:
            policy.train()
        return {
            "k": k_candidates, "beta": beta, "win_rate": 0.0, "three_star_rate": 0.0,
            "avg_kills_ratio": 0.0, "avg_return": 0.0, "mean_lcb_gain": 0.0, "mean_vobs_std": 0.0,
            "per_stage": {},
        }

    seed0 = stage_eval_seed(stage_ids[0])
    eval_env.reset(domain_rand=False, specs=[{"stage_id": stage_ids[0], "domain_rand": False, "seed": seed0}] * B)
    dbg0 = eval_env.get_squad_debug(0)
    t1_squad_ids = list(dbg0["squad_ids"])
    t1_squad_skills = [int(s) for s in dbg0["squad_skills"]]

    winning_pairs: list[tuple[str, dict]] = []
    for sid in stage_ids:
        base_seed = stage_eval_seed(sid)
        ctx = eval_env.get_stage_draft_context(sid)
        op_ids = ctx["op_ids"]
        op_static = ctx["op_static"]
        skill_mask = ctx["skill_mask"]
        default_skill = ctx["default_skill"]
        M = len(op_ids)
        eff_slots = min(N_SLOTS, M)

        seen_sigs: set[tuple] = {tuple(sorted(zip(t1_squad_ids, t1_squad_skills)))}
        cand_specs = [
            {
                "stage_id": sid,
                "squad_ids": list(t1_squad_ids),
                "squad_skills": list(t1_squad_skills),
                "strict_skills": True,
                "domain_rand": False,
                "seed": base_seed,
            }
        ]
        for k in range(1, k_candidates):
            rng_k = np.random.default_rng(base_seed + 1009 * k)
            sq_ids, sq_sks = _sample_distinct_valid_squad(
                rng_k, op_ids, op_static, skill_mask, default_skill, seen_sigs, n_slots=eff_slots
            )
            cand_specs.append({
                "stage_id": sid,
                "squad_ids": sq_ids,
                "squad_skills": sq_sks,
                "strict_skills": True,
                "domain_rand": False,
                "seed": base_seed,
            })

        lcb_list = []
        std_list = []
        first_squad_ref = None
        any_diff = False
        for c_start in range(0, k_candidates, B):
            c_batch = cand_specs[c_start : c_start + B]
            n_c = len(c_batch)
            padded_specs = list(c_batch)
            while len(padded_specs) < B:
                padded_specs.append(c_batch[0])
            obs0 = eval_env.reset(domain_rand=False, specs=padded_specs)
            if first_squad_ref is None:
                first_squad_ref = obs0["squad"][0].copy()
                if n_c > 1 and np.abs(obs0["squad"][1:n_c] - first_squad_ref[None, ...]).max() > 1e-4:
                    any_diff = True
            elif np.abs(obs0["squad"][:n_c] - first_squad_ref[None, ...]).max() > 1e-4:
                any_diff = True

            obs0_nopr = {k: v for k, v in obs0.items() if k != "priv_obs"}
            obs0_t = obs_to_torch(obs0_nopr, device, float_dtype=obs_dt)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _, v_std, v_lcb = policy.predict_v_obs_lcb(obs0_t, h_mem=None, beta=beta)
            lcb_list.append(v_lcb[:n_c].float().cpu().numpy())
            std_list.append(v_std[:n_c].float().cpu().numpy())

        if k_candidates > 1 and M > eff_slots:
            assert any_diff, f"eval_v_obs_lcb_rerank_v12: all {k_candidates} candidate squads were identical for {sid}!"

        lcb_np = np.concatenate(lcb_list, axis=0)
        std_np = np.concatenate(std_list, axis=0)
        best_k = int(np.argmax(lcb_np))
        lcb_gaps.append(float(lcb_np[best_k] - np.mean(lcb_np)))
        vobs_stds.append(float(np.mean(std_np)))
        winning_pairs.append((sid, cand_specs[best_k]))

    for start in range(0, len(winning_pairs), B):
        chunk = winning_pairs[start : start + B]
        n_real = len(chunk)
        batch_specs = [sp for _, sp in chunk]
        while len(batch_specs) < B:
            batch_specs.append(batch_specs[0])
        res_list, _ = _run_vectorized_eval_batch(eval_env, policy, device, amp_dtype, batch_specs, n_real=n_real)
        for i, (sid, _) in enumerate(chunk):
            per_stage[sid] = res_list[i]

    if was_training:
        policy.train()
    return {
        "k": k_candidates,
        "beta": beta,
        "win_rate": float(np.mean([v["win"] for v in per_stage.values()])),
        "three_star_rate": float(np.mean([v["three_star"] for v in per_stage.values()])),
        "avg_kills_ratio": float(np.mean([v["kills_ratio"] for v in per_stage.values()])),
        "avg_return": float(np.mean([v["ret"] for v in per_stage.values()])),
        "mean_lcb_gain": round(float(np.mean(lcb_gaps)), 4) if lcb_gaps else 0.0,
        "mean_vobs_std": round(float(np.mean(vobs_stds)), 4) if vobs_stds else 0.0,
        "per_stage": per_stage,
    }


def eval_try2_ablation_v12(
    eval_env: AueVecEnvV12,
    policy: CommanderV12Policy,
    device: torch.device,
    amp_dtype: torch.dtype,
    stage_ids: list[str],
):
    was_training = policy.training
    policy.eval()
    B = eval_env.num_envs
    t1_res, t2_real_res, t2_zero_res = {}, {}, {}

    for start in range(0, len(stage_ids), B):
        batch = stage_ids[start : start + B]
        n_real = len(batch)

        specs_t1 = [{"stage_id": sid, "domain_rand": False, "seed": stage_eval_seed(sid)} for sid in batch]
        while len(specs_t1) < B:
            specs_t1.append(specs_t1[0])
        res1, _ = _run_vectorized_eval_batch(eval_env, policy, device, amp_dtype, specs_t1, n_real)

        reports = [eval_env.get_trial_report(i)["trial_info"] for i in range(n_real)]
        for i, sid in enumerate(batch):
            r = res1[i]
            t1_res[sid] = {"win": r["win"], "3s": r["three_star"], "kr": r["kills_ratio"], "ret": r["ret"]}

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

        specs_t2z = []
        for i, sid in enumerate(batch):
            zi = dict(reports[i])
            zi["trialIdx"] = 0
            zi["prevWin"] = 0.0
            zi["prevLeaksNorm"] = 0.0
            zi["prevKillsRatio"] = 0.0
            zi["prevAirRatio"] = 0.0
            zi["prevHighDefRatio"] = 0.0
            zi["tTry1EndNorm"] = 0.0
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

    if was_training:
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


# ---------------------------------------------------------------------------
# Online Frontier ExIt -> DualKeySILBufferV12
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_online_frontier_exit_to_sil(
    search_env: AueVecEnvV12,
    policy: CommanderV12Policy,
    sil_buf: DualKeySILBufferV12,
    train_stages: list[str],
    stage_3s_ema: np.ndarray,
    stage_kr_ema: np.ndarray,
    stage_to_global: dict[str, int],
    device: torch.device,
    amp_dtype: torch.dtype,
    chunk_len: int,
    gamma: float = 0.995,
    k_rollouts: int = 4,
    temperature: float = 0.45,
    max_steps: int = 320,
    seed_offset: int = 0,
) -> dict:
    policy.eval()
    B = search_env.num_envs
    n_stages_batch = max(1, B // k_rollouts)
    order = np.argsort(stage_3s_ema + 0.05 * (stage_kr_ema < 0.15).astype(np.float32))
    pool_k = min(len(order), max(12, n_stages_batch))
    cand_pool = order[:pool_k]
    chosen_local = np.random.choice(cand_pool, size=min(n_stages_batch, len(cand_pool)), replace=False).tolist()

    specs = []
    slot_local_si = []
    for li in chosen_local:
        sid = train_stages[li]
        for k in range(k_rollouts):
            if len(specs) < B:
                specs.append({
                    "stage_id": sid,
                    "domain_rand": False,
                    "seed": stage_eval_seed(sid) + 31337 * (seed_offset + 1) + 97 * k,
                })
                slot_local_si.append(li)
    n_real = len(specs)
    while len(specs) < B:
        specs.append(specs[0])
        slot_local_si.append(slot_local_si[0])

    use_amp = device.type == "cuda"
    obs_dt = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32
    obs = search_env.reset(domain_rand=False, specs=specs)
    h_mem = policy.init_memory(B, device)

    ep_obs_rec = [[] for _ in range(n_real)]
    ep_act_rec = [[] for _ in range(n_real)]
    ep_rew_rec = [[] for _ in range(n_real)]
    ep_h_rec = [[] for _ in range(n_real)]
    done_flags = np.zeros(B, dtype=bool)
    done_flags[n_real:] = True
    won_3s = np.zeros(n_real, dtype=bool)
    won_any = np.zeros(n_real, dtype=bool)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        for _ in range(max_steps):
            if done_flags[:n_real].all():
                break
            obs_t = obs_to_torch(obs, device, float_dtype=obs_dt)
            act, _, _, h_next = policy.act_step(obs_t, h_mem=h_mem, deterministic=False, temperature=temperature)
            act_np = act.cpu().numpy()
            if done_flags.any():
                act_np[done_flags] = 0

            h_cpu = h_mem.to(torch.float16).cpu().numpy()
            for i in range(n_real):
                if not done_flags[i]:
                    sl_i = int(np.clip(act_np[i, 1], 0, N_SLOTS - 1))
                    snap = {}
                    for k_o, v_o in obs.items():
                        if k_o == "stage_idx":
                            continue
                        if k_o == "dir_bias":
                            snap[k_o] = v_o[i, sl_i].copy()
                        else:
                            snap[k_o] = v_o[i].copy()
                    ep_obs_rec[i].append(snap)
                    ep_act_rec[i].append(act_np[i].copy())
                    ep_h_rec[i].append(h_cpu[i].copy())

            obs, rew, dones, infos = search_env.step(act_np, auto_reset=False, domain_rand=False)
            h_mem = h_next
            for i in range(n_real):
                if not done_flags[i]:
                    ep_rew_rec[i].append(float(rew[i]))
                    if dones[i]:
                        done_flags[i] = True
                        if infos["three_star"][i] > 0.5:
                            won_3s[i] = True
                        if infos["win"][i] > 0.5:
                            won_any[i] = True

    chunks_added = 0
    wins_found = 0
    cold_wins_found = 0
    for i in range(n_real):
        li = slot_local_si[i]
        is_3s = bool(won_3s[i])
        is_cold_win = (not is_3s) and bool(won_any[i]) and (float(stage_3s_ema[li]) < 0.05)
        if not (is_3s or is_cold_win):
            continue
        L = len(ep_rew_rec[i])
        if L < chunk_len:
            continue
        if is_3s:
            wins_found += 1
        else:
            cold_wins_found += 1
        G = 0.0
        rets = np.empty(L, dtype=np.float32)
        for t in range(L - 1, -1, -1):
            G = ep_rew_rec[i][t] + gamma * G
            rets[t] = G
        done_arr = np.zeros(L, dtype=np.float32)
        done_arr[-1] = 1.0
        obs_ep = {k_o: np.stack([s[k_o] for s in ep_obs_rec[i]], axis=0) for k_o in ep_obs_rec[i][0].keys()}
        act_ep = np.stack(ep_act_rec[i], axis=0)
        h_ep = np.stack(ep_h_rec[i], axis=0)
        gsi = int(stage_to_global[train_stages[li]])
        chunks_added += sil_buf.add_episode_chunks(
            stage_idx=li,
            is_try2=0,
            obs_dict=obs_ep,
            act_arr=act_ep,
            done_arr=done_arr,
            ret_arr=rets,
            h_mem_arr=h_ep,
            global_stage_idx=gsi,
            is_bc=False,
            sample_weight=1.0 if is_3s else 0.6,
        )

    policy.train()
    return {
        "stages_searched": len(chosen_local),
        "wins_3s": wins_found,
        "wins_cold": cold_wins_found,
        "chunks_added": chunks_added,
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
    perf = 0.5 * (stage_win_ema + stage_3s_ema)
    in_frontier = (perf >= 0.05) & (perf <= 0.85)
    frontier_w = 0.65 + 0.85 * np.exp(-0.5 * ((perf - 0.45) / 0.28) ** 2)
    solvable = np.clip((stage_kr_ema - 0.20) / 0.55, 0.0, 1.0)
    hard_w = 0.25 + 0.45 * solvable
    mastered_w = np.full_like(perf, 0.25)
    w = np.where(in_frontier, frontier_w, np.where(perf < 0.05, hard_w, mastered_w))
    return np.clip(w, 0.25, 2.0)


# ---------------------------------------------------------------------------
# Stage 1A: Sequential-TBPTT BC (V12 12-Slot + RangeGrid)
# ---------------------------------------------------------------------------
def run_stage1_sequential_bc_v12(
    policy: CommanderV12Policy,
    streamer: BCReplayStreamerV12,
    sil_buf: DualKeySILBufferV12,
    train_local_to_global: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype,
    bc_rounds: int,
    eps_per_round: int,
    bc_lr: float,
    chunk_len: int,
    mb_chunks: int,
    moe_bias_rate: float,
    out_dir: str,
    gdrive_dir: str,
    klein4_meta: tuple | None = None,
    seed_min_bc_eps: int = 64,
):
    use_k4 = (klein4_meta is not None) and HAS_KLEIN4
    print(
        f"\n=== STAGE 1A: SEQUENTIAL-TBPTT BC V12 ({bc_rounds} rounds x {eps_per_round} eps | "
        f"pool={streamer.num_replays} clean 3* replays | klein4={int(use_k4)}) ===",
        flush=True,
    )
    use_amp = device.type == "cuda"
    obs_dtype = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    k4_rng = np.random.default_rng(12345)

    ev_gate_params, other_params = [], []
    for pn, pr in policy.named_parameters():
        if not pr.requires_grad:
            continue
        if pn.startswith("value_head."):
            continue
        if "ev_gate" in pn:
            ev_gate_params.append(pr)
        else:
            other_params.append(pr)
    opt = torch.optim.AdamW([
        {"params": other_params, "lr": bc_lr, "weight_decay": 1e-4},
        {"params": ev_gate_params, "lr": bc_lr * 2.0, "weight_decay": 0.0},
    ], eps=1e-5, fused=(device.type == "cuda"))

    tile_pos_w = torch.tensor([4.0, 4.0], device=device, dtype=torch.float32)
    op_pos_w = torch.tensor([4.0, 1.5, 1.5], device=device, dtype=torch.float32)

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
        fw_loss_sum = torch.zeros((), device=device)
        tile_loss_sum = torch.zeros((), device=device)
        op_loss_sum = torch.zeros((), device=device)
        acc_sum = torch.zeros((), device=device)
        dep_hit_sum = torch.zeros((), device=device)
        dep_cnt_sum = torch.zeros((), device=device)
        n_steps_opt = 0

        for b_start in range(0, len(episodes), bc_mb):
            raw_batch = episodes[b_start : b_start + bc_mb]
            Bc = len(raw_batch)
            if Bc < 2:
                continue

            batch_eps = []
            batch_gsi = []
            for ep_obs, ep_act, ep_ret, ep_w, ep_si in raw_batch:
                base_g = int(train_local_to_global[min(max(0, ep_si), len(train_local_to_global) - 1)])
                if use_k4:
                    sym = int(k4_rng.integers(0, 4))
                    ep_obs_s, ep_act_s, sym_g = apply_klein4_bc_episode(
                        ep_obs, ep_act, sym, base_g, klein4_meta[0], klein4_meta[1], klein4_meta[2]
                    )
                    batch_eps.append((ep_obs_s, ep_act_s, ep_ret, ep_w, ep_si))
                    batch_gsi.append(sym_g)
                else:
                    batch_eps.append((ep_obs, ep_act, ep_ret, ep_w, ep_si))
                    batch_gsi.append(base_g)

            max_L = max(len(ep[2]) for ep in batch_eps)
            n_chunks = (max_L + chunk_len - 1) // chunk_len
            total_len = n_chunks * chunk_len

            valid_full = np.zeros((total_len, Bc), dtype=np.float32)
            done_full = np.zeros((total_len, Bc), dtype=np.float32)
            vc_full = np.zeros((total_len, Bc), dtype=np.float32)
            act_full = np.zeros((total_len, Bc, 4), dtype=np.int64)
            si_full = np.zeros((total_len, Bc), dtype=np.int32)
            grid_full = np.zeros((total_len, Bc, GRID_CH, H_PAD, W_PAD), dtype=np.float32)
            squad_full = np.zeros((total_len, Bc, N_SLOTS, SQUAD_DIM), dtype=np.float32)

            for bi, (ep_obs, ep_act, ep_ret, _, _ep_si) in enumerate(batch_eps):
                si_full[:, bi] = batch_gsi[bi]
                L = len(ep_ret)
                valid_full[:L, bi] = 1.0
                act_full[:L, bi] = ep_act
                done_full[L - 1 :, bi] = 1.0
                # V12 explicit glob[19] = is_vision_coarse
                if float(ep_obs["global"][:L, 19].max()) > 0.5:
                    vc_full[:, bi] = 1.0
                grid_full[:L, bi] = ep_obs["grid"]
                squad_full[:L, bi] = ep_obs["squad"]
                if L < total_len:
                    grid_full[L:, bi] = ep_obs["grid"][L - 1]
                    squad_full[L:, bi] = ep_obs["squad"][L - 1]

            with torch.no_grad():
                g_t_all = torch.from_numpy(grid_full).to(device=device, non_blocking=True)
                sq_t_all = torch.from_numpy(squad_full).to(device=device, non_blocking=True)
                ac_t_all = torch.from_numpy(act_full).to(device=device, non_blocking=True)
                dn_t_all = torch.from_numpy(done_full).to(device=device, non_blocking=True)
                vm_t_all = torch.from_numpy(valid_full).to(device=device, non_blocking=True)
                vc_t_all = torch.from_numpy(vc_full).to(device=device, non_blocking=True)
                tile_tgt_all, tile_m_all, op_tgt_all, op_m_all = compute_tile_and_op_aux_targets_gpu(
                    g_t_all, sq_t_all, ac_t_all, dn_t_all, vm_t_all, horizon=10, vision_coarse_seq=vc_t_all
                )

            h_mem = policy.init_memory(Bc, device)
            seed_this_rnd = (rnd == bc_rounds) or (bc_rounds >= 2 and rnd == bc_rounds - 1 and sil_buf.bc_chunk_count() < sil_buf.min_bc_chunks)
            rec_h = (
                [np.zeros((len(ep[2]), policy.n_latents, policy.d_model), dtype=np.float16) for ep in batch_eps]
                if seed_this_rnd
                else None
            )

            for ci in range(n_chunks):
                s, e = ci * chunk_len, (ci + 1) * chunk_len
                vm_chunk = valid_full[s:e]
                if vm_chunk.sum() < 1:
                    break

                obs_np = {
                    k: np.zeros((chunk_len, Bc, *batch_eps[0][0][k].shape[1:]), dtype=batch_eps[0][0][k].dtype)
                    for k in obs_keys
                }
                for bi, (ep_obs, _, ep_ret, _, _) in enumerate(batch_eps):
                    L = len(ep_ret)
                    if s >= L:
                        for k in obs_keys:
                            obs_np[k][:, bi] = ep_obs[k][L - 1]
                        continue
                    end_i = min(e, L)
                    ln = end_i - s
                    for k in obs_keys:
                        obs_np[k][:ln, bi] = ep_obs[k][s:end_i]
                        if ln < chunk_len:
                            obs_np[k][ln:, bi] = ep_obs[k][L - 1]

                obs_np["stage_idx"] = si_full[s:e]
                obs_seq = obs_to_torch(obs_np, device, float_dtype=obs_dtype)
                act_seq = ac_t_all[s:e]
                done_seq = dn_t_all[s:e]
                vm_t = vm_t_all[s:e]

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = policy.eval_chunk(obs_seq, act_seq, done_seq, h_mem, return_h_pre=(rec_h is not None))
                    a5 = act_seq[:, :, 0]
                    is_act = (a5 > 0).float() * vm_t
                    is_dep = (a5 == 1).float() * vm_t

                    nll_a5 = torch.clamp(-out["lp_a5"], max=15.0)
                    nll_sl = torch.clamp(-out["lp_sl"], max=15.0)
                    nll_td = torch.clamp(-out["lp_td"], max=20.0)
                    cls_w = act5_w_t[a5] * vm_t
                    loss_a5 = (nll_a5 * cls_w).sum() / cls_w.sum().clamp(min=1e-4)
                    loss_sl = (nll_sl * is_act).sum() / is_act.sum().clamp(min=1.0)
                    loss_td = (nll_td * is_dep).sum() / is_dep.sum().clamp(min=1.0)

                    fw_tgt, has_ev = compute_future_wave_targets(obs_seq["events"], obs_seq["global"])
                    fw_m = has_ev * vm_t
                    fw_bce = F.binary_cross_entropy_with_logits(out["fw_logits"], fw_tgt, reduction="none").mean(dim=-1)
                    loss_fw = (fw_bce * fw_m).sum() / fw_m.sum().clamp(min=1.0)

                    t_bce = F.binary_cross_entropy_with_logits(
                        out["tile_aux_logits"], tile_tgt_all[s:e], pos_weight=tile_pos_w, reduction="none"
                    ).mean(dim=-1)
                    loss_tile = (t_bce * tile_m_all[s:e]).sum() / tile_m_all[s:e].sum().clamp(min=1.0)

                    o_bce = F.binary_cross_entropy_with_logits(
                        out["op_aux_logits"], op_tgt_all[s:e], pos_weight=op_pos_w, reduction="none"
                    )
                    loss_op = (o_bce * op_m_all[s:e]).sum() / op_m_all[s:e].sum().clamp(min=1.0)

                    loss = (
                        loss_a5 + 0.8 * loss_sl + 1.0 * loss_td
                        + 0.15 * loss_fw + 0.05 * loss_tile + 0.05 * loss_op
                        - 0.01 * (out["ent"] * vm_t).sum() / vm_t.sum().clamp(min=1.0)
                    )

                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(other_params + ev_gate_params, 1.0)
                scaler.step(opt)
                scaler.update()

                policy.update_moe_biases(out["moe_counts"], rate=moe_bias_rate)

                if rec_h is not None and "h_pre" in out:
                    h_pre_np = out["h_pre"].to(torch.float16).cpu().numpy()
                    for bi, (_, _, ep_ret, _, _) in enumerate(batch_eps):
                        L = len(ep_ret)
                        if s < L:
                            end_i = min(e, L)
                            rec_h[bi][s:end_i] = h_pre_np[: end_i - s, bi]

                h_mem = out["h_next"]
                with torch.no_grad():
                    bc_loss_sum += (loss_a5 + loss_sl + loss_td).detach()
                    fw_loss_sum += loss_fw.detach()
                    tile_loss_sum += loss_tile.detach()
                    op_loss_sum += loss_op.detach()
                    pred_a5 = out["a5_logits"].argmax(dim=-1)
                    acc_sum += ((pred_a5 == a5).float() * vm_t).sum() / vm_t.sum().clamp(min=1.0)
                    dep_hit_sum += (((pred_a5 == 1) & (a5 == 1)).float() * vm_t).sum()
                    dep_cnt_sum += is_dep.sum()
                    n_steps_opt += 1

            if rec_h is not None:
                for bi, (ep_obs, ep_act, ep_ret, _, ep_si) in enumerate(batch_eps):
                    if b_start + bi < max(seed_min_bc_eps, 64):
                        done_e = np.zeros(len(ep_ret), dtype=np.float32)
                        done_e[-1] = 1.0
                        sil_buf.add_episode_chunks(
                            stage_idx=1000 + ep_si, is_try2=0, obs_dict=ep_obs,
                            act_arr=ep_act, done_arr=done_e, ret_arr=ep_ret, h_mem_arr=rec_h[bi],
                            global_stage_idx=batch_gsi[bi], is_bc=True, sample_weight=1.0,
                        )

        denom = max(1, n_steps_opt)
        dep_c = float(dep_cnt_sum.item())
        dep_r = (dep_hit_sum.item() / dep_c * 100.0) if dep_c > 0 else 0.0
        print(
            f"  [BC-V12 rnd {rnd:2d}/{bc_rounds}{'|CAL' if is_cal else ''}] eps={len(episodes)} "
            f"(gen={t_gen:.1f}s opt={time.time()-t1:.1f}s) | bc={bc_loss_sum.item()/denom:.3f} "
            f"fw={fw_loss_sum.item()/denom:.3f} tile={tile_loss_sum.item()/denom:.3f} op={op_loss_sum.item()/denom:.3f} | "
            f"acc={acc_sum.item()/denom*100:5.1f}% dep_rec={dep_r:5.1f}%",
            flush=True,
        )

    bc_path = os.path.join(out_dir, "bc_pretrained.pt")
    _atomic_torch_save(policy.state_dict(), bc_path)
    atomic_sync_to_gdrive(out_dir, gdrive_dir, ["bc_pretrained.pt", "run_v12.log"])
    print(f"=== STAGE 1A COMPLETE | GPU SIL pre-seeded: {sil_buf.stats()} ===", flush=True)


# ---------------------------------------------------------------------------
# Optional Clean-Teacher -> Coarse-Student Vision-Coarse KL Distillation
# ---------------------------------------------------------------------------
def _synthesize_coarse_paired_obs(obs_clean: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Synthesize a V12 Vision-Coarse paired view matching `obs_encoder_v12.mjs` without altering state."""
    out = dict(obs_clean)
    g = obs_clean["grid"].clone()
    # Add +-4% HP jitter on ally HP channel (ch12) & zero active-skill (ch13) + elite/boss (ch22) channels
    ally_present = g[..., 7, :, :] > 0.5
    hp_noise = (torch.rand_like(g[..., 12, :, :]) * 2.0 - 1.0) * 0.04
    g[..., 12, :, :] = torch.where(ally_present, (g[..., 12, :, :] + hp_noise).clamp(0.0, 1.0), g[..., 12, :, :])
    g[..., 13, :, :] = 0.0
    g[..., 22, :, :] = 0.0
    out["grid"] = g

    sq = obs_clean["squad"].clone()
    sq[..., SQ_SKILL_ACTIVE_IDX] = 0.0  # 66: inSkillFlag
    sq[..., 67] = 0.0                   # 67: ammoR
    sq[..., 69] = 0.0                   # 69: canStopActiveFlag
    out["squad"] = sq

    gl = obs_clean["global"].clone()
    gl[..., 2] = 1.0    # coarse lifeR = 1.0
    gl[..., 3:5] = 0.0  # coarse killsR = 0.0, leaksR = 0.0
    gl[..., 19] = 1.0   # explicit is_vision_coarse flag
    out["global"] = gl

    if "entities" in obs_clean and obs_clean["entities"] is not None:
        ent = obs_clean["entities"].clone()
        ent[..., [4, 5, 10, 11, 12]] = 0.0  # maxHpN, atkN, isElite, isBoss, spdN
        out["entities"] = ent
    return out


def run_vc_distillation_v12(
    policy: CommanderV12Policy,
    env: AueVecEnvV12,
    pair_bias_table: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    actor_clip_params: list[torch.nn.Parameter],
    device: torch.device,
    amp_dtype: torch.dtype,
    obs_buf_dtype: torch.dtype,
    vc_distill_updates: int,
    rollout_steps: int,
    chunk_len: int,
    mb_chunks: int,
    klein4_meta_gpu: tuple | None,
    lr: float = 2.0e-5,
) -> list[dict]:
    """Optional clean-teacher -> coarse-student KL distillation micro-phase (`--vc-distill-updates > 0`)."""
    if vc_distill_updates <= 0:
        return []
    use_amp = device.type == "cuda"
    use_k4 = (klein4_meta_gpu is not None) and HAS_KLEIN4
    N = env.num_envs
    T, C = rollout_steps, chunk_len
    n_cpe = T // C
    total_chunks = N * n_cpe

    print(
        f"\n=== STAGE 1D: VISION-COARSE KL DISTILLATION ({vc_distill_updates} updates | lr={lr:.1e}) ===",
        flush=True,
    )
    teacher = _make_amp_anchor(policy, pair_bias_table, amp_dtype, use_amp, do_compile=False)
    env.set_config(difficulty_scale=1.0, vision_coarse_prob=0.0, op_remix_prob=0.0)
    obs = env.reset(domain_rand=True)
    h_mem = policy.init_memory(N, device)
    env_sym = torch.randint(0, 4, (N,), device=device, dtype=torch.long) if use_k4 else None
    gpu_env_arange = torch.arange(N, device=device)

    prev_lrs = [pg["lr"] for pg in optimizer.param_groups]
    for pg in optimizer.param_groups:
        pg["lr"] = float(lr)

    buf_obs = {
        "grid": torch.empty((T, N, GRID_CH, H_PAD, W_PAD), device=device, dtype=obs_buf_dtype),
        "squad": torch.empty((T, N, N_SLOTS, SQUAD_DIM), device=device, dtype=obs_buf_dtype),
        "global": torch.empty((T, N, GLOBAL_DIM), device=device, dtype=obs_buf_dtype),
        "entities": torch.empty((T, N, N_ENTITIES, ENTITY_DIM), device=device, dtype=obs_buf_dtype),
        "entity_tiles": torch.empty((T, N, N_ENTITIES), device=device, dtype=torch.int16),
        "events": torch.empty((T, N, N_EVENTS, EVENT_DIM), device=device, dtype=obs_buf_dtype),
        "event_tiles": torch.empty((T, N, N_EVENTS), device=device, dtype=torch.int16),
        "squad_tiles": torch.empty((T, N, N_SLOTS), device=device, dtype=torch.int16),
        "range_grid": torch.empty((T, N, N_SLOTS, RANGE_CH, RANGE_H, RANGE_W), device=device, dtype=torch.uint8),
        "mask_type": torch.empty((T, N, 4), device=device, dtype=obs_buf_dtype),
        "mask_slot": torch.empty((T, N, 4, N_SLOTS), device=device, dtype=obs_buf_dtype),
        "mask_tile": torch.empty((T, N, N_SLOTS, TILES_PAD), device=device, dtype=obs_buf_dtype),
        "dir_bias": torch.empty((T, N, TILES_PAD, 4, DIR_GEOM_DIMS), device=device, dtype=torch.uint8),
        "priv_obs": torch.empty((T, N, PRIV_DIM), device=device, dtype=obs_buf_dtype),
        "stage_idx": torch.empty((T, N), device=device, dtype=torch.int32),
    }
    buf_h = torch.empty((T, N, policy.n_latents, policy.d_model), device=device, dtype=obs_buf_dtype if use_amp else torch.float32)
    buf_act = torch.empty((T, N, 4), device=device, dtype=torch.long)
    buf_done_np = np.empty((T, N), dtype=np.float32)

    logs = []
    try:
        for du in range(1, vc_distill_updates + 1):
            t0 = time.time()
            policy.eval()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                for t in range(T):
                    buf_h[t].copy_(h_mem)
                    obs_t = obs_to_torch(obs, device, float_dtype=obs_buf_dtype)
                    raw_si = obs_t["stage_idx"]
                    if use_k4:
                        obs_t = apply_klein4_obs_torch(obs_t, env_sym, klein4_meta_gpu[0], klein4_meta_gpu[1], klein4_meta_gpu[2])
                    act, _, _, h_next = teacher.act_step(obs_t, h_mem=h_mem, deterministic=False)
                    act_env = apply_klein4_act_torch(act, env_sym, klein4_meta_gpu[1], klein4_meta_gpu[2], stage_idx=raw_si) if use_k4 else act
                    for k, v in obs_t.items():
                        if k == "dir_bias":
                            buf_obs[k][t].copy_(v[gpu_env_arange, act[:, 1].clamp(0, N_SLOTS - 1)])
                        else:
                            buf_obs[k][t].copy_(v)
                    buf_act[t].copy_(act)
                    obs, _, dones, _ = env.step(act_env.cpu().numpy(), auto_reset=True, domain_rand=True)
                    buf_done_np[t] = dones.astype(np.float32)
                    done_g = torch.from_numpy(buf_done_np[t]).to(device=device, dtype=torch.float32, non_blocking=True)
                    h_mem = h_next * (1.0 - done_g).view(N, 1, 1)
                    if use_k4:
                        d_idx = torch.nonzero(done_g > 0.5, as_tuple=False).squeeze(-1)
                        if d_idx.numel() > 0:
                            env_sym.index_copy_(0, d_idx, torch.randint(0, 4, (d_idx.numel(),), device=device, dtype=torch.long))

            done_all = torch.from_numpy(buf_done_np).to(device=device, non_blocking=True)
            def _tc(x: torch.Tensor) -> torch.Tensor:
                sh = x.shape
                return x.reshape(n_cpe, C, N, *sh[2:]).transpose(0, 1).reshape(C, total_chunks, *sh[2:]).contiguous()

            c_obs = {k: _tc(v) for k, v in buf_obs.items()}
            c_act = _tc(buf_act)
            c_done = _tc(done_all)
            c_h0 = buf_h[0::C].reshape(total_chunks, policy.n_latents, policy.d_model).float().contiguous()

            policy.train()
            kl_sum = 0.0
            n_b = 0
            perm = torch.randperm(total_chunks, device=device)
            for st in range(0, total_chunks, mb_chunks):
                mb = perm[st : st + mb_chunks]
                mo_clean = {k: v.index_select(1, mb) for k, v in c_obs.items()}
                mo_coarse = _synthesize_coarse_paired_obs(mo_clean)
                ma = c_act.index_select(1, mb)
                md = c_done.index_select(1, mb)
                mh = c_h0.index_select(0, mb)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    t_a5, t_sl, t_td, _ = teacher.anchor_logits_chunk(mo_clean, ma, md, mh)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    s_out = policy.eval_chunk(mo_coarse, ma, md, mh)
                    a5_t = ma[:, :, 0]
                    is_a = (a5_t > 0).float()
                    is_d = (a5_t == 1).float()
                    kl_a5 = _safe_kl(s_out["a5_logits"], t_a5).mean()
                    kl_sl = (_safe_kl(s_out["sl_logits"], t_sl) * is_a).sum() / is_a.sum().clamp(min=1.0)
                    kl_td = (_safe_kl(s_out["td_logits"], t_td) * is_d).sum() / is_d.sum().clamp(min=1.0)
                    loss = 0.5 * kl_a5 + 0.8 * kl_sl + 1.0 * kl_td
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(actor_clip_params, 0.5)
                scaler.step(optimizer)
                scaler.update()
                kl_sum += float(loss.detach().item())
                n_b += 1

            rec = {"vc_distill_upd": du, "kl_loss": round(kl_sum / max(1, n_b), 4), "elapsed_s": round(time.time() - t0, 1)}
            logs.append(rec)
            print(f"  [VC-DISTILL {du:2d}/{vc_distill_updates}] kl={rec['kl_loss']:.4f} ({rec['elapsed_s']:.1f}s)", flush=True)
    finally:
        for pg, lr_old in zip(optimizer.param_groups, prev_lrs):
            pg["lr"] = lr_old
        del teacher
    return logs


# ---------------------------------------------------------------------------
# Stage 2: Fair-Ladder-Matched DraftSkill V12 BC + Per-Slot GRPO + Unseen Budget-24 Probe
# ---------------------------------------------------------------------------
def run_draft_bc_warmstart_v12(
    policy: CommanderV12Policy,
    draft_env: AueVecEnvV12,
    verified_copilots: str | None,
    train_stages: list[str],
    stage_to_global: dict[str, int],
    ctx_cache: dict[tuple[str, bool], dict],
    draft_opt: torch.optim.Optimizer,
    draft_scaler: torch.amp.GradScaler,
    draft_params: list[torch.nn.Parameter],
    device: torch.device,
    amp_dtype: torch.dtype,
    epochs: int = 15,
    batch_size: int = 16,
    bc_lr: float = 5e-4,
    klein4_meta: tuple | None = None,
) -> tuple[dict, nn.Module | None]:
    """Draft BC warmstart on verified 8-op (<=12-op) replays with `cand_range_grid` + `cand_role_cov`,
    strictly masking padded slots `L..11` in the BC loss when replay has `L=8` ops!
    """
    if not verified_copilots or not os.path.exists(verified_copilots) or epochs <= 0:
        return {"skipped": True, "n_samples": 0}, None

    manifest = json.load(open(verified_copilots))
    train_stage_set = set(train_stages)
    if not train_stages:
        return {"skipped": True, "n_samples": 0}, None

    ref_ctx = _ensure_ctx_cached(draft_env, ctx_cache, train_stages[0])
    op_ids = ref_ctx["op_ids"]
    op_id_to_idx = {oid: i for i, oid in enumerate(op_ids)}
    skill_mask_np = ref_ctx["skill_mask"]
    default_skill_np = ref_ctx["default_skill"]
    M = len(op_ids)

    samples: list[tuple[str, list[int], list[int]]] = []
    for rec in manifest.get("verified", []):
        sid = rec.get("stageId")
        if sid not in train_stage_set:
            continue
        deck_specs = rec.get("deckSpecs") or []
        if not deck_specs or len(deck_specs) > N_SLOTS or any(sp.get("id") not in op_id_to_idx for sp in deck_specs):
            continue
        ops_i: list[int] = []
        sks_i: list[int] = []
        seen_o: set[int] = set()
        for sp in deck_specs:
            oi = op_id_to_idx.get(sp.get("id"))
            if oi is None or oi in seen_o:
                continue
            if skill_mask_np[oi].sum() < 0.5:
                continue
            req_sk = int((sp.get("build") or {}).get("skill", default_skill_np[oi]))
            if not (0 <= req_sk < MAX_SKILLS and skill_mask_np[oi, req_sk] > 0.5):
                req_sk = int(default_skill_np[oi])
            seen_o.add(oi)
            ops_i.append(oi)
            sks_i.append(req_sk)
            if len(ops_i) >= N_SLOTS:
                break
        if ops_i:
            samples.append((sid, ops_i, sks_i))

    if not samples:
        return {"skipped": True, "n_samples": 0}, None

    for sid in sorted({s[0] for s in samples}):
        _ensure_ctx_cached(draft_env, ctx_cache, sid)

    use_amp = device.type == "cuda"
    obs_dt = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32
    use_k4 = (klein4_meta is not None) and HAS_KLEIN4
    rng = np.random.default_rng(42)
    valid_pool = [i for i in range(M) if skill_mask_np[i].sum() > 0.5]

    prev_lrs = [pg["lr"] for pg in draft_opt.param_groups]
    for pg in draft_opt.param_groups:
        pg["lr"] = float(bc_lr)

    avg_ops = float(np.mean([len(s[1]) for s in samples]))
    print(
        f"  [DRAFT-BC V12 WARMSTART] {epochs} epochs (lr={bc_lr:.1e}, klein4={int(use_k4)}) on "
        f"{len(samples)} verified copilot squads (avg {avg_ops:.1f} ops -> slots >= L masked, 0.85/0.15 skill smoothing)...",
        flush=True,
    )
    last_stats = {}
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(samples))
        op_loss_sum = 0.0
        sk_loss_sum = 0.0
        op_hits = 0
        sk_hits = 0
        tot_slots = 0
        n_batches = 0

        policy.eval()
        policy.draft_head.train()
        for b0 in range(0, len(samples), batch_size):
            b_idx = order[b0 : b0 + batch_size]
            B_cur = len(b_idx)
            b_sids = [samples[int(k)][0] for k in b_idx]

            t_ops = np.zeros((B_cur, N_SLOTS), dtype=np.int64)
            t_sks = np.zeros((B_cur, N_SLOTS), dtype=np.int64)
            slot_m = np.zeros((B_cur, N_SLOTS), dtype=np.float32)
            for bi, k in enumerate(b_idx):
                _, ops_l, sks_l = samples[int(k)]
                L = len(ops_l)
                perm_s = rng.permutation(L)
                used_set = set(ops_l)
                for ti, pi in enumerate(perm_s):
                    t_ops[bi, ti] = ops_l[int(pi)]
                    t_sks[bi, ti] = sks_l[int(pi)]
                    slot_m[bi, ti] = 1.0
                pad_ti = L
                for cand_o in valid_pool:
                    if pad_ti >= N_SLOTS:
                        break
                    if cand_o not in used_set:
                        used_set.add(cand_o)
                        t_ops[bi, pad_ti] = cand_o
                        t_sks[bi, pad_ti] = int(default_skill_np[cand_o])
                        # slot_m[bi, pad_ti] remains 0.0 -> strictly masked out of BC loss!
                        pad_ti += 1

            b_ctxs = [_ensure_ctx_cached(draft_env, ctx_cache, s) for s in b_sids]
            grid0_b = torch.stack([torch.from_numpy(c["grid"]) for c in b_ctxs], dim=0).to(device=device, dtype=obs_dt)
            prev_b = torch.stack([torch.from_numpy(c["stage_preview"]) for c in b_ctxs], dim=0).to(device=device, dtype=obs_dt)
            op_st_b = torch.stack([torch.from_numpy(c["op_static"]) for c in b_ctxs], dim=0).to(device=device, dtype=obs_dt)
            cand_f_b = torch.cat([op_st_b, torch.zeros((B_cur, M, DRAFT_PERF_DIM), device=device, dtype=obs_dt)], dim=-1)
            cand_v_b = torch.ones((B_cur, M), device=device, dtype=obs_dt)
            sk_f_b = torch.stack([torch.from_numpy(c["skill_feats"]) for c in b_ctxs], dim=0).to(device=device, dtype=obs_dt)
            sk_m_b = torch.stack([torch.from_numpy(c["skill_mask"]) for c in b_ctxs], dim=0).to(device=device, dtype=obs_dt)
            rg_b = torch.stack([torch.from_numpy(c["range_grids"]) for c in b_ctxs], dim=0).to(device=device, dtype=torch.uint8)
            rc_b = torch.stack([torch.from_numpy(c["role_cov_by_skill"]) for c in b_ctxs], dim=0).to(device=device, dtype=torch.float32)
            base_si_b = torch.tensor([stage_to_global[s] for s in b_sids], device=device, dtype=torch.int32)
            if use_k4:
                sym_b = torch.from_numpy(rng.integers(0, 4, size=(B_cur,))).to(device=device, dtype=torch.long)
                grid0_b = apply_klein4_grid_torch(grid0_b, sym_b, klein4_meta[1], klein4_meta[2], base_stage_idx=base_si_b)
                rg_b = apply_klein4_range_grid_torch(rg_b, sym_b, batch_shape=(B_cur,))
                si_b = encode_sym_stage_idx(base_si_b, sym_b)
            else:
                si_b = base_si_b

            t_ops_t = torch.from_numpy(t_ops).to(device=device)
            t_sks_t = torch.from_numpy(t_sks).to(device=device)
            slot_m_t = torch.from_numpy(slot_m).to(device=device)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                h_grid0, grid_valid, _ = policy.encode_grid_only(grid0_b, stage_idx=si_b)

            draft_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                hc, hs, ctx_t = policy.draft_head.encode_context_with_skills(
                    h_grid0.detach(), grid_valid.detach(), prev_b, cand_f_b, cand_v_b, sk_f_b, sk_m_b,
                    cand_range_grid=rg_b,
                )
                d_out = policy.draft_head.draft_squad(
                    hc, hs, ctx_t, cand_v_b, sk_m_b,
                    n_slots=N_SLOTS, deterministic=False, target_ops=t_ops_t, target_skills=t_sks_t,
                    cand_role_cov=rc_b,
                )
                denom = slot_m_t.sum().clamp(min=1.0)
                op_ce = (-d_out["op_log_probs"].float() * slot_m_t).sum() / denom

                sk_logits = d_out["skill_logits"].float()
                lsm_sk = F.log_softmax(sk_logits, dim=-1)
                op_idx_s = t_ops_t.unsqueeze(-1).expand(B_cur, N_SLOTS, MAX_SKILLS)
                slot_sk_m = sk_m_b.float().gather(1, op_idx_s)
                oh_sk = F.one_hot(t_sks_t, num_classes=MAX_SKILLS).float()
                n_valid_sk = slot_sk_m.sum(dim=-1, keepdim=True)
                other_m = (slot_sk_m - oh_sk).clamp(min=0.0)
                smooth_tgt = torch.where(
                    n_valid_sk > 1.5,
                    0.85 * oh_sk + 0.15 * other_m / (n_valid_sk - 1.0).clamp(min=1.0),
                    oh_sk,
                )
                sk_ce_per = -(smooth_tgt * lsm_sk).sum(dim=-1)
                sk_ce = (sk_ce_per * slot_m_t).sum() / denom
                loss = op_ce + sk_ce

            draft_scaler.scale(loss).backward()
            draft_scaler.unscale_(draft_opt)
            nn.utils.clip_grad_norm_(draft_params, 0.5)
            draft_scaler.step(draft_opt)
            draft_scaler.update()

            with torch.no_grad():
                op_loss_sum += float(op_ce.item())
                sk_loss_sum += float(sk_ce.item())
                op_hits += int(((d_out["op_logits"].argmax(dim=-1) == t_ops_t).float() * slot_m_t).sum().item())
                sk_hits += int(((sk_logits.argmax(dim=-1) == t_sks_t).float() * slot_m_t).sum().item())
                tot_slots += int(slot_m_t.sum().item())
                n_batches += 1

        last_stats = {
            "epoch": ep,
            "n_samples": len(samples),
            "op_loss": round(op_loss_sum / max(1, n_batches), 4),
            "sk_loss": round(sk_loss_sum / max(1, n_batches), 4),
            "op_acc": round(op_hits / max(1, tot_slots), 4),
            "sk_acc": round(sk_hits / max(1, tot_slots), 4),
        }
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  [DRAFT-BC V12 ep {ep:2d}/{epochs}] n={len(samples)} op_ce={last_stats['op_loss']:.3f} "
                f"sk_ce={last_stats['sk_loss']:.3f} | op_acc={last_stats['op_acc']*100:4.1f}% "
                f"sk_acc={last_stats['sk_acc']*100:4.1f}%",
                flush=True,
            )

    for pg, lr_old in zip(draft_opt.param_groups, prev_lrs):
        pg["lr"] = lr_old

    draft_bc_anchor = copy.deepcopy(policy.draft_head).eval()
    for p_anc in draft_bc_anchor.parameters():
        p_anc.requires_grad_(False)
    return last_stats, draft_bc_anchor


@torch.no_grad()
def _eval_draft_fair_probe_v12(
    policy: CommanderV12Policy,
    probe_env: AueVecEnvV12,
    probe_stages: list[str],
    stage_to_global_sym0: dict[str, int],
    ctx_cache: dict[tuple[str, bool], dict],
    rarity_map: dict[str, int],
    device: torch.device,
    amp_dtype: torch.dtype,
    max_combat_steps: int = 310,
    env_stage_idx_is_sym0: bool = True,
    box_seed_offset: int = 4001,
) -> dict:
    """Fair-Ladder-matched Stage 2 probe with Rarity-Budget 24 boxes (no-T0, E2-30)."""
    if not probe_stages:
        return {"n": 0, "win": 0.0, "3s": 0.0, "ret": 0.0}
    policy.eval()
    use_amp = device.type == "cuda"
    obs_dt = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32
    B = probe_env.num_envs

    prev_e2_30 = bool(getattr(probe_env, "eval_e2_30", False))
    probe_env.set_config(eval_e2_30=True, op_remix_prob=0.0, vision_coarse_prob=0.0, remix_prob=0.0)
    wins, ts_list, rets = [], [], []
    try:
        ref_ctx = _ensure_ctx_cached(probe_env, ctx_cache, probe_stages[0], use_e2_30=True)
        op_ids_ref = ref_ctx["op_ids"]
        sk_mask_ref = ref_ctx["skill_mask"]
        rarities = infer_rarities_from_ops(op_ids_ref, sk_mask_ref, rarity_map)

        for start in range(0, len(probe_stages), B):
            batch = probe_stages[start : start + B]
            n_real = len(batch)
            b_ctxs = [_ensure_ctx_cached(probe_env, ctx_cache, sid, use_e2_30=True) for sid in batch]
            M = len(b_ctxs[0]["op_ids"])
            grid0_b = torch.stack([torch.from_numpy(c["grid"]) for c in b_ctxs], dim=0).to(device=device, dtype=obs_dt)
            prev_b = torch.stack([torch.from_numpy(c["stage_preview"]) for c in b_ctxs], dim=0).to(device=device, dtype=obs_dt)
            op_st_b = torch.stack([torch.from_numpy(c["op_static"]) for c in b_ctxs], dim=0).to(device=device, dtype=obs_dt)
            cand_f_b = torch.cat([op_st_b, torch.zeros((n_real, M, DRAFT_PERF_DIM), device=device, dtype=obs_dt)], dim=-1)
            cv_list = []
            for sid in batch:
                rng_p = np.random.default_rng(stage_eval_seed(sid) + int(box_seed_offset))
                cm = sample_rarity_budget_box_mask(rng_p, op_ids_ref, rarities, sk_mask_ref, box_size=24, max_6star=2, n_5star=4)
                cv_list.append(torch.from_numpy(cm))
            cand_v_b = torch.stack(cv_list, dim=0).to(device=device, dtype=obs_dt)
            sk_f_b = torch.stack([torch.from_numpy(c["skill_feats"]) for c in b_ctxs], dim=0).to(device=device, dtype=obs_dt)
            sk_m_b = torch.stack([torch.from_numpy(c["skill_mask"]) for c in b_ctxs], dim=0).to(device=device, dtype=obs_dt)
            rg_b = torch.stack([torch.from_numpy(c["range_grids"]) for c in b_ctxs], dim=0).to(device=device, dtype=torch.uint8)
            rc_b = torch.stack([torch.from_numpy(c["role_cov_by_skill"]) for c in b_ctxs], dim=0).to(device=device, dtype=torch.float32)
            si_b = torch.tensor([stage_to_global_sym0[s] for s in batch], device=device, dtype=torch.int32)
            n_pick = min(N_SLOTS, max(1, int(cand_v_b.sum(dim=-1).min().item())))

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                h_g, gv, _ = policy.encode_grid_only(grid0_b, stage_idx=si_b)
                hc, hs, ct = policy.draft_head.encode_context_with_skills(
                    h_g, gv, prev_b, cand_f_b, cand_v_b, sk_f_b, sk_m_b, cand_range_grid=rg_b
                )
                d_out = policy.draft_head.draft_squad(
                    hc, hs, ct, cand_v_b, sk_m_b, n_slots=n_pick, deterministic=True, cand_role_cov=rc_b
                )
            op_np = d_out["op_idx"].cpu().numpy()
            sk_np = d_out["skill_idx"].cpu().numpy()
            specs = []
            for i, sid in enumerate(batch):
                op_ids = b_ctxs[i]["op_ids"]
                specs.append({
                    "stage_id": sid,
                    "squad_ids": [op_ids[int(oi)] for oi in op_np[i]],
                    "squad_skills": [int(si) for si in sk_np[i]],
                    "strict_skills": True,
                    "domain_rand": False,
                    "seed": stage_eval_seed(sid),
                })
            while len(specs) < B:
                specs.append(specs[0])

            obs = probe_env.reset(domain_rand=False, specs=specs)
            h_mem = policy.init_memory(B, device)
            ep_r = np.zeros(n_real, dtype=np.float32)
            done_f = np.zeros(B, dtype=bool)
            done_f[n_real:] = True
            w_b = np.zeros(n_real, dtype=np.float32)
            t_b = np.zeros(n_real, dtype=np.float32)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                for _ in range(max_combat_steps):
                    if done_f[:n_real].all():
                        break
                    obs_t = obs_to_torch(obs, device, float_dtype=obs_dt)
                    if not env_stage_idx_is_sym0 and HAS_KLEIN4:
                        obs_t["stage_idx"] = encode_sym_stage_idx(obs_t["stage_idx"], 0)
                    act, _, _, h_next = policy.act_step(obs_t, h_mem=h_mem, deterministic=True)
                    act_np = act.cpu().numpy()
                    if done_f.any():
                        act_np[done_f] = 0
                    obs, rew, dones, infos = probe_env.step(act_np, auto_reset=False, domain_rand=False)
                    h_mem = h_next
                    for i in range(n_real):
                        if not done_f[i]:
                            ep_r[i] += float(rew[i])
                            if dones[i]:
                                done_f[i] = True
                                w_b[i] = float(infos["win"][i])
                                t_b[i] = float(infos["three_star"][i])
            wins.extend(w_b.tolist())
            ts_list.extend(t_b.tolist())
            rets.extend(ep_r.tolist())
    finally:
        probe_env.set_config(eval_e2_30=prev_e2_30)
    return {
        "n": len(wins),
        "win": round(float(np.mean(wins)), 3),
        "3s": round(float(np.mean(ts_list)), 3),
        "ret": round(float(np.mean(rets)), 2),
    }


def _build_draft_perf_from_report(rep: dict, op_id_to_idx: dict[str, int], M: int) -> np.ndarray:
    mat = np.zeros((M, DRAFT_PERF_DIM), dtype=np.float32)
    sq_ids = rep.get("squad_ids") or []
    op_mat = rep.get("op_perf_mat")
    if op_mat is None:
        return mat
    op_mat_np = np.asarray(op_mat, dtype=np.float32).reshape(-1, DRAFT_PERF_DIM)
    for si, oid in enumerate(sq_ids):
        if si >= op_mat_np.shape[0]:
            break
        oi = op_id_to_idx.get(oid)
        if oi is not None and 0 <= oi < M:
            mat[oi] = op_mat_np[si]
    return mat


def run_stage2_draft_grpo_v12(
    policy: CommanderV12Policy,
    draft_env: AueVecEnvV12,
    train_stages: list[str],
    stage_to_global: dict[str, int],
    stage_to_global_sym0: dict[str, int],
    rarity_map: dict[str, int],
    device: torch.device,
    amp_dtype: torch.dtype,
    draft_rl_updates: int = 20,
    group_k: int = 4,
    draft_lr: float = 1.5e-4,
    op_ent_coef: float = 0.015,
    sk_ent_coef: float = 0.02,
    kl_draft_bc: float = 0.18,
    draft_bc_epochs: int = 15,
    stage2_e2_30: bool = True,
    stage2_remix_prob: float = 0.35,
    remix_stage_ids: list[str] | None = None,
    pbrs_scale: float = 0.80,
    max_combat_steps: int = 310,
    verified_copilots: str | None = None,
    val_env: AueVecEnvV12 | None = None,
    val_stages: list[str] | None = None,
    probe_env: AueVecEnvV12 | None = None,
    probe_unseen_stages: list[str] | None = None,
    klein4_meta: tuple | None = None,
    restore_env_cfg: dict | None = None,
    out_dir: str = "./v12_out",
    gdrive_dir: str = "",
) -> list[dict]:
    """V12 Fair-Ladder-Matched Stage 2 DraftSkill BC + Per-Slot GRPO + Clean Validation Selection."""
    if draft_rl_updates <= 0:
        return []

    use_k4 = (klein4_meta is not None) and HAS_KLEIN4
    remix_pool = list(remix_stage_ids or [])
    eff_s2_remix = float(stage2_remix_prob) if remix_pool else 0.0
    print(
        f"\n=== STAGE 2: DRAFTSKILL V12 BC({draft_bc_epochs}ep) + FAIR-LADDER PER-SLOT GRPO "
        f"({draft_rl_updates} updates | B={draft_env.num_envs}, K={group_k}, e2_30={int(stage2_e2_30)}, "
        f"kl_bc={kl_draft_bc}, op_ent={op_ent_coef}, sk_ent={sk_ent_coef}, s2_remix={eff_s2_remix:.2f}, klein4={int(use_k4)}) ===",
        flush=True,
    )
    use_amp = device.type == "cuda"
    obs_dt = amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32
    rng = np.random.default_rng(777)

    draft_env.set_config(
        difficulty_scale=1.0,
        enable_try2=False,
        vision_coarse_prob=0.0,
        remix_prob=eff_s2_remix,
        op_remix_prob=0.0,
        level_tier_dr_prob=0.0,
        pbrs_scale=pbrs_scale,
        eval_e2_30=stage2_e2_30,
    )

    prev_req = {n: p.requires_grad for n, p in policy.named_parameters()}
    for n, p in policy.named_parameters():
        p.requires_grad_(n.startswith("draft_head."))

    draft_params = [p for p in policy.draft_head.parameters() if p.requires_grad]
    draft_opt = torch.optim.AdamW(draft_params, lr=draft_lr, eps=1e-5, weight_decay=1e-4, fused=(device.type == "cuda"))
    draft_scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    B = draft_env.num_envs
    n_groups = max(1, B // group_k)
    n_real = n_groups * group_k
    ctx_cache: dict[tuple[str, bool], dict] = {}
    val_ctx_cache: dict[tuple[str, bool], dict] = {}
    unseen_ctx_cache: dict[tuple[str, bool], dict] = {}
    logs = []

    bc_warm_stats, draft_bc_anchor = run_draft_bc_warmstart_v12(
        policy=policy,
        draft_env=draft_env,
        verified_copilots=verified_copilots,
        train_stages=train_stages,
        stage_to_global=stage_to_global,
        ctx_cache=ctx_cache,
        draft_opt=draft_opt,
        draft_scaler=draft_scaler,
        draft_params=draft_params,
        device=device,
        amp_dtype=amp_dtype,
        epochs=draft_bc_epochs,
        batch_size=16,
        bc_lr=5e-4,
        klein4_meta=klein4_meta,
    )
    if not bc_warm_stats.get("skipped"):
        logs.append({"phase": "draft_bc_warmstart", **bc_warm_stats})

    ref_ctx0 = _ensure_ctx_cached(draft_env, ctx_cache, train_stages[0])
    train_op_ids = ref_ctx0["op_ids"]
    train_sk_mask = ref_ctx0["skill_mask"]
    train_rarities = infer_rarities_from_ops(train_op_ids, train_sk_mask, rarity_map)

    # Clean validation split (SEEN_PROBE_16 or train_stages validation split) with independent box seed (+99991)
    # drives best_draft_head_sd selection; ALL_UNSEEN_16 is strictly report-only (never used for selection!).
    use_val_env = val_env if (val_env is not None and val_stages) else draft_env
    use_val_stages = list(val_stages) if (val_env is not None and val_stages) else list(train_stages[:8])
    val_is_sym0 = (use_val_env is val_env)
    has_unseen_report = bool(probe_env is not None and probe_unseen_stages)

    def _probe_score(pr: dict) -> float:
        return float(pr["3s"]) + 0.5 * float(pr["win"]) + 0.02 * float(pr["ret"])

    val_probe0 = _eval_draft_fair_probe_v12(
        policy, use_val_env, use_val_stages, stage_to_global_sym0, val_ctx_cache, rarity_map,
        device, amp_dtype, max_combat_steps=max_combat_steps, env_stage_idx_is_sym0=val_is_sym0,
        box_seed_offset=99991,
    )
    unseen_rep0 = (
        _eval_draft_fair_probe_v12(
            policy, probe_env, list(probe_unseen_stages), stage_to_global_sym0, unseen_ctx_cache, rarity_map,
            device, amp_dtype, max_combat_steps=max_combat_steps, env_stage_idx_is_sym0=True,
            box_seed_offset=4001,
        )
        if has_unseen_report
        else None
    )
    best_probe_score = _probe_score(val_probe0)
    best_probe_upd = 0
    best_draft_head_sd = copy.deepcopy(policy.draft_head.state_dict())
    unseen_s0 = (
        f" | [REPORT-ONLY unseen_budget24 n={unseen_rep0['n']} win={unseen_rep0['win']*100:4.1f}% "
        f"3*={unseen_rep0['3s']*100:4.1f}% ret={unseen_rep0['ret']:+.2f}]"
        if unseen_rep0 is not None
        else ""
    )
    print(
        f"  [DRAFT-FAIR-PROBE upd  0] val_seen_budget24 n={val_probe0['n']} win={val_probe0['win']*100:4.1f}% "
        f"3*={val_probe0['3s']*100:4.1f}% ret={val_probe0['ret']:+.2f} (score={best_probe_score:+.3f}){unseen_s0}",
        flush=True,
    )
    probe0_log = {"phase": "draft_fair_probe", "draft_upd": 0, **val_probe0, "is_best": True}
    if unseen_rep0 is not None:
        probe0_log["unseen_report"] = unseen_rep0
    logs.append(probe0_log)

    def _rollout_drafted_combat(specs_in: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_act = sum(1 for sp in specs_in if sp is not None)
        obs = draft_env.reset_slots(specs_in, domain_rand=False)
        h_mem = policy.init_memory(B, device)
        ep_rets_l = np.zeros(n_act, dtype=np.float32)
        ep_3s_l = np.zeros(n_act, dtype=np.float32)
        ep_win_l = np.zeros(n_act, dtype=np.float32)
        done_f = np.zeros(B, dtype=bool)
        done_f[n_act:] = True
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            for _ in range(max_combat_steps):
                if done_f[:n_act].all():
                    break
                obs_t = obs_to_torch(obs, device, float_dtype=obs_dt)
                if use_k4:
                    obs_t["stage_idx"] = encode_sym_stage_idx(obs_t["stage_idx"], 0)
                act, _, _, h_next = policy.act_step(obs_t, h_mem=h_mem, deterministic=True)
                act_np = act.cpu().numpy()
                if done_f.any():
                    act_np[done_f] = 0
                obs, rew, dones, infos = draft_env.step(act_np, auto_reset=False, domain_rand=False)
                h_mem = h_next
                for i in range(n_act):
                    if not done_f[i]:
                        ep_rets_l[i] += float(rew[i])
                        if dones[i]:
                            done_f[i] = True
                            ep_win_l[i] = float(infos["win"][i])
                            ep_3s_l[i] = float(infos["three_star"][i])
        return ep_rets_l, ep_win_l, ep_3s_l

    def _run_grpo_epochs(
        h_grid_u: torch.Tensor,
        gv_u: torch.Tensor,
        prev_u: torch.Tensor,
        cand_f_u: torch.Tensor,
        cand_v_u: torch.Tensor,
        sk_f_u: torch.Tensor,
        sk_m_u: torch.Tensor,
        rg_u: torch.Tensor,
        rc_u: torch.Tensor,
        op_idx: torch.Tensor,
        skill_idx: torch.Tensor,
        old_lp_op: torch.Tensor,
        old_lp_sk: torch.Tensor,
        rew_t: torch.Tensor,
        h_ev_u: torch.Tensor | None = None,
        safe_ev_u: torch.Tensor | None = None,
        has_ev_u: torch.Tensor | None = None,
    ) -> dict[str, float]:
        # Run encode_context_with_skills ONLY on the unique group contexts (4x less Conv2d VRAM & compute, exact same grads!)
        cand_v_rep = cand_v_u.repeat_interleave(group_k, dim=0)
        sk_m_rep = sk_m_u.repeat_interleave(group_k, dim=0)
        rc_rep = rc_u.repeat_interleave(group_k, dim=0)

        ref_op_l = ref_sk_l = None
        if draft_bc_anchor is not None and kl_draft_bc > 0.0:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                hc_ru, hs_ru, ctx_ru = draft_bc_anchor.encode_context_with_skills(
                    h_grid_u, gv_u, prev_u, cand_f_u, cand_v_u, sk_f_u, sk_m_u,
                    cand_range_grid=rg_u,
                    h_ev=h_ev_u, safe_ev_valid=safe_ev_u, has_ev=has_ev_u,
                )
                _, _, _, _, ref_op_l, ref_sk_l = draft_bc_anchor.eval_draft_logp_entropy(
                    hc_ru.repeat_interleave(group_k, dim=0),
                    hs_ru.repeat_interleave(group_k, dim=0),
                    ctx_ru.repeat_interleave(group_k, dim=0),
                    cand_v_rep, sk_m_rep, op_idx, skill_idx,
                    return_logits=True, cand_role_cov=rc_rep,
                )
                ref_op_l = ref_op_l.detach()
                ref_sk_l = ref_sk_l.detach()

        policy.draft_head.train()
        last_m = {}
        for _ in range(2):
            draft_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                hc_u, hs_u, ctx_u = policy.draft_head.encode_context_with_skills(
                    h_grid_u, gv_u, prev_u, cand_f_u, cand_v_u, sk_f_u, sk_m_u,
                    cand_range_grid=rg_u,
                    h_ev=h_ev_u, safe_ev_valid=safe_ev_u, has_ev=has_ev_u,
                )
                lp_op, lp_sk, ent_op, ent_sk, op_l, sk_l = policy.draft_head.eval_draft_logp_entropy(
                    hc_u.repeat_interleave(group_k, dim=0),
                    hs_u.repeat_interleave(group_k, dim=0),
                    ctx_u.repeat_interleave(group_k, dim=0),
                    cand_v_rep, sk_m_rep, op_idx, skill_idx,
                    return_logits=True, cand_role_cov=rc_rep,
                )
                loss, last_m = grpo_draft_loss(
                    lp_op, lp_sk, ent_op, ent_sk, old_lp_op, old_lp_sk, rew_t,
                    group_size=group_k, clip_coef=0.2,
                    op_ent_coef=op_ent_coef, sk_ent_coef=sk_ent_coef, use_rloo=True,
                    kl_draft_bc=kl_draft_bc if draft_bc_anchor is not None else 0.0,
                    op_logits=op_l, sk_logits=sk_l, ref_op_logits=ref_op_l, ref_sk_logits=ref_sk_l,
                )
            draft_scaler.scale(loss).backward()
            draft_scaler.unscale_(draft_opt)
            nn.utils.clip_grad_norm_(draft_params, 0.5)
            draft_scaler.step(draft_opt)
            draft_scaler.update()
        return last_m

    try:
        for du in range(1, draft_rl_updates + 1):
            t0 = time.time()
            chosen_sids = []
            for _ in range(n_groups):
                if remix_pool and rng.random() < eff_s2_remix:
                    chosen_sids.append(remix_pool[int(rng.integers(len(remix_pool)))])
                else:
                    chosen_sids.append(train_stages[int(rng.integers(len(train_stages)))])
            chosen_ctxs = [_ensure_ctx_cached(draft_env, ctx_cache, sid) for sid in chosen_sids]

            M = len(chosen_ctxs[0]["op_ids"])
            grid0_b = torch.stack([torch.from_numpy(c["grid"]) for c in chosen_ctxs], dim=0).to(device=device, dtype=obs_dt)
            prev_b = torch.stack([torch.from_numpy(c["stage_preview"]) for c in chosen_ctxs], dim=0).to(device=device, dtype=obs_dt)
            op_st_b = torch.stack([torch.from_numpy(c["op_static"]) for c in chosen_ctxs], dim=0).to(device=device, dtype=obs_dt)
            cand_f_b = torch.cat([op_st_b, torch.zeros((n_groups, M, DRAFT_PERF_DIM), device=device, dtype=obs_dt)], dim=-1)

            # Fair-Ladder Roster Curriculum per group (30% Budget24 / 25% Pure34 / 25% Unrest24-48 / 20% Full)
            cand_v_list = []
            box_tags = []
            for c in chosen_ctxs:
                cm_np, btag = sample_fair_ladder_curriculum_mask(
                    rng, c["op_ids"], train_rarities, c["skill_mask"]
                )
                cand_v_list.append(torch.from_numpy(cm_np))
                box_tags.append(btag)
            cand_v_b = torch.stack(cand_v_list, dim=0).to(device=device, dtype=obs_dt)

            sk_f_b = torch.stack([torch.from_numpy(c["skill_feats"]) for c in chosen_ctxs], dim=0).to(device=device, dtype=obs_dt)
            sk_m_b = torch.stack([torch.from_numpy(c["skill_mask"]) for c in chosen_ctxs], dim=0).to(device=device, dtype=obs_dt)
            rg_b = torch.stack([torch.from_numpy(c["range_grids"]) for c in chosen_ctxs], dim=0).to(device=device, dtype=torch.uint8)
            rc_b = torch.stack([torch.from_numpy(c["role_cov_by_skill"]) for c in chosen_ctxs], dim=0).to(device=device, dtype=torch.float32)
            base_si_b = torch.tensor([stage_to_global[s] for s in chosen_sids], device=device, dtype=torch.int32)
            if use_k4:
                sym_g = torch.from_numpy(rng.integers(0, 4, size=(n_groups,))).to(device=device, dtype=torch.long)
                grid0_b = apply_klein4_grid_torch(grid0_b, sym_g, klein4_meta[1], klein4_meta[2], base_stage_idx=base_si_b)
                rg_b = apply_klein4_range_grid_torch(rg_b, sym_g, batch_shape=(n_groups,))
                si_b = encode_sym_stage_idx(base_si_b, sym_g)
            else:
                si_b = base_si_b

            n_pick = min(N_SLOTS, max(1, int(cand_v_b.sum(dim=-1).min().item())))

            policy.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                # Encode ONLY the n_groups unique contexts first, then repeat_interleave(group_k) right before draft_squad!
                h_grid0_u, grid_valid_u, _ = policy.encode_grid_only(grid0_b, stage_idx=si_b)
                h_cand0_u, h_skills0_u, ctx0_u = policy.draft_head.encode_context_with_skills(
                    h_grid0_u, grid_valid_u, prev_b, cand_f_b, cand_v_b, sk_f_b, sk_m_b,
                    cand_range_grid=rg_b,
                )
                draft_out = policy.draft_head.draft_squad(
                    h_cand0_u.repeat_interleave(group_k, dim=0),
                    h_skills0_u.repeat_interleave(group_k, dim=0),
                    ctx0_u.repeat_interleave(group_k, dim=0),
                    cand_v_b.repeat_interleave(group_k, dim=0),
                    sk_m_b.repeat_interleave(group_k, dim=0),
                    n_slots=n_pick, deterministic=False, temperature=1.0,
                    cand_role_cov=rc_b.repeat_interleave(group_k, dim=0),
                )
            op_idx = draft_out["op_idx"]
            skill_idx = draft_out["skill_idx"]
            old_lp_op = draft_out["op_log_probs"].detach()
            old_lp_sk = draft_out["skill_log_probs"].detach()

            specs = []
            op_idx_np = op_idx.cpu().numpy()
            sk_idx_np = skill_idx.cpu().numpy()
            for r_i in range(n_real):
                g_i = r_i // group_k
                sid = chosen_sids[g_i]
                op_ids = chosen_ctxs[g_i]["op_ids"]
                specs.append({
                    "stage_id": sid,
                    "squad_ids": [op_ids[int(oi)] for oi in op_idx_np[r_i]],
                    "squad_skills": [int(si) for si in sk_idx_np[r_i]],
                    "strict_skills": True,
                    "domain_rand": False,
                    "seed": stage_eval_seed(sid) + du * 131,
                })
            while len(specs) < B:
                specs.append(None)

            ep_rets, ep_win, ep_3s = _rollout_drafted_combat(specs)
            rew_t = torch.from_numpy(ep_rets + 2.0 * ep_win + 4.0 * ep_3s).to(device=device, dtype=torch.float32)

            last_m = _run_grpo_epochs(
                h_grid0_u.detach(), grid_valid_u.detach(), prev_b, cand_f_b, cand_v_b,
                sk_f_b, sk_m_b, rg_b, rc_b,
                op_idx, skill_idx, old_lp_op, old_lp_sk, rew_t,
            )

            t2_n_groups = 0
            t2_win_mean = 0.0
            failed_groups = [
                gi for gi in range(n_groups)
                if ep_3s[gi * group_k : (gi + 1) * group_k].mean() < 0.99
            ]
            if failed_groups:
                n_pick_t2 = max(1, (len(failed_groups) + 1) // 2)
                sel_t2_g = rng.choice(failed_groups, size=n_pick_t2, replace=False).tolist()
                src_env_indices = []
                for gi in sel_t2_g:
                    sl = slice(gi * group_k, (gi + 1) * group_k)
                    worst_local = int(np.argmin(ep_rets[sl]))
                    src_env_indices.append(gi * group_k + worst_local)

                reps_t2 = draft_env.get_last_trial_reports(src_env_indices, live=True)

                t2_n_groups = len(sel_t2_g)
                t2_n_real = t2_n_groups * group_k
                t2_sids = [chosen_sids[gi] for gi in sel_t2_g]
                t2_ctxs = [chosen_ctxs[gi] for gi in sel_t2_g]
                t2_op_id_to_idx = {oid: i for i, oid in enumerate(t2_ctxs[0]["op_ids"])}

                ev_f_list, ev_t_list, dp_list = [], [], []
                for rep in reps_t2:
                    ev_f_np = np.asarray(rep.get("ev_feats", np.zeros((N_EVENTS, EVENT_DIM))), dtype=np.float32).reshape(N_EVENTS, EVENT_DIM)
                    ev_t_np = np.asarray(rep.get("ev_tiles", np.zeros((N_EVENTS,))), dtype=np.int16).reshape(N_EVENTS)
                    ev_f_list.append(torch.from_numpy(ev_f_np))
                    ev_t_list.append(torch.from_numpy(ev_t_np))
                    dp_list.append(torch.from_numpy(_build_draft_perf_from_report(rep, t2_op_id_to_idx, M)))

                g_t2 = torch.stack([torch.from_numpy(c["grid"]) for c in t2_ctxs], dim=0).to(device=device, dtype=obs_dt)
                p_t2 = torch.stack([torch.from_numpy(c["stage_preview"]) for c in t2_ctxs], dim=0).to(device=device, dtype=obs_dt)
                os_t2 = torch.stack([torch.from_numpy(c["op_static"]) for c in t2_ctxs], dim=0).to(device=device, dtype=obs_dt)
                dp_t2 = torch.stack(dp_list, dim=0).to(device=device, dtype=obs_dt)
                cf_t2 = torch.cat([os_t2, dp_t2], dim=-1)
                cv_t2 = torch.stack([cand_v_b[gi] for gi in sel_t2_g], dim=0)
                sf_t2 = torch.stack([torch.from_numpy(c["skill_feats"]) for c in t2_ctxs], dim=0).to(device=device, dtype=obs_dt)
                sm_t2 = torch.stack([torch.from_numpy(c["skill_mask"]) for c in t2_ctxs], dim=0).to(device=device, dtype=obs_dt)
                rg_t2 = torch.stack([torch.from_numpy(c["range_grids"]) for c in t2_ctxs], dim=0).to(device=device, dtype=torch.uint8)
                rc_t2 = torch.stack([torch.from_numpy(c["role_cov_by_skill"]) for c in t2_ctxs], dim=0).to(device=device, dtype=torch.float32)
                ev_f_t2 = torch.stack(ev_f_list, dim=0).to(device=device, dtype=obs_dt)
                ev_t_t2 = torch.stack(ev_t_list, dim=0).to(device=device, dtype=torch.int16)
                base_si_t2 = torch.tensor([stage_to_global[s] for s in t2_sids], device=device, dtype=torch.int32)
                si_t2 = encode_sym_stage_idx(base_si_t2, 0) if use_k4 else base_si_t2
                n_pick2 = min(N_SLOTS, max(1, int(cv_t2.sum(dim=-1).min().item())))

                policy.eval()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    # Encode ONLY the t2_n_groups unique Try-2 contexts first, then repeat_interleave(group_k)!
                    hg2_u, gv2_u, tpos2_u = policy.encode_grid_only(g_t2, stage_idx=si_t2)
                    t_zero = torch.zeros((t2_n_groups,), device=device, dtype=hg2_u.dtype)
                    h_ev2_u, sev2_u, hev_on2_u = policy.encode_events(ev_f_t2, ev_t_t2, t_zero, tpos2_u)
                    hc2_u, hs2_u, ct2_u = policy.draft_head.encode_context_with_skills(
                        hg2_u, gv2_u, p_t2, cf_t2, cv_t2, sf_t2, sm_t2,
                        cand_range_grid=rg_t2,
                        h_ev=h_ev2_u, safe_ev_valid=sev2_u, has_ev=hev_on2_u,
                    )
                    d_out2 = policy.draft_head.draft_squad(
                        hc2_u.repeat_interleave(group_k, dim=0),
                        hs2_u.repeat_interleave(group_k, dim=0),
                        ct2_u.repeat_interleave(group_k, dim=0),
                        cv_t2.repeat_interleave(group_k, dim=0),
                        sm_t2.repeat_interleave(group_k, dim=0),
                        n_slots=n_pick2, deterministic=False, temperature=1.0,
                        cand_role_cov=rc_t2.repeat_interleave(group_k, dim=0),
                    )
                op2_idx = d_out2["op_idx"]
                sk2_idx = d_out2["skill_idx"]
                old_lp_op2 = d_out2["op_log_probs"].detach()
                old_lp_sk2 = d_out2["skill_log_probs"].detach()

                specs2 = []
                op2_np = op2_idx.cpu().numpy()
                sk2_np = sk2_idx.cpu().numpy()
                for r_i in range(t2_n_real):
                    loc_g = r_i // group_k
                    sid = t2_sids[loc_g]
                    op_ids = t2_ctxs[loc_g]["op_ids"]
                    specs2.append({
                        "stage_id": sid,
                        "squad_ids": [op_ids[int(oi)] for oi in op2_np[r_i]],
                        "squad_skills": [int(si) for si in sk2_np[r_i]],
                        "strict_skills": True,
                        "domain_rand": False,
                        "is_try2": True,
                        "trial_info": reps_t2[loc_g].get("trial_info"),
                        "seed": stage_eval_seed(sid) + du * 131,
                    })
                while len(specs2) < B:
                    specs2.append(None)

                ep_r2, ep_w2, ep_3s2 = _rollout_drafted_combat(specs2)
                t2_win_mean = float(ep_w2.mean()) if len(ep_w2) else 0.0
                rew_t2 = torch.from_numpy(ep_r2 + 2.0 * ep_w2 + 4.0 * ep_3s2).to(device=device, dtype=torch.float32)
                _run_grpo_epochs(
                    hg2_u.detach(), gv2_u.detach(), p_t2, cf_t2, cv_t2,
                    sf_t2, sm_t2, rg_t2, rc_t2,
                    op2_idx, sk2_idx, old_lp_op2, old_lp_sk2, rew_t2,
                    h_ev_u=h_ev2_u.detach(), safe_ev_u=sev2_u.detach(), has_ev_u=hev_on2_u.detach(),
                )

            rec = {
                "draft_upd": du,
                "mean_ret": round(float(ep_rets.mean()), 2),
                "win_rate": round(float(ep_win.mean()), 3),
                "three_star_rate": round(float(ep_3s.mean()), 3),
                "box_mix": box_tags,
                "t2_groups": t2_n_groups,
                "t2_win_rate": round(t2_win_mean, 3),
                "ent_op": round(last_m.get("ent_op", 0.0), 3),
                "ent_sk": round(last_m.get("ent_sk", 0.0), 3),
                "approx_kl": round(last_m.get("approx_kl", 0.0), 5),
                "kl_bc": round(last_m.get("kl_bc", 0.0), 5),
                "elapsed_s": round(time.time() - t0, 1),
            }
            if du % 5 == 0 or du == draft_rl_updates:
                pr = _eval_draft_fair_probe_v12(
                    policy, use_val_env, use_val_stages, stage_to_global_sym0, val_ctx_cache, rarity_map,
                    device, amp_dtype, max_combat_steps=max_combat_steps, env_stage_idx_is_sym0=val_is_sym0,
                    box_seed_offset=99991,
                )
                unseen_rep = (
                    _eval_draft_fair_probe_v12(
                        policy, probe_env, list(probe_unseen_stages), stage_to_global_sym0, unseen_ctx_cache, rarity_map,
                        device, amp_dtype, max_combat_steps=max_combat_steps, env_stage_idx_is_sym0=True,
                        box_seed_offset=4001,
                    )
                    if has_unseen_report
                    else None
                )
                sc = _probe_score(pr)
                is_best = sc > best_probe_score
                if is_best:
                    best_probe_score = sc
                    best_probe_upd = du
                    best_draft_head_sd = copy.deepcopy(policy.draft_head.state_dict())
                rec["probe"] = {**pr, "score": round(sc, 3), "is_best": is_best}
                if unseen_rep is not None:
                    rec["unseen_report"] = unseen_rep
                unseen_s = (
                    f" | [REPORT-ONLY unseen_budget24 n={unseen_rep['n']} win={unseen_rep['win']*100:4.1f}% "
                    f"3*={unseen_rep['3s']*100:4.1f}% ret={unseen_rep['ret']:+.2f}]"
                    if unseen_rep is not None
                    else ""
                )
                print(
                    f"  [DRAFT-FAIR-PROBE upd {du:2d}] val_seen_budget24 n={pr['n']} win={pr['win']*100:4.1f}% "
                    f"3*={pr['3s']*100:4.1f}% ret={pr['ret']:+.2f} (score={sc:+.3f}{'|BEST' if is_best else ''}){unseen_s}",
                    flush=True,
                )
            logs.append(rec)
            if du == 1 or du % 5 == 0 or du == draft_rl_updates:
                print(
                    f"  [DRAFT-GRPO V12 {du:2d}/{draft_rl_updates}] ret={rec['mean_ret']:+.2f} "
                    f"win={rec['win_rate']*100:4.1f}% 3*={rec['three_star_rate']*100:4.1f}% t2({t2_n_groups}g)={t2_win_mean*100:4.1f}% | "
                    f"ent_op={rec['ent_op']:.2f} ent_sk={rec['ent_sk']:.2f} kl={rec['approx_kl']:.4f} kl_bc={rec['kl_bc']:.4f} ({rec['elapsed_s']:.1f}s)",
                    flush=True,
                )
    finally:
        # Restore best clean validation-split (val_seen_budget24) draft_head checkpoint!
        policy.draft_head.load_state_dict(best_draft_head_sd)
        for n, p in policy.named_parameters():
            p.requires_grad_(prev_req[n])
        if restore_env_cfg:
            draft_env.set_config(**restore_env_cfg)
        policy.train()

    print(
        f"  [STAGE 2 COMPLETE] Restored best val_seen_budget24 draft_head from upd {best_probe_upd} "
        f"(score={best_probe_score:+.3f}; held-out unseen was report-only)",
        flush=True,
    )
    draft_ckpt = os.path.join(out_dir, "draft_grpo_policy.pt")
    _atomic_torch_save(policy.state_dict(), draft_ckpt)
    atomic_sync_to_gdrive(out_dir, gdrive_dir, ["draft_grpo_policy.pt", "run_v12.log"])
    return logs


# ---------------------------------------------------------------------------
# Stage 3: Safe Co-Evolution (25% Fair-Ladder Drafted + 75% Random/Remix, No LR Shock, Active SIL Refresh)
# ---------------------------------------------------------------------------
def run_stage3_combat_finetune_v12(
    policy: CommanderV12Policy,
    ema_policy: CommanderV12Policy,
    env: AueVecEnvV12,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    actor_clip_params: list[torch.nn.Parameter],
    critic_clip_params: list[torch.nn.Parameter],
    train_stages: list[str],
    stage_to_global_base: dict[str, int],
    rarity_map: dict[str, int],
    device: torch.device,
    amp_dtype: torch.dtype,
    obs_buf_dtype: torch.dtype,
    stage3_updates: int,
    rollout_steps: int,
    chunk_len: int,
    mb_chunks: int,
    grad_accum: int,
    epochs: int,
    stage3_lr: float,
    stage3_lr_end: float,
    gamma: float,
    gae_lambda: float,
    kl_ema_coef: float,
    ema_tau: float,
    moe_bias_rate: float,
    klein4_meta_gpu: tuple | None,
    use_op_stat_dr: bool,
    out_dir: str,
    gdrive_dir: str,
    target_kl: float = 0.02,
    sil_buf: DualKeySILBufferV12 | None = None,
    sil_pg_coef: float = 0.2,
    fw_coef: float = 0.15,
) -> list[dict]:
    """V12 Safe Stage 3 Co-Ev: 25% rarity-budget/mixed drafted + 75% random/mini-roster/remix,
    NO LR shock (`stage3_lr=1.5e-5` -> `stage3_lr_end=5e-6`), and active SIL 3* win refresh!
    """
    if stage3_updates <= 0:
        return []

    use_amp = device.type == "cuda"
    use_k4 = (klein4_meta_gpu is not None) and HAS_KLEIN4
    N = env.num_envs
    T, C = rollout_steps, chunk_len
    n_chunks_per_env = T // C
    total_chunks = N * n_chunks_per_env
    macro_chunks = mb_chunks * grad_accum
    n_drafted = max(1, N // 4)

    print(
        f"\n=== STAGE 3: SAFE CO-EVOLUTION V12 ({stage3_updates} updates | "
        f"25% Fair-Ladder Drafted ({n_drafted}) + 75% Random/Remix ({N - n_drafted}) | "
        f"lr={stage3_lr:.1e}->{stage3_lr_end:.1e} | active_sil_refresh={int(sil_buf is not None)}) ===",
        flush=True,
    )

    prev_dh_req = {n: p.requires_grad for n, p in policy.draft_head.named_parameters()}
    for p_dh in policy.draft_head.parameters():
        p_dh.requires_grad_(False)

    ctx_cache: dict[tuple[str, bool], dict] = {}
    ref_ctx = _ensure_ctx_cached(env, ctx_cache, train_stages[0])
    train_rarities = infer_rarities_from_ops(ref_ctx["op_ids"], ref_ctx["skill_mask"], rarity_map)
    rng = np.random.default_rng(9090)

    def _draft_specs_for_slots(slot_indices: list[int]) -> list[dict | None]:
        specs: list[dict | None] = [None] * N
        if not slot_indices:
            return specs
        sids_d = [train_stages[int(rng.integers(len(train_stages)))] for _ in slot_indices]
        ctxs_d = [_ensure_ctx_cached(env, ctx_cache, sid) for sid in sids_d]
        B_d = len(slot_indices)
        M = len(ctxs_d[0]["op_ids"])
        g0 = torch.stack([torch.from_numpy(c["grid"]) for c in ctxs_d], dim=0).to(device=device, dtype=obs_buf_dtype)
        pv = torch.stack([torch.from_numpy(c["stage_preview"]) for c in ctxs_d], dim=0).to(device=device, dtype=obs_buf_dtype)
        os_t = torch.stack([torch.from_numpy(c["op_static"]) for c in ctxs_d], dim=0).to(device=device, dtype=obs_buf_dtype)
        cf = torch.cat([os_t, torch.zeros((B_d, M, DRAFT_PERF_DIM), device=device, dtype=obs_buf_dtype)], dim=-1)
        cv_list = [
            torch.from_numpy(
                sample_fair_ladder_curriculum_mask(
                    rng, c["op_ids"], train_rarities, c["skill_mask"],
                    probs=(0.50, 0.25, 0.25, 0.0),
                )[0]
            )
            for c in ctxs_d
        ]
        cv = torch.stack(cv_list, dim=0).to(device=device, dtype=obs_buf_dtype)
        sf = torch.stack([torch.from_numpy(c["skill_feats"]) for c in ctxs_d], dim=0).to(device=device, dtype=obs_buf_dtype)
        sm = torch.stack([torch.from_numpy(c["skill_mask"]) for c in ctxs_d], dim=0).to(device=device, dtype=obs_buf_dtype)
        rg = torch.stack([torch.from_numpy(c["range_grids"]) for c in ctxs_d], dim=0).to(device=device, dtype=torch.uint8)
        rc = torch.stack([torch.from_numpy(c["role_cov_by_skill"]) for c in ctxs_d], dim=0).to(device=device, dtype=torch.float32)
        bsi = torch.tensor([stage_to_global_base[s] for s in sids_d], device=device, dtype=torch.int32)
        si_d = encode_sym_stage_idx(bsi, 0) if use_k4 else bsi
        n_pick = min(N_SLOTS, max(1, int(cv.sum(dim=-1).min().item())))
        policy.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            hg, gv, _ = policy.encode_grid_only(g0, stage_idx=si_d)
            hc, hs, ct = policy.draft_head.encode_context_with_skills(
                hg, gv, pv, cf, cv, sf, sm, cand_range_grid=rg
            )
            dout = policy.draft_head.draft_squad(
                hc, hs, ct, cv, sm, n_slots=n_pick, deterministic=False, temperature=0.8, cand_role_cov=rc
            )
        op_np = dout["op_idx"].cpu().numpy()
        sk_np = dout["skill_idx"].cpu().numpy()
        for j, (slot_i, sid) in enumerate(zip(slot_indices, sids_d)):
            oids = ctxs_d[j]["op_ids"]
            specs[slot_i] = {
                "stage_id": sid,
                "squad_ids": [oids[int(oi)] for oi in op_np[j]],
                "squad_skills": [int(si) for si in sk_np[j]],
                "strict_skills": True,
                "domain_rand": True,
            }
        return specs

    op_stat_dr = OpStatDR(N, device=device, jitter=0.12, drop_prob=0.05, enabled=use_op_stat_dr)
    gpu_env_arange = torch.arange(N, device=device)
    env_sym = torch.randint(0, 4, (N,), device=device, dtype=torch.long) if use_k4 else None

    buf_obs = {
        "grid": torch.empty((T, N, GRID_CH, H_PAD, W_PAD), device=device, dtype=obs_buf_dtype),
        "squad": torch.empty((T, N, N_SLOTS, SQUAD_DIM), device=device, dtype=obs_buf_dtype),
        "global": torch.empty((T, N, GLOBAL_DIM), device=device, dtype=obs_buf_dtype),
        "entities": torch.empty((T, N, N_ENTITIES, ENTITY_DIM), device=device, dtype=obs_buf_dtype),
        "entity_tiles": torch.empty((T, N, N_ENTITIES), device=device, dtype=torch.int16),
        "events": torch.empty((T, N, N_EVENTS, EVENT_DIM), device=device, dtype=obs_buf_dtype),
        "event_tiles": torch.empty((T, N, N_EVENTS), device=device, dtype=torch.int16),
        "squad_tiles": torch.empty((T, N, N_SLOTS), device=device, dtype=torch.int16),
        "range_grid": torch.empty((T, N, N_SLOTS, RANGE_CH, RANGE_H, RANGE_W), device=device, dtype=torch.uint8),
        "mask_type": torch.empty((T, N, 4), device=device, dtype=obs_buf_dtype),
        "mask_slot": torch.empty((T, N, 4, N_SLOTS), device=device, dtype=obs_buf_dtype),
        "mask_tile": torch.empty((T, N, N_SLOTS, TILES_PAD), device=device, dtype=obs_buf_dtype),
        "dir_bias": torch.empty((T, N, TILES_PAD, 4, DIR_GEOM_DIMS), device=device, dtype=torch.uint8),
        "priv_obs": torch.empty((T, N, PRIV_DIM), device=device, dtype=obs_buf_dtype),
        "stage_idx": torch.empty((T, N), device=device, dtype=torch.int32),
    }
    buf_clean_squad = torch.empty((T, N, N_SLOTS, SQUAD_DIM), device=device, dtype=obs_buf_dtype)
    buf_h = torch.empty((T, N, policy.n_latents, policy.d_model), device=device, dtype=obs_buf_dtype if use_amp else torch.float32)
    buf_act = torch.empty((T, N, 4), device=device, dtype=torch.long)
    buf_logp = torch.empty((T, N), device=device, dtype=torch.float32)
    buf_val = torch.empty((T, N), device=device, dtype=torch.float32)

    buf_rew_np = np.empty((T, N), dtype=np.float32)
    buf_done_np = np.empty((T, N), dtype=np.float32)
    buf_op_died_np = np.empty((T, N), dtype=np.float32)
    buf_leaked_np = np.empty((T, N), dtype=np.float32)
    buf_ep_win_np = np.zeros((T, N), dtype=np.float32)
    buf_ep_leaked_np = np.zeros((T, N), dtype=np.float32)
    buf_ep_kr_np = np.zeros((T, N), dtype=np.float32)
    buf_stage_idx_np = np.zeros((T, N), dtype=np.int32)
    buf_is_try2_np = np.zeros((T, N), dtype=np.int32)
    buf_3s_done_np = np.zeros((T, N), dtype=np.float32)
    buf_vc_np = np.zeros((T, N), dtype=np.float32)

    init_specs = _draft_specs_for_slots(list(range(n_drafted)))
    obs = env.reset(domain_rand=True, specs=init_specs)
    cur_vc = env.last_vision_coarse.copy()
    h_mem = policy.init_memory(N, device)
    h_ema = policy.init_memory(N, device)
    op_stat_dr.reset_all()
    if use_k4:
        env_sym.random_(0, 4)
    pending_redraft: list[int] = []

    logs = []
    try:
        for s3u in range(1, stage3_updates + 1):
            t0 = time.time()
            s3_frac = (s3u - 1) / max(1, stage3_updates - 1) if stage3_updates > 1 else 0.0
            cur_s3_lr = stage3_lr_end + (stage3_lr - stage3_lr_end) * 0.5 * (1.0 + math.cos(math.pi * s3_frac))
            for pg, mult in zip(optimizer.param_groups, (1.5, 1.0, 0.5, 2.0)):
                pg["lr"] = cur_s3_lr * mult

            if pending_redraft:
                redraft_specs = _draft_specs_for_slots(pending_redraft)
                obs = env.reset_slots(redraft_specs, domain_rand=True)
                cur_vc = env.last_vision_coarse.copy()
                rd_idx = torch.tensor(pending_redraft, device=device, dtype=torch.long)
                rd_mask = torch.zeros((N,), device=device, dtype=torch.float32)
                rd_mask[rd_idx] = 1.0
                keep_mask = (1.0 - rd_mask).view(N, 1, 1)
                h_mem = h_mem * keep_mask.to(h_mem.dtype)
                h_ema = h_ema * keep_mask.to(h_ema.dtype)
                op_stat_dr.reset_envs(rd_mask)
                if use_k4:
                    env_sym.index_copy_(0, rd_idx, torch.randint(0, 4, (rd_idx.numel(),), device=device, dtype=torch.long))
                pending_redraft = []

            buf_ep_win_np.fill(0.0)
            buf_ep_leaked_np.fill(0.0)
            buf_ep_kr_np.fill(0.0)
            buf_3s_done_np.fill(0.0)
            wins_u, ts_u = [], []
            finished_drafted: set[int] = set()

            policy.eval()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                for t in range(T):
                    buf_h[t].copy_(h_mem)
                    obs_t = obs_to_torch(obs, device, float_dtype=obs_buf_dtype)
                    raw_si = obs_t["stage_idx"]
                    if use_k4:
                        obs_t = apply_klein4_obs_torch(obs_t, env_sym, klein4_meta_gpu[0], klein4_meta_gpu[1], klein4_meta_gpu[2])
                    buf_clean_squad[t].copy_(obs_t["squad"])
                    obs_t["squad"] = op_stat_dr.apply(obs_t["squad"])
                    act, logp, val, h_next = policy.act_step(obs_t, h_mem=h_mem)
                    act_env = apply_klein4_act_torch(act, env_sym, klein4_meta_gpu[1], klein4_meta_gpu[2], stage_idx=raw_si) if use_k4 else act
                    act_np = act_env.cpu().numpy()

                    for k, v in obs_t.items():
                        if k == "dir_bias":
                            buf_obs[k][t].copy_(v[gpu_env_arange, act[:, 1].clamp(0, N_SLOTS - 1)])
                        else:
                            buf_obs[k][t].copy_(v)
                    buf_act[t].copy_(act)
                    buf_logp[t].copy_(logp)
                    buf_val[t].copy_(val)
                    buf_vc_np[t] = cur_vc

                    obs, rew, dones, infos = env.step(act_np, auto_reset=True, domain_rand=True)
                    cur_vc = infos["vision_coarse"]
                    buf_rew_np[t] = rew
                    buf_done_np[t] = dones.astype(np.float32)
                    buf_op_died_np[t] = (infos["op_died"] > 0.5).astype(np.float32)
                    buf_leaked_np[t] = (infos["leaked"] > 0.5).astype(np.float32)
                    buf_stage_idx_np[t] = infos["stage_idx"]
                    buf_is_try2_np[t] = infos["is_try2"].astype(np.int32)
                    done_g = torch.from_numpy(buf_done_np[t]).to(device=device, dtype=torch.float32, non_blocking=True)
                    h_mem = h_next * (1.0 - done_g).view(N, 1, 1)
                    op_stat_dr.reset_envs(done_g)
                    if use_k4:
                        d_idx = torch.nonzero(done_g > 0.5, as_tuple=False).squeeze(-1)
                        if d_idx.numel() > 0:
                            env_sym.index_copy_(0, d_idx, torch.randint(0, 4, (d_idx.numel(),), device=device, dtype=torch.long))
                    for i in np.flatnonzero(dones):
                        if i < n_drafted:
                            finished_drafted.add(int(i))
                        ts_i = float(infos["three_star"][i])
                        buf_3s_done_np[t, i] = ts_i
                        buf_ep_win_np[t, i] = float(infos["win"][i])
                        buf_ep_leaked_np[t, i] = 1.0 if float(infos["leaks"][i]) > 0.5 else 0.0
                        buf_ep_kr_np[t, i] = float(infos["kills_ratio"][i])
                        wins_u.append(float(infos["win"][i]))
                        ts_u.append(ts_i)

                n_obs_t = obs_to_torch(obs, device, float_dtype=obs_buf_dtype)
                if use_k4:
                    n_obs_t = apply_klein4_obs_torch(n_obs_t, env_sym, klein4_meta_gpu[0], klein4_meta_gpu[1], klein4_meta_gpu[2])
                n_obs_t["squad"] = op_stat_dr.apply(n_obs_t["squad"])
                next_val_gpu = policy.act_step(n_obs_t, h_mem=h_mem)[2].float()

            rew_g = torch.from_numpy(buf_rew_np).to(device=device, non_blocking=True)
            done_g = torch.from_numpy(buf_done_np).to(device=device, non_blocking=True)
            adv_g, ret_g, risk_g, risk_m_g, slow_g, slow_m_g = compute_gae_risk_and_slow_aux_gpu(
                rew_g, buf_val, done_g,
                torch.from_numpy(buf_op_died_np).to(device=device, non_blocking=True),
                torch.from_numpy(buf_leaked_np).to(device=device, non_blocking=True),
                torch.from_numpy(buf_ep_win_np).to(device=device, non_blocking=True),
                torch.from_numpy(buf_ep_leaked_np).to(device=device, non_blocking=True),
                torch.from_numpy(buf_ep_kr_np).to(device=device, non_blocking=True),
                next_val_gpu, gamma=gamma, gae_lambda=gae_lambda, horizon_tail=10,
            )
            tile_g, tile_m_g, op_g, op_m_g = compute_tile_and_op_aux_targets_gpu(
                buf_obs["grid"], buf_obs["squad"], buf_act, done_g, risk_m_g,
                horizon=10, vision_coarse_seq=torch.from_numpy(buf_vc_np).to(device=device, non_blocking=True),
            )

            # Active SIL Refresh during Stage 3: harvest new 3* wins into DualKeySILBufferV12!
            sil_added = 0
            if sil_buf is not None:
                win_t_arr, win_i_arr = np.nonzero(buf_3s_done_np > 0.5)
                for t_end, i in zip(win_t_arr.tolist(), win_i_arr.tolist()):
                    prev_d = np.flatnonzero(buf_done_np[:t_end, i] > 0.5)
                    t0_ep = int(prev_d[-1] + 1) if len(prev_d) else 0
                    if t_end - t0_ep + 1 >= C:
                        si = int(buf_stage_idx_np[t_end, i])
                        si_key = (500 + (si % 48)) if si >= len(train_stages) else si
                        gsi = int(buf_obs["stage_idx"][t_end, i].item())
                        t2_flag = int(buf_is_try2_np[t_end, i])
                        ep_obs = {k: v[t0_ep : t_end + 1, i] for k, v in buf_obs.items() if k != "stage_idx"}
                        ep_obs["squad"] = buf_clean_squad[t0_ep : t_end + 1, i]
                        ep_act = buf_act[t0_ep : t_end + 1, i]
                        ep_done = done_g[t0_ep : t_end + 1, i]
                        ep_ret = ret_g[t0_ep : t_end + 1, i]
                        ep_h = buf_h[t0_ep : t_end + 1, i]
                        sil_added += sil_buf.add_episode_chunks(
                            si_key, t2_flag, ep_obs, ep_act, ep_done, ep_ret, ep_h,
                            global_stage_idx=gsi, is_bc=False, sample_weight=1.0,
                        )
                        if t2_flag == 1 and (len(prev_d) > 0 or float(ep_obs["global"][0, 5].item()) < 0.05):
                            hs_obs = make_hindsight_try1_obs(ep_obs)
                            hs_h = recompute_clean_h_mem(policy, hs_obs, gsi, device, amp_dtype)
                            sil_added += sil_buf.add_episode_chunks(
                                si_key, 0, hs_obs, ep_act, ep_done, ep_ret, hs_h,
                                global_stage_idx=gsi, is_bc=False, sample_weight=0.5,
                            )

            def _tc(x: torch.Tensor) -> torch.Tensor:
                sh = x.shape
                return x.reshape(n_chunks_per_env, C, N, *sh[2:]).transpose(0, 1).reshape(C, total_chunks, *sh[2:]).contiguous()

            c_obs = {k: _tc(v) for k, v in buf_obs.items()}
            c_act, c_lp, c_adv, c_ret, c_done = _tc(buf_act), _tc(buf_logp), _tc(adv_g), _tc(ret_g), _tc(done_g)
            c_risk, c_rm = _tc(risk_g), _tc(risk_m_g)
            c_slow, c_sm = _tc(slow_g), _tc(slow_m_g)
            c_tile, c_tm = _tc(tile_g), _tc(tile_m_g)
            c_op, c_om = _tc(op_g), _tc(op_m_g)
            c_h0 = buf_h[0::C].reshape(total_chunks, policy.n_latents, policy.d_model).float().contiguous()

            ema_a5_l, ema_sl_l, ema_td_l = [], [], []
            if kl_ema_coef > 1e-6:
                _s3_sub_bs = resolve_vtrace_sub_bs(N, mb_chunks, device)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    for ci in range(n_chunks_per_env):
                        s_c = ci * N
                        a5_p, sl_p, td_p, hn_p = [], [], [], []
                        for off_e in range(0, N, _s3_sub_bs):
                            end_e = min(N, off_e + _s3_sub_bs)
                            mo = {k: v[:, s_c + off_e : s_c + end_e] for k, v in c_obs.items()}
                            a5_l, sl_l, td_l, h_sub = ema_policy.anchor_logits_chunk(
                                mo, c_act[:, s_c + off_e : s_c + end_e], c_done[:, s_c + off_e : s_c + end_e], h_ema[off_e:end_e]
                            )
                            a5_p.append(a5_l.float())
                            sl_p.append(sl_l.float())
                            td_p.append(td_l.float())
                            hn_p.append(h_sub)
                        h_ema = torch.cat(hn_p, dim=0)
                        ema_a5_l.append(torch.cat(a5_p, dim=1))
                        ema_sl_l.append(torch.cat(sl_p, dim=1))
                        ema_td_l.append(torch.cat(td_p, dim=1))
                c_ema_a5 = torch.cat(ema_a5_l, dim=1)
                c_ema_sl = torch.cat(ema_sl_l, dim=1)
                c_ema_td = torch.cat(ema_td_l, dim=1)
            else:
                c_ema_a5 = c_ema_sl = c_ema_td = None

            policy.train()
            kl_acc = 0.0
            n_m = 0
            stop_early = False
            for _ in range(max(1, min(epochs, 2))):
                if stop_early:
                    break
                perm = torch.randperm(total_chunks, device=device)
                ep_kl_sum = 0.0
                ep_m = 0
                for st in range(0, total_chunks, macro_chunks):
                    mmb = perm[st : st + macro_chunks]
                    m_out = ppo_macro_batch_step_v12(
                        policy=policy, active_opt=optimizer, scaler=scaler,
                        actor_clip_params=actor_clip_params, critic_clip_params=critic_clip_params,
                        chk_obs=c_obs, chk_act=c_act, chk_logp=c_lp, chk_adv=c_adv,
                        chk_ret=c_ret, chk_done=c_done, chk_risk=c_risk, chk_risk_mask=c_rm,
                        chk_aux_slow_tgt=c_slow, chk_aux_slow_mask=c_sm,
                        chk_tile_tgt=c_tile, chk_tile_mask=c_tm, chk_op_tgt=c_op, chk_op_mask=c_om,
                        chk_h_init=c_h0, macro_mb=mmb, mb_chunks=mb_chunks, grad_accum=grad_accum,
                        in_warmup=False, clip_coef=0.2, ent_coef=0.002,
                        fw_coef=fw_coef, aux_coef=0.02, tile_aux_coef=0.01, op_aux_coef=0.01,
                        kl_bc_coef=0.0, kl_ema_coef=kl_ema_coef, moe_bias_rate=moe_bias_rate,
                        chk_anc_a5=None, chk_anc_sl=None, chk_anc_td=None,
                        chk_ema_a5=c_ema_a5, chk_ema_sl=c_ema_sl, chk_ema_td=c_ema_td,
                        use_amp=use_amp, amp_dtype=amp_dtype, klein4_div=4 if use_k4 else 1,
                    )
                    k_val = float(m_out["kl"].item())
                    kl_acc += k_val
                    ep_kl_sum += k_val
                    n_m += 1
                    ep_m += 1
                if target_kl > 0 and ep_m > 0 and (ep_kl_sum / ep_m) > target_kl * 1.5:
                    stop_early = True

            update_ema_policy(ema_policy, policy, tau=ema_tau)

            del c_obs, c_ema_a5, c_ema_sl, c_ema_td, c_act, c_lp, c_adv, c_ret, c_done
            del c_risk, c_rm, c_slow, c_sm, c_tile, c_tm, c_op, c_om, c_h0

            if not stop_early and sil_buf is not None and sil_buf.can_sample(min_chunks=max(16, macro_chunks)):
                min_bc_p = 0.05 if sil_buf.min_bc_chunks > 0 else 0.0
                s_obs, s_act, s_done, s_ret, s_h, s_w = sil_buf.sample_batch(
                    macro_chunks, device, obs_dtype=obs_buf_dtype, min_bc_draw_prob=min_bc_p
                )
                sil_macro_batch_step_v12(
                    policy=policy, optimizer=optimizer, scaler=scaler,
                    actor_clip_params=actor_clip_params, critic_clip_params=critic_clip_params,
                    s_obs_full=s_obs, s_act_full=s_act, s_done_full=s_done, s_ret_full=s_ret, s_h_full=s_h,
                    s_weight_full=s_w, mb_chunks=mb_chunks, grad_accum=grad_accum,
                    use_amp=use_amp, amp_dtype=amp_dtype, sil_pg_coef=sil_pg_coef,
                )

            pending_redraft = sorted(finished_drafted)

            rec = {
                "stage3_upd": s3u,
                "lr": round(cur_s3_lr, 8),
                "redrafted_next": len(pending_redraft),
                "sil_added": sil_added,
                "win_rate": round(float(np.mean(wins_u)), 3) if wins_u else 0.0,
                "three_star_rate": round(float(np.mean(ts_u)), 3) if ts_u else 0.0,
                "kl": round(kl_acc / max(1, n_m), 5),
                "stop_early": stop_early,
                "elapsed_s": round(time.time() - t0, 1),
            }
            logs.append(rec)
            if s3u == 1 or s3u % 5 == 0 or s3u == stage3_updates:
                print(
                    f"  [STAGE3-COEV V12 {s3u:2d}/{stage3_updates}] lr={cur_s3_lr:.1e} "
                    f"win={rec['win_rate']*100:4.1f}% 3*={rec['three_star_rate']*100:4.1f}% "
                    f"kl={rec['kl']:.4f} redraft={rec['redrafted_next']} sil+{sil_added} ({rec['elapsed_s']:.1f}s)",
                    flush=True,
                )
    finally:
        for n, p_dh in policy.draft_head.named_parameters():
            p_dh.requires_grad_(prev_dh_req[n])

    s3_ckpt = os.path.join(out_dir, "stage3_policy.pt")
    _atomic_torch_save(policy.state_dict(), s3_ckpt)
    atomic_sync_to_gdrive(out_dir, gdrive_dir, ["stage3_policy.pt", "run_v12.log"])
    return logs


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="V12.0 Unified Adaptive Commander Trainer")
    p.add_argument("--preset", choices=["mini", "full"], default="full")
    p.add_argument("--aue", required=True)
    p.add_argument("--stages", required=True)
    p.add_argument("--remix-stages", default=None, help="Path to remix_stages_v11.json ('none' to disable; auto-discovers if omitted)")
    p.add_argument("--remix-prob", type=float, default=0.35, help="Fraction of RL rollouts sampled from remix/procgen pool (0 in Eval)")
    p.add_argument("--op-remix-prob", type=float, default=0.20, help="Bounded operator remix prob during Stage 1 RL (0.0 in eval/Stage 2)")
    p.add_argument("--ops", required=True)
    p.add_argument("--ops-skills", default=None)
    p.add_argument("--low-rarity-ops", default=None)
    p.add_argument("--verified-copilots", default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--out", default="./v12_out")
    p.add_argument("--gdrive-dir", default="")
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--gpu-profile", choices=["auto", "a100", "l4"], default="auto")
    p.add_argument("--init-from", default=None)
    p.add_argument("--init-weights", type=str, default="", help="Hot-start policy state_dict (strict=True, strips _orig_mod., skips BC)")
    p.add_argument("--start-upd", type=int, default=0)
    p.add_argument("--warmstart-critic-upds", type=int, default=3)
    p.add_argument("--async-appo", action="store_true", help="Enable 1-step asynchronous APPO + V-trace rollout overlap in Stage 1B/1C")
    p.add_argument("--vtrace-rho-bar", type=float, default=1.4, help="V-trace IS truncation rho_bar (V12 default 1.4)")
    p.add_argument("--vtrace-c-bar", type=float, default=1.0, help="V-trace trace-cutting c_bar (default 1.0)")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--envs-per-worker", type=int, default=0)
    p.add_argument("--eval-workers", type=int, default=0)
    p.add_argument("--eval-envs-per-worker", type=int, default=0)
    p.add_argument("--rollout-steps", type=int, default=-1, help="Default: 256 on full, 128 on mini")
    p.add_argument("--chunk-len", type=int, default=32)
    p.add_argument("--mb-chunks", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=0)
    p.add_argument("--bc-rounds", type=int, default=-1)
    p.add_argument("--bc-eps-per-round", type=int, default=-1)
    p.add_argument("--bc-workers", type=int, default=8)
    p.add_argument("--bc-lr", type=float, default=2.5e-4)
    p.add_argument("--ev-aug-prob", type=float, default=0.35)
    p.add_argument("--bc-vision-coarse-prob", type=float, default=0.25)
    p.add_argument("--three-star-bonus", type=float, default=12.0)
    p.add_argument("--random-skill-prob", type=float, default=-1.0)
    p.add_argument("--mini-roster-prob", type=float, default=-1.0)
    p.add_argument("--low-rarity-sim-prob", type=float, default=0.20)
    p.add_argument("--pbrs-scale-start", "--pbrs-start", dest="pbrs_scale_start", type=float, default=0.80)
    p.add_argument("--pbrs-scale-end", "--pbrs-end", dest="pbrs_scale_end", type=float, default=0.80)
    p.add_argument("--level-tier-dr-prob", type=float, default=0.35)
    p.add_argument("--enable-try2", type=int, default=1)
    p.add_argument("--multi-trial-k", type=int, default=3)
    p.add_argument("--biased-squad-prob", type=float, default=0.30)
    p.add_argument("--vc-prob-end", "--vision-coarse-max", dest="vc_prob_end", type=float, default=0.25)
    p.add_argument("--vision-coarse-start", type=int, default=-1)
    p.add_argument("--vision-coarse-ramp", type=int, default=-1)
    p.add_argument("--vc-distill-updates", type=int, default=0, help="Optional clean-teacher -> coarse-student KL distillation updates")
    p.add_argument("--critic-warmup-max", "--critic-warmup-updates", dest="critic_warmup_max", type=int, default=-1)
    p.add_argument("--updates", type=int, default=-1)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=-1.0)
    p.add_argument("--lr-floor", type=float, default=0.25, help="Cosine LR floor ratio in Stage 1 (V12 default 0.25)")
    p.add_argument("--fw-coef", type=float, default=0.15, help="Future-wave aux loss weight kept constant throughout Stage 1 (V12 default 0.15)")
    p.add_argument("--moe-bias-rate", type=float, default=1e-3)
    p.add_argument("--start-diff", type=float, default=0.85)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.97)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--kl-bc-start", type=float, default=0.04)
    p.add_argument("--kl-bc-floor", type=float, default=0.008, help="Fixed BC anchor KL floor kept alive throughout Stage 1 (V12 default 0.008)")
    p.add_argument("--kl-bc-zero-upd", "--kl-bc-anneal-upd", dest="kl_bc_zero_upd", type=int, default=-1)
    p.add_argument("--kl-ema", type=float, default=0.004)
    p.add_argument("--ema-tau", type=float, default=0.96)
    p.add_argument("--eval-ema", action=argparse.BooleanOptionalAction, default=True, help="Evaluate both raw & EMA policy in Stage 1 eval and pick better for best_policy.pt")
    p.add_argument("--op-stat-dr", type=int, default=1)
    p.add_argument("--klein4-sym", type=int, default=1)
    p.add_argument("--ping-pong", type=int, default=1)
    p.add_argument("--sil-steps", type=int, default=1)
    p.add_argument("--sil-pg-coef", type=float, default=0.2)
    p.add_argument("--sil-max-chunks", type=int, default=-1, help="Default: 1200 on mini, 2400 on full")
    p.add_argument("--sil-min-bc-chunks", type=int, default=-1, help="Protected BC chunk floor in SIL buffer (default: 80 mini, 160 full)")
    p.add_argument("--bc-evict-upd", type=int, default=-1)
    p.add_argument("--exit-every", type=int, default=-1)
    p.add_argument("--eval-every", type=int, default=-1)
    p.add_argument("--lcb-beta", type=float, default=1.0)
    p.add_argument("--co-train-draft", action="store_true")
    p.add_argument("--draft-bc-epochs", type=int, default=15)
    p.add_argument("--draft-rl-updates", type=int, default=20)
    p.add_argument("--stage2-updates", type=int, default=-1, help="Explicit Stage 2 Draft GRPO updates (>0 enables Stage 2; 0 disables)")
    p.add_argument("--stage2-e2-30", action=argparse.BooleanOptionalAction, default=True, help="Run Stage 2 DraftSkill under E2-30 Pot1 SL7 normalization (V12 default True)")
    p.add_argument("--kl-draft-bc", "--draft-kl-bc", dest="kl_draft_bc", type=float, default=0.18, help="Stage 2 Draft KL-to-BC anchor weight (V12 default 0.18)")
    p.add_argument("--draft-op-ent", type=float, default=0.015, help="Stage 2 Draft operator entropy bonus (V12 default 0.015)")
    p.add_argument("--draft-sk-ent", type=float, default=0.02, help="Stage 2 Draft skill entropy bonus (V12 default 0.02)")
    p.add_argument("--stage2-remix-prob", type=float, default=0.35, help="Stage 2 remix stage sampling prob (V12 default 0.35)")
    p.add_argument("--stage3-updates", type=int, default=-1)
    p.add_argument("--stage3-lr", type=float, default=1.5e-5, help="Safe Stage 3 starting LR (no LR shock; V12 default 1.5e-5)")
    p.add_argument("--stage3-lr-end", type=float, default=5.0e-6, help="Safe Stage 3 ending cosine LR (V12 default 5e-6)")
    p.add_argument("--smoke-eval-cap", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compile", action="store_true")
    p.add_argument(
        "--compile-mode",
        choices=["auto", "default", "reduce-overhead", "max-autotune-no-cudagraphs"],
        default="auto",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-bc-eval", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "run_v12.log")
    if not _same_file_as_stdout(sys.stdout, log_path):
        sys.stdout = TeeStream(sys.stdout, log_path)

    torch.set_num_threads(2)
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

    is_mini = args.preset == "mini"
    profile = resolve_gpu_profile(args.gpu_profile, device)
    is_a100_full = (not is_mini) and (profile == "a100")

    if not args.tag:
        args.tag = "v12_mini" if is_mini else f"v12_{args.preset}_{profile}"
    if args.rollout_steps < 0:
        args.rollout_steps = 128 if is_mini else 256
    if args.updates < 0:
        args.updates = 60 if is_mini else (240 if is_a100_full else 300)
    if args.lr < 0:
        args.lr = 1.5e-4 if is_mini else (1.15e-4 if is_a100_full else 1.0e-4)
    if args.critic_warmup_max < 0:
        args.critic_warmup_max = 10 if is_mini else (12 if is_a100_full else 15)
    if args.bc_rounds < 0:
        args.bc_rounds = 6 if is_mini else 12
    if args.bc_eps_per_round < 0:
        args.bc_eps_per_round = 32 if is_mini else 64
    if args.kl_bc_zero_upd < 0:
        args.kl_bc_zero_upd = 20 if is_mini else (45 if is_a100_full else 60)
    if args.bc_evict_upd < 0:
        args.bc_evict_upd = 15 if is_mini else (30 if is_a100_full else 40)
    if args.sil_max_chunks < 0:
        args.sil_max_chunks = 1200 if is_mini else 2400
    if args.sil_min_bc_chunks < 0:
        args.sil_min_bc_chunks = 80 if is_mini else 160
    args.sil_min_bc_chunks = max(0, min(int(args.sil_min_bc_chunks), args.sil_max_chunks // 4))
    if args.exit_every < 0:
        args.exit_every = 10 if is_mini else 15
    if args.eval_every < 0:
        args.eval_every = 20 if is_mini else (30 if is_a100_full else 40)
    if args.vision_coarse_start < 0:
        args.vision_coarse_start = 30 if is_mini else (45 if is_a100_full else 60)
    if args.vision_coarse_ramp < 0:
        args.vision_coarse_ramp = 30 if is_mini else (75 if is_a100_full else 100)
    if args.random_skill_prob < 0:
        args.random_skill_prob = 0.35 if is_mini else 0.50
    if args.mini_roster_prob < 0:
        args.mini_roster_prob = 0.15 if is_mini else 0.25
    if args.eval_workers <= 0:
        args.eval_workers = 4 if is_mini else 8
    if args.eval_envs_per_worker <= 0:
        args.eval_envs_per_worker = 4 if is_mini else 2
    if args.stage2_updates > 0:
        args.co_train_draft = True
        args.draft_rl_updates = args.stage2_updates
    elif args.stage2_updates == 0:
        args.co_train_draft = False
        args.draft_rl_updates = 0
    if args.stage3_updates < 0:
        args.stage3_updates = (10 if is_mini else 60) if args.co_train_draft else 0

    if args.compile_mode == "auto":
        compile_mode = "max-autotune-no-cudagraphs" if is_a100_full else "default"
    else:
        compile_mode = args.compile_mode

    if is_mini:
        mb_chunks = args.mb_chunks if args.mb_chunks > 0 else 6
        grad_accum = args.grad_accum if args.grad_accum > 0 else 4
        workers = args.workers if args.workers > 0 else 6
        envs_per_worker = args.envs_per_worker if args.envs_per_worker > 0 else 8
    elif is_a100_full:
        mb_chunks = args.mb_chunks if args.mb_chunks > 0 else 80
        grad_accum = args.grad_accum if args.grad_accum > 0 else 1
        workers = args.workers if args.workers > 0 else 10
        envs_per_worker = args.envs_per_worker if args.envs_per_worker > 0 else 12
    else:
        # Colab L4 22.5 GB VRAM-safe default: mb_chunks=8 x grad_accum=8 (same macro_chunks=64, halves backward activations)
        mb_chunks = args.mb_chunks if args.mb_chunks > 0 else 8
        grad_accum = args.grad_accum if args.grad_accum > 0 else 8
        workers = args.workers if args.workers > 0 else 8
        envs_per_worker = args.envs_per_worker if args.envs_per_worker > 0 else 12

    assert args.rollout_steps % args.chunk_len == 0, "rollout_steps must be divisible by chunk_len"
    n_chunks_per_env = args.rollout_steps // args.chunk_len
    N = workers * envs_per_worker
    total_chunks = N * n_chunks_per_env
    macro_chunks = mb_chunks * grad_accum
    assert total_chunks % macro_chunks == 0, (
        f"STRICT DIVISIBILITY FAILED: total_chunks={total_chunks} "
        f"(workers={workers} * epw={envs_per_worker} * cpe={n_chunks_per_env}) "
        f"is NOT divisible by mb_chunks*grad_accum={mb_chunks}*{grad_accum}={macro_chunks}!"
    )

    here = os.path.dirname(os.path.abspath(__file__))

    all_stages_dict = json.load(open(args.stages))
    all_stage_ids = list(all_stages_dict.keys())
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

    remix_path = args.remix_stages
    if remix_path is None and (args.remix_prob > 0.0 or args.stage2_remix_prob > 0.0):
        auto_remix = os.path.join(here, "remix_stages_v11.json")
        if os.path.exists(auto_remix):
            remix_path = auto_remix
    if isinstance(remix_path, str) and remix_path.lower() in ("", "none", "off"):
        remix_path = None

    remix_stages_dict: dict = {}
    remix_stage_ids: list[str] = []
    if remix_path and os.path.exists(remix_path) and (args.remix_prob > 0.0 or args.stage2_remix_prob > 0.0):
        remix_stages_dict = json.load(open(remix_path))
        overlap_unseen = set(remix_stages_dict.keys()) & set(ALL_UNSEEN_16)
        assert len(overlap_unseen) == 0, f"DATA LEAK: remix_stages overlaps ALL_UNSEEN_16: {sorted(overlap_unseen)}"
        remix_stage_ids = [sid for sid in remix_stages_dict.keys() if sid not in all_stages_dict]
    remix_prob_eff = float(args.remix_prob) if remix_stage_ids else 0.0

    merged_stages_dict = dict(all_stages_dict)
    for sid in remix_stage_ids:
        merged_stages_dict[sid] = remix_stages_dict[sid]
    all_combined_stage_ids = all_stage_ids + remix_stage_ids

    use_klein4 = bool(args.klein4_sym) and HAS_KLEIN4
    t_pb0 = time.perf_counter()
    pb_dtype = torch.float16 if use_amp else torch.float32
    if use_klein4:
        pair_bias_table = build_klein4_pair_bias_table(merged_stages_dict, all_combined_stage_ids, dtype=pb_dtype).to(device)
        stage_to_global_base = stage_to_global_1based(all_combined_stage_ids)
        stage_to_global_sym0 = {sid: encode_sym_stage_idx(g, 0) for sid, g in stage_to_global_base.items()}
        k4_hw_cpu, k4_tp_cpu, k4_dp_cpu = build_klein4_stage_meta(merged_stages_dict, all_combined_stage_ids)
        klein4_meta_cpu = (k4_hw_cpu, k4_tp_cpu, k4_dp_cpu)
        klein4_meta_gpu = (k4_hw_cpu.to(device), k4_tp_cpu.to(device), k4_dp_cpu.to(device))
    else:
        pair_bias_table, stage_to_global_base = build_pair_bias_table(merged_stages_dict, all_combined_stage_ids, dtype=pb_dtype)
        pair_bias_table = pair_bias_table.to(device)
        stage_to_global_sym0 = stage_to_global_base
        klein4_meta_cpu = None
        klein4_meta_gpu = None
    train_local_to_global = np.array([stage_to_global_base[sid] for sid in train_stages], dtype=np.int32)
    print(
        f"V12 ROUTE-DAG: precomputed pair_bias_table {tuple(pair_bias_table.shape)} ({pair_bias_table.dtype}, "
        f"{pair_bias_table.numel()*pair_bias_table.element_size()/1e6:.2f}MB, klein4={int(use_klein4)}, "
        f"real={len(all_stage_ids)} + remix={len(remix_stage_ids)}) in {time.perf_counter()-t_pb0:.2f}s",
        flush=True,
    )

    all_ops = json.load(open(args.ops))
    unseen_op_ids = [o["id"] for o in all_ops if o.get("unseen")]
    n_train_ops = sum(1 for o in all_ops if not o.get("unseen"))

    worker_js = os.path.join(here, "sim_worker_v12.mjs")
    bc_worker_js = os.path.join(here, "bc_replay_worker_v12.mjs")
    ops_skills_path = args.ops_skills or os.path.join(here, "ops_skills_v12.json")
    if not os.path.exists(ops_skills_path):
        ops_skills_path = None
    rarity_map = load_op_rarities(args.ops, ops_skills_path)

    policy = build_v12_policy(args.preset).to(device)
    policy.set_pair_bias_table(pair_bias_table)
    for p_dh in policy.draft_head.parameters():
        p_dh.requires_grad_(False)

    n_total = sum(x.numel() for x in policy.parameters())
    n_combat = sum(x.numel() for x in policy.parameters() if x.requires_grad)
    print(
        f"V12 INIT: {args.tag} (preset={args.preset}) | Profile={profile} (T={args.rollout_steps}, C={args.chunk_len}, "
        f"mb={mb_chunks}x{grad_accum}={macro_chunks}, Envs={workers}x{envs_per_worker}={N}, total_chunks={total_chunks}) | "
        f"Total={n_total/1e6:.2f}M (Combat+APC+Aux={n_combat/1e6:.2f}M, Draft={(n_total-n_combat)/1e6:.2f}M) | "
        f"Stages={len(train_stages)} real + {len(remix_stage_ids)} remix (p={remix_prob_eff:.2f}) / {len(unseen_all)} unseen | "
        f"Ops={n_train_ops} train / {len(unseen_op_ids)} unseen | "
        f"PBRS={args.pbrs_scale_start:.2f}->{args.pbrs_scale_end:.2f} OpRemix={args.op_remix_prob:.2f} "
        f"VC={args.vc_prob_end:.2f} FW={args.fw_coef:.2f} KLbcFloor={args.kl_bc_floor:.3f} "
        f"SILminBC={args.sil_min_bc_chunks} LRfloor={args.lr_floor:.2f} EvalEMA={int(args.eval_ema)} | "
        f"Device={device} AMP={amp_dtype}",
        flush=True,
    )

    bc_ckpt_local = os.path.join(args.out, "bc_pretrained.pt")
    bc_ckpt_drive = os.path.join(args.gdrive_dir, "bc_pretrained.pt") if _gdrive_mount_ok(args.gdrive_dir) else ""
    rl_ckpt_local = os.path.join(args.out, "latest_ckpt.pt")
    resume_ckpt_path, resume_upd = (
        pick_best_resume_checkpoint(args.out, args.gdrive_dir, "latest_ckpt.pt") if args.resume else (None, -1)
    )
    if args.init_weights:
        use_resume = bool(args.resume and resume_ckpt_path is not None and resume_upd > args.start_upd)
    else:
        use_resume = bool(args.resume and resume_ckpt_path is not None)
    use_init_weights = (not use_resume) and bool(args.init_weights)

    if use_init_weights:
        if not os.path.exists(args.init_weights):
            raise FileNotFoundError(f"--init-weights file not found: {args.init_weights}")
        raw_iw = torch.load(args.init_weights, map_location=device, weights_only=False)
        sd_iw = raw_iw["model"] if (isinstance(raw_iw, dict) and "model" in raw_iw and isinstance(raw_iw["model"], dict)) else raw_iw
        sd_iw = strip_orig_mod_prefix(sd_iw)
        policy.load_state_dict(sd_iw, strict=True)
        policy.set_pair_bias_table(pair_bias_table)
        print(
            f"V12 HOT-START (--init-weights): loaded strict=True from {args.init_weights} | "
            f"start_upd={args.start_upd + 1} warmstart_critic_upds={args.warmstart_critic_upds} (skipping Stage 1A BC)",
            flush=True,
        )
    elif (not use_resume) and args.init_from and os.path.exists(args.init_from):
        raw_sd = torch.load(args.init_from, map_location=device, weights_only=False)
        sd = raw_sd["model"] if (isinstance(raw_sd, dict) and "model" in raw_sd) else raw_sd
        policy.load_state_dict(strip_orig_mod_prefix(sd), strict=False)
        print(f"V12 INIT_FROM: loaded weights from {args.init_from}", flush=True)

    if args.compile and use_amp:
        try:
            policy.compile_for_training(mode=compile_mode)
            print(f"V12 COMPILE: torch.compile(dynamic=True, mode={compile_mode}) armed on backbone + eval_chunk!", flush=True)
        except Exception as e:
            policy._compiled_backbone_noaux = None
            policy._compiled_eval_chunk = None
            print(f"V12 COMPILE WARNING (fallback to eager): {e}", flush=True)

    sil_buf = DualKeySILBufferV12(
        device=device,
        max_chunks_per_key=24,
        max_total_chunks=args.sil_max_chunks,
        chunk_len=args.chunk_len,
        n_latents=policy.n_latents,
        d_model=policy.d_model,
        store_dtype=obs_buf_dtype if use_amp else torch.float32,
        min_bc_chunks=args.sil_min_bc_chunks,
    )

    bc_anchor = None

    # --- STAGE 1A: SEQUENTIAL-TBPTT BC (100% Real Stages; skipped on --resume or --init-weights!) ---
    if use_resume:
        # V12 Fix #2: restore bc_anchor whenever kl_bc_floor > 0 OR resume_upd < kl_bc_zero_upd!
        if args.kl_bc_floor > 1e-8 or (resume_upd + 1) < args.kl_bc_zero_upd:
            anc_src = None
            if os.path.exists(bc_ckpt_local):
                anc_src = bc_ckpt_local
            elif bc_ckpt_drive and os.path.exists(bc_ckpt_drive):
                shutil.copy2(bc_ckpt_drive, bc_ckpt_local)
                anc_src = bc_ckpt_local
            elif args.init_weights and os.path.exists(args.init_weights):
                anc_src = args.init_weights
            if anc_src is not None:
                raw_anc = torch.load(anc_src, map_location=device, weights_only=False)
                sd_anc = raw_anc["model"] if (isinstance(raw_anc, dict) and "model" in raw_anc and isinstance(raw_anc["model"], dict)) else raw_anc
                policy.load_state_dict(strip_orig_mod_prefix(sd_anc), strict=False)
                policy.set_pair_bias_table(pair_bias_table)
                bc_anchor = _make_amp_anchor(policy, pair_bias_table, amp_dtype, use_amp, args.compile, compile_mode=compile_mode)
                print(f"V12 RESUME: restored permanent bc_anchor (kl_bc_floor={args.kl_bc_floor}) from {anc_src}", flush=True)
        else:
            print(f"V12 RESUME: kl_bc_floor=0 & upd={resume_upd} >= {args.kl_bc_zero_upd}, skipping bc_anchor", flush=True)
    elif use_init_weights:
        bc_anchor = _make_amp_anchor(policy, pair_bias_table, amp_dtype, use_amp, args.compile, compile_mode=compile_mode)
    elif args.verified_copilots and os.path.exists(args.verified_copilots) and args.bc_rounds > 0:
        cached_bc = None
        if os.path.exists(bc_ckpt_local):
            cached_bc = bc_ckpt_local
        elif bc_ckpt_drive and os.path.exists(bc_ckpt_drive):
            cached_bc = bc_ckpt_drive
            shutil.copy2(bc_ckpt_drive, bc_ckpt_local)

        if cached_bc is not None and args.resume:
            policy.load_state_dict(strip_orig_mod_prefix(torch.load(cached_bc, map_location=device, weights_only=True)), strict=False)
            print(f"V12 STAGE 1A: loaded cached BC checkpoint {cached_bc}", flush=True)
        else:
            streamer = BCReplayStreamerV12(
                bc_worker_js, args.aue, args.stages, args.verified_copilots,
                stage_list=train_stages, exclude_ops=unseen_op_ids,
                n_workers=args.bc_workers, seed=args.seed + 555,
                ev_aug_prob=args.ev_aug_prob,
                vision_coarse_prob=args.bc_vision_coarse_prob,
                three_star_bonus=args.three_star_bonus,
                pbrs_scale=args.pbrs_scale_start,
            )
            run_stage1_sequential_bc_v12(
                policy, streamer, sil_buf, train_local_to_global, device, amp_dtype,
                args.bc_rounds, args.bc_eps_per_round, args.bc_lr, args.chunk_len, mb_chunks,
                args.moe_bias_rate, args.out, args.gdrive_dir,
                klein4_meta=klein4_meta_cpu,
                seed_min_bc_eps=max(64, args.sil_min_bc_chunks),
            )
            streamer.close()

        bc_anchor = _make_amp_anchor(policy, pair_bias_table, amp_dtype, use_amp, args.compile, compile_mode=compile_mode)
    elif args.init_from and os.path.exists(args.init_from):
        bc_anchor = _make_amp_anchor(policy, pair_bias_table, amp_dtype, use_amp, args.compile, compile_mode=compile_mode)

    ema_policy = _make_fp32_ema_policy(policy, pair_bias_table, use_amp, args.compile, compile_mode=compile_mode)

    # Spawn online RL (with remix pool + op_remix_prob + constant PBRS=0.80 + level_tier_dr) & 100% REAL Eval envs!
    env = AueVecEnvV12(
        worker_js, args.aue, args.stages, args.ops, train_stages, "train",
        n_workers=workers, envs_per_worker=envs_per_worker, step_frames=30,
        domain_rand=0.08, random_squad=True,
        random_skill_prob=args.random_skill_prob,
        mini_roster_prob=args.mini_roster_prob,
        three_star_bonus=args.three_star_bonus,
        low_rarity_sim_prob=args.low_rarity_sim_prob,
        pbrs_scale=args.pbrs_scale_start,
        level_tier_dr_prob=args.level_tier_dr_prob,
        eval_e2_30=False,
        remix_stages_file=remix_path if remix_stage_ids else None,
        remix_prob=remix_prob_eff,
        op_remix_prob=args.op_remix_prob,
        ops_skills_file=ops_skills_path,
        seed=args.seed, stage_to_global=stage_to_global_base,
    )
    ew, eepw = args.eval_workers, args.eval_envs_per_worker
    eval_pbrs = args.pbrs_scale_end
    eval_seen_env = AueVecEnvV12(
        worker_js, args.aue, args.stages, args.ops, train_stages, "train",
        n_workers=ew, envs_per_worker=eepw, step_frames=30, domain_rand=0.0, random_squad=False,
        random_skill_prob=0.0, mini_roster_prob=0.0, three_star_bonus=args.three_star_bonus,
        low_rarity_sim_prob=0.0, pbrs_scale=eval_pbrs, level_tier_dr_prob=0.0, eval_e2_30=False,
        eval_mode=True, remix_stages_file=None, remix_prob=0.0, op_remix_prob=0.0, ops_skills_file=ops_skills_path,
        seed=args.seed + 77777, stage_to_global=stage_to_global_sym0,
    )
    eval_unseen_seenops = AueVecEnvV12(
        worker_js, args.aue, args.stages, args.ops, unseen_all, "train",
        n_workers=ew, envs_per_worker=eepw, step_frames=30, domain_rand=0.0, random_squad=False,
        random_skill_prob=0.0, mini_roster_prob=0.0, three_star_bonus=args.three_star_bonus,
        low_rarity_sim_prob=0.0, pbrs_scale=eval_pbrs, level_tier_dr_prob=0.0, eval_e2_30=False,
        eval_mode=True, remix_stages_file=None, remix_prob=0.0, op_remix_prob=0.0, ops_skills_file=ops_skills_path,
        seed=args.seed + 88888, stage_to_global=stage_to_global_sym0,
    )
    eval_double_unseen = AueVecEnvV12(
        worker_js, args.aue, args.stages, args.ops, unseen_all, "unseen",
        n_workers=ew, envs_per_worker=eepw, step_frames=30, domain_rand=0.0, random_squad=False,
        random_skill_prob=0.0, mini_roster_prob=0.0, three_star_bonus=args.three_star_bonus,
        low_rarity_sim_prob=0.0, pbrs_scale=eval_pbrs, level_tier_dr_prob=0.0, eval_e2_30=True,
        eval_mode=True, remix_stages_file=None, remix_prob=0.0, op_remix_prob=0.0, ops_skills_file=ops_skills_path,
        seed=args.seed + 99999, stage_to_global=stage_to_global_sym0,
    )
    eval_low_rarity = (
        AueVecEnvV12(
            worker_js, args.aue, args.stages, args.low_rarity_ops, unseen_all, "all",
            n_workers=ew, envs_per_worker=eepw, step_frames=30, domain_rand=0.0, random_squad=False,
            random_skill_prob=0.0, mini_roster_prob=0.0, three_star_bonus=args.three_star_bonus,
            low_rarity_sim_prob=0.0, pbrs_scale=eval_pbrs, level_tier_dr_prob=0.0, eval_e2_30=False,
            eval_mode=True, remix_stages_file=None, remix_prob=0.0, op_remix_prob=0.0, ops_skills_file=ops_skills_path,
            seed=args.seed + 111111, stage_to_global=stage_to_global_sym0,
        )
        if args.low_rarity_ops and os.path.exists(args.low_rarity_ops) else None
    )

    CRITIC_PREFIXES = (
        "value_head.", "risk_head.",
        "aux_fast_head.", "aux_slow_head.", "tile_aux_head.", "op_aux_head.",
    )
    critic_params, ev_gate_params, router_params, actor_params = [], [], [], []
    for pname, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        if any(pname.startswith(pfx) for pfx in CRITIC_PREFIXES):
            critic_params.append(param)
        elif "ev_gate" in pname:
            ev_gate_params.append(param)
        elif "router" in pname:
            router_params.append(param)
        else:
            actor_params.append(param)

    actor_side_params = actor_params + router_params + ev_gate_params
    use_fused = device.type == "cuda"
    critic_warm_opt = torch.optim.AdamW(
        critic_params,
        lr=max(1.5e-3, args.lr * 10.0),
        eps=1e-8,
        weight_decay=1e-4,
        fused=use_fused,
    )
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
    hotstart_warm_end_upd = 0
    hotstart_lr_ramp_active = False
    hotstart_ppo_step = 0
    HOTSTART_LR_RAMP = (0.25, 0.60, 1.00)

    if use_resume:
        ck = torch.load(resume_ckpt_path, map_location=device, weights_only=False)
        policy.load_state_dict(strip_orig_mod_prefix(ck["model"]), strict=True)
        policy.set_pair_bias_table(pair_bias_table)
        if "ema_model" in ck:
            ema_policy.load_state_dict(strip_orig_mod_prefix(ck["ema_model"]), strict=True)
            ema_policy.set_pair_bias_table(pair_bias_table)
        else:
            ema_policy.load_state_dict(policy.state_dict())
            ema_policy.set_pair_bias_table(pair_bias_table)
        optimizer.load_state_dict(ck["optimizer"])
        if "critic_warm_opt" in ck:
            try:
                critic_warm_opt.load_state_dict(ck["critic_warm_opt"])
            except Exception:
                pass
        start_upd = int(ck["upd"]) + 1
        stage_win_ema = np.array(ck.get("stage_win_ema", ck["stage_3s_ema"]), dtype=np.float32)
        stage_3s_ema = np.array(ck["stage_3s_ema"], dtype=np.float32)
        stage_kr_ema = np.array(ck["stage_kr_ema"], dtype=np.float32)
        history = ck.get("history", [])
        best_seen_val_score = float(ck.get("best_seen_val_score", -1e9))
        prior_elapsed = float(ck.get("elapsed_s", 0.0))
        warmup_done = bool(ck.get("warmup_done", True))
        hotstart_warm_end_upd = int(ck.get("hotstart_warm_end_upd", 0))
        hotstart_lr_ramp_active = bool(ck.get("hotstart_lr_ramp_active", False))
        hotstart_ppo_step = int(ck.get("hotstart_ppo_step", 0))
        print(
            f"V12 RESUME: loaded {resume_ckpt_path} (upd={resume_upd}, warmup_done={warmup_done}) "
            f"-> continuing from upd {start_upd}..{args.updates}",
            flush=True,
        )
    elif use_init_weights:
        start_upd = args.start_upd + 1
        hotstart_warm_end_upd = args.start_upd + max(0, args.warmstart_critic_upds)
        warmup_done = (args.warmstart_critic_upds <= 0)
        hotstart_lr_ramp_active = True
        hotstart_ppo_step = 0
        print(
            f"V12 HOT-START READY: upd {start_upd}..{args.updates} | "
            f"WARM={start_upd}..{hotstart_warm_end_upd} ({args.warmstart_critic_upds} upds) -> "
            f"PPO actor LR ramp (0.25 -> 0.60 -> 1.00 over 3 upds)",
            flush=True,
        )
    elif bc_anchor is not None and not args.skip_bc_eval:
        e_seen, _ = eval_suite_v12(eval_seen_env, policy, device, amp_dtype, probe_seen)
        e_unseen_merged, _ = eval_suite_v12(eval_unseen_seenops, policy, device, amp_dtype, unseen_all)
        e_uv4 = split_eval_suite_metrics(e_unseen_merged, unseen_v4)
        e_unew = split_eval_suite_metrics(e_unseen_merged, unseen_new)
        e_2x0, _ = eval_suite_v12(eval_double_unseen, policy, device, amp_dtype, unseen_all)
        print(
            f"  >>> [EVAL {args.tag} upd 0 (PURE BC)] SEEN16: win={e_seen['win_rate']*100:.0f}% 3*={e_seen['three_star_rate']*100:.0f}% ret={e_seen['avg_return']:+.2f} | "
            f"U-V4: win={e_uv4['win_rate']*100:.0f}% 3*={e_uv4['three_star_rate']*100:.0f}% ret={e_uv4['avg_return']:+.2f} | "
            f"U-NEW: win={e_unew['win_rate']*100:.0f}% kill={e_unew['avg_kills_ratio']*100:.1f}% | "
            f"2x0-16: win={e_2x0['win_rate']*100:.0f}% kill={e_2x0['avg_kills_ratio']*100:.1f}%",
            flush=True,
        )
        history.append({
            "tag": args.tag, "update": 0, "phase": "pure_bc", "steps": 0, "elapsed_s": 0.0,
            "eval_seen_probe16": e_seen, "eval_unseen_v4_8": e_uv4, "eval_unseen_new_8": e_unew,
            "eval_double_unseen_16": e_2x0,
        })
        _atomic_json_dump(history, os.path.join(args.out, "metrics.json"))
        atomic_sync_to_gdrive(args.out, args.gdrive_dir, ["metrics.json", "run_v12.log"])

    T, C = args.rollout_steps, args.chunk_len
    clip_coef = 0.2
    stop_requested = False

    def _handle_sigterm(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[SIGNAL {signum}] Graceful checkpoint & GDrive sync scheduled at end of current update!", flush=True)

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    def _save_latest_ckpt(upd_num: int, elapsed_tot: float, sync_drive: bool = True):
        tmp_ck = rl_ckpt_local + ".tmp"
        torch.save({
            "model": policy.state_dict(),
            "ema_model": ema_policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "critic_warm_opt": critic_warm_opt.state_dict(),
            "upd": upd_num,
            "preset": args.preset,
            "stage_win_ema": stage_win_ema.tolist(),
            "stage_3s_ema": stage_3s_ema.tolist(),
            "stage_kr_ema": stage_kr_ema.tolist(),
            "history": history,
            "best_seen_val_score": best_seen_val_score,
            "elapsed_s": elapsed_tot,
            "warmup_done": warmup_done,
            "hotstart_warm_end_upd": hotstart_warm_end_upd,
            "hotstart_lr_ramp_active": hotstart_lr_ramp_active,
            "hotstart_ppo_step": hotstart_ppo_step,
        }, tmp_ck)
        os.replace(tmp_ck, rl_ckpt_local)
        _atomic_json_dump(history, os.path.join(args.out, "metrics.json"))
        if sync_drive:
            atomic_sync_to_gdrive(args.out, args.gdrive_dir, ["latest_ckpt.pt", "best_policy.pt", "metrics.json", "run_v12.log"])

    def _build_env_cfg(u: int, u_in_warmup: bool) -> tuple[dict, float, float, float, float]:
        d_now = difficulty_schedule(u, max(1, args.updates), args.start_diff)
        vc_n = 0.0
        if args.vc_prob_end > 0 and u > args.vision_coarse_start:
            vc_n = min(
                args.vc_prob_end,
                args.vc_prob_end * (u - args.vision_coarse_start) / max(1, args.vision_coarse_ramp),
            )
        fr = min(1.0, max(0.0, (u - 1 - args.critic_warmup_max)) / max(1, args.updates - args.critic_warmup_max))
        # V12 Fix #1: constant pbrs_scale=0.80 by default (supports custom start->end if explicitly overridden)
        pb_n = args.pbrs_scale_start if u_in_warmup else round(
            args.pbrs_scale_start + (args.pbrs_scale_end - args.pbrs_scale_start) * fr, 4
        )
        cfg = dict(
            difficulty_scale=d_now,
            enable_try2=bool(args.enable_try2),
            multi_trial_k=args.multi_trial_k,
            biased_squad_prob=args.biased_squad_prob,
            vision_coarse_prob=vc_n,
            random_skill_prob=args.random_skill_prob,
            mini_roster_prob=args.mini_roster_prob,
            three_star_bonus=args.three_star_bonus,
            low_rarity_sim_prob=args.low_rarity_sim_prob,
            pbrs_scale=pb_n,
            level_tier_dr_prob=args.level_tier_dr_prob,
            remix_prob=remix_prob_eff,
            op_remix_prob=float(args.op_remix_prob),
            eval_e2_30=False,
        )
        return cfg, d_now, vc_n, pb_n, fr

    init_env_cfg, _, _, _, _ = _build_env_cfg(start_upd, not warmup_done)
    env.set_config(**init_env_cfg)
    obs = env.reset(domain_rand=True)
    cur_vc = env.last_vision_coarse.copy()
    op_stat_dr = OpStatDR(N, device=device, jitter=0.12, drop_prob=0.05, enabled=bool(args.op_stat_dr))
    env_sym = torch.randint(0, 4, (N,), device=device, dtype=torch.long) if use_klein4 else None
    use_ping_pong = bool(args.ping_pong) and (envs_per_worker % 2 == 0) and hasattr(env, "step_half_async")
    half_n0 = env.half_n0 if use_ping_pong else N
    half_idx0 = torch.arange(0, half_n0, device=device) if use_ping_pong else None
    half_idx1 = torch.arange(half_n0, N, device=device) if use_ping_pong else None
    half_ar0 = torch.arange(half_n0, device=device) if use_ping_pong else None
    half_ar1 = torch.arange(N - half_n0, device=device) if use_ping_pong else None

    h_mem = policy.init_memory(N, device)
    h_anc = policy.init_memory(N, device) if bc_anchor is not None else None
    h_ema = policy.init_memory(N, device)
    ema_kl_started = False
    ep_rets = np.zeros(N, dtype=np.float32)
    recent_wins, recent_3s, recent_kr, recent_rets, recent_t2_wins = [], [], [], [], []
    t_start = time.time()

    use_async_appo = bool(args.async_appo)
    vtrace_sub_bs = resolve_vtrace_sub_bs(N, mb_chunks, device)
    async_pipe: AsyncRolloutPipeline | None = None
    buf_obs_gpu = None
    buf_clean_squad_gpu = None
    buf_h_all_gpu = None

    if use_async_appo:
        print(
            f"V12 ASYNC APPO: enabled (1-step overlap + V-trace rho_bar={args.vtrace_rho_bar:.2f} "
            f"c_bar={args.vtrace_c_bar:.2f} sub_bs={vtrace_sub_bs} "
            f"shadow_dtype={amp_dtype if (use_amp and amp_dtype == torch.bfloat16) else torch.float32})",
            flush=True,
        )
        if start_upd <= args.updates:
            async_pipe = AsyncRolloutPipeline(
                policy=policy,
                env=env,
                pair_bias_table=pair_bias_table,
                T=T,
                device=device,
                amp_dtype=amp_dtype,
                obs_buf_dtype=obs_buf_dtype,
                use_amp=use_amp,
                op_stat_dr=op_stat_dr,
                use_klein4=use_klein4,
                klein4_meta_gpu=klein4_meta_gpu,
                use_ping_pong=use_ping_pong,
                n_train_stages=len(train_stages),
                stage_win_ema=stage_win_ema,
                stage_3s_ema=stage_3s_ema,
                stage_kr_ema=stage_kr_ema,
                frontier_weights_fn=compute_frontier_stage_weights,
                initial_obs=obs,
                initial_cur_vc=cur_vc,
            )
    else:
        buf_obs_gpu = {
            "grid": torch.empty((T, N, GRID_CH, H_PAD, W_PAD), device=device, dtype=obs_buf_dtype),
            "squad": torch.empty((T, N, N_SLOTS, SQUAD_DIM), device=device, dtype=obs_buf_dtype),
            "global": torch.empty((T, N, GLOBAL_DIM), device=device, dtype=obs_buf_dtype),
            "entities": torch.empty((T, N, N_ENTITIES, ENTITY_DIM), device=device, dtype=obs_buf_dtype),
            "entity_tiles": torch.empty((T, N, N_ENTITIES), device=device, dtype=torch.int16),
            "events": torch.empty((T, N, N_EVENTS, EVENT_DIM), device=device, dtype=obs_buf_dtype),
            "event_tiles": torch.empty((T, N, N_EVENTS), device=device, dtype=torch.int16),
            "squad_tiles": torch.empty((T, N, N_SLOTS), device=device, dtype=torch.int16),
            "range_grid": torch.empty((T, N, N_SLOTS, RANGE_CH, RANGE_H, RANGE_W), device=device, dtype=torch.uint8),
            "mask_type": torch.empty((T, N, 4), device=device, dtype=obs_buf_dtype),
            "mask_slot": torch.empty((T, N, 4, N_SLOTS), device=device, dtype=obs_buf_dtype),
            "mask_tile": torch.empty((T, N, N_SLOTS, TILES_PAD), device=device, dtype=obs_buf_dtype),
            "dir_bias": torch.empty((T, N, TILES_PAD, 4, DIR_GEOM_DIMS), device=device, dtype=torch.uint8),
            "priv_obs": torch.empty((T, N, PRIV_DIM), device=device, dtype=obs_buf_dtype),
            "stage_idx": torch.empty((T, N), device=device, dtype=torch.int32),
        }
        buf_clean_squad_gpu = torch.empty((T, N, N_SLOTS, SQUAD_DIM), device=device, dtype=obs_buf_dtype)
        buf_h_all_gpu = torch.empty((T, N, policy.n_latents, policy.d_model), device=device, dtype=obs_buf_dtype if use_amp else torch.float32)
        buf_act_gpu = torch.empty((T, N, 4), device=device, dtype=torch.long)
        buf_logp_gpu = torch.empty((T, N), device=device, dtype=torch.float32)
        buf_val_gpu = torch.empty((T, N), device=device, dtype=torch.float32)
        buf_vobs_mean_gpu = torch.empty((T, N), device=device, dtype=torch.float32)
        buf_vobs_std_gpu = torch.empty((T, N), device=device, dtype=torch.float32)
        gpu_env_arange = torch.arange(N, device=device)

        buf_rew_np = np.empty((T, N), dtype=np.float32)
        buf_done_np = np.empty((T, N), dtype=np.float32)
        buf_op_died_np = np.empty((T, N), dtype=np.float32)
        buf_leaked_np = np.empty((T, N), dtype=np.float32)
        buf_ep_win_np = np.zeros((T, N), dtype=np.float32)
        buf_ep_leaked_np = np.zeros((T, N), dtype=np.float32)
        buf_ep_kr_np = np.zeros((T, N), dtype=np.float32)
        buf_stage_idx_np = np.zeros((T, N), dtype=np.int32)
        buf_is_try2_np = np.zeros((T, N), dtype=np.int32)
        buf_3s_done_np = np.zeros((T, N), dtype=np.float32)
        buf_vc_np = np.zeros((T, N), dtype=np.float32)

    lr_floor = float(args.lr_floor)
    last_upd_done = start_upd - 1
    policy_ver = 0

    def to_chunks_gpu(x: torch.Tensor) -> torch.Tensor:
        sh = x.shape
        return x.reshape(n_chunks_per_env, C, N, *sh[2:]).transpose(0, 1).reshape(C, total_chunks, *sh[2:]).contiguous()

    try:
        if async_pipe is not None:
            async_pipe.start_prefetch(
                start_upd,
                policy_ver,
                init_env_cfg,
                use_frontier_weights=(start_upd >= 3 and (use_resume or float(stage_win_ema.max()) > 0.0)),
            )

        for upd in range(start_upd, args.updates + 1):
            t_upd0 = time.perf_counter()
            in_warmup = not warmup_done
            cur_env_cfg, diff_now, vc_now, pbrs_now, frac = _build_env_cfg(upd, in_warmup)

            # V12 Fix #4: lr_floor = 0.25 so Stage 1 stays active through 240-400 updates
            lr_scale = lr_floor + (1.0 - lr_floor) * 0.5 * (1.0 + np.cos(np.pi * frac))
            actor_lr_ramp = 1.0
            if not in_warmup:
                if hotstart_lr_ramp_active:
                    actor_lr_ramp = HOTSTART_LR_RAMP[min(hotstart_ppo_step, len(HOTSTART_LR_RAMP) - 1)]
                optimizer.param_groups[0]["lr"] = args.lr * 1.5 * lr_scale
                optimizer.param_groups[1]["lr"] = args.lr * lr_scale * actor_lr_ramp
                optimizer.param_groups[2]["lr"] = args.lr * 0.5 * lr_scale * actor_lr_ramp
                optimizer.param_groups[3]["lr"] = args.lr * 2.0 * lr_scale * actor_lr_ramp

            ent_coef = 0.008 + (0.002 - 0.008) * frac
            # V12 Fix #3: keep fw_coef = 0.15 throughout Stage 1 (do NOT slash 3x at upd 80!)
            fw_coef = float(args.fw_coef)
            aux_coef = 0.08 + (0.02 - 0.08) * frac
            tile_aux_coef = 0.05 + (0.01 - 0.05) * frac
            op_aux_coef = 0.05 + (0.01 - 0.05) * frac

            # V12 Fix #2: fixed BC KL floor (default 0.008) — NEVER delete bc_anchor while kl_bc_floor > 0!
            if bc_anchor is not None:
                if upd < args.kl_bc_zero_upd:
                    bc_frac = max(0.0, min(1.0, (upd - args.critic_warmup_max) / max(1, args.kl_bc_zero_upd - args.critic_warmup_max)))
                    kl_bc_coef = args.kl_bc_start + (args.kl_bc_floor - args.kl_bc_start) * bc_frac
                    kl_ema_coef = 0.0
                else:
                    kl_bc_coef = float(args.kl_bc_floor)
                    kl_ema_coef = float(args.kl_ema)
                    if not ema_kl_started:
                        h_ema.zero_()
                        ema_kl_started = True
                    if kl_bc_coef <= 1e-8:
                        bc_anchor = None
                        h_anc = None
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
            else:
                kl_bc_coef = 0.0
                kl_ema_coef = float(args.kl_ema)

            overlap_wait_s = 0.0
            t_vtrace = 0.0
            vtrace_stats = {"beh_kl": 0.0, "beh_kl_schulman": 0.0, "clip_rho_frac": 0.0, "ratio_mean": 1.0}
            exit_info = None

            if use_async_appo:
                slot, overlap_wait_s = async_pipe.acquire_ready_slot()
                t_roll = slot.t_roll
                if slot.stage_win_ema_snap is not None:
                    stage_win_ema[:] = slot.stage_win_ema_snap
                    stage_3s_ema[:] = slot.stage_3s_ema_snap
                    stage_kr_ema[:] = slot.stage_kr_ema_snap
                for w_i, ts_i, kr_i, ret_i, is_t2_i in slot.ep_records:
                    recent_wins.append(w_i)
                    recent_3s.append(ts_i)
                    recent_kr.append(kr_i)
                    recent_rets.append(ret_i)
                    if is_t2_i:
                        recent_t2_wins.append(w_i)

                if (not in_warmup) and args.exit_every > 0 and (upd % args.exit_every == 0) and slot.diff_now >= 0.85:
                    exit_info = run_online_frontier_exit_to_sil(
                        eval_seen_env, policy, sil_buf, train_stages, stage_3s_ema, stage_kr_ema,
                        stage_to_global_sym0, device, amp_dtype, chunk_len=C, gamma=args.gamma,
                        k_rollouts=4, temperature=0.45, seed_offset=upd,
                    )

                if upd < args.updates and not stop_requested:
                    if in_warmup:
                        nxt_in_warmup = not (
                            (hotstart_warm_end_upd > 0 and upd >= hotstart_warm_end_upd)
                            or (hotstart_warm_end_upd == 0 and upd >= args.critic_warmup_max)
                        )
                    else:
                        nxt_in_warmup = False
                    nxt_env_cfg, _, _, _, _ = _build_env_cfg(upd + 1, nxt_in_warmup)
                    async_pipe.start_prefetch(
                        upd + 1,
                        policy_ver,
                        nxt_env_cfg,
                        use_frontier_weights=(upd + 1 >= 3),
                    )

                cur_buf_obs = slot.buf_obs
                cur_buf_clean_squad = slot.buf_clean_squad
                cur_buf_h_all = slot.buf_h_all
                cur_buf_act = slot.buf_act
                cur_buf_logp = slot.buf_logp
                cur_buf_val = slot.buf_val
                cur_buf_vobs_mean = slot.buf_vobs_mean
                cur_buf_vobs_std = slot.buf_vobs_std
                cur_next_val = slot.next_val
                cur_rew_np = slot.buf_rew_np
                cur_done_np = slot.buf_done_np
                cur_op_died_np = slot.buf_op_died_np
                cur_leaked_np = slot.buf_leaked_np
                cur_ep_win_np = slot.buf_ep_win_np
                cur_ep_leaked_np = slot.buf_ep_leaked_np
                cur_ep_kr_np = slot.buf_ep_kr_np
                cur_stage_idx_np = slot.buf_stage_idx_np
                cur_is_try2_np = slot.buf_is_try2_np
                cur_3s_done_np = slot.buf_3s_done_np
                cur_vc_np = slot.buf_vc_np
                slot_diff_now = slot.diff_now
                lag_steps = policy_ver - slot.policy_ver
            else:
                env.set_config(**cur_env_cfg)
                buf_3s_done_np.fill(0.0)
                buf_ep_win_np.fill(0.0)
                buf_ep_leaked_np.fill(0.0)
                buf_ep_kr_np.fill(0.0)

                def _process_step_results(t_idx: int, s_lo: int, s_hi: int, rew_s, dones_s, infos_s, h_next_s: torch.Tensor):
                    cur_vc[s_lo:s_hi] = infos_s["vision_coarse"]
                    buf_rew_np[t_idx, s_lo:s_hi] = rew_s
                    buf_done_np[t_idx, s_lo:s_hi] = dones_s.astype(np.float32)
                    buf_op_died_np[t_idx, s_lo:s_hi] = (infos_s["op_died"] > 0.5).astype(np.float32)
                    buf_leaked_np[t_idx, s_lo:s_hi] = (infos_s["leaked"] > 0.5).astype(np.float32)
                    buf_stage_idx_np[t_idx, s_lo:s_hi] = infos_s["stage_idx"]
                    buf_is_try2_np[t_idx, s_lo:s_hi] = infos_s["is_try2"].astype(np.int32)

                    done_t_gpu = torch.from_numpy(buf_done_np[t_idx, s_lo:s_hi]).to(device=device, dtype=torch.float32, non_blocking=True)
                    h_mem[s_lo:s_hi].copy_(h_next_s * (1.0 - done_t_gpu).view(s_hi - s_lo, 1, 1))
                    d_local = torch.nonzero(done_t_gpu > 0.5, as_tuple=False).squeeze(-1)
                    if d_local.numel() > 0:
                        d_global = d_local + s_lo
                        op_stat_dr.reset_env_indices(d_global)
                        if use_klein4:
                            env_sym.index_copy_(0, d_global, torch.randint(0, 4, (d_global.numel(),), device=device, dtype=torch.long))

                    ep_rets[s_lo:s_hi] += rew_s
                    for li_d in np.flatnonzero(dones_s):
                        g_i = s_lo + int(li_d)
                        si = int(infos_s["stage_idx"][li_d])
                        w_i = float(infos_s["win"][li_d])
                        ts = float(infos_s["three_star"][li_d])
                        kr_i = float(infos_s["kills_ratio"][li_d])
                        leaks_i = float(infos_s["leaks"][li_d])
                        is_t2 = bool(infos_s["is_try2"][li_d])
                        is_bal = bool(infos_s["is_balanced"][li_d])
                        buf_3s_done_np[t_idx, g_i] = ts
                        buf_ep_win_np[t_idx, g_i] = w_i
                        buf_ep_leaked_np[t_idx, g_i] = 1.0 if leaks_i > 0.5 else 0.0
                        buf_ep_kr_np[t_idx, g_i] = kr_i
                        if is_bal and (not is_t2) and 0 <= si < len(stage_3s_ema):
                            stage_win_ema[si] = 0.85 * stage_win_ema[si] + 0.15 * w_i
                            stage_3s_ema[si] = 0.85 * stage_3s_ema[si] + 0.15 * ts
                            stage_kr_ema[si] = 0.85 * stage_kr_ema[si] + 0.15 * kr_i
                        recent_wins.append(w_i)
                        recent_3s.append(ts)
                        recent_kr.append(kr_i)
                        recent_rets.append(float(ep_rets[g_i]))
                        if is_t2:
                            recent_t2_wins.append(w_i)
                        ep_rets[g_i] = 0.0

                def _infer_slice(t_idx: int, obs_slice: dict, s_lo: int, s_hi: int, env_idx_t: torch.Tensor | None, ar_t: torch.Tensor):
                    buf_h_all_gpu[t_idx, s_lo:s_hi].copy_(h_mem[s_lo:s_hi])
                    obs_t = obs_to_torch(obs_slice, device, float_dtype=obs_buf_dtype)
                    raw_si = obs_t["stage_idx"]
                    if use_klein4:
                        sym_s = env_sym[s_lo:s_hi]
                        obs_t = apply_klein4_obs_torch(obs_t, sym_s, klein4_meta_gpu[0], klein4_meta_gpu[1], klein4_meta_gpu[2])
                    buf_clean_squad_gpu[t_idx, s_lo:s_hi].copy_(obs_t["squad"])
                    obs_t["squad"] = op_stat_dr.apply(obs_t["squad"], env_indices=env_idx_t)
                    act, logp, val, h_next_s, vobs_m, vobs_s = policy.act_step(obs_t, h_mem=h_mem[s_lo:s_hi], return_v_obs=True)

                    for k, v in obs_t.items():
                        if k == "dir_bias":
                            chosen_db = v[ar_t, act[:, 1].clamp(0, N_SLOTS - 1)]
                            buf_obs_gpu[k][t_idx, s_lo:s_hi].copy_(chosen_db)
                        else:
                            buf_obs_gpu[k][t_idx, s_lo:s_hi].copy_(v)
                    buf_act_gpu[t_idx, s_lo:s_hi].copy_(act)
                    buf_logp_gpu[t_idx, s_lo:s_hi].copy_(logp)
                    buf_val_gpu[t_idx, s_lo:s_hi].copy_(val)
                    buf_vobs_mean_gpu[t_idx, s_lo:s_hi].copy_(vobs_m)
                    buf_vobs_std_gpu[t_idx, s_lo:s_hi].copy_(vobs_s)
                    buf_vc_np[t_idx, s_lo:s_hi] = cur_vc[s_lo:s_hi]

                    act_env = apply_klein4_act_torch(act, env_sym[s_lo:s_hi], klein4_meta_gpu[1], klein4_meta_gpu[2], stage_idx=raw_si) if use_klein4 else act
                    return act_env.cpu().numpy(), h_next_s

                t_r0 = time.time()
                policy.eval()
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    if use_ping_pong:
                        obs_h0 = env.get_obs_half(0)
                        obs_h1 = env.get_obs_half(1)
                        act_h0_np, h_next_0 = _infer_slice(0, obs_h0, 0, half_n0, half_idx0, half_ar0)
                        env.step_half_async(0, act_h0_np, auto_reset=True, domain_rand=True)
                        act_h1_np, h_next_1 = _infer_slice(0, obs_h1, half_n0, N, half_idx1, half_ar1)
                        obs_h0, rew_h0, dones_h0, infos_h0 = env.step_half_wait(0)
                        env.step_half_async(1, act_h1_np, auto_reset=True, domain_rand=True)
                        _process_step_results(0, 0, half_n0, rew_h0, dones_h0, infos_h0, h_next_0)

                        for t in range(1, T):
                            act_h0_np, h_next_0 = _infer_slice(t, obs_h0, 0, half_n0, half_idx0, half_ar0)
                            obs_h1, rew_h1, dones_h1, infos_h1 = env.step_half_wait(1)
                            env.step_half_async(0, act_h0_np, auto_reset=True, domain_rand=True)
                            _process_step_results(t - 1, half_n0, N, rew_h1, dones_h1, infos_h1, h_next_1)

                            act_h1_np, h_next_1 = _infer_slice(t, obs_h1, half_n0, N, half_idx1, half_ar1)
                            obs_h0, rew_h0, dones_h0, infos_h0 = env.step_half_wait(0)
                            env.step_half_async(1, act_h1_np, auto_reset=True, domain_rand=True)
                            _process_step_results(t, 0, half_n0, rew_h0, dones_h0, infos_h0, h_next_0)

                        obs_h1, rew_h1, dones_h1, infos_h1 = env.step_half_wait(1)
                        _process_step_results(T - 1, half_n0, N, rew_h1, dones_h1, infos_h1, h_next_1)
                        obs = env._obs_bufs
                    else:
                        for t in range(T):
                            act_np, h_next = _infer_slice(t, obs, 0, N, None, gpu_env_arange)
                            obs, rew, dones, infos = env.step(act_np, auto_reset=True, domain_rand=True)
                            _process_step_results(t, 0, N, rew, dones, infos, h_next)

                    next_obs_t = obs_to_torch(obs, device, float_dtype=obs_buf_dtype)
                    if use_klein4:
                        next_obs_t = apply_klein4_obs_torch(next_obs_t, env_sym, klein4_meta_gpu[0], klein4_meta_gpu[1], klein4_meta_gpu[2])
                    next_obs_t["squad"] = op_stat_dr.apply(next_obs_t["squad"])
                    next_val_gpu = policy.act_step(next_obs_t, h_mem=h_mem)[2].float()
                t_roll = time.time() - t_r0

                if upd >= 3:
                    frontier_w = compute_frontier_stage_weights(stage_win_ema, stage_3s_ema, stage_kr_ema)
                    env.set_stage_weights(frontier_w.tolist())

                cur_buf_obs = buf_obs_gpu
                cur_buf_clean_squad = buf_clean_squad_gpu
                cur_buf_h_all = buf_h_all_gpu
                cur_buf_act = buf_act_gpu
                cur_buf_logp = buf_logp_gpu
                cur_buf_val = buf_val_gpu
                cur_buf_vobs_mean = buf_vobs_mean_gpu
                cur_buf_vobs_std = buf_vobs_std_gpu
                cur_next_val = next_val_gpu
                cur_rew_np = buf_rew_np
                cur_done_np = buf_done_np
                cur_op_died_np = buf_op_died_np
                cur_leaked_np = buf_leaked_np
                cur_ep_win_np = buf_ep_win_np
                cur_ep_leaked_np = buf_ep_leaked_np
                cur_ep_kr_np = buf_ep_kr_np
                cur_stage_idx_np = buf_stage_idx_np
                cur_is_try2_np = buf_is_try2_np
                cur_3s_done_np = buf_3s_done_np
                cur_vc_np = buf_vc_np
                slot_diff_now = diff_now
                lag_steps = 0

            t_o0 = time.perf_counter()
            buf_rew_gpu = torch.from_numpy(cur_rew_np).to(device=device, non_blocking=True)
            buf_done_gpu = torch.from_numpy(cur_done_np).to(device=device, non_blocking=True)
            buf_op_died_gpu = torch.from_numpy(cur_op_died_np).to(device=device, non_blocking=True)
            buf_leaked_gpu = torch.from_numpy(cur_leaked_np).to(device=device, non_blocking=True)
            buf_ep_win_gpu = torch.from_numpy(cur_ep_win_np).to(device=device, non_blocking=True)
            buf_ep_leaked_gpu = torch.from_numpy(cur_ep_leaked_np).to(device=device, non_blocking=True)
            buf_ep_kr_gpu = torch.from_numpy(cur_ep_kr_np).to(device=device, non_blocking=True)
            buf_vc_gpu = torch.from_numpy(cur_vc_np).to(device=device, non_blocking=True)

            chk_obs = {k: to_chunks_gpu(v) for k, v in cur_buf_obs.items()}
            chk_act = to_chunks_gpu(cur_buf_act)
            chk_done = to_chunks_gpu(buf_done_gpu)
            chk_h_init = cur_buf_h_all[0::C].reshape(total_chunks, policy.n_latents, policy.d_model).float().contiguous()

            if use_async_appo and lag_steps > 0:
                t_vt0 = time.perf_counter()
                logp_cur_gpu, v_cur_gpu, next_val_cur_gpu = eval_current_policy_logp_val(
                    policy=policy,
                    chk_obs=chk_obs,
                    chk_act=chk_act,
                    chk_done=chk_done,
                    chk_h_init=chk_h_init,
                    next_obs=slot.next_obs,
                    next_h_mem=slot.next_h_mem,
                    n_chunks_per_env=n_chunks_per_env,
                    N=N,
                    sub_bs=vtrace_sub_bs,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                )
                adv_gpu, returns_gpu, risk_tgt_gpu, risk_mask_gpu, aux_slow_tgt_gpu, aux_slow_mask_gpu, vtrace_stats = (
                    compute_vtrace_gae_risk_and_slow_aux_gpu(
                        buf_rew_gpu, v_cur_gpu, buf_done_gpu, buf_op_died_gpu, buf_leaked_gpu,
                        buf_ep_win_gpu, buf_ep_leaked_gpu, buf_ep_kr_gpu, next_val_cur_gpu,
                        logp_cur=logp_cur_gpu, buf_logp_beh=cur_buf_logp,
                        gamma=args.gamma, gae_lambda=args.gae_lambda, horizon_tail=10,
                        rho_bar=args.vtrace_rho_bar, c_bar=args.vtrace_c_bar,
                    )
                )
                chk_logp = to_chunks_gpu(logp_cur_gpu)
                val_for_ev = v_cur_gpu
                t_vtrace = time.perf_counter() - t_vt0
            else:
                adv_gpu, returns_gpu, risk_tgt_gpu, risk_mask_gpu, aux_slow_tgt_gpu, aux_slow_mask_gpu = (
                    compute_gae_risk_and_slow_aux_gpu(
                        buf_rew_gpu, cur_buf_val, buf_done_gpu, buf_op_died_gpu, buf_leaked_gpu,
                        buf_ep_win_gpu, buf_ep_leaked_gpu, buf_ep_kr_gpu, cur_next_val,
                        gamma=args.gamma, gae_lambda=args.gae_lambda, horizon_tail=10,
                    )
                )
                chk_logp = to_chunks_gpu(cur_buf_logp)
                val_for_ev = cur_buf_val

            tile_tgt_gpu, tile_mask_gpu, op_tgt_gpu, op_mask_gpu = compute_tile_and_op_aux_targets_gpu(
                cur_buf_obs["grid"], cur_buf_obs["squad"], cur_buf_act, buf_done_gpu, risk_mask_gpu,
                horizon=10, vision_coarse_seq=buf_vc_gpu,
            )

            # Harvest online 3* wins into DualKeySILBufferV12 with CLEAN squad + range_grid + clean Try-1 h_mem!
            if slot_diff_now >= 0.85:
                win_t_arr, win_i_arr = np.nonzero(cur_3s_done_np > 0.5)
                for t_end, i in zip(win_t_arr.tolist(), win_i_arr.tolist()):
                    prev_d = np.flatnonzero(cur_done_np[:t_end, i] > 0.5)
                    t0_ep = int(prev_d[-1] + 1) if len(prev_d) else 0
                    if t_end - t0_ep + 1 >= C:
                        si = int(cur_stage_idx_np[t_end, i])
                        si_key = (500 + (si % 48)) if si >= len(train_stages) else si
                        gsi = int(cur_buf_obs["stage_idx"][t_end, i].item())
                        t2_flag = int(cur_is_try2_np[t_end, i])
                        ep_obs = {k: v[t0_ep : t_end + 1, i] for k, v in cur_buf_obs.items() if k != "stage_idx"}
                        ep_obs["squad"] = cur_buf_clean_squad[t0_ep : t_end + 1, i]
                        ep_act = cur_buf_act[t0_ep : t_end + 1, i]
                        ep_done = buf_done_gpu[t0_ep : t_end + 1, i]
                        ep_ret = returns_gpu[t0_ep : t_end + 1, i]
                        ep_h = cur_buf_h_all[t0_ep : t_end + 1, i]
                        sil_buf.add_episode_chunks(
                            si_key, t2_flag, ep_obs, ep_act, ep_done, ep_ret, ep_h,
                            global_stage_idx=gsi, is_bc=False, sample_weight=1.0,
                        )
                        if t2_flag == 1 and (len(prev_d) > 0 or float(ep_obs["global"][0, 5].item()) < 0.05):
                            hs_obs = make_hindsight_try1_obs(ep_obs)
                            hs_h = recompute_clean_h_mem(policy, hs_obs, gsi, device, amp_dtype)
                            sil_buf.add_episode_chunks(
                                si_key, 0, hs_obs, ep_act, ep_done, ep_ret, hs_h,
                                global_stage_idx=gsi, is_bc=False, sample_weight=0.5,
                            )

            if (not use_async_appo) and (not in_warmup) and args.exit_every > 0 and (upd % args.exit_every == 0) and diff_now >= 0.85:
                exit_info = run_online_frontier_exit_to_sil(
                    eval_seen_env, policy, sil_buf, train_stages, stage_3s_ema, stage_kr_ema,
                    stage_to_global_sym0, device, amp_dtype, chunk_len=C, gamma=args.gamma,
                    k_rollouts=4, temperature=0.45, seed_offset=upd,
                )

            # V12 Fix #2: evict excess BC strictly respecting `min_bc_chunks` floor!
            if upd >= args.bc_evict_upd:
                sil_buf.evict_bc_excess(max_bc_frac=0.20, min_bc_chunks=args.sil_min_bc_chunks)

            chk_adv = to_chunks_gpu(adv_gpu)
            chk_ret = to_chunks_gpu(returns_gpu)
            chk_risk = to_chunks_gpu(risk_tgt_gpu)
            chk_risk_mask = to_chunks_gpu(risk_mask_gpu)
            chk_aux_slow_tgt = to_chunks_gpu(aux_slow_tgt_gpu)
            chk_aux_slow_mask = to_chunks_gpu(aux_slow_mask_gpu)
            chk_tile_tgt = to_chunks_gpu(tile_tgt_gpu)
            chk_tile_mask = to_chunks_gpu(tile_mask_gpu)
            chk_op_tgt = to_chunks_gpu(op_tgt_gpu)
            chk_op_mask = to_chunks_gpu(op_mask_gpu)

            def _compute_anchor_logits(anchor_model: CommanderV12Policy, h_state: torch.Tensor):
                a5_l_all, sl_l_all, td_l_all = [], [], []
                sub_bs = vtrace_sub_bs
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    for ci in range(n_chunks_per_env):
                        s_c = ci * N
                        a5_p, sl_p, td_p, hn_p = [], [], [], []
                        for off_e in range(0, N, sub_bs):
                            end_e = min(N, off_e + sub_bs)
                            mo = {k: v[:, s_c + off_e : s_c + end_e] for k, v in chk_obs.items()}
                            a5_l, sl_l, td_l, h_sub = anchor_model.anchor_logits_chunk(
                                mo, chk_act[:, s_c + off_e : s_c + end_e], chk_done[:, s_c + off_e : s_c + end_e],
                                h_state[off_e:end_e],
                            )
                            a5_p.append(a5_l.float())
                            sl_p.append(sl_l.float())
                            td_p.append(td_l.float())
                            hn_p.append(h_sub)
                        h_state = torch.cat(hn_p, dim=0)
                        a5_l_all.append(torch.cat(a5_p, dim=1))
                        sl_l_all.append(torch.cat(sl_p, dim=1))
                        td_l_all.append(torch.cat(td_p, dim=1))
                return torch.cat(a5_l_all, dim=1), torch.cat(sl_l_all, dim=1), torch.cat(td_l_all, dim=1), h_state

            chk_anc_a5 = chk_anc_sl = chk_anc_td = None
            if not in_warmup and bc_anchor is not None and kl_bc_coef > 1e-6:
                chk_anc_a5, chk_anc_sl, chk_anc_td, h_anc = _compute_anchor_logits(bc_anchor, h_anc)

            chk_ema_a5 = chk_ema_sl = chk_ema_td = None
            if not in_warmup and kl_ema_coef > 1e-6:
                chk_ema_a5, chk_ema_sl, chk_ema_td, h_ema = _compute_anchor_logits(ema_policy, h_ema)

            for p_ar in actor_side_params:
                p_ar.requires_grad_(not in_warmup)
            active_opt = critic_warm_opt if in_warmup else optimizer

            policy.train()
            vl_sum = torch.zeros((), device=device)
            vobs_sum = torch.zeros((), device=device)
            kl_sum = torch.zeros((), device=device)
            af_sum = torch.zeros((), device=device)
            as_sum = torch.zeros((), device=device)
            ta_sum = torch.zeros((), device=device)
            oa_sum = torch.zeros((), device=device)
            n_macro_done = 0
            stop_early = False

            for _ in range(args.epochs):
                if stop_early:
                    break
                perm_gpu = torch.randperm(total_chunks, device=device)
                ep_kl_sum = torch.zeros((), device=device)
                ep_macro_cnt = 0
                for start in range(0, total_chunks, macro_chunks):
                    macro_mb = perm_gpu[start : start + macro_chunks]
                    m_out = ppo_macro_batch_step_v12(
                        policy=policy, active_opt=active_opt, scaler=scaler,
                        actor_clip_params=actor_side_params, critic_clip_params=critic_params,
                        chk_obs=chk_obs, chk_act=chk_act, chk_logp=chk_logp, chk_adv=chk_adv,
                        chk_ret=chk_ret, chk_done=chk_done, chk_risk=chk_risk, chk_risk_mask=chk_risk_mask,
                        chk_aux_slow_tgt=chk_aux_slow_tgt, chk_aux_slow_mask=chk_aux_slow_mask,
                        chk_tile_tgt=chk_tile_tgt, chk_tile_mask=chk_tile_mask,
                        chk_op_tgt=chk_op_tgt, chk_op_mask=chk_op_mask,
                        chk_h_init=chk_h_init, macro_mb=macro_mb, mb_chunks=mb_chunks, grad_accum=grad_accum,
                        in_warmup=in_warmup, clip_coef=clip_coef, ent_coef=ent_coef,
                        fw_coef=fw_coef, aux_coef=aux_coef, tile_aux_coef=tile_aux_coef, op_aux_coef=op_aux_coef,
                        kl_bc_coef=kl_bc_coef, kl_ema_coef=kl_ema_coef, moe_bias_rate=args.moe_bias_rate,
                        chk_anc_a5=chk_anc_a5, chk_anc_sl=chk_anc_sl, chk_anc_td=chk_anc_td,
                        chk_ema_a5=chk_ema_a5, chk_ema_sl=chk_ema_sl, chk_ema_td=chk_ema_td,
                        use_amp=use_amp, amp_dtype=amp_dtype, klein4_div=4 if use_klein4 else 1,
                    )
                    with torch.no_grad():
                        vl_sum += m_out["v_loss"]
                        vobs_sum += m_out["v_obs_loss"]
                        kl_sum += m_out["kl"]
                        ep_kl_sum += m_out["kl"]
                        af_sum += m_out["aux_fast"]
                        as_sum += m_out["aux_slow"]
                        ta_sum += m_out["tile_aux"]
                        oa_sum += m_out["op_aux"]
                        n_macro_done += 1
                        ep_macro_cnt += 1

                if not in_warmup and args.target_kl > 0 and ep_macro_cnt > 0:
                    if (ep_kl_sum / ep_macro_cnt).item() > args.target_kl * 1.5:
                        stop_early = True

            if not in_warmup:
                update_ema_policy(ema_policy, policy, tau=args.ema_tau)

            del chk_obs, chk_anc_a5, chk_anc_sl, chk_anc_td, chk_ema_a5, chk_ema_sl, chk_ema_td
            del chk_act, chk_logp, chk_adv, chk_ret, chk_done, chk_risk, chk_risk_mask
            del chk_aux_slow_tgt, chk_aux_slow_mask, chk_tile_tgt, chk_tile_mask, chk_op_tgt, chk_op_mask, chk_h_init

            if not in_warmup and not stop_early and args.sil_steps > 0 and sil_buf.can_sample(min_chunks=max(16, macro_chunks)):
                min_bc_p = 0.05 if sil_buf.min_bc_chunks > 0 else 0.0
                for _ in range(args.sil_steps):
                    s_obs, s_act, s_done, s_ret, s_h, s_w = sil_buf.sample_batch(
                        macro_chunks, device, obs_dtype=obs_buf_dtype, min_bc_draw_prob=min_bc_p
                    )
                    sil_macro_batch_step_v12(
                        policy=policy, optimizer=optimizer, scaler=scaler,
                        actor_clip_params=actor_side_params, critic_clip_params=critic_params,
                        s_obs_full=s_obs, s_act_full=s_act, s_done_full=s_done, s_ret_full=s_ret, s_h_full=s_h,
                        s_weight_full=s_w, mb_chunks=mb_chunks, grad_accum=grad_accum,
                        use_amp=use_amp, amp_dtype=amp_dtype, sil_pg_coef=args.sil_pg_coef,
                    )

            policy_ver += 1
            if (not in_warmup) and hotstart_lr_ramp_active:
                hotstart_ppo_step += 1
                if hotstart_ppo_step >= len(HOTSTART_LR_RAMP):
                    hotstart_lr_ramp_active = False

            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
            t_opt = time.perf_counter() - t_o0
            wall_upd_s = time.perf_counter() - t_upd0
            last_upd_done = upd

            with torch.no_grad():
                y_var = returns_gpu.var().item()
                ev_priv = float(1.0 - (returns_gpu - val_for_ev).var().item() / (y_var + 1e-8)) if y_var > 1e-8 else 0.0
                rmse_priv = float(torch.sqrt(((returns_gpu - val_for_ev) ** 2).mean()).item())
                ev_obs = float(1.0 - (returns_gpu - cur_buf_vobs_mean).var().item() / (y_var + 1e-8)) if y_var > 1e-8 else 0.0
                vobs_lcb = cur_buf_vobs_mean - args.lcb_beta * cur_buf_vobs_std
                lcb_gap = float((val_for_ev - vobs_lcb).mean().item())
                vobs_std_mean = float(cur_buf_vobs_std.mean().item())
                slow_cov = float(aux_slow_mask_gpu.mean().item())

                r_np = returns_gpu.detach().float().cpu().numpy().ravel()
                r_p01, r_p50, r_p99 = float(np.percentile(r_np, 1)), float(np.percentile(r_np, 50)), float(np.percentile(r_np, 99))
                pct_out = float(np.mean((r_np < -16.0) | (r_np > 20.0)) * 100.0)

                md = max(1, n_macro_done)
                mean_vl = (vl_sum / md).item()
                mean_kl = (kl_sum / md).item()
                mean_ta = (ta_sum / md).item()
                mean_oa = (oa_sum / md).item()

            if in_warmup:
                if hotstart_warm_end_upd > 0:
                    warm_finished_now = (upd >= hotstart_warm_end_upd)
                else:
                    warm_finished_now = (ev_priv >= 0.78 or upd >= args.critic_warmup_max)
                if warm_finished_now:
                    warmup_done = True
                    for p_ar in actor_params + router_params + ev_gate_params:
                        p_ar.requires_grad_(True)
                    if h_anc is not None:
                        h_anc.zero_()
                    h_ema.zero_()
                    ema_policy.load_state_dict(policy.state_dict())
                    ema_policy.set_pair_bias_table(pair_bias_table)
                    warm_tag = "HOT-START CRITIC WARMUP" if hotstart_warm_end_upd > 0 else "STAGE 1B CRITIC WARMUP"
                    print(
                        f"  >>> {warm_tag} DONE at upd {upd} (V_priv EV={ev_priv:+.3f} RMSE={rmse_priv:.2f} | "
                        f"V_obs EV={ev_obs:+.3f}) -> Entering Stage 1C PPO!",
                        flush=True,
                    )

            should_log = (
                upd % 10 == 0
                or upd == start_upd
                or (in_warmup and upd <= start_upd + 4)
                or (args.updates - start_upd) <= 10
                or exit_info is not None
                or actor_lr_ramp < 1.0
            )
            if should_log:
                rw = float(np.mean(recent_wins[-64:])) if recent_wins else 0.0
                r3 = float(np.mean(recent_3s[-64:])) if recent_3s else 0.0
                rk = float(np.mean(recent_kr[-64:])) if recent_kr else 0.0
                rr = float(np.mean(recent_rets[-64:])) if recent_rets else 0.0
                sps = (T * N) / max(1e-3, wall_upd_s if use_async_appo else (t_roll + t_opt))
                ph = "WARM" if in_warmup else "PPO "
                ex_s = f" ExIt(+{exit_info['wins_3s']}w/+{exit_info['chunks_added']}c)" if exit_info else ""
                lr_s = f" lr_r={actor_lr_ramp:.2f}" if actor_lr_ramp < 1.0 else ""
                sil_st = sil_buf.stats()
                if use_async_appo:
                    time_s = f"sim={t_roll:.1f}s wait={overlap_wait_s:.1f}s vt={t_vtrace:.1f}s opt={t_opt:.1f}s"
                    vt_s = f" beh_kl={vtrace_stats['beh_kl_schulman']:.4f} rho_clip={vtrace_stats['clip_rho_frac']*100:.1f}%"
                else:
                    time_s = f"sim={t_roll:.1f}s opt={t_opt:.1f}s"
                    vt_s = ""
                print(
                    f"[{args.tag}|{ph}] upd {upd:3d}/{args.updates} diff={diff_now:.2f} pbrs={pbrs_now:.2f} | "
                    f"sps={sps:4.0f} ({time_s}) | "
                    f"win={rw*100:5.1f}% 3*={r3*100:5.1f}% kill={rk*100:5.1f}% ret={rr:+6.2f} slowM={slow_cov*100:4.0f}% | "
                    f"R[p01/50/99]={r_p01:+.1f}/{r_p50:+.1f}/{r_p99:+.1f} out={pct_out:.1f}% | "
                    f"Vp(EV={ev_priv:+.2f},R={rmse_priv:.2f}) Vo(EV={ev_obs:+.2f},std={vobs_std_mean:.2f},gap={lcb_gap:+.2f}) | "
                    f"vl={mean_vl:.2f} kl={mean_kl:.4f}{vt_s} ta={mean_ta:.2f} oa={mean_oa:.2f} "
                    f"kbc={kl_bc_coef:.3f} kema={kl_ema_coef:.3f}{lr_s} sil={sil_st['total']}(bc={sil_st['bc_chunks']}/{sil_st['bc_frac']*100:.0f}%){ex_s}",
                    flush=True,
                )

            did_eval = False
            if args.eval_every > 0 and (upd % args.eval_every == 0 or upd == args.updates):
                if async_pipe is not None:
                    async_pipe.pause()
                did_eval = True
                is_final = (upd == args.updates)
                t_ev0 = time.time()
                e_seen, _ = eval_suite_v12(eval_seen_env, policy, device, amp_dtype, probe_seen)
                e_unseen_merged, _ = eval_suite_v12(eval_unseen_seenops, policy, device, amp_dtype, unseen_all)
                e_uv4 = split_eval_suite_metrics(e_unseen_merged, unseen_v4)
                e_unew = split_eval_suite_metrics(e_unseen_merged, unseen_new)
                e_2x0, _ = eval_suite_v12(eval_double_unseen, policy, device, amp_dtype, unseen_all)
                e_2x0_lcb = eval_v_obs_lcb_rerank_v12(
                    eval_double_unseen, policy, device, amp_dtype, unseen_all, k_candidates=4, beta=args.lcb_beta
                )
                e_low = eval_suite_v12(eval_low_rarity, policy, device, amp_dtype, unseen_v4)[0] if eval_low_rarity else None
                e_t2_abl = eval_try2_ablation_v12(eval_unseen_seenops, policy, device, amp_dtype, unseen_all) if args.enable_try2 else None
                e_vc = eval_suite_v12(eval_unseen_seenops, policy, device, amp_dtype, unseen_v4, vision_coarse=True)[0] if args.vc_prob_end > 0 else None

                # V12 Fix #2: evaluate BOTH raw policy AND ema_policy when --eval-ema is enabled!
                raw_val_score = e_seen["avg_return"] + 4.0 * e_seen["win_rate"] + 4.0 * e_seen["three_star_rate"]
                e_seen_ema = e_uv4_ema = e_unew_ema = None
                best_cand_score = raw_val_score
                best_cand_source = "raw"
                best_cand_sd = policy.state_dict()
                if args.eval_ema:
                    e_seen_ema, _ = eval_suite_v12(eval_seen_env, ema_policy, device, amp_dtype, probe_seen)
                    e_unseen_ema, _ = eval_suite_v12(eval_unseen_seenops, ema_policy, device, amp_dtype, unseen_all)
                    e_uv4_ema = split_eval_suite_metrics(e_unseen_ema, unseen_v4)
                    e_unew_ema = split_eval_suite_metrics(e_unseen_ema, unseen_new)
                    ema_val_score = e_seen_ema["avg_return"] + 4.0 * e_seen_ema["win_rate"] + 4.0 * e_seen_ema["three_star_rate"]
                    if ema_val_score > raw_val_score:
                        best_cand_score = ema_val_score
                        best_cand_source = "ema"
                        best_cand_sd = ema_policy.state_dict()

                t_ev = time.time() - t_ev0

                saved_best = False
                if best_cand_score > best_seen_val_score:
                    best_seen_val_score = best_cand_score
                    _atomic_torch_save(best_cand_sd, os.path.join(args.out, "best_policy.pt"))
                    saved_best = True

                elapsed_total = round(prior_elapsed + (time.time() - t_start), 1)
                hist_rec = {
                    "tag": args.tag, "update": upd, "phase": "rl", "diff_scale": diff_now,
                    "pbrs_scale": pbrs_now, "vc_prob": round(vc_now, 3), "op_remix_prob": float(args.op_remix_prob),
                    "slow_mask_cov": round(slow_cov, 3),
                    "steps": upd * T * N, "elapsed_s": elapsed_total, "eval_s": round(t_ev, 1),
                    "vloss": round(mean_vl, 4),
                    "v_priv_ev": round(ev_priv, 3), "v_priv_rmse": round(rmse_priv, 3),
                    "v_obs_ev": round(ev_obs, 3), "v_obs_std": round(vobs_std_mean, 3), "lcb_gap": round(lcb_gap, 3),
                    "ret_quantiles": {"p01": round(r_p01, 2), "p50": round(r_p50, 2), "p99": round(r_p99, 2), "pct_outside": round(pct_out, 2)},
                    "sil_stats": sil_buf.stats(),
                    "best_cand_source": best_cand_source,
                    "saved_best": saved_best,
                    "eval_seen_probe16": e_seen, "eval_unseen_v4_8": e_uv4, "eval_unseen_new_8": e_unew,
                    "eval_double_unseen_16_t1": e_2x0, "eval_double_unseen_16_lcb_k4": e_2x0_lcb,
                    "eval_low_rarity_v4_8": e_low, "eval_try2_ablation_16": e_t2_abl, "eval_vision_coarse_uv4": e_vc,
                }
                if args.eval_ema:
                    hist_rec["eval_ema_seen_probe16"] = e_seen_ema
                    hist_rec["eval_ema_unseen_v4_8"] = e_uv4_ema
                    hist_rec["eval_ema_unseen_new_8"] = e_unew_ema
                if use_async_appo:
                    hist_rec["async_appo"] = {
                        "beh_kl": round(vtrace_stats["beh_kl"], 5),
                        "beh_kl_schulman": round(vtrace_stats["beh_kl_schulman"], 5),
                        "clip_rho_frac": round(vtrace_stats["clip_rho_frac"], 4),
                        "overlap_wait_s": round(overlap_wait_s, 3),
                        "vtrace_s": round(t_vtrace, 3),
                    }
                history.append(hist_rec)
                _save_latest_ckpt(upd, elapsed_total, sync_drive=True)
                if is_final:
                    _atomic_torch_save(policy.state_dict(), os.path.join(args.out, "final_policy.pt"))
                    _atomic_torch_save(ema_policy.state_dict(), os.path.join(args.out, "ema_final_policy.pt"))
                    atomic_sync_to_gdrive(args.out, args.gdrive_dir, ["final_policy.pt", "ema_final_policy.pt", "best_policy.pt", "latest_ckpt.pt", "metrics.json", "run_v12.log"])

                t2_s = f" | TRY2(16): t1={e_t2_abl['try1']['ret']:+.2f} t2={e_t2_abl['try2_real_ev']['ret']:+.2f}({e_t2_abl['try2_real_ev']['win']*100:.0f}%)" if e_t2_abl else ""
                vc_s = f" | VC-UV4: win={e_vc['win_rate']*100:.0f}%" if e_vc else ""
                ema_s = (
                    f" | EMA-SEEN: win={e_seen_ema['win_rate']*100:.0f}% 3*={e_seen_ema['three_star_rate']*100:.0f}% ret={e_seen_ema['avg_return']:+.2f} "
                    f"EMA-UV4: 3*={e_uv4_ema['three_star_rate']*100:.0f}% [pick={best_cand_source}{'*' if saved_best else ''}]"
                    if e_seen_ema is not None else ""
                )
                print(
                    f"  >>> [EVAL {args.tag} upd {upd} in {t_ev:.1f}s] "
                    f"SEEN16: win={e_seen['win_rate']*100:.0f}% 3*={e_seen['three_star_rate']*100:.0f}% ret={e_seen['avg_return']:+.2f} | "
                    f"U-V4: win={e_uv4['win_rate']*100:.0f}% 3*={e_uv4['three_star_rate']*100:.0f}% | "
                    f"U-NEW: win={e_unew['win_rate']*100:.0f}% kr={e_unew['avg_kills_ratio']*100:.1f}% | "
                    f"2x0-16: T1={e_2x0['win_rate']*100:.0f}%({e_2x0['avg_return']:+.2f}) -> "
                    f"LCB-K4={e_2x0_lcb['win_rate']*100:.0f}%({e_2x0_lcb['avg_return']:+.2f},gain={e_2x0_lcb['mean_lcb_gain']:+.3f},std={e_2x0_lcb['mean_vobs_std']:.3f}){t2_s}{vc_s}{ema_s}",
                    flush=True,
                )

            if (not did_eval) and args.save_every > 0 and (upd % args.save_every == 0):
                elapsed_total = round(prior_elapsed + (time.time() - t_start), 1)
                _save_latest_ckpt(upd, elapsed_total, sync_drive=True)
                print(f"  [CKPT] Saved latest_ckpt.pt at upd {upd} (elapsed={elapsed_total:.1f}s)", flush=True)

            if stop_requested:
                if async_pipe is not None:
                    async_pipe.shutdown(ignore_errors=True)
                elapsed_total = round(prior_elapsed + (time.time() - t_start), 1)
                _save_latest_ckpt(last_upd_done, elapsed_total, sync_drive=True)
                print(f"[{args.tag}] Saved emergency checkpoint at upd {last_upd_done} and exiting cleanly.", flush=True)
                break
    finally:
        if async_pipe is not None:
            async_pipe.shutdown(ignore_errors=True)
            del async_pipe

    slot = None
    cur_buf_obs = cur_buf_clean_squad = cur_buf_h_all = None
    cur_buf_act = cur_buf_logp = cur_buf_val = None
    cur_buf_vobs_mean = cur_buf_vobs_std = cur_next_val = None
    if buf_obs_gpu is not None:
        del buf_obs_gpu, buf_clean_squad_gpu, buf_h_all_gpu
    # Free Stage 1 bc_anchor before Stage 1D / Stage 2 to preserve L4 22.5 GB VRAM headroom
    if bc_anchor is not None:
        del bc_anchor
        bc_anchor = None
    h_anc = None
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Restore Stage 1 best_policy.pt (raw/EMA winner) BEFORE Stage 1D / Stage 2 when Stage 1 ran
    if (args.vc_distill_updates > 0 or args.co_train_draft) and (args.updates > 0 or use_resume) and not stop_requested:
        best_pol_path = os.path.join(args.out, "best_policy.pt")
        if os.path.exists(best_pol_path):
            raw_best = torch.load(best_pol_path, map_location=device, weights_only=False)
            sd_best = raw_best["model"] if (isinstance(raw_best, dict) and "model" in raw_best and isinstance(raw_best["model"], dict)) else raw_best
            policy.load_state_dict(strip_orig_mod_prefix(sd_best), strict=True)
            policy.set_pair_bias_table(pair_bias_table)
            ema_policy.load_state_dict(policy.state_dict())
            ema_policy.set_pair_bias_table(pair_bias_table)
            print(
                f"  [POST-STAGE1 INIT] Loaded Stage 1 best_policy.pt (raw/EMA winner) from {best_pol_path} into policy & ema_policy.",
                flush=True,
            )

    # Optional Stage 1D: Clean-Teacher -> Coarse-Student VC KL Distillation
    if args.vc_distill_updates > 0 and not stop_requested:
        vcd_logs = run_vc_distillation_v12(
            policy=policy, env=env, pair_bias_table=pair_bias_table,
            optimizer=optimizer, scaler=scaler, actor_clip_params=actor_side_params,
            device=device, amp_dtype=amp_dtype, obs_buf_dtype=obs_buf_dtype,
            vc_distill_updates=args.vc_distill_updates,
            rollout_steps=args.rollout_steps, chunk_len=args.chunk_len,
            mb_chunks=mb_chunks, klein4_meta_gpu=klein4_meta_gpu,
        )
        history.append({"tag": args.tag, "phase": "stage1d_vc_distill", "logs": vcd_logs})
        _atomic_json_dump(history, os.path.join(args.out, "metrics.json"))

    # --- STAGE 2: FAIR-LADDER-MATCHED DRAFTSKILL V12 BC + PER-SLOT GRPO + CLEAN VAL SELECTION ---
    if args.co_train_draft and not stop_requested:
        draft_logs = run_stage2_draft_grpo_v12(
            policy=policy,
            draft_env=env,
            train_stages=train_stages,
            stage_to_global=stage_to_global_base,
            stage_to_global_sym0=stage_to_global_sym0,
            rarity_map=rarity_map,
            device=device,
            amp_dtype=amp_dtype,
            draft_rl_updates=args.draft_rl_updates,
            group_k=4,
            op_ent_coef=args.draft_op_ent,
            sk_ent_coef=args.draft_sk_ent,
            kl_draft_bc=args.kl_draft_bc,
            draft_bc_epochs=args.draft_bc_epochs,
            stage2_e2_30=args.stage2_e2_30,
            stage2_remix_prob=args.stage2_remix_prob,
            remix_stage_ids=remix_stage_ids,
            pbrs_scale=args.pbrs_scale_end,
            verified_copilots=args.verified_copilots,
            val_env=eval_seen_env,
            val_stages=probe_seen,
            probe_env=eval_unseen_seenops,
            probe_unseen_stages=unseen_all,
            klein4_meta=klein4_meta_gpu,
            restore_env_cfg=dict(
                difficulty_scale=1.0,
                enable_try2=bool(args.enable_try2),
                multi_trial_k=args.multi_trial_k,
                biased_squad_prob=args.biased_squad_prob,
                vision_coarse_prob=args.vc_prob_end,
                random_skill_prob=args.random_skill_prob,
                mini_roster_prob=args.mini_roster_prob,
                three_star_bonus=args.three_star_bonus,
                low_rarity_sim_prob=args.low_rarity_sim_prob,
                pbrs_scale=args.pbrs_scale_end,
                level_tier_dr_prob=args.level_tier_dr_prob,
                remix_prob=remix_prob_eff,
                op_remix_prob=float(args.op_remix_prob),
                eval_e2_30=False,
            ),
            out_dir=args.out,
            gdrive_dir=args.gdrive_dir,
        )
        history.append({"tag": args.tag, "phase": "stage2_draft_grpo", "logs": draft_logs})
        _atomic_json_dump(history, os.path.join(args.out, "metrics.json"))
        atomic_sync_to_gdrive(args.out, args.gdrive_dir, ["metrics.json", "draft_grpo_policy.pt", "run_v12.log"])

        # --- STAGE 3: SAFE CO-EVOLUTION (25% Fair-Ladder Drafted + 75% Random/Remix, No LR Shock, SIL Refresh) ---
        if args.stage3_updates > 0 and not stop_requested:
            s3_logs = run_stage3_combat_finetune_v12(
                policy=policy,
                ema_policy=ema_policy,
                env=env,
                optimizer=optimizer,
                scaler=scaler,
                actor_clip_params=actor_side_params,
                critic_clip_params=critic_params,
                train_stages=train_stages,
                stage_to_global_base=stage_to_global_base,
                rarity_map=rarity_map,
                device=device,
                amp_dtype=amp_dtype,
                obs_buf_dtype=obs_buf_dtype,
                stage3_updates=args.stage3_updates,
                rollout_steps=args.rollout_steps,
                chunk_len=args.chunk_len,
                mb_chunks=mb_chunks,
                grad_accum=grad_accum,
                epochs=args.epochs,
                stage3_lr=args.stage3_lr,
                stage3_lr_end=args.stage3_lr_end,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                kl_ema_coef=args.kl_ema,
                ema_tau=args.ema_tau,
                moe_bias_rate=args.moe_bias_rate,
                klein4_meta_gpu=klein4_meta_gpu,
                use_op_stat_dr=bool(args.op_stat_dr),
                out_dir=args.out,
                gdrive_dir=args.gdrive_dir,
                target_kl=args.target_kl,
                sil_buf=sil_buf if args.sil_steps > 0 else None,
                sil_pg_coef=args.sil_pg_coef,
                fw_coef=args.fw_coef,
            )
            t_ev3 = time.time()
            s3_seen, _ = eval_suite_v12(eval_seen_env, policy, device, amp_dtype, probe_seen)
            s3_unseen_merged, _ = eval_suite_v12(eval_unseen_seenops, policy, device, amp_dtype, unseen_all)
            s3_uv4 = split_eval_suite_metrics(s3_unseen_merged, unseen_v4)
            s3_unew = split_eval_suite_metrics(s3_unseen_merged, unseen_new)
            s3_2x0, _ = eval_suite_v12(eval_double_unseen, policy, device, amp_dtype, unseen_all)
            s3_2x0_lcb = eval_v_obs_lcb_rerank_v12(
                eval_double_unseen, policy, device, amp_dtype, unseen_all, k_candidates=4, beta=args.lcb_beta
            )
            s3_low = eval_suite_v12(eval_low_rarity, policy, device, amp_dtype, unseen_v4)[0] if eval_low_rarity else None
            s3_t2_abl = eval_try2_ablation_v12(eval_unseen_seenops, policy, device, amp_dtype, unseen_all) if args.enable_try2 else None
            s3_vc = eval_suite_v12(eval_unseen_seenops, policy, device, amp_dtype, unseen_v4, vision_coarse=True)[0] if args.vc_prob_end > 0 else None
            t_ev3 = time.time() - t_ev3
            s3_final_eval = {
                "eval_s": round(t_ev3, 1),
                "eval_seen_probe16": s3_seen,
                "eval_unseen_v4_8": s3_uv4,
                "eval_unseen_new_8": s3_unew,
                "eval_double_unseen_16_t1": s3_2x0,
                "eval_double_unseen_16_lcb_k4": s3_2x0_lcb,
                "eval_low_rarity_v4_8": s3_low,
                "eval_try2_ablation_16": s3_t2_abl,
                "eval_vision_coarse_uv4": s3_vc,
            }
            print(
                f"  >>> [STAGE3 FINAL EVAL {args.tag} in {t_ev3:.1f}s] "
                f"SEEN16: win={s3_seen['win_rate']*100:.0f}% 3*={s3_seen['three_star_rate']*100:.0f}% ret={s3_seen['avg_return']:+.2f} | "
                f"U-V4: win={s3_uv4['win_rate']*100:.0f}% 3*={s3_uv4['three_star_rate']*100:.0f}% | "
                f"U-NEW: win={s3_unew['win_rate']*100:.0f}% kr={s3_unew['avg_kills_ratio']*100:.1f}% | "
                f"2x0-16: T1={s3_2x0['win_rate']*100:.0f}%({s3_2x0['avg_return']:+.2f}) -> "
                f"LCB-K4={s3_2x0_lcb['win_rate']*100:.0f}%({s3_2x0_lcb['avg_return']:+.2f})",
                flush=True,
            )
            history.append({
                "tag": args.tag,
                "phase": "stage3_combat_finetune",
                "logs": s3_logs,
                "final_eval": s3_final_eval,
            })
            _atomic_json_dump(history, os.path.join(args.out, "metrics.json"))
            atomic_sync_to_gdrive(args.out, args.gdrive_dir, ["metrics.json", "stage3_policy.pt", "run_v12.log"])

    env.close()
    eval_seen_env.close()
    eval_unseen_seenops.close()
    eval_double_unseen.close()
    if eval_low_rarity:
        eval_low_rarity.close()
    peak_vram_s = ""
    if device.type == "cuda":
        peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        peak_res_gb = torch.cuda.max_memory_reserved(device) / (1024.0 ** 3)
        peak_vram_s = f" | Peak VRAM: alloc={peak_alloc_gb:.2f}GB reserved={peak_res_gb:.2f}GB"
    print(f"[{args.tag}] COMPLETE in {prior_elapsed + (time.time() - t_start):.1f}s{peak_vram_s}!", flush=True)


if __name__ == "__main__":
    main()
