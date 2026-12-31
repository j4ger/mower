"""V11 Asynchronous 1-Step Off-Policy APPO + V-trace Rollout Engine (`async_appo_v11.py`).

Refined from the battle-tested `appo_bench_v11.py` benchmark into a clean, self-contained module
for `train_v11.py`:
  - `ShadowActorSync`: BF16 shadow actor (with FP32 `mem_gru`/`mem_norm`/`router`/`router_bias`),
    synced from FP32 `policy` via `<1 ms` `torch._foreach_copy_` ONLY while the actor thread is
    parked between prefetch cycles (zero data races). Cleanly handles both method-level
    `policy.compile_for_training()` and module-level `torch.compile(policy)` (`_orig_mod.` strip).
  - `RolloutSlot`: Double-buffered pre-allocated GPU rollout buffers (`slot 0` / `slot 1`) with
    single-step `next_obs`/`next_h_mem` for exact learner bootstrap `V_cur(s_T)` and thread-safe
    `stage_*_ema` snapshots.
  - `eval_current_policy_logp_val`: `sub_bs`-chunked inference pass computing `(logp_cur, v_cur,
    next_val_cur)` under the current learner policy (`run_aux=False`, L4 24GB VRAM safe).
  - `compute_vtrace_gae_risk_and_slow_aux_gpu`: Exact 1-step off-policy V-trace truncated IS GAE
    (`rho_t = clamp(ratio_0, max=rho_bar)`, `c_t = clamp(ratio_0, max=c_bar)`) + risk/aux_slow
    targets. PPO uses `logp_cur` as proximal reference so `rho_t` is NEVER double-counted!
  - `RolloutCollector`: Supports ALL V11 rollout features (`OpStatDR`, `VisionCoarse`, `klein4_sym`,
    `ping_pong`, `remix_prob`, `level_tier_dr_prob`, `pbrs_scale`, `frontier_weights`,
    `difficulty_schedule`, `pair_bias_table`).
  - `AsyncRolloutPipeline`: High-level manager exposing `start_prefetch()`, `acquire_ready_slot()`,
    `pause()`, `drain()`, and `shutdown()` so `ExIt`, `Eval`, `Stage 2`, `Stage 3`, and `SIGTERM`
    have zero concurrent access to `AueVecEnvV11` or GPU state.
"""
from __future__ import annotations

import copy
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from draft_skill_v11 import (
    DIR_GEOM_DIMS,
    ENTITY_DIM,
    EVENT_DIM,
    GLOBAL_DIM,
    GRID_CH,
    H_PAD,
    N_ENTITIES,
    N_EVENTS,
    N_SLOTS,
    PRIV_DIM,
    SQUAD_DIM,
    TILES_PAD,
    W_PAD,
)
from model_v11 import CommanderV11Policy, _probe_cuda_grouped_mm_ok
from vec_env_v11 import AueVecEnvV11

try:
    from symmetry_v11 import apply_klein4_act_torch, apply_klein4_obs_torch
    _HAS_KLEIN4 = True
except ImportError:
    apply_klein4_act_torch = None
    apply_klein4_obs_torch = None
    _HAS_KLEIN4 = False


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def unwrap_policy(policy: nn.Module) -> CommanderV11Policy:
    """Unwrap module-level `torch.compile(policy)` (`_orig_mod`) if present."""
    cur = policy
    while hasattr(cur, "_orig_mod"):
        cur = cur._orig_mod
    return cur


def strip_orig_mod_prefix(state_dict: dict) -> dict:
    """Strip any leading `_orig_mod.` prefix from state_dict keys (from `torch.compile`)."""
    out = {}
    for k, v in state_dict.items():
        clean_k = k
        while clean_k.startswith("_orig_mod."):
            clean_k = clean_k[len("_orig_mod.") :]
        out[clean_k] = v
    return out


def resolve_vtrace_sub_bs(N: int, mb_chunks: int, device: torch.device) -> int:
    """Pick VRAM-safe `sub_bs` for `eval_current_policy_logp_val` across 8GB/24GB/80GB GPUs.

    - A100 (>=40 GB) or CPU: `min(N, 64)` (e.g. 64 on A100 N=120 -> CB=2048, saturates tensor cores)
    - L4   (14..40 GB):      `min(N, max(16, mb_chunks * 2))` (e.g. 32 on L4 N=96, mb=16 -> <18 GB peak)
    - 4060 (<14 GB):         `min(N, max(8, mb_chunks * 2))`  (e.g. 12 on 4060 mini N=48, mb=6 -> 8 GB safe)
    """
    if device.type != "cuda":
        return min(N, max(16, mb_chunks * 2))
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
    if vram_gb >= 40.0:
        return min(N, 64)
    if vram_gb >= 14.0:
        return min(N, max(16, mb_chunks * 2))
    return min(N, max(8, mb_chunks * 2))


def _obs_to_torch(obs: dict, device: torch.device, float_dtype: torch.dtype | None = None) -> dict:
    out = {}
    for k, v in obs.items():
        t = torch.from_numpy(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else v
        if k in ("entity_tiles", "event_tiles", "squad_tiles"):
            out[k] = t.to(device=device, dtype=torch.int16, non_blocking=True)
        elif k == "dir_bias":
            out[k] = t.to(device=device, dtype=torch.uint8, non_blocking=True)
        elif k == "stage_idx":
            out[k] = t.to(device=device, dtype=torch.int32, non_blocking=True)
        else:
            out[k] = t.to(device=device, dtype=float_dtype or torch.float32, non_blocking=True)
    return out


def _default_frontier_weights(
    stage_win_ema: np.ndarray,
    stage_3s_ema: np.ndarray,
    stage_kr_ema: np.ndarray,
) -> np.ndarray:
    perf = 0.5 * (stage_win_ema + stage_3s_ema)
    in_frontier = (perf >= 0.05) & (perf <= 0.85)
    frontier_w = 0.65 + 0.85 * np.exp(-0.5 * ((perf - 0.45) / 0.28) ** 2)
    solvable = np.clip((stage_kr_ema - 0.20) / 0.55, 0.0, 1.0)
    hard_w = 0.25 + 0.45 * solvable
    mastered_w = np.full_like(perf, 0.25)
    w = np.where(in_frontier, frontier_w, np.where(perf < 0.05, hard_w, mastered_w))
    return np.clip(w, 0.25, 2.0)


# ---------------------------------------------------------------------------
# BF16 Shadow Actor & <1 ms `_foreach_copy_` Sync
# ---------------------------------------------------------------------------
class ShadowActorSync:
    """Maintains a non-compiled BF16 Shadow Actor (FP32 `mem_gru`/`mem_norm`/`router`/`router_bias`)
    with `<1 ms` `torch._foreach_copy_` sync from a possibly `torch.compile`-wrapped `policy`.

    INVARIANT: `sync_from_policy()` must ONLY be called on the main thread while the actor
    collector thread is parked (no in-flight `collect_into` call) — guaranteed zero race.
    """

    def __init__(
        self,
        policy: nn.Module,
        pair_bias_table: torch.Tensor,
        amp_dtype: torch.dtype,
        use_amp: bool,
    ):
        base_policy = unwrap_policy(policy)

        # Temporarily detach pair_bias_table & compiled method closures so deepcopy stays clean & eager
        saved_pb = base_policy.pair_bias_table
        saved_cb = getattr(base_policy, "_compiled_backbone_noaux", None)
        saved_ce = getattr(base_policy, "_compiled_eval_chunk", None)
        saved_ca = getattr(base_policy, "_compiled_anchor_chunk", None)
        base_policy.pair_bias_table = None
        base_policy._compiled_backbone_noaux = None
        base_policy._compiled_eval_chunk = None
        base_policy._compiled_anchor_chunk = None
        try:
            shadow = copy.deepcopy(base_policy).eval()
        finally:
            base_policy.pair_bias_table = saved_pb
            base_policy._compiled_backbone_noaux = saved_cb
            base_policy._compiled_eval_chunk = saved_ce
            base_policy._compiled_anchor_chunk = saved_ca

        if use_amp and amp_dtype == torch.bfloat16:
            shadow.to(dtype=amp_dtype)
            shadow.mem_gru.float()
            shadow.mem_norm.float()
            for blk in shadow.blocks:
                if blk.use_moe:
                    blk.ffn.router.float()
                    blk.ffn.router_bias.data = blk.ffn.router_bias.data.float()
        else:
            shadow.float()

        shadow.set_pair_bias_table(pair_bias_table)
        shadow._compiled_backbone_noaux = None
        shadow._compiled_eval_chunk = None
        shadow._compiled_anchor_chunk = None
        for p in shadow.parameters():
            p.requires_grad_(False)
        self.shadow: CommanderV11Policy = shadow

        # Strip `_orig_mod.` if `policy` was wrapped by module-level `torch.compile(policy)`
        pol_params = strip_orig_mod_prefix(dict(policy.named_parameters()))
        pol_bufs = strip_orig_mod_prefix(dict(policy.named_buffers()))

        self._dst_same: list[torch.Tensor] = []
        self._src_same: list[torch.Tensor] = []
        self._dst_cast: list[torch.Tensor] = []
        self._src_cast: list[torch.Tensor] = []

        for name, sp in shadow.named_parameters():
            if name.startswith("draft_head."):
                continue
            pp = pol_params[name]
            if sp.dtype == pp.dtype:
                self._dst_same.append(sp.data)
                self._src_same.append(pp.data)
            else:
                self._dst_cast.append(sp.data)
                self._src_cast.append(pp.data)

        for name, sb in shadow.named_buffers():
            if "router_bias" in name:
                pb = pol_bufs[name]
                if sb.dtype == pb.dtype:
                    self._dst_same.append(sb.data)
                    self._src_same.append(pb.data)
                else:
                    self._dst_cast.append(sb.data)
                    self._src_cast.append(pb.data)

        self._foreach_cross_ok = True
        if self._dst_cast:
            try:
                torch._foreach_copy_(self._dst_cast[:1], self._src_cast[:1])
            except Exception:
                self._foreach_cross_ok = False

    @torch.no_grad()
    def sync_from_policy(self) -> float:
        """Copy all combat weights & `router_bias` from `policy` into `shadow` on current stream."""
        t0 = time.perf_counter()
        if self._dst_same:
            torch._foreach_copy_(self._dst_same, self._src_same)
        if self._dst_cast:
            if self._foreach_cross_ok:
                torch._foreach_copy_(self._dst_cast, self._src_cast)
            else:
                for d, s in zip(self._dst_cast, self._src_cast):
                    d.copy_(s)
        return (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Pre-allocated GPU Rollout Buffer Slot (Double-Buffered for Zero Data Races)
# ---------------------------------------------------------------------------
class RolloutSlot:
    """Self-contained GPU + pinned/numpy rollout slot for double-buffered async overlap."""

    def __init__(
        self,
        slot_id: int,
        T: int,
        N: int,
        n_latents: int,
        d_model: int,
        device: torch.device,
        obs_buf_dtype: torch.dtype,
        use_amp: bool,
    ):
        self.slot_id = slot_id
        self.T = T
        self.N = N
        h_dtype = obs_buf_dtype if use_amp else torch.float32

        self.buf_obs = {
            "grid": torch.empty((T, N, GRID_CH, H_PAD, W_PAD), device=device, dtype=obs_buf_dtype),
            "squad": torch.empty((T, N, N_SLOTS, SQUAD_DIM), device=device, dtype=obs_buf_dtype),
            "global": torch.empty((T, N, GLOBAL_DIM), device=device, dtype=obs_buf_dtype),
            "entities": torch.empty((T, N, N_ENTITIES, ENTITY_DIM), device=device, dtype=obs_buf_dtype),
            "entity_tiles": torch.empty((T, N, N_ENTITIES), device=device, dtype=torch.int16),
            "events": torch.empty((T, N, N_EVENTS, EVENT_DIM), device=device, dtype=obs_buf_dtype),
            "event_tiles": torch.empty((T, N, N_EVENTS), device=device, dtype=torch.int16),
            "squad_tiles": torch.empty((T, N, N_SLOTS), device=device, dtype=torch.int16),
            "mask_type": torch.empty((T, N, 4), device=device, dtype=obs_buf_dtype),
            "mask_slot": torch.empty((T, N, 4, N_SLOTS), device=device, dtype=obs_buf_dtype),
            "mask_tile": torch.empty((T, N, N_SLOTS, TILES_PAD), device=device, dtype=obs_buf_dtype),
            "dir_bias": torch.empty((T, N, TILES_PAD, 4, DIR_GEOM_DIMS), device=device, dtype=torch.uint8),
            "priv_obs": torch.empty((T, N, PRIV_DIM), device=device, dtype=obs_buf_dtype),
            "stage_idx": torch.empty((T, N), device=device, dtype=torch.int32),
        }
        self.buf_clean_squad = torch.empty((T, N, N_SLOTS, SQUAD_DIM), device=device, dtype=obs_buf_dtype)
        self.buf_h_all = torch.empty((T, N, n_latents, d_model), device=device, dtype=h_dtype)
        self.buf_act = torch.empty((T, N, 4), device=device, dtype=torch.long)
        self.buf_logp = torch.empty((T, N), device=device, dtype=torch.float32)
        self.buf_val = torch.empty((T, N), device=device, dtype=torch.float32)
        self.buf_vobs_mean = torch.empty((T, N), device=device, dtype=torch.float32)
        self.buf_vobs_std = torch.empty((T, N), device=device, dtype=torch.float32)

        # Single-step bootstrap observation & memory at t = T for exact V_cur(s_T) under learner policy
        self.next_obs = {
            "grid": torch.empty((N, GRID_CH, H_PAD, W_PAD), device=device, dtype=obs_buf_dtype),
            "squad": torch.empty((N, N_SLOTS, SQUAD_DIM), device=device, dtype=obs_buf_dtype),
            "global": torch.empty((N, GLOBAL_DIM), device=device, dtype=obs_buf_dtype),
            "entities": torch.empty((N, N_ENTITIES, ENTITY_DIM), device=device, dtype=obs_buf_dtype),
            "entity_tiles": torch.empty((N, N_ENTITIES), device=device, dtype=torch.int16),
            "events": torch.empty((N, N_EVENTS, EVENT_DIM), device=device, dtype=obs_buf_dtype),
            "event_tiles": torch.empty((N, N_EVENTS), device=device, dtype=torch.int16),
            "squad_tiles": torch.empty((N, N_SLOTS), device=device, dtype=torch.int16),
            "mask_type": torch.empty((N, 4), device=device, dtype=obs_buf_dtype),
            "mask_slot": torch.empty((N, 4, N_SLOTS), device=device, dtype=obs_buf_dtype),
            "mask_tile": torch.empty((N, N_SLOTS, TILES_PAD), device=device, dtype=obs_buf_dtype),
            "dir_bias": torch.empty((N, N_SLOTS, TILES_PAD, 4, DIR_GEOM_DIMS), device=device, dtype=torch.uint8),
            "priv_obs": torch.empty((N, PRIV_DIM), device=device, dtype=obs_buf_dtype),
            "stage_idx": torch.empty((N,), device=device, dtype=torch.int32),
        }
        self.next_h_mem = torch.empty((N, n_latents, d_model), device=device, dtype=torch.float32)
        self.next_val = torch.empty((N,), device=device, dtype=torch.float32)

        self.buf_rew_np = np.empty((T, N), dtype=np.float32)
        self.buf_done_np = np.empty((T, N), dtype=np.float32)
        self.buf_op_died_np = np.empty((T, N), dtype=np.float32)
        self.buf_leaked_np = np.empty((T, N), dtype=np.float32)
        self.buf_ep_win_np = np.zeros((T, N), dtype=np.float32)
        self.buf_ep_leaked_np = np.zeros((T, N), dtype=np.float32)
        self.buf_ep_kr_np = np.zeros((T, N), dtype=np.float32)
        self.buf_stage_idx_np = np.zeros((T, N), dtype=np.int32)
        self.buf_is_try2_np = np.zeros((T, N), dtype=np.int32)
        self.buf_3s_done_np = np.zeros((T, N), dtype=np.float32)
        self.buf_vc_np = np.zeros((T, N), dtype=np.float32)

        self.ready_event = torch.cuda.Event() if device.type == "cuda" else None
        self.policy_ver: int = 0
        self.upd_idx: int = 0
        self.diff_now: float = 0.85
        self.t_roll: float = 0.0
        self.ep_records: list[tuple[float, float, float, float, bool]] = []
        # Thread-safe snapshots of collector stage EMAs captured at end of collect_into
        self.stage_win_ema_snap: np.ndarray | None = None
        self.stage_3s_ema_snap: np.ndarray | None = None
        self.stage_kr_ema_snap: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Exact 1-Step Off-Policy V-trace Evaluation & Truncated IS GAE
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_current_policy_logp_val(
    policy: nn.Module,
    chk_obs: dict[str, torch.Tensor],
    chk_act: torch.Tensor,
    chk_done: torch.Tensor,
    chk_h_init: torch.Tensor,
    next_obs: dict[str, torch.Tensor],
    next_h_mem: torch.Tensor,
    n_chunks_per_env: int,
    N: int,
    sub_bs: int,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(logp_cur [T, N], v_priv_cur [T, N], next_val_cur [N])` under current learner `policy`,
    chunked strictly over `sub_bs` (e.g. 32 on L4, 12 on 4060, 64 on A100) and skipping all 5 aux heads.
    """
    base_pol = unwrap_policy(policy)
    C, total_chunks = chk_act.shape[0], chk_act.shape[1]
    T = C * n_chunks_per_env
    dev = chk_act.device
    was_training = policy.training
    policy.eval()

    logp_chunks = torch.empty((C, total_chunks), device=dev, dtype=torch.float32)
    val_chunks = torch.empty((C, total_chunks), device=dev, dtype=torch.float32)

    L, D = base_pol.n_latents, base_pol.d_model
    nf = base_pol.mem_gru.n_fast
    backbone_fn = (
        base_pol._compiled_backbone_noaux
        if getattr(base_pol, "_compiled_backbone_noaux", None) is not None
        else base_pol._backbone_tensors_noaux
    )

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        for s_c in range(0, total_chunks, sub_bs):
            e_c = min(total_chunks, s_c + sub_bs)
            Bc = e_c - s_c
            CB = C * Bc

            grid_s = chk_obs["grid"][:, s_c:e_c]
            squad_s = chk_obs["squad"][:, s_c:e_c]
            glob_s = chk_obs["global"][:, s_c:e_c]
            ent_s = chk_obs["entities"][:, s_c:e_c]
            et_s = chk_obs["entity_tiles"][:, s_c:e_c]
            ev_s = chk_obs["events"][:, s_c:e_c]
            evt_s = chk_obs["event_tiles"][:, s_c:e_c]
            sqt_s = chk_obs["squad_tiles"][:, s_c:e_c]
            si_s = chk_obs["stage_idx"][:, s_c:e_c]
            mt_s = chk_obs["mask_type"][:, s_c:e_c]
            ms_s = chk_obs["mask_slot"][:, s_c:e_c]
            ml_s = chk_obs["mask_tile"][:, s_c:e_c]
            db_s = chk_obs["dir_bias"][:, s_c:e_c]
            priv_s = chk_obs["priv_obs"][:, s_c:e_c]
            act_s = chk_act[:, s_c:e_c]
            done_s = chk_done[:, s_c:e_c]
            h0_s = chk_h_init[s_c:e_c]

            H, W = grid_s.shape[-2], grid_s.shape[-1]
            squad_flat = squad_s.reshape(CB, base_pol.n_slots, SQUAD_DIM)
            sqt_flat = sqt_s.reshape(CB, base_pol.n_slots)

            h_glob_f, h_squad_f, h_grid_f, h_ent_f, h_lat_f, grid_valid_f, core_valid_f, _ = backbone_fn(
                grid_s.reshape(CB, GRID_CH, H, W),
                squad_flat,
                glob_s.reshape(CB, GLOBAL_DIM),
                ent_s.reshape(CB, base_pol.n_entities, ENTITY_DIM),
                et_s.reshape(CB, base_pol.n_entities),
                ev_s.reshape(CB, base_pol.n_events, EVENT_DIM),
                evt_s.reshape(CB, base_pol.n_events),
                sqt_flat,
                si_s.reshape(CB),
            )
            h_lat_s = h_lat_f.view(C, Bc, L, D)
            h = h0_s.float()
            mem_list = []
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                for t in range(C):
                    h_next = base_pol.mem_gru(h_lat_s[t].float(), h)
                    mem_list.append(h_next)
                    h = h_next * (1.0 - done_s[t].float()).view(Bc, 1, 1)
            all_mem = torch.stack(mem_list, dim=0).reshape(CB, L, D)

            h_glob_f, h_squad_f, mem_n = base_pol._apply_memory_proj(h_glob_f, h_squad_f, all_mem)
            h_grid_out, h_squad_out = base_pol._post_memory_grid_and_squad(
                h_glob_f, h_squad_f, h_grid_f, h_ent_f, mem_n, grid_valid_f, core_valid_f, squad_flat, sqt_flat
            )

            _, lp, _, _, _, _, _, _, _, _ = base_pol._actor_heads_tensors(
                h_glob_f,
                h_squad_out,
                h_grid_out,
                mt_s.reshape(CB, 4),
                ms_s.reshape(CB, 4, base_pol.n_slots),
                ml_s.reshape(CB, base_pol.n_slots, H * W),
                db_s.reshape(CB, *db_s.shape[2:]),
                actions=act_s.reshape(CB, 4),
                deterministic=False,
            )
            v_priv, _ = base_pol.value_head.predict_v_priv(
                h_glob_f,
                mem_n[:, :nf].mean(dim=1),
                mem_n[:, nf:].mean(dim=1),
                priv_s.reshape(CB, base_pol.priv_dim),
            )
            logp_chunks[:, s_c:e_c].copy_(lp.view(C, Bc).float())
            val_chunks[:, s_c:e_c].copy_(v_priv.view(C, Bc).float())

        # Bootstrap V_cur(s_T) on single timestep next_obs [N]
        next_val_cur = base_pol.act_step(next_obs, h_mem=next_h_mem)[2].float()

    if was_training:
        policy.train()

    logp_tn = logp_chunks.reshape(C, n_chunks_per_env, N).transpose(0, 1).reshape(T, N).contiguous()
    val_tn = val_chunks.reshape(C, n_chunks_per_env, N).transpose(0, 1).reshape(T, N).contiguous()
    return logp_tn, val_tn, next_val_cur


@torch.no_grad()
def compute_vtrace_gae_risk_and_slow_aux_gpu(
    buf_rew: torch.Tensor,
    v_cur: torch.Tensor,
    buf_done: torch.Tensor,
    buf_op_died: torch.Tensor,
    buf_leaked: torch.Tensor,
    buf_ep_win: torch.Tensor,
    buf_ep_leaked: torch.Tensor,
    buf_ep_kr: torch.Tensor,
    next_val: torch.Tensor,
    logp_cur: torch.Tensor,
    buf_logp_beh: torch.Tensor,
    gamma: float = 0.995,
    gae_lambda: float = 0.97,
    horizon_tail: int = 10,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
):
    """Exact 1-Step Off-Policy V-trace truncated IS GAE + risk/aux_slow targets on GPU.

    Formulas (no double-counting when PPO uses `logp_cur` as proximal reference):
      ratio_0 = exp(clamp(logp_cur - buf_logp_beh, -5.0, 5.0))
      rho_t   = clamp(ratio_0, max=rho_bar)
      c_t     = clamp(ratio_0, max=c_bar)
      delta_t = rho_t * (r_t + gamma * V(s_{t+1}) * nonterm - V(s_t))
      v_s_t   = V(s_t) + delta_t + gamma * lam * c_t * nonterm * (v_s_{t+1} - V(s_{t+1}))
      adv_t   = rho_t * (r_t + gamma * v_s_{t+1} * nonterm - V(s_t))
    """
    T, N = buf_rew.shape
    dev = buf_rew.device

    log_diff = logp_cur.float() - buf_logp_beh.float()
    log_diff_clamped = torch.clamp(log_diff, -5.0, 5.0)
    ratio_0 = torch.exp(log_diff_clamped)
    rho = torch.clamp(ratio_0, max=rho_bar)
    c_is = torch.clamp(ratio_0, max=c_bar)

    beh_kl = float((buf_logp_beh.float() - logp_cur.float()).mean().item())
    beh_kl_schulman = float(((ratio_0 - 1.0) - log_diff_clamped).mean().item())
    clip_rho_frac = float((ratio_0 > rho_bar).float().mean().item())
    ratio_mean = float(ratio_0.mean().item())

    adv = torch.empty((T, N), device=dev, dtype=torch.float32)
    v_s = torch.empty((T, N), device=dev, dtype=torch.float32)
    risk_tgt = torch.empty((T, N, 2), device=dev, dtype=torch.float32)
    risk_mask = torch.empty((T, N), device=dev, dtype=torch.float32)
    aux_slow_tgt = torch.zeros((T, N, 3), device=dev, dtype=torch.float32)
    aux_slow_mask = torch.zeros((T, N), device=dev, dtype=torch.float32)

    v_s_next = next_val.float()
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
        v_t = v_cur[t]
        nv = next_val if t == T - 1 else v_cur[t + 1]

        delta_t = rho[t] * (buf_rew[t] + gamma * nv * nonterm - v_t)
        v_s_t = v_t + delta_t + gamma * gae_lambda * c_is[t] * nonterm * (v_s_next - nv)
        adv_t = rho[t] * (buf_rew[t] + gamma * v_s_next * nonterm - v_t)

        v_s[t] = v_s_t
        adv[t] = adv_t
        v_s_next = v_s_t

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

    vtrace_stats = {
        "beh_kl": beh_kl,
        "beh_kl_schulman": beh_kl_schulman,
        "clip_rho_frac": clip_rho_frac,
        "ratio_mean": ratio_mean,
    }
    return adv, v_s, risk_tgt, risk_mask, aux_slow_tgt, aux_slow_mask, vtrace_stats


# ---------------------------------------------------------------------------
# Collector State (Owned Exclusively by Background Collector Thread)
# ---------------------------------------------------------------------------
class RolloutCollector:
    """Executes V11 rollouts (Ping-Pong or lockstep, Klein-4, OpStatDR, VisionCoarse, Frontier weights)
    into a target `RolloutSlot` using `actor_model` on a dedicated CUDA stream.
    """

    def __init__(
        self,
        env: AueVecEnvV11,
        actor_model: CommanderV11Policy,
        device: torch.device,
        amp_dtype: torch.dtype,
        obs_buf_dtype: torch.dtype,
        use_amp: bool,
        op_stat_dr,
        use_klein4: bool,
        klein4_meta_gpu: tuple | None,
        use_ping_pong: bool,
        n_train_stages: int,
        stage_win_ema: np.ndarray | None = None,
        stage_3s_ema: np.ndarray | None = None,
        stage_kr_ema: np.ndarray | None = None,
        frontier_weights_fn: Callable | None = None,
        stream: torch.cuda.Stream | None = None,
        initial_obs: dict | None = None,
        initial_cur_vc: np.ndarray | None = None,
    ):
        self.env = env
        self.actor_model = actor_model
        self.device = device
        self.amp_dtype = amp_dtype
        self.obs_buf_dtype = obs_buf_dtype
        self.use_amp = use_amp
        self.op_stat_dr = op_stat_dr
        self.use_klein4 = bool(use_klein4) and (klein4_meta_gpu is not None) and _HAS_KLEIN4
        self.klein4_meta_gpu = klein4_meta_gpu
        self.use_ping_pong = bool(use_ping_pong) and hasattr(env, "step_half_async")
        self.n_train_stages = n_train_stages
        self.frontier_weights_fn = frontier_weights_fn or _default_frontier_weights
        self.stream = stream

        N = env.num_envs
        self.N = N
        self.gpu_env_arange = torch.arange(N, device=device)
        self.half_n0 = env.half_n0 if self.use_ping_pong else N
        self.half_idx0 = torch.arange(0, self.half_n0, device=device) if self.use_ping_pong else None
        self.half_idx1 = torch.arange(self.half_n0, N, device=device) if self.use_ping_pong else None
        self.half_ar0 = torch.arange(self.half_n0, device=device) if self.use_ping_pong else None
        self.half_ar1 = torch.arange(N - self.half_n0, device=device) if self.use_ping_pong else None

        self.env_sym = torch.randint(0, 4, (N,), device=device, dtype=torch.long) if self.use_klein4 else None
        self.h_mem = actor_model.init_memory(N, device)

        if initial_obs is not None:
            self.obs = initial_obs
            self.cur_vc = initial_cur_vc.copy() if initial_cur_vc is not None else env.last_vision_coarse.copy()
        else:
            self.obs = env.reset(domain_rand=True)
            self.cur_vc = env.last_vision_coarse.copy()
        self.ep_rets = np.zeros(N, dtype=np.float32)

        self.stage_win_ema = (
            stage_win_ema.astype(np.float32).copy()
            if stage_win_ema is not None
            else np.zeros(n_train_stages, dtype=np.float32)
        )
        self.stage_3s_ema = (
            stage_3s_ema.astype(np.float32).copy()
            if stage_3s_ema is not None
            else np.zeros(n_train_stages, dtype=np.float32)
        )
        self.stage_kr_ema = (
            stage_kr_ema.astype(np.float32).copy()
            if stage_kr_ema is not None
            else np.full(n_train_stages, 0.3, dtype=np.float32)
        )

    def collect_into(
        self,
        slot: RolloutSlot,
        upd_idx: int,
        policy_ver: int,
        env_cfg: dict,
        use_frontier_weights: bool,
        barrier_event: torch.cuda.Event | None = None,
    ) -> RolloutSlot:
        t0 = time.perf_counter()
        self.env.set_config(**env_cfg)
        if use_frontier_weights:
            fw = self.frontier_weights_fn(self.stage_win_ema, self.stage_3s_ema, self.stage_kr_ema)
            self.env.set_stage_weights(fw.tolist())

        slot.buf_3s_done_np.fill(0.0)
        slot.buf_ep_win_np.fill(0.0)
        slot.buf_ep_leaked_np.fill(0.0)
        slot.buf_ep_kr_np.fill(0.0)
        slot.ep_records = []
        slot.policy_ver = policy_ver
        slot.upd_idx = upd_idx
        slot.diff_now = float(env_cfg["difficulty_scale"])

        T = slot.T
        N = self.N
        half_n0 = self.half_n0
        device = self.device
        obs_buf_dtype = self.obs_buf_dtype
        use_k4 = self.use_klein4
        k4 = self.klein4_meta_gpu
        actor = self.actor_model

        def _process_step_results(t_idx: int, s_lo: int, s_hi: int, rew_s, dones_s, infos_s, h_next_s: torch.Tensor):
            self.cur_vc[s_lo:s_hi] = infos_s["vision_coarse"]
            slot.buf_rew_np[t_idx, s_lo:s_hi] = rew_s
            slot.buf_done_np[t_idx, s_lo:s_hi] = dones_s.astype(np.float32)
            slot.buf_op_died_np[t_idx, s_lo:s_hi] = (infos_s["op_died"] > 0.5).astype(np.float32)
            slot.buf_leaked_np[t_idx, s_lo:s_hi] = (infos_s["leaked"] > 0.5).astype(np.float32)
            slot.buf_stage_idx_np[t_idx, s_lo:s_hi] = infos_s["stage_idx"]
            slot.buf_is_try2_np[t_idx, s_lo:s_hi] = infos_s["is_try2"].astype(np.int32)

            done_t_gpu = torch.from_numpy(slot.buf_done_np[t_idx, s_lo:s_hi]).to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            self.h_mem[s_lo:s_hi].copy_(h_next_s * (1.0 - done_t_gpu).view(s_hi - s_lo, 1, 1))
            d_local = torch.nonzero(done_t_gpu > 0.5, as_tuple=False).squeeze(-1)
            if d_local.numel() > 0:
                d_global = d_local + s_lo
                self.op_stat_dr.reset_env_indices(d_global)
                if use_k4:
                    self.env_sym.index_copy_(
                        0, d_global, torch.randint(0, 4, (d_global.numel(),), device=device, dtype=torch.long)
                    )

            self.ep_rets[s_lo:s_hi] += rew_s
            for li_d in np.flatnonzero(dones_s):
                g_i = s_lo + int(li_d)
                si = int(infos_s["stage_idx"][li_d])
                w_i = float(infos_s["win"][li_d])
                ts = float(infos_s["three_star"][li_d])
                kr_i = float(infos_s["kills_ratio"][li_d])
                leaks_i = float(infos_s["leaks"][li_d])
                is_t2 = bool(infos_s["is_try2"][li_d])
                is_bal = bool(infos_s["is_balanced"][li_d])
                slot.buf_3s_done_np[t_idx, g_i] = ts
                slot.buf_ep_win_np[t_idx, g_i] = w_i
                slot.buf_ep_leaked_np[t_idx, g_i] = 1.0 if leaks_i > 0.5 else 0.0
                slot.buf_ep_kr_np[t_idx, g_i] = kr_i
                if is_bal and (not is_t2) and 0 <= si < self.n_train_stages:
                    self.stage_win_ema[si] = 0.85 * self.stage_win_ema[si] + 0.15 * w_i
                    self.stage_3s_ema[si] = 0.85 * self.stage_3s_ema[si] + 0.15 * ts
                    self.stage_kr_ema[si] = 0.85 * self.stage_kr_ema[si] + 0.15 * kr_i
                slot.ep_records.append((w_i, ts, kr_i, float(self.ep_rets[g_i]), is_t2))
                self.ep_rets[g_i] = 0.0

        def _infer_slice(
            t_idx: int,
            obs_slice: dict,
            s_lo: int,
            s_hi: int,
            env_idx_t: torch.Tensor | None,
            ar_t: torch.Tensor,
        ):
            slot.buf_h_all[t_idx, s_lo:s_hi].copy_(self.h_mem[s_lo:s_hi])
            obs_t = _obs_to_torch(obs_slice, device, float_dtype=obs_buf_dtype)
            raw_si = obs_t["stage_idx"]
            if use_k4:
                sym_s = self.env_sym[s_lo:s_hi]
                obs_t = apply_klein4_obs_torch(obs_t, sym_s, k4[0], k4[1], k4[2])
            slot.buf_clean_squad[t_idx, s_lo:s_hi].copy_(obs_t["squad"])
            obs_t["squad"] = self.op_stat_dr.apply(obs_t["squad"], env_indices=env_idx_t)

            act, logp, val, h_next_s, vobs_m, vobs_s = actor.act_step(
                obs_t, h_mem=self.h_mem[s_lo:s_hi], return_v_obs=True
            )

            for k_o, v_o in obs_t.items():
                if k_o == "dir_bias":
                    chosen_db = v_o[ar_t, act[:, 1].clamp(0, N_SLOTS - 1)]
                    slot.buf_obs[k_o][t_idx, s_lo:s_hi].copy_(chosen_db)
                else:
                    slot.buf_obs[k_o][t_idx, s_lo:s_hi].copy_(v_o)
            slot.buf_act[t_idx, s_lo:s_hi].copy_(act)
            slot.buf_logp[t_idx, s_lo:s_hi].copy_(logp)
            slot.buf_val[t_idx, s_lo:s_hi].copy_(val)
            slot.buf_vobs_mean[t_idx, s_lo:s_hi].copy_(vobs_m)
            slot.buf_vobs_std[t_idx, s_lo:s_hi].copy_(vobs_s)
            slot.buf_vc_np[t_idx, s_lo:s_hi] = self.cur_vc[s_lo:s_hi]

            act_env = (
                apply_klein4_act_torch(act, self.env_sym[s_lo:s_hi], k4[1], k4[2], stage_idx=raw_si)
                if use_k4
                else act
            )
            return act_env.cpu().numpy(), h_next_s

        stream_ctx = (
            torch.cuda.stream(self.stream)
            if (self.stream is not None and device.type == "cuda")
            else _NullCtx()
        )
        with stream_ctx:
            if barrier_event is not None and self.stream is not None:
                self.stream.wait_event(barrier_event)
            actor.eval()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                if self.use_ping_pong:
                    obs_h0 = self.env.get_obs_half(0)
                    obs_h1 = self.env.get_obs_half(1)
                    act_h0_np, h_next_0 = _infer_slice(0, obs_h0, 0, half_n0, self.half_idx0, self.half_ar0)
                    self.env.step_half_async(0, act_h0_np, auto_reset=True, domain_rand=True)
                    act_h1_np, h_next_1 = _infer_slice(0, obs_h1, half_n0, N, self.half_idx1, self.half_ar1)
                    obs_h0, rew_h0, dones_h0, infos_h0 = self.env.step_half_wait(0)
                    self.env.step_half_async(1, act_h1_np, auto_reset=True, domain_rand=True)
                    _process_step_results(0, 0, half_n0, rew_h0, dones_h0, infos_h0, h_next_0)

                    for t in range(1, T):
                        act_h0_np, h_next_0 = _infer_slice(t, obs_h0, 0, half_n0, self.half_idx0, self.half_ar0)
                        obs_h1, rew_h1, dones_h1, infos_h1 = self.env.step_half_wait(1)
                        self.env.step_half_async(0, act_h0_np, auto_reset=True, domain_rand=True)
                        _process_step_results(t - 1, half_n0, N, rew_h1, dones_h1, infos_h1, h_next_1)

                        act_h1_np, h_next_1 = _infer_slice(t, obs_h1, half_n0, N, self.half_idx1, self.half_ar1)
                        obs_h0, rew_h0, dones_h0, infos_h0 = self.env.step_half_wait(0)
                        self.env.step_half_async(1, act_h1_np, auto_reset=True, domain_rand=True)
                        _process_step_results(t, 0, half_n0, rew_h0, dones_h0, infos_h0, h_next_0)

                    obs_h1, rew_h1, dones_h1, infos_h1 = self.env.step_half_wait(1)
                    _process_step_results(T - 1, half_n0, N, rew_h1, dones_h1, infos_h1, h_next_1)
                    self.obs = self.env._obs_bufs
                else:
                    for t in range(T):
                        act_np, h_next = _infer_slice(t, self.obs, 0, N, None, self.gpu_env_arange)
                        self.obs, rew, dones, infos = self.env.step(act_np, auto_reset=True, domain_rand=True)
                        _process_step_results(t, 0, N, rew, dones, infos, h_next)

                next_obs_t = _obs_to_torch(self.obs, device, float_dtype=obs_buf_dtype)
                if use_k4:
                    next_obs_t = apply_klein4_obs_torch(next_obs_t, self.env_sym, k4[0], k4[1], k4[2])
                next_obs_t["squad"] = self.op_stat_dr.apply(next_obs_t["squad"])
                for k_o, v_o in next_obs_t.items():
                    slot.next_obs[k_o].copy_(v_o)
                slot.next_h_mem.copy_(self.h_mem)
                slot.next_val.copy_(actor.act_step(next_obs_t, h_mem=self.h_mem)[2].float())

            if slot.ready_event is not None:
                cur_s = self.stream if self.stream is not None else torch.cuda.current_stream(device)
                slot.ready_event.record(cur_s)

        slot.stage_win_ema_snap = self.stage_win_ema.copy()
        slot.stage_3s_ema_snap = self.stage_3s_ema.copy()
        slot.stage_kr_ema_snap = self.stage_kr_ema.copy()
        slot.t_roll = time.perf_counter() - t0
        return slot


# ---------------------------------------------------------------------------
# Async Rollout Pipeline (Double-Buffered Overlap + Clean pause/drain/shutdown)
# ---------------------------------------------------------------------------
class AsyncRolloutPipeline:
    """Manages 1-step asynchronous rollout overlap with guaranteed race-free `pause`/`drain`/`shutdown`."""

    def __init__(
        self,
        policy: nn.Module,
        env: AueVecEnvV11,
        pair_bias_table: torch.Tensor,
        T: int,
        device: torch.device,
        amp_dtype: torch.dtype,
        obs_buf_dtype: torch.dtype,
        use_amp: bool,
        op_stat_dr,
        use_klein4: bool,
        klein4_meta_gpu: tuple | None,
        use_ping_pong: bool,
        n_train_stages: int,
        stage_win_ema: np.ndarray,
        stage_3s_ema: np.ndarray,
        stage_kr_ema: np.ndarray,
        frontier_weights_fn: Callable | None = None,
        initial_obs: dict | None = None,
        initial_cur_vc: np.ndarray | None = None,
    ):
        # Cache CUDA BF16 grouped_mm probe on main thread before spawning background actor thread
        _probe_cuda_grouped_mm_ok(device)

        base_pol = unwrap_policy(policy)
        self.device = device
        self.actor_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.shadow_sync = ShadowActorSync(policy, pair_bias_table, amp_dtype, use_amp)
        self.slots = [
            RolloutSlot(i, T, env.num_envs, base_pol.n_latents, base_pol.d_model, device, obs_buf_dtype, use_amp)
            for i in range(2)
        ]
        self.collector = RolloutCollector(
            env=env,
            actor_model=self.shadow_sync.shadow,
            device=device,
            amp_dtype=amp_dtype,
            obs_buf_dtype=obs_buf_dtype,
            use_amp=use_amp,
            op_stat_dr=op_stat_dr,
            use_klein4=use_klein4,
            klein4_meta_gpu=klein4_meta_gpu,
            use_ping_pong=use_ping_pong,
            n_train_stages=n_train_stages,
            stage_win_ema=stage_win_ema,
            stage_3s_ema=stage_3s_ema,
            stage_kr_ema=stage_kr_ema,
            frontier_weights_fn=frontier_weights_fn,
            stream=self.actor_stream,
            initial_obs=initial_obs,
            initial_cur_vc=initial_cur_vc,
        )
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="v11-appo-collector"
        )
        self._pending_future: Future | None = None
        self._buffered_slot: RolloutSlot | None = None
        self._next_slot_idx: int = 0
        self._closed: bool = False

    def start_prefetch(
        self,
        upd_idx: int,
        policy_ver: int,
        env_cfg: dict,
        use_frontier_weights: bool,
    ) -> float:
        """Sync shadow actor weights while collector thread is parked and launch async rollout."""
        assert not self._closed, "AsyncRolloutPipeline already shut down"
        assert self._pending_future is None, "Cannot start_prefetch while a rollout is already in flight"
        assert self._buffered_slot is None, "Cannot start_prefetch while a buffered slot is unconsumed"

        sync_ms = self.shadow_sync.sync_from_policy()
        b_ev = torch.cuda.Event() if self.device.type == "cuda" else None
        if b_ev is not None:
            # Guarantees BOTH shadow weight copy AND learner's previous reads of target slot finished
            b_ev.record(torch.cuda.current_stream(self.device))

        target_slot = self.slots[self._next_slot_idx]
        self._next_slot_idx = 1 - self._next_slot_idx
        self._pending_future = self._executor.submit(
            self.collector.collect_into,
            target_slot,
            upd_idx,
            policy_ver,
            env_cfg,
            use_frontier_weights,
            b_ev,
        )
        return sync_ms

    def acquire_ready_slot(self) -> tuple[RolloutSlot, float]:
        """Return the ready `RolloutSlot` and `overlap_wait_s`, leaving collector thread parked."""
        if self._buffered_slot is not None:
            slot = self._buffered_slot
            self._buffered_slot = None
            return slot, 0.0

        assert self._pending_future is not None, "No prefetched rollout in flight"
        t0 = time.perf_counter()
        slot = self._pending_future.result()
        wait_s = time.perf_counter() - t0
        self._pending_future = None
        if slot.ready_event is not None:
            torch.cuda.current_stream(self.device).wait_event(slot.ready_event)
        return slot, wait_s

    def pause(self) -> None:
        """Wait for any in-flight rollout to finish and park it in `_buffered_slot` (thread 100% idle).

        Use before `Eval` or `ExIt` so background rollout never contends with GPU/CPU evaluation
        while preserving the already-collected rollout for the next update.
        """
        if self._pending_future is not None:
            slot = self._pending_future.result()
            self._pending_future = None
            if slot.ready_event is not None:
                torch.cuda.current_stream(self.device).wait_event(slot.ready_event)
            self._buffered_slot = slot

    def drain(self) -> None:
        """Wait for any in-flight rollout and discard any buffered slot (thread 100% idle)."""
        if self._pending_future is not None:
            slot = self._pending_future.result()
            self._pending_future = None
            if slot.ready_event is not None:
                torch.cuda.current_stream(self.device).wait_event(slot.ready_event)
        self._buffered_slot = None

    def shutdown(self, ignore_errors: bool = False) -> None:
        """Drain any in-flight work and join the background collector thread cleanly (idempotent)."""
        if self._closed:
            return
        try:
            self.drain()
        except Exception:
            if not ignore_errors:
                raise
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
            self._closed = True
