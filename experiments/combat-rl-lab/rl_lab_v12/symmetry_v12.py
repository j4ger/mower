"""V12.0 Exact Klein-4 Map Symmetry Group (V4 = Z2 x Z2).

Upgraded for V12.0 frozen contract:
  - N_SLOTS = 12, N_ENTITIES = 16, GRID_CH = 38, DIR_GEOM_DIMS = 12
  - OP_STATIC_DIM = 60, SQUAD_DIM = 74 (deployed flag at squad[..., 61] = SQ_DEPLOYED_IDX!)
  - ENTITY_DIM = 18 (valid mask at entities[..., -1] = entities[..., 17])
  - `range_grid [..., 12, 2, 9, 11]` uint8:
      * Odd-parity reflections `sym in (1, 2)` (H-flip / V-flip) reverse handedness relative to facing,
        so they mirror `dy -> -dy` by flipping along `dim=-2` (`H=9`, centered at `RANGE_ORIGIN_Y=4`).
      * Even-parity transforms `sym in (0, 3)` (identity / 180° rotation) preserve handedness and leave
        `range_grid` unchanged.
      * Strictly involutive (`T(T(x)) == x`) and group-homomorphic (`T_1(T_2(x)) == T_3(x)`).
"""
from __future__ import annotations

import json
import numpy as np
import torch

from route_dag_v12 import PAIR_BIAS_CH, compute_stage_pair_bias


H_PAD = 10
W_PAD = 14
TILES_PAD = H_PAD * W_PAD  # 140
N_SLOTS = 12
N_ENTITIES = 16
GRID_CH = 38
OP_STATIC_DIM = 60
SQUAD_DIM = 74
ENTITY_DIM = 18
DIR_GEOM_DIMS = 12
SQ_DEPLOYED_IDX = OP_STATIC_DIM + 1  # 61
RANGE_CH = 2
RANGE_H = 9
RANGE_W = 11

# Verified facing convention: UP=0 (+row), RIGHT=1 (+col), DOWN=2 (-row), LEFT=3 (-col)
DIR_PERM_NP = np.array(
    [
        [0, 1, 2, 3],  # sym 0: id
        [0, 3, 2, 1],  # sym 1: H-flip (RIGHT <-> LEFT)
        [2, 1, 0, 3],  # sym 2: V-flip (UP <-> DOWN)
        [2, 3, 0, 1],  # sym 3: 180°   (UP <-> DOWN, RIGHT <-> LEFT)
    ],
    dtype=np.int64,
)
DIR_PERM = torch.from_numpy(DIR_PERM_NP.copy())


def _load_stages(all_stages_dict: dict | str) -> dict:
    if isinstance(all_stages_dict, str):
        with open(all_stages_dict, "r") as f:
            return json.load(f)
    return all_stages_dict


def stage_to_global_1based(all_stage_ids: list[str]) -> dict[str, int]:
    """Map each stage_id to 1-based global_stage_idx in [1, N_s] (0 reserved for neutral zeros)."""
    return {sid: i + 1 for i, sid in enumerate(all_stage_ids)}


def encode_sym_stage_idx(global_stage_idx: torch.Tensor | np.ndarray | int, sym: torch.Tensor | np.ndarray | int):
    """Map 1-based `global_stage_idx` in [0..N_s] and `sym` in {0..3} -> `1 + (g - 1) * 4 + sym` (0 stays 0)."""
    if isinstance(global_stage_idx, torch.Tensor):
        g = global_stage_idx.long()
        s = sym.long() if isinstance(sym, torch.Tensor) else torch.as_tensor(sym, device=g.device, dtype=torch.long)
        out = torch.where(g > 0, 1 + (g - 1) * 4 + s, torch.zeros_like(g))
        return out.to(dtype=global_stage_idx.dtype)
    if isinstance(global_stage_idx, np.ndarray):
        g = global_stage_idx.astype(np.int64, copy=False)
        s = np.asarray(sym, dtype=np.int64)
        out = np.where(g > 0, 1 + (g - 1) * 4 + s, 0)
        return out.astype(global_stage_idx.dtype, copy=False)
    g_i = int(global_stage_idx)
    return (1 + (g_i - 1) * 4 + int(sym)) if g_i > 0 else 0


def decode_sym_stage_idx(sym_stage_idx: torch.Tensor | np.ndarray | int):
    """Decode `sym_global_stage_idx` back to `(base_global_stage_idx, cur_sym)` (0 -> (0, 0))."""
    if isinstance(sym_stage_idx, torch.Tensor):
        s_idx = sym_stage_idx.long()
        base_g = torch.where(s_idx > 0, 1 + (s_idx - 1) // 4, torch.zeros_like(s_idx))
        cur_sym = torch.where(s_idx > 0, (s_idx - 1) % 4, torch.zeros_like(s_idx))
        return base_g, cur_sym
    if isinstance(sym_stage_idx, np.ndarray):
        s_idx = sym_stage_idx.astype(np.int64, copy=False)
        base_g = np.where(s_idx > 0, 1 + (s_idx - 1) // 4, 0)
        cur_sym = np.where(s_idx > 0, (s_idx - 1) % 4, 0)
        return base_g, cur_sym
    s_i = int(sym_stage_idx)
    if s_i <= 0:
        return 0, 0
    return 1 + (s_i - 1) // 4, (s_i - 1) % 4


def build_klein4_stage_meta(
    all_stages_dict: dict | str,
    all_stage_ids: list[str],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute Klein-4 stage bounding boxes & involutive tile/direction permutation tables."""
    stages = _load_stages(all_stages_dict)
    n_s = len(all_stage_ids)

    stage_hw_np = np.zeros((n_s + 1, 2), dtype=np.int64)
    stage_hw_np[0] = [H_PAD, W_PAD]

    tile_perm_np = np.broadcast_to(
        np.arange(TILES_PAD, dtype=np.int64)[None, None, :],
        (n_s + 1, 4, TILES_PAD),
    ).copy()

    for i, sid in enumerate(all_stage_ids):
        g = i + 1
        st = stages.get(sid)
        if st is None:
            stage_hw_np[g] = [H_PAD, W_PAD]
            continue
        level = st["level"] if "level" in st else st
        H = min(max(1, int(level.get("height", H_PAD))), H_PAD)
        W = min(max(1, int(level.get("width", W_PAD))), W_PAD)
        stage_hw_np[g, 0] = H
        stage_hw_np[g, 1] = W

        for r in range(H):
            r_flip = H - 1 - r
            for c in range(W):
                c_flip = W - 1 - c
                t = r * W_PAD + c
                tile_perm_np[g, 0, t] = t
                tile_perm_np[g, 1, t] = r * W_PAD + c_flip
                tile_perm_np[g, 2, t] = r_flip * W_PAD + c
                tile_perm_np[g, 3, t] = r_flip * W_PAD + c_flip

    return (
        torch.from_numpy(stage_hw_np),
        torch.from_numpy(tile_perm_np),
        DIR_PERM.clone(),
    )


def build_klein4_pair_bias_table(
    all_stages_dict: dict | str,
    all_stage_ids: list[str],
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Precompute `[4 * N_s + 1, 140, 140, 4]` Route-DAG pair_bias_table for all Klein-4 symmetries."""
    stages = _load_stages(all_stages_dict)
    n_s = len(all_stage_ids)
    _, tile_perm, _ = build_klein4_stage_meta(stages, all_stage_ids)
    tile_perm_np = tile_perm.numpy()

    table_np = np.zeros((4 * n_s + 1, TILES_PAD, TILES_PAD, PAIR_BIAS_CH), dtype=np.float32)

    for i, sid in enumerate(all_stage_ids):
        g = i + 1
        st = stages.get(sid)
        if st is None:
            continue
        level = st["level"] if "level" in st else st
        pb0 = compute_stage_pair_bias(level)
        for sym in range(4):
            sym_g = 1 + (g - 1) * 4 + sym
            p = tile_perm_np[g, sym]
            table_np[sym_g] = pb0[np.ix_(p, p)]

    if not np.isfinite(table_np).all():
        raise ValueError("Non-finite value detected in Klein-4 Route-DAG pair_bias_table!")

    return torch.from_numpy(table_np).to(dtype=dtype).contiguous()


def _resolve_batch_sym_and_stage_torch(
    batch_shape: tuple[int, ...],
    device: torch.device,
    sym: torch.Tensor | int,
    stage_idx: torch.Tensor | int | None,
    n_stages_plus_1: int,
    stage_idx_is_sym: bool,
):
    if isinstance(sym, torch.Tensor):
        sym_t = sym.to(device=device, dtype=torch.long)
    else:
        sym_t = torch.tensor(int(sym), device=device, dtype=torch.long)
    if sym_t.shape != batch_shape:
        sym_t = sym_t.expand(batch_shape)

    if stage_idx is None:
        base_g = torch.zeros(batch_shape, device=device, dtype=torch.long)
        cur_sym = torch.zeros(batch_shape, device=device, dtype=torch.long)
    else:
        si_t = (
            stage_idx.to(device=device, dtype=torch.long)
            if isinstance(stage_idx, torch.Tensor)
            else torch.tensor(int(stage_idx), device=device, dtype=torch.long)
        )
        if si_t.shape != batch_shape:
            si_t = si_t.expand(batch_shape)
        if stage_idx_is_sym:
            base_g, cur_sym = decode_sym_stage_idx(si_t)
        else:
            base_g = si_t
            cur_sym = torch.zeros_like(base_g)

    base_g = base_g.clamp(0, n_stages_plus_1 - 1)
    new_sym = cur_sym ^ sym_t
    out_sym_g = torch.where(base_g > 0, 1 + (base_g - 1) * 4 + new_sym, torch.zeros_like(base_g))
    return sym_t, base_g, out_sym_g


def apply_klein4_grid_torch(
    grid: torch.Tensor,
    sym: torch.Tensor | int,
    tile_perm: torch.Tensor,
    dir_perm: torch.Tensor,
    base_stage_idx: torch.Tensor | int | None = None,
    stage_idx_is_sym: bool = False,
) -> torch.Tensor:
    """Vectorized GPU/CPU Klein-4 transform on `grid [..., 38, 10, 14]` (permutes tiles AND ch8..11 facing)."""
    assert grid.ndim >= 3 and grid.shape[-3:] == (GRID_CH, H_PAD, W_PAD), f"Unexpected grid shape {tuple(grid.shape)}"
    batch_shape = grid.shape[:-3]
    device = grid.device
    tp = tile_perm.to(device=device, dtype=torch.long)
    dp_tbl = dir_perm.to(device=device, dtype=torch.long)
    sym_t, base_g, _ = _resolve_batch_sym_and_stage_torch(
        batch_shape, device, sym, base_stage_idx, tp.shape[0], stage_idx_is_sym
    )

    p = tp[base_g, sym_t]    # (*B, 140)
    dp = dp_tbl[sym_t]       # (*B, 4)

    g_flat = grid.reshape(*batch_shape, GRID_CH, TILES_PAD)
    p_exp = p.unsqueeze(-2).expand(*batch_shape, GRID_CH, TILES_PAD)
    g_out = g_flat.gather(-1, p_exp)

    # Permute facing one-hot channels ch8..11 (UP=8, RIGHT=9, DOWN=10, LEFT=11); ch36/37 are spatial scalars!
    dp_exp = dp.unsqueeze(-1).expand(*batch_shape, 4, TILES_PAD)
    ch_dir = g_out[..., 8:12, :].gather(-2, dp_exp)
    g_out = torch.cat([g_out[..., :8, :], ch_dir, g_out[..., 12:, :]], dim=-2)
    return g_out.reshape(*batch_shape, GRID_CH, H_PAD, W_PAD)


def apply_klein4_range_grid_torch(
    range_grid: torch.Tensor,
    sym: torch.Tensor | int,
    batch_shape: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Klein-4 parity transform on `range_grid [..., 2, 9, 11]` (e.g. `[..., 12, 2, 9, 11]` or `[..., M, 3, 2, 9, 11]`).

    Odd-parity reflections `sym in (1, 2)` flip along `dim=-2` (`H=9`, mirroring `dy -> -dy`);
    even-parity transforms `sym in (0, 3)` leave `range_grid` unchanged.
    """
    if batch_shape is None:
        batch_shape = range_grid.shape[:-4] if (range_grid.ndim >= 4 and range_grid.shape[-3:] == (RANGE_CH, RANGE_H, RANGE_W)) else ()
    if isinstance(sym, torch.Tensor):
        sym_t = sym.to(device=range_grid.device, dtype=torch.long)
    else:
        sym_t = torch.tensor(int(sym), device=range_grid.device, dtype=torch.long)
    if sym_t.shape != batch_shape:
        sym_t = sym_t.expand(batch_shape)
    odd_parity = (sym_t == 1) | (sym_t == 2)
    if not bool(odd_parity.any()):
        return range_grid.clone()
    rg_flipped = torch.flip(range_grid, dims=(-2,))
    if len(batch_shape) == 0:
        return rg_flipped
    n_extra = range_grid.ndim - len(batch_shape)
    cond = odd_parity.reshape(*batch_shape, *([1] * n_extra))
    return torch.where(cond, rg_flipped, range_grid)


def apply_klein4_obs_torch(
    obs: dict[str, torch.Tensor],
    sym: torch.Tensor | int,
    stage_hw: torch.Tensor,
    tile_perm: torch.Tensor,
    dir_perm: torch.Tensor,
    base_stage_idx: torch.Tensor | int | None = None,
    stage_idx_is_sym: bool = False,
) -> dict[str, torch.Tensor]:
    """Vectorized GPU/CPU Klein-4 transform on a V12.0 observation dict (`[B, ...]` or `[T, B, ...]`)."""
    ref = obs["grid"]
    batch_shape = ref.shape[:-3]
    device = ref.device

    hw_tbl = stage_hw.to(device=device, dtype=torch.long)
    tp_tbl = tile_perm.to(device=device, dtype=torch.long)
    dp_tbl = dir_perm.to(device=device, dtype=torch.long)

    raw_si = base_stage_idx if base_stage_idx is not None else obs.get("stage_idx", None)
    sym_t, base_g, out_sym_g = _resolve_batch_sym_and_stage_torch(
        batch_shape, device, sym, raw_si, tp_tbl.shape[0], stage_idx_is_sym
    )

    p = tp_tbl[base_g, sym_t]    # (*B, 140)
    dp = dp_tbl[sym_t]           # (*B, 4)
    hw = hw_tbl[base_g]          # (*B, 2) -> [H, W]
    h_flip = ((sym_t & 1) != 0) & (hw[..., 1] > 1)
    v_flip = ((sym_t & 2) != 0) & (hw[..., 0] > 1)

    out = dict(obs)

    # 1. grid [..., 38, 10, 14]
    g_ch = ref.shape[-3]
    g_flat = ref.reshape(*batch_shape, g_ch, TILES_PAD)
    g_out = g_flat.gather(-1, p.unsqueeze(-2).expand(*batch_shape, g_ch, TILES_PAD))
    ch_dir = g_out[..., 8:12, :].gather(-2, dp.unsqueeze(-1).expand(*batch_shape, 4, TILES_PAD))
    out["grid"] = torch.cat([g_out[..., :8, :], ch_dir, g_out[..., 12:, :]], dim=-2).reshape(ref.shape)

    # 2. dir_bias [..., 12, 140, 4, 12] OR [..., 140, 4, 12]
    if "dir_bias" in obs:
        db = obs["dir_bias"]
        n_extra = db.ndim - len(batch_shape)
        if n_extra == 4:
            S, T, nD, C = db.shape[-4:]
            p_db = p.unsqueeze(-2).unsqueeze(-1).unsqueeze(-1).expand(*batch_shape, S, T, nD, C)
            db_t = db.gather(-3, p_db)
            dp_db = dp.unsqueeze(-2).unsqueeze(-2).unsqueeze(-1).expand(*batch_shape, S, T, nD, C)
            out["dir_bias"] = db_t.gather(-2, dp_db)
        elif n_extra == 3:
            T, nD, C = db.shape[-3:]
            p_db = p.unsqueeze(-1).unsqueeze(-1).expand(*batch_shape, T, nD, C)
            db_t = db.gather(-3, p_db)
            dp_db = dp.unsqueeze(-2).unsqueeze(-1).expand(*batch_shape, T, nD, C)
            out["dir_bias"] = db_t.gather(-2, dp_db)
        else:
            raise ValueError(f"Unexpected dir_bias shape {tuple(db.shape)} for batch_shape={batch_shape}")

    # 3. mask_tile [..., 12, 140]
    if "mask_tile" in obs:
        mt = obs["mask_tile"]
        S = mt.shape[-2]
        out["mask_tile"] = mt.gather(-1, p.unsqueeze(-2).expand(*batch_shape, S, TILES_PAD))

    # 4. entities [..., 16, 18] & entity_tiles [..., 16] (valid mask at last index -1 = 17)
    ent_valid = None
    ent_mapped = None
    if "entities" in obs:
        ent_valid = obs["entities"][..., -1] > 0.5
    if "entity_tiles" in obs:
        et = obs["entity_tiles"]
        mapped = p.gather(-1, et.long().clamp(0, TILES_PAD - 1)).to(dtype=et.dtype)
        ent_mapped = torch.where(ent_valid, mapped, et) if ent_valid is not None else mapped
        out["entity_tiles"] = ent_mapped
    if "entities" in obs:
        ent = obs["entities"].clone()
        if ent_mapped is not None:
            inv_hm1 = 1.0 / (hw[..., 0] - 1).clamp(min=1).to(dtype=ent.dtype).unsqueeze(-1)
            inv_wm1 = 1.0 / (hw[..., 1] - 1).clamp(min=1).to(dtype=ent.dtype).unsqueeze(-1)
            et_l = ent_mapped.long()
            r_new = (et_l // W_PAD).to(dtype=ent.dtype) * inv_hm1
            c_new = (et_l % W_PAD).to(dtype=ent.dtype) * inv_wm1
            ent[..., 0] = torch.where(ent_valid, r_new, ent[..., 0])
            ent[..., 1] = torch.where(ent_valid, c_new, ent[..., 1])
        else:
            vf_e = v_flip.unsqueeze(-1) & ent_valid
            hf_e = h_flip.unsqueeze(-1) & ent_valid
            ent[..., 0] = torch.where(vf_e, 1.0 - ent[..., 0], ent[..., 0])
            ent[..., 1] = torch.where(hf_e, 1.0 - ent[..., 1], ent[..., 1])
        out["entities"] = ent

    # 5. events [..., 64, 15] & event_tiles [..., 64]
    ev_spatial_valid = None
    ev_mapped = None
    if "events" in obs:
        ev_orig = obs["events"]
        ev_spatial_valid = (ev_orig[..., 14] > 0.5) & (ev_orig[..., 5] < 0.5)
    if "event_tiles" in obs:
        evt = obs["event_tiles"]
        mapped = p.gather(-1, evt.long().clamp(0, TILES_PAD - 1)).to(dtype=evt.dtype)
        ev_mapped = torch.where(ev_spatial_valid, mapped, evt) if ev_spatial_valid is not None else mapped
        out["event_tiles"] = ev_mapped
    if "events" in obs:
        ev = obs["events"].clone()
        if ev_mapped is not None:
            inv_hm1 = 1.0 / (hw[..., 0] - 1).clamp(min=1).to(dtype=ev.dtype).unsqueeze(-1)
            inv_wm1 = 1.0 / (hw[..., 1] - 1).clamp(min=1).to(dtype=ev.dtype).unsqueeze(-1)
            evt_l = ev_mapped.long()
            r_new = (evt_l // W_PAD).to(dtype=ev.dtype) * inv_hm1
            c_new = (evt_l % W_PAD).to(dtype=ev.dtype) * inv_wm1
            ev[..., 8] = torch.where(ev_spatial_valid, r_new, ev[..., 8])
            ev[..., 9] = torch.where(ev_spatial_valid, c_new, ev[..., 9])
        else:
            vf_ev = v_flip.unsqueeze(-1) & ev_spatial_valid
            hf_ev = h_flip.unsqueeze(-1) & ev_spatial_valid
            ev[..., 8] = torch.where(vf_ev, 1.0 - ev[..., 8], ev[..., 8])
            ev[..., 9] = torch.where(hf_ev, 1.0 - ev[..., 9], ev[..., 9])
        out["events"] = ev

    # 6. squad_tiles [..., 12] (transform only deployed slots: squad[..., 61] > 0.5 in V12!)
    if "squad_tiles" in obs:
        sqt = obs["squad_tiles"]
        mapped = p.gather(-1, sqt.long().clamp(0, TILES_PAD - 1)).to(dtype=sqt.dtype)
        if "squad" in obs:
            deployed = obs["squad"][..., SQ_DEPLOYED_IDX] > 0.5
            out["squad_tiles"] = torch.where(deployed, mapped, sqt)
        else:
            out["squad_tiles"] = torch.where(sqt > 0, mapped, sqt)

    # 7. range_grid [..., 12, 2, 9, 11]: odd-parity reflections flip dim=-2 (H=9, dy -> -dy)
    if "range_grid" in obs:
        out["range_grid"] = apply_klein4_range_grid_torch(obs["range_grid"], sym_t, batch_shape=batch_shape)

    # 8. stage_idx -> sym_global_stage_idx
    if "stage_idx" in obs:
        out["stage_idx"] = out_sym_g.to(dtype=obs["stage_idx"].dtype)
    elif base_stage_idx is not None:
        out["stage_idx"] = out_sym_g.to(dtype=torch.int32)

    return out


def apply_klein4_act_torch(
    act: torch.Tensor,
    sym: torch.Tensor | int,
    tile_perm: torch.Tensor,
    dir_perm: torch.Tensor,
    stage_idx: torch.Tensor | int | None = None,
    stage_idx_is_sym: bool = False,
) -> torch.Tensor:
    """Self-inverse Klein-4 involution on action tensor `act [..., 4]` (`[a5, a_slot, a_tile, a_dir]`)."""
    assert act.shape[-1] == 4, f"Expected act[..., 4], got {tuple(act.shape)}"
    batch_shape = act.shape[:-1]
    device = act.device

    tp = tile_perm.to(device=device, dtype=torch.long)
    dp_tbl = dir_perm.to(device=device, dtype=torch.long)

    if isinstance(sym, torch.Tensor):
        sym_t = sym.to(device=device, dtype=torch.long)
    else:
        sym_t = torch.tensor(int(sym), device=device, dtype=torch.long)
    if sym_t.shape != batch_shape:
        sym_t = sym_t.expand(batch_shape)

    if tp.ndim == 3 and tp.shape[-2:] == (4, TILES_PAD) and stage_idx is not None:
        _, base_g, _ = _resolve_batch_sym_and_stage_torch(
            batch_shape, device, sym_t, stage_idx, tp.shape[0], stage_idx_is_sym
        )
        p = tp[base_g, sym_t]
    elif tp.shape[-1] == TILES_PAD:
        p = tp.expand(*batch_shape, TILES_PAD)
    else:
        raise ValueError(
            f"Pass either per-sample tile_perm (*B, 140) or full table (N_s+1, 4, 140) with stage_idx; got {tuple(tp.shape)}"
        )

    dp = dp_tbl[sym_t] if dp_tbl.ndim == 2 and dp_tbl.shape == (4, 4) else dp_tbl.expand(*batch_shape, 4)

    out = act.clone()
    is_deploy = act[..., 0] == 1
    tile_old = act[..., 2].long().clamp(0, TILES_PAD - 1)
    dir_old = act[..., 3].long().clamp(0, 3)
    tile_new = p.gather(-1, tile_old.unsqueeze(-1)).squeeze(-1).to(dtype=act.dtype)
    dir_new = dp.gather(-1, dir_old.unsqueeze(-1)).squeeze(-1).to(dtype=act.dtype)

    out[..., 2] = torch.where(is_deploy, tile_new, act[..., 2])
    out[..., 3] = torch.where(is_deploy, dir_new, act[..., 3])
    return out


def apply_klein4_obs_np(
    obs: dict[str, np.ndarray],
    sym: np.ndarray | int,
    stage_hw: np.ndarray | torch.Tensor,
    tile_perm: np.ndarray | torch.Tensor,
    dir_perm: np.ndarray | torch.Tensor,
    base_stage_idx: np.ndarray | int | None = None,
    stage_idx_is_sym: bool = False,
) -> dict[str, np.ndarray]:
    """NumPy Klein-4 transform for CPU BC episodes, Draft `grid0`, and offline evaluation."""
    obs_t = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in obs.items()}
    hw_t = stage_hw if isinstance(stage_hw, torch.Tensor) else torch.from_numpy(np.asarray(stage_hw, dtype=np.int64))
    tp_t = tile_perm if isinstance(tile_perm, torch.Tensor) else torch.from_numpy(np.asarray(tile_perm, dtype=np.int64))
    dp_t = dir_perm if isinstance(dir_perm, torch.Tensor) else torch.from_numpy(np.asarray(dir_perm, dtype=np.int64))
    sym_arg = torch.from_numpy(np.asarray(sym, dtype=np.int64)) if isinstance(sym, np.ndarray) else int(sym)
    si_arg = (
        torch.from_numpy(np.asarray(base_stage_idx, dtype=np.int64))
        if isinstance(base_stage_idx, np.ndarray)
        else base_stage_idx
    )
    out_t = apply_klein4_obs_torch(
        obs_t, sym_arg, hw_t, tp_t, dp_t, base_stage_idx=si_arg, stage_idx_is_sym=stage_idx_is_sym
    )
    return {k: v.numpy() for k, v in out_t.items()}


def apply_klein4_act_np(
    act: np.ndarray,
    sym: np.ndarray | int,
    tile_perm: np.ndarray | torch.Tensor,
    dir_perm: np.ndarray | torch.Tensor,
    stage_idx: np.ndarray | int | None = None,
    stage_idx_is_sym: bool = False,
) -> np.ndarray:
    """NumPy Klein-4 action involution for CPU BC episodes."""
    act_t = torch.from_numpy(np.ascontiguousarray(act))
    tp_t = tile_perm if isinstance(tile_perm, torch.Tensor) else torch.from_numpy(np.asarray(tile_perm, dtype=np.int64))
    dp_t = dir_perm if isinstance(dir_perm, torch.Tensor) else torch.from_numpy(np.asarray(dir_perm, dtype=np.int64))
    sym_arg = torch.from_numpy(np.asarray(sym, dtype=np.int64)) if isinstance(sym, np.ndarray) else int(sym)
    si_arg = (
        torch.from_numpy(np.asarray(stage_idx, dtype=np.int64))
        if isinstance(stage_idx, np.ndarray)
        else stage_idx
    )
    return apply_klein4_act_torch(
        act_t, sym_arg, tp_t, dp_t, stage_idx=si_arg, stage_idx_is_sym=stage_idx_is_sym
    ).numpy()


def apply_klein4_bc_episode(
    obs: dict[str, np.ndarray],
    act: np.ndarray,
    sym: int,
    global_stage_idx: int,
    stage_hw: np.ndarray | torch.Tensor,
    tile_perm: np.ndarray | torch.Tensor,
    dir_perm: np.ndarray | torch.Tensor,
) -> tuple[dict[str, np.ndarray], np.ndarray, int]:
    """Transform a complete V12.0 BC episode `(obs[L,...], act[L,4])` under symmetry `sym in {0..3}`."""
    L = act.shape[0]
    g_arr = np.full((L,), int(global_stage_idx), dtype=np.int64)
    obs_sym = apply_klein4_obs_np(obs, int(sym), stage_hw, tile_perm, dir_perm, base_stage_idx=g_arr)
    act_sym = apply_klein4_act_np(act, int(sym), tile_perm, dir_perm, stage_idx=g_arr)
    sym_gsi = int(encode_sym_stage_idx(int(global_stage_idx), int(sym)))
    return obs_sym, act_sym, sym_gsi


def _self_test() -> None:
    """Bit-for-bit involution test `T(T(x)) == x` & group homomorphism across ALL 4 symmetries & V12 fields."""
    rng = np.random.default_rng(2026)
    dummy_stages = {
        "st_a": {
            "height": 7,
            "width": 11,
            "tiles": [[{"key": "tile_road", "buildable": "MELEE", "passable": "ALL"} for _ in range(11)] for _ in range(7)],
            "routes": [{"motion": "WALK", "start": {"row": 0, "col": 0}, "end": {"row": 6, "col": 10}, "checkpoints": []}],
        },
        "st_b": {
            "height": 9,
            "width": 13,
            "tiles": [[{"key": "tile_road", "buildable": "RANGED", "passable": "ALL"} for _ in range(13)] for _ in range(9)],
            "routes": [{"motion": "WALK", "start": {"row": 1, "col": 2}, "end": {"row": 8, "col": 12}, "checkpoints": []}],
        },
    }
    sids = ["st_a", "st_b"]
    stage_hw, tile_perm, dir_perm = build_klein4_stage_meta(dummy_stages, sids)
    pb_tbl = build_klein4_pair_bias_table(dummy_stages, sids, dtype=torch.float32)

    assert tuple(stage_hw.shape) == (3, 2)
    assert tuple(tile_perm.shape) == (3, 4, 140)
    assert tuple(dir_perm.shape) == (4, 4)
    assert tuple(pb_tbl.shape) == (9, 140, 140, 4)
    assert torch.all(pb_tbl[0] == 0.0)

    for g in range(3):
        for s in range(4):
            p = tile_perm[g, s]
            assert torch.equal(p[p], torch.arange(TILES_PAD))
            d = dir_perm[s]
            assert torch.equal(d[d], torch.arange(4))

    B = 4
    stage_idx = torch.tensor([1, 2, 1, 2], dtype=torch.int32)
    grid = torch.zeros((B, GRID_CH, H_PAD, W_PAD), dtype=torch.float32)
    squad = torch.zeros((B, N_SLOTS, SQUAD_DIM), dtype=torch.float32)
    squad_tiles = torch.zeros((B, N_SLOTS), dtype=torch.int16)
    range_grid = torch.zeros((B, N_SLOTS, RANGE_CH, RANGE_H, RANGE_W), dtype=torch.uint8)
    entities = torch.zeros((B, N_ENTITIES, ENTITY_DIM), dtype=torch.float32)
    entity_tiles = torch.zeros((B, N_ENTITIES), dtype=torch.int16)
    events = torch.zeros((B, 64, 15), dtype=torch.float32)
    event_tiles = torch.zeros((B, 64), dtype=torch.int16)
    mask_tile = torch.zeros((B, N_SLOTS, TILES_PAD), dtype=torch.float32)
    dir_bias = torch.zeros((B, N_SLOTS, TILES_PAD, 4, DIR_GEOM_DIMS), dtype=torch.uint8)
    act = torch.zeros((B, 4), dtype=torch.int64)

    for b in range(B):
        H, W = int(stage_hw[stage_idx[b], 0]), int(stage_hw[stage_idx[b], 1])
        grid[b, :, :H, :W] = torch.from_numpy(rng.random((GRID_CH, H, W)).astype(np.float32))
        for k in range(6):
            r, c = int(rng.integers(0, H)), int(rng.integers(0, W))
            squad[b, k, SQ_DEPLOYED_IDX] = 1.0
            squad_tiles[b, k] = r * W_PAD + c
        # Deliberately asymmetric range_grid (top row vs bottom row) to verify flip semantics
        range_grid[b, :, 0, 1, 5] = 1
        range_grid[b, :, 1, 2, 7] = 1
        for ei in range(10):
            r, c = int(rng.integers(0, H)), int(rng.integers(0, W))
            entities[b, ei, 0] = r / max(1, H - 1)
            entities[b, ei, 1] = c / max(1, W - 1)
            entities[b, ei, 15] = 1.0
            entities[b, ei, 16] = 0.5
            entities[b, ei, 17] = 1.0
            entity_tiles[b, ei] = r * W_PAD + c
        for evi in range(6):
            r, c = int(rng.integers(0, H)), int(rng.integers(0, W))
            events[b, evi, 0] = 1.0
            events[b, evi, 8] = r / max(1, H - 1)
            events[b, evi, 9] = c / max(1, W - 1)
            events[b, evi, 14] = 1.0
            event_tiles[b, evi] = r * W_PAD + c
        events[b, 6, 5] = 1.0
        events[b, 6, 14] = 1.0
        for r in range(H):
            for c in range(W):
                t = r * W_PAD + c
                mask_tile[b, :, t] = 1.0
                dir_bias[b, :, t] = torch.from_numpy(rng.integers(0, 255, size=(N_SLOTS, 4, DIR_GEOM_DIMS), dtype=np.uint8))
        ar, ac = int(rng.integers(0, H)), int(rng.integers(0, W))
        act[b] = torch.tensor([1 if b % 2 == 0 else 2, b % N_SLOTS, ar * W_PAD + ac, int(rng.integers(0, 4))])

    obs = {
        "grid": grid,
        "squad": squad,
        "squad_tiles": squad_tiles,
        "range_grid": range_grid,
        "entities": entities,
        "entity_tiles": entity_tiles,
        "events": events,
        "event_tiles": event_tiles,
        "mask_tile": mask_tile,
        "dir_bias": dir_bias,
        "stage_idx": stage_idx,
    }

    for s in range(4):
        obs1 = apply_klein4_obs_torch(obs, s, stage_hw, tile_perm, dir_perm)
        obs2 = apply_klein4_obs_torch(obs1, s, stage_hw, tile_perm, dir_perm, stage_idx_is_sym=True)
        obs_id = apply_klein4_obs_torch(obs, 0, stage_hw, tile_perm, dir_perm)
        for k in obs:
            assert torch.equal(obs2[k], obs_id[k]), f"Bit-exact T(T(obs[{k}])) mismatch for sym={s}"

        if s in (1, 2):
            assert torch.equal(obs1["range_grid"], torch.flip(range_grid, dims=(-2,))), f"sym={s} must flip range_grid dim=-2"
            assert not torch.equal(obs1["range_grid"], range_grid), f"Asymmetric range_grid should change for sym={s}"
        else:
            assert torch.equal(obs1["range_grid"], range_grid), f"sym={s} must preserve range_grid"

        act1 = apply_klein4_act_torch(act, s, tile_perm, dir_perm, stage_idx=stage_idx)
        act2 = apply_klein4_act_torch(act1, s, tile_perm, dir_perm, stage_idx=stage_idx)
        assert torch.equal(act2, act), f"Bit-exact T(T(act)) mismatch for sym={s}"

        obs_4d = {**obs, "dir_bias": dir_bias[:, 0]}
        o4_1 = apply_klein4_obs_torch(obs_4d, s, stage_hw, tile_perm, dir_perm)
        o4_2 = apply_klein4_obs_torch(o4_1, s, stage_hw, tile_perm, dir_perm, stage_idx_is_sym=True)
        assert torch.equal(o4_2["dir_bias"], obs_4d["dir_bias"]), f"4D dir_bias T(T(x)) mismatch for sym={s}"

        for b in range(B):
            g_sym = int(obs1["stage_idx"][b])
            g_id = int(obs_id["stage_idx"][b])
            p = tile_perm[int(stage_idx[b]), s]
            expected_pb = pb_tbl[g_id][p][:, p]
            assert torch.equal(pb_tbl[g_sym], expected_pb), f"pair_bias_table equivariance failed for sym={s}"

    # Verify group homomorphism: T_1(T_2(obs)) == T_3(obs)
    o_2 = apply_klein4_obs_torch(obs, 2, stage_hw, tile_perm, dir_perm)
    o_12 = apply_klein4_obs_torch(o_2, 1, stage_hw, tile_perm, dir_perm, stage_idx_is_sym=True)
    o_3 = apply_klein4_obs_torch(obs, 3, stage_hw, tile_perm, dir_perm)
    for k in obs:
        assert torch.equal(o_12[k], o_3[k]), f"Group homomorphism T_1(T_2(obs[{k}])) != T_3(obs[{k}])"

    # Verify mixed per-batch sym tensor on range_grid
    mixed_sym = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    o_mix1 = apply_klein4_obs_torch(obs, mixed_sym, stage_hw, tile_perm, dir_perm)
    o_mix2 = apply_klein4_obs_torch(o_mix1, mixed_sym, stage_hw, tile_perm, dir_perm, stage_idx_is_sym=True)
    o_id_all = apply_klein4_obs_torch(obs, 0, stage_hw, tile_perm, dir_perm)
    for k in obs:
        assert torch.equal(o_mix2[k], o_id_all[k]), f"Mixed-sym involution failed on {k}"
    assert torch.equal(o_mix1["range_grid"][0], range_grid[0])
    assert torch.equal(o_mix1["range_grid"][1], torch.flip(range_grid[1], dims=(-2,)))
    assert torch.equal(o_mix1["range_grid"][2], torch.flip(range_grid[2], dims=(-2,)))
    assert torch.equal(o_mix1["range_grid"][3], range_grid[3])

    obs_np = {k: v.numpy() for k, v in obs.items() if k != "stage_idx"}
    obs_np["dir_bias"] = dir_bias[:, 0].numpy()
    for s in range(4):
        o_s, a_s, sg = apply_klein4_bc_episode(obs_np, act.numpy(), s, 1, stage_hw, tile_perm, dir_perm)
        assert sg == 1 + s
        o_ss = apply_klein4_obs_np(o_s, s, stage_hw, tile_perm, dir_perm, base_stage_idx=np.ones((B,), dtype=np.int64))
        a_ss = apply_klein4_act_np(a_s, s, tile_perm, dir_perm, stage_idx=np.ones((B,), dtype=np.int64))
        assert np.array_equal(o_ss["grid"], obs_np["grid"])
        assert np.array_equal(o_ss["dir_bias"], obs_np["dir_bias"])
        assert np.array_equal(o_ss["squad_tiles"], obs_np["squad_tiles"])
        assert np.array_equal(o_ss["range_grid"], obs_np["range_grid"])
        assert np.array_equal(a_ss, act.numpy())

    print("symmetry_v12.py self-test PASSED: bit-exact T(T(x))==x & T1(T2)==T3 across 12 slots, 16 entities & range_grid!")


if __name__ == "__main__":
    _self_test()
