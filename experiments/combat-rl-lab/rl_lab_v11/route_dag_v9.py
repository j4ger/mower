"""V9a-1 Route-DAG Pairwise Attention Bias Precomputation.

Precomputes a static [N_stages + 1, 140, 140, 4] tensor ONCE at startup (~27 MB in fp16)
encoding exact Arknights map topology for the 2L GridSelfAttnBlock:
  ch0: upstream-downstream signed path progress delta in (-1, 1) (j downstream of i -> > 0)
  ch1: same-route co-occurrence indicator in {0, 1}
  ch2: 1-hop (1.0) / 2-hop (0.5) walkable ground adjacency
  ch3: ranged-to-road coverability (+1.0 for ranged tile i covering route/road tile j,
       -1.0 for road tile i covered by ranged tile j)

Never stored per-step in rollout or SIL buffers; gathered on the fly by global stage_idx!
"""
from collections import deque
import json
import math
import numpy as np
import torch


H_PAD = 10
W_PAD = 14
TILES_PAD = H_PAD * W_PAD
PAIR_BIAS_CH = 4


def _bfs_walk_path(
    walkable: np.ndarray,
    H: int,
    W: int,
    sr: int,
    sc: int,
    er: int,
    ec: int,
    allow_diag: bool,
) -> list[tuple[int, int]] | None:
    """Shortest path on walkable tiles from (sr, sc) to (er, ec), avoiding corner cutting."""
    sr = max(0, min(H - 1, sr))
    sc = max(0, min(W - 1, sc))
    er = max(0, min(H - 1, er))
    ec = max(0, min(W - 1, ec))
    if sr == er and sc == ec:
        return [(sr, sc)]

    prev = {}
    q = deque([(sr, sc)])
    prev[(sr, sc)] = None
    dirs4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
    dirs8 = dirs4 + ((-1, -1), (-1, 1), (1, -1), (1, 1))
    dirs = dirs8 if allow_diag else dirs4

    while q:
        r, c = q.popleft()
        if r == er and c == ec:
            path = []
            cur = (r, c)
            while cur is not None:
                path.append(cur)
                cur = prev[cur]
            path.reverse()
            return path
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= H or nc < 0 or nc >= W:
                continue
            if (nr, nc) in prev:
                continue
            if not (walkable[nr, nc] or (nr == er and nc == ec)):
                continue
            # Prevent diagonal corner-cutting across blocked tiles
            if dr != 0 and dc != 0:
                if not (walkable[r + dr, c] and walkable[r, c + dc]):
                    continue
            prev[(nr, nc)] = (r, c)
            q.append((nr, nc))
    return None


def _line_tiles(H: int, W: int, sr: int, sc: int, er: int, ec: int) -> list[tuple[int, int]]:
    """Sampled straight-line tile sequence for FLY routes or disconnected fallbacks."""
    dr = er - sr
    dc = ec - sc
    steps = max(1, int(math.ceil(math.hypot(dr, dc) * 2.5)))
    seq = []
    for s in range(steps + 1):
        rr = max(0, min(H - 1, int(round(sr + (dr * s) / steps))))
        cc = max(0, min(W - 1, int(round(sc + (dc * s) / steps))))
        if not seq or seq[-1] != (rr, cc):
            seq.append((rr, cc))
    return seq


def compute_stage_pair_bias(level: dict, h_pad: int = H_PAD, w_pad: int = W_PAD) -> np.ndarray:
    """Compute [h_pad*w_pad, h_pad*w_pad, 4] float32 Route-DAG pairwise bias for one stage."""
    T = h_pad * w_pad
    out = np.zeros((T, T, PAIR_BIAS_CH), dtype=np.float32)

    H = min(int(level.get("height", 0)), h_pad)
    W = min(int(level.get("width", 0)), w_pad)
    tiles = level.get("tiles", [])
    if H <= 0 or W <= 0 or not tiles:
        return out

    walkable = np.zeros((H, W), dtype=bool)
    ranged_build = np.zeros((H, W), dtype=bool)
    valid_pad = np.zeros(T, dtype=bool)
    ranged_pad = np.zeros(T, dtype=bool)
    walk_pad = np.zeros(T, dtype=bool)

    for r in range(H):
        row = tiles[r]
        for c in range(W):
            t = row[c]
            idx = r * w_pad + c
            valid_pad[idx] = True
            tkey = t.get("key", "")
            is_walk = (t.get("passable") != "FLY_ONLY") and (tkey != "tile_forbidden")
            is_rng = t.get("buildable") in ("RANGED", "ALL")
            walkable[r, c] = is_walk
            ranged_build[r, c] = is_rng
            walk_pad[idx] = is_walk
            ranged_pad[idx] = is_rng

    # Trace every route into ordered pad tile indices for ch0 (upstream-downstream) & ch1 (same-route)
    delta_sum = np.zeros((T, T), dtype=np.float32)
    pair_cnt = np.zeros((T, T), dtype=np.float32)
    same_route = np.zeros((T, T), dtype=np.float32)
    on_route_pad = np.zeros(T, dtype=bool)

    for rt in level.get("routes", []) or []:
        st = rt.get("start")
        en = rt.get("end")
        if not st or not en:
            continue
        is_fly = rt.get("motion") == "FLY"
        allow_diag = bool(rt.get("allowDiagonal", True))

        cur_r, cur_c = int(st.get("row", 0)), int(st.get("col", 0))
        cps = list(rt.get("checkpoints") or []) + [{"type": "MOVE", "row": int(en.get("row", 0)), "col": int(en.get("col", 0))}]
        hidden = False
        first_pos: dict[int, int] = {}
        step_cursor = 0

        def _visit(rr: int, cc: int):
            nonlocal step_cursor
            if 0 <= rr < H and 0 <= cc < W:
                pidx = rr * w_pad + cc
                if pidx not in first_pos:
                    first_pos[pidx] = step_cursor
                on_route_pad[pidx] = True
            step_cursor += 1

        _visit(cur_r, cur_c)
        for cp in cps:
            ctype = cp.get("type", "")
            if ctype == "DISAPPEAR":
                hidden = True
                continue
            if ctype == "APPEAR_AT_POS":
                cur_r, cur_c = int(cp.get("row", cur_r)), int(cp.get("col", cur_c))
                hidden = False
                _visit(cur_r, cur_c)
                continue
            if ctype != "MOVE":
                continue
            nr, nc = int(cp.get("row", cur_r)), int(cp.get("col", cur_c))
            if not hidden:
                if is_fly:
                    seg = _line_tiles(H, W, cur_r, cur_c, nr, nc)
                else:
                    seg = _bfs_walk_path(walkable, H, W, cur_r, cur_c, nr, nc, allow_diag)
                    if seg is None:
                        seg = _line_tiles(H, W, cur_r, cur_c, nr, nc)
                for rr, cc in seg[1:]:
                    _visit(rr, cc)
            cur_r, cur_c = nr, nc

        if len(first_pos) >= 2:
            u = np.fromiter(first_pos.keys(), dtype=np.int64)
            pos_arr = np.fromiter(first_pos.values(), dtype=np.float32)
            # Signed path progress delta: j downstream of i => pos[j] - pos[i] > 0
            delta = np.tanh((pos_arr[None, :] - pos_arr[:, None]) / 6.0)
            ix = np.ix_(u, u)
            delta_sum[ix] += delta
            pair_cnt[ix] += 1.0
            same_route[ix] = 1.0
        elif len(first_pos) == 1:
            u0 = next(iter(first_pos.keys()))
            same_route[u0, u0] = 1.0

    # ch0: upstream-downstream signed path delta; ch1: same-route indicator
    out[:, :, 0] = np.where(pair_cnt > 0.0, delta_sum / np.maximum(pair_cnt, 1.0), 0.0)
    out[:, :, 1] = same_route

    # ch2: 1-hop (1.0) and 2-hop (0.5) 4-connected walkable adjacency
    adj1 = np.zeros((T, T), dtype=bool)
    for r in range(H):
        for c in range(W):
            if not walkable[r, c]:
                continue
            i = r * w_pad + c
            if r + 1 < H and walkable[r + 1, c]:
                j = (r + 1) * w_pad + c
                adj1[i, j] = True
                adj1[j, i] = True
            if c + 1 < W and walkable[r, c + 1]:
                j = r * w_pad + (c + 1)
                adj1[i, j] = True
                adj1[j, i] = True
    adj2 = (adj1.astype(np.uint8) @ adj1.astype(np.uint8)) > 0
    np.fill_diagonal(adj2, False)
    adj2 &= ~adj1
    out[:, :, 2] = adj1.astype(np.float32) + 0.5 * adj2.astype(np.float32)

    # ch3: ranged-to-road coverability (+1.0 for ranged i -> road j, -1.0 for road i <- ranged j)
    # Union of 4-directional standard Arknights Sniper/Caster/Medic attack footprints
    road_pad = on_route_pad | walk_pad
    rr_idx = np.arange(T) // w_pad
    cc_idx = np.arange(T) % w_pad
    dr_abs = np.abs(rr_idx[:, None] - rr_idx[None, :])
    dc_abs = np.abs(cc_idx[:, None] - cc_idx[None, :])
    in_ranged_footprint = (
        ((dr_abs <= 3) & (dc_abs <= 1))
        | ((dc_abs <= 3) & (dr_abs <= 1))
        | ((dr_abs <= 2) & (dc_abs <= 2))
    )
    valid_pair = valid_pad[:, None] & valid_pad[None, :]
    fwd = ranged_pad[:, None] & road_pad[None, :] & in_ranged_footprint & valid_pair
    rev = road_pad[:, None] & ranged_pad[None, :] & in_ranged_footprint & valid_pair
    ch3 = np.where(fwd, 1.0, np.where(rev, -1.0, 0.0)).astype(np.float32)
    out[:, :, 3] = ch3

    # Guarantee zero on invalid padded tiles
    out *= valid_pair[:, :, None].astype(np.float32)
    return out


def build_pair_bias_table(
    stages_source: str | dict,
    stage_ids: list[str] | None = None,
    dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Precompute [N_stages + 1, 140, 140, 4] table ONCE at startup (last slot = all-zero fallback)."""
    if isinstance(stages_source, str):
        with open(stages_source, "r") as f:
            all_stages = json.load(f)
    else:
        all_stages = stages_source

    if stage_ids is None:
        stage_ids = list(all_stages.keys())

    n_stages = len(stage_ids)
    table_np = np.zeros((n_stages + 1, TILES_PAD, TILES_PAD, PAIR_BIAS_CH), dtype=np.float32)
    stage_to_idx: dict[str, int] = {}

    for idx, sid in enumerate(stage_ids):
        stage_to_idx[sid] = idx
        st = all_stages.get(sid)
        if st is not None:
            level = st["level"] if "level" in st else st
            table_np[idx] = compute_stage_pair_bias(level)

    if not np.isfinite(table_np).all():
        raise ValueError("Non-finite value detected in Route-DAG pair_bias_table!")

    table = torch.from_numpy(table_np).to(dtype=dtype).contiguous()
    return table, stage_to_idx
