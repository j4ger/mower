"""V12.0 GPU-Resident Dual-Key Stratified SIL Ring Buffer (`DualKeySILBufferV12`).

Upgrades `DualKeySILBufferV11` for V12.0:
  - Frozen V12.0 dimensions:
      `N_SLOTS=12`, `N_ENTITIES=16`, `GRID_CH=38`, `SQUAD_DIM=74`, `GLOBAL_DIM=36`,
      `ENTITY_DIM=18`, `PRIV_DIM=36`, `DIR_GEOM_DIMS=12`, plus per-chunk `range_grid0 [M, 12, 2, 9, 11]` uint8
      (static across all C=32 steps of a chunk -> saves ~170 MB VRAM, expanded on sample_batch) and `squad_tiles [M, C, 12]` int16.
  - Preserves `max_bc_frac` tracking & whole-bucket `evict_bc_excess`, AND adds `min_bc_chunks` BC-floor
    protection so BC anchor chunks are never evicted below the configured floor during late RL training.
"""
from __future__ import annotations

import math
import numpy as np
import torch

from draft_skill_v12 import (
    H_PAD,
    W_PAD,
    TILES_PAD,
    N_SLOTS,
    GRID_CH,
    SQUAD_DIM,
    GLOBAL_DIM,
    N_ENTITIES,
    ENTITY_DIM,
    N_EVENTS,
    EVENT_DIM,
    DIR_GEOM_DIMS,
    PRIV_DIM,
    RANGE_CH,
    RANGE_H,
    RANGE_W,
)


class DualKeySILBufferV12:
    def __init__(
        self,
        device: torch.device,
        max_chunks_per_key: int = 24,
        max_total_chunks: int = 2400,
        chunk_len: int = 32,
        n_latents: int = 16,
        d_model: int = 448,
        store_dtype: torch.dtype | None = None,
        min_bc_chunks: int = 0,
    ):
        self.device = device
        self.max_chunks_per_key = max_chunks_per_key
        self.max_total_chunks = max_total_chunks
        self.chunk_len = chunk_len
        self.n_latents = n_latents
        self.d_model = d_model
        self.min_bc_chunks = max(0, int(min_bc_chunks))
        if store_dtype is None:
            store_dtype = (
                torch.bfloat16
                if (device.type == "cuda" and torch.cuda.is_bf16_supported())
                else torch.float16
            )
        self.store_dtype = store_dtype

        M, C = max_total_chunks, chunk_len
        self.bufs = {
            "grid": torch.empty((M, C, GRID_CH, H_PAD, W_PAD), device=device, dtype=store_dtype),
            "squad": torch.empty((M, C, N_SLOTS, SQUAD_DIM), device=device, dtype=store_dtype),
            "global": torch.empty((M, C, GLOBAL_DIM), device=device, dtype=torch.float32),
            "entities": torch.empty((M, C, N_ENTITIES, ENTITY_DIM), device=device, dtype=store_dtype),
            "entity_tiles": torch.empty((M, C, N_ENTITIES), device=device, dtype=torch.int16),
            "events0": torch.empty((M, N_EVENTS, EVENT_DIM), device=device, dtype=store_dtype),
            "event_tiles0": torch.empty((M, N_EVENTS), device=device, dtype=torch.int16),
            "squad_tiles": torch.zeros((M, C, N_SLOTS), device=device, dtype=torch.int16),
            "range_grid0": torch.zeros((M, N_SLOTS, RANGE_CH, RANGE_H, RANGE_W), device=device, dtype=torch.uint8),
            "mask_type": torch.empty((M, C, 4), device=device, dtype=store_dtype),
            "mask_slot": torch.empty((M, C, 4, N_SLOTS), device=device, dtype=store_dtype),
            "mask_tile": torch.empty((M, C, N_SLOTS, TILES_PAD), device=device, dtype=store_dtype),
            "dir_bias": torch.empty((M, C, TILES_PAD, 4, DIR_GEOM_DIMS), device=device, dtype=torch.uint8),
            "priv_obs": torch.zeros((M, C, PRIV_DIM), device=device, dtype=store_dtype),
            "stage_idx": torch.zeros((M,), device=device, dtype=torch.int32),
            "act": torch.empty((M, C, 4), device=device, dtype=torch.long),
            "done": torch.empty((M, C), device=device, dtype=torch.float32),
            "ret": torch.empty((M, C), device=device, dtype=torch.float32),
            "h_init": torch.empty((M, n_latents, d_model), device=device, dtype=store_dtype),
            "sample_weight": torch.ones((M,), device=device, dtype=torch.float32),
        }

        self.free_slots: list[int] = list(range(M - 1, -1, -1))
        # Keyed by (stage_bucket, is_try2, is_bc_int) so BC buckets can be cleanly tracked & evicted!
        self.by_key: dict[tuple[int, int, int], list[int]] = {}
        self.slot_is_bc = np.zeros(M, dtype=np.bool_)
        self.slot_weight = np.ones(M, dtype=np.float32)
        self.total_chunks = 0

    def bc_chunk_count(self) -> int:
        return sum(len(v) for k, v in self.by_key.items() if k[2] == 1)

    def rl_chunk_count(self) -> int:
        return sum(len(v) for k, v in self.by_key.items() if k[2] == 0)

    def set_min_bc_chunks(self, min_bc_chunks: int) -> None:
        self.min_bc_chunks = max(0, int(min_bc_chunks))

    def _alloc_slot(self, bucket: list[int], is_bc: bool = False) -> int:
        if len(bucket) >= self.max_chunks_per_key:
            return bucket.pop(0)
        if self.free_slots:
            self.total_chunks += 1
            return self.free_slots.pop()

        bc_keys = [k for k, v in self.by_key.items() if k[2] == 1 and len(v) > 0]
        rl_keys = [k for k, v in self.by_key.items() if k[2] == 0 and len(v) > 0]
        n_bc = sum(len(self.by_key[k]) for k in bc_keys)

        # Protect BC floor: only evict BC slots when strictly above `min_bc_chunks` (or no RL slots exist)
        if bc_keys and (n_bc > self.min_bc_chunks or not rl_keys):
            largest_k = max(bc_keys, key=lambda k: len(self.by_key[k]))
        elif rl_keys:
            largest_k = max(rl_keys, key=lambda k: len(self.by_key[k]))
        else:
            largest_k = max(
                (k for k, v in self.by_key.items() if len(v) > 0),
                key=lambda k: len(self.by_key[k]),
            )
        return self.by_key[largest_k].pop(0)

    def _as_dev(self, x, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.to(device=self.device, dtype=dtype, non_blocking=True)
        return torch.from_numpy(np.ascontiguousarray(x)).to(device=self.device, dtype=dtype, non_blocking=True)

    @torch.no_grad()
    def add_episode_chunks(
        self,
        stage_idx: int,
        is_try2: int,
        obs_dict: dict,
        act_arr,
        done_arr,
        ret_arr,
        h_mem_arr,
        global_stage_idx: int | None = None,
        is_bc: bool = False,
        sample_weight: float = 1.0,
    ) -> int:
        """Store winning 3* chunks with `range_grid`, `priv_obs`, `is_bc`, and `sample_weight`."""
        L = len(ret_arr)
        C = self.chunk_len
        if L < C:
            return 0
        starts = list(range(0, L - C + 1, C))
        if (L - C) not in starts:
            starts.append(L - C)

        done_t = self._as_dev(done_arr, torch.float32)
        done_np = done_t.cpu().numpy() if isinstance(done_arr, torch.Tensor) else np.asarray(done_arr)

        valid_starts = [s for s in starts if float(done_np[s : s + C - 1].max()) <= 0.5]
        if not valid_starts:
            return 0

        act_t = self._as_dev(act_arr, torch.long)
        ret_t = self._as_dev(ret_arr, torch.float32)
        h_t = self._as_dev(h_mem_arr, self.store_dtype)

        grid_t = self._as_dev(obs_dict["grid"], self.store_dtype)
        squad_t = self._as_dev(obs_dict["squad"], self.store_dtype)
        glob_t = self._as_dev(obs_dict["global"], torch.float32)
        ent_t = self._as_dev(obs_dict["entities"], self.store_dtype)
        et_t = self._as_dev(obs_dict["entity_tiles"], torch.int16)
        ev_t = self._as_dev(obs_dict["events"], self.store_dtype)
        evt_t = self._as_dev(obs_dict["event_tiles"], torch.int16)
        if "squad_tiles" in obs_dict and obs_dict["squad_tiles"] is not None:
            sqt_t = self._as_dev(obs_dict["squad_tiles"], torch.int16)
        else:
            sqt_t = torch.zeros((L, N_SLOTS), device=self.device, dtype=torch.int16)
        if "range_grid" in obs_dict and obs_dict["range_grid"] is not None:
            rg_t = self._as_dev(obs_dict["range_grid"], torch.uint8)
        else:
            rg_t = torch.zeros((L, N_SLOTS, RANGE_CH, RANGE_H, RANGE_W), device=self.device, dtype=torch.uint8)
        mt_t = self._as_dev(obs_dict["mask_type"], self.store_dtype)
        ms_t = self._as_dev(obs_dict["mask_slot"], self.store_dtype)
        ml_t = self._as_dev(obs_dict["mask_tile"], self.store_dtype)
        if "priv_obs" in obs_dict and obs_dict["priv_obs"] is not None:
            priv_t = self._as_dev(obs_dict["priv_obs"], self.store_dtype)
        else:
            priv_t = torch.zeros((L, PRIV_DIM), device=self.device, dtype=self.store_dtype)

        db_raw = self._as_dev(obs_dict["dir_bias"], torch.uint8)
        if db_raw.ndim == 5:
            slots = act_t[:, 1].clamp(0, db_raw.shape[1] - 1)
            db_t = db_raw[torch.arange(L, device=self.device), slots]
        else:
            db_t = db_raw

        gsi = int(global_stage_idx if global_stage_idx is not None else stage_idx)
        bc_int = 1 if is_bc else 0
        key = (int(stage_idx), int(is_try2), bc_int)
        bucket = self.by_key.setdefault(key, [])
        sw = float(sample_weight)

        added = 0
        for s in valid_starts:
            e = s + C
            idx = self._alloc_slot(bucket, is_bc=is_bc)
            self.bufs["grid"][idx].copy_(grid_t[s:e])
            self.bufs["squad"][idx].copy_(squad_t[s:e])
            self.bufs["global"][idx].copy_(glob_t[s:e])
            self.bufs["entities"][idx].copy_(ent_t[s:e])
            self.bufs["entity_tiles"][idx].copy_(et_t[s:e])
            self.bufs["events0"][idx].copy_(ev_t[s])
            self.bufs["event_tiles0"][idx].copy_(evt_t[s])
            self.bufs["squad_tiles"][idx].copy_(sqt_t[s:e])
            self.bufs["range_grid0"][idx].copy_(rg_t[s] if rg_t.ndim == 5 else rg_t)
            self.bufs["mask_type"][idx].copy_(mt_t[s:e])
            self.bufs["mask_slot"][idx].copy_(ms_t[s:e])
            self.bufs["mask_tile"][idx].copy_(ml_t[s:e])
            self.bufs["dir_bias"][idx].copy_(db_t[s:e])
            self.bufs["priv_obs"][idx].copy_(priv_t[s:e])
            self.bufs["stage_idx"][idx] = gsi
            self.bufs["act"][idx].copy_(act_t[s:e])
            self.bufs["done"][idx].copy_(done_t[s:e])
            self.bufs["ret"][idx].copy_(ret_t[s:e])
            self.bufs["h_init"][idx].copy_(h_t[s])
            self.bufs["sample_weight"][idx] = sw
            self.slot_is_bc[idx] = bool(is_bc)
            self.slot_weight[idx] = sw
            bucket.append(idx)
            added += 1
        return added

    def evict_bc_excess(self, max_bc_frac: float = 0.20, min_bc_chunks: int | None = None) -> int:
        """Evict BC chunks so `n_bc / (n_bc + n_rl) <= max_bc_frac` while strictly respecting `min_bc_chunks` floor."""
        floor_bc = self.min_bc_chunks if min_bc_chunks is None else max(0, int(min_bc_chunks))
        bc_keys = [k for k, v in self.by_key.items() if k[2] == 1 and len(v) > 0]
        n_bc = sum(len(self.by_key[k]) for k in bc_keys)
        n_rl = sum(len(v) for k, v in self.by_key.items() if k[2] == 0)
        if n_bc == 0 or n_rl == 0:
            return 0
        if max_bc_frac <= 0.0:
            max_bc = floor_bc
        elif max_bc_frac >= 1.0:
            return 0
        else:
            frac_cap = int(math.floor((max_bc_frac / (1.0 - max_bc_frac)) * n_rl))
            max_bc = max(floor_bc, frac_cap)

        if n_bc <= max_bc:
            return 0

        to_evict = n_bc - max_bc
        bc_keys.sort(key=lambda key: len(self.by_key[key]))
        evicted = 0
        for k in bc_keys:
            if evicted >= to_evict:
                break
            bucket = self.by_key.get(k)
            if not bucket:
                continue
            rem = to_evict - evicted
            if len(bucket) <= rem:
                for slot in bucket:
                    self.slot_is_bc[slot] = False
                    self.slot_weight[slot] = 1.0
                    self.free_slots.append(slot)
                    self.total_chunks -= 1
                    evicted += 1
                del self.by_key[k]
            else:
                # Partial eviction from this bucket so we never dip below `floor_bc`
                for _ in range(rem):
                    slot = bucket.pop(0)
                    self.slot_is_bc[slot] = False
                    self.slot_weight[slot] = 1.0
                    self.free_slots.append(slot)
                    self.total_chunks -= 1
                    evicted += 1
        return evicted

    def can_sample(self, min_chunks: int = 16) -> bool:
        return self.total_chunks >= min_chunks

    @torch.no_grad()
    def sample_batch(
        self,
        batch_chunks: int,
        device: torch.device | None = None,
        obs_dtype: torch.dtype = torch.float32,
        try2_ratio: float = 0.35,
        max_bc_draw_prob: float = 0.20,
        min_bc_draw_prob: float = 0.0,
    ):
        dev = device or self.device
        keys_t1_rl = [k for k, v in self.by_key.items() if k[1] == 0 and k[2] == 0 and len(v) > 0]
        keys_t1_bc = [k for k, v in self.by_key.items() if k[1] == 0 and k[2] == 1 and len(v) > 0]
        keys_t2 = [k for k, v in self.by_key.items() if k[1] == 1 and len(v) > 0]
        n_t1_keys = len(keys_t1_rl) + len(keys_t1_bc)
        n_t2 = len(keys_t2)
        eff_t2_ratio = min(try2_ratio, 0.05 * n_t2) if n_t1_keys > 0 else 1.0

        n_bc_chunks = sum(len(self.by_key[k]) for k in keys_t1_bc)
        n_rl_chunks = sum(len(self.by_key[k]) for k in keys_t1_rl)
        raw_bc_p = n_bc_chunks / max(1, n_bc_chunks + n_rl_chunks)
        bc_draw_prob = min(float(max_bc_draw_prob), max(float(min_bc_draw_prob), raw_bc_p)) if keys_t1_bc else 0.0

        chosen_idx = np.empty(batch_chunks, dtype=np.int64)
        for i in range(batch_chunks):
            use_t2 = (n_t2 > 0) and (n_t1_keys == 0 or np.random.rand() < eff_t2_ratio)
            if use_t2:
                pool = keys_t2
            elif keys_t1_rl and keys_t1_bc:
                pool = keys_t1_bc if (np.random.rand() < bc_draw_prob) else keys_t1_rl
            else:
                pool = keys_t1_rl if keys_t1_rl else keys_t1_bc
            k = pool[np.random.randint(len(pool))]
            b = self.by_key[k]
            chosen_idx[i] = b[np.random.randint(len(b))]

        idx_t = torch.from_numpy(chosen_idx).to(device=self.device, non_blocking=True)
        C = self.chunk_len

        def grab_seq(name: str, dt: torch.dtype) -> torch.Tensor:
            t = self.bufs[name].index_select(0, idx_t).transpose(0, 1)
            return t.to(device=dev, dtype=dt).contiguous()

        ev0 = self.bufs["events0"].index_select(0, idx_t).to(device=dev, dtype=obs_dtype)
        et0 = self.bufs["event_tiles0"].index_select(0, idx_t).to(device=dev, dtype=torch.int16)
        ev_seq = ev0.unsqueeze(0).expand(C, -1, -1, -1).contiguous()
        et_seq = et0.unsqueeze(0).expand(C, -1, -1).contiguous()

        rg0 = self.bufs["range_grid0"].index_select(0, idx_t).to(device=dev, dtype=torch.uint8)
        rg_seq = rg0.unsqueeze(0).expand(C, -1, -1, -1, -1, -1).contiguous()

        si0 = self.bufs["stage_idx"].index_select(0, idx_t).to(device=dev, dtype=torch.long)
        si_seq = si0.unsqueeze(0).expand(C, -1).contiguous()

        obs = {
            "grid": grab_seq("grid", obs_dtype),
            "squad": grab_seq("squad", obs_dtype),
            "global": grab_seq("global", obs_dtype),
            "entities": grab_seq("entities", obs_dtype),
            "entity_tiles": grab_seq("entity_tiles", torch.int16),
            "events": ev_seq,
            "event_tiles": et_seq,
            "squad_tiles": grab_seq("squad_tiles", torch.int16),
            "range_grid": rg_seq,
            "mask_type": grab_seq("mask_type", obs_dtype),
            "mask_slot": grab_seq("mask_slot", obs_dtype),
            "mask_tile": grab_seq("mask_tile", obs_dtype),
            "dir_bias": grab_seq("dir_bias", torch.uint8),
            "priv_obs": grab_seq("priv_obs", obs_dtype),
            "stage_idx": si_seq,
        }
        act = grab_seq("act", torch.long)
        done = grab_seq("done", torch.float32)
        ret = grab_seq("ret", torch.float32)
        h_init = self.bufs["h_init"].index_select(0, idx_t).to(device=dev, dtype=torch.float32).contiguous()
        sample_w = self.bufs["sample_weight"].index_select(0, idx_t).to(device=dev, dtype=torch.float32).contiguous()
        return obs, act, done, ret, h_init, sample_w

    def stats(self) -> dict:
        t1 = sum(len(v) for k, v in self.by_key.items() if k[1] == 0)
        t2 = sum(len(v) for k, v in self.by_key.items() if k[1] == 1)
        bc = sum(len(v) for k, v in self.by_key.items() if k[2] == 1)
        hindsight = sum(
            1
            for k, v in self.by_key.items()
            if k[2] == 0 and k[1] == 0
            for idx in v
            if self.slot_weight[idx] < 0.75
        )
        tot = max(1, self.total_chunks)
        return {
            "total": self.total_chunks,
            "t1_chunks": t1,
            "t2_chunks": t2,
            "bc_chunks": bc,
            "min_bc_chunks": self.min_bc_chunks,
            "bc_frac": round(bc / tot, 4) if self.total_chunks > 0 else 0.0,
            "hindsight_chunks": hindsight,
            "stages": len({k[0] for k, v in self.by_key.items() if len(v) > 0}),
        }
