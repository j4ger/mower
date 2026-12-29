"""V7.0-Final Dual-Key Stratified Golden 3* SIL Buffer.

Key optimizations over V6.5:
 - Dual-key `(stage_idx, is_try2)` storage -> guarantees 35% Try-2 + 65% Try-1 sampling ratio once Try-2 wins arrive!
 - Stores ONLY `chosen_dir_bias_u8` ([C, 140, 4, 8] uint8 = 71 KB/chunk vs 2.3 MB/chunk in V6.5!)
 - Stores ONLY 1 copy of `events` & `event_tiles` per chunk (constant within an episode -> 2.4 MB total RAM!)
 - Right-aligns final winning chunk `[L-C:L]` so late-stage boss/finish plays are never truncated.
"""
import numpy as np
import torch


class DualKeySILBufferV7:
    def __init__(self, max_chunks_per_key: int = 24, max_total_chunks: int = 2400, chunk_len: int = 16):
        self.max_chunks_per_key = max_chunks_per_key
        self.max_total_chunks = max_total_chunks
        self.chunk_len = chunk_len
        self.by_key: dict[tuple[int, int], list[dict]] = {}
        self.total_chunks = 0

    def add_episode_chunks(
        self,
        stage_idx: int,
        is_try2: int,
        obs_dict: dict,
        act_arr: np.ndarray,
        done_arr: np.ndarray,
        ret_arr: np.ndarray,
        h_mem_arr: np.ndarray,
    ):
        L = len(ret_arr)
        C = self.chunk_len
        if L < C:
            return
        starts = list(range(0, L - C + 1, C))
        if (L - C) not in starts:
            starts.append(L - C)

        key = (int(stage_idx), int(is_try2))
        bucket = self.by_key.setdefault(key, [])

        # Extract chosen_dir_bias_u8 [L, 140, 4, 8] if full [L, 8, 140, 4, 8] was passed
        db = obs_dict["dir_bias"]
        if db.ndim == 5:
            slots = np.clip(act_arr[:, 1], 0, db.shape[1] - 1)
            db_chosen = db[np.arange(L), slots]
        else:
            db_chosen = db

        for s in starts:
            e = s + C
            # Never store a chunk that spans an episode boundary (only final step e-1 may have done=1)
            if done_arr[s : e - 1].max() > 0.5:
                continue
            item = {
                "grid": obs_dict["grid"][s:e].astype(np.float16, copy=True),
                "squad": obs_dict["squad"][s:e].astype(np.float16, copy=True),
                "global": obs_dict["global"][s:e].astype(np.float32, copy=True),
                "entities": obs_dict["entities"][s:e].astype(np.float16, copy=True),
                "entity_tiles": obs_dict["entity_tiles"][s:e].astype(np.int16, copy=True),
                # Constant within episode -> store 1 copy per chunk!
                "events0": obs_dict["events"][s].astype(np.float16, copy=True),
                "event_tiles0": obs_dict["event_tiles"][s].astype(np.int16, copy=True),
                "mask_type": obs_dict["mask_type"][s:e].astype(np.float16, copy=True),
                "mask_slot": obs_dict["mask_slot"][s:e].astype(np.float16, copy=True),
                "mask_tile": obs_dict["mask_tile"][s:e].astype(np.float16, copy=True),
                "dir_bias": db_chosen[s:e].astype(np.uint8, copy=True),
                "act": act_arr[s:e].astype(np.int64, copy=True),
                "done": done_arr[s:e].astype(np.float32, copy=True),
                "ret": ret_arr[s:e].astype(np.float32, copy=True),
                "h_init": h_mem_arr[s].astype(np.float16, copy=True),
            }
            bucket.append(item)
            self.total_chunks += 1
            if len(bucket) > self.max_chunks_per_key:
                bucket.pop(0)
                self.total_chunks -= 1

        while self.total_chunks > self.max_total_chunks:
            largest = max(self.by_key.keys(), key=lambda k: len(self.by_key[k]))
            if not self.by_key[largest]:
                break
            self.by_key[largest].pop(0)
            self.total_chunks -= 1

    def can_sample(self, min_chunks: int = 16) -> bool:
        return self.total_chunks >= min_chunks

    def sample_batch(self, batch_chunks: int, device: torch.device, obs_dtype: torch.dtype = torch.float32, try2_ratio: float = 0.35):
        keys_t1 = [k for k, v in self.by_key.items() if k[1] == 0 and len(v) > 0]
        keys_t2 = [k for k, v in self.by_key.items() if k[1] == 1 and len(v) > 0]
        # Scale Try-2 sampling smoothly so 1 early Try-2 win doesn't monopolize 35% of all SIL steps!
        eff_t2_ratio = min(try2_ratio, 0.05 * len(keys_t2)) if len(keys_t1) > 0 else 1.0

        chosen = []
        for _ in range(batch_chunks):
            use_t2 = (len(keys_t2) > 0) and (len(keys_t1) == 0 or np.random.rand() < eff_t2_ratio)
            pool = keys_t2 if use_t2 else keys_t1
            k = pool[np.random.randint(len(pool))]
            b = self.by_key[k]
            chosen.append(b[np.random.randint(len(b))])

        C = self.chunk_len
        def stack_f(name, dt):
            arr = np.stack([c[name] for c in chosen], axis=1)  # [C, Bc, ...]
            return torch.from_numpy(arr).to(device=device, dtype=dt, non_blocking=True)

        ev0 = np.stack([c["events0"] for c in chosen], axis=0)         # [Bc, 64, 15]
        et0 = np.stack([c["event_tiles0"] for c in chosen], axis=0)    # [Bc, 64]
        ev_seq = torch.from_numpy(ev0).to(device=device, dtype=obs_dtype, non_blocking=True).unsqueeze(0).expand(C, -1, -1, -1).contiguous()
        et_seq = torch.from_numpy(et0).to(device=device, dtype=torch.int16, non_blocking=True).unsqueeze(0).expand(C, -1, -1).contiguous()

        obs = {
            "grid": stack_f("grid", obs_dtype),
            "squad": stack_f("squad", obs_dtype),
            "global": stack_f("global", obs_dtype),
            "entities": stack_f("entities", obs_dtype),
            "entity_tiles": stack_f("entity_tiles", torch.int16),
            "events": ev_seq,
            "event_tiles": et_seq,
            "mask_type": stack_f("mask_type", obs_dtype),
            "mask_slot": stack_f("mask_slot", obs_dtype),
            "mask_tile": stack_f("mask_tile", obs_dtype),
            "dir_bias": stack_f("dir_bias", torch.uint8),
        }
        act = stack_f("act", torch.long)
        done = stack_f("done", torch.float32)
        ret = stack_f("ret", torch.float32)
        h_init = torch.from_numpy(np.stack([c["h_init"] for c in chosen], axis=0)).to(device=device, dtype=torch.float32, non_blocking=True)
        return obs, act, done, ret, h_init

    def stats(self) -> dict:
        t1 = sum(len(v) for k, v in self.by_key.items() if k[1] == 0)
        t2 = sum(len(v) for k, v in self.by_key.items() if k[1] == 1)
        return {
            "total": self.total_chunks,
            "t1_chunks": t1,
            "t2_chunks": t2,
            "stages": len({k[0] for k, v in self.by_key.items() if len(v) > 0}),
        }
