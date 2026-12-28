"""V6.5 Fixed Stratified 3-Star Self-Imitation Learning (SIL) Chunk Ring Buffer.

Fixes all V6 audit bugs:
1. Right-aligns the final winning chunk [L-C : L] when L % C != 0 so done=1 & +8.0 terminal frames are NEVER dropped!
2. Maps BC seed episodes to REAL train_stage indices (0..118) instead of fake 1000+ei buckets!
3. Stores real forward-pass h_mem (never zero/stale cross-episode memory).
"""
from collections import defaultdict, deque
import numpy as np
import torch


class GoldenSILBufferV65:
    def __init__(self, max_chunks_per_stage: int = 10, max_total_chunks: int = 1000, chunk_len: int = 16):
        self.max_per_stage = max_chunks_per_stage
        self.max_total = max_total_chunks
        self.chunk_len = chunk_len
        self.by_stage: dict[int, deque] = defaultdict(lambda: deque(maxlen=max_chunks_per_stage))
        self.total_chunks = 0

    def add_episode_chunks(
        self,
        stage_idx: int,
        obs_dict: dict[str, np.ndarray],  # each [L, ...]
        act_arr: np.ndarray,              # [L, 4]
        done_arr: np.ndarray,             # [L]
        ret_arr: np.ndarray,              # [L] PBRS-aligned returns!
        h_mem_arr: np.ndarray,            # [L, n_latents, d_model] exact per-step h_mem!
    ) -> int:
        L = len(ret_arr)
        C = self.chunk_len
        if L < C:
            return 0
        starts = list(range(0, L - C + 1, C))
        # Always include the final winning tail [L-C : L] containing done=1 & +8.0!
        if starts[-1] != L - C:
            starts.append(L - C)

        q = self.by_stage[stage_idx]
        added = 0
        for s in starts:
            e = s + C
            chunk = {
                "obs": {k: torch.from_numpy(v[s:e]).to(torch.bfloat16) for k, v in obs_dict.items()},
                "act": torch.from_numpy(act_arr[s:e].astype(np.int64)),
                "done": torch.from_numpy(done_arr[s:e].astype(np.float32)),
                "ret": torch.from_numpy(ret_arr[s:e].astype(np.float32)),
                "h_init": torch.from_numpy(h_mem_arr[s].astype(np.float32)),
            }
            was_full = len(q) == q.maxlen
            q.append(chunk)
            if not was_full:
                self.total_chunks += 1
            added += 1

        while self.total_chunks > self.max_total:
            biggest_si = max(self.by_stage, key=lambda k: len(self.by_stage[k]))
            if len(self.by_stage[biggest_si]) <= 1:
                break
            self.by_stage[biggest_si].popleft()
            self.total_chunks -= 1
        return added

    def can_sample(self, min_chunks: int = 32) -> bool:
        return self.total_chunks >= min_chunks

    def sample_batch(self, batch_chunks: int, device: torch.device, obs_dtype: torch.dtype = torch.bfloat16):
        valid_stages = [si for si, q in self.by_stage.items() if len(q) > 0]
        chosen = []
        for _ in range(batch_chunks):
            si = valid_stages[np.random.randint(len(valid_stages))]
            q = self.by_stage[si]
            chosen.append(q[np.random.randint(len(q))])

        obs_keys = list(chosen[0]["obs"].keys())
        obs_seq = {
            k: torch.stack([c["obs"][k] for c in chosen], dim=1).to(device=device, dtype=obs_dtype, non_blocking=True)
            for k in obs_keys
        }
        act_seq = torch.stack([c["act"] for c in chosen], dim=1).to(device=device, non_blocking=True)
        done_seq = torch.stack([c["done"] for c in chosen], dim=1).to(device=device, non_blocking=True)
        ret_seq = torch.stack([c["ret"] for c in chosen], dim=1).to(device=device, non_blocking=True)
        h_init = torch.stack([c["h_init"] for c in chosen], dim=0).to(device=device, non_blocking=True)
        return obs_seq, act_seq, done_seq, ret_seq, h_init

    def stats(self) -> dict:
        return {"stages_covered": sum(1 for q in self.by_stage.values() if q), "total_chunks": self.total_chunks}
