"""Stratified 3-Star Self-Imitation Learning (SIL) Chunk Ring Buffer in CPU RAM.

Stores winning/3* rollout chunks in compact bfloat16/float16 CPU memory (52 GB available on Colab L4)
with a per-stage quota so easy Chapter 0-1 stages can never crowd out hard Chapter 4-7 / Chip victories.
"""
from collections import defaultdict, deque
import numpy as np
import torch


class GoldenSILBuffer:
    def __init__(self, max_chunks_per_stage: int = 12, max_total_chunks: int = 1200, chunk_len: int = 16):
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
        ret_arr: np.ndarray,              # [L] discounted Monte-Carlo / GAE returns
        h_mem_arr: np.ndarray,            # [L, n_latents, d_model]
    ):
        L = len(ret_arr)
        if L < self.chunk_len:
            return 0
        added = 0
        q = self.by_stage[stage_idx]
        # Slice non-overlapping chunks from the successful episode
        for s in range(0, L - self.chunk_len + 1, self.chunk_len):
            e = s + self.chunk_len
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
        # Soft global cap: trim the largest stage bucket if needed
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
        """Stratified sampling across all stages that have at least one golden chunk!"""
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
