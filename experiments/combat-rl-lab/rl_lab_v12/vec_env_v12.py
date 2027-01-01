"""V12.0 Vectorized @aue/sim Environment Client & BC Replay Streamer.

Exact frozen V12.0 sparse wire layout (4-byte aligned):
  Per env fixed header = 39,668 bytes:
    - float32[9276] (37,104 B): grid[38,10,14], squad[12,74], global[36], entities[16,18], events[64,15],
                                mask_type[4], mask_slot[4,12], mask_tile[12,140], priv_obs[36], meta[16]
                                (meta[9]=done_stage_idx, meta[14]=current obs_stage_idx, meta[15]=vision_coarse)
    - int16[92]     (   184 B): entity_tiles[16], event_tiles[64], squad_tiles[12]
    - uint8[2376]   ( 2,376 B): range_grid[12, 2, 9, 11]
    - uint16[2]     (     4 B): [deploySlotMask (12-bit), 0]
  Followed by popcount(deploySlotMask) * 6,720 uint8 bytes (ONLY deployable slots in ascending k=0..11 order),
  where each slot is dir_bias[140, 4, 12].

BC replay wire layout (46,348 bytes/step, 4-byte aligned):
  - float32[9267] (37,068 B): same 9260 obs floats + tail[7]
  - int16[92]     (   184 B): entity_tiles[16], event_tiles[64], squad_tiles[12]
  - uint8[2376]   ( 2,376 B): range_grid[12, 2, 9, 11]
  - uint8[6720]   ( 6,720 B): chosen_dir_bias_u8[140, 4, 12]
"""
from __future__ import annotations

import json
import selectors
import struct
import subprocess
import numpy as np

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False


H_PAD = 10
W_PAD = 14
TILES_PAD = H_PAD * W_PAD                  # 140
N_SLOTS = 12
GRID_CH = 38
OP_STATIC_DIM = 60
SQUAD_DYN_DIM = 14
SQUAD_DIM = OP_STATIC_DIM + SQUAD_DYN_DIM  # 74
SQ_DEPLOYED_IDX = OP_STATIC_DIM + 1        # 61
RANGE_CH = 2
RANGE_H = 9
RANGE_W = 11
RANGE_ORIGIN_Y = 4
RANGE_ORIGIN_X = 3
RANGE_CELLS = RANGE_CH * RANGE_H * RANGE_W  # 198
RANGE_GRID_U8 = N_SLOTS * RANGE_CELLS       # 2376
STAGE_PREVIEW_DIM = 16
GLOBAL_DIM = 20 + STAGE_PREVIEW_DIM         # 36
N_ENTITIES = 16
ENTITY_DIM = 18
N_EVENTS = 64
EVENT_DIM = 15
DIR_GEOM_DIMS = 12
PRIV_DIM = 36
DRAFT_PERF_DIM = 4
MAX_SKILLS = 3
SKILL_FEAT_DIM = 32
ROLE_COV_DIM = 10
ENV_META_FLOATS = 16

F32_OBS_LEN = (
    GRID_CH * TILES_PAD
    + N_SLOTS * SQUAD_DIM
    + GLOBAL_DIM
    + N_ENTITIES * ENTITY_DIM
    + N_EVENTS * EVENT_DIM
    + 4
    + 4 * N_SLOTS
    + N_SLOTS * TILES_PAD
    + PRIV_DIM
)  # 9260
assert F32_OBS_LEN == 9260, f"Unexpected F32_OBS_LEN: {F32_OBS_LEN}"

I16_OBS_LEN = N_ENTITIES + N_EVENTS + N_SLOTS              # 92
assert I16_OBS_LEN == 92, f"Unexpected I16_OBS_LEN: {I16_OBS_LEN}"

DIR_BIAS_ONE_U8 = TILES_PAD * 4 * DIR_GEOM_DIMS            # 6720
DIR_BIAS_ALL_U8 = N_SLOTS * DIR_BIAS_ONE_U8                # 80640

# Exact V12.0 fixed per-env wire header matching sim_worker_v12.mjs (39,668 bytes)
ENV_FIXED_DTYPE = np.dtype(
    [
        ("grid", "<f4", (GRID_CH, H_PAD, W_PAD)),
        ("squad", "<f4", (N_SLOTS, SQUAD_DIM)),
        ("global", "<f4", (GLOBAL_DIM,)),
        ("entities", "<f4", (N_ENTITIES, ENTITY_DIM)),
        ("events", "<f4", (N_EVENTS, EVENT_DIM)),
        ("mask_type", "<f4", (4,)),
        ("mask_slot", "<f4", (4, N_SLOTS)),
        ("mask_tile", "<f4", (N_SLOTS, TILES_PAD)),
        ("priv_obs", "<f4", (PRIV_DIM,)),
        ("meta", "<f4", (ENV_META_FLOATS,)),
        ("entity_tiles", "<i2", (N_ENTITIES,)),
        ("event_tiles", "<i2", (N_EVENTS,)),
        ("squad_tiles", "<i2", (N_SLOTS,)),
        ("range_grid", "u1", (N_SLOTS, RANGE_CH, RANGE_H, RANGE_W)),
        ("dir_hdr", "<u2", (2,)),
    ],
    align=False,
)
ENV_FIXED_BYTES = ENV_FIXED_DTYPE.itemsize
assert ENV_FIXED_BYTES == 39668, f"Unexpected ENV_FIXED_DTYPE size: {ENV_FIXED_BYTES}"
ENV_MAX_BYTES = ENV_FIXED_BYTES + DIR_BIAS_ALL_U8  # 120,308 bytes max

# Exact V12.0 BC step dtype matching bc_replay_worker_v12.mjs (46,348 bytes/step)
BC_STEP_DTYPE = np.dtype(
    [
        ("grid", "<f4", (GRID_CH, H_PAD, W_PAD)),
        ("squad", "<f4", (N_SLOTS, SQUAD_DIM)),
        ("global", "<f4", (GLOBAL_DIM,)),
        ("entities", "<f4", (N_ENTITIES, ENTITY_DIM)),
        ("events", "<f4", (N_EVENTS, EVENT_DIM)),
        ("mask_type", "<f4", (4,)),
        ("mask_slot", "<f4", (4, N_SLOTS)),
        ("mask_tile", "<f4", (N_SLOTS, TILES_PAD)),
        ("priv_obs", "<f4", (PRIV_DIM,)),
        ("tail", "<f4", (7,)),
        ("entity_tiles", "<i2", (N_ENTITIES,)),
        ("event_tiles", "<i2", (N_EVENTS,)),
        ("squad_tiles", "<i2", (N_SLOTS,)),
        ("range_grid", "u1", (N_SLOTS, RANGE_CH, RANGE_H, RANGE_W)),
        ("dir_bias", "u1", (TILES_PAD, 4, DIR_GEOM_DIMS)),
    ],
    align=False,
)
BC_STEP_BYTES = BC_STEP_DTYPE.itemsize
assert BC_STEP_BYTES == 46348, f"Unexpected BC_STEP_DTYPE size: {BC_STEP_BYTES}"

OBS_FIELDS = (
    "grid", "squad", "global", "entities", "entity_tiles",
    "events", "event_tiles", "squad_tiles", "range_grid",
    "mask_type", "mask_slot", "mask_tile", "priv_obs", "dir_bias",
)
FIXED_OBS_FIELDS = tuple(k for k in OBS_FIELDS if k != "dir_bias")

_OBS_SPECS: dict[str, tuple[tuple[int, ...], np.dtype]] = {
    k: (ENV_FIXED_DTYPE[k].shape, ENV_FIXED_DTYPE[k].base) for k in FIXED_OBS_FIELDS
}
_OBS_SPECS["dir_bias"] = ((N_SLOTS, TILES_PAD, 4, DIR_GEOM_DIMS), np.dtype(np.uint8))
_OBS_SPECS["stage_idx"] = ((), np.dtype(np.int32))


def _alloc_buffer(shape: tuple[int, ...], np_dtype: np.dtype, pin_memory: bool, pinned_keep: list):
    """Allocate a contiguous numpy array, optionally backed by CUDA-pinned torch CPU memory."""
    if pin_memory and _HAS_TORCH:
        dt = np.dtype(np_dtype)
        t_dtype = {
            np.dtype(np.float32): torch.float32,
            np.dtype(np.int16): torch.int16,
            np.dtype(np.int32): torch.int32,
            np.dtype(np.uint8): torch.uint8,
        }[dt]
        t = torch.empty(shape, dtype=t_dtype, pin_memory=True)
        pinned_keep.append(t)
        return t.numpy()
    return np.empty(shape, dtype=np_dtype)


def _read_into(stream, mv: memoryview) -> None:
    """Zero-allocation exact read directly into a pre-allocated memoryview."""
    n = len(mv)
    got = 0
    while got < n:
        r = stream.readinto(mv[got:])
        if not r:
            raise EOFError("worker stdout closed")
        got += r


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    _read_into(stream, memoryview(buf))
    return bytes(buf)


def unpack_bc_episode_v12(raw: bytes, f32_per_step: int, bytes_per_step: int):
    """Unpack a binary V12.0 BC episode packet from bc_replay_worker_v12.mjs (46,348 B/step)."""
    assert bytes_per_step == BC_STEP_BYTES, (
        f"BC wire mismatch {bytes_per_step} != {BC_STEP_BYTES}"
    )
    L = len(raw) // bytes_per_step
    sv = np.frombuffer(raw, dtype=BC_STEP_DTYPE, count=L)
    tail = sv["tail"]
    act = tail[:, 0:4].astype(np.int64, copy=True)
    ret = tail[:, 4].astype(np.float32, copy=True)
    weight = float(tail[0, 5]) if L > 0 else 1.0
    stage_idx = int(tail[0, 6]) if L > 0 else 0

    obs = {
        "grid": np.ascontiguousarray(sv["grid"]),
        "squad": np.ascontiguousarray(sv["squad"]),
        "global": np.ascontiguousarray(sv["global"]),
        "entities": np.ascontiguousarray(sv["entities"]),
        "entity_tiles": np.ascontiguousarray(sv["entity_tiles"]),
        "events": np.ascontiguousarray(sv["events"]),
        "event_tiles": np.ascontiguousarray(sv["event_tiles"]),
        "squad_tiles": np.ascontiguousarray(sv["squad_tiles"]),
        "range_grid": np.ascontiguousarray(sv["range_grid"]),
        "mask_type": np.ascontiguousarray(sv["mask_type"]),
        "mask_slot": np.ascontiguousarray(sv["mask_slot"]),
        "mask_tile": np.ascontiguousarray(sv["mask_tile"]),
        "priv_obs": np.ascontiguousarray(sv["priv_obs"]),
        "dir_bias": np.ascontiguousarray(sv["dir_bias"]),
    }
    return obs, act, ret, weight, stage_idx


class BCReplayStreamerV12:
    """Parallel Node.js BC replay streamer compatible with V12.0 wire protocol (46,348 B/step)."""

    def __init__(
        self,
        worker_js: str,
        aue_dir: str,
        stages_file: str,
        verified_file: str,
        stage_list: list[str],
        exclude_ops: list[str] | None = None,
        n_workers: int = 8,
        seed: int = 100,
        ev_aug_prob: float = 0.35,
        vision_coarse_prob: float = 0.25,
        three_star_bonus: float = 12.0,
        pbrs_scale: float = 0.80,
        bearer_patch: bool = True,
    ):
        self.procs = []
        self.f32_per_step = None
        self.bytes_per_step = None
        self.num_replays = 0
        excl = exclude_ops or []
        for i in range(n_workers):
            cmd = [
                "node", worker_js,
                "--aue", aue_dir,
                "--stages", stages_file,
                "--verified", verified_file,
                "--stage-list", ",".join(stage_list),
                "--exclude-ops", ",".join(excl),
                "--ev-aug-prob", str(ev_aug_prob),
                "--vision-coarse-prob", str(vision_coarse_prob),
                "--three-star-bonus", str(three_star_bonus),
                "--pbrs-scale", str(pbrs_scale),
                "--bearer-patch", "1" if bearer_patch else "0",
                "--seed", str(seed + i * 9973),
            ]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, bufsize=0)
            self.procs.append(p)
        for p in self.procs:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("bc_replay_worker_v12 exited before handshake (check stderr)")
            info = json.loads(line.decode())
            self.f32_per_step = info["f32_per_step"]
            self.bytes_per_step = info["bytes_per_step"]
            self.num_replays = info["num_replays"]

        assert self.bytes_per_step == BC_STEP_BYTES, (
            f"BC wire size mismatch: worker={self.bytes_per_step} vs BC_STEP_BYTES={BC_STEP_BYTES}"
        )

    def sample_episodes(self, n_episodes: int, augment: bool = True):
        out = []
        idx = 0
        while idx < n_episodes:
            batch = min(len(self.procs), n_episodes - idx)
            msg = (json.dumps({"cmd": "sample_episode", "augment": augment}) + "\n").encode()
            for wi in range(batch):
                self.procs[wi].stdin.write(msg)
                self.procs[wi].stdin.flush()
            for wi in range(batch):
                nb = struct.unpack("<I", _read_exact(self.procs[wi].stdout, 4))[0]
                if nb > 0:
                    raw = _read_exact(self.procs[wi].stdout, nb)
                    out.append(unpack_bc_episode_v12(raw, self.f32_per_step, self.bytes_per_step))
            idx += batch
        return out

    def verify_sample(self, count: int = 20) -> dict:
        p = self.procs[0]
        p.stdin.write((json.dumps({"cmd": "verify_sample", "count": int(count)}) + "\n").encode())
        p.stdin.flush()
        return json.loads(p.stdout.readline().decode())

    def close(self):
        for p in self.procs:
            try:
                p.stdin.write(b'{"cmd":"close"}\n')
                p.stdin.flush()
                p.wait(timeout=2)
            except Exception:
                p.kill()
        self.procs.clear()


ParallelBCStreamerV12 = BCReplayStreamerV12


class AueVecEnvV12:
    """V12.0 Vectorized Environment Client with 12-Slot Sparse IPC (uint16 bitmask), Pinned CPU Buffers & Ping-Pong."""

    def __init__(
        self,
        worker_js: str,
        aue_dir: str,
        stages_file: str,
        ops_file: str,
        stage_list: list[str],
        op_split: str = "train",
        n_workers: int = 10,
        envs_per_worker: int = 12,
        step_frames: int = 30,
        domain_rand: float = 0.08,
        random_squad: bool = True,
        random_skill_prob: float = 0.50,
        mini_roster_prob: float = 0.25,
        three_star_bonus: float = 12.0,
        low_rarity_sim_prob: float = 0.20,
        pbrs_scale: float = 0.80,
        level_tier_dr_prob: float = 0.35,
        eval_e2_30: bool = False,
        eval_mode: bool = False,
        remix_stages_file: str | None = None,
        remix_prob: float = 0.0,
        op_remix_prob: float = 0.0,
        ops_skills_file: str | None = None,
        seed: int = 42,
        bearer_patch: bool = True,
        max_skip_frames: int = 300,
        stage_to_global: dict[str, int] | None = None,
        pin_memory: bool | None = None,
    ):
        self.n_workers = n_workers
        self.envs_per_worker = envs_per_worker
        self.num_envs = n_workers * envs_per_worker
        self.half_epw_0 = envs_per_worker // 2
        self.half_epw_1 = envs_per_worker - self.half_epw_0
        self.half_n0 = n_workers * self.half_epw_0
        self.half_n1 = n_workers * self.half_epw_1
        self.stage_list = list(stage_list)
        self.eval_e2_30 = bool(eval_e2_30)
        self.eval_mode = bool(eval_mode)

        if pin_memory is None:
            self.pin_memory = bool(_HAS_TORCH and torch.cuda.is_available())
        else:
            self.pin_memory = bool(pin_memory and _HAS_TORCH and torch.cuda.is_available())

        self.procs = []
        stage_arg = ",".join(stage_list)

        for wi in range(n_workers):
            cmd = [
                "node", worker_js,
                "--aue", aue_dir,
                "--stages", stages_file,
                "--ops", ops_file,
                "--stage-list", stage_arg,
                "--op-split", op_split,
                "--envs", str(envs_per_worker),
                "--step-frames", str(step_frames),
                "--max-skip-frames", str(max_skip_frames),
                "--domain-rand", str(domain_rand),
                "--random-squad", "1" if random_squad else "0",
                "--random-skill-prob", str(random_skill_prob),
                "--mini-roster-prob", str(mini_roster_prob),
                "--three-star-bonus", str(three_star_bonus),
                "--low-rarity-sim-prob", str(low_rarity_sim_prob),
                "--pbrs-scale", str(pbrs_scale),
                "--level-tier-dr-prob", str(level_tier_dr_prob),
                "--remix-prob", str(remix_prob),
                "--op-remix-prob", str(op_remix_prob),
                "--seed", str(seed + wi * 100003),
                "--bearer-patch", "1" if bearer_patch else "0",
            ]
            if eval_e2_30:
                cmd.append("--e2-30")
            if eval_mode:
                cmd.append("--eval-mode")
            if remix_stages_file is not None:
                cmd.extend(["--remix-stages", remix_stages_file])
            if ops_skills_file is not None:
                cmd.extend(["--ops-skills", ops_skills_file])
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, bufsize=0)
            self.procs.append(p)

        self.f32_per_env = None
        self.env_fixed_bytes = None
        self.bytes_per_env_max = None
        self.handshake = None
        for p in self.procs:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("sim_worker_v12 exited before handshake (check stderr)")
            hs = json.loads(line.decode())
            self.handshake = hs
            self.f32_per_env = hs["f32_per_env"]
            self.env_fixed_bytes = hs["env_fixed_bytes"]
            self.bytes_per_env_max = hs["bytes_per_env_max"]

        assert self.env_fixed_bytes == ENV_FIXED_BYTES, (
            f"Fixed header size mismatch: worker={self.env_fixed_bytes} vs ENV_FIXED_BYTES={ENV_FIXED_BYTES}"
        )
        assert self.handshake.get("dir_geom_dims") == DIR_GEOM_DIMS, (
            f"DIR_GEOM_DIMS mismatch: worker={self.handshake.get('dir_geom_dims')} vs {DIR_GEOM_DIMS}"
        )
        assert self.handshake.get("grid_ch") == GRID_CH, (
            f"GRID_CH mismatch: worker={self.handshake.get('grid_ch')} vs {GRID_CH}"
        )
        if "n_slots" in self.handshake:
            assert self.handshake["n_slots"] == N_SLOTS, (
                f"N_SLOTS mismatch: worker={self.handshake['n_slots']} vs {N_SLOTS}"
            )

        # Build local->global stage_idx map using worker's full active_stage_ids
        worker_stage_ids = self.handshake.get("stage_ids", self.stage_list)
        if stage_to_global is not None:
            self._local_to_global = np.array(
                [stage_to_global.get(sid, 0) for sid in worker_stage_ids], dtype=np.int32
            )
        else:
            self._local_to_global = np.arange(len(worker_stage_ids), dtype=np.int32)

        # Pre-allocated per-worker sparse receive buffers & header views
        self._hdr_bufs = [bytearray(4) for _ in range(n_workers)]
        self._hdr_mvs = [memoryview(b) for b in self._hdr_bufs]
        self._worker_rx_bufs = [
            np.empty(envs_per_worker * ENV_MAX_BYTES, dtype=np.uint8)
            for _ in range(n_workers)
        ]
        self._worker_rx_mvs = [memoryview(b).cast("B") for b in self._worker_rx_bufs]

        # Pre-allocated (optionally CUDA-pinned) contiguous observation buffers
        self._pinned_tensors: list = []
        self._obs_bufs: dict[str, np.ndarray] = {
            k: _alloc_buffer((self.num_envs, *shape), dt, self.pin_memory, self._pinned_tensors)
            for k, (shape, dt) in _OBS_SPECS.items()
        }
        self._obs_bufs["stage_idx"].fill(0)
        self._obs_bufs["dir_bias"].fill(0)
        self._obs_bufs["range_grid"].fill(0)
        self._obs_half_views = (
            {k: v[: self.half_n0] for k, v in self._obs_bufs.items()},
            {k: v[self.half_n0 :] for k, v in self._obs_bufs.items()},
        )

        self._meta_buf = np.empty((self.num_envs, ENV_META_FLOATS), dtype=np.float32)
        self.last_vision_coarse = np.zeros((self.num_envs,), dtype=np.float32)
        self.last_payload_bytes = 0
        self.total_sparse_bytes = 0
        self.total_dense_equiv_bytes = 0

    def _global_to_worker_local(self, g_idx: int) -> tuple[int, int]:
        if g_idx < self.half_n0:
            wi = g_idx // self.half_epw_0
            ei = g_idx % self.half_epw_0
            return wi, ei
        g1 = g_idx - self.half_n0
        wi = g1 // self.half_epw_1
        ei = self.half_epw_0 + (g1 % self.half_epw_1)
        return wi, ei

    def _slice_for_worker_all(self, data, wi: int):
        s0 = wi * self.half_epw_0
        e0 = s0 + self.half_epw_0
        s1 = self.half_n0 + wi * self.half_epw_1
        e1 = s1 + self.half_epw_1
        if isinstance(data, np.ndarray):
            if self.half_epw_0 == 0:
                return data[s1:e1].tolist()
            if self.half_epw_1 == 0:
                return data[s0:e0].tolist()
            return np.concatenate([data[s0:e0], data[s1:e1]], axis=0).tolist()
        return list(data[s0:e0]) + list(data[s1:e1])

    def _unpack_worker_sparse(self, wi: int, payload_len: int, mode: str | int) -> None:
        rx = self._worker_rx_bufs[wi]
        if mode == 0:
            n_envs = self.half_epw_0
        elif mode == 1:
            n_envs = self.half_epw_1
        else:
            n_envs = self.envs_per_worker

        pos = 0
        obs_bufs = self._obs_bufs
        dir_buf = obs_bufs["dir_bias"]
        meta_buf = self._meta_buf
        h0 = self.half_epw_0
        h1 = self.half_epw_1
        half_n0 = self.half_n0

        for e_local in range(n_envs):
            if mode == 0:
                g_idx = wi * h0 + e_local
            elif mode == 1:
                g_idx = half_n0 + wi * h1 + e_local
            else:
                if e_local < h0:
                    g_idx = wi * h0 + e_local
                else:
                    g_idx = half_n0 + wi * h1 + (e_local - h0)

            rec = np.frombuffer(rx, dtype=ENV_FIXED_DTYPE, count=1, offset=pos)[0]
            for k in FIXED_OBS_FIELDS:
                obs_bufs[k][g_idx] = rec[k]
            meta_buf[g_idx] = rec["meta"]
            # CRITICAL: uint16 bitmask covering all 12 slots 0..11!
            mask = int(rec["dir_hdr"][0])
            pos += ENV_FIXED_BYTES

            db_dst = dir_buf[g_idx]
            if mask == 0:
                db_dst.fill(0)
            else:
                for k_slot in range(N_SLOTS):
                    if (mask >> k_slot) & 1:
                        db_dst[k_slot] = rx[pos : pos + DIR_BIAS_ONE_U8].reshape(
                            TILES_PAD, 4, DIR_GEOM_DIMS
                        )
                        pos += DIR_BIAS_ONE_U8
                    else:
                        db_dst[k_slot].fill(0)

        if pos != payload_len:
            raise RuntimeError(
                f"Sparse wire length mismatch on worker {wi}: parsed={pos} != payload={payload_len}"
            )

    def _collect(self, mode: str | int = "all"):
        n_w = self.n_workers
        hdr_got = [0] * n_w
        payload_len = [-1] * n_w
        payload_got = [0] * n_w
        remaining = n_w
        total_rx = 0

        if n_w == 1:
            p = self.procs[0]
            _read_into(p.stdout, self._hdr_mvs[0])
            nb = struct.unpack_from("<I", self._hdr_bufs[0], 0)[0]
            if nb > len(self._worker_rx_mvs[0]):
                raise RuntimeError(f"worker 0 header payload {nb} exceeds rx buffer {len(self._worker_rx_mvs[0])}")
            if nb > 0:
                _read_into(p.stdout, self._worker_rx_mvs[0][:nb])
            total_rx = nb
            self._unpack_worker_sparse(0, nb, mode)
        else:
            sel = selectors.DefaultSelector()
            try:
                for wi, p in enumerate(self.procs):
                    sel.register(p.stdout, selectors.EVENT_READ, data=wi)
                while remaining > 0:
                    events = sel.select()
                    for key, _ in events:
                        wi = key.data
                        stream = key.fileobj
                        if hdr_got[wi] < 4:
                            r = stream.readinto(self._hdr_mvs[wi][hdr_got[wi] : 4])
                            if not r:
                                raise EOFError(f"sim_worker_v12[{wi}] stdout closed during header read")
                            hdr_got[wi] += r
                            if hdr_got[wi] == 4:
                                nb = struct.unpack_from("<I", self._hdr_bufs[wi], 0)[0]
                                if nb > len(self._worker_rx_mvs[wi]):
                                    raise RuntimeError(f"worker {wi} header payload {nb} exceeds rx buffer {len(self._worker_rx_mvs[wi])}")
                                payload_len[wi] = nb
                                if nb == 0:
                                    sel.unregister(stream)
                                    remaining -= 1
                                    self._unpack_worker_sparse(wi, 0, mode)
                        else:
                            nb = payload_len[wi]
                            r = stream.readinto(self._worker_rx_mvs[wi][payload_got[wi] : nb])
                            if not r:
                                raise EOFError(f"sim_worker_v12[{wi}] stdout closed during payload read")
                            payload_got[wi] += r
                            if payload_got[wi] == nb:
                                sel.unregister(stream)
                                remaining -= 1
                                total_rx += nb
                                self._unpack_worker_sparse(wi, nb, mode)
            finally:
                sel.close()

        if mode == 0:
            s_lo, s_hi = 0, self.half_n0
            obs_ret = self._obs_half_views[0]
        elif mode == 1:
            s_lo, s_hi = self.half_n0, self.num_envs
            obs_ret = self._obs_half_views[1]
        else:
            s_lo, s_hi = 0, self.num_envs
            obs_ret = self._obs_bufs

        n_sent = s_hi - s_lo
        self.last_payload_bytes = total_rx
        self.total_sparse_bytes += total_rx
        self.total_dense_equiv_bytes += n_sent * ENV_MAX_BYTES

        m = self._meta_buf[s_lo:s_hi]
        obs_local_si = np.clip(m[:, 14].astype(np.int32), 0, max(0, len(self._local_to_global) - 1))
        np.copyto(self._obs_bufs["stage_idx"][s_lo:s_hi], self._local_to_global[obs_local_si])
        vc = m[:, 15].copy()
        self.last_vision_coarse[s_lo:s_hi] = vc

        infos = {
            "rew": m[:, 0].copy(),
            "done": m[:, 1] > 0.5,
            "win": m[:, 2].copy(),
            "three_star": m[:, 3].copy(),
            "kills_ratio": m[:, 4].copy(),
            "leaks": m[:, 5].copy(),
            "skill_casts": m[:, 6].copy(),
            "op_died": m[:, 7].copy(),
            "leaked": m[:, 8].copy(),
            "stage_idx": m[:, 9].astype(np.int32),
            "obs_stage_idx": self._obs_bufs["stage_idx"][s_lo:s_hi].copy(),
            "is_try2": m[:, 10] > 0.5,
            "is_balanced": m[:, 11] > 0.5,
            "trial_ret": m[:, 12].copy(),
            "has_ev": m[:, 13] > 0.5,
            "vision_coarse": vc,
        }
        return obs_ret, infos

    def get_obs_half(self, half: int) -> dict[str, np.ndarray]:
        return self._obs_half_views[1 if half == 1 else 0]

    def reset(
        self,
        domain_rand: bool = True,
        stage_id: str | None = None,
        record_replay: bool = False,
        specs: list | None = None,
    ):
        for wi, p in enumerate(self.procs):
            msg = {
                "cmd": "reset",
                "domain_rand": domain_rand,
                "stage_id": stage_id,
                "record_replay": record_replay,
            }
            if specs is not None:
                msg["specs"] = self._slice_for_worker_all(specs, wi)
            p.stdin.write((json.dumps(msg) + "\n").encode())
            p.stdin.flush()
        obs, _ = self._collect("all")
        return obs

    def reset_slots(
        self,
        specs: list,
        domain_rand: bool = True,
        stage_id: str | None = None,
        record_replay: bool = False,
    ):
        for wi, p in enumerate(self.procs):
            msg = {
                "cmd": "reset_slots",
                "domain_rand": domain_rand,
                "stage_id": stage_id,
                "record_replay": record_replay,
                "specs": self._slice_for_worker_all(specs, wi),
            }
            p.stdin.write((json.dumps(msg) + "\n").encode())
            p.stdin.flush()
        obs, _ = self._collect("all")
        return obs

    def step(
        self,
        actions: np.ndarray,
        auto_reset: bool = True,
        domain_rand: bool = True,
        stage_id: str | None = None,
        record_replay: bool = False,
        reset_specs: list | None = None,
    ):
        for wi, p in enumerate(self.procs):
            msg = {
                "cmd": "step",
                "actions": self._slice_for_worker_all(actions, wi),
                "auto_reset": auto_reset,
                "domain_rand": domain_rand,
                "stage_id": stage_id,
                "record_replay": record_replay,
            }
            if reset_specs is not None:
                msg["reset_specs"] = self._slice_for_worker_all(reset_specs, wi)
            p.stdin.write((json.dumps(msg) + "\n").encode())
            p.stdin.flush()
        obs, infos = self._collect("all")
        return obs, infos["rew"], infos["done"], infos

    def step_half_async(
        self,
        half: int,
        actions_half: np.ndarray,
        auto_reset: bool = True,
        domain_rand: bool = True,
        stage_id: str | None = None,
        record_replay: bool = False,
        reset_specs: list | None = None,
    ) -> None:
        half_i = 1 if half == 1 else 0
        epw = self.half_epw_0 if half_i == 0 else self.half_epw_1
        expected = self.half_n0 if half_i == 0 else self.half_n1
        if epw <= 0:
            raise ValueError(f"Cannot run step_half(half={half_i}) with envs_per_worker={self.envs_per_worker}")
        if len(actions_half) != expected:
            raise ValueError(f"actions_half length {len(actions_half)} != expected {expected} for half={half_i}")

        for wi, p in enumerate(self.procs):
            s = wi * epw
            e = s + epw
            sub_acts = actions_half[s:e].tolist() if isinstance(actions_half, np.ndarray) else list(actions_half[s:e])
            msg = {
                "cmd": "step_half",
                "half": half_i,
                "actions": sub_acts,
                "auto_reset": auto_reset,
                "domain_rand": domain_rand,
                "stage_id": stage_id,
                "record_replay": record_replay,
            }
            if reset_specs is not None:
                msg["reset_specs"] = list(reset_specs[s:e])
            p.stdin.write((json.dumps(msg) + "\n").encode())
            p.stdin.flush()

    def step_half_wait(self, half: int):
        half_i = 1 if half == 1 else 0
        obs_half, infos = self._collect(half_i)
        return obs_half, infos["rew"], infos["done"], infos

    def set_stage_weights(self, weights: list[float]):
        msg = (json.dumps({"cmd": "set_stage_weights", "weights": weights}) + "\n").encode()
        for p in self.procs:
            p.stdin.write(msg)
            p.stdin.flush()
        for p in self.procs:
            p.stdout.readline()

    def set_config(
        self,
        difficulty_scale: float | None = None,
        enable_try2: bool | None = None,
        multi_trial_k: int | None = None,
        biased_squad_prob: float | None = None,
        vision_coarse_prob: float | None = None,
        random_skill_prob: float | None = None,
        mini_roster_prob: float | None = None,
        three_star_bonus: float | None = None,
        low_rarity_sim_prob: float | None = None,
        pbrs_scale: float | None = None,
        level_tier_dr_prob: float | None = None,
        eval_e2_30: bool | None = None,
        eval_mode: bool | None = None,
        remix_prob: float | None = None,
        op_remix_prob: float | None = None,
        squad_size: int | None = None,
    ):
        msg: dict = {"cmd": "set_config"}
        if difficulty_scale is not None:
            msg["difficulty_scale"] = float(difficulty_scale)
        if enable_try2 is not None:
            msg["enable_try2"] = bool(enable_try2)
        if multi_trial_k is not None:
            msg["multi_trial_k"] = int(multi_trial_k)
        if biased_squad_prob is not None:
            msg["biased_squad_prob"] = float(biased_squad_prob)
        if vision_coarse_prob is not None:
            msg["vision_coarse_prob"] = float(vision_coarse_prob)
        if random_skill_prob is not None:
            msg["random_skill_prob"] = float(random_skill_prob)
        if mini_roster_prob is not None:
            msg["mini_roster_prob"] = float(mini_roster_prob)
        if three_star_bonus is not None:
            msg["three_star_bonus"] = float(three_star_bonus)
        if low_rarity_sim_prob is not None:
            msg["low_rarity_sim_prob"] = float(low_rarity_sim_prob)
        if pbrs_scale is not None:
            msg["pbrs_scale"] = float(pbrs_scale)
        if level_tier_dr_prob is not None:
            msg["level_tier_dr_prob"] = float(level_tier_dr_prob)
        if eval_e2_30 is not None:
            msg["eval_e2_30"] = bool(eval_e2_30)
            self.eval_e2_30 = bool(eval_e2_30)
        if eval_mode is not None:
            msg["eval_mode"] = bool(eval_mode)
            self.eval_mode = bool(eval_mode)
        if remix_prob is not None:
            msg["remix_prob"] = float(remix_prob)
        if op_remix_prob is not None:
            msg["op_remix_prob"] = float(op_remix_prob)
        if squad_size is not None:
            msg["squad_size"] = int(squad_size)
        raw = (json.dumps(msg) + "\n").encode()
        for p in self.procs:
            p.stdin.write(raw)
            p.stdin.flush()
        for p in self.procs:
            p.stdout.readline()

    def get_squad_debug(self, global_env_idx: int = 0) -> dict:
        wi, ei = self._global_to_worker_local(global_env_idx)
        p = self.procs[wi]
        p.stdin.write((json.dumps({"cmd": "get_squad_debug", "env_idx": ei}) + "\n").encode())
        p.stdin.flush()
        return json.loads(p.stdout.readline().decode())

    def get_trial_report(self, global_env_idx: int = 0, prefer_last: bool = False) -> dict:
        wi, ei = self._global_to_worker_local(global_env_idx)
        p = self.procs[wi]
        p.stdin.write(
            (json.dumps({"cmd": "get_trial_report", "env_idx": ei, "prefer_last": bool(prefer_last)}) + "\n").encode()
        )
        p.stdin.flush()
        return json.loads(p.stdout.readline().decode())

    def get_last_trial_reports(self, env_indices: list[int] | None = None, live: bool = False) -> list[dict]:
        if env_indices is None:
            env_indices = list(range(self.num_envs))
        if not env_indices:
            return []

        by_worker: dict[int, list[tuple[int, int]]] = {}
        for out_pos, g_idx in enumerate(env_indices):
            wi, ei = self._global_to_worker_local(int(g_idx))
            by_worker.setdefault(wi, []).append((out_pos, ei))

        for wi, pairs in by_worker.items():
            msg = {
                "cmd": "get_env_trial_context",
                "env_indices": [ei for _, ei in pairs],
                "live": bool(live),
            }
            p = self.procs[wi]
            p.stdin.write((json.dumps(msg) + "\n").encode())
            p.stdin.flush()

        results: list[dict | None] = [None] * len(env_indices)
        for wi, pairs in by_worker.items():
            raw = json.loads(self.procs[wi].stdout.readline().decode())
            reps = raw.get("reports", [])
            for (out_pos, _), rep in zip(pairs, reps):
                rep["ev_feats"] = np.asarray(rep["ev_feats"], dtype=np.float32).reshape(N_EVENTS, EVENT_DIM)
                rep["ev_tiles"] = np.asarray(rep["ev_tiles"], dtype=np.int16).reshape(N_EVENTS)
                rep["op_perf_mat"] = np.asarray(rep["op_perf_mat"], dtype=np.float32).reshape(N_SLOTS, 4)
                results[out_pos] = rep
        return results  # type: ignore[return-value]

    def get_stage_draft_context(self, stage_id: str) -> dict:
        """Returns stage draft context with aligned V12.0 numpy arrays:
        op_static[M, 60], op_static_by_skill[M, 3, 60], skill_feats[M, 3, 32],
        skill_mask[M, 3], range_grids[M, 3, 2, 9, 11] uint8, default_skill[M],
        stage_preview[16], grid[38, 10, 14].
        """
        p = self.procs[0]
        p.stdin.write((json.dumps({"cmd": "get_stage_draft_context", "stage_id": stage_id}) + "\n").encode())
        p.stdin.flush()
        raw = json.loads(p.stdout.readline().decode())
        n_ops = len(raw["op_ids"])
        if "range_grids" in raw:
            rg = np.asarray(raw["range_grids"], dtype=np.uint8).reshape(
                n_ops, MAX_SKILLS, RANGE_CH, RANGE_H, RANGE_W
            )
        else:
            rg = np.zeros((n_ops, MAX_SKILLS, RANGE_CH, RANGE_H, RANGE_W), dtype=np.uint8)
        return {
            "stage_id": raw["stage_id"],
            "stage_preview": np.asarray(raw["stage_preview"], dtype=np.float32).reshape(STAGE_PREVIEW_DIM),
            "grid": np.asarray(raw["grid0"], dtype=np.float32).reshape(GRID_CH, H_PAD, W_PAD),
            "op_ids": raw["op_ids"],
            "op_static": np.asarray(raw["op_static"], dtype=np.float32),
            "op_static_by_skill": np.asarray(raw["op_static_by_skill"], dtype=np.float32),
            "skill_feats": np.asarray(raw["skill_feats"], dtype=np.float32),
            "skill_mask": np.asarray(raw["skill_mask"], dtype=np.float32),
            "range_grids": rg,
            "default_skill": np.asarray(raw["default_skill"], dtype=np.int64),
        }

    def get_replay(self, global_env_idx: int = 0) -> dict:
        wi, ei = self._global_to_worker_local(global_env_idx)
        p = self.procs[wi]
        p.stdin.write((json.dumps({"cmd": "get_replay", "env_idx": ei}) + "\n").encode())
        p.stdin.flush()
        return json.loads(p.stdout.readline().decode())

    def close(self):
        for p in self.procs:
            try:
                p.stdin.write(b'{"cmd":"close"}\n')
                p.stdin.flush()
                p.wait(timeout=2)
            except Exception:
                p.kill()
        self.procs.clear()
