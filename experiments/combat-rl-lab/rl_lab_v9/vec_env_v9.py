"""V9a-1 Vectorized @aue/sim Environment Client (zero-copy 1-copy IPC + obs_stage_idx + multi_trial_k).

Per-env wire layout (66,440 bytes, 4-byte aligned):
  - float32[F32_OBS_LEN + 15]: grid[36,10,14], squad[8,37], global[19], entities[8,16], events[64,15],
                               mask_type[4], mask_slot[4,8], mask_tile[8,140], meta[15]
                               (meta[9]=done_stage_idx, meta[14]=current obs_stage_idx!)
  - int16[72]:                 entity_tiles[8], event_tiles[64]
  - uint8[35840]:              dir_bias_u8[8, 140, 4, 8]
"""
import json
import struct
import subprocess
import numpy as np


H_PAD = 10
W_PAD = 14
TILES_PAD = H_PAD * W_PAD
N_SLOTS = 8
GRID_CH = 36
SQUAD_DIM = 37
GLOBAL_DIM = 19
N_ENTITIES = 8
ENTITY_DIM = 16
N_EVENTS = 64
EVENT_DIM = 15
DIR_GEOM_DIMS = 8
ENV_META_FLOATS = 15  # V8's 14 floats + meta[14]=current obs_stage_idx (valid on reset & post-auto_reset!)

F32_OBS_LEN = (
    GRID_CH * TILES_PAD
    + N_SLOTS * SQUAD_DIM
    + GLOBAL_DIM
    + N_ENTITIES * ENTITY_DIM
    + N_EVENTS * EVENT_DIM
    + 4
    + 4 * N_SLOTS
    + N_SLOTS * TILES_PAD
)  # 7599
I16_OBS_LEN = N_ENTITIES + N_EVENTS  # 72
DIR_BIAS_ALL_U8 = N_SLOTS * TILES_PAD * 4 * DIR_GEOM_DIMS  # 35840
DIR_BIAS_ONE_U8 = TILES_PAD * 4 * DIR_GEOM_DIMS            # 4480

# Exact structured wire dtype matching sim_worker_v9.mjs (66,440 bytes/env)
ENV_WIRE_DTYPE = np.dtype(
    [
        ("grid", "<f4", (GRID_CH, H_PAD, W_PAD)),
        ("squad", "<f4", (N_SLOTS, SQUAD_DIM)),
        ("global", "<f4", (GLOBAL_DIM,)),
        ("entities", "<f4", (N_ENTITIES, ENTITY_DIM)),
        ("events", "<f4", (N_EVENTS, EVENT_DIM)),
        ("mask_type", "<f4", (4,)),
        ("mask_slot", "<f4", (4, N_SLOTS)),
        ("mask_tile", "<f4", (N_SLOTS, TILES_PAD)),
        ("meta", "<f4", (ENV_META_FLOATS,)),
        ("entity_tiles", "<i2", (N_ENTITIES,)),
        ("event_tiles", "<i2", (N_EVENTS,)),
        ("dir_bias", "u1", (N_SLOTS, TILES_PAD, 4, DIR_GEOM_DIMS)),
    ],
    align=False,
)

OBS_FIELDS = (
    "grid", "squad", "global", "entities", "entity_tiles",
    "events", "event_tiles", "mask_type", "mask_slot", "mask_tile", "dir_bias",
)


def _read_into(stream, mv: memoryview) -> None:
    """Zero-allocation exact read directly into a pre-allocated memoryview."""
    n = len(mv)
    got = 0
    while got < n:
        r = stream.readinto(mv[got:])
        if not r:
            raise EOFError("sim_worker_v9 stdout closed")
        got += r


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    _read_into(stream, memoryview(buf))
    return bytes(buf)


class AueVecEnvV9:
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
        seed: int = 42,
        bearer_patch: bool = True,
        max_skip_frames: int = 300,
        stage_to_global: dict[str, int] | None = None,
    ):
        self.n_workers = n_workers
        self.envs_per_worker = envs_per_worker
        self.num_envs = n_workers * envs_per_worker
        self.stage_list = list(stage_list)
        if stage_to_global is not None:
            self._local_to_global = np.array(
                [stage_to_global[sid] for sid in self.stage_list], dtype=np.int32
            )
        else:
            self._local_to_global = np.arange(len(self.stage_list), dtype=np.int32)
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
                "--seed", str(seed + wi * 100003),
                "--bearer-patch", "1" if bearer_patch else "0",
            ]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, bufsize=0)
            self.procs.append(p)

        self.f32_per_env = None
        self.bytes_per_env = None
        for p in self.procs:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("sim_worker_v9 exited before handshake (check stderr)")
            hs = json.loads(line.decode())
            self.f32_per_env = hs["f32_per_env"]
            self.bytes_per_env = hs["bytes_per_env"]

        assert self.bytes_per_env == ENV_WIRE_DTYPE.itemsize, (
            f"Wire size mismatch: worker={self.bytes_per_env} vs ENV_WIRE_DTYPE={ENV_WIRE_DTYPE.itemsize}"
        )

        # Pre-allocated zero-copy IPC receive buffer + 1-copy contiguous output views
        self._hdr_buf = bytearray(4)
        self._hdr_mv = memoryview(self._hdr_buf)
        self._raw_buf = np.empty((self.num_envs, self.bytes_per_env), dtype=np.uint8)
        self._worker_mvs = [
            memoryview(self._raw_buf[wi * envs_per_worker : (wi + 1) * envs_per_worker]).cast("B")
            for wi in range(n_workers)
        ]
        self._struct_view = self._raw_buf.view(ENV_WIRE_DTYPE).reshape(self.num_envs)
        self._obs_bufs = {
            k: np.empty((self.num_envs, *ENV_WIRE_DTYPE[k].shape), dtype=ENV_WIRE_DTYPE[k].base)
            for k in OBS_FIELDS
        }
        self._obs_bufs["stage_idx"] = np.zeros((self.num_envs,), dtype=np.int32)
        self._meta_buf = np.empty((self.num_envs, ENV_META_FLOATS), dtype=np.float32)

    def _collect(self):
        expected_nb = self.envs_per_worker * self.bytes_per_env
        for wi, p in enumerate(self.procs):
            _read_into(p.stdout, self._hdr_mv)
            nb = struct.unpack_from("<I", self._hdr_buf, 0)[0]
            if nb != expected_nb:
                raise RuntimeError(f"Unexpected worker packet size {nb} != {expected_nb}")
            _read_into(p.stdout, self._worker_mvs[wi])

        sv = self._struct_view
        for k in OBS_FIELDS:
            np.copyto(self._obs_bufs[k], sv[k])
        np.copyto(self._meta_buf, sv["meta"])

        m = self._meta_buf
        obs_local_si = np.clip(m[:, 14].astype(np.int32), 0, max(0, len(self._local_to_global) - 1))
        np.copyto(self._obs_bufs["stage_idx"], self._local_to_global[obs_local_si])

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
            "stage_idx": m[:, 9].astype(np.int32),            # local stage_idx of the stepped/finished episode
            "obs_stage_idx": self._obs_bufs["stage_idx"].copy(),  # global stage_idx of the returned obs
            "is_try2": m[:, 10] > 0.5,
            "is_balanced": m[:, 11] > 0.5,
            "trial_ret": m[:, 12].copy(),
            "has_ev": m[:, 13] > 0.5,
        }
        return self._obs_bufs, infos

    def reset(self, domain_rand: bool = True, stage_id: str | None = None, record_replay: bool = False, specs: list | None = None):
        for wi, p in enumerate(self.procs):
            msg = {"cmd": "reset", "domain_rand": domain_rand, "stage_id": stage_id, "record_replay": record_replay}
            if specs is not None:
                msg["specs"] = specs[wi * self.envs_per_worker : (wi + 1) * self.envs_per_worker]
            p.stdin.write((json.dumps(msg) + "\n").encode())
            p.stdin.flush()
        obs, _ = self._collect()
        return obs

    def reset_slots(self, specs: list, domain_rand: bool = True, stage_id: str | None = None, record_replay: bool = False):
        for wi, p in enumerate(self.procs):
            msg = {
                "cmd": "reset_slots",
                "domain_rand": domain_rand,
                "stage_id": stage_id,
                "record_replay": record_replay,
                "specs": specs[wi * self.envs_per_worker : (wi + 1) * self.envs_per_worker],
            }
            p.stdin.write((json.dumps(msg) + "\n").encode())
            p.stdin.flush()
        obs, _ = self._collect()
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
            s = wi * self.envs_per_worker
            e = s + self.envs_per_worker
            msg = {
                "cmd": "step",
                "actions": actions[s:e].tolist(),
                "auto_reset": auto_reset,
                "domain_rand": domain_rand,
                "stage_id": stage_id,
                "record_replay": record_replay,
            }
            if reset_specs is not None:
                msg["reset_specs"] = reset_specs[s:e]
            p.stdin.write((json.dumps(msg) + "\n").encode())
            p.stdin.flush()
        obs, infos = self._collect()
        return obs, infos["rew"], infos["done"], infos

    def set_stage_weights(self, weights: list[float]):
        msg = (json.dumps({"cmd": "set_stage_weights", "weights": weights}) + "\n").encode()
        for p in self.procs:
            p.stdin.write(msg); p.stdin.flush()
        for p in self.procs:
            p.stdout.readline()

    def set_config(
        self,
        difficulty_scale: float | None = None,
        enable_try2: bool | None = None,
        multi_trial_k: int | None = None,
        biased_squad_prob: float | None = None,
        vision_coarse_prob: float | None = None,
    ):
        msg = {"cmd": "set_config"}
        if difficulty_scale is not None: msg["difficulty_scale"] = float(difficulty_scale)
        if enable_try2 is not None: msg["enable_try2"] = bool(enable_try2)
        if multi_trial_k is not None: msg["multi_trial_k"] = int(multi_trial_k)
        if biased_squad_prob is not None: msg["biased_squad_prob"] = float(biased_squad_prob)
        if vision_coarse_prob is not None: msg["vision_coarse_prob"] = float(vision_coarse_prob)
        raw = (json.dumps(msg) + "\n").encode()
        for p in self.procs:
            p.stdin.write(raw); p.stdin.flush()
        for p in self.procs:
            p.stdout.readline()

    def get_trial_report(self, global_env_idx: int = 0) -> dict:
        wi = global_env_idx // self.envs_per_worker
        ei = global_env_idx % self.envs_per_worker
        p = self.procs[wi]
        p.stdin.write((json.dumps({"cmd": "get_trial_report", "env_idx": ei}) + "\n").encode())
        p.stdin.flush()
        return json.loads(p.stdout.readline().decode())

    def get_stage_draft_context(self, stage_id: str) -> dict:
        p = self.procs[0]
        p.stdin.write((json.dumps({"cmd": "get_stage_draft_context", "stage_id": stage_id}) + "\n").encode())
        p.stdin.flush()
        return json.loads(p.stdout.readline().decode())

    def extract_op_feats(self, specs: list[dict]) -> dict[str, list[float]]:
        p = self.procs[0]
        p.stdin.write((json.dumps({"cmd": "extract_op_feats", "specs": specs}) + "\n").encode())
        p.stdin.flush()
        return json.loads(p.stdout.readline().decode()).get("feats", {})

    def get_replay(self, global_env_idx: int = 0) -> dict:
        wi = global_env_idx // self.envs_per_worker
        ei = global_env_idx % self.envs_per_worker
        p = self.procs[wi]
        p.stdin.write((json.dumps({"cmd": "get_replay", "env_idx": ei}) + "\n").encode())
        p.stdin.flush()
        return json.loads(p.stdout.readline().decode())

    def close(self):
        for p in self.procs:
            try:
                p.stdin.write(b'{"cmd":"close"}\n'); p.stdin.flush(); p.wait(timeout=2)
            except Exception:
                p.kill()
        self.procs.clear()
