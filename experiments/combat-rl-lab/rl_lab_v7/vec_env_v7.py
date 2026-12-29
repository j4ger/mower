"""V7.0-Final Vectorized @aue/sim Environment Client (matches sim_worker_v7.mjs binary protocol).

Per-env wire layout (64.2 KB, 4-byte aligned):
  - float32[F32_OBS_LEN + 14]: grid[32,10,14], squad[8,37], global[19], entities[8,16], events[64,15],
                               mask_type[4], mask_slot[4,8], mask_tile[8,140], meta[14]
  - int16[72]:                 entity_tiles[8], event_tiles[64]
  - uint8[35840]:              dir_bias_u8[8, 140, 4, 8] (quantized val*64, kept uint8 until GPU!)
"""
import json
import struct
import subprocess
import numpy as np


H_PAD = 10
W_PAD = 14
TILES_PAD = H_PAD * W_PAD
N_SLOTS = 8
GRID_CH = 32
SQUAD_DIM = 37
GLOBAL_DIM = 19
N_ENTITIES = 8
ENTITY_DIM = 16
N_EVENTS = 64
EVENT_DIM = 15
DIR_GEOM_DIMS = 8
ENV_META_FLOATS = 14

F32_OBS_LEN = (
    GRID_CH * TILES_PAD
    + N_SLOTS * SQUAD_DIM
    + GLOBAL_DIM
    + N_ENTITIES * ENTITY_DIM
    + N_EVENTS * EVENT_DIM
    + 4
    + 4 * N_SLOTS
    + N_SLOTS * TILES_PAD
)  # 7039
I16_OBS_LEN = N_ENTITIES + N_EVENTS  # 72
DIR_BIAS_ALL_U8 = N_SLOTS * TILES_PAD * 4 * DIR_GEOM_DIMS  # 35840
DIR_BIAS_ONE_U8 = TILES_PAD * 4 * DIR_GEOM_DIMS            # 4480


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        c = stream.read(n - got)
        if not c:
            raise EOFError("sim_worker_v7 stdout closed")
        mv[got : got + len(c)] = c
        got += len(c)
    return bytes(buf)


def unpack_sim_batch(raw: bytes, n_envs: int, f32_per_env: int, bytes_per_env: int):
    """Zero-overhead structured unpack from worker binary packet into obs dict + meta dict."""
    mv = memoryview(raw)
    f32_bytes = f32_per_env * 4
    i16_bytes = I16_OBS_LEN * 2

    f32_all = np.empty((n_envs, f32_per_env), dtype=np.float32)
    i16_all = np.empty((n_envs, I16_OBS_LEN), dtype=np.int16)
    u8_all = np.empty((n_envs, DIR_BIAS_ALL_U8), dtype=np.uint8)

    for i in range(n_envs):
        base = i * bytes_per_env
        f32_all[i] = np.frombuffer(mv[base : base + f32_bytes], dtype=np.float32)
        i16_all[i] = np.frombuffer(mv[base + f32_bytes : base + f32_bytes + i16_bytes], dtype=np.int16)
        u8_all[i] = np.frombuffer(mv[base + f32_bytes + i16_bytes : base + bytes_per_env], dtype=np.uint8)

    o = 0
    grid = f32_all[:, o : o + GRID_CH * TILES_PAD].reshape(n_envs, GRID_CH, H_PAD, W_PAD).copy(); o += GRID_CH * TILES_PAD
    squad = f32_all[:, o : o + N_SLOTS * SQUAD_DIM].reshape(n_envs, N_SLOTS, SQUAD_DIM).copy(); o += N_SLOTS * SQUAD_DIM
    glob = f32_all[:, o : o + GLOBAL_DIM].copy(); o += GLOBAL_DIM
    entities = f32_all[:, o : o + N_ENTITIES * ENTITY_DIM].reshape(n_envs, N_ENTITIES, ENTITY_DIM).copy(); o += N_ENTITIES * ENTITY_DIM
    events = f32_all[:, o : o + N_EVENTS * EVENT_DIM].reshape(n_envs, N_EVENTS, EVENT_DIM).copy(); o += N_EVENTS * EVENT_DIM
    mask_type = f32_all[:, o : o + 4].copy(); o += 4
    mask_slot = f32_all[:, o : o + 4 * N_SLOTS].reshape(n_envs, 4, N_SLOTS).copy(); o += 4 * N_SLOTS
    mask_tile = f32_all[:, o : o + N_SLOTS * TILES_PAD].reshape(n_envs, N_SLOTS, TILES_PAD).copy(); o += N_SLOTS * TILES_PAD
    meta = f32_all[:, o : o + ENV_META_FLOATS].copy()

    obs = {
        "grid": grid,
        "squad": squad,
        "global": glob,
        "entities": entities,
        "entity_tiles": i16_all[:, :N_ENTITIES].copy(),
        "events": events,
        "event_tiles": i16_all[:, N_ENTITIES : N_ENTITIES + N_EVENTS].copy(),
        "mask_type": mask_type,
        "mask_slot": mask_slot,
        "mask_tile": mask_tile,
        "dir_bias": u8_all.reshape(n_envs, N_SLOTS, TILES_PAD, 4, DIR_GEOM_DIMS).copy(),
    }
    infos = {
        "rew": meta[:, 0],
        "done": meta[:, 1] > 0.5,
        "win": meta[:, 2],
        "three_star": meta[:, 3],
        "kills_ratio": meta[:, 4],
        "leaks": meta[:, 5],
        "skill_casts": meta[:, 6],
        "op_died": meta[:, 7],
        "leaked": meta[:, 8],
        "stage_idx": meta[:, 9].astype(np.int32),
        "is_try2": meta[:, 10] > 0.5,
        "is_balanced": meta[:, 11] > 0.5,
        "trial_ret": meta[:, 12],
        "has_ev": meta[:, 13] > 0.5,
    }
    return obs, infos


class AueVecEnvV7:
    def __init__(
        self,
        worker_js: str,
        aue_dir: str,
        stages_file: str,
        ops_file: str,
        stage_list: list[str],
        op_split: str = "train",
        n_workers: int = 8,
        envs_per_worker: int = 6,
        step_frames: int = 30,
        domain_rand: float = 0.08,
        random_squad: bool = True,
        seed: int = 42,
        bearer_patch: bool = True,
    ):
        self.n_workers = n_workers
        self.envs_per_worker = envs_per_worker
        self.num_envs = n_workers * envs_per_worker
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
                raise RuntimeError("sim_worker_v7 exited before handshake (check stderr)")
            hs = json.loads(line.decode())
            self.f32_per_env = hs["f32_per_env"]
            self.bytes_per_env = hs["bytes_per_env"]

    def _collect(self):
        obs_list, info_list = [], []
        for p in self.procs:
            nb = struct.unpack("<I", _read_exact(p.stdout, 4))[0]
            raw = _read_exact(p.stdout, nb)
            o, inf = unpack_sim_batch(raw, self.envs_per_worker, self.f32_per_env, self.bytes_per_env)
            obs_list.append(o)
            info_list.append(inf)
        obs = {k: np.concatenate([o[k] for o in obs_list], axis=0) for k in obs_list[0]}
        infos = {k: np.concatenate([inf[k] for inf in info_list], axis=0) for k in info_list[0]}
        return obs, infos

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
        """Reset ONLY slots where specs[i] is not None, without stepping any running or waiting env!"""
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
        biased_squad_prob: float | None = None,
        vision_coarse_prob: float | None = None,
    ):
        msg = {"cmd": "set_config"}
        if difficulty_scale is not None: msg["difficulty_scale"] = float(difficulty_scale)
        if enable_try2 is not None: msg["enable_try2"] = bool(enable_try2)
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
