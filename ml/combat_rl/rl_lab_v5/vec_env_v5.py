"""V5 Multi-process Node.js @aue/sim Vectorized Environment:
140+ stages, 67 ops, lazy reach caching, ZPD-PLR stage weights, and dynamic Progressive Difficulty Curriculum.
"""
import json
import struct
import subprocess
import numpy as np


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            raise EOFError("sim_worker_v5 stdout closed")
        view[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


class AueVecEnvV5:
    def __init__(
        self,
        worker_js: str,
        aue_dir: str,
        stages_file: str,
        ops_file: str,
        stage_list: list[str],
        op_split: str = "train",
        n_workers: int = 8,
        envs_per_worker: int = 4,
        step_frames: int = 30,
        domain_rand: float = 0.08,
        random_squad: bool = True,
        seed: int = 1000,
    ):
        self.n_workers = n_workers
        self.envs_per_worker = envs_per_worker
        self.num_envs = n_workers * envs_per_worker
        self.stage_list = stage_list
        self.procs = []
        self.meta_info = None

        # Spawn all workers concurrently so startup is parallel (1.5s instead of 12s!)
        raw_procs = []
        for wi in range(n_workers):
            cmd = [
                "node", worker_js,
                "--aue", aue_dir,
                "--stages", stages_file,
                "--ops", ops_file,
                "--stage-list", ",".join(stage_list),
                "--op-split", op_split,
                "--envs", str(envs_per_worker),
                "--step-frames", str(step_frames),
                "--domain-rand", str(domain_rand),
                "--random-squad", "1" if random_squad else "0",
                "--seed", str(seed + wi * 100000),
            ]
            raw_procs.append(subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0))

        for wi, p in enumerate(raw_procs):
            line = p.stdout.readline()
            if not line:
                err = p.stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Worker {wi} failed:\n{err}")
            info = json.loads(line.decode("utf-8"))
            if self.meta_info is None:
                self.meta_info = info
            self.procs.append(p)

        self.H = self.meta_info["H"]
        self.W = self.meta_info["W"]
        self.TILES = self.H * self.W
        self.N_SLOTS = self.meta_info["n_slots"]
        self.DIR_DIMS = self.meta_info["dir_geom_dims"]
        self.packet_floats = self.meta_info["packet_floats"]
        self._compute_slices()

    def _compute_slices(self):
        t, s, dd = self.TILES, self.N_SLOTS, self.DIR_DIMS
        o = 0
        self.s_grid = slice(o, o + 26 * t); o += 26 * t
        self.s_squad = slice(o, o + s * 24); o += s * 24
        self.s_global = slice(o, o + 12); o += 12
        self.s_dir_bias = slice(o, o + s * t * 4 * dd); o += s * t * 4 * dd
        self.s_mask_type = slice(o, o + 4); o += 4
        self.s_mask_slot = slice(o, o + 4 * s); o += 4 * s
        self.s_mask_tile = slice(o, o + s * t); o += s * t
        self.s_meta = slice(o, o + 10); o += 10
        assert o == self.packet_floats

    def set_stage_weights(self, weights: list[float]):
        msg = (json.dumps({"cmd": "set_stage_weights", "weights": [float(x) for x in weights]}) + "\n").encode()
        for p in self.procs:
            p.stdin.write(msg); p.stdin.flush()

    def set_difficulty_scale(self, scale: float):
        msg = (json.dumps({"cmd": "set_difficulty_scale", "scale": float(scale)}) + "\n").encode()
        for p in self.procs:
            p.stdin.write(msg); p.stdin.flush()

    def _recv_all(self):
        chunks = []
        for p in self.procs:
            nbytes = struct.unpack("<I", _read_exact(p.stdout, 4))[0]
            raw = _read_exact(p.stdout, nbytes)
            chunks.append(np.frombuffer(raw, dtype=np.float32).reshape(self.envs_per_worker, self.packet_floats))
        flat = np.concatenate(chunks, axis=0)
        N = self.num_envs
        obs = {
            "grid": flat[:, self.s_grid].reshape(N, 26, self.H, self.W).copy(),
            "squad": flat[:, self.s_squad].reshape(N, self.N_SLOTS, 24).copy(),
            "global": flat[:, self.s_global].reshape(N, 12).copy(),
            "dir_bias": flat[:, self.s_dir_bias].reshape(N, self.N_SLOTS, self.TILES, 4, self.DIR_DIMS).copy(),
            "mask_type": flat[:, self.s_mask_type].reshape(N, 4).copy(),
            "mask_slot": flat[:, self.s_mask_slot].reshape(N, 4, self.N_SLOTS).copy(),
            "mask_tile": flat[:, self.s_mask_tile].reshape(N, self.N_SLOTS, self.TILES).copy(),
        }
        meta = flat[:, self.s_meta].copy()
        return obs, meta[:, 0], meta[:, 1] > 0.5, {
            "win": meta[:, 2], "three_star": meta[:, 3], "kills_ratio": meta[:, 4],
            "leaks": meta[:, 5], "op_died": meta[:, 6], "leaked": meta[:, 7],
            "stage_idx": meta[:, 8].astype(np.int32), "skill_casts": meta[:, 9],
        }

    def reset(self, domain_rand: bool = True, stage_id: str | None = None, record_replay: bool = False):
        msg = (json.dumps({"cmd": "reset", "domain_rand": domain_rand, "stage_id": stage_id, "record_replay": record_replay}) + "\n").encode()
        for p in self.procs:
            p.stdin.write(msg); p.stdin.flush()
        obs, _, _, _ = self._recv_all()
        return obs

    def step(self, actions: np.ndarray, auto_reset: bool = True, domain_rand: bool = True, stage_id: str | None = None, record_replay: bool = False):
        for wi, p in enumerate(self.procs):
            sub = actions[wi * self.envs_per_worker : (wi + 1) * self.envs_per_worker].tolist()
            msg = (json.dumps({
                "cmd": "step", "actions": sub, "auto_reset": auto_reset,
                "domain_rand": domain_rand, "stage_id": stage_id,
                "record_replay": record_replay and wi == 0,
            }) + "\n").encode()
            p.stdin.write(msg); p.stdin.flush()
        return self._recv_all()

    def get_replay(self):
        p = self.procs[0]
        p.stdin.write(b'{"cmd":"get_replay"}\n'); p.stdin.flush()
        nbytes = struct.unpack("<I", _read_exact(p.stdout, 4))[0]
        return json.loads(_read_exact(p.stdout, nbytes).decode("utf-8"))

    def close(self):
        for p in self.procs:
            try:
                p.stdin.write(b'{"cmd":"close"}\n'); p.stdin.flush(); p.wait(timeout=2)
            except Exception:
                p.kill()
        self.procs.clear()
