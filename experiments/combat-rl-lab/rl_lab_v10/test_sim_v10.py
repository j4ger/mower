"""Comprehensive V10.5 Simulator, Observation Encoder, Sparse IPC, Ping-Pong, Klein-4 Symmetry & BC Verification Suite."""
import json
import os
import subprocess
import sys
import numpy as np
import torch

V10_DIR = os.path.dirname(os.path.abspath(__file__))
SCRATCH_ROOT = os.path.abspath(os.path.join(V10_DIR, ".."))
AUE_DIR = os.path.join(SCRATCH_ROOT, "aue")
STAGES_FILE = os.path.join(V10_DIR, "extracted_stages_v8_clean.json")
OPS_FILE = os.path.join(V10_DIR, "ops_v8_200.json")
OPS_SKILLS_FILE = os.path.join(V10_DIR, "ops_skills_v9a2.json")
VERIFIED_FILE = os.path.join(V10_DIR, "verified_v8_master.json")
SIM_WORKER_JS = os.path.join(V10_DIR, "sim_worker_v10.mjs")
BC_WORKER_JS = os.path.join(V10_DIR, "bc_replay_worker_v10.mjs")

sys.path.insert(0, V10_DIR)
from vec_env_v10 import (
    AueVecEnvV10,
    BCReplayStreamerV10,
    ENV_FIXED_DTYPE,
    ENV_FIXED_BYTES,
    ENV_MAX_BYTES,
    BC_STEP_DTYPE,
    GRID_CH,
    H_PAD,
    W_PAD,
    TILES_PAD,
    N_SLOTS,
    OP_STATIC_DIM,
    SQUAD_DIM,
    GLOBAL_DIM,
    PRIV_DIM,
    DIR_GEOM_DIMS,
    I16_OBS_LEN,
    DIR_BIAS_ONE_U8,
    F32_OBS_LEN,
    OBS_FIELDS,
)
from symmetry_v10 import (
    build_klein4_stage_meta,
    build_klein4_pair_bias_table,
    apply_klein4_obs_torch,
    apply_klein4_act_torch,
    apply_klein4_obs_np,
    apply_klein4_act_np,
    apply_klein4_bc_episode,
    stage_to_global_1based,
    _self_test as symmetry_self_test,
)


def assert_no_nan_inf(obs: dict, label: str = ""):
    for k, v in obs.items():
        if np.issubdtype(v.dtype, np.floating):
            assert np.all(np.isfinite(v)), f"Non-finite values in obs[{k}] ({label})"


def pick_random_valid_actions(obs: dict, rng: np.random.Generator) -> np.ndarray:
    n = obs["mask_type"].shape[0]
    acts = np.zeros((n, 4), dtype=np.int64)
    for i in range(n):
        mt = obs["mask_type"][i]
        ms = obs["mask_slot"][i]
        ml = obs["mask_tile"][i]
        if mt[1] > 0.5 and rng.random() < 0.7:
            slots = np.flatnonzero(ms[1] > 0.5)
            s = int(rng.choice(slots))
            acts[i] = [2, s, 0, 0]
        elif mt[0] > 0.5 and rng.random() < 0.5:
            slots = np.flatnonzero(ms[0] > 0.5)
            s = int(rng.choice(slots))
            tiles = np.flatnonzero(ml[s] > 0.5)
            t = int(rng.choice(tiles))
            d = int(rng.integers(0, 4))
            acts[i] = [1, s, t, d]
        else:
            acts[i] = [0, 0, 0, 0]
    return acts


def test_1_sparse_wire_and_dense_parity():
    print("[1/9] Testing V10.5 sparse wire (31,344B fixed + sparse dir_bias), dense parity & 100 steps...")
    assert ENV_FIXED_BYTES == 31344 == ENV_FIXED_DTYPE.itemsize
    assert DIR_GEOM_DIMS == 10
    assert I16_OBS_LEN == 80
    assert DIR_BIAS_ONE_U8 == 5600
    assert F32_OBS_LEN == 7779

    # Direct NodeJS parity check: sparseDirBias=true unpacked == sparseDirBias=false dense bit-for-bit!
    node_script = f"""
import {{ pathToFileURL }} from 'node:url';
import fs from 'node:fs';
import {{
  F32_OBS_LEN, I16_OBS_LEN, DIR_BIAS_ALL_U8, DIR_BIAS_ONE_U8, N_SLOTS,
  extractOpStaticAndMeta, buildStaticStageGeometry, getOpSkillReach, encodeObservationV10,
}} from {json.dumps(os.path.join(V10_DIR, "obs_encoder_v10.mjs"))};
const simMod = await import(pathToFileURL({json.dumps(os.path.join(AUE_DIR, "packages/sim/src/index.js"))}).href);
const contentMod = await import(pathToFileURL({json.dumps(os.path.join(AUE_DIR, "packages/content/src/index.js"))}).href);
const allStages = JSON.parse(fs.readFileSync({json.dumps(STAGES_FILE)}, 'utf8'));
const customSource = {{ ...contentMod.OFFICIAL_SOURCE, levels: {{ ...contentMod.OFFICIAL_SOURCE.levels, ...allStages }} }};
const deck = [
  {{ id: 'char_172_svrash', build: {{ elite: 2, level: 90, potential: 1, trust: 50, skill: 2, skillLevel: 7 }} }},
  {{ id: 'char_151_myrtle', build: {{ elite: 2, level: 70, potential: 1, trust: 50, skill: 0, skillLevel: 7 }} }},
  {{ id: 'char_212_ansel', build: {{ elite: 1, level: 55, potential: 1, trust: 50, skill: 0, skillLevel: 7 }} }},
  {{ id: 'char_122_beagle', build: {{ elite: 1, level: 55, potential: 1, trust: 50, skill: 0, skillLevel: 7 }} }},
];
const content = await contentMod.matchContent({{ level: 'main_01-12', difficulty: 'NORMAL', seed: 42, decks: [deck] }}, {{ source: customSource }});
const geom = buildStaticStageGeometry(simMod, content);
const keys = content.decks[0];
const statics = [], metas = [], reaches = [];
for (const k of keys) {{
  const r = extractOpStaticAndMeta(simMod, content.operators[k], '', 0);
  r.meta.key = k;
  statics.push(r.feats); metas.push(r.meta); reaches.push(getOpSkillReach(geom, r.meta));
}}
const w = simMod.createWorld(content, {{ seed: 123, players: 1 }});
for (let f = 0; f < 450; f++) simMod.step(w, content, []);
const f32D = new Float32Array(F32_OBS_LEN), i16D = new Int16Array(I16_OBS_LEN), u8D = new Uint8Array(DIR_BIAS_ALL_U8);
const f32S = new Float32Array(F32_OBS_LEN), i16S = new Int16Array(I16_OBS_LEN), u8S = new Uint8Array(DIR_BIAS_ALL_U8);
const rD = encodeObservationV10({{
  simMod, w, content, geom, deckKeys: keys, opStaticFeatsList: statics, opMetaList: metas, opReachTables: reaches,
  kills: 0, leaks: 0, spawned: 5, frame: 450, trialInfo: null, visionCoarse: false, rng: null,
  f32Out: f32D, f32Off: 0, i16Out: i16D, i16Off: 0, dirU8Out: u8D, dirU8Off: 0, onlySlot: -1, sparseDirBias: false,
}});
const rS = encodeObservationV10({{
  simMod, w, content, geom, deckKeys: keys, opStaticFeatsList: statics, opMetaList: metas, opReachTables: reaches,
  kills: 0, leaks: 0, spawned: 5, frame: 450, trialInfo: null, visionCoarse: false, rng: null,
  f32Out: f32S, f32Off: 0, i16Out: i16S, i16Off: 0, dirU8Out: u8S, dirU8Off: 0, onlySlot: -1, sparseDirBias: true,
}});
const unpacked = new Uint8Array(DIR_BIAS_ALL_U8);
let p = 0;
for (let k = 0; k < N_SLOTS; k++) {{
  if ((rS.deploySlotMask >> k) & 1) {{
    unpacked.set(u8S.subarray(p, p + DIR_BIAS_ONE_U8), k * DIR_BIAS_ONE_U8);
    p += DIR_BIAS_ONE_U8;
  }}
}}
if (p !== rS.dirBytesWritten) throw new Error('dirBytesWritten mismatch');
for (let i = 0; i < DIR_BIAS_ALL_U8; i++) {{
  if (u8D[i] !== unpacked[i]) throw new Error('Dense vs sparse mismatch at byte ' + i);
}}
console.log(JSON.stringify({{ ok: true, mask: rS.deploySlotMask, bytes: rS.dirBytesWritten }}));
"""
    res = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True, check=True)
    parity = json.loads(res.stdout.strip())
    assert parity["ok"] and parity["mask"] > 0

    stages = ["main_00-11", "main_01-12", "main_03-08", "wk_fly_5", "main_05-10"]
    env = AueVecEnvV10(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        stage_list=stages,
        op_split="all",
        n_workers=2,
        envs_per_worker=4,
        seed=123,
    )
    try:
        assert env.env_fixed_bytes == 31344
        assert env.handshake["version"] == "v10.5"
        assert env.handshake["sparse_dir_bias"] is True
        assert env.handshake["dir_geom_dims"] == 10
        assert env.handshake["i16_obs_len"] == 80

        env.set_config(
            difficulty_scale=1.0,
            enable_try2=True,
            multi_trial_k=3,
            biased_squad_prob=0.2,
            vision_coarse_prob=0.3,
            random_skill_prob=0.5,
            mini_roster_prob=0.25,
            three_star_bonus=12.0,
            low_rarity_sim_prob=0.20,
        )

        obs = env.reset(domain_rand=True)
        assert obs["grid"].shape == (8, GRID_CH, H_PAD, W_PAD)
        assert obs["squad"].shape == (8, N_SLOTS, SQUAD_DIM)
        assert obs["squad_tiles"].shape == (8, N_SLOTS)
        assert obs["squad_tiles"].dtype == np.int16
        assert obs["dir_bias"].shape == (8, N_SLOTS, TILES_PAD, 4, DIR_GEOM_DIMS)
        assert obs["global"].shape == (8, GLOBAL_DIM)
        assert obs["priv_obs"].shape == (8, PRIV_DIM)
        assert_no_nan_inf(obs, "reset")

        rng = np.random.default_rng(7)
        saw_done = False
        for step_i in range(100):
            acts = pick_random_valid_actions(obs, rng)
            obs, rew, done, infos = env.step(acts, auto_reset=True, domain_rand=True)
            assert_no_nan_inf(obs, f"step {step_i}")
            assert np.all(np.isfinite(rew)), f"Non-finite reward at step {step_i}"
            # Verify non-deployable slots have zeroed dir_bias
            for ei in range(8):
                for sk in range(N_SLOTS):
                    if obs["mask_slot"][ei, 0, sk] < 0.5:
                        assert int(obs["dir_bias"][ei, sk].max()) == 0
            if np.any(done):
                saw_done = True

        ratio = env.total_sparse_bytes / max(1, env.total_dense_equiv_bytes)
        assert ratio < 0.95, f"Expected sparse IPC savings vs dense max, got ratio={ratio:.3f}"
        print(
            f"  PASS: fixed=31,344B, dense==sparse bit-exact (mask={parity['mask']}), "
            f"100 steps x 8 envs clean, sparse/dense={ratio:.2%}, saw_done={saw_done}"
        )
    finally:
        env.close()


def test_2_dir_geom_10_features():
    print("[2/9] Testing DIR_GEOM_DIMS=10 (SilverAsh S3 > S2 dim8, Try-2 failHeatmapCov dim9, Medic threat dim4)...")
    env = AueVecEnvV10(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        stage_list=["main_01-12"],
        op_split="all",
        n_workers=1,
        envs_per_worker=2,
        max_skip_frames=0,
        seed=77,
    )
    try:
        # Env 0: SilverAsh S3 + Ansel; Env 1: SilverAsh S2 + Ansel
        specs = [
            {
                "stage_id": "main_01-12",
                "squad_ids": ["char_172_svrash", "char_212_ansel"],
                "squad_skills": [2, 0],  # S3 (expanded range!)
                "domain_rand": False,
                "seed": 100,
                "no_fast_forward": True,
            },
            {
                "stage_id": "main_01-12",
                "squad_ids": ["char_172_svrash", "char_212_ansel"],
                "squad_skills": [1, 0],  # S2 (shrunk range!)
                "domain_rand": False,
                "seed": 100,
                "no_fast_forward": True,
            },
        ]
        obs = env.reset(domain_rand=False, specs=specs)
        noop = np.zeros((2, 4), dtype=np.int64)
        # Wait until SilverAsh (cost ~20) & Ansel are deployable and enemies have spawned
        for _ in range(35):
            obs, _, _, _ = env.step(noop, auto_reset=False, domain_rand=False)
            if obs["mask_slot"][0, 0, 0] > 0.5 and obs["mask_slot"][0, 0, 1] > 0.5 and obs["entities"][0, 0, 15] > 0.5:
                break

        assert obs["mask_slot"][0, 0, 0] > 0.5 and obs["mask_slot"][1, 0, 0] > 0.5
        s3_dim8_sum = float(obs["dir_bias"][0, 0, :, :, 8].sum())
        s2_dim8_sum = float(obs["dir_bias"][1, 0, :, :, 8].sum())
        s3_dim8_max = int(obs["dir_bias"][0, 0, :, :, 8].max())
        s2_dim8_max = int(obs["dir_bias"][1, 0, :, :, 8].max())
        assert s3_dim8_sum > s2_dim8_sum * 1.5, (
            f"Expected SilverAsh S3 dim8 sum ({s3_dim8_sum}) >> S2 dim8 sum ({s2_dim8_sum})"
        )
        assert s3_dim8_max > s2_dim8_max, (
            f"Expected SilverAsh S3 dim8 max ({s3_dim8_max}) > S2 dim8 max ({s2_dim8_max})"
        )

        # On Try-1, dim9 (failHeatmapCov) MUST be 0 everywhere
        assert int(obs["dir_bias"][:, :, :, :, 9].max()) == 0, "Expected dim9 == 0 on Try-1"

        # Medic (Ansel, slot 1) dim4 enemy-threat exposure > 0 when enemies are active
        med_dim4_max = int(obs["dir_bias"][0, 1, :, :, 4].max())
        assert med_dim4_max > 0, f"Expected Medic Ansel dim4 enemy-threat exposure > 0, got {med_dim4_max}"

        # Now inject Try-2 trial_info with prevFailHeatmap concentrated on a path tile & verify dim9 > 0!
        gpath = obs["grid"][0, 5].reshape(-1)
        hot_tile = int(np.argmax(gpath))
        hm = np.zeros((TILES_PAD,), dtype=np.float32)
        hm[hot_tile] = 2.0
        specs_t2 = [
            {
                **specs[0],
                "is_try2": True,
                "trial_num": 2,
                "trial_info": {
                    "trialIdx": 1,
                    "prevWin": 0.0,
                    "prevLeaksNorm": 1.0,
                    "prevKillsRatio": 0.2,
                    "prevAirRatio": 0.0,
                    "prevHighDefRatio": 0.0,
                    "tTry1EndNorm": 0.3,
                    "prevFailHeatmap": hm.tolist(),
                },
            },
            specs[1],
        ]
        obs_t2 = env.reset(domain_rand=False, specs=specs_t2)
        for _ in range(25):
            if obs_t2["mask_slot"][0, 0, 0] > 0.5:
                break
            obs_t2, _, _, _ = env.step(noop, auto_reset=False, domain_rand=False)
        dim9_t2_max = int(obs_t2["dir_bias"][0, 0, :, :, 9].max())
        assert dim9_t2_max > 0, f"Expected Try-2 dim9 failHeatmapCov > 0, got {dim9_t2_max}"

        print(
            f"  PASS: SilverAsh dim8 S3(sum={s3_dim8_sum:.0f},max={s3_dim8_max}) >> "
            f"S2(sum={s2_dim8_sum:.0f},max={s2_dim8_max}); Medic dim4 max={med_dim4_max}; Try-2 dim9 max={dim9_t2_max}"
        )
    finally:
        env.close()


def test_3_squad_tiles_mudrock_and_vision_coarse():
    print("[3/9] Testing squad_tiles[8] tracking, Mudrock unhealable fix & complete visionCoarse ch32..35 masking...")
    env = AueVecEnvV10(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        stage_list=["main_01-12"],
        op_split="all",
        n_workers=1,
        envs_per_worker=2,
        max_skip_frames=0,
        seed=99,
    )
    try:
        # Part A: squad_tiles[8] + complete visionCoarse masking on grid ch32..35
        base_spec = {
            "stage_id": "main_01-12",
            "squad_ids": ["char_172_svrash", "char_151_myrtle", "char_122_beagle", "char_124_kroos"],
            "squad_skills": [2, 0, 0, 0],
            "domain_rand": False,
            "seed": 555,
            "no_fast_forward": True,
        }
        specs = [{**base_spec, "vision_coarse": False}, {**base_spec, "vision_coarse": True}]
        obs = env.reset(domain_rand=False, specs=specs)
        assert np.all(obs["squad_tiles"] == 0), "squad_tiles must be 0 before deployment"

        noop = np.zeros((2, 4), dtype=np.int64)
        for _ in range(25):
            if obs["mask_slot"][0, 0, 0] > 0.5 and obs["mask_slot"][0, 0, 1] > 0.5:
                break
            obs, _, _, _ = env.step(noop, auto_reset=False, domain_rand=False)

        # Deploy SilverAsh (slot 0) on a melee tile so S3 expands coverage on ch32!
        sa_tile = int(np.flatnonzero(obs["mask_tile"][0, 0] > 0.5)[0])
        act_dep = np.array([[1, 0, sa_tile, 1], [1, 0, sa_tile, 1]], dtype=np.int64)
        obs, _, _, _ = env.step(act_dep, auto_reset=False, domain_rand=False)
        assert int(obs["squad_tiles"][0, 0]) == sa_tile, f"Expected squad_tiles[0,0]=={sa_tile}, got {obs['squad_tiles'][0,0]}"
        assert int(obs["squad_tiles"][1, 0]) == sa_tile
        assert np.all(obs["squad_tiles"][:, 1:] == 0)

        # Wait for SilverAsh S3 to become ready, activate S3, verify ch32..35 does NOT leak inSkill under visionCoarse!
        ch32_base_clean = obs["grid"][0, 32].copy()
        checked_s3 = False
        for _ in range(95):
            acts = np.zeros((2, 4), dtype=np.int64)
            if obs["mask_slot"][0, 1, 0] > 0.5:
                acts[:] = [2, 0, 0, 0]
            obs, _, done, _ = env.step(acts, auto_reset=False, domain_rand=False)
            np.testing.assert_allclose(obs["priv_obs"][0], obs["priv_obs"][1], atol=1e-6)
            if obs["squad"][0, 0, 43 + 6] > 0.5:
                checked_s3 = True
                # Clean env0 has expanded S3 DPS coverage on ch32; visionCoarse env1 MUST equal base ch32!
                assert float(obs["grid"][0, 32].sum()) > float(ch32_base_clean.sum()) * 1.5, (
                    "Clean env0 should show expanded SilverAsh S3 DPS coverage in grid ch32"
                )
                np.testing.assert_allclose(
                    obs["grid"][1, 32:36],
                    np.stack([ch32_base_clean, np.zeros_like(ch32_base_clean), np.zeros_like(ch32_base_clean), ch32_base_clean]),
                    atol=1e-5,
                    err_msg="visionCoarse leaked active skill into grid ch32..35!",
                )
                break
            if np.any(done):
                break
        assert checked_s3, "Expected SilverAsh S3 to activate"

        # Retreat slot 0 and verify squad_tiles returns to 0
        obs, _, _, _ = env.step(np.array([[4, 0, 0, 0], [4, 0, 0, 0]], dtype=np.int64), auto_reset=False, domain_rand=False)
        assert int(obs["squad_tiles"][0, 0]) == 0, "squad_tiles should return to 0 after retreat"

        # Part B: Mudrock unhealable dir_bias[5] == 0
        specs_mr = [
            {"stage_id": "main_01-12", "squad_ids": ["char_311_mudrok", "char_172_svrash", "char_212_ansel"], "squad_skills": [1, 2, 0], "domain_rand": False, "seed": 100, "no_fast_forward": True},
            {"stage_id": "main_01-12", "squad_ids": ["char_122_beagle", "char_172_svrash", "char_212_ansel"], "squad_skills": [0, 2, 0], "domain_rand": False, "seed": 100, "no_fast_forward": True},
        ]
        obs_mr = env.reset(domain_rand=False, specs=specs_mr)
        for _ in range(30):
            if obs_mr["mask_slot"][0, 0, 0] > 0.5 and obs_mr["mask_slot"][1, 0, 0] > 0.5:
                break
            obs_mr, _, _, _ = env.step(noop, auto_reset=False, domain_rand=False)
        vt = np.flatnonzero(obs_mr["mask_tile"][0, 0] > 0.5)
        gp = obs_mr["grid"][0, 5].reshape(-1)
        pt = [int(t) for t in vt if gp[t] > 0.1]
        dep_t = pt[len(pt) // 2]
        obs_mr, _, _, _ = env.step(np.array([[1, 0, dep_t, 1], [1, 0, dep_t, 1]], dtype=np.int64), auto_reset=False, domain_rand=False)
        for _ in range(40):
            obs_mr, _, _, _ = env.step(noop, auto_reset=False, domain_rand=False)
            if obs_mr["mask_slot"][0, 0, 1] > 0.5 and obs_mr["mask_slot"][0, 0, 2] > 0.5:
                break
        assert int(obs_mr["dir_bias"][0, 1, :, :, 5].max()) == 0
        assert int(obs_mr["dir_bias"][1, 1, :, :, 5].max()) > 0
        assert int(obs_mr["dir_bias"][1, 2, :, :, 5].max()) > int(obs_mr["dir_bias"][0, 2, :, :, 5].max())

        print(f"  PASS: squad_tiles tracked deploy({sa_tile})->retreat(0); ch32..35 visionCoarse leak-free; Mudrock dir_bias[5]==0")
    finally:
        env.close()


def test_4_tile_deduplicated_top8_entities():
    print("[4/9] Testing Tile-Deduplicated Top-8 Entities (distinct occupied tiles picked first)...")
    env = AueVecEnvV10(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        stage_list=["main_01-12", "main_00-11"],
        op_split="all",
        n_workers=1,
        envs_per_worker=2,
        max_skip_frames=0,
        seed=321,
    )
    try:
        specs = [
            {"stage_id": "main_01-12", "squad_ids": ["char_122_beagle"], "squad_skills": [0], "domain_rand": False, "seed": 11, "no_fast_forward": True},
            {"stage_id": "main_00-11", "squad_ids": ["char_122_beagle"], "squad_skills": [0], "domain_rand": False, "seed": 22, "no_fast_forward": True},
        ]
        obs = env.reset(domain_rand=False, specs=specs)
        noop = np.zeros((2, 4), dtype=np.int64)
        checked_frames = 0
        saw_multi_occ = False
        for _ in range(90):
            obs, _, done, _ = env.step(noop, auto_reset=False, domain_rand=False)
            for ei in range(2):
                # Count distinct occupied enemy tiles from grid ch15 (ground) + ch16 (air)
                occ = (obs["grid"][ei, 15].reshape(-1) > 0) | (obs["grid"][ei, 16].reshape(-1) > 0)
                n_occ = int(occ.sum())
                valid_e = obs["entities"][ei, :, 15] > 0.5
                etiles = obs["entity_tiles"][ei, valid_e]
                if n_occ >= 2:
                    saw_multi_occ = True
                    checked_frames += 1
                    expected_distinct = min(8, n_occ)
                    actual_distinct = len(set(etiles.tolist()))
                    assert actual_distinct == expected_distinct, (
                        f"Tile-dedup violated: n_occ={n_occ}, expected {expected_distinct} distinct tiles in top-8, got {actual_distinct} ({etiles.tolist()})"
                    )
            if np.all(done):
                break
        assert saw_multi_occ and checked_frames >= 10
        print(f"  PASS: verified tile-deduplicated Top-8 across {checked_frames} multi-enemy frames")
    finally:
        env.close()


def test_5_ping_pong_step_half_parity():
    print("[5/9] Testing Ping-Pong step_half_async + step_half_wait bit-exact parity with synchronous step()...")
    stages = ["main_00-11", "main_01-12", "main_03-08", "wk_fly_5"]
    env_sync = AueVecEnvV10(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        stage_list=stages,
        op_split="all",
        n_workers=2,
        envs_per_worker=4,
        seed=2025,
        pin_memory=False,
    )
    env_pp = AueVecEnvV10(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        stage_list=stages,
        op_split="all",
        n_workers=2,
        envs_per_worker=4,
        seed=2025,
        pin_memory=torch.cuda.is_available(),
    )
    try:
        assert env_pp.half_n0 == 4 and env_pp.half_n1 == 4
        obs_s = env_sync.reset(domain_rand=True)
        obs_p = env_pp.reset(domain_rand=True)
        for k in (*OBS_FIELDS, "stage_idx"):
            assert np.array_equal(obs_s[k], obs_p[k]), f"Reset mismatch on {k}"

        rng = np.random.default_rng(12345)
        for t in range(30):
            acts = pick_random_valid_actions(obs_s, rng)
            obs_s, rew_s, done_s, info_s = env_sync.step(acts, auto_reset=True, domain_rand=True)

            # Interleaved Ping-Pong: launch half 0, launch half 1, wait 0, wait 1!
            env_pp.step_half_async(0, acts[:4], auto_reset=True, domain_rand=True)
            env_pp.step_half_async(1, acts[4:], auto_reset=True, domain_rand=True)
            o0, r0, d0, i0 = env_pp.step_half_wait(0)
            o1, r1, d1, i1 = env_pp.step_half_wait(1)

            # Verify zero-copy slice backing!
            assert np.shares_memory(o0["grid"], env_pp._obs_bufs["grid"])
            assert np.shares_memory(o1["grid"], env_pp._obs_bufs["grid"])

            assert np.array_equal(rew_s[:4], r0) and np.array_equal(rew_s[4:], r1), f"Reward mismatch at step {t}"
            assert np.array_equal(done_s[:4], d0) and np.array_equal(done_s[4:], d1), f"Done mismatch at step {t}"
            for k in (*OBS_FIELDS, "stage_idx"):
                assert np.array_equal(obs_s[k][:4], o0[k]), f"Half-0 obs[{k}] mismatch at step {t}"
                assert np.array_equal(obs_s[k][4:], o1[k]), f"Half-1 obs[{k}] mismatch at step {t}"
            for ik in ("win", "three_star", "kills_ratio", "leaks", "stage_idx", "obs_stage_idx", "is_try2", "vision_coarse"):
                assert np.array_equal(info_s[ik][:4], i0[ik]) and np.array_equal(info_s[ik][4:], i1[ik])

        print(f"  PASS: 30 steps x 8 envs Ping-Pong (2 workers x 4 envs, pin_memory={env_pp.pin_memory}) 100% BIT-EXACT vs sync step()")
    finally:
        env_sync.close()
        env_pp.close()


def test_6_low_rarity_dr_retreat_penalty_and_trial_telemetry():
    print("[6/9] Testing low_rarity_sim_prob=1.0 sim-matched opStatic, retreat penalty fix & get_last_trial_reports...")
    env = AueVecEnvV10(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        stage_list=["main_00-11"],
        op_split="all",
        n_workers=1,
        envs_per_worker=2,
        max_skip_frames=0,
        low_rarity_sim_prob=1.0,
        seed=404,
    )
    try:
        # Part A: low_rarity_sim_prob=1.0 -> sim maxHp/atk/def and obs opStatic match 100%!
        obs = env.reset(domain_rand=True)
        for ei in range(2):
            dbg = env.get_squad_debug(ei)
            sc = dbg["low_rarity_scale"]
            assert 0.65 <= sc <= 0.85, f"Expected low_rarity_scale in [0.65, 0.85], got {sc}"
            for k, st in enumerate(dbg["squad_stats"]):
                if st is None:
                    continue
                np.testing.assert_allclose(obs["squad"][ei, k, 8], st["atk"] / 1000.0, atol=1e-5)
                np.testing.assert_allclose(obs["squad"][ei, k, 9], st["def"] / 1000.0, atol=1e-5)
                np.testing.assert_allclose(obs["squad"][ei, k, 14], min(2.5, st["maxHp"] / 4000.0), atol=1e-5)

        # Part B: Retreat penalty fix (<150f spam = 0.06 vs >=150f = 0.0, NO unconditional 0.15!)
        # Use a Medic (Ansel) so keeping vs retreating never alters enemy HP/pathing PBRS!
        env.set_config(low_rarity_sim_prob=0.0)
        base_spec = {
            "stage_id": "main_00-11",
            "squad_ids": ["char_212_ansel"],
            "squad_skills": [0],
            "domain_rand": False,
            "seed": 888,
            "no_fast_forward": True,
        }
        obs = env.reset(domain_rand=False, specs=[base_spec, base_spec])
        noop = np.zeros((2, 4), dtype=np.int64)
        for _ in range(25):
            if obs["mask_slot"][0, 0, 0] > 0.5:
                break
            obs, _, _, _ = env.step(noop, auto_reset=False, domain_rand=False)
        tile0 = int(np.flatnonzero(obs["mask_tile"][0, 0] > 0.5)[0])
        # Deploy Ansel in both envs
        obs, _, _, _ = env.step(np.array([[1, 0, tile0, 1], [1, 0, tile0, 1]], dtype=np.int64), auto_reset=False, domain_rand=False)
        # Next step (30 frames alive < 150): env0 retreats (spam retreat -> 0.06 penalty + 0.004 act cost), env1 noops
        obs, rew_spam, _, _ = env.step(np.array([[4, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64), auto_reset=False, domain_rand=False)
        diff_spam = float(rew_spam[1] - rew_spam[0])
        assert abs(diff_spam - 0.064) < 1e-4, f"Expected exact 0.064 spam-retreat penalty (<150f), got diff={diff_spam:.6f}"

        # Reset and wait 6 steps (180 frames >= 150) before retreating -> penalty MUST be exact 0.004 (act cost only, NO 0.15!)
        obs = env.reset(domain_rand=False, specs=[base_spec, base_spec])
        for _ in range(25):
            if obs["mask_slot"][0, 0, 0] > 0.5:
                break
            obs, _, _, _ = env.step(noop, auto_reset=False, domain_rand=False)
        tile0 = int(np.flatnonzero(obs["mask_tile"][0, 0] > 0.5)[0])
        obs, _, _, _ = env.step(np.array([[1, 0, tile0, 1], [1, 0, tile0, 1]], dtype=np.int64), auto_reset=False, domain_rand=False)
        for _ in range(6):
            obs, _, _, _ = env.step(noop, auto_reset=False, domain_rand=False)
        obs, rew_late, _, _ = env.step(np.array([[4, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64), auto_reset=False, domain_rand=False)
        diff_late = float(rew_late[1] - rew_late[0])
        assert abs(diff_late - 0.004) < 1e-4, f"Expected exact 0.004 late retreat cost (>=150f, no 0.15!), got diff={diff_late:.6f}"

        # Part C: get_last_trial_reports batch telemetry after episode finish
        obs = env.reset(domain_rand=True)
        for _ in range(220):
            obs, _, done, _ = env.step(noop, auto_reset=True, domain_rand=True)
            if np.all(done):
                break
        reps = env.get_last_trial_reports([0, 1])
        assert len(reps) == 2
        for rep in reps:
            assert rep["ev_feats"].shape == (64, 15) and rep["ev_feats"].dtype == np.float32
            assert rep["ev_tiles"].shape == (64,) and rep["ev_tiles"].dtype == np.int16
            assert rep["op_perf_mat"].shape == (8, 4) and rep["op_perf_mat"].dtype == np.float32
            assert "prev_win" in rep and "prev_leaks" in rep

        print(
            f"  PASS: low_rarity_scale matched sim & opStatic 100%; retreat pen spam={diff_spam:.4f} vs late={diff_late:.4f}; "
            f"get_last_trial_reports verified"
        )
    finally:
        env.close()


def test_7_symmetry_v10_real_stages():
    print("[7/9] Testing symmetry_v10.py Klein-4 involution & pair_bias_table equivariance on real stages...")
    symmetry_self_test()

    with open(STAGES_FILE, "r") as f:
        all_stages = json.load(f)
    stage_ids = list(all_stages.keys())[:12]
    s2g = stage_to_global_1based(stage_ids)
    stage_hw, tile_perm, dir_perm = build_klein4_stage_meta(all_stages, stage_ids)
    pb_tbl = build_klein4_pair_bias_table(all_stages, stage_ids, dtype=torch.float16)

    assert pb_tbl.shape == (4 * len(stage_ids) + 1, 140, 140, 4)
    assert torch.all(pb_tbl[0] == 0)

    # Pull real live simulator observations with deployed operators, enemies, and actions -> verify exact involution!
    env = AueVecEnvV10(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        stage_list=stage_ids[:4],
        op_split="all",
        n_workers=1,
        envs_per_worker=4,
        stage_to_global=s2g,
        seed=55,
    )
    try:
        obs_np = env.reset(domain_rand=False)
        rng = np.random.default_rng(9)
        for _ in range(25):
            acts = pick_random_valid_actions(obs_np, rng)
            obs_np, _, _, _ = env.step(acts, auto_reset=True, domain_rand=False)

        obs_t = {k: torch.from_numpy(v.copy()) for k, v in obs_np.items()}
        acts_t = torch.from_numpy(pick_random_valid_actions(obs_np, rng))

        for s in range(4):
            o1 = apply_klein4_obs_torch(obs_t, s, stage_hw, tile_perm, dir_perm)
            o2 = apply_klein4_obs_torch(o1, s, stage_hw, tile_perm, dir_perm, stage_idx_is_sym=True)
            o0 = apply_klein4_obs_torch(obs_t, 0, stage_hw, tile_perm, dir_perm)
            for k in obs_t:
                assert torch.equal(o2[k], o0[k]), f"Live obs T(T({k})) != T0({k}) for sym={s}"
            a1 = apply_klein4_act_torch(acts_t, s, tile_perm, dir_perm, stage_idx=obs_t["stage_idx"])
            a2 = apply_klein4_act_torch(a1, s, tile_perm, dir_perm, stage_idx=obs_t["stage_idx"])
            assert torch.equal(a2, acts_t), f"Live act T(T(a)) != a for sym={s}"

            # Check deployed facing channel permutation explicitly (ch8..11)
            for b in range(4):
                g = int(obs_t["stage_idx"][b])
                p = tile_perm[g, s]
                g_sym = int(o1["stage_idx"][b])
                g_id = int(o0["stage_idx"][b])
                assert torch.equal(pb_tbl[g_sym], pb_tbl[g_id][p][:, p])

        print(f"  PASS: Klein-4 bit-exact involution & pair_bias_table[{tuple(pb_tbl.shape)}] equivariance verified on live sim obs")
    finally:
        env.close()


def test_8_op_static_43_and_draft_context():
    print("[8/9] Testing OP_STATIC_DIM=43 & get_stage_draft_context alignment across all 216 ops...")
    env = AueVecEnvV10(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        stage_list=["main_00-11", "wk_fly_5"],
        op_split="all",
        n_workers=1,
        envs_per_worker=2,
        seed=42,
    )
    try:
        ctx = env.get_stage_draft_context("main_00-11")
        M = len(ctx["op_ids"])
        assert M == 216
        assert ctx["op_static"].shape == (M, 43)
        assert ctx["op_static_by_skill"].shape == (M, 3, 43)
        assert ctx["skill_feats"].shape == (M, 3, 24)
        assert ctx["grid"].shape == (36, 10, 14)

        id_to_idx = {oid: i for i, oid in enumerate(ctx["op_ids"])}
        sa_i = id_to_idx["char_172_svrash"]
        assert ctx["op_static_by_skill"][sa_i, 1, 25] == 0.0 and ctx["op_static_by_skill"][sa_i, 1, 41] == 1.0
        assert ctx["op_static_by_skill"][sa_i, 2, 25] == 1.0 and ctx["op_static_by_skill"][sa_i, 2, 41] == 0.0
        assert ctx["op_static"][id_to_idx["char_134_ifrit"], 40] == 1.0
        assert ctx["op_static"][id_to_idx["char_311_mudrok"], 42] == 1.0
        print(f"  PASS: get_stage_draft_context aligned across all {M} ops")
    finally:
        env.close()


def test_9_bc_replay_worker_v10_5():
    print("[9/9] Testing bc_replay_worker_v10.mjs (36,904 B/step, squad_tiles[8], dir_bias[...,10] & Klein-4 BC aug)...")
    with open(STAGES_FILE, "r") as f:
        all_stages = json.load(f)
    stage_ids = list(all_stages.keys())
    stage_hw, tile_perm, dir_perm = build_klein4_stage_meta(all_stages, stage_ids)

    bc = BCReplayStreamerV10(
        worker_js=BC_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        verified_file=VERIFIED_FILE,
        stage_list=stage_ids,
        exclude_ops=[],
        n_workers=2,
        seed=42,
        ev_aug_prob=0.35,
        vision_coarse_prob=0.25,
        three_star_bonus=12.0,
    )
    try:
        assert bc.bytes_per_step == 36904 == BC_STEP_DTYPE.itemsize
        vstat = bc.verify_sample(15)
        assert vstat["ok"] >= 15 and vstat["fail"] == 0, f"BC verify_sample(15) failed: {vstat}"

        eps = bc.sample_episodes(12, augment=True)
        assert len(eps) == 12
        max_ret = -1e9
        saw_nonzero_squad_tiles = False
        saw_nonzero_dim8 = False
        for ei, (obs, act, ret, weight, sidx) in enumerate(eps):
            L = act.shape[0]
            assert L > 5
            assert obs["grid"].shape == (L, GRID_CH, H_PAD, W_PAD)
            assert obs["squad"].shape == (L, N_SLOTS, SQUAD_DIM)
            assert obs["squad_tiles"].shape == (L, N_SLOTS) and obs["squad_tiles"].dtype == np.int16
            assert obs["dir_bias"].shape == (L, TILES_PAD, 4, DIR_GEOM_DIMS)
            assert obs["global"].shape == (L, GLOBAL_DIM)
            assert obs["priv_obs"].shape == (L, PRIV_DIM)
            assert_no_nan_inf(obs, f"bc_ep_{ei}")
            assert np.all(np.isfinite(ret))
            if int(obs["squad_tiles"].max()) > 0:
                saw_nonzero_squad_tiles = True
            if int(obs["dir_bias"][..., 8].max()) > 0:
                saw_nonzero_dim8 = True
            # Verify Klein-4 BC episode transform round-trip!
            gsi = sidx + 1
            for s in range(4):
                o1, a1, sg = apply_klein4_bc_episode(obs, act, s, gsi, stage_hw, tile_perm, dir_perm)
                assert sg == 1 + (gsi - 1) * 4 + s
                o2 = apply_klein4_obs_np(o1, s, stage_hw, tile_perm, dir_perm, base_stage_idx=np.full((L,), gsi, dtype=np.int64))
                a2 = apply_klein4_act_np(a1, s, tile_perm, dir_perm, stage_idx=np.full((L,), gsi, dtype=np.int64))
                assert np.array_equal(o2["grid"], obs["grid"])
                assert np.array_equal(o2["dir_bias"], obs["dir_bias"])
                assert np.array_equal(o2["squad_tiles"], obs["squad_tiles"])
                assert np.array_equal(a2, act)
            max_ret = max(max_ret, float(ret.max()))

        assert saw_nonzero_squad_tiles, "Expected non-zero squad_tiles in BC replays"
        assert saw_nonzero_dim8, "Expected non-zero dir_bias[..., 8] in BC replays"
        assert max_ret > 12.0, f"Expected BC returns > 12.0, got {max_ret:.2f}"
        print(
            f"  PASS: wire=36,904 B/step; verify_sample={vstat['ok']}/{vstat['checked']}; "
            f"12 BC episodes clean (squad_tiles, dir_bias[...,10], Klein-4 round-trip), max_ret={max_ret:.2f}"
        )
    finally:
        bc.close()


if __name__ == "__main__":
    test_1_sparse_wire_and_dense_parity()
    test_2_dir_geom_10_features()
    test_3_squad_tiles_mudrock_and_vision_coarse()
    test_4_tile_deduplicated_top8_entities()
    test_5_ping_pong_step_half_parity()
    test_6_low_rarity_dr_retreat_penalty_and_trial_telemetry()
    test_7_symmetry_v10_real_stages()
    test_8_op_static_43_and_draft_context()
    test_9_bc_replay_worker_v10_5()
    print("\nALL 9 V10.5 SIMULATOR, ENCODER, SPARSE IPC, PING-PONG & KLEIN-4 SYMMETRY SUITES PASSED!")
