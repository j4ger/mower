"""Comprehensive V11 Simulator, Aggro/Range Encoder, Remix/Procgen Pool, Expanded Roster, Ping-Pong, Klein-4 & BC Verification Suite."""
import json
import os
import subprocess
import sys
import numpy as np
import torch

V11_DIR = os.path.dirname(os.path.abspath(__file__))
SCRATCH_ROOT = os.path.abspath(os.path.join(V11_DIR, ".."))
AUE_DIR = os.path.join(SCRATCH_ROOT, "aue")
STAGES_FILE = os.path.join(V11_DIR, "extracted_stages_v8_clean.json")
REMIX_FILE = os.path.join(V11_DIR, "remix_stages_v11.json")
OPS_FILE = os.path.join(V11_DIR, "ops_v11.json")
OPS_SKILLS_FILE = os.path.join(V11_DIR, "ops_skills_v11.json")
VERIFIED_FILE = os.path.join(V11_DIR, "verified_v8_master.json")
SIM_WORKER_JS = os.path.join(V11_DIR, "sim_worker_v11.mjs")
BC_WORKER_JS = os.path.join(V11_DIR, "bc_replay_worker_v11.mjs")

ALL_UNSEEN_16 = {
    "main_03-08", "main_04-04", "main_05-06", "main_06-05",
    "wk_melee_6", "wk_toxic_5", "wk_armor_5", "wk_fly_5",
    "main_07-04", "main_07-11", "sub_04-2-3", "sub_05-4-2",
    "sub_06-1-2", "pro_a_2", "pro_b_2", "pro_c_2",
}

sys.path.insert(0, V11_DIR)
from vec_env_v11 import (
    AueVecEnvV11,
    BCReplayStreamerV11,
    ENV_FIXED_DTYPE,
    ENV_FIXED_BYTES,
    ENV_MAX_BYTES,
    BC_STEP_DTYPE,
    BC_STEP_BYTES,
    GRID_CH,
    H_PAD,
    W_PAD,
    TILES_PAD,
    N_SLOTS,
    OP_STATIC_DIM,
    SQUAD_DYN_DIM,
    SQUAD_DIM,
    ENTITY_DIM,
    GLOBAL_DIM,
    PRIV_DIM,
    DIR_GEOM_DIMS,
    I16_OBS_LEN,
    DIR_BIAS_ONE_U8,
    F32_OBS_LEN,
    OBS_FIELDS,
)
from symmetry_v11 import (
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


def test_1_v11_wire_sizes_and_dense_sparse_parity():
    print("[1/9] Testing V11 frozen wire sizes (32,688B fixed, 6,720B/slot sparse, 39,368B BC) & dense==sparse parity...")
    assert GRID_CH == 38
    assert OP_STATIC_DIM == 45
    assert SQUAD_DYN_DIM == 14
    assert SQUAD_DIM == 59
    assert ENTITY_DIM == 18
    assert GLOBAL_DIM == 27
    assert PRIV_DIM == 36
    assert DIR_GEOM_DIMS == 12
    assert I16_OBS_LEN == 80
    assert F32_OBS_LEN == 8115
    assert DIR_BIAS_ONE_U8 == 6720
    assert ENV_FIXED_BYTES == 32688 == ENV_FIXED_DTYPE.itemsize
    assert BC_STEP_BYTES == 39368 == BC_STEP_DTYPE.itemsize

    node_script = f"""
import {{ pathToFileURL }} from 'node:url';
import fs from 'node:fs';
import {{
  F32_OBS_LEN, I16_OBS_LEN, DIR_BIAS_ALL_U8, DIR_BIAS_ONE_U8, N_SLOTS,
  extractOpStaticAndMeta, buildStaticStageGeometry, getOpSkillReach, encodeObservationV11,
}} from {json.dumps(os.path.join(V11_DIR, "obs_encoder_v11.mjs"))};
const simMod = await import(pathToFileURL({json.dumps(os.path.join(AUE_DIR, "packages/sim/src/index.js"))}).href);
const contentMod = await import(pathToFileURL({json.dumps(os.path.join(AUE_DIR, "packages/content/src/index.js"))}).href);
const allStages = JSON.parse(fs.readFileSync({json.dumps(STAGES_FILE)}, 'utf8'));
const customSource = {{ ...contentMod.OFFICIAL_SOURCE, levels: {{ ...contentMod.OFFICIAL_SOURCE.levels, ...allStages }} }};
const deck = [
  {{ id: 'char_172_svrash', build: {{ elite: 2, level: 30, potential: 1, trust: 50, skill: 2, skillLevel: 7 }} }},
  {{ id: 'char_151_myrtle', build: {{ elite: 2, level: 30, potential: 1, trust: 50, skill: 0, skillLevel: 7 }} }},
  {{ id: 'char_212_ansel', build: {{ elite: 1, level: 30, potential: 1, trust: 50, skill: 0, skillLevel: 7 }} }},
  {{ id: 'char_122_beagle', build: {{ elite: 1, level: 30, potential: 1, trust: 50, skill: 0, skillLevel: 7 }} }},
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
encodeObservationV11({{
  simMod, w, content, geom, deckKeys: keys, opStaticFeatsList: statics, opMetaList: metas, opReachTables: reaches,
  kills: 0, leaks: 0, spawned: 5, frame: 450, trialInfo: null, visionCoarse: false, rng: null,
  f32Out: f32D, f32Off: 0, i16Out: i16D, i16Off: 0, dirU8Out: u8D, dirU8Off: 0, onlySlot: -1, sparseDirBias: false,
}});
const rS = encodeObservationV11({{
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
    env = AueVecEnvV11(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        ops_skills_file=OPS_SKILLS_FILE,
        stage_list=stages,
        op_split="all",
        n_workers=2,
        envs_per_worker=4,
        seed=123,
    )
    try:
        assert env.env_fixed_bytes == 32688
        assert env.handshake["version"] == "v11"
        assert env.handshake["grid_ch"] == 38
        assert env.handshake["op_static_dim"] == 45
        assert env.handshake["squad_dim"] == 59
        assert env.handshake["entity_dim"] == 18
        assert env.handshake["dir_geom_dims"] == 12
        assert env.handshake["dir_bias_one_u8"] == 6720

        obs = env.reset(domain_rand=True)
        assert obs["grid"].shape == (8, 38, 10, 14)
        assert obs["squad"].shape == (8, 8, 59)
        assert obs["entities"].shape == (8, 8, 18)
        assert obs["dir_bias"].shape == (8, 8, 140, 4, 12)
        assert obs["global"].shape == (8, 27)
        assert obs["priv_obs"].shape == (8, 36)
        assert_no_nan_inf(obs, "reset")

        rng = np.random.default_rng(7)
        for step_i in range(60):
            acts = pick_random_valid_actions(obs, rng)
            obs, rew, done, infos = env.step(acts, auto_reset=True, domain_rand=True)
            assert_no_nan_inf(obs, f"step {step_i}")
            assert np.all(np.isfinite(rew))
            for ei in range(8):
                for sk in range(N_SLOTS):
                    if obs["mask_slot"][ei, 0, sk] < 0.5:
                        assert int(obs["dir_bias"][ei, sk].max()) == 0
        ratio = env.total_sparse_bytes / max(1, env.total_dense_equiv_bytes)
        assert ratio < 0.95
        print(f"  PASS: fixed=32,688B, dir=6,720B/slot, BC=39,368B, dense==sparse bit-exact, sparse/dense={ratio:.2%}")
    finally:
        env.close()


def test_2_is_forever_dps_mult_taunt_and_shield_fixes():
    print("[2/9] Testing V11 isForever fix, Ceobe S2 dpsMult > 1.0, baseTauntNorm[43] & hasSelfShieldOrInvuln[44]...")
    with open(OPS_SKILLS_FILE, "r") as f:
        sk_data = json.load(f)
    by_id = {r["id"]: r for r in sk_data["operators"]}

    # Also cross-check against live sim_worker_v11 get_stage_draft_context!
    env = AueVecEnvV11(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        ops_skills_file=OPS_SKILLS_FILE,
        stage_list=["main_00-11"],
        op_split="all",
        n_workers=1,
        envs_per_worker=2,
        seed=42,
    )
    try:
        ctx = env.get_stage_draft_context("main_00-11")
        id_to_i = {oid: i for i, oid in enumerate(ctx["op_ids"])}
        assert ctx["op_static"].shape == (len(ctx["op_ids"]), 45)
        assert ctx["op_static_by_skill"].shape == (len(ctx["op_ids"]), 3, 45)
        assert ctx["grid"].shape == (38, 10, 14)

        def check_is_forever(oid, sk_idx, expected, label):
            v_file = by_id[oid]["op_static_by_skill"][sk_idx][29]
            v_sf = by_id[oid]["skill_feats"][sk_idx][4]
            v_live = float(ctx["op_static_by_skill"][id_to_i[oid], sk_idx, 29])
            assert v_file == expected and v_sf == expected and v_live == expected, (
                f"{label} ({oid} S{sk_idx+1}) isForever mismatch: file={v_file}, sf={v_sf}, live={v_live}, expected={expected}"
            )

        # Must be 0 (instant / next-attack skills with dur=-1)
        check_is_forever("char_171_bldsk", 1, 0.0, "Warfarin S2")
        check_is_forever("char_2013_cerber", 0, 0.0, "Ceobe S1")
        check_is_forever("char_134_ifrit", 1, 0.0, "Ifrit S2")

        # Must be 1 (forever / toggle / ramp-to-forever skills)
        check_is_forever("char_293_thorns", 2, 1.0, "Thorns S3")
        check_is_forever("char_017_huang", 1, 1.0, "Blaze S2")
        check_is_forever("char_264_f12yin", 1, 1.0, "Mountain S2")

        # Ceobe S2 dpsMult > 1.0 (batMul=0.4 -> 2.5x -> feat[22] = 0.5!)
        ceobe_s2_dps_norm = float(ctx["op_static_by_skill"][id_to_i["char_2013_cerber"], 1, 22])
        ceobe_s2_dps = ceobe_s2_dps_norm * 5.0
        assert ceobe_s2_dps > 1.5, f"Expected Ceobe S2 dpsMult > 1.5, got {ceobe_s2_dps:.3f}"
        assert by_id["char_2013_cerber"]["skill_meta"][1]["dpsMult"] > 1.5

        # baseTauntNorm [43]: Manticore (-1 -> 0.0) < SilverAsh (0 -> 0.3333)
        mantic_taunt = float(ctx["op_static"][id_to_i["char_215_mantic"], 43])
        sa_taunt = float(ctx["op_static"][id_to_i["char_172_svrash"], 43])
        assert abs(mantic_taunt - 0.0) < 1e-5, f"Expected Manticore baseTauntNorm=0.0, got {mantic_taunt}"
        assert abs(sa_taunt - (1.0 / 3.0)) < 1e-4, f"Expected SilverAsh baseTauntNorm=0.3333, got {sa_taunt}"

        # hasSelfShieldOrInvuln [44]: Specter S2 (undying=1) & Mudrock (shield=1)
        assert float(ctx["op_static_by_skill"][id_to_i["char_143_ghost"], 1, 44]) == 1.0
        assert float(ctx["op_static_by_skill"][id_to_i["char_311_mudrok"], 1, 44]) == 1.0

        print(
            f"  PASS: isForever exact (Warfarin/CeobeS1/IfritS2=0; ThornsS3/BlazeS2/MountainS2=1); "
            f"Ceobe S2 dpsMult={ceobe_s2_dps:.2f}; Manticore taunt={mantic_taunt:.2f}<{sa_taunt:.2f}; Specter/Mudrock shield=1"
        )
    finally:
        env.close()


def test_3_aggro_deploy_order_ranged_fire_and_entities_18():
    print("[3/9] Testing deployOrderRank, ch37 ally_aggro_rank, ch36 ranged threat, entities[15..17] & underRangedFire...")
    # main_01-12 has BOTH melee enemies AND ranged enemies (W / crossbowmen / casters)!
    env = AueVecEnvV11(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        ops_skills_file=OPS_SKILLS_FILE,
        stage_list=["main_01-12"],
        op_split="all",
        n_workers=1,
        envs_per_worker=2,
        max_skip_frames=0,
        seed=55,
    )
    try:
        spec = {
            "stage_id": "main_01-12",
            "squad_ids": ["char_123_fang", "char_122_beagle", "char_124_kroos", "char_212_ansel"],
            "squad_skills": [0, 0, 0, 0],
            "domain_rand": False,
            "seed": 101,
            "no_fast_forward": True,
        }
        obs = env.reset(domain_rand=False, specs=[spec, spec])
        noop = np.zeros((2, 4), dtype=np.int64)

        # Wait until slot 0 (Fang) is deployable, deploy slot 0
        for _ in range(25):
            if obs["mask_slot"][0, 0, 0] > 0.5:
                break
            obs, _, _, _ = env.step(noop, auto_reset=False, domain_rand=False)
        t0 = int(np.flatnonzero(obs["mask_tile"][0, 0] > 0.5)[0])
        obs, _, _, _ = env.step(np.array([[1, 0, t0, 1], [1, 0, t0, 1]], dtype=np.int64), auto_reset=False, domain_rand=False)
        # Only 1 deployed -> deployOrderRank[0] == 1.0
        assert abs(float(obs["squad"][0, 0, 45 + 11]) - 1.0) < 1e-5

        # Wait until slot 1 (Beagle) is deployable, deploy slot 1 on a path tile so ranged enemies will shoot her!
        for _ in range(30):
            if obs["mask_slot"][0, 0, 1] > 0.5:
                break
            obs, _, _, _ = env.step(noop, auto_reset=False, domain_rand=False)
        m_tiles = np.flatnonzero(obs["mask_tile"][0, 1] > 0.5)
        gpath = obs["grid"][0, 5].reshape(-1)
        path_m = [int(t) for t in m_tiles if gpath[t] > 0.1]
        t1 = path_m[len(path_m) // 2] if path_m else int(m_tiles[0])
        obs, _, _, _ = env.step(np.array([[1, 1, t1, 1], [1, 1, t1, 1]], dtype=np.int64), auto_reset=False, domain_rand=False)
        # 2 deployed -> slot 0 = 0.5, slot 1 = 1.0!
        assert abs(float(obs["squad"][0, 0, 45 + 11]) - 0.5) < 1e-5
        assert abs(float(obs["squad"][0, 1, 45 + 11]) - 1.0) < 1e-5

        # Deploy slot 2 (Kroos) on a ranged tile -> 3 deployed: slot 0 = 1/3, slot 1 = 2/3, slot 2 = 3/3!
        for _ in range(30):
            if obs["mask_slot"][0, 0, 2] > 0.5:
                break
            obs, _, _, _ = env.step(noop, auto_reset=False, domain_rand=False)
        r_tiles = np.flatnonzero(obs["mask_tile"][0, 2] > 0.5)
        t2 = int(r_tiles[len(r_tiles) // 2])
        obs, _, _, _ = env.step(np.array([[1, 2, t2, 1], [1, 2, t2, 1]], dtype=np.int64), auto_reset=False, domain_rand=False)

        r0_rank = float(obs["squad"][0, 0, 45 + 11])
        r1_rank = float(obs["squad"][0, 1, 45 + 11])
        r2_rank = float(obs["squad"][0, 2, 45 + 11])
        assert abs(r0_rank - 1.0 / 3.0) < 1e-5, f"Expected 1/3, got {r0_rank}"
        assert abs(r1_rank - 2.0 / 3.0) < 1e-5, f"Expected 2/3, got {r1_rank}"
        assert abs(r2_rank - 1.0) < 1e-5, f"Expected 1.0, got {r2_rank}"
        assert float(obs["squad"][0, 3, 45 + 11]) == 0.0, "Undeployed slot must have deployOrderRank == 0"

        # Check ch37 ally_aggro_rank on grid: strictly higher on t2 > t1 > t0, 0 elsewhere
        ch37 = obs["grid"][0, 37].reshape(-1)
        assert ch37[t2] > ch37[t1] > ch37[t0] > 0.0, f"Expected ch37[{t2}]>{ch37[t1]}>{ch37[t0]}>0, got {ch37[t2]}, {ch37[t1]}, {ch37[t0]}"
        assert int((ch37 > 0).sum()) == 3, f"Expected exactly 3 non-zero tiles in ch37, got {int((ch37 > 0).sum())}"

        # Step forward until ranged & melee enemies appear and ranged enemy fires at our squad!
        saw_melee_ent = False
        saw_ranged_ent = False
        saw_ch36 = False
        saw_under_ranged = False
        for _ in range(120):
            obs, _, done, _ = env.step(noop, auto_reset=False, domain_rand=False)
            ents = obs["entities"][0]
            for ei in range(8):
                if ents[ei, 17] > 0.5:
                    if ents[ei, 15] > 0.5 and ents[ei, 16] > 0.0:
                        saw_ranged_ent = True
                    elif ents[ei, 15] < 0.5 and ents[ei, 16] == 0.0:
                        saw_melee_ent = True
            if float(obs["grid"][0, 36].max()) > 0.0:
                saw_ch36 = True
            if float(obs["squad"][0, :, 45 + 13].max()) > 0.5:
                saw_under_ranged = True
            if saw_melee_ent and saw_ranged_ent and saw_ch36 and saw_under_ranged:
                break
            if np.all(done):
                break

        assert saw_melee_ent, "Expected melee enemy with entities[15]==0, entities[16]==0"
        assert saw_ranged_ent, "Expected ranged enemy with entities[15]==1, entities[16]>0"
        assert saw_ch36, "Expected non-zero ch36 ranged_enemy_threat_zone"
        assert saw_under_ranged, "Expected underRangedFire (dOff+13) == 1.0 when ranged enemy attacks/targets ally"

        # Verify isEnemyDefRanged matches @aue/sim combat.js (enemy_1069_icebrk is MELEE with rangeRadius=1.9 -> NOT ranged!)
        icebrk_chk = f"""
import fs from 'node:fs';
import {{ pathToFileURL }} from 'node:url';
const encMod = await import(pathToFileURL({json.dumps(os.path.join(V11_DIR, "obs_encoder_v11.mjs"))}).href);
const stages = JSON.parse(fs.readFileSync({json.dumps(STAGES_FILE)}, 'utf8'));
let icebrk = null;
for (const s of Object.values(stages)) {{
  if (s.enemies && s.enemies['enemy_1069_icebrk']) {{ icebrk = s.enemies['enemy_1069_icebrk']; break; }}
}}
if (!icebrk) throw new Error('enemy_1069_icebrk not found in stages');
console.log(JSON.stringify({{
  icebrk_applyWay: icebrk.applyWay,
  icebrk_rangeRadius: icebrk.rangeRadius,
  icebrk_isRanged: encMod.isEnemyDefRanged(icebrk),
  ranged_zero_rr: encMod.isEnemyDefRanged({{ applyWay: 'RANGED', rangeRadius: 0 }}),
  ranged_pos_rr: encMod.isEnemyDefRanged({{ applyWay: 'RANGED', rangeRadius: 1.8 }}),
}}));
"""
        r_ice = subprocess.run(["node", "--input-type=module", "-e", icebrk_chk], capture_output=True, text=True, check=True)
        ice_info = json.loads(r_ice.stdout.strip())
        assert ice_info["icebrk_isRanged"] is False, f"enemy_1069_icebrk MUST NOT be classified as ranged: {ice_info}"
        assert ice_info["ranged_zero_rr"] is False and ice_info["ranged_pos_rr"] is True, f"Unexpected isEnemyDefRanged: {ice_info}"

        print(
            f"  PASS: deployOrderRank=({r0_rank:.2f},{r1_rank:.2f},{r2_rank:.2f}); "
            f"ch37=({ch37[t0]:.2f},{ch37[t1]:.2f},{ch37[t2]:.2f}); ch36>0; entities[15..17] melee&ranged; "
            f"underRangedFire=1.0; enemy_1069_icebrk non-ranged"
        )
    finally:
        env.close()


def test_4_dir_geom_12_exact_air_and_choke_cov():
    print("[4/9] Testing DIR_GEOM_DIMS=12: dim10 exactAirPathCov (Sniper>0, Guard=0) & dim11 chokeCov (>0 on bottlenecks)...")
    env = AueVecEnvV11(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        remix_stages_file=REMIX_FILE,
        ops_file=OPS_FILE,
        ops_skills_file=OPS_SKILLS_FILE,
        stage_list=["wk_fly_5", "main_01-12"],
        op_split="all",
        n_workers=1,
        envs_per_worker=2,
        max_skip_frames=0,
        seed=88,
    )
    try:
        specs = [
            {
                "stage_id": "wk_fly_5",
                "squad_ids": ["char_103_angel", "char_208_melan"],  # Exusiai (anti-air) vs Melantha (ground-only)
                "squad_skills": [2, 0],
                "domain_rand": False,
                "seed": 11,
                "no_fast_forward": True,
            },
            {
                "stage_id": "procgen_003",  # corridor-choke procgen stage!
                "squad_ids": ["char_103_angel", "char_208_melan"],
                "squad_skills": [2, 0],
                "domain_rand": False,
                "seed": 12,
                "no_fast_forward": True,
            },
        ]
        obs = env.reset(domain_rand=False, specs=specs)
        noop = np.zeros((2, 4), dtype=np.int64)
        for _ in range(30):
            if (
                obs["mask_slot"][0, 0, 0] > 0.5
                and obs["mask_slot"][0, 0, 1] > 0.5
                and obs["mask_slot"][1, 0, 0] > 0.5
                and obs["mask_slot"][1, 0, 1] > 0.5
            ):
                break
            obs, _, _, _ = env.step(noop, auto_reset=False, domain_rand=False)

        sniper_air_max = int(obs["dir_bias"][0, 0, :, :, 10].max())
        guard_air_max = int(obs["dir_bias"][0, 1, :, :, 10].max())
        assert sniper_air_max > 0, f"Expected Sniper exactAirPathCov dim10 > 0 on wk_fly_5, got {sniper_air_max}"
        assert guard_air_max == 0, f"Expected ground-only Guard dim10 == 0, got {guard_air_max}"

        choke_real_max = int(obs["dir_bias"][0, 0, :, :, 11].max())
        choke_pg_max = int(obs["dir_bias"][1, 0, :, :, 11].max())
        assert choke_real_max > 0, f"Expected chokeCov dim11 > 0 on wk_fly_5, got {choke_real_max}"
        assert choke_pg_max > 0, f"Expected chokeCov dim11 > 0 on procgen corridor-choke, got {choke_pg_max}"

        print(
            f"  PASS: wk_fly_5 dim10 Sniper={sniper_air_max} > Guard={guard_air_max}; "
            f"dim11 chokeCov wk_fly_5={choke_real_max}, procgen_choke={choke_pg_max}"
        )
    finally:
        env.close()


def test_5_vision_coarse_v11_complete_masking():
    print("[5/9] Testing V11 visionCoarse masking (ch13, ch22, ch32..35, entities[10..11], glob[2..4,8] vs clean priv_obs)...")
    env = AueVecEnvV11(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        ops_skills_file=OPS_SKILLS_FILE,
        stage_list=["main_01-12"],
        op_split="all",
        n_workers=1,
        envs_per_worker=2,
        max_skip_frames=0,
        seed=99,
    )
    try:
        base_spec = {
            "stage_id": "main_01-12",
            "squad_ids": ["char_172_svrash", "char_151_myrtle", "char_122_beagle"],
            "squad_skills": [2, 0, 0],
            "domain_rand": False,
            "seed": 555,
            "no_fast_forward": True,
        }
        specs = [{**base_spec, "vision_coarse": False}, {**base_spec, "vision_coarse": True}]
        obs = env.reset(domain_rand=False, specs=specs)
        noop = np.zeros((2, 4), dtype=np.int64)

        for _ in range(25):
            if obs["mask_slot"][0, 0, 0] > 0.5:
                break
            obs, _, _, _ = env.step(noop, auto_reset=False, domain_rand=False)

        sa_tile = int(np.flatnonzero(obs["mask_tile"][0, 0] > 0.5)[0])
        obs, _, _, _ = env.step(np.array([[1, 0, sa_tile, 1], [1, 0, sa_tile, 1]], dtype=np.int64), auto_reset=False, domain_rand=False)
        ch32_base = obs["grid"][0, 32].copy()

        saw_s3 = False
        saw_boss_or_elite = False
        saw_glob8_diff = False

        for _ in range(110):
            acts = np.zeros((2, 4), dtype=np.int64)
            if obs["mask_slot"][0, 1, 0] > 0.5:
                acts[:] = [2, 0, 0, 0]
            obs, _, done, _ = env.step(acts, auto_reset=False, domain_rand=False)

            # priv_obs MUST stay bit-exact identical between clean and visionCoarse!
            np.testing.assert_allclose(obs["priv_obs"][0], obs["priv_obs"][1], atol=1e-6)
            # ch22 & entities[10..11] MUST ALWAYS be 0 under visionCoarse!
            assert float(obs["grid"][1, 22].max()) == 0.0, "visionCoarse leaked Elite/Boss into ch22!"
            assert float(obs["entities"][1, :, 10:12].max()) == 0.0, "visionCoarse leaked Elite/Boss into entities[10..11]!"
            # glob[2..4] MUST be [1.0, 0.0, 0.0] under visionCoarse!
            np.testing.assert_allclose(obs["global"][1, 2:5], [1.0, 0.0, 0.0], atol=1e-6)
            # glob[8] under visionCoarse MUST equal phone-faithful timer while priv_obs[27] keeps cleanRemR!
            dbg = env.get_squad_debug(1)
            expected_coarse_rem = max(0.0, 1.0 - (dbg["frame"] / 30.0) / 180.0)
            assert abs(float(obs["global"][1, 8]) - expected_coarse_rem) < 1e-5, (
                f"Expected coarse glob[8]={expected_coarse_rem:.5f}, got {obs['global'][1, 8]:.5f}"
            )
            assert abs(float(obs["priv_obs"][1, 27]) - float(obs["global"][0, 8])) < 1e-5
            if abs(float(obs["global"][1, 8]) - float(obs["global"][0, 8])) > 1e-3:
                saw_glob8_diff = True

            if float(obs["grid"][0, 22].max()) > 0.5:
                saw_boss_or_elite = True
            if obs["squad"][0, 0, 45 + 6] > 0.5:
                saw_s3 = True
                # Clean shows S3 active in ch13 & ch32; visionCoarse masks ch13 (< 1.0) and ch32..35 == base!
                assert float(obs["grid"][0, 13].max()) == 1.0
                assert float(obs["grid"][1, 13].max()) < 0.9
                assert float(obs["grid"][0, 32].sum()) > float(ch32_base.sum()) * 1.5
                np.testing.assert_allclose(
                    obs["grid"][1, 32:36],
                    np.stack([ch32_base, np.zeros_like(ch32_base), np.zeros_like(ch32_base), ch32_base]),
                    atol=1e-5,
                )
            if saw_s3 and saw_boss_or_elite and saw_glob8_diff:
                break
            if np.any(done):
                break

        assert saw_s3 and saw_boss_or_elite and saw_glob8_diff, (
            f"Missing check coverage: saw_s3={saw_s3}, saw_boss_or_elite={saw_boss_or_elite}, saw_glob8_diff={saw_glob8_diff}"
        )

        # Verify visionCoarse zero-leak for ch36, entities[15..16], and underRangedFire BEFORE any ranged enemy fires!
        obs_nf = env.reset(domain_rand=False, specs=specs)
        saw_clean_ranged_unfired = False
        for _ in range(90):
            obs_nf, _, done_nf, _ = env.step(noop, auto_reset=False, domain_rand=False)
            assert float(obs_nf["grid"][1, 36].max()) == 0.0, "visionCoarse leaked ch36 before any ranged shot!"
            assert float(obs_nf["entities"][1, :, 15:17].max()) == 0.0, "visionCoarse leaked entities[15..16] before any ranged shot!"
            assert float(obs_nf["squad"][1, :, 45 + 13].max()) == 0.0, "visionCoarse leaked underRangedFire before any ranged shot!"
            if float(obs_nf["grid"][0, 36].max()) > 0.0 and float(obs_nf["entities"][0, :, 15].max()) > 0.5:
                saw_clean_ranged_unfired = True
                break
            if np.any(done_nf):
                break
        assert saw_clean_ranged_unfired, "Expected clean env to see unfired ranged enemy on main_01-12"

        print("  PASS: visionCoarse masked ch13, ch22, ch32..35, ch36/ent[15..16]/underRangedFire (pre-shot), entities[10..11], glob[2..4,8] while priv_obs stayed bit-exact!")
    finally:
        env.close()


def test_6_ops_v11_and_remix_pool_v11_audit():
    print("[6/9] Auditing ops_v11.json (~415 ops, 24 balanced unseen) & remix_stages_v11.json (320 clean, 0 unseen overlap)...")
    with open(OPS_FILE, "r") as f:
        ops = json.load(f)
    train_ops = [o for o in ops if not o["unseen"]]
    unseen_ops = [o for o in ops if o["unseen"]]
    assert len(train_ops) >= 300, f"Expected >= 300 train ops, got {len(train_ops)}"
    assert len(unseen_ops) == 24, f"Expected 24 unseen ops, got {len(unseen_ops)}"
    unseen_profs = set(o["profession"] for o in unseen_ops)
    assert len(unseen_profs) == 8, f"Expected all 8 classes in unseen 24, got {unseen_profs}"
    for o in ops:
        assert "build" in o and "e2_30_build" in o

    with open(REMIX_FILE, "r") as f:
        remix = json.load(f)
    assert len(remix) == 320, f"Expected 320 remix+procgen stages, got {len(remix)}"
    remix_ids = [k for k in remix if k.startswith("remix_")]
    procgen_ids = [k for k in remix if k.startswith("procgen_")]
    assert len(remix_ids) == 256 and len(procgen_ids) == 64
    assert len(set(remix.keys()) & ALL_UNSEEN_16) == 0, "Unseen stage overlap detected!"
    for sid, st in remix.items():
        assert not st.get("testing", False), f"Stage {sid} has testing=True!"
        assert st["level"]["height"] <= 10 and st["level"]["width"] <= 14

    # Verify 100% of all 320 remix/procgen stages pass levelAt() cleanly without testing: true!
    node_chk = f"""
import fs from 'node:fs';
import {{ pathToFileURL }} from 'node:url';
const levelsMod = await import(pathToFileURL({json.dumps(os.path.join(AUE_DIR, "packages/content/src/levels.js"))}).href);
const remix = JSON.parse(fs.readFileSync({json.dumps(REMIX_FILE)}, 'utf8'));
let ok = 0;
for (const [sid, st] of Object.entries(remix)) {{
  if (st.testing) throw new Error('testing flag on ' + sid);
  const la = levelsMod.levelAt(sid, 'NORMAL', () => ({{}}), {{ [sid]: st }});
  if (la.level.uncovered && la.level.uncovered.length > 0) throw new Error('uncovered on ' + sid);
  ok++;
}}
console.log(JSON.stringify({{ ok }}));
"""
    res = subprocess.run(["node", "--input-type=module", "-e", node_chk], capture_output=True, text=True, check=True)
    assert json.loads(res.stdout.strip())["ok"] == 320

    # Verify sim_worker_v11 samples remix stages cleanly when remix_prob=1.0!
    env = AueVecEnvV11(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        remix_stages_file=REMIX_FILE,
        ops_file=OPS_FILE,
        ops_skills_file=OPS_SKILLS_FILE,
        stage_list=["main_00-11", "main_01-12"],
        op_split="train",
        n_workers=1,
        envs_per_worker=4,
        remix_prob=1.0,
        seed=77,
    )
    try:
        assert env.handshake["num_remix_stages"] == 320
        obs = env.reset(domain_rand=True)
        assert_no_nan_inf(obs, "remix_reset")
        for ei in range(4):
            sid = env.get_squad_debug(ei)["stage_id"]
            assert sid.startswith("remix_") or sid.startswith("procgen_"), f"Expected remix/procgen stage, got {sid}"
        rng = np.random.default_rng(1)
        for _ in range(15):
            obs, rew, _, _ = env.step(pick_random_valid_actions(obs, rng), auto_reset=True, domain_rand=True)
            assert_no_nan_inf(obs, "remix_step")
        print(
            f"  PASS: ops_v11={len(ops)} ({len(train_ops)} train + 24 unseen across 8 classes); "
            f"remix_v11=320 (256 remix + 64 procgen, 100% levelAt clean, 0 unseen overlap, live stepped)"
        )
    finally:
        env.close()


def test_7_pbrs_scale_level_tier_dr_and_eval_e2_30():
    print("[7/9] Testing pbrs_scale annealing, level_tier_dr_prob=1.0 & eval_e2_30 fair 3-Tier evaluation...")
    env = AueVecEnvV11(
        worker_js=SIM_WORKER_JS,
        aue_dir=AUE_DIR,
        stages_file=STAGES_FILE,
        ops_file=OPS_FILE,
        ops_skills_file=OPS_SKILLS_FILE,
        stage_list=["main_00-11"],
        op_split="all",
        n_workers=1,
        envs_per_worker=4,
        max_skip_frames=0,
        low_rarity_sim_prob=0.0,
        level_tier_dr_prob=1.0,
        seed=404,
    )
    try:
        # Part A: level_tier_dr_prob=1.0 -> sim stats match opStatic 100% and scale != 1.0 across E1-60/E2-30/E2-60!
        obs = env.reset(domain_rand=True)
        tiers_seen = set()
        for ei in range(4):
            dbg = env.get_squad_debug(ei)
            tiers_seen.add(dbg["level_tier_label"])
            sc = dbg["low_rarity_scale"]
            assert 0.70 <= sc <= 1.20, f"Unexpected level_tier scale {sc}"
            for k, st in enumerate(dbg["squad_stats"]):
                if st is None:
                    continue
                np.testing.assert_allclose(obs["squad"][ei, k, 8], st["atk"] / 1000.0, atol=1e-5)
                np.testing.assert_allclose(obs["squad"][ei, k, 9], st["def"] / 1000.0, atol=1e-5)
                np.testing.assert_allclose(obs["squad"][ei, k, 14], min(2.5, st["maxHp"] / 4000.0), atol=1e-5)
        assert tiers_seen.issubset({"E1-60", "E2-30", "E2-60"}) and len(tiers_seen) >= 1

        # Part B: per-spec e2_30=True vs e2_30=False on SilverAsh (nat E2-1 vs E2-30 -> strictly higher HP/ATK!)
        env.set_config(level_tier_dr_prob=0.0, low_rarity_sim_prob=0.0)
        sp_nat = {"stage_id": "main_00-11", "squad_ids": ["char_172_svrash"], "squad_skills": [2], "domain_rand": False, "e2_30": False, "no_fast_forward": True}
        sp_e230 = {**sp_nat, "e2_30": True}
        obs = env.reset(domain_rand=False, specs=[sp_nat, sp_e230, sp_nat, sp_e230])
        d_nat = env.get_squad_debug(0)
        d_e230 = env.get_squad_debug(1)
        assert d_e230["eval_e2_30"] is True and d_nat["eval_e2_30"] is False
        assert d_e230["squad_stats"][0]["atk"] > d_nat["squad_stats"][0]["atk"], (
            f"Expected SilverAsh E2-30 ATK ({d_e230['squad_stats'][0]['atk']}) > natural E2-1 ATK ({d_nat['squad_stats'][0]['atk']})"
        )
        np.testing.assert_allclose(obs["squad"][1, 0, 8], d_e230["squad_stats"][0]["atk"] / 1000.0, atol=1e-5)

        # Part C: pbrs_scale = 1.0 vs 0.4 scales ONLY PBRS shaping reward proportionally (never leak penalty)!
        env.set_config(pbrs_scale=1.0)
        obs = env.reset(domain_rand=False, specs=[{**sp_nat, "seed": 77}] * 4)
        noop = np.zeros((4, 4), dtype=np.int64)
        r_full = 0.0
        n_clean_steps = 0
        for _ in range(25):
            _, rw, _, info = env.step(noop, auto_reset=False, domain_rand=False)
            if info["leaked"][0] > 0.5:
                break
            r_full += float(rw[0])
            n_clean_steps += 1

        env.set_config(pbrs_scale=0.4)
        obs = env.reset(domain_rand=False, specs=[{**sp_nat, "seed": 77}] * 4)
        r_scaled = 0.0
        for _ in range(n_clean_steps):
            _, rw, _, info = env.step(noop, auto_reset=False, domain_rand=False)
            assert info["leaked"][0] < 0.5
            r_scaled += float(rw[0])
        assert n_clean_steps >= 5 and abs(r_full) > 1e-4, f"Expected non-zero PBRS reward, got {r_full}"
        assert abs(r_scaled - 0.4 * r_full) < 1e-4, f"Expected r_scaled={0.4*r_full:.5f}, got {r_scaled:.5f}"

        # Part D: --e2-30 mode MUST have non-zero S3 skill_feats for E1-default 6* ops (Blaze/Ifrit/Mudrock/etc.)!
        with open(OPS_SKILLS_FILE, "r") as f:
            sk_all = {r["id"]: r for r in json.load(f)["operators"]}
        check_6star = ["char_017_huang", "char_134_ifrit", "char_311_mudrok", "char_188_helage", "char_2013_cerber", "char_479_sleach"]
        for oid in check_6star:
            s3_file = np.asarray(sk_all[oid]["skill_feats"][2], dtype=np.float32)
            assert float(np.abs(s3_file).sum()) > 0.0, f"ops_skills_v11.json has all-zero S3 skill_feats for {oid}!"

        env_e2 = AueVecEnvV11(
            worker_js=SIM_WORKER_JS,
            aue_dir=AUE_DIR,
            stages_file=STAGES_FILE,
            ops_file=OPS_FILE,
            ops_skills_file=OPS_SKILLS_FILE,
            stage_list=["main_00-11"],
            op_split="unseen",
            n_workers=1,
            envs_per_worker=1,
            eval_e2_30=True,
            seed=405,
        )
        try:
            ctx_e2 = env_e2.get_stage_draft_context("main_00-11")
            e2_i = {oid: i for i, oid in enumerate(ctx_e2["op_ids"])}
            for oid in check_6star:
                idx_o = e2_i[oid]
                assert ctx_e2["skill_mask"][idx_o, 2] == 1.0, f"Expected S3 unlocked in --e2-30 for {oid}"
                s3_live = ctx_e2["skill_feats"][idx_o, 2]
                assert float(np.abs(s3_live).sum()) > 0.0, f"Live --e2-30 returned all-zero S3 skill_feats for {oid}!"
        finally:
            env_e2.close()

        print(
            f"  PASS: level_tier_dr tiers={sorted(tiers_seen)}; eval_e2_30 ATK {d_nat['squad_stats'][0]['atk']}->{d_e230['squad_stats'][0]['atk']}; "
            f"pbrs_scale 1.0({r_full:.4f}) -> 0.4({r_scaled:.4f}); --e2-30 S3 skill_feats non-zero on all 6* unseen!"
        )
    finally:
        env.close()


def test_8_ping_pong_parity_and_klein4_symmetry_v11():
    print("[8/9] Testing Ping-Pong step_half bit-exact parity & Klein-4 involution across all 38 grid ch & 12 dir dims...")
    symmetry_self_test()

    stages = ["main_00-11", "main_01-12", "main_03-08", "wk_fly_5"]
    with open(STAGES_FILE, "r") as f:
        all_stages = json.load(f)
    s2g = stage_to_global_1based(stages)
    stage_hw, tile_perm, dir_perm = build_klein4_stage_meta(all_stages, stages)
    pb_tbl = build_klein4_pair_bias_table(all_stages, stages, dtype=torch.float16)

    env_sync = AueVecEnvV11(
        worker_js=SIM_WORKER_JS, aue_dir=AUE_DIR, stages_file=STAGES_FILE, ops_file=OPS_FILE, ops_skills_file=OPS_SKILLS_FILE,
        stage_list=stages, op_split="all", n_workers=2, envs_per_worker=4, stage_to_global=s2g, seed=2025, pin_memory=False,
    )
    env_pp = AueVecEnvV11(
        worker_js=SIM_WORKER_JS, aue_dir=AUE_DIR, stages_file=STAGES_FILE, ops_file=OPS_FILE, ops_skills_file=OPS_SKILLS_FILE,
        stage_list=stages, op_split="all", n_workers=2, envs_per_worker=4, stage_to_global=s2g, seed=2025, pin_memory=torch.cuda.is_available(),
    )
    try:
        obs_s = env_sync.reset(domain_rand=True)
        obs_p = env_pp.reset(domain_rand=True)
        for k in (*OBS_FIELDS, "stage_idx"):
            assert np.array_equal(obs_s[k], obs_p[k])

        rng = np.random.default_rng(12345)
        for t in range(25):
            acts = pick_random_valid_actions(obs_s, rng)
            obs_s, rew_s, done_s, info_s = env_sync.step(acts, auto_reset=True, domain_rand=True)
            env_pp.step_half_async(0, acts[:4], auto_reset=True, domain_rand=True)
            env_pp.step_half_async(1, acts[4:], auto_reset=True, domain_rand=True)
            o0, r0, d0, i0 = env_pp.step_half_wait(0)
            o1, r1, d1, i1 = env_pp.step_half_wait(1)
            assert np.array_equal(rew_s[:4], r0) and np.array_equal(rew_s[4:], r1)
            assert np.array_equal(done_s[:4], d0) and np.array_equal(done_s[4:], d1)
            for k in (*OBS_FIELDS, "stage_idx"):
                assert np.array_equal(obs_s[k][:4], o0[k]), f"Half-0 {k} mismatch at step {t}"
                assert np.array_equal(obs_s[k][4:], o1[k]), f"Half-1 {k} mismatch at step {t}"

        # Live V11 Klein-4 involution test on obs_s (38 grid ch, 12 dir_bias dims, 59 squad, 18 entities)
        obs_t = {k: torch.from_numpy(v.copy()) for k, v in obs_s.items()}
        acts_t = torch.from_numpy(pick_random_valid_actions(obs_s, rng))
        for s in range(4):
            o1 = apply_klein4_obs_torch(obs_t, s, stage_hw, tile_perm, dir_perm)
            o2 = apply_klein4_obs_torch(o1, s, stage_hw, tile_perm, dir_perm, stage_idx_is_sym=True)
            o0 = apply_klein4_obs_torch(obs_t, 0, stage_hw, tile_perm, dir_perm)
            for k in obs_t:
                assert torch.equal(o2[k], o0[k]), f"Live V11 obs T(T({k})) != T0({k}) for sym={s}"
            a1 = apply_klein4_act_torch(acts_t, s, tile_perm, dir_perm, stage_idx=obs_t["stage_idx"])
            a2 = apply_klein4_act_torch(a1, s, tile_perm, dir_perm, stage_idx=obs_t["stage_idx"])
            assert torch.equal(a2, acts_t)
            for b in range(8):
                g = int(obs_t["stage_idx"][b])
                p = tile_perm[g, s]
                assert torch.equal(pb_tbl[int(o1["stage_idx"][b])], pb_tbl[int(o0["stage_idx"][b])][p][:, p])

        print(f"  PASS: 25 steps x 8 envs Ping-Pong 100% BIT-EXACT + Klein-4 T(T(x))==x across 38 grid ch & 12 dir dims!")
    finally:
        env_sync.close()
        env_pp.close()


def test_9_bc_replay_worker_v11():
    print("[9/9] Testing bc_replay_worker_v11.mjs (39,368 B/step, 38 ch, 59 squad, 18 ent, 12 dir dims & Klein-4 BC)...")
    with open(STAGES_FILE, "r") as f:
        all_stages = json.load(f)
    stage_ids = list(all_stages.keys())
    stage_hw, tile_perm, dir_perm = build_klein4_stage_meta(all_stages, stage_ids)

    bc = BCReplayStreamerV11(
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
        assert bc.bytes_per_step == 39368 == BC_STEP_BYTES
        vstat = bc.verify_sample(15)
        assert vstat["ok"] >= 15 and vstat["fail"] == 0, f"BC verify_sample(15) failed: {vstat}"

        eps = bc.sample_episodes(10, augment=True)
        assert len(eps) == 10
        saw_ch37 = False
        saw_dim11 = False
        max_ret = -1e9
        for ei, (obs, act, ret, weight, sidx) in enumerate(eps):
            L = act.shape[0]
            assert L > 5
            assert obs["grid"].shape == (L, 38, 10, 14)
            assert obs["squad"].shape == (L, 8, 59)
            assert obs["entities"].shape == (L, 8, 18)
            assert obs["dir_bias"].shape == (L, 140, 4, 12)
            assert_no_nan_inf(obs, f"bc_ep_{ei}")
            if float(obs["grid"][:, 37].max()) > 0.0:
                saw_ch37 = True
            if int(obs["dir_bias"][..., 11].max()) > 0:
                saw_dim11 = True
            max_ret = max(max_ret, float(ret.max()))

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

        assert saw_ch37 and saw_dim11 and max_ret > 12.0
        print(
            f"  PASS: wire=39,368 B/step; verify_sample={vstat['ok']}/{vstat['checked']}; "
            f"10 BC episodes clean (ch37, dim11, Klein-4 round-trip), max_ret={max_ret:.2f}"
        )
    finally:
        bc.close()


if __name__ == "__main__":
    test_1_v11_wire_sizes_and_dense_sparse_parity()
    test_2_is_forever_dps_mult_taunt_and_shield_fixes()
    test_3_aggro_deploy_order_ranged_fire_and_entities_18()
    test_4_dir_geom_12_exact_air_and_choke_cov()
    test_5_vision_coarse_v11_complete_masking()
    test_6_ops_v11_and_remix_pool_v11_audit()
    test_7_pbrs_scale_level_tier_dr_and_eval_e2_30()
    test_8_ping_pong_parity_and_klein4_symmetry_v11()
    test_9_bc_replay_worker_v11()
    print("\nALL 9 V11 SIMULATOR, AGGRO/RANGE ENCODER, REMIX/PROCGEN, ROSTER, PING-PONG & KLEIN-4 SUITES PASSED!")
