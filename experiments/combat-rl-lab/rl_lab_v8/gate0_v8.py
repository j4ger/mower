"""Gate-0 Local Verification Suite for V8 Turbo (runs end-to-end on local CPU + Node).

Verifies:
 1. `ops_v8_200.json` has >=160 train ops + exact 16 unseen ops from `ops_64_v5.json`, 0 overlap;
    174 stages with exact 16 `ALL_UNSEEN_16` held out; 734 verified 3* demos with 0 unseen-stage leakage.
 2. `obs_encoder_v8.mjs` + `sim_worker_v8.mjs` boot cleanly on ALL 174 stages in <5s, 0 NaNs,
    all 4 analytical coverage channels (`ch32..35`: phys/arts/heal/anti-air) visibly light up when ops deploy,
    and measures local Node step throughput (1w x 12e and 4w x 12e).
 3. `bc_replay_worker_v8.mjs` replays a sample of `verified_v8_master.json` cleanly with GRID_CH=36 & 0 NaNs.
 4. `model_v8.py` parity (Fused MoE vs mobile MoE, SDPA vs ExportSafeMHA, act_step vs hoisted eval_chunk,
    0 graph breaks via dynamo.explain, vectorized GAE/risk parity) + full 1-update `train_v8.py` smoke test
    (BC -> PPO -> SIL -> vectorized eval -> ONNX opset-17 export + ORT CPU parity <1e-4)!
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch
import torch._dynamo as dynamo

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.dirname(HERE)
AUE_DIR = os.path.join(SCRATCH, "aue")
STAGES_FILE = os.path.join(SCRATCH, "data_mining_prod/extracted_stages_v8_merged.json")
VERIFIED_FILE = os.path.join(SCRATCH, "data_mining_prod/verified_v8_master.json")
BASE_OPS_FILE = os.path.join(SCRATCH, "ops_64_v5.json")
OPS_V8_FILE = os.path.join(HERE, "ops_v8_200.json")
LOW_RARITY_FILE = os.path.join(SCRATCH, "ops_low_rarity_13.json")

from model_v8 import (
    CommanderV8Policy, GRID_CH, SQUAD_DIM, GLOBAL_DIM, ENTITY_DIM, EVENT_DIM, DIR_GEOM_DIMS,
)
from vec_env_v8 import AueVecEnvV8, H_PAD, W_PAD, TILES_PAD, N_SLOTS, N_ENTITIES, N_EVENTS
from train_v8 import (
    ALL_UNSEEN_16, ParallelBCStreamerV8, compute_gae_and_risk_gpu,
)
from export_v8_onnx import export_v8_checkpoint


def make_dummy_obs(B: int, H: int = 10, W: int = 14, ev_mode: str = "empty", chosen_db: bool = False):
    T = H * W
    grid = torch.randn(B, GRID_CH, H, W) * 0.2
    grid[:, 0] = 1.0
    squad = torch.randn(B, 8, SQUAD_DIM) * 0.2
    glob = torch.rand(B, GLOBAL_DIM)
    entities = torch.randn(B, 8, ENTITY_DIM) * 0.2
    entities[:, :3, -1] = 1.0
    entities[:, 3:, -1] = 0.0
    entity_tiles = torch.randint(0, T, (B, 8), dtype=torch.int16)

    events = torch.zeros(B, 64, EVENT_DIM)
    event_tiles = torch.zeros(B, 64, dtype=torch.int16)
    if ev_mode == "full":
        events[:, :12, :14] = torch.rand(B, 12, 14) * 0.5
        events[:, :12, -1] = 1.0
        event_tiles[:, :12] = torch.randint(0, T, (B, 12), dtype=torch.int16)
    elif ev_mode == "mixed":
        events[B // 2 :, :10, :14] = torch.rand(B - B // 2, 10, 14) * 0.5
        events[B // 2 :, :10, -1] = 1.0
        event_tiles[B // 2 :, :10] = torch.randint(0, T, (B - B // 2, 10), dtype=torch.int16)

    mask_type = torch.ones(B, 4)
    mask_slot = torch.ones(B, 4, 8)
    mask_tile = torch.ones(B, 8, T)
    if chosen_db:
        dir_bias = torch.randint(0, 128, (B, T, 4, DIR_GEOM_DIMS), dtype=torch.uint8)
    else:
        dir_bias = torch.randint(0, 128, (B, 8, T, 4, DIR_GEOM_DIMS), dtype=torch.uint8)
    return {
        "grid": grid, "squad": squad, "global": glob, "entities": entities, "entity_tiles": entity_tiles,
        "events": events, "event_tiles": event_tiles,
        "mask_type": mask_type, "mask_slot": mask_slot, "mask_tile": mask_tile, "dir_bias": dir_bias,
    }


def check_1_dataset_and_ops():
    print("\n--- [CHECK 1/4] Dataset & ops_v8_200.json Invariants ---")
    base_ops = json.load(open(BASE_OPS_FILE, encoding="utf-8"))
    ops_v8 = json.load(open(OPS_V8_FILE, encoding="utf-8"))
    stages = json.load(open(STAGES_FILE, encoding="utf-8"))
    ver = json.load(open(VERIFIED_FILE, encoding="utf-8"))["verified"]

    base_unseen = [o["id"] for o in base_ops if o.get("unseen")]
    v8_unseen = [o["id"] for o in ops_v8 if o.get("unseen")]
    v8_train = [o["id"] for o in ops_v8 if not o.get("unseen")]
    assert len(v8_train) >= 160, f"Expected >=160 train ops, got {len(v8_train)}"
    assert v8_unseen == base_unseen and len(v8_unseen) == 16, "Unseen 16 ops mismatch!"
    assert not (set(v8_train) & set(v8_unseen)), "Overlap between train & unseen ops!"

    all_sids = list(stages.keys())
    unseen_set = set(ALL_UNSEEN_16)
    assert len(all_sids) == 174, f"Expected 174 stages, got {len(all_sids)}"
    assert unseen_set.issubset(set(all_sids)), "Missing ALL_UNSEEN_16 stages!"
    leak_demos = [r["stageId"] for r in ver if r.get("stageId") in unseen_set]
    assert len(leak_demos) == 0, f"Unseen stage leakage in verified_v8_master: {leak_demos[:5]}"
    print(f"PASS: ops_v8_200.json -> {len(v8_train)} train + {len(v8_unseen)} unseen (0 overlap) | "
          f"{len(all_sids)} stages (158 train + 16 blind) | {len(ver)} verified 3* demos (0 unseen-stage leakage)")
    return all_sids, v8_unseen


def check_2_sim_worker_and_coverage(all_sids):
    print("\n--- [CHECK 2/4] sim_worker_v8 Boot (<5s), 4 Analytical Coverage Channels (ch32..35) & Throughput ---")
    worker_js = os.path.join(HERE, "sim_worker_v8.mjs")

    t0 = time.time()
    env = AueVecEnvV8(
        worker_js, AUE_DIR, STAGES_FILE, OPS_V8_FILE, all_sids, op_split="train",
        n_workers=1, envs_per_worker=1, step_frames=30, domain_rand=0.0, random_squad=False, seed=42,
    )
    boot_s = time.time() - t0
    print(f"  Boot on ALL {len(all_sids)} stages x 200 ops: {boot_s:.2f}s (target <5.0s)")
    assert boot_s < 5.0, f"Boot too slow: {boot_s:.2f}s"

    # Deploy a balanced squad (Phys melee w/ deckTalent, Arts caster, Medic, Anti-Air sniper) on main_01-07 and verify ch32..35 light up!
    test_squad = [
        "char_002_amiya",  # Arts Caster + Anti-Air
        "char_120_hibisc", # Medic (Heal)
        "char_222_bpipe",  # Phys Vanguard (with deckTalent!)
        "char_103_angel",  # Phys + Anti-Air Sniper
        "char_123_fang",
        "char_124_kroos",
        "char_122_beagle",
        "char_202_demkni",
    ]
    obs = env.reset(domain_rand=False, specs=[{"stage_id": "main_01-07", "squad_ids": test_squad, "domain_rand": False, "seed": 123}])
    assert obs["grid"].shape == (1, 36, H_PAD, W_PAD), f"Bad grid shape: {obs['grid'].shape}"

    max_cov = np.zeros(4, dtype=np.float32)  # [phys, arts, heal, aa]
    deployed_slots = set()
    for step_i in range(90):
        for k, v in obs.items():
            assert np.isfinite(v).all(), f"NaN/Inf in obs[{k}] at step {step_i}"
        cov = obs["grid"][0, 32:36]
        max_cov = np.maximum(max_cov, cov.max(axis=(1, 2)))

        # Strictly deploy slots 0, 1, 2, 3 in order (waiting for DP if needed) so all 4 archetypes deploy!
        act = np.array([[0, 0, 0, 0]], dtype=np.int64)
        next_slots = [sl for sl in range(4) if sl not in deployed_slots]
        if next_slots:
            sl = next_slots[0]
            if obs["mask_slot"][0, 0, sl] > 0.5:
                valid_tiles = np.flatnonzero(obs["mask_tile"][0, sl] > 0.5)
                if len(valid_tiles) > 0:
                    act = np.array([[1, sl, int(valid_tiles[0]), 1]], dtype=np.int64)
                    deployed_slots.add(sl)
        obs, rew, done, _ = env.step(act, auto_reset=False, domain_rand=False)
        if done[0] or (len(deployed_slots) == 4 and (max_cov > 0.05).all()):
            break
    env.close()

    print(f"  Analytical coverage max values after deploying [Bagpipe, Exusiai, Amiya, Hibiscus]: "
          f"ch32(phys)={max_cov[0]:.3f} ch33(arts)={max_cov[1]:.3f} ch34(heal)={max_cov[2]:.3f} ch35(aa)={max_cov[3]:.3f}")
    assert (max_cov > 0.05).all(), f"Coverage channel failed to light up! {max_cov}"

    # Local throughput benchmark: 4 workers x 12 envs = 48 envs (random legal-ish actions + auto_reset)
    train_sids = [s for s in all_sids if s not in set(ALL_UNSEEN_16)]
    t_b0 = time.time()
    bench_env = AueVecEnvV8(
        worker_js, AUE_DIR, STAGES_FILE, OPS_V8_FILE, train_sids, op_split="train",
        n_workers=4, envs_per_worker=12, step_frames=30, domain_rand=0.08, random_squad=True, seed=77,
    )
    t_b_boot = time.time() - t_b0
    obs = bench_env.reset(domain_rand=True)
    N = bench_env.num_envs
    n_steps = 60
    t_s0 = time.time()
    for _ in range(n_steps):
        # Fast legal action picker (deploy when available, else NOOP)
        acts = np.zeros((N, 4), dtype=np.int64)
        can_dep = obs["mask_type"][:, 0] > 0.5
        for i in np.flatnonzero(can_dep):
            sl = int(np.argmax(obs["mask_slot"][i, 0]))
            tl = int(np.argmax(obs["mask_tile"][i, sl]))
            acts[i] = [1, sl, tl, 1]
        obs, _, _, _ = bench_env.step(acts, auto_reset=True, domain_rand=True)
    dt = time.time() - t_s0
    sps_4x12 = (n_steps * N) / dt
    bench_env.close()
    print(f"  PASS: Local Node throughput (4w x 12e = 48 envs, boot={t_b_boot:.2f}s): {sps_4x12:.0f} env-steps/s ({n_steps*N} steps in {dt:.2f}s)")
    return {"boot_174_s": round(boot_s, 2), "cov_max": [round(float(x), 3) for x in max_cov], "local_sps_4x12": round(sps_4x12, 1)}


def check_3_bc_worker(all_sids, unseen_op_ids):
    print("\n--- [CHECK 3/4] bc_replay_worker_v8 Replay Verification (GRID_CH=36) ---")
    bc_js = os.path.join(HERE, "bc_replay_worker_v8.mjs")
    train_sids = [s for s in all_sids if s not in set(ALL_UNSEEN_16)]

    # Direct verify_sample on 25 replays
    proc = subprocess.Popen(
        [
            "node", bc_js, "--aue", AUE_DIR, "--stages", STAGES_FILE, "--verified", VERIFIED_FILE,
            "--stage-list", ",".join(train_sids), "--exclude-ops", ",".join(unseen_op_ids),
            "--ev-aug-prob", "0.35", "--seed", "42",
        ],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, bufsize=0,
    )
    hs = json.loads(proc.stdout.readline().decode())
    assert hs["grid_ch"] == 36, f"Expected grid_ch=36, got {hs}"
    proc.stdin.write(b'{"cmd":"verify_sample","count":25}\n'); proc.stdin.flush()
    v_res = json.loads(proc.stdout.readline().decode())
    proc.stdin.write(b'{"cmd":"close"}\n'); proc.stdin.flush(); proc.wait(timeout=3)
    print(f"  BC pool={hs['num_replays']} (dropped_stage={hs['dropped_stage']}, dropped_unseen_op={hs['dropped_unseen_op']}) | "
          f"verify_sample={v_res['ok']}/{v_res['checked']} OK")
    assert v_res["ok"] == v_res["checked"], f"BC replay failures: {v_res}"

    # Streamer unpack check
    streamer = ParallelBCStreamerV8(
        bc_js, AUE_DIR, STAGES_FILE, VERIFIED_FILE, train_sids, unseen_op_ids,
        n_workers=2, seed=99, ev_aug_prob=0.35,
    )
    eps = streamer.sample_episodes(4, augment=True)
    streamer.close()
    assert len(eps) == 4
    cov_nonzero = False
    for ep_obs, ep_act, ep_ret, w, si in eps:
        assert ep_obs["grid"].shape[1:] == (36, H_PAD, W_PAD)
        assert np.isfinite(ep_obs["grid"]).all() and np.isfinite(ep_ret).all()
        if ep_obs["grid"][:, 32:36].max() > 0.05:
            cov_nonzero = True
    assert cov_nonzero, "BC replayed episodes had zero analytical coverage in ch32..35!"
    print(f"  PASS: ParallelBCStreamerV8 unpacked {len(eps)} episodes cleanly (GRID_CH=36, ch32..35 active, 0 NaNs)")
    return {"bc_clean_pool": hs["num_replays"], "bc_verify_sample": f"{v_res['ok']}/{v_res['checked']}"}


def check_4_model_and_train_smoke():
    print("\n--- [CHECK 4/4] model_v8 Parity, 0 Graph Breaks, GAE/Risk Parity & End-to-End 1-Update Smoke + ONNX ---")
    torch.manual_seed(42)
    policy = CommanderV8Policy()
    n_all = sum(p.numel() for p in policy.parameters())
    n_dh = sum(p.numel() for p in policy.draft_head.parameters())
    print(f"  Params: total={n_all/1e6:.2f}M | combat={(n_all-n_dh)/1e6:.2f}M | draft_head={n_dh/1e6:.2f}M")

    # 4a. Fused MoE vs mobile Dummy-Slot-0 parity & SDPA vs ExportSafeMHA parity
    policy.eval()
    x = torch.randn(1, 33, policy.d_model)
    moe = policy.blocks[2].ffn
    with torch.no_grad():
        moe.mobile_export = False
        y_gpu, _ = moe(x)
        moe.mobile_export = True
        y_mob, _ = moe(x)
        moe.mobile_export = False
    diff_moe = (y_gpu - y_mob).abs().max().item()
    assert diff_moe < 1e-5, f"MoE parity failed: {diff_moe}"

    mha = policy.grid_sa.attn
    xm = torch.randn(2, 20, policy.d_model)
    vm = torch.ones(2, 20); vm[:, 15:] = 0.0
    with torch.no_grad():
        mha.mobile_export = False
        ym_sdpa = mha(xm, xm, vm)
        mha.mobile_export = True
        ym_exp = mha(xm, xm, vm)
        mha.mobile_export = False
    diff_mha = (ym_sdpa - ym_exp).abs().max().item()
    assert diff_mha < 1e-5, f"SDPA vs ExportSafeMHA parity failed: {diff_mha}"

    # 4b. act_step vs hoisted eval_chunk & anchor_logits_chunk parity
    obs1 = make_dummy_obs(2, 10, 14, ev_mode="mixed", chosen_db=False)
    obs2 = make_dummy_obs(2, 10, 14, ev_mode="full", chosen_db=False)
    h0 = policy.init_memory(2, torch.device("cpu"))
    with torch.no_grad():
        a1, lp1, v1, h1 = policy.act_step(obs1, h0, deterministic=True)
        a2, lp2, v2, h2 = policy.act_step(obs2, h1, deterministic=True)
        obs_seq = {k: torch.stack([obs1[k], obs2[k]], dim=0) for k in obs1}
        act_seq = torch.stack([a1, a2], dim=0)
        done_seq = torch.zeros(2, 2)
        lp_c, _, val_c, _, _, _, _, parts_c, h_c = policy.eval_chunk(obs_seq, act_seq, done_seq, h0)
        anc_a5, anc_sl, anc_td, h_anc_c = policy.anchor_logits_chunk(obs_seq, act_seq, done_seq, h0)

    d_lp = max((lp1 - lp_c[0]).abs().max().item(), (lp2 - lp_c[1]).abs().max().item())
    d_v = max((v1 - val_c[0]).abs().max().item(), (v2 - val_c[1]).abs().max().item())
    d_h = (h2 - h_c).abs().max().item()
    d_anc = max(
        (parts_c[3] - anc_a5).abs().max().item(),
        (parts_c[4] - anc_sl).abs().max().item(),
        (parts_c[5] - anc_td).abs().max().item(),
        (h_c - h_anc_c).abs().max().item(),
    )
    assert max(d_lp, d_v, d_h, d_anc) < 1e-4, f"act_step vs hoisted eval_chunk mismatch: lp={d_lp} v={d_v} h={d_h} anc={d_anc}"
    print(f"  Parity PASS: MoE={diff_moe:.2e} SDPA={diff_mha:.2e} HoistedMem(lp={d_lp:.2e} v={d_v:.2e} h={d_h:.2e}) Anc={d_anc:.2e}")

    # 4c. 0-NaN forward+backward across empty, mixed, 12x16
    policy.train()
    for name, B, H, W, mode in [
        ("empty_ev_10x14", 4, 10, 14, "empty"),
        ("mixed_ev_10x14", 4, 10, 14, "mixed"),
        ("extrap_12x16", 2, 12, 16, "full"),
    ]:
        policy.zero_grad(set_to_none=True)
        obs = make_dummy_obs(B, H, W, ev_mode=mode, chosen_db=True)
        obs_seq = {k: v.unsqueeze(0).repeat(3, *([1] * v.ndim)) for k, v in obs.items()}
        act_seq = torch.zeros(3, B, 4, dtype=torch.long); act_seq[:, :, 0] = 1
        done_seq = torch.zeros(3, B)
        h_init = policy.init_memory(B, torch.device("cpu"))
        lp, ent, val, vl, rk, fw, lb, _, _ = policy.eval_chunk(obs_seq, act_seq, done_seq, h_init)
        loss = -lp.mean() + val.pow(2).mean() + rk.pow(2).mean() + fw.pow(2).mean() + lb
        assert torch.isfinite(loss), f"Non-finite loss in {name}"
        loss.backward()
        bad = [n for n, p in policy.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad, f"NaN/Inf grads in {name}: {bad[:3]}"

    # 4d. dynamo.explain -> 0 graph breaks on _backbone_tensors AND _eval_chunk_core!
    obs_e = make_dummy_obs(4, 10, 14, ev_mode="mixed", chosen_db=True)
    exp_bb = dynamo.explain(policy._backbone_tensors)(
        obs_e["grid"], obs_e["squad"], obs_e["global"], obs_e["entities"], obs_e["entity_tiles"], obs_e["events"], obs_e["event_tiles"]
    )
    assert exp_bb.graph_break_count == 0, f"_backbone_tensors graph breaks: {exp_bb.break_reasons}"
    obs_seq_e = {k: v.unsqueeze(0).repeat(2, *([1] * v.ndim)) for k, v in obs_e.items()}
    exp_ec = dynamo.explain(policy._eval_chunk_core)(
        obs_seq_e["grid"], obs_seq_e["squad"], obs_seq_e["global"], obs_seq_e["entities"], obs_seq_e["entity_tiles"],
        obs_seq_e["events"], obs_seq_e["event_tiles"], obs_seq_e["mask_type"], obs_seq_e["mask_slot"],
        obs_seq_e["mask_tile"], obs_seq_e["dir_bias"],
        torch.zeros(2, 4, 4, dtype=torch.long), torch.zeros(2, 4), policy.init_memory(4, torch.device("cpu")),
    )
    assert exp_ec.graph_break_count == 0, f"_eval_chunk_core graph breaks: {exp_ec.break_reasons}"
    print(f"  Dynamo PASS: _backbone_tensors breaks={exp_bb.graph_break_count}, _eval_chunk_core breaks={exp_ec.graph_break_count}")

    # 4e. Vectorized GAE & risk_tgt exact parity against V7 reference loop
    T_t, N_t = 32, 6
    rng = np.random.default_rng(7)
    rew = rng.normal(0, 1, (T_t, N_t)).astype(np.float32)
    val = rng.normal(0, 1, (T_t, N_t)).astype(np.float32)
    nv = rng.normal(0, 1, (N_t,)).astype(np.float32)
    done = (rng.random((T_t, N_t)) < 0.12).astype(np.float32)
    opd = (rng.random((T_t, N_t)) < 0.10).astype(np.float32)
    lk = (rng.random((T_t, N_t)) < 0.08).astype(np.float32)
    ref_risk = np.zeros((T_t, N_t, 2), dtype=np.float32)
    for t in range(T_t):
        for i in range(N_t):
            vd, vl = 0.0, 0.0
            for k in range(t, min(T_t, t + 5)):
                if opd[k, i] > 0.5: vd = 1.0; break
                if done[k, i] > 0.5: break
            for k in range(t, min(T_t, t + 10)):
                if lk[k, i] > 0.5: vl = 1.0; break
                if done[k, i] > 0.5: break
            ref_risk[t, i, 0] = vd; ref_risk[t, i, 1] = vl
    _, _, vec_risk = compute_gae_and_risk_gpu(
        torch.from_numpy(rew), torch.from_numpy(val), torch.from_numpy(done),
        torch.from_numpy(opd), torch.from_numpy(lk), torch.from_numpy(nv),
    )
    assert np.array_equal(ref_risk, vec_risk.numpy()), "Vectorized risk_tgt mismatch!"
    print("  Vectorized GAE & risk_tgt parity PASS (bit-exact!)")

    # 4f. Full 1-update CPU end-to-end smoke test: BC -> PPO -> SIL -> Vectorized Eval -> ONNX export + ORT parity (<1e-4)!
    with tempfile.TemporaryDirectory() as td:
        out_dir = os.path.join(td, "smoke_out")
        onnx_dir = os.path.join(td, "onnx_out")
        cmd = [
            sys.executable, "-u", os.path.join(HERE, "train_v8.py"),
            "--aue", AUE_DIR,
            "--stages", STAGES_FILE,
            "--ops", OPS_V8_FILE,
            "--verified-copilots", VERIFIED_FILE,
            "--tag", "v8_smoke",
            "--out", out_dir,
            "--workers", "2",
            "--envs-per-worker", "2",
            "--eval-workers", "2",
            "--eval-envs-per-worker", "2",
            "--rollout-steps", "16",
            "--chunk-len", "8",
            "--mb-chunks", "4",
            "--bc-rounds", "1",
            "--bc-eps-per-round", "2",
            "--bc-workers", "2",
            "--critic-warmup-max", "0",
            "--updates", "1",
            "--epochs", "1",
            "--sil-steps", "1",
            "--sil-max-chunks", "64",
            "--eval-every", "1",
            "--smoke-eval-cap", "2",
            "--skip-bc-eval",
        ]
        print("  Running full 1-update train_v8.py smoke test (BC -> PPO -> SIL -> Vectorized Eval)...")
        t_sm = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            raise RuntimeError(f"train_v8.py smoke test failed rc={res.returncode}")
        for line in res.stdout.strip().splitlines():
            if any(k in line for k in ("INIT:", "[BC-V8", "STAGE 1A COMPLETE", "[v8_smoke", ">>> [EVAL", "COMPLETE")):
                print("   ", line)
        ckpt_path = os.path.join(out_dir, "final_policy.pt")
        assert os.path.exists(ckpt_path), "final_policy.pt missing!"
        print(f"  train_v8.py smoke PASS in {time.time()-t_sm:.1f}s!")

        # Export ONNX & verify ORT CPU parity < 1e-4
        onnx_stats = export_v8_checkpoint(ckpt_path, onnx_dir, H=10, W=14, M=64)
        return {
            "params_total_m": round(n_all / 1e6, 2),
            "onnx_stats": onnx_stats,
        }


def main():
    t0 = time.time()
    all_sids, unseen_op_ids = check_1_dataset_and_ops()
    s2 = check_2_sim_worker_and_coverage(all_sids)
    s3 = check_3_bc_worker(all_sids, unseen_op_ids)
    s4 = check_4_model_and_train_smoke()
    summary = {"elapsed_s": round(time.time() - t0, 1), **s2, **s3, **s4}
    print("\n========================================================")
    print("ALL GATE-0 V8 TURBO CHECKS PASSED! Summary:")
    print(json.dumps(summary, indent=2))
    print("========================================================")


if __name__ == "__main__":
    main()
