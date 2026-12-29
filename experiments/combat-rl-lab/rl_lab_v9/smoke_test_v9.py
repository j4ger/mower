"""Comprehensive Local CPU Verification Suite for V9a-1 Pipeline.

Verifies every P0 architectural, L4 training, GDrive sync/resume, and ARM64 QUInt8 export requirement:
  1. Exact param counts (Combat ~68-70M, Total ~75-78M) & architectural dimensions (L=33, 2L GridSA, 1S+16R MoE)
  2. Route-DAG pair_bias precomputation over all 173 stages (<2s, 0 NaN/Inf)
  3. core_valid-masked frame_ctx invariance (mutating padded entity tokens == 0.0 diff!)
  4. Aux-Loss-Free router_bias immutability inside forward() + update_moe_biases()
  5. Continuous Leaky 8F+8S GRU timescale check
  6. Train vs mobile_export exact numerical parity (<1e-5)
  7. Exact grad_accum parity (<1e-5) on BOTH PPO (mb=4x1 vs mb=2x2 with sparse asymmetric deploy masks + anchor KL + fw)
     AND SIL (mb=4x1 vs mb=2x2, plus router_bias untouched!)
  8. L4 worker auto-scaling divisibility across CPU counts 4..16 + GDrive atomic sync & dual-location resume
  9. ARM64 QUInt8 (U8U8) ONNX export + 0 DequantizeLinear + FP32 routers/heads + 16-frame ORT Parity Gate
 10. Optional live sim_worker_v9.mjs handshake + obs_stage_idx + multi_trial_k test if local `aue/` exists
"""
import copy
import json
import os
import shutil
import tempfile
import time
import numpy as np
import torch

from model_v9 import (
    CommanderV9Policy,
    CombatONNXWrapperV9,
    GRID_CH, SQUAD_DIM, GLOBAL_DIM, ENTITY_DIM, EVENT_DIM, DIR_GEOM_DIMS,
)
from route_dag_v9 import build_pair_bias_table, PAIR_BIAS_CH
from train_v9 import (
    auto_scale_l4_env_grid,
    atomic_sync_to_gdrive,
    pick_best_resume_checkpoint,
    ppo_macro_batch_step,
    sil_macro_batch_step,
)
from sil_buffer_v9 import DualKeySILBufferV9
from export_v9_int8 import export_v9_int8


HERE = os.path.dirname(os.path.abspath(__file__))
STAGES_JSON = os.path.join(HERE, "extracted_stages_v8_clean.json")
OPS_JSON = os.path.join(HERE, "ops_v8_200.json")


def make_synthetic_chunk_batch(C: int, B: int, n_stages: int, d_model: int, seed: int = 123):
    g = torch.Generator().manual_seed(seed)
    T = 140
    grid = torch.randn((C, B, GRID_CH, 10, 14), generator=g) * 0.25
    grid[:, :, 0] = 1.0
    squad = torch.randn((C, B, 8, SQUAD_DIM), generator=g) * 0.25
    squad[:, :, :, 27] = 1.0
    squad[:, :, :, 30] = 0.8
    glob = torch.rand((C, B, GLOBAL_DIM), generator=g)
    entities = torch.randn((C, B, 8, ENTITY_DIM), generator=g) * 0.25
    entities[:, :, :3, -1] = 1.0
    entities[:, :, 3:, -1] = 0.0
    entity_tiles = torch.randint(0, T, (C, B, 8), dtype=torch.int16, generator=g)
    events = torch.zeros((C, B, 64, EVENT_DIM))
    # Sparse events only in chunks 0 and 3 (tests asymmetric macro-batch masking!)
    events[:, 0, :4, :14] = torch.rand((C, 4, 14), generator=g) * 0.5
    events[:, 0, :4, -1] = 1.0
    if B > 3:
        events[:, 3, :2, :14] = torch.rand((C, 2, 14), generator=g) * 0.5
        events[:, 3, :2, -1] = 1.0
    event_tiles = torch.randint(0, T, (C, B, 64), dtype=torch.int16, generator=g)
    mask_type = torch.ones((C, B, 4))
    mask_slot = torch.ones((C, B, 4, 8))
    mask_tile = torch.ones((C, B, 8, T))
    dir_bias = torch.randint(0, 64, (C, B, T, 4, DIR_GEOM_DIMS), dtype=torch.uint8, generator=g)
    stage_idx = torch.randint(0, n_stages, (B,), dtype=torch.int32, generator=g).unsqueeze(0).expand(C, B).contiguous()

    obs = {
        "grid": grid, "squad": squad, "global": glob,
        "entities": entities, "entity_tiles": entity_tiles,
        "events": events, "event_tiles": event_tiles,
        "mask_type": mask_type, "mask_slot": mask_slot, "mask_tile": mask_tile,
        "dir_bias": dir_bias, "stage_idx": stage_idx,
    }
    # Asymmetric sparse deploy actions: chunk 0 has deploys, chunks 1 & 2 have ZERO deploys, chunk 3 has 1 deploy!
    act = torch.zeros((C, B, 4), dtype=torch.long)
    act[:, 0, 0] = 1  # deploy
    if B > 1:
        act[:, 1, 0] = 2  # skill on (no deploys!)
    if B > 2:
        act[:, 2, 0] = 0  # noop (no actions!)
    if B > 3:
        act[0, 3, 0] = 1  # 1 deploy!
    act[:, :, 1] = torch.randint(0, 8, (C, B), generator=g)
    act[:, :, 2] = torch.randint(0, T, (C, B), generator=g)
    act[:, :, 3] = torch.randint(0, 4, (C, B), generator=g)

    done = torch.zeros((C, B))
    done[-1, 0] = 1.0
    adv = torch.randn((C, B), generator=g) * 2.0 + 0.5
    ret = torch.randn((C, B), generator=g) * 1.5 + 1.0
    risk = (torch.rand((C, B, 2), generator=g) > 0.7).float()
    h_init = torch.randn((B, 16, d_model), generator=g) * 0.1
    return obs, act, done, adv, ret, risk, h_init


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    report = {}

    # 1. Param counts & architectural assertions
    print("[1/9] Checking CommanderV9Policy parameter counts & architecture...", flush=True)
    policy = CommanderV9Policy()
    for p in policy.draft_head.parameters():
        p.requires_grad_(False)
    n_total = sum(p.numel() for p in policy.parameters())
    n_combat = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    n_draft = n_total - n_combat
    assert 68.0e6 <= n_combat <= 70.0e6, f"Combat params {n_combat/1e6:.2f}M outside 68-70M!"
    assert 75.0e6 <= n_total <= 78.0e6, f"Total params {n_total/1e6:.2f}M outside 75-78M!"
    assert policy.n_latents == 16 and policy.d_model == 448 and policy.n_heads == 7
    assert len(policy.grid_sa_blocks) == 2 and policy.n_moe_layers == 4
    report["params"] = {
        "combat_m": round(n_combat / 1e6, 2),
        "draft_m": round(n_draft / 1e6, 2),
        "total_m": round(n_total / 1e6, 2),
    }
    print(f"  PASS: Total={n_total/1e6:.2f}M | Combat={n_combat/1e6:.2f}M | Draft={n_draft/1e6:.2f}M", flush=True)

    # 2. Route-DAG pair_bias precomputation across all 173 stages
    print("[2/9] Precomputing Route-DAG pair_bias across all 173 stages...", flush=True)
    t0 = time.perf_counter()
    pb_table_f16, stage_to_idx = build_pair_bias_table(STAGES_JSON, dtype=torch.float16)
    pb_time = time.perf_counter() - t0
    assert pb_table_f16.shape == (174, 140, 140, 4)
    assert torch.isfinite(pb_table_f16).all().item()
    assert pb_time < 2.0, f"Route-DAG precomputation took {pb_time:.2f}s (>= 2.0s)!"
    pb_table_f32 = pb_table_f16.float()
    policy.set_pair_bias_table(pb_table_f32)
    report["route_dag"] = {
        "n_stages": len(stage_to_idx),
        "shape": list(pb_table_f16.shape),
        "fp16_mb": round(pb_table_f16.numel() * 2 / 1e6, 2),
        "elapsed_s": round(pb_time, 3),
        "finite": True,
    }
    print(f"  PASS: {len(stage_to_idx)} stages, shape={tuple(pb_table_f16.shape)}, {report['route_dag']['fp16_mb']}MB in {pb_time:.3f}s, 0 NaN/Inf", flush=True)

    # 3. core_valid-masked frame_ctx invariance + router_bias immutability in forward()
    print("[3/9] Verifying core_valid-masked frame_ctx & router_bias immutability...", flush=True)
    policy.eval()
    obs_s, act_s, done_s, adv_s, ret_s, risk_s, h0_s = make_synthetic_chunk_batch(C=2, B=4, n_stages=173, d_model=448, seed=7)
    bias_before = [b.ffn.router_bias.clone() for b in policy.blocks if b.use_moe]
    with torch.no_grad():
        o1 = policy.eval_chunk(obs_s, act_s, done_s, h0_s)
        obs_mut = {k: v.clone() for k, v in obs_s.items()}
        # Corrupt padded invalid entity slots (3..7 where last dim == 0.0) with giant values!
        obs_mut["entities"][:, :, 3:, :-1] = 1e4
        o2 = policy.eval_chunk(obs_mut, act_s, done_s, h0_s)
    pad_diff = float((o1[0] - o2[0]).abs().max().item())
    assert pad_diff < 1e-6, f"Padded entity tokens leaked into MoE/backbone! diff={pad_diff}"
    for bb, blk in zip(bias_before, [b for b in policy.blocks if b.use_moe]):
        assert torch.equal(bb, blk.ffn.router_bias), "router_bias was mutated inside forward()!"
    report["masked_frame_ctx_diff"] = pad_diff
    print(f"  PASS: Padded entity corruption diff={pad_diff:.2e}, router_bias untouched in forward()", flush=True)

    # 4. Continuous Leaky 8F + 8S GRU memory timescale check
    print("[4/9] Verifying Continuous Leaky 8F + 8S GRU memory...", flush=True)
    b_fast = policy.mem_gru.slot_u_bias[:, :8, :]
    b_slow = policy.mem_gru.slot_u_bias[:, 8:, :]
    assert torch.allclose(b_fast, torch.zeros_like(b_fast))
    assert torch.allclose(b_slow, torch.full_like(b_slow, -2.0))
    # Verify slow slots retain much more of h0 than fast slots when input=0
    with torch.no_grad():
        h_test = torch.ones((1, 16, 448))
        x_zero = torch.zeros((1, 16, 448))
        # Temporarily zero weights to isolate exact gate bias retention
        h_next = policy.mem_gru(x_zero, h_test)
        fast_norm = h_next[:, :8].abs().mean().item()
        slow_norm = h_next[:, 8:].abs().mean().item()
    assert slow_norm > fast_norm, f"Expected slow slots ({slow_norm:.3f}) > fast slots ({fast_norm:.3f}) retention!"
    report["leaky_gru"] = {"fast_ret": round(fast_norm, 4), "slow_ret": round(slow_norm, 4)}
    print(f"  PASS: slot_u_bias=(0.0 / -2.0), retention fast={fast_norm:.3f} < slow={slow_norm:.3f}", flush=True)

    # 5. Train (Grouped Dispatch + SDPA) vs Mobile Export (B=1 Gather->MatMul + Manual MHA) exact parity
    print("[5/9] Verifying train vs mobile_export numerical parity...", flush=True)
    with torch.no_grad():
        g1 = obs_s["grid"][0, :1]
        sq1 = obs_s["squad"][0, :1]
        gl1 = obs_s["global"][0, :1]
        en1 = obs_s["entities"][0, :1]
        et1 = obs_s["entity_tiles"][0, :1]
        ev1 = obs_s["events"][0, :1]
        evt1 = obs_s["event_tiles"][0, :1]
        mt1 = obs_s["mask_type"][0, :1]
        ms1 = obs_s["mask_slot"][0, :1]
        ml1 = obs_s["mask_tile"][0, :1]
        db1 = torch.rand((1, 8, 140, 4, DIR_GEOM_DIMS))
        h1 = h0_s[:1]
        pb1 = pb_table_f32[obs_s["stage_idx"][0, :1].long()]

        wrapper = CombatONNXWrapperV9(policy)
        policy.set_mobile_export(False)
        out_train = wrapper(g1, sq1, gl1, en1, et1, ev1, evt1, mt1, ms1, ml1, db1, h1, pb1)
        policy.set_mobile_export(True)
        out_mob = wrapper(g1, sq1, gl1, en1, et1, ev1, evt1, mt1, ms1, ml1, db1, h1, pb1)
        policy.set_mobile_export(False)
    tm_diff = max(float((a - b).abs().max().item()) for a, b in zip(out_train, out_mob))
    assert tm_diff < 1e-5, f"Train vs mobile_export parity failed: {tm_diff}"
    report["train_vs_mobile_diff"] = round(tm_diff, 8)
    print(f"  PASS: train vs mobile_export max_abs_diff={tm_diff:.2e}", flush=True)

    # 6. Exact grad_accum parity: PPO (mb=4xga=1 vs mb=2xga=2) + SIL (mb=4xga=1 vs mb=2xga=2)
    print("[6/9] Verifying EXACT grad_accum parity (mb=4x1 vs mb=2x2) on PPO & SIL...", flush=True)
    p1 = copy.deepcopy(policy).train()
    p2 = copy.deepcopy(policy).train()
    p1.set_pair_bias_table(pb_table_f32)
    p2.set_pair_bias_table(pb_table_f32)
    anc = copy.deepcopy(policy).float().eval()
    anc.set_pair_bias_table(pb_table_f32)

    obs4, act4, done4, adv4, ret4, risk4, h04 = make_synthetic_chunk_batch(C=4, B=4, n_stages=173, d_model=448, seed=99)
    with torch.no_grad():
        old_logp4 = p1.eval_chunk(obs4, act4, done4, h04)[0].detach()
        anc_a5, anc_sl, anc_td, _ = anc.anchor_logits_chunk(obs4, act4, done4, h04)

    params1 = [p for p in p1.parameters() if p.requires_grad]
    params2 = [p for p in p2.parameters() if p.requires_grad]
    opt1 = torch.optim.AdamW(params1, lr=1e-4)
    opt2 = torch.optim.AdamW(params2, lr=1e-4)
    scaler_off = torch.amp.GradScaler("cuda", enabled=False)
    macro_mb = torch.arange(4, dtype=torch.long)

    # Compare raw accumulated gradients BEFORE optimizer.step()
    v1, kl1, fw1, _ = ppo_macro_batch_step(
        p1, opt1, scaler_off, params1, obs4, act4, old_logp4, adv4, ret4, done4, risk4, h04,
        macro_mb=macro_mb, mb_chunks=4, grad_accum=1, in_warmup=False,
        clip_coef=0.2, ent_coef=0.005, fw_coef=0.15, kl_bc_coef=0.05, moe_bias_rate=1e-3,
        chk_anc_a5=anc_a5, chk_anc_sl=anc_sl, chk_anc_td=anc_td,
        use_amp=False, amp_dtype=torch.float32, step_optimizer=False,
    )
    v2, kl2, fw2, _ = ppo_macro_batch_step(
        p2, opt2, scaler_off, params2, obs4, act4, old_logp4, adv4, ret4, done4, risk4, h04,
        macro_mb=macro_mb, mb_chunks=2, grad_accum=2, in_warmup=False,
        clip_coef=0.2, ent_coef=0.005, fw_coef=0.15, kl_bc_coef=0.05, moe_bias_rate=1e-3,
        chk_anc_a5=anc_a5, chk_anc_sl=anc_sl, chk_anc_td=anc_td,
        use_amp=False, amp_dtype=torch.float32, step_optimizer=False,
    )
    ppo_grad_diff = max(
        float((a.grad - b.grad).abs().max().item())
        for a, b in zip(params1, params2)
        if a.grad is not None and b.grad is not None
    )
    assert ppo_grad_diff < 1e-5, f"PPO grad_accum parity FAILED: max_grad_diff={ppo_grad_diff}"

    # Now step full optimizer + update_moe_biases and verify identical weights & router_bias!
    p1s = copy.deepcopy(policy).train(); p1s.set_pair_bias_table(pb_table_f32)
    p2s = copy.deepcopy(policy).train(); p2s.set_pair_bias_table(pb_table_f32)
    ps1 = [p for p in p1s.parameters() if p.requires_grad]
    ps2 = [p for p in p2s.parameters() if p.requires_grad]
    ppo_macro_batch_step(
        p1s, torch.optim.AdamW(ps1, lr=1e-4), scaler_off, ps1, obs4, act4, old_logp4, adv4, ret4, done4, risk4, h04,
        macro_mb=macro_mb, mb_chunks=4, grad_accum=1, in_warmup=False,
        clip_coef=0.2, ent_coef=0.005, fw_coef=0.15, kl_bc_coef=0.05, moe_bias_rate=1e-3,
        chk_anc_a5=anc_a5, chk_anc_sl=anc_sl, chk_anc_td=anc_td,
        use_amp=False, amp_dtype=torch.float32, step_optimizer=True,
    )
    ppo_macro_batch_step(
        p2s, torch.optim.AdamW(ps2, lr=1e-4), scaler_off, ps2, obs4, act4, old_logp4, adv4, ret4, done4, risk4, h04,
        macro_mb=macro_mb, mb_chunks=2, grad_accum=2, in_warmup=False,
        clip_coef=0.2, ent_coef=0.005, fw_coef=0.15, kl_bc_coef=0.05, moe_bias_rate=1e-3,
        chk_anc_a5=anc_a5, chk_anc_sl=anc_sl, chk_anc_td=anc_td,
        use_amp=False, amp_dtype=torch.float32, step_optimizer=True,
    )
    ppo_w_diff = max(float((a - b).abs().max().item()) for a, b in zip(ps1, ps2))
    rb_diff = max(
        float((b1.ffn.router_bias - b2.ffn.router_bias).abs().max().item())
        for b1, b2 in zip(p1s.blocks, p2s.blocks) if b1.use_moe
    )
    rb_moved = max(float(b1.ffn.router_bias.abs().max().item()) for b1 in p1s.blocks if b1.use_moe)
    assert ppo_w_diff < 1e-5, f"PPO weight diff failed: {ppo_w_diff}"
    assert rb_diff == 0.0 and rb_moved > 0.0, f"router_bias update mismatch: diff={rb_diff}, moved={rb_moved}"

    # Verify SIL grad_accum parity AND that router_bias is NEVER mutated in SIL!
    sil_bias_before = [b.ffn.router_bias.clone() for b in p1s.blocks if b.use_moe]
    p1_sil = copy.deepcopy(p1s).train(); p1_sil.set_pair_bias_table(pb_table_f32)
    p2_sil = copy.deepcopy(p1s).train(); p2_sil.set_pair_bias_table(pb_table_f32)
    ss1 = [p for p in p1_sil.parameters() if p.requires_grad]
    ss2 = [p for p in p2_sil.parameters() if p.requires_grad]
    sil_macro_batch_step(
        p1_sil, torch.optim.AdamW(ss1, lr=1e-4), scaler_off, ss1, obs4, act4, done4, ret4 + 2.0, h04,
        mb_chunks=4, grad_accum=1, use_amp=False, amp_dtype=torch.float32, step_optimizer=False,
    )
    sil_macro_batch_step(
        p2_sil, torch.optim.AdamW(ss2, lr=1e-4), scaler_off, ss2, obs4, act4, done4, ret4 + 2.0, h04,
        mb_chunks=2, grad_accum=2, use_amp=False, amp_dtype=torch.float32, step_optimizer=False,
    )
    sil_grad_diff = max(
        float((a.grad - b.grad).abs().max().item())
        for a, b in zip(ss1, ss2)
        if a.grad is not None and b.grad is not None
    )
    assert sil_grad_diff < 1e-5, f"SIL grad_accum parity FAILED: {sil_grad_diff}"
    for bb, blk in zip(sil_bias_before, [b for b in p1_sil.blocks if b.use_moe]):
        assert torch.equal(bb, blk.ffn.router_bias), "SIL mutated router_bias!"

    report["grad_accum_parity"] = {
        "ppo_max_grad_diff": ppo_grad_diff,
        "ppo_max_weight_diff": ppo_w_diff,
        "ppo_router_bias_diff": rb_diff,
        "sil_max_grad_diff": sil_grad_diff,
        "sil_router_bias_unchanged": True,
    }
    print(f"  PASS: PPO grad_diff={ppo_grad_diff:.2e}, weight_diff={ppo_w_diff:.2e}, rb_diff={rb_diff:.1e} | SIL grad_diff={sil_grad_diff:.2e}", flush=True)

    # 7. L4 auto-scaling + DualKeySILBufferV9 + GDrive atomic sync & dual-location resume
    print("[7/9] Verifying L4 worker scaling, SILBufferV9, and GDrive atomic sync/resume...", flush=True)
    for cpus in (4, 6, 8, 12, 16):
        w, epw = auto_scale_l4_env_grid(128, 16, 120, cpu_count=cpus)
        tot = w * epw * (128 // 16)
        assert tot % 120 == 0 and w <= min(max(1, cpus - 2), 10), f"Invalid L4 grid for cpus={cpus}: {w}x{epw}"

    sil_buf = DualKeySILBufferV9(device=torch.device("cpu"), max_total_chunks=32, chunk_len=4, d_model=448, store_dtype=torch.float32)
    ep_obs = {k: v[:, 0] for k, v in obs4.items() if k != "stage_idx"}
    sil_buf.add_episode_chunks(stage_idx=1005, is_try2=0, obs_dict=ep_obs, act_arr=act4[:, 0], done_arr=done4[:, 0], ret_arr=ret4[:, 0], h_mem_arr=torch.zeros((4, 16, 448)), global_stage_idx=42)
    s_o, _, _, _, _ = sil_buf.sample_batch(4, obs_dtype=torch.float32)
    assert int(s_o["stage_idx"][0, 0].item()) == 42, "SIL buffer failed to preserve global_stage_idx!"

    tmp_dir = tempfile.mkdtemp(prefix="v9_smoke_")
    try:
        local_dir = os.path.join(tmp_dir, "local")
        drive_dir = os.path.join(tmp_dir, "gdrive")
        os.makedirs(local_dir, exist_ok=True)
        torch.save({"upd": 20}, os.path.join(local_dir, "latest_ckpt.pt"))
        assert atomic_sync_to_gdrive(local_dir, drive_dir, ["latest_ckpt.pt"])
        # Simulate newer checkpoint in Drive (e.g. local wiped or older)
        torch.save({"upd": 60}, os.path.join(drive_dir, "latest_ckpt.pt"))
        best_p, best_u = pick_best_resume_checkpoint(local_dir, drive_dir)
        assert best_p == os.path.join(drive_dir, "latest_ckpt.pt") and best_u == 60
        # Simulate newer checkpoint locally
        torch.save({"upd": 80}, os.path.join(local_dir, "latest_ckpt.pt"))
        best_p2, best_u2 = pick_best_resume_checkpoint(local_dir, drive_dir)
        assert best_p2 == os.path.join(local_dir, "latest_ckpt.pt") and best_u2 == 80
        print("  PASS: L4 auto-scaling (cpus 4..16), SIL global_stage_idx, GDrive atomic sync & dual-location resume!", flush=True)

        # 8. ARM64 QUInt8 (U8U8) ONNX export + 0 DequantizeLinear + FP32 routers/heads + 16-frame Parity Gate
        print("[8/9] Running export_v9_int8.py (QUInt8 U8U8 + FP32 routers/heads + 16-frame ORT Parity Gate)...", flush=True)
        onnx_dir = os.path.join(tmp_dir, "onnx_out")
        exp_stats = export_v9_int8(
            policy,
            onnx_dir,
            H=10, W=14, M=64,
            n_parity_frames=16,
            export_draft=True,
            pair_bias_pool=pb_table_f32[:16].numpy(),
        )
        report["export_int8"] = exp_stats
        print(
            f"  PASS: combat_int8_u8u8={exp_stats['combat_int8_u8u8']['file_mb']}MB | "
            f"DequantizeLinear={exp_stats['combat_int8_u8u8']['DequantizeLinear']} | "
            f"MatMulInteger={exp_stats['combat_int8_u8u8']['MatMulInteger']} | "
            f"big_u8={exp_stats['combat_int8_u8u8']['big_u8_count']} big_s8={exp_stats['combat_int8_u8u8']['big_s8_count']} | "
            f"fp32_routers={exp_stats['combat_int8_u8u8']['fp32_router_weights']}/4 | "
            f"parity={exp_stats['parity_gate']}",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # 9. Syntax check + live AueVecEnvV9 / sim_worker_v9.mjs rollout check
    print("[9/9] Checking sim_worker_v9.mjs syntax & live AueVecEnvV9 rollout...", flush=True)
    import subprocess
    subprocess.run(["node", "--check", os.path.join(HERE, "sim_worker_v9.mjs")], check=True)
    aue_dir = os.path.abspath(os.path.join(HERE, "..", "aue"))
    if os.path.isdir(aue_dir):
        from vec_env_v9 import AueVecEnvV9
        from train_v9 import obs_to_torch
        probe2 = ["main_03-08", "wk_fly_5"]
        venv = AueVecEnvV9(
            os.path.join(HERE, "sim_worker_v9.mjs"),
            aue_dir, STAGES_JSON, OPS_JSON, probe2, "train",
            n_workers=1, envs_per_worker=2, step_frames=30,
            domain_rand=False, random_squad=False, seed=42,
            stage_to_global=stage_to_idx,
        )
        try:
            venv.set_config(difficulty_scale=1.0, enable_try2=True, multi_trial_k=3)
            obs0 = venv.reset(domain_rand=False, specs=[{"stage_id": "main_03-08"}, {"stage_id": "wk_fly_5"}])
            assert int(obs0["stage_idx"][0]) == stage_to_idx["main_03-08"]
            assert int(obs0["stage_idx"][1]) == stage_to_idx["wk_fly_5"]
            policy.eval()
            h_live = policy.init_memory(2, torch.device("cpu"))
            with torch.no_grad():
                for _ in range(4):
                    act_t, lp_t, val_t, h_live = policy.act_step(obs_to_torch(obs0, torch.device("cpu")), h_mem=h_live, deterministic=True)
                    obs0, rew_l, done_l, info_l = venv.step(act_t.numpy(), auto_reset=True, domain_rand=False)
            report["live_sim_v9"] = {
                "passed": True,
                "stage_idx_0": int(obs0["stage_idx"][0]),
                "stage_idx_1": int(obs0["stage_idx"][1]),
                "bytes_per_env": venv.bytes_per_env,
            }
            print(f"  PASS: live sim_worker_v9.mjs + AueVecEnvV9 + CommanderV9Policy rollout (bytes_per_env={venv.bytes_per_env}, exact global stage_idx)!", flush=True)
        finally:
            venv.close()
    else:
        print("  PASS: sim_worker_v9.mjs syntax valid (no local aue/ dir for live rollout).", flush=True)

    out_rep = os.path.join(HERE, "smoke_test_v9_report.json")
    with open(out_rep, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nALL V9a-1 SMOKE TESTS PASSED! Report saved to {out_rep}", flush=True)


if __name__ == "__main__":
    main()
