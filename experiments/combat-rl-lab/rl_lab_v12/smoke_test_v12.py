"""Comprehensive V12.0 Unit, RangeGrid, Symmetry, SIL Floor, 15-Input ONNX Zero-Leak/Parity,
Async APPO 2-Update End-to-End & Fair Ladder Smoke Test Suite.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from draft_skill_v12 import (
    H_PAD,
    W_PAD,
    TILES_PAD,
    N_SLOTS,
    GRID_CH,
    OP_STATIC_DIM,
    SQUAD_DIM,
    SQ_DEPLOYED_IDX,
    RANGE_CH,
    RANGE_H,
    RANGE_W,
    GLOBAL_DIM,
    N_ENTITIES,
    ENTITY_DIM,
    N_EVENTS,
    EVENT_DIM,
    DIR_GEOM_DIMS,
    STAGE_PREVIEW_DIM,
    PRIV_DIM,
    DRAFT_PERF_DIM,
    SKILL_FEAT_DIM,
    MAX_SKILLS,
    ROLE_COV_DIM,
    RangeGridEncoderV12,
    DraftSkillHeadV12,
    extract_role_cov_vec,
    load_ops_skills_tensors_v12,
    grpo_draft_loss,
)
from model_v12 import (
    CommanderV12Policy,
    FrameGatedMoEFFNV12,
    HLGaussValueHead,
    build_v12_policy,
    _probe_cuda_grouped_mm_ok,
    _chunked_bmm_dispatch,
)
from sil_buffer_v12 import DualKeySILBufferV12
from export_v12_int8 import export_v12_int8
from symmetry_v12 import (
    build_klein4_stage_meta,
    build_klein4_pair_bias_table,
    apply_klein4_obs_torch,
    apply_klein4_act_torch,
    apply_klein4_range_grid_torch,
    encode_sym_stage_idx,
)
from async_appo_v12 import compute_vtrace_gae_risk_and_slow_aux_gpu, resolve_vtrace_sub_bs
from vec_env_v12 import AueVecEnvV12
from train_v12 import (
    OP_STAT_DR_CONT_COLS,
    SQ_REDEPLOYING_IDX,
    SQ_HP_IDX,
    SQ_SKILL_ACTIVE_IDX,
    SQ_BLOCK_LOAD_IDX,
    OpStatDR,
    _v_obs_distill_loss,
    _synthesize_coarse_paired_obs,
    update_ema_policy,
    atomic_sync_to_gdrive,
    pick_best_resume_checkpoint,
    compute_gae_risk_and_slow_aux_gpu,
    compute_tile_and_op_aux_targets_gpu,
    make_hindsight_try1_obs,
    recompute_clean_h_mem,
)


def _make_dummy_obs(B: int, device: torch.device, include_priv: bool = True, seed: int = 123) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    grid = torch.randn((B, GRID_CH, H_PAD, W_PAD), generator=g) * 0.25
    grid[:, 0] = 1.0
    grid[:, 5] = (torch.rand((B, H_PAD, W_PAD), generator=g) > 0.6).float()
    squad = torch.randn((B, N_SLOTS, SQUAD_DIM), generator=g) * 0.25
    squad[:, :, SQ_DEPLOYED_IDX] = 1.0
    squad_tiles = torch.randint(0, TILES_PAD, (B, N_SLOTS), generator=g, dtype=torch.int16)
    range_grid = (torch.rand((B, N_SLOTS, RANGE_CH, RANGE_H, RANGE_W), generator=g) > 0.72).to(torch.uint8)
    # Force asymmetry across y so Klein-4 flip tests are non-trivial
    range_grid[:, :, 0, 1, 5] = 1
    range_grid[:, :, 0, 7, 5] = 0
    glob = torch.rand((B, GLOBAL_DIM), generator=g)
    glob[:, 19] = 0.0  # clean obs
    entities = torch.randn((B, N_ENTITIES, ENTITY_DIM), generator=g) * 0.25
    entities[:, :8, -1] = 1.0
    entities[:, 8:, -1] = 0.0
    entity_tiles = torch.randint(0, TILES_PAD, (B, N_ENTITIES), generator=g, dtype=torch.int16)
    events = torch.zeros((B, N_EVENTS, EVENT_DIM))
    events[:, :6, :14] = torch.rand((B, 6, 14), generator=g) * 0.4
    events[:, :6, -1] = 1.0
    event_tiles = torch.randint(0, TILES_PAD, (B, N_EVENTS), generator=g, dtype=torch.int16)
    mask_type = torch.ones((B, 4))
    mask_slot = torch.ones((B, 4, N_SLOTS))
    mask_tile = torch.ones((B, N_SLOTS, TILES_PAD))
    dir_bias = torch.randint(0, 64, (B, N_SLOTS, TILES_PAD, 4, DIR_GEOM_DIMS), generator=g, dtype=torch.uint8)
    stage_idx = torch.zeros((B,), dtype=torch.int32)
    obs = {
        "grid": grid.to(device),
        "squad": squad.to(device),
        "global": glob.to(device),
        "entities": entities.to(device),
        "entity_tiles": entity_tiles.to(device),
        "events": events.to(device),
        "event_tiles": event_tiles.to(device),
        "squad_tiles": squad_tiles.to(device),
        "range_grid": range_grid.to(device),
        "mask_type": mask_type.to(device),
        "mask_slot": mask_slot.to(device),
        "mask_tile": mask_tile.to(device),
        "dir_bias": dir_bias.to(device),
        "stage_idx": stage_idx.to(device),
    }
    if include_priv:
        obs["priv_obs"] = (torch.randn((B, PRIV_DIM), generator=g) * 0.5).to(device)
    return obs


def test_1_model_forward_backward_and_apc(device: torch.device) -> dict:
    t0 = time.perf_counter()
    print(
        "[TEST 1] V12.0 Model (Mini/Full): 12-slot, 16-ent, 60op/74sq, RangeGridEncoderV12, APC, CUDA BF16 MoE (L=45)...",
        flush=True,
    )
    assert (N_SLOTS, N_ENTITIES, GRID_CH, OP_STATIC_DIM, SQUAD_DIM, GLOBAL_DIM, ENTITY_DIM, DIR_GEOM_DIMS, SKILL_FEAT_DIM, ROLE_COV_DIM) == (
        12, 16, 38, 60, 74, 36, 18, 12, 32, 10
    )
    assert (SQ_DEPLOYED_IDX, SQ_REDEPLOYING_IDX, SQ_HP_IDX, SQ_SKILL_ACTIVE_IDX, SQ_BLOCK_LOAD_IDX) == (61, 62, 64, 66, 70)
    assert (RANGE_CH, RANGE_H, RANGE_W) == (2, 9, 11)

    # Verify RangeGridEncoderV12 arbitrary leading dims & uint8 input
    rge = RangeGridEncoderV12(d_model=224).to(device)
    rg_in = torch.randint(0, 2, (3, N_SLOTS, RANGE_CH, RANGE_H, RANGE_W), device=device, dtype=torch.uint8)
    rg_out = rge(rg_in)
    assert rg_out.shape == (3, N_SLOTS, 224) and torch.isfinite(rg_out).all()
    rg_out.pow(2).mean().backward()
    assert rge.conv1.weight.grad is not None and torch.isfinite(rge.conv1.weight.grad).all()
    rge.zero_grad(set_to_none=True)

    # Verify extract_role_cov_vec alignment on real ops_skills_v12.json
    ops_sk_path = os.path.join(HERE, "ops_skills_v12.json")
    role_cov_counts = None
    if os.path.exists(ops_sk_path):
        sk_t = load_ops_skills_tensors_v12(ops_sk_path, op_split="all", device="cpu")
        assert sk_t["base_static"].shape[-1] == 60
        assert sk_t["skill_feats"].shape[-1] == 32
        assert sk_t["range_grids"].dtype == torch.uint8 and sk_t["range_grids"].shape[-4:] == (3, 2, 9, 11)
        assert sk_t["role_cov_by_skill"].shape[-2:] == (3, 10)
        rc0 = extract_role_cov_vec(sk_t["base_static"])  # [M, 10]
        role_cov_counts = [int((rc0[:, c] > 0.5).sum().item()) for c in range(10)]
        assert all(cnt > 0 for cnt in role_cov_counts), f"Expected all 10 roles populated in ops_skills_v12.json, got {role_cov_counts}"

    # HL-Gauss-75 [-16, +20]
    hl = HLGaussValueHead(256, n_bins=75, v_min=-16.0, v_max=20.0, sigma_ratio=0.75, final_orth_gain=0.01)
    ys = torch.linspace(-20.0, 25.0, 91)
    probs = hl.target_probs(ys)
    assert (probs.sum(dim=-1) - 1.0).abs().max().item() < 1e-5
    assert (probs >= 0.0).all()

    # Zero-Sync Batched MoE parity vs B=1 mobile_export at L=45 (1 + 12 + 16 + 16)
    moe = FrameGatedMoEFFNV12(d_model=224, d_ff_shared=256, d_ff_moe=384, n_routed=8, top_k=2).to(device).eval()
    xm = torch.randn((4, 45, 224), device=device)
    cv_m = torch.ones((4, 45), device=device)
    with torch.no_grad():
        ym_batch, ec_batch = moe(xm, cv_m)
        moe.mobile_export = True
        ym_ref = torch.cat([moe(xm[i : i + 1], cv_m[i : i + 1])[0] for i in range(4)], dim=0)
        moe.mobile_export = False
    moe_parity = (ym_batch - ym_ref).abs().max().item()
    assert moe_parity < 1e-4, f"Zero-sync MoE parity mismatch: {moe_parity}"
    assert int(ec_batch.sum().item()) == 4 * 2

    # Checkpointed _chunked_bmm_dispatch exact fwd+bwd parity
    x_cb1 = torch.randn((6, 45, 224), device=device, requires_grad=True)
    x_cb2 = x_cb1.detach().clone().requires_grad_(True)
    idx_cb = torch.tensor([[0, 2], [0, 3], [2, 3], [0, 2], [5, 0], [2, 5]], device=device, dtype=torch.long)
    w_cb1 = torch.softmax(torch.randn((6, 2), device=device), dim=-1).requires_grad_(True)
    w_cb2 = w_cb1.detach().clone().requires_grad_(True)
    W1_1 = moe.W1.detach().clone().requires_grad_(True); W1_2 = moe.W1.detach().clone().requires_grad_(True)
    b1_1 = moe.b1.detach().clone().requires_grad_(True); b1_2 = moe.b1.detach().clone().requires_grad_(True)
    W2_1 = moe.W2.detach().clone().requires_grad_(True); W2_2 = moe.W2.detach().clone().requires_grad_(True)
    b2_1 = moe.b2.detach().clone().requires_grad_(True); b2_2 = moe.b2.detach().clone().requires_grad_(True)
    y_cb_ckpt = _chunked_bmm_dispatch(x_cb1, idx_cb, w_cb1, W1_1, b1_1, W2_1, b2_1, chunk_size=4, use_checkpoint=True)
    y_cb_ref = _chunked_bmm_dispatch(x_cb2, idx_cb, w_cb2, W1_2, b1_2, W2_2, b2_2, chunk_size=4, use_checkpoint=False)
    g_out_cb = torch.randn_like(y_cb_ref)
    (y_cb_ckpt * g_out_cb).sum().backward()
    (y_cb_ref * g_out_cb).sum().backward()
    assert (y_cb_ckpt - y_cb_ref).abs().max().item() < 1e-5
    for gname, g1, g2 in (
        ("x", x_cb1.grad, x_cb2.grad), ("topk_w", w_cb1.grad, w_cb2.grad),
        ("W1", W1_1.grad, W1_2.grad), ("b1", b1_1.grad, b1_2.grad),
        ("W2", W2_1.grad, W2_2.grad), ("b2", b2_1.grad, b2_2.grad),
    ):
        assert g1 is not None and g2 is not None and torch.isfinite(g1).all()
        assert (g1 - g2).abs().max().item() < 1e-4, f"Checkpointed bmm {gname}.grad mismatch"

    cuda_bf16_gmm_ok = None
    if device.type == "cuda":
        cuda_bf16_gmm_ok = _probe_cuda_grouped_mm_ok(device)
        moe_bf = FrameGatedMoEFFNV12(d_model=224, d_ff_shared=256, d_ff_moe=384, n_routed=8, top_k=2).to(device)
        with torch.no_grad():
            moe_bf.router.weight.zero_()
            moe_bf.router.bias.copy_(torch.tensor([3.0, -5.0, 2.5, -5.0, -5.0, 2.0, -5.0, -5.0], device=device))
        x_bf = torch.randn((5, 45, 224), device=device, dtype=torch.bfloat16, requires_grad=True)
        cv_bf = torch.ones((5, 45), device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_bf, ec_bf = moe_bf(x_bf, cv_bf)
        assert (ec_bf == 0).sum().item() >= 5 and torch.isfinite(y_bf).all()
        (y_bf.float() * torch.randn_like(y_bf, dtype=torch.float32)).sum().backward()
        assert x_bf.grad is not None and torch.isfinite(x_bf.grad).all()
        for pn, pr in moe_bf.named_parameters():
            if pr.grad is not None:
                assert torch.isfinite(pr.grad).all(), f"Non-finite CUDA BF16 MoE grad in {pn}"
        moe_bf.zero_grad(set_to_none=True)

    # Mini & Full instantiation + parameter audit + decoupled range_enc check
    p_mini = build_v12_policy("mini").to(device)
    p_full = build_v12_policy("full")
    assert p_mini.n_slots == 12 and p_mini.n_entities == 16 and p_mini.n_routed == 8
    assert p_full.n_slots == 12 and p_full.n_entities == 16 and p_full.n_routed == 16 and p_full.n_grid_sa == 3
    assert p_mini.range_enc is not p_mini.draft_head.range_enc
    assert p_full.draft_head.k_latents == 32 and p_full.draft_head.n_isab_layers == 2
    assert p_mini.draft_head.slot_pos_emb.num_embeddings == 12
    assert p_mini.draft_head.role_cov_proj.in_features == 10

    n_mini_total = sum(p.numel() for p in p_mini.parameters())
    n_full_total = sum(p.numel() for p in p_full.parameters())
    # Quick CPU forward on Full preset too to verify full config dimensions
    with torch.no_grad():
        obs_f = _make_dummy_obs(1, torch.device("cpu"), include_priv=True, seed=99)
        af, lpf, vf, hf = p_full.eval().act_step(obs_f)
        assert torch.isfinite(af).all() and torch.isfinite(lpf).all() and torch.isfinite(vf).all() and torch.isfinite(hf).all()
    del p_full

    # Verify act_step & predict_v_obs_lcb NEVER call aux heads
    aux_called = []
    hooks = []
    for name in ("future_wave_head", "aux_fast_head", "aux_slow_head", "tile_aux_head", "op_aux_head"):
        mod = getattr(p_mini, name)
        hooks.append(mod.register_forward_hook(lambda _m, _i, _o, nm=name: aux_called.append(nm)))

    obs_a = _make_dummy_obs(4, device, include_priv=True, seed=11)
    obs_b = dict(obs_a)
    obs_b["priv_obs"] = obs_a["priv_obs"] + 3.0

    p_mini.eval()
    with torch.no_grad():
        act, lp, v_priv_a, h_next, vm_a, vs_a = p_mini.act_step(obs_a, return_v_obs=True)
        _, _, v_priv_b, _, _, _ = p_mini.act_step(obs_b, return_v_obs=True)
        m1, s1, lcb1 = p_mini.predict_v_obs_lcb(obs_a, beta=1.5)
        obs_no_priv = {k: v for k, v in obs_a.items() if k != "priv_obs"}
        m2, _, _ = p_mini.predict_v_obs_lcb(obs_no_priv, beta=1.5)
    assert len(aux_called) == 0, f"act_step / predict_v_obs_lcb called aux heads: {aux_called}"
    for hk in hooks:
        hk.remove()
    assert (v_priv_a - v_priv_b).abs().max().item() > 1e-6
    assert (m1 - m2).abs().max().item() == 0.0
    assert s1.mean().item() > 0.05
    assert (lcb1 - (m1 - 1.5 * s1)).abs().max().item() < 1e-6

    # Full eval_chunk fwd+bwd + range_grid + squad_tiles deployed-only binding
    C, Bc = 4, 2
    base = _make_dummy_obs(C * Bc, device, include_priv=True, seed=22)
    obs_seq = {
        k: (v[:, 0].view(C, Bc, TILES_PAD, 4, DIR_GEOM_DIMS) if k == "dir_bias" else v.view(C, Bc, *v.shape[1:]))
        for k, v in base.items()
    }
    obs_seq["squad"][:, :, 11, SQ_DEPLOYED_IDX] = 0.0
    act_seq = torch.zeros((C, Bc, 4), device=device, dtype=torch.long)
    act_seq[:, :, 0] = 1
    done_seq = torch.zeros((C, Bc), device=device)
    h0 = p_mini.init_memory(Bc, device)

    obs_seq_sh = dict(obs_seq)
    obs_seq_sh["squad_tiles"] = obs_seq["squad_tiles"].clone()
    obs_seq_sh["squad_tiles"][:, :, 0] = (obs_seq_sh["squad_tiles"][:, :, 0] + 17) % TILES_PAD
    obs_seq_un = dict(obs_seq)
    obs_seq_un["squad_tiles"] = obs_seq["squad_tiles"].clone()
    obs_seq_un["squad_tiles"][:, :, 11] = (obs_seq_un["squad_tiles"][:, :, 11] + 17) % TILES_PAD
    with torch.no_grad():
        o_ref = p_mini.eval_chunk(obs_seq, act_seq, done_seq, h0)
        o_sh = p_mini.eval_chunk(obs_seq_sh, act_seq, done_seq, h0)
        o_un = p_mini.eval_chunk(obs_seq_un, act_seq, done_seq, h0)
    assert (o_ref["op_aux_logits"] - o_sh["op_aux_logits"]).abs().max().item() > 1e-4
    assert (o_ref["op_aux_logits"] - o_un["op_aux_logits"]).abs().max().item() == 0.0

    p_mini.train()
    out = p_mini.eval_chunk(obs_seq, act_seq, done_seq, h0, return_h_pre=True)
    loss = (
        -out["logp"].mean()
        + p_mini.value_head.loss(out["v_priv_logits"].reshape(-1, 75), torch.zeros(C * Bc, device=device))
        + (out["v_obs_1"].pow(2).mean() + out["v_obs_2"].pow(2).mean())
        + out["risk_logits"].pow(2).mean()
        + out["fw_logits"].pow(2).mean()
        + out["aux_fast_logits"].pow(2).mean()
        + out["aux_slow_logits"].pow(2).mean()
        + out["tile_aux_logits"].pow(2).mean()
        + out["op_aux_logits"].pow(2).mean()
    )
    loss.backward()
    assert p_mini.range_enc.conv1.weight.grad is not None and torch.isfinite(p_mini.range_enc.conv1.weight.grad).all()
    for pn, pr in p_mini.named_parameters():
        if pr.grad is not None:
            assert torch.isfinite(pr.grad).all(), f"Non-finite gradient in {pn}!"

    dt = round(time.perf_counter() - t0, 2)
    print(
        f"  PASS ({dt}s): mini={n_mini_total/1e6:.2f}M, full={n_full_total/1e6:.2f}M | "
        f"moe_parity={moe_parity:.2e}, cuda_bf16_gmm_ok={cuda_bf16_gmm_ok}, role_cov_counts={role_cov_counts}!",
        flush=True,
    )
    return {
        "elapsed_s": dt,
        "mini_M": round(n_mini_total / 1e6, 2),
        "full_M": round(n_full_total / 1e6, 2),
        "moe_parity": round(moe_parity, 7),
        "cuda_bf16_gmm_ok": cuda_bf16_gmm_ok,
        "prior_std": round(float(s1.mean().item()), 4),
        "role_cov_counts": role_cov_counts,
    }


def test_2_aux_dr_sil_klein4_vtrace(device: torch.device) -> dict:
    t0 = time.perf_counter()
    print(
        "[TEST 2] V12.0 Klein-4 (12 slots/16 ent/range_grid), V-trace(rho=1.4), OpStatDR(60D), SIL(range_grid + min_bc_chunks floor)...",
        flush=True,
    )
    T, N = 24, 2
    rew = torch.zeros((T, N), device=device)
    val = torch.zeros((T, N), device=device)
    done = torch.zeros((T, N), device=device)
    done[20, 0] = 1.0
    op_died = torch.zeros((T, N), device=device); op_died[6, 0] = 1.0
    leaked = torch.zeros((T, N), device=device); leaked[12, 1] = 1.0
    ep_win = torch.zeros((T, N), device=device); ep_win[20, 0] = 1.0
    ep_leaked = torch.zeros((T, N), device=device)
    ep_kr = torch.zeros((T, N), device=device); ep_kr[20, 0] = 1.0

    _, _, risk_tgt, risk_mask, slow_tgt, slow_mask = compute_gae_risk_and_slow_aux_gpu(
        rew, val, done, op_died, leaked, ep_win, ep_leaked, ep_kr, torch.zeros(N, device=device)
    )
    assert risk_mask[:14, 1].min().item() == 1.0 and risk_mask[14:, 1].max().item() == 0.0
    assert slow_mask[:21, 0].min().item() == 1.0 and slow_mask[:, 1].max().item() == 0.0

    # V-trace rho_bar=1.4 default check
    lp_cur = torch.full((T, N), -1.0, device=device)
    lp_beh = torch.full((T, N), -1.2, device=device)  # ratio = exp(0.2) ~= 1.221 < 1.4 -> 0% clipped!
    _, _, _, _, _, _, vt_st = compute_vtrace_gae_risk_and_slow_aux_gpu(
        rew, val, done, op_died, leaked, ep_win, ep_leaked, ep_kr,
        torch.zeros(N, device=device), logp_cur=lp_cur, buf_logp_beh=lp_beh,
    )
    assert vt_st["clip_rho_frac"] == 0.0, f"Expected 0% clip at ratio=1.22 with default rho_bar=1.4, got {vt_st}"

    grid_seq = torch.zeros((T, N, GRID_CH, H_PAD, W_PAD), device=device)
    grid_seq[:, :, 0] = 1.0
    grid_seq[:, :, 5, 2, 3] = 1.0
    grid_seq[10, 0, 15, 2, 3] = 0.5
    grid_seq[10, 0, 30, 2, 3] = 0.8

    squad_seq = torch.zeros((T, N, N_SLOTS, SQUAD_DIM), device=device)
    squad_seq[:, :, 0, SQ_DEPLOYED_IDX] = 1.0
    squad_seq[:, :, 11, SQ_DEPLOYED_IDX] = 1.0
    squad_seq[8:, 0, 0, SQ_DEPLOYED_IDX] = 0.0; squad_seq[8:, 0, 0, SQ_REDEPLOYING_IDX] = 1.0
    squad_seq[8:, 0, 11, SQ_DEPLOYED_IDX] = 0.0; squad_seq[8:, 0, 11, SQ_REDEPLOYING_IDX] = 1.0
    squad_seq[5, 0, 0, SQ_SKILL_ACTIVE_IDX] = 1.0
    squad_seq[6, 0, 0, SQ_BLOCK_LOAD_IDX] = 0.5

    act_seq = torch.zeros((T, N, 4), device=device, dtype=torch.long)
    act_seq[7, 0, 0] = 4; act_seq[7, 0, 1] = 11
    vc_seq = torch.zeros((T, N), device=device); vc_seq[:, 1] = 1.0
    tile_tgt, tile_mask, op_tgt, op_mask = compute_tile_and_op_aux_targets_gpu(
        grid_seq, squad_seq, act_seq, done, risk_mask, horizon=10, vision_coarse_seq=vc_seq
    )
    t_idx = 2 * W_PAD + 3
    assert tile_tgt[0:10, 0, t_idx, 0].min().item() == 1.0 and op_tgt[0:8, 0, 0, 0].min().item() == 1.0
    assert op_tgt[:, 0, 11, 0].max().item() == 0.0 and op_mask[:, 1, :, 1].max().item() == 0.0

    # Binary-safe OpStatDR on 60D static cols (never touches binary flags 43..53, 55..58 or dynamic 60..73!)
    dr = OpStatDR(N, device=device, jitter=0.12, drop_prob=0.50, enabled=True)
    sq_in = torch.ones((N, N_SLOTS, SQUAD_DIM), device=device)
    sq_a = dr.apply(sq_in)
    sq_b = dr.apply(sq_in)
    assert torch.equal(sq_a, sq_b)
    untouched_cols = sorted(set(range(OP_STATIC_DIM)) - set(OP_STAT_DR_CONT_COLS))
    for bin_c in (43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 55, 56, 57, 58):
        assert bin_c in untouched_cols, f"Binary col {bin_c} must NOT be in OP_STAT_DR_CONT_COLS!"
    assert torch.equal(sq_a[:, :, untouched_cols], sq_in[:, :, untouched_cols])
    assert torch.equal(sq_a[:, :, OP_STATIC_DIM:], sq_in[:, :, OP_STATIC_DIM:])

    # SmoothL1 stage-hashed v_obs + FP32 EMA
    v1 = torch.zeros(4, device=device, requires_grad=True)
    v2 = torch.zeros(4, device=device, requires_grad=True)
    vt = torch.full((4,), 10.0, device=device)
    si_k4 = torch.tensor([encode_sym_stage_idx(3, s) for s in range(4)], device=device)
    _v_obs_distill_loss(v1, v2, vt, stage_idx=si_k4, klein4_div=4).backward()
    assert (v1.grad.abs().sum().item() == 0.0) ^ (v2.grad.abs().sum().item() == 0.0)

    p_a = build_v12_policy("mini").to(device)
    p_ema = copy.deepcopy(p_a).float()
    with torch.no_grad():
        for pr in p_a.parameters():
            pr.add_(1.0)
    update_ema_policy(p_ema, p_a, tau=0.96)
    assert (next(p_ema.parameters()) - (next(p_a.parameters()) - 0.96)).abs().max().item() < 1e-4

    # DualKeySILBufferV12 with per-chunk range_grid0 storage + min_bc_chunks floor protection
    min_bc = 6
    sil = DualKeySILBufferV12(
        device=device, max_total_chunks=24, chunk_len=8, n_latents=16, d_model=224,
        store_dtype=torch.float32, min_bc_chunks=min_bc,
    )
    assert "range_grid0" in sil.bufs and "range_grid" not in sil.bufs, (
        "DualKeySILBufferV12 must store range_grid once per chunk in range_grid0!"
    )
    assert sil.bufs["range_grid0"].shape == (24, N_SLOTS, RANGE_CH, RANGE_H, RANGE_W)
    ep_L = 16
    ep_obs = _make_dummy_obs(ep_L, device, include_priv=True, seed=33)
    ep_obs.pop("stage_idx")
    ep_obs["dir_bias"] = ep_obs["dir_bias"][:, 0]
    ep_act = torch.zeros((ep_L, 4), device=device, dtype=torch.long)
    ep_done = torch.zeros((ep_L,), device=device); ep_done[-1] = 1.0
    ep_ret = torch.ones((ep_L,), device=device) * 10.0
    ep_h = torch.zeros((ep_L, 16, 224), device=device)

    for si in range(6):
        sil.add_episode_chunks(1000 + si, 0, ep_obs, ep_act, ep_done, ep_ret, ep_h, global_stage_idx=si, is_bc=True, sample_weight=1.0)
    assert sil.bc_chunk_count() == 12

    ep_obs["dir_bias"][..., 9] = 42
    hs_obs = make_hindsight_try1_obs(ep_obs)
    assert int(hs_obs["dir_bias"][..., 9].max().item()) == 0 and int(ep_obs["dir_bias"][..., 9].min().item()) == 42
    assert torch.equal(hs_obs["range_grid"], ep_obs["range_grid"])
    hs_h = recompute_clean_h_mem(p_a, hs_obs, 0, device, torch.float32)
    assert hs_h.shape == (ep_L, 16, 224) and torch.isfinite(hs_h).all()

    # Overfill buffer with RL chunks and verify min_bc_chunks floor holds across BOTH _alloc_slot AND evict_bc_excess!
    for si in range(1, 20):
        sil.add_episode_chunks(si, 0, hs_obs, ep_act, ep_done, ep_ret, hs_h, global_stage_idx=si, is_bc=False, sample_weight=1.0)
    assert sil.bc_chunk_count() >= min_bc, f"Full-buffer RL eviction violated min_bc_chunks={min_bc}: {sil.bc_chunk_count()}"
    sil.evict_bc_excess(max_bc_frac=0.05, min_bc_chunks=min_bc)
    st = sil.stats()
    assert st["bc_chunks"] >= min_bc, f"evict_bc_excess violated min_bc_chunks={min_bc}: {st}"

    s_obs, _, _, _, _, _ = sil.sample_batch(4, device, min_bc_draw_prob=0.10)
    assert s_obs["grid"].shape == (8, 4, GRID_CH, H_PAD, W_PAD)
    assert s_obs["range_grid"].shape == (8, 4, N_SLOTS, RANGE_CH, RANGE_H, RANGE_W)
    assert s_obs["range_grid"].dtype == torch.uint8
    for t_chk in range(1, 8):
        assert torch.equal(s_obs["range_grid"][t_chk], s_obs["range_grid"][0]), (
            "Per-chunk range_grid0 expansion must be identical across all C timesteps!"
        )
    assert s_obs["dir_bias"].shape == (8, 4, TILES_PAD, 4, DIR_GEOM_DIMS)

    # Full Vision-Coarse paired obs masking parity check
    clean_o = _make_dummy_obs(3, device, include_priv=False, seed=77)
    clean_o["grid"][:, 13] = 1.0
    clean_o["grid"][:, 22] = 1.0
    clean_o["squad"][:, :, 66] = 1.0
    clean_o["squad"][:, :, 67] = 0.8
    clean_o["squad"][:, :, 69] = 1.0
    clean_o["global"][:, 2] = 0.33
    clean_o["global"][:, 3:5] = 0.5
    clean_o["entities"][:, :, [4, 5, 10, 11, 12]] = 1.0
    coarse_o = _synthesize_coarse_paired_obs(clean_o)
    assert float(coarse_o["global"][:, 19].min().item()) == 1.0
    assert float(coarse_o["global"][:, 2].min().item()) == 1.0
    assert float(coarse_o["global"][:, 3:5].abs().max().item()) == 0.0
    assert float(coarse_o["squad"][:, :, [66, 67, 69]].abs().max().item()) == 0.0
    assert float(coarse_o["grid"][:, 13].abs().max().item()) == 0.0
    assert float(coarse_o["grid"][:, 22].abs().max().item()) == 0.0
    assert float(coarse_o["entities"][:, :, [4, 5, 10, 11, 12]].abs().max().item()) == 0.0

    # VRAM-safe resolve_vtrace_sub_bs check on <32 GB GPUs
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
        if vram_gb < 32.0:
            assert resolve_vtrace_sub_bs(96, 8, device) == 8
            assert resolve_vtrace_sub_bs(96, 16, device) == 16

    # Klein-4 symmetry on 12 slots, 16 entities, and asymmetric range_grid
    dummy_st = {
        "s0": {
            "height": 8, "width": 12,
            "tiles": [[{"key": "tile_road", "buildable": "MELEE", "passable": "ALL"} for _ in range(12)] for _ in range(8)],
            "routes": [{"motion": "WALK", "start": {"row": 0, "col": 0}, "end": {"row": 7, "col": 11}, "checkpoints": []}],
        }
    }
    shw, tp, dp = build_klein4_stage_meta(dummy_st, ["s0"])
    pb4 = build_klein4_pair_bias_table(dummy_st, ["s0"], dtype=torch.float32)
    assert pb4.shape == (5, TILES_PAD, TILES_PAD, 4)
    ko = _make_dummy_obs(2, device, include_priv=False, seed=55)
    ko["stage_idx"] = torch.tensor([1, 1], device=device, dtype=torch.int32)
    ka = torch.tensor([[1, 0, 2 * W_PAD + 3, 1], [1, 11, 5 * W_PAD + 7, 0]], device=device, dtype=torch.long)
    for sym_i in range(4):
        ko1 = apply_klein4_obs_torch(ko, sym_i, shw, tp, dp)
        ko2 = apply_klein4_obs_torch(ko1, sym_i, shw, tp, dp, stage_idx_is_sym=True)
        assert torch.equal(ko2["grid"], ko["grid"]) and torch.equal(ko2["dir_bias"], ko["dir_bias"])
        assert torch.equal(ko2["range_grid"], ko["range_grid"])
        if sym_i in (1, 2):
            assert torch.equal(ko1["range_grid"], torch.flip(ko["range_grid"], dims=(-2,)))
            assert not torch.equal(ko1["range_grid"], ko["range_grid"])
        else:
            assert torch.equal(ko1["range_grid"], ko["range_grid"])
        ka1 = apply_klein4_act_torch(ka, sym_i, tp, dp, stage_idx=ko["stage_idx"])
        ka2 = apply_klein4_act_torch(ka1, sym_i, tp, dp, stage_idx=ko["stage_idx"])
        assert torch.equal(ka2, ka)

    # Verify apply_klein4_range_grid_torch on 6D cand_range_grid [B, M, 3, 2, 9, 11] with batch_shape=(B,)
    crg = torch.randint(0, 2, (2, 16, 3, 2, 9, 11), device=device, dtype=torch.uint8)
    crg[:, :, :, 0, 1, 5] = 1; crg[:, :, :, 0, 7, 5] = 0
    sym_b = torch.tensor([0, 1], device=device, dtype=torch.long)
    crg_f = apply_klein4_range_grid_torch(crg, sym_b, batch_shape=(2,))
    assert torch.equal(crg_f[0], crg[0]) and torch.equal(crg_f[1], torch.flip(crg[1], dims=(-2,)))

    if not os.path.ismount("/content/drive"):
        with tempfile.TemporaryDirectory() as td:
            assert atomic_sync_to_gdrive(td, "/content/drive/MyDrive/mower_test", ["x.pt"]) is False
            assert pick_best_resume_checkpoint(td, "/content/drive/MyDrive/mower_test") == (None, -1)

    dt = round(time.perf_counter() - t0, 2)
    print(f"  PASS ({dt}s): Klein-4(12sl/16ent/range_grid), V-trace(rho=1.4), OpStatDR(60D), SIL(min_bc={st['bc_chunks']}>={min_bc})!", flush=True)
    return {"elapsed_s": dt, "sil_stats": st, "vtrace_clip_frac": vt_st["clip_rho_frac"]}


def test_3_draft_skill_v12_dynamic_m_and_grpo(device: torch.device) -> dict:
    t0 = time.perf_counter()
    print("[TEST 3] DraftSkillHeadV12 (12 slots, slot_pos_emb, 10D role_cov, cand_range_grid, M=64/216/512, GRPO kl_bc=0.18)...", flush=True)
    last_metrics = {}
    for k_lat, n_isab in ((16, 1), (32, 2)):
        dh = DraftSkillHeadV12(d_model=224, n_heads=4, k_latents=k_lat, n_isab_layers=n_isab).to(device)
        dh_ref = copy.deepcopy(dh).eval()
        for p_r in dh_ref.parameters():
            p_r.requires_grad_(False)

        for M in (64, 216, 512):
            B = 4
            h_grid0 = torch.randn((B, TILES_PAD, 224), device=device) * 0.2
            gv = torch.ones((B, TILES_PAD), device=device)
            prev = torch.rand((B, STAGE_PREVIEW_DIM), device=device)
            cf_60 = torch.randn((B, M, OP_STATIC_DIM), device=device) * 0.2
            dp_4 = torch.rand((B, M, DRAFT_PERF_DIM), device=device) * 0.5
            cv = torch.ones((B, M), device=device)
            sf = torch.randn((B, M, MAX_SKILLS, SKILL_FEAT_DIM), device=device) * 0.2
            sm = torch.zeros((B, M, MAX_SKILLS), device=device)
            sm[:, :, 0] = 1.0
            sm[:, ::2, 1] = 1.0
            sm[:, ::4, 2] = 1.0
            crg = torch.randint(0, 2, (B, M, MAX_SKILLS, RANGE_CH, RANGE_H, RANGE_W), device=device, dtype=torch.uint8)
            rc_10 = extract_role_cov_vec(cf_60)  # [B, M, 10]
            h_ev = torch.randn((B, N_EVENTS, 224), device=device) * 0.2
            sev = torch.ones((B, N_EVENTS), device=device)
            has_ev = torch.ones((B,), device=device)

            hc, hs, ctx = dh.encode_context_with_skills(
                h_grid0, gv, prev, cf_60, cv, sf, sm,
                cand_range_grid=crg,
                h_ev=h_ev, safe_ev_valid=sev, has_ev=has_ev, draft_perf=dp_4,
            )
            assert hc.shape == (B, M, 224) and hs.shape == (B, M, MAX_SKILLS, 224)
            out = dh.draft_squad(
                hc, hs, ctx, cv, sm, n_slots=N_SLOTS, deterministic=False, cand_role_cov=rc_10
            )
            op_idx, sk_idx = out["op_idx"], out["skill_idx"]
            assert op_idx.shape == (B, 12) and sk_idx.shape == (B, 12)
            assert out["final_role_cov"].shape == (B, 10)
            for b in range(B):
                assert len(set(op_idx[b].tolist())) == N_SLOTS
                for t in range(N_SLOTS):
                    assert sm[b, op_idx[b, t], sk_idx[b, t]].item() > 0.5

            if M == 64:
                lp_op, lp_sk, ent_op, ent_sk, op_l, sk_l = dh.eval_draft_logp_entropy(
                    hc, hs, ctx, cv, sm, op_idx, sk_idx, return_logits=True, cand_role_cov=rc_10
                )
                with torch.no_grad():
                    hc_r, hs_r, ctx_r = dh_ref.encode_context_with_skills(
                        h_grid0, gv, prev, cf_60, cv, sf, sm,
                        cand_range_grid=crg,
                        h_ev=h_ev, safe_ev_valid=sev, has_ev=has_ev, draft_perf=dp_4,
                    )
                    _, _, _, _, ref_op_l, ref_sk_l = dh_ref.eval_draft_logp_entropy(
                        hc_r, hs_r, ctx_r, cv, sm, op_idx, sk_idx, return_logits=True, cand_role_cov=rc_10
                    )
                rew = torch.tensor([12.0, 4.0, -2.0, 15.0], device=device)
                loss, last_metrics = grpo_draft_loss(
                    lp_op, lp_sk, ent_op, ent_sk, lp_op.detach(), lp_sk.detach(), rew,
                    group_size=4, op_ent_coef=0.015, sk_ent_coef=0.02, kl_draft_bc=0.18,
                    op_logits=op_l, sk_logits=sk_l, ref_op_logits=ref_op_l, ref_sk_logits=ref_sk_l,
                )
                assert last_metrics["kl_bc"] < 1e-5
                loss.backward()
                assert torch.isfinite(loss)
                assert dh.slot_pos_emb.weight.grad is not None and torch.isfinite(dh.slot_pos_emb.weight.grad).all()
                assert dh.role_cov_proj.weight.grad is not None and torch.isfinite(dh.role_cov_proj.weight.grad).all()
                assert dh.range_enc.conv1.weight.grad is not None and torch.isfinite(dh.range_enc.conv1.weight.grad).all()
                dh.zero_grad(set_to_none=True)

    # Regression test: DraftSkillHeadV12.draft_squad with B == M == 24 and unbatched cand_role_cov [24, 3, 10]!
    dh_eq = DraftSkillHeadV12(d_model=224, n_heads=4, k_latents=16, n_isab_layers=1).to(device).eval()
    B_eq = M_eq = 24
    hc_eq = torch.randn((B_eq, M_eq, 224), device=device) * 0.2
    hs_eq = torch.randn((B_eq, M_eq, MAX_SKILLS, 224), device=device) * 0.2
    ctx_eq = torch.randn((B_eq, 21, 224), device=device) * 0.2
    cv_eq = torch.ones((B_eq, M_eq), device=device)
    sm_eq = torch.ones((B_eq, M_eq, MAX_SKILLS), device=device)
    rc_unbatched = torch.rand((M_eq, MAX_SKILLS, ROLE_COV_DIM), device=device)
    rc_batched = rc_unbatched.unsqueeze(0).expand(B_eq, -1, -1, -1)
    with torch.no_grad():
        out_unb = dh_eq.draft_squad(hc_eq, hs_eq, ctx_eq, cv_eq, sm_eq, n_slots=N_SLOTS, deterministic=True, cand_role_cov=rc_unbatched)
        out_bat = dh_eq.draft_squad(hc_eq, hs_eq, ctx_eq, cv_eq, sm_eq, n_slots=N_SLOTS, deterministic=True, cand_role_cov=rc_batched)
    assert out_unb["op_idx"].shape == (B_eq, N_SLOTS) and out_unb["final_role_cov"].shape == (B_eq, ROLE_COV_DIM)
    assert torch.equal(out_unb["op_idx"], out_bat["op_idx"])
    assert torch.equal(out_unb["skill_idx"], out_bat["skill_idx"])
    assert (out_unb["final_role_cov"] - out_bat["final_role_cov"]).abs().max().item() < 1e-5

    dt = round(time.perf_counter() - t0, 2)
    print(f"  PASS ({dt}s): DraftSkillHeadV12 (12 slots, slot_emb, 10D role_cov, range_enc, B==M==24 unbatched rc, M=64/216/512, GRPO)!", flush=True)
    return {"elapsed_s": dt, "tested_ms": [24, 64, 216, 512], "grpo_metrics": last_metrics}


def test_4_export_v12_zero_leak_and_ort_parity() -> dict:
    t0 = time.perf_counter()
    print(
        "[TEST 4] export_v12_int8.py: 15-input combat INT8 U8U8 (default & --export-v-obs) + 12/12 dir_bias Gather + td_top1>=0.95 + dynamic-M draft...",
        flush=True,
    )
    torch.manual_seed(42)
    policy = build_v12_policy("mini").cpu().eval()
    with tempfile.TemporaryDirectory() as td:
        d_no_vobs = os.path.join(td, "no_vobs")
        d_with_vobs = os.path.join(td, "with_vobs")
        st0 = export_v12_int8(policy, d_no_vobs, H=10, W=14, M=64, n_parity_frames=16, export_draft=True, export_v_obs=False)
        st1 = export_v12_int8(policy, d_with_vobs, H=10, W=14, M=64, n_parity_frames=16, export_draft=False, export_v_obs=True)

    assert st0["combat_int8_u8u8"]["n_inputs"] == 15
    assert st0["combat_int8_u8u8"]["leaked_training_items"] == 0
    assert st0["combat_int8_u8u8"]["DequantizeLinear"] == 0
    assert st0["combat_int8_u8u8"]["big_s8_count"] == 0
    assert st0["combat_int8_u8u8"]["input_shapes"]["range_grid"] == [1, 12, 2, 9, 11]
    assert st0["combat_int8_u8u8"]["input_shapes"]["dir_bias"] == [1, 12, 140, 4, 12]
    assert st0["combat_int8_u8u8"]["output_names"] == ["act5_logits", "slot_logits", "td_logits", "h_out"]
    assert st0["dir_bias_5d_dynamic_slot_gather"]["passed"] is True
    assert st0["dir_bias_5d_dynamic_slot_gather"]["slots_tested"] == 12
    assert st0["dir_bias_5d_dynamic_slot_gather"]["int8_top1_exact"] == 1.0
    assert st0["parity_gate"]["passed"] is True
    assert st0["parity_gate"]["td_top1"] >= 0.95 and st0["parity_gate"]["act5_top1"] >= 0.95
    for mk in ("M=64", "M=216", "M=512"):
        assert mk in st0["draft_dynamic_m_parity"]

    assert st1["combat_int8_u8u8"]["n_inputs"] == 15
    assert st1["combat_int8_u8u8"]["leaked_training_items"] == 0
    assert st1["combat_int8_u8u8"]["output_names"] == ["act5_logits", "slot_logits", "td_logits", "h_out", "v_obs_mean", "v_obs_std"]
    assert st1["dir_bias_5d_dynamic_slot_gather"]["passed"] is True
    assert st1["parity_gate"]["passed"] is True

    dt = round(time.perf_counter() - t0, 2)
    print(
        f"  PASS ({dt}s): 15-in combat_int8={st0['combat_int8_u8u8']['file_mb']}MB, "
        f"12/12 dir_bias Gather exact, act5_top1={st0['parity_gate']['act5_top1']}, "
        f"td_top1={st0['parity_gate']['td_top1']}, max_kl_td={st0['parity_gate']['max_kl_td']}, "
        f"v_obs_mean_diff={st1['parity_gate']['v_obs_mean_max_abs_diff']}, leaked=0!",
        flush=True,
    )
    return {"elapsed_s": dt, "export_no_vobs": st0, "export_with_vobs": st1}


def test_5_e2e_mini_async_appo_and_fair_ladder() -> dict:
    t0 = time.perf_counter()
    print(
        "[TEST 5] 2-update V12.0 Mini E2E smoke (--async-appo, rho=1.4, op_remix=0.25, pbrs=0.80, BC + Stage1 + Stage2 Fair-Ladder + Stage3 Co-Ev + Fair Ladder 2-stage)...",
        flush=True,
    )
    aue_dir = os.path.abspath(os.path.join(HERE, "..", "aue"))
    stages_file = os.path.join(HERE, "extracted_stages_v8_clean.json")
    remix_file = os.path.join(HERE, "remix_stages_v11.json")
    ops_file = os.path.join(HERE, "ops_v12.json")
    ops_skills_file = os.path.join(HERE, "ops_skills_v12.json")
    verified_file = os.path.join(HERE, "verified_v8_master.json")
    sim_worker_js = os.path.join(HERE, "sim_worker_v12.mjs")
    bc_worker_js = os.path.join(HERE, "bc_replay_worker_v12.mjs")

    missing = [p for p in (aue_dir, stages_file, ops_file, sim_worker_js, bc_worker_js) if not os.path.exists(p)]
    if missing:
        print(f"  SKIP: missing V12 sim/asset files: {missing}", flush=True)
        return {"skipped": True, "missing": missing}

    with tempfile.TemporaryDirectory() as td:
        cmd = [
            sys.executable, os.path.join(HERE, "train_v12.py"),
            "--preset", "mini",
            "--aue", aue_dir,
            "--stages", stages_file,
            "--ops", ops_file,
            "--verified-copilots", verified_file,
            "--tag", "v12_smoke",
            "--out", td,
            "--async-appo",
            "--vtrace-rho-bar", "1.4",
            "--op-remix-prob", "0.25",
            "--pbrs-scale-start", "0.80",
            "--pbrs-scale-end", "0.80",
            "--kl-bc-floor", "0.008",
            "--sil-min-bc-chunks", "8",
            "--lr-floor", "0.25",
            "--fw-coef", "0.15",
            "--eval-ema",
            "--workers", "2",
            "--envs-per-worker", "2",
            "--eval-workers", "1",
            "--eval-envs-per-worker", "4",
            "--rollout-steps", "64",
            "--chunk-len", "32",
            "--mb-chunks", "4",
            "--grad-accum", "1",
            "--bc-rounds", "1",
            "--bc-eps-per-round", "4",
            "--bc-workers", "2",
            "--critic-warmup-max", "1",
            "--updates", "2",
            "--epochs", "1",
            "--sil-steps", "1",
            "--exit-every", "2",
            "--eval-every", "2",
            "--klein4-sym", "1",
            "--ping-pong", "1",
            "--level-tier-dr-prob", "0.35",
            "--smoke-eval-cap", "1",
            "--skip-bc-eval",
            "--co-train-draft",
            "--stage2-e2-30",
            "--kl-draft-bc", "0.18",
            "--draft-op-ent", "0.015",
            "--draft-sk-ent", "0.02",
            "--stage2-remix-prob", "0.35",
            "--draft-bc-epochs", "2",
            "--draft-rl-updates", "1",
            "--stage3-updates", "2",
            "--stage3-lr", "1.5e-5",
            "--stage3-lr-end", "5e-6",
        ]
        if os.path.exists(remix_file):
            cmd.extend(["--remix-stages", remix_file, "--remix-prob", "0.35"])
        if os.path.exists(ops_skills_file):
            cmd.extend(["--ops-skills", ops_skills_file])

        t_tr0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        t_train = round(time.perf_counter() - t_tr0, 1)
        if proc.returncode != 0:
            print("=== TRAIN STDOUT ===\n" + proc.stdout[-4000:], flush=True)
            print("=== TRAIN STDERR ===\n" + proc.stderr[-4000:], flush=True)
            raise RuntimeError(f"train_v12.py smoke failed with exit code {proc.returncode}")

        metrics_path = os.path.join(td, "metrics.json")
        s3_ckpt = os.path.join(td, "stage3_policy.pt")
        assert os.path.exists(metrics_path), "metrics.json not created!"
        assert os.path.exists(os.path.join(td, "latest_ckpt.pt")), "latest_ckpt.pt not created!"
        assert os.path.exists(os.path.join(td, "best_policy.pt")), "best_policy.pt not created!"
        assert os.path.exists(os.path.join(td, "ema_final_policy.pt")), "ema_final_policy.pt not created!"
        assert os.path.exists(os.path.join(td, "draft_grpo_policy.pt")), "draft_grpo_policy.pt not created!"
        assert os.path.exists(s3_ckpt), "stage3_policy.pt not created!"
        metrics = json.load(open(metrics_path))

        rl_entries = [m for m in metrics if m.get("phase") == "rl"]
        assert len(rl_entries) >= 1 and "eval_ema_seen_probe16" in rl_entries[0], "EMA eval missing from RL metrics!"
        assert "async_appo" in rl_entries[0], "async_appo metrics missing!"
        assert rl_entries[0]["pbrs_scale"] == 0.80, f"Expected constant pbrs=0.80, got {rl_entries[0]['pbrs_scale']}"

        s2_entries = [m for m in metrics if m.get("phase") == "stage2_draft_grpo"]
        assert len(s2_entries) == 1
        s2_probes = [x for x in s2_entries[0]["logs"] if x.get("phase") == "draft_fair_probe" or "probe" in x]
        assert len(s2_probes) >= 2, "Expected Stage 2 Fair-Ladder unseen budget-24 probes!"

        s3_entries = [m for m in metrics if m.get("phase") == "stage3_combat_finetune"]
        assert len(s3_entries) == 1 and "final_eval" in s3_entries[0]

        # Run eval_fair_ladder_v12.py smoke (--n-seeds 1 --max-stages 2)
        ladder_json = os.path.join(td, "fair_ladder_v12_smoke.json")
        l_cmd = [
            sys.executable, os.path.join(HERE, "eval_fair_ladder_v12.py"),
            "--preset", "mini",
            "--ckpt", s3_ckpt,
            "--aue", aue_dir,
            "--stages", stages_file,
            "--ops", ops_file,
            "--n-seeds", "1",
            "--max-stages", "2",
            "--workers", "1",
            "--envs-per-worker", "2",
            "--out-json", ladder_json,
        ]
        if os.path.exists(ops_skills_file):
            l_cmd.extend(["--ops-skills", ops_skills_file])
        t_ld0 = time.perf_counter()
        l_proc = subprocess.run(l_cmd, capture_output=True, text=True)
        t_ladder = round(time.perf_counter() - t_ld0, 1)
        if l_proc.returncode != 0:
            print("=== LADDER STDOUT ===\n" + l_proc.stdout[-4000:], flush=True)
            print("=== LADDER STDERR ===\n" + l_proc.stderr[-4000:], flush=True)
            raise RuntimeError(f"eval_fair_ladder_v12.py smoke failed with exit code {l_proc.returncode}")
        assert os.path.exists(ladder_json)
        ladder_rep = json.load(open(ladder_json))
        assert ladder_rep["n_stages"] == 2 and ladder_rep["n_slots"] == 12
        for tk in ("baseline_t1_fixed", "tier1a_rarity_budget_24", "tier1b_unrestricted_24", "tier2_tactical_purity_34", "tier3_2x0_balanced_24"):
            assert tk in ladder_rep, f"Missing {tk} in fair ladder report!"

        dt = round(time.perf_counter() - t0, 1)
        print(
            f"  PASS ({dt}s: train={t_train}s, ladder={t_ladder}s): V12.0 2-update E2E mini smoke "
            f"(Async APPO rho=1.4 + OpRemix + PBRS=0.80 + EMA eval + Fair-Ladder Stage 2 + Safe Stage 3 + Fair Ladder 2-stage)!",
            flush=True,
        )
        return {
            "elapsed_s": dt,
            "train_elapsed_s": t_train,
            "ladder_elapsed_s": t_ladder,
            "n_metric_entries": len(metrics),
            "ladder_tiers": sorted(ladder_rep.keys()),
            "ladder_tier1a_k1": ladder_rep["tier1a_rarity_budget_24"]["K1"]["all16"],
            "train_tail_stdout": proc.stdout.splitlines()[-10:],
        }


def test_6_audit_e230_parity_and_keepalive() -> dict:
    t0 = time.perf_counter()
    print(
        "[TEST 6] Red-Team Audit Regressions: sim_worker_v12 E2-30 set_config bit-identical parity + S3 strict_skills + keepalive py_compile...",
        flush=True,
    )
    # 1. Verify colab_keepalive_run_v12.py compiles cleanly
    keepalive_py = os.path.join(HERE, "colab_keepalive_run_v12.py")
    assert os.path.exists(keepalive_py), f"Missing {keepalive_py}"
    cp = subprocess.run([sys.executable, "-m", "py_compile", keepalive_py], capture_output=True, text=True)
    assert cp.returncode == 0, f"py_compile failed for colab_keepalive_run_v12.py: {cp.stderr}"

    aue_dir = os.path.abspath(os.path.join(HERE, "..", "aue"))
    stages_file = os.path.join(HERE, "extracted_stages_v8_clean.json")
    ops_file = os.path.join(HERE, "ops_v12.json")
    ops_skills_file = os.path.join(HERE, "ops_skills_v12.json")
    sim_worker_js = os.path.join(HERE, "sim_worker_v12.mjs")
    legacy_ops_file = os.path.join(HERE, "ops_v8_200.json")

    missing = [p for p in (aue_dir, stages_file, ops_file, sim_worker_js) if not os.path.exists(p)]
    if missing:
        print(f"  SKIP sim E2-30 check (missing {missing})", flush=True)
        return {"skipped_sim": True, "keepalive_py_compile": True}

    all_stages = list(json.load(open(stages_file)).keys())
    test_sid = all_stages[0]

    # 2. Boot worker A with eval_e2_30=False, switch via set_config(eval_e2_30=True), compare bit-for-bit against worker B booted with eval_e2_30=True
    env_a = AueVecEnvV12(
        sim_worker_js, aue_dir, stages_file, ops_file, [test_sid], "train",
        n_workers=1, envs_per_worker=2, step_frames=30, domain_rand=0.0, random_squad=False,
        eval_e2_30=False, eval_mode=True, ops_skills_file=ops_skills_file if os.path.exists(ops_skills_file) else None,
        seed=501,
    )
    env_b = AueVecEnvV12(
        sim_worker_js, aue_dir, stages_file, ops_file, [test_sid], "train",
        n_workers=1, envs_per_worker=2, step_frames=30, domain_rand=0.0, random_squad=False,
        eval_e2_30=True, eval_mode=True, ops_skills_file=ops_skills_file if os.path.exists(ops_skills_file) else None,
        seed=501,
    )
    try:
        ctx_nat = env_a.get_stage_draft_context(test_sid)
        env_a.set_config(eval_e2_30=True)
        assert env_a.eval_e2_30 is True
        ctx_switched = env_a.get_stage_draft_context(test_sid)
        ctx_booted = env_b.get_stage_draft_context(test_sid)

        assert ctx_switched["op_ids"] == ctx_booted["op_ids"]
        for key in ("op_static", "op_static_by_skill", "skill_feats", "skill_mask", "range_grids", "default_skill"):
            assert np.array_equal(ctx_switched[key], ctx_booted[key]), (
                f"E2-30 get_stage_draft_context parity MISMATCH on '{key}' between set_config(eval_e2_30=True) and booted --e2-30!"
            )

        # Verify switched context actually changed vs natural-build context
        assert not np.array_equal(ctx_nat["op_static"], ctx_switched["op_static"]), (
            "Expected E2-30 op_static to differ from natural-build op_static!"
        )

        # Verify strict_skills=True with S3 (skill=2) works on an operator that has skill_mask[:, 2] == 1 under E2-30
        s3_ops = [ctx_switched["op_ids"][i] for i in range(len(ctx_switched["op_ids"])) if ctx_switched["skill_mask"][i, 2] > 0.5]
        assert len(s3_ops) >= 1
        env_a.reset(
            domain_rand=False,
            specs=[
                {"stage_id": test_sid, "squad_ids": s3_ops[:4], "squad_skills": [2] * min(4, len(s3_ops)), "strict_skills": True},
                {"stage_id": test_sid, "squad_ids": s3_ops[:4], "squad_skills": [2] * min(4, len(s3_ops)), "strict_skills": True},
            ],
        )
    finally:
        env_a.close()
        env_b.close()

    # 3. Also test legacy E1 ops_v8_200.json: booting with eval_e2_30=False and switching to eval_e2_30=True unlocks S3 on E1 6* ops!
    legacy_s3_unlocked = 0
    if os.path.exists(legacy_ops_file):
        env_la = AueVecEnvV12(
            sim_worker_js, aue_dir, stages_file, legacy_ops_file, [test_sid], "unseen",
            n_workers=1, envs_per_worker=1, step_frames=30, domain_rand=0.0, random_squad=False,
            eval_e2_30=False, eval_mode=True, seed=502,
        )
        env_lb = AueVecEnvV12(
            sim_worker_js, aue_dir, stages_file, legacy_ops_file, [test_sid], "unseen",
            n_workers=1, envs_per_worker=1, step_frames=30, domain_rand=0.0, random_squad=False,
            eval_e2_30=True, eval_mode=True, seed=502,
        )
        try:
            ctx_lnat = env_la.get_stage_draft_context(test_sid)
            env_la.set_config(eval_e2_30=True)
            ctx_lsw = env_la.get_stage_draft_context(test_sid)
            ctx_lbt = env_lb.get_stage_draft_context(test_sid)
            for key in ("op_static", "op_static_by_skill", "skill_feats", "skill_mask", "range_grids", "default_skill"):
                assert np.array_equal(ctx_lsw[key], ctx_lbt[key]), (
                    f"Legacy E1->E2-30 parity MISMATCH on '{key}'!"
                )
            newly_s3 = [
                ctx_lsw["op_ids"][i]
                for i in range(len(ctx_lsw["op_ids"]))
                if ctx_lnat["skill_mask"][i, 2] < 0.5 and ctx_lsw["skill_mask"][i, 2] > 0.5
            ]
            legacy_s3_unlocked = len(newly_s3)
            if newly_s3:
                env_la.reset(
                    domain_rand=False,
                    specs=[{"stage_id": test_sid, "squad_ids": newly_s3[:2], "squad_skills": [2] * min(2, len(newly_s3)), "strict_skills": True}],
                )
        finally:
            env_la.close()
            env_lb.close()

    dt = round(time.perf_counter() - t0, 2)
    print(
        f"  PASS ({dt}s): E2-30 set_config vs booted bit-identical across all 6 draft tensors "
        f"(legacy_s3_unlocked={legacy_s3_unlocked}), keepalive py_compile OK!",
        flush=True,
    )
    return {
        "elapsed_s": dt,
        "e230_bit_identical": True,
        "legacy_s3_unlocked": legacy_s3_unlocked,
        "keepalive_py_compile": True,
    }


def main():
    p = argparse.ArgumentParser(description="V12.0 Comprehensive Unit, Export & E2E Smoke Test Suite")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--skip-e2e", action="store_true")
    p.add_argument("--report", default=os.path.join(HERE, "smoke_test_v12_report.json"))
    args = p.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available!")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = "cpu"

    t_all = time.perf_counter()
    print(f"=== V12.0 SMOKE TEST SUITE (device={device}, gpu={gpu_name}) ===", flush=True)
    report: dict = {
        "version": "v12.0",
        "device": str(device),
        "gpu_name": gpu_name,
        "test_1_model_apc_range_grid": test_1_model_forward_backward_and_apc(device),
        "test_2_aux_dr_sil_klein4_vtrace": test_2_aux_dr_sil_klein4_vtrace(device),
        "test_3_draft_v12_dynamic_m_grpo": test_3_draft_skill_v12_dynamic_m_and_grpo(device),
        "test_4_export_v12_zero_leak_parity": test_4_export_v12_zero_leak_and_ort_parity(),
        "test_6_audit_e230_parity_and_keepalive": test_6_audit_e230_parity_and_keepalive(),
    }
    if not args.skip_e2e:
        report["test_5_e2e_mini_async_appo_and_ladder"] = test_5_e2e_mini_async_appo_and_fair_ladder()

    report["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    if device.type == "cuda":
        report["peak_vram_alloc_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
        report["peak_vram_reserved_gb"] = round(torch.cuda.max_memory_reserved(device) / (1024.0 ** 3), 3)

    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)
    print(
        f"\n=== ALL V12.0 SMOKE TESTS PASSED in {report['total_elapsed_s']}s! "
        f"Peak VRAM: alloc={report.get('peak_vram_alloc_gb', 0.0):.3f}GB reserved={report.get('peak_vram_reserved_gb', 0.0):.3f}GB | "
        f"Report saved to {args.report} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
