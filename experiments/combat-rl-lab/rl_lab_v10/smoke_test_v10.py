"""Comprehensive V10.5 Unit, Export Zero-Leak/Parity, and 2-Update End-to-End Smoke Test Suite."""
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
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from draft_skill_v10 import (
    H_PAD,
    W_PAD,
    TILES_PAD,
    N_SLOTS,
    GRID_CH,
    OP_STATIC_DIM,
    SQUAD_DIM,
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
    DraftSkillHeadV10,
    grpo_draft_loss,
)
from model_v10 import (
    CommanderV10Policy,
    FrameGatedMoEFFNV10,
    HLGaussValueHead,
    build_v10_policy,
    _probe_cuda_grouped_mm_ok,
    _chunked_bmm_dispatch,
)
from sil_buffer_v10 import DualKeySILBufferV10
from export_v10_int8 import export_v10_int8
from symmetry_v10 import (
    build_klein4_stage_meta,
    build_klein4_pair_bias_table,
    apply_klein4_obs_torch,
    apply_klein4_act_torch,
    encode_sym_stage_idx,
)
from train_v10 import (
    OP_STAT_DR_CONT_COLS,
    SQ_DEPLOYED_IDX,
    SQ_REDEPLOYING_IDX,
    SQ_SKILL_ACTIVE_IDX,
    SQ_BLOCK_LOAD_IDX,
    OpStatDR,
    _v_obs_distill_loss,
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
    glob = torch.rand((B, GLOBAL_DIM), generator=g)
    entities = torch.randn((B, N_ENTITIES, ENTITY_DIM), generator=g) * 0.25
    entities[:, :4, -1] = 1.0
    entities[:, 4:, -1] = 0.0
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
    print("[TEST 1] V10.5 Model: Zero-Sync MoE, Post-Mem GridBack, SquadTiles, 128d Gated td_delta, Osband 1.5, APC...", flush=True)
    assert DIR_GEOM_DIMS == 10, f"Expected DIR_GEOM_DIMS=10, got {DIR_GEOM_DIMS}"

    # HL-Gauss-75 [-16, +20] mathematical accuracy
    hl = HLGaussValueHead(256, n_bins=75, v_min=-16.0, v_max=20.0, sigma_ratio=0.75, final_orth_gain=0.01)
    ys = torch.linspace(-20.0, 25.0, 91)
    probs = hl.target_probs(ys)
    assert (probs.sum(dim=-1) - 1.0).abs().max().item() < 1e-5
    assert (probs >= 0.0).all()
    ys_int = torch.linspace(-13.0, 17.0, 61)
    ev_int = (hl.target_probs(ys_int) * hl.centers).sum(dim=-1)
    assert (ev_int - ys_int).abs().max().item() < 1e-3

    # Verify Zero-Sync Batched MoE exactness vs B=1 mobile_export path & fullgraph=True compile!
    moe = FrameGatedMoEFFNV10(d_model=224, d_ff_shared=256, d_ff_moe=384, n_routed=8, top_k=2).to(device).eval()
    xm = torch.randn((4, 33, 224), device=device)
    cv_m = torch.ones((4, 33), device=device)
    with torch.no_grad():
        ym_batch, ec_batch = moe(xm, cv_m)
        moe.mobile_export = True
        ym_ref = torch.cat([moe(xm[i : i + 1], cv_m[i : i + 1])[0] for i in range(4)], dim=0)
        moe.mobile_export = False
    moe_parity = (ym_batch - ym_ref).abs().max().item()
    assert moe_parity < 1e-4, f"Zero-sync MoE parity mismatch: {moe_parity}"
    assert int(ec_batch.sum().item()) == 4 * 2

    # Verify checkpointed _chunked_bmm_dispatch exact fwd+bwd gradient parity vs un-checkpointed bmm!
    x_cb1 = torch.randn((6, 33, 224), device=device, requires_grad=True)
    x_cb2 = x_cb1.detach().clone().requires_grad_(True)
    idx_cb = torch.tensor([[0, 2], [0, 3], [2, 3], [0, 2], [5, 0], [2, 5]], device=device, dtype=torch.long)  # experts 1,4,6,7 have 0 tokens!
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
    assert (y_cb_ckpt - y_cb_ref).abs().max().item() < 1e-5, "Checkpointed _chunked_bmm_dispatch forward mismatch!"
    for gname, g1, g2 in (
        ("x", x_cb1.grad, x_cb2.grad),
        ("topk_w", w_cb1.grad, w_cb2.grad),
        ("W1", W1_1.grad, W1_2.grad),
        ("b1", b1_1.grad, b1_2.grad),
        ("W2", W2_1.grad, W2_2.grad),
        ("b2", b2_1.grad, b2_2.grad),
    ):
        assert g1 is not None and g2 is not None and torch.isfinite(g1).all()
        gd = (g1 - g2).abs().max().item()
        assert gd < 1e-4, f"Checkpointed _chunked_bmm_dispatch {gname}.grad mismatch: {gd}"

    # Explicit CUDA BF16 MoE fwd+bwd + 0-token expert + checkpointed _chunked_bmm_dispatch parity!
    cuda_bf16_gmm_ok = None
    if torch.cuda.is_available():
        cdev = torch.device("cuda")
        cuda_bf16_gmm_ok = _probe_cuda_grouped_mm_ok(cdev)
        moe_bf = FrameGatedMoEFFNV10(d_model=224, d_ff_shared=256, d_ff_moe=384, n_routed=8, top_k=2).to(cdev)
        with torch.no_grad():
            # Force only experts {0, 2, 5} active -> experts {1, 3, 4, 6, 7} are guaranteed 0-token experts!
            moe_bf.router.weight.zero_()
            moe_bf.router.bias.copy_(torch.tensor([3.0, -5.0, 2.5, -5.0, -5.0, 2.0, -5.0, -5.0], device=cdev))
        x_bf = torch.randn((5, 33, 224), device=cdev, dtype=torch.bfloat16, requires_grad=True)
        cv_bf = torch.ones((5, 33), device=cdev, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_bf, ec_bf = moe_bf(x_bf, cv_bf)
        assert (ec_bf == 0).sum().item() >= 5, f"Expected >=5 zero-token experts, got counts={ec_bf.tolist()}"
        assert torch.isfinite(y_bf).all(), "Non-finite CUDA BF16 MoE output!"
        (y_bf.float() * torch.randn_like(y_bf, dtype=torch.float32)).sum().backward()
        assert x_bf.grad is not None and torch.isfinite(x_bf.grad).all()
        for pn, pr in moe_bf.named_parameters():
            if pr.grad is not None:
                assert torch.isfinite(pr.grad).all(), f"Non-finite CUDA BF16 MoE grad in {pn}!"
        moe_bf.zero_grad(set_to_none=True)

        # Checkpointed vs un-checkpointed _chunked_bmm_dispatch parity on CUDA BF16
        xb1 = torch.randn((5, 33, 224), device=cdev, dtype=torch.bfloat16, requires_grad=True)
        xb2 = xb1.detach().clone().requires_grad_(True)
        idb = torch.tensor([[0, 2], [0, 5], [2, 5], [0, 2], [0, 5]], device=cdev, dtype=torch.long)
        wb1 = torch.softmax(torch.randn((5, 2), device=cdev), dim=-1).to(torch.bfloat16).requires_grad_(True)
        wb2 = wb1.detach().clone().requires_grad_(True)
        cW1_1 = moe_bf.W1.detach().clone().requires_grad_(True); cW1_2 = moe_bf.W1.detach().clone().requires_grad_(True)
        cb1_1 = moe_bf.b1.detach().clone().requires_grad_(True); cb1_2 = moe_bf.b1.detach().clone().requires_grad_(True)
        cW2_1 = moe_bf.W2.detach().clone().requires_grad_(True); cW2_2 = moe_bf.W2.detach().clone().requires_grad_(True)
        cb2_1 = moe_bf.b2.detach().clone().requires_grad_(True); cb2_2 = moe_bf.b2.detach().clone().requires_grad_(True)
        yb1 = _chunked_bmm_dispatch(xb1, idb, wb1, cW1_1, cb1_1, cW2_1, cb2_1, chunk_size=3, use_checkpoint=True)
        yb2 = _chunked_bmm_dispatch(xb2, idb, wb2, cW1_2, cb1_2, cW2_2, cb2_2, chunk_size=3, use_checkpoint=False)
        gob = torch.randn_like(yb1)
        (yb1 * gob).sum().backward()
        (yb2 * gob).sum().backward()
        assert (yb1 - yb2).abs().max().item() == 0.0, "CUDA BF16 checkpointed bmm forward diverged!"
        for gname, g1, g2 in (
            ("x", xb1.grad, xb2.grad), ("topk_w", wb1.grad, wb2.grad),
            ("W1", cW1_1.grad, cW1_2.grad), ("b1", cb1_1.grad, cb1_2.grad),
            ("W2", cW2_1.grad, cW2_2.grad), ("b2", cb2_1.grad, cb2_2.grad),
        ):
            assert g1 is not None and g2 is not None and torch.isfinite(g1).all()
            assert (g1.float() - g2.float()).abs().max().item() < 1e-3, f"CUDA BF16 ckpt bmm {gname}.grad mismatch!"

        # Verify torch.compile(fullgraph=True) on CUDA BF16 MoE
        if hasattr(torch, "compile"):
            c_moe_bf = torch.compile(moe_bf, backend="aot_eager", dynamic=True, fullgraph=True)
            x_bfc = torch.randn((4, 33, 224), device=cdev, dtype=torch.bfloat16, requires_grad=True)
            cv_bfc = torch.ones((4, 33), device=cdev, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_bfc, _ = c_moe_bf(x_bfc, cv_bfc)
            y_bfc.float().sum().backward()
            assert x_bfc.grad is not None and torch.isfinite(x_bfc.grad).all()
            moe_bf.zero_grad(set_to_none=True)

    # Verify zero graph breaks in FrameGatedMoEFFNV10 under torch.compile(fullgraph=True)
    if hasattr(torch, "compile"):
        c_moe = torch.compile(moe, backend="aot_eager", dynamic=True, fullgraph=True)
        xm_g = torch.randn((4, 33, 224), device=device, requires_grad=True)
        ym_c, _ = c_moe(xm_g, cv_m)
        (ym_c * torch.randn_like(ym_c)).sum().backward()
        assert xm_g.grad is not None and torch.isfinite(xm_g.grad).all()
        moe.zero_grad(set_to_none=True)

    # Check both Mini (n_routed=8) and Full (n_routed=16) parameter counts
    p_mini = build_v10_policy("mini").to(device)
    p_full = build_v10_policy("full")
    assert p_mini.n_routed == 8 and p_full.n_routed == 16
    assert p_mini.value_head.prior_scale == 1.5
    assert p_mini.td_out.in_features == 128 and p_mini.td_geom_proj.in_features == 10
    n_mini_total = sum(p.numel() for p in p_mini.parameters())
    n_full_total = sum(p.numel() for p in p_full.parameters())
    del p_full

    # Hook training-only aux heads to assert act_step() NEVER invokes them!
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
        _, _, v_priv_b, _, vm_b, vs_b = p_mini.act_step(obs_b, return_v_obs=True)
        m1, s1, lcb1 = p_mini.predict_v_obs_lcb(obs_a, beta=1.5)
        obs_no_priv = {k: v for k, v in obs_a.items() if k != "priv_obs"}
        m2, s2, lcb2 = p_mini.predict_v_obs_lcb(obs_no_priv, beta=1.5)
    assert len(aux_called) == 0, f"act_step / predict_v_obs_lcb MUST NOT call aux heads! Called: {aux_called}"
    for hk in hooks:
        hk.remove()

    # Verify V_priv depends on priv_obs while V_obs LCB is 100% invariant to priv_obs and has non-zero prior std!
    assert (v_priv_a - v_priv_b).abs().max().item() > 1e-6, "V_priv did not respond to priv_obs!"
    assert (m1 - m2).abs().max().item() == 0.0, "V_obs mean must be bit-identical without priv_obs!"
    assert s1.mean().item() > 0.05, f"Osband Randomized Prior std too small: {s1.mean().item()}"
    assert (lcb1 - (m1 - 1.5 * s1)).abs().max().item() < 1e-6, "LCB formula mismatch!"
    assert torch.isfinite(act).all() and torch.isfinite(lp).all() and torch.isfinite(h_next).all()

    # Verify squad_tiles binding affects deployed ops & NOT undeployed ops!
    C, Bc = 4, 2
    obs_seq = {}
    base = _make_dummy_obs(C * Bc, device, include_priv=True, seed=22)
    for k, v in base.items():
        if k == "dir_bias":
            obs_seq[k] = v[:, 0].view(C, Bc, TILES_PAD, 4, DIR_GEOM_DIMS)
        else:
            obs_seq[k] = v.view(C, Bc, *v.shape[1:])
    obs_seq["squad"][:, :, 7, SQ_DEPLOYED_IDX] = 0.0  # slot 7 NOT deployed
    act_seq = torch.zeros((C, Bc, 4), device=device, dtype=torch.long)
    act_seq[:, :, 0] = 1
    done_seq = torch.zeros((C, Bc), device=device)
    h0 = p_mini.init_memory(Bc, device)

    obs_seq_shift = dict(obs_seq)
    obs_seq_shift["squad_tiles"] = obs_seq["squad_tiles"].clone()
    obs_seq_shift["squad_tiles"][:, :, 0] = (obs_seq_shift["squad_tiles"][:, :, 0] + 17) % TILES_PAD
    obs_seq_undep = dict(obs_seq)
    obs_seq_undep["squad_tiles"] = obs_seq["squad_tiles"].clone()
    obs_seq_undep["squad_tiles"][:, :, 7] = (obs_seq_undep["squad_tiles"][:, :, 7] + 17) % TILES_PAD
    with torch.no_grad():
        o_ref = p_mini.eval_chunk(obs_seq, act_seq, done_seq, h0)
        o_sh = p_mini.eval_chunk(obs_seq_shift, act_seq, done_seq, h0)
        o_un = p_mini.eval_chunk(obs_seq_undep, act_seq, done_seq, h0)
    assert (o_ref["op_aux_logits"] - o_sh["op_aux_logits"]).abs().max().item() > 1e-4, "squad_tiles did not bind deployed op!"
    assert (o_ref["op_aux_logits"] - o_un["op_aux_logits"]).abs().max().item() == 0.0, "squad_tiles leaked into undeployed op!"

    # Full eval_chunk forward + backward across ALL critic + aux + actor heads (zero NaNs!)
    p_mini.train()
    out = p_mini.eval_chunk(obs_seq, act_seq, done_seq, h0, return_h_pre=True)
    assert out["v_priv_logits"].shape == (C, Bc, 75)
    assert out["aux_fast_logits"].shape == (C, Bc, 2)
    assert out["aux_slow_logits"].shape == (C, Bc, 3)
    assert out["tile_aux_logits"].shape == (C, Bc, TILES_PAD, 2)
    assert out["op_aux_logits"].shape == (C, Bc, N_SLOTS, 3)
    assert out["fw_logits"].shape == (C, Bc, 6)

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
    for pn, pr in p_mini.named_parameters():
        if pr.grad is not None:
            assert torch.isfinite(pr.grad).all(), f"Non-finite gradient in {pn}!"

    # Verify anchor_logits_chunk
    p_mini.eval()
    with torch.no_grad():
        a5, sl, td, hn = p_mini.anchor_logits_chunk(obs_seq, act_seq, done_seq, h0)
    assert a5.shape == (C, Bc, 5) and sl.shape == (C, Bc, N_SLOTS) and td.shape == (C, Bc, TILES_PAD * 4)

    print(
        f"  PASS: mini={n_mini_total/1e6:.2f}M (8R), full={n_full_total/1e6:.2f}M (16R), "
        f"moe_parity={moe_parity:.2e}, cuda_bf16_gmm_ok={cuda_bf16_gmm_ok}, fullgraph=True, "
        f"squad_tiles bound, prior_std={s1.mean().item():.3f}!",
        flush=True,
    )
    return {
        "mini_M": round(n_mini_total / 1e6, 2),
        "full_M": round(n_full_total / 1e6, 2),
        "moe_parity": round(moe_parity, 7),
        "cuda_bf16_gmm_ok": cuda_bf16_gmm_ok,
        "prior_std": round(float(s1.mean().item()), 4),
    }


def test_2_aux_targets_opstat_dr_sil_gdrive(device: torch.device) -> dict:
    print("[TEST 2] Aux targets, binary-safe OpStatDR, SmoothL1 stage-hash v_obs, FP32 EMA, SIL+recompute_h, Klein-4...", flush=True)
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

    adv, ret, risk_tgt, risk_mask, slow_tgt, slow_mask = compute_gae_risk_and_slow_aux_gpu(
        rew, val, done, op_died, leaked, ep_win, ep_leaked, ep_kr, torch.zeros(N, device=device)
    )
    assert risk_mask[:14, 1].min().item() == 1.0 and risk_mask[14:, 1].max().item() == 0.0
    assert risk_mask[14:21, 0].min().item() == 1.0 and risk_mask[21:, 0].max().item() == 0.0
    assert risk_tgt[2:7, 0, 0].min().item() == 1.0 and risk_tgt[1, 0, 0].item() == 0.0
    assert slow_mask[:21, 0].min().item() == 1.0 and slow_mask[21:, 0].max().item() == 0.0 and slow_mask[:, 1].max().item() == 0.0

    grid_seq = torch.zeros((T, N, GRID_CH, H_PAD, W_PAD), device=device)
    grid_seq[:, :, 0] = 1.0
    grid_seq[:, :, 5, 2, 3] = 1.0
    grid_seq[10, 0, 15, 2, 3] = 0.5
    grid_seq[10, 0, 30, 2, 3] = 0.8

    squad_seq = torch.zeros((T, N, N_SLOTS, SQUAD_DIM), device=device)
    squad_seq[:, :, 0, SQ_DEPLOYED_IDX] = 1.0
    squad_seq[:, :, 1, SQ_DEPLOYED_IDX] = 1.0
    squad_seq[8:, 0, 0, SQ_DEPLOYED_IDX] = 0.0; squad_seq[8:, 0, 0, SQ_REDEPLOYING_IDX] = 1.0
    squad_seq[8:, 0, 1, SQ_DEPLOYED_IDX] = 0.0; squad_seq[8:, 0, 1, SQ_REDEPLOYING_IDX] = 1.0
    squad_seq[5, 0, 0, SQ_SKILL_ACTIVE_IDX] = 1.0
    squad_seq[6, 0, 0, SQ_BLOCK_LOAD_IDX] = 0.5

    act_seq = torch.zeros((T, N, 4), device=device, dtype=torch.long)
    act_seq[7, 0, 0] = 4; act_seq[7, 0, 1] = 1

    vc_seq = torch.zeros((T, N), device=device); vc_seq[:, 1] = 1.0
    tile_tgt, tile_mask, op_tgt, op_mask = compute_tile_and_op_aux_targets_gpu(
        grid_seq, squad_seq, act_seq, done, risk_mask, horizon=10, vision_coarse_seq=vc_seq
    )
    t_idx = 2 * W_PAD + 3
    assert tile_mask[5, 0, t_idx].item() == 1.0 and tile_mask[5, 0, 0].item() == 0.0
    assert tile_tgt[0:10, 0, t_idx, 0].min().item() == 1.0 and tile_tgt[10, 0, t_idx, 0].item() == 0.0
    assert op_tgt[0:8, 0, 0, 0].min().item() == 1.0 and op_tgt[8, 0, 0, 0].item() == 0.0
    assert op_tgt[:, 0, 1, 0].max().item() == 0.0
    assert op_mask[0, 0, 0, 1].item() == 1.0 and op_mask[:, 1, :, 1].max().item() == 0.0

    # V10.5 Fix #3: Binary-safe OpStatDR (ONLY OP_STAT_DR_CONT_COLS jittered/dropped!)
    dr = OpStatDR(N, device=device, jitter=0.12, drop_prob=0.50, enabled=True)
    sq_in = torch.ones((N, N_SLOTS, SQUAD_DIM), device=device)
    sq_a = dr.apply(sq_in)
    sq_b = dr.apply(sq_in)
    assert torch.equal(sq_a, sq_b), "OpStatDR must stay consistent within episode!"
    binary_cols = sorted(set(range(OP_STATIC_DIM)) - set(OP_STAT_DR_CONT_COLS))
    assert torch.equal(sq_a[:, :, binary_cols], sq_in[:, :, binary_cols]), "OpStatDR MUST NOT touch binary role/class flags!"
    assert torch.equal(sq_a[:, :, OP_STATIC_DIM:], sq_in[:, :, OP_STATIC_DIM:]), "OpStatDR must NOT touch dynamic cols!"
    dr.reset_envs(torch.tensor([1.0, 0.0], device=device))
    sq_c = dr.apply(sq_in)
    assert not torch.equal(sq_c[0], sq_a[0]) and torch.equal(sq_c[1], sq_a[1])

    # V10.5 Fix #2: SmoothL1 + Stage-Hashed 50% bootstrap v_obs_distill_loss (Klein-4 sym invariant!)
    v1 = torch.zeros(4, device=device, requires_grad=True)
    v2 = torch.zeros(4, device=device, requires_grad=True)
    vt = torch.full((4,), 10.0, device=device)
    # 4 symmetries of base stage g=3 -> all 4 map to same bootstrap head!
    si_k4 = torch.tensor([encode_sym_stage_idx(3, s) for s in range(4)], device=device)
    l_vobs = _v_obs_distill_loss(v1, v2, vt, stage_idx=si_k4, klein4_div=4)
    l_vobs.backward()
    assert (v1.grad.abs().sum().item() == 0.0) ^ (v2.grad.abs().sum().item() == 0.0), (
        "All 4 symmetries of one stage must route to ONE distinct bootstrap head!"
    )

    # V10.5 Fix #1: Vectorized FP32 EMA via _foreach_lerp_
    p_a = build_v10_policy("mini").to(device)
    p_ema = copy.deepcopy(p_a).float()
    with torch.no_grad():
        for pr in p_a.parameters():
            pr.add_(1.0)
    update_ema_policy(p_ema, p_a, tau=0.96)
    diff_ema = (next(p_ema.parameters()) - (next(p_a.parameters()) - 0.96)).abs().max().item()
    assert diff_ema < 1e-4, f"FP32 EMA _foreach_lerp_ mismatch: {diff_ema}"

    # DualKeySILBufferV10 (+squad_tiles, DIR_GEOM_DIMS=10) + recompute_clean_h_mem + evict_bc_excess
    sil = DualKeySILBufferV10(device=device, max_total_chunks=64, chunk_len=8, n_latents=16, d_model=224, store_dtype=torch.float32)
    ep_L = 16
    ep_obs = _make_dummy_obs(ep_L, device, include_priv=True, seed=33)
    ep_obs.pop("stage_idx")
    ep_obs["dir_bias"] = ep_obs["dir_bias"][:, 0]
    ep_act = torch.zeros((ep_L, 4), device=device, dtype=torch.long)
    ep_done = torch.zeros((ep_L,), device=device); ep_done[-1] = 1.0
    ep_ret = torch.ones((ep_L,), device=device) * 10.0
    ep_h = torch.zeros((ep_L, 16, 224), device=device)

    for si in range(5):
        sil.add_episode_chunks(1000 + si, 0, ep_obs, ep_act, ep_done, ep_ret, ep_h, global_stage_idx=si, is_bc=True, sample_weight=1.0)
    ep_obs["dir_bias"][..., 9] = 42  # non-zero failHeatmapCov to verify Hindsight Try-1 zeroes it!
    hs_obs = make_hindsight_try1_obs(ep_obs)
    assert hs_obs["events"].abs().max().item() == 0.0 and hs_obs["global"][:, 12:19].abs().max().item() == 0.0
    assert hs_obs["grid"][:, 31].abs().max().item() == 0.0
    assert int(hs_obs["dir_bias"][..., 9].max().item()) == 0, "make_hindsight_try1_obs MUST zero dir_bias[..., 9]!"
    assert int(ep_obs["dir_bias"][..., 9].min().item()) == 42, "make_hindsight_try1_obs MUST NOT mutate input dir_bias!"
    hs_h = recompute_clean_h_mem(p_a, hs_obs, 0, device, torch.float32)
    assert hs_h.shape == (ep_L, 16, 224) and torch.isfinite(hs_h).all()
    sil.add_episode_chunks(1, 0, hs_obs, ep_act, ep_done, ep_ret, hs_h, global_stage_idx=1, is_bc=False, sample_weight=0.5)
    sil.add_episode_chunks(2, 1, ep_obs, ep_act, ep_done, ep_ret, ep_h, global_stage_idx=2, is_bc=False, sample_weight=1.0)
    evicted = sil.evict_bc_excess(max_bc_frac=0.20)
    st = sil.stats()
    assert evicted > 0 and st["bc_frac"] <= 0.2001, f"BC eviction failed: evicted={evicted}, stats={st}"
    s_obs, _, _, _, _, s_w = sil.sample_batch(4, device)
    assert "squad_tiles" in s_obs and s_obs["squad_tiles"].shape == (8, 4, N_SLOTS)
    assert "priv_obs" in s_obs and s_obs["priv_obs"].shape == (8, 4, PRIV_DIM) and s_w.shape == (4,)

    # Klein-4 involution smoke check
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
    ka = torch.tensor([[1, 0, 2 * W_PAD + 3, 1], [1, 2, 5 * W_PAD + 7, 0]], device=device, dtype=torch.long)
    for sym_i in range(4):
        ko1 = apply_klein4_obs_torch(ko, sym_i, shw, tp, dp)
        ko2 = apply_klein4_obs_torch(ko1, sym_i, shw, tp, dp, stage_idx_is_sym=True)
        assert torch.equal(ko2["grid"], ko["grid"]) and torch.equal(ko2["squad_tiles"], ko["squad_tiles"])
        ka1 = apply_klein4_act_torch(ka, sym_i, tp, dp, stage_idx=ko["stage_idx"])
        ka2 = apply_klein4_act_torch(ka1, sym_i, tp, dp, stage_idx=ko["stage_idx"])
        assert torch.equal(ka2, ka)

    # GDrive /content/drive unmounted guard
    if not os.path.ismount("/content/drive"):
        with tempfile.TemporaryDirectory() as td:
            assert atomic_sync_to_gdrive(td, "/content/drive/MyDrive/mower_test", ["x.pt"]) is False
            p_res, u_res = pick_best_resume_checkpoint(td, "/content/drive/MyDrive/mower_test")
            assert p_res is None and u_res == -1

    print(
        f"  PASS: binary-safe OpStatDR, SmoothL1 stage-hash v_obs, FP32 EMA, SIL+squad_tiles+recompute_h "
        f"({evicted} evicted, bc_frac={st['bc_frac']}), Klein-4 involution, GDrive guard!",
        flush=True,
    )
    return {"sil_stats_after_evict": st}


def test_3_draft_skill_dynamic_m_and_grpo(device: torch.device) -> dict:
    print("[TEST 3] DraftSkillHeadV10 dynamic M=64/216/512, per-slot GRPO + KL-BC anchor + Try-2 h_ev/draft_perf...", flush=True)
    dh = DraftSkillHeadV10(d_model=224, n_heads=4).to(device)
    dh_ref = copy.deepcopy(dh).eval()
    for p_r in dh_ref.parameters():
        p_r.requires_grad_(False)

    for M in (64, 216, 512):
        B = 4
        h_grid0 = torch.randn((B, TILES_PAD, 224), device=device) * 0.2
        gv = torch.ones((B, TILES_PAD), device=device)
        prev = torch.rand((B, STAGE_PREVIEW_DIM), device=device)
        cf_43 = torch.randn((B, M, OP_STATIC_DIM), device=device) * 0.2
        dp_4 = torch.rand((B, M, DRAFT_PERF_DIM), device=device) * 0.5
        cv = torch.ones((B, M), device=device)
        sf = torch.randn((B, M, MAX_SKILLS, SKILL_FEAT_DIM), device=device) * 0.2
        sm = torch.zeros((B, M, MAX_SKILLS), device=device)
        sm[:, :, 0] = 1.0
        sm[:, ::2, 1] = 1.0
        sm[:, ::4, 2] = 1.0
        h_ev = torch.randn((B, N_EVENTS, 224), device=device) * 0.2
        sev = torch.ones((B, N_EVENTS), device=device)
        has_ev = torch.ones((B,), device=device)

        hc, hs, ctx = dh.encode_context_with_skills(
            h_grid0, gv, prev, cf_43, cv, sf, sm,
            h_ev=h_ev, safe_ev_valid=sev, has_ev=has_ev, draft_perf=dp_4,
        )
        assert hc.shape == (B, M, 224) and hs.shape == (B, M, MAX_SKILLS, 224)
        out = dh.draft_squad(hc, hs, ctx, cv, sm, n_slots=N_SLOTS, deterministic=False)
        op_idx, sk_idx = out["op_idx"], out["skill_idx"]
        for b in range(B):
            assert len(set(op_idx[b].tolist())) == N_SLOTS, "Duplicate operator drafted!"
            for t in range(N_SLOTS):
                assert sm[b, op_idx[b, t], sk_idx[b, t]].item() > 0.5, "Picked locked/invalid skill!"

        if M == 64:
            lp_op, lp_sk, ent_op, ent_sk, op_l, sk_l = dh.eval_draft_logp_entropy(
                hc, hs, ctx, cv, sm, op_idx, sk_idx, return_logits=True
            )
            assert lp_op.shape == (B, N_SLOTS) and lp_sk.shape == (B, N_SLOTS)
            assert ent_op.shape == (B, N_SLOTS) and ent_sk.shape == (B, N_SLOTS)
            with torch.no_grad():
                hc_r, hs_r, ctx_r = dh_ref.encode_context_with_skills(
                    h_grid0, gv, prev, cf_43, cv, sf, sm,
                    h_ev=h_ev, safe_ev_valid=sev, has_ev=has_ev, draft_perf=dp_4,
                )
                _, _, _, _, ref_op_l, ref_sk_l = dh_ref.eval_draft_logp_entropy(
                    hc_r, hs_r, ctx_r, cv, sm, op_idx, sk_idx, return_logits=True
                )
            rew = torch.tensor([12.0, 4.0, -2.0, 15.0], device=device)
            loss, metrics = grpo_draft_loss(
                lp_op, lp_sk, ent_op, ent_sk,
                lp_op.detach(), lp_sk.detach(), rew,
                group_size=4, op_ent_coef=0.002, sk_ent_coef=0.005,
                kl_draft_bc=0.03,
                op_logits=op_l, sk_logits=sk_l,
                ref_op_logits=ref_op_l, ref_sk_logits=ref_sk_l,
            )
            assert metrics["kl_bc"] < 1e-5, f"Identical ref KL should be ~0, got {metrics['kl_bc']}"
            loss.backward()
            assert torch.isfinite(loss)
            dh.zero_grad(set_to_none=True)

    print("  PASS: DraftSkillHeadV10 M=64/216/512 + Try-2 h_ev/draft_perf + Per-Slot GRPO + KL-BC verified!", flush=True)
    return {"tested_ms": [64, 216, 512], "grpo_metrics": metrics}


def test_4_export_zero_leak_and_ort_parity() -> dict:
    print("[TEST 4] export_v10_int8.py: 14-input (+squad_tiles, dir_bias u8[10]) ZERO-LEAK + U8U8 parity + dynamic-M draft...", flush=True)
    torch.manual_seed(42)
    policy = build_v10_policy("mini").cpu().eval()
    with tempfile.TemporaryDirectory() as td:
        stats = export_v10_int8(policy, td, H=10, W=14, M=64, n_parity_frames=16, export_draft=True)
    assert stats["combat_int8_u8u8"]["leaked_training_items"] == 0
    assert stats["combat_int8_u8u8"]["DequantizeLinear"] == 0
    assert stats["combat_int8_u8u8"]["big_s8_count"] == 0
    assert stats["parity_gate"]["passed"] is True
    for mk in ("M=64", "M=216", "M=512"):
        assert mk in stats["draft_dynamic_m_parity"]
    print(
        f"  PASS: combat_int8={stats['combat_int8_u8u8']['file_mb']}MB, "
        f"act5_top1={stats['parity_gate']['act5_top1']}, td_top1={stats['parity_gate']['td_top1']}, "
        f"max_kl_td={stats['parity_gate']['max_kl_td']}, leaked=0, dynamic-M={list(stats['draft_dynamic_m_parity'].keys())}!",
        flush=True,
    )
    return stats


def test_5_e2e_mini_training_smoke() -> dict:
    print("[TEST 5] 2-update V10.5 Mini E2E smoke (BC+Klein4 -> Warmup -> PPO+PingPong+Klein4+SIL -> Eval/LCB -> Draft BC/GRPO -> Stage 3)...", flush=True)
    aue_dir = os.path.abspath(os.path.join(HERE, "..", "aue"))
    stages_file = os.path.join(HERE, "extracted_stages_v8_clean.json")
    ops_file = os.path.join(HERE, "ops_v8_200.json")
    verified_file = os.path.join(HERE, "verified_v8_master.json")
    if not (os.path.exists(os.path.join(HERE, "vec_env_v10.py")) and os.path.exists(aue_dir)):
        print("  SKIP: vec_env_v10.py or aue_dir not present.", flush=True)
        return {"skipped": True}

    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        cmd = [
            sys.executable, os.path.join(HERE, "train_v10.py"),
            "--preset", "mini",
            "--aue", aue_dir,
            "--stages", stages_file,
            "--ops", ops_file,
            "--verified-copilots", verified_file,
            "--tag", "v105_smoke",
            "--out", td,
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
            "--smoke-eval-cap", "2",
            "--skip-bc-eval",
            "--co-train-draft",
            "--draft-bc-epochs", "2",
            "--draft-rl-updates", "1",
            "--stage3-updates", "2",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print("=== STDOUT ===\n" + proc.stdout[-4000:], flush=True)
            print("=== STDERR ===\n" + proc.stderr[-4000:], flush=True)
            raise RuntimeError(f"train_v10.py smoke failed with exit code {proc.returncode}")

        metrics_path = os.path.join(td, "metrics.json")
        assert os.path.exists(metrics_path), "metrics.json not created!"
        assert os.path.exists(os.path.join(td, "latest_ckpt.pt")), "latest_ckpt.pt not created!"
        assert os.path.exists(os.path.join(td, "draft_grpo_policy.pt")), "draft_grpo_policy.pt not created!"
        assert os.path.exists(os.path.join(td, "stage3_policy.pt")), "stage3_policy.pt not created!"
        metrics = json.load(open(metrics_path))
        s3_entries = [m for m in metrics if m.get("phase") == "stage3_combat_finetune"]
        assert len(s3_entries) == 1 and "final_eval" in s3_entries[0], "Stage 3 final_eval missing from metrics.json!"
        assert "eval_seen_probe16" in s3_entries[0]["final_eval"], "Stage 3 eval_seen_probe16 missing!"
        dt = round(time.time() - t0, 1)
        print(f"  PASS: V10.5 2-update E2E mini smoke (+Ping-Pong +Klein-4 +Draft BC/GRPO +Stage 3) completed in {dt}s ({len(metrics)} metric entries)!", flush=True)
        return {"elapsed_s": dt, "n_metric_entries": len(metrics), "tail_stdout": proc.stdout.splitlines()[-10:]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-e2e", action="store_true")
    p.add_argument("--report", default=os.path.join(HERE, "smoke_test_v10_report.json"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== V10 SMOKE TEST SUITE (device={device}) ===", flush=True)
    report = {
        "device": str(device),
        "test_1_model_apc": test_1_model_forward_backward_and_apc(device),
        "test_2_aux_dr_sil_gdrive": test_2_aux_targets_opstat_dr_sil_gdrive(device),
        "test_3_draft_dynamic_m_grpo": test_3_draft_skill_dynamic_m_and_grpo(device),
        "test_4_export_zero_leak_parity": test_4_export_zero_leak_and_ort_parity(),
    }
    if not args.skip_e2e:
        report["test_5_e2e_mini_smoke"] = test_5_e2e_mini_training_smoke()

    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== ALL V10 SMOKE TESTS PASSED! Report saved to {args.report} ===", flush=True)


if __name__ == "__main__":
    main()
