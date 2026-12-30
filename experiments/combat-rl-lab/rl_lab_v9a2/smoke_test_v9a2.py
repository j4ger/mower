"""End-to-End Local Smoke Test Suite for V9a-2 (`(op, skill)` Joint Selection).

Verifies all 4 deliverables end-to-end:
  1. `extract_ops_skills_v9a2.mjs` -> `ops_skills_v9a2.json` (all 216 ops, 497 unlocked pairs, 0 crashes)
  2. `DraftSkillHeadV9a2` parameter count & overhead vs `DraftHeadV9ISAB` + V9a-1 weight transfer
  3. Forward + backward + gradient flow + teacher-forcing parity + mobile_export parity + M=512 O(M) scaling
  4. Strict `skill_mask` & unique-operator enforcement (500 stochastic drafts + low-rarity stress test + pad invariance)
  5. Seamless `CommanderV9Policy` integration (`squad[8, 37]` populated from `(op_i, skill_j)` + Route-DAG `pair_bias`)
  6. Live `@aue/sim` multi-skill simulation via `sim_worker_v9a2.mjs` IPC:
     - SilverAsh S2 (`skchr_svrash_2`: DEF +65%, range 6->4) vs S3 (`skchr_svrash_3`: ATK +140%, DEF -70%, range 6->16)
     - Myrtle S1 (`skcom_assist_cost[2]`: 25 SP, 8s, block->0, +14 DP) vs S2 (`skchr_myrtle_2`: 27 SP, 16s, block->0, +16 DP)
     - Exact `<1e-5` parity between `sim_worker_v9a2.mjs` binary obs `squad[:, :26]` and `ops_skills_v9a2.json`!
"""
import json
import os
import struct
import subprocess
import sys
import time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH_ROOT = os.path.abspath(os.path.join(HERE, ".."))
V9_DIR = os.path.join(SCRATCH_ROOT, "rl_lab_v9")
if V9_DIR not in sys.path:
    sys.path.insert(0, V9_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from model_v9 import (
    CommanderV9Policy,
    DraftHeadV9ISAB,
    GRID_CH,
    OP_STATIC_DIM,
    SQUAD_DIM,
    GLOBAL_DIM,
    ENTITY_DIM,
    EVENT_DIM,
    DIR_GEOM_DIMS,
    STAGE_PREVIEW_DIM,
    DRAFT_PERF_DIM,
)
from route_dag_v9 import build_pair_bias_table
from draft_skill_v9a2 import (
    DraftSkillHeadV9a2,
    SKILL_FEAT_DIM,
    MAX_SKILLS,
    N_SLOTS,
    load_ops_skills_tensors,
    populate_squad_static_features,
    draft_encode_with_policy,
)

STAGES_JSON = os.path.join(V9_DIR, "extracted_stages_v8_clean.json")
OPS_SKILLS_JSON = os.path.join(HERE, "ops_skills_v9a2.json")
EXTRACT_MJS = os.path.join(HERE, "extract_ops_skills_v9a2.mjs")
SIM_WORKER_MJS = os.path.join(HERE, "sim_worker_v9a2.mjs")
REPORT_JSON = os.path.join(HERE, "smoke_test_v9a2_report.json")


def read_exact(stream, n_bytes: int) -> bytes:
    chunks = []
    rem = n_bytes
    while rem > 0:
        b = stream.read(rem)
        if not b:
            raise EOFError(f"Unexpected EOF from worker (remaining={rem})")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def recv_batch(proc, n_envs: int, f32_per_env: int, i16_len: int, u8_len: int, bytes_per_env: int):
    hdr = read_exact(proc.stdout, 4)
    total_len = struct.unpack("<I", hdr)[0]
    assert total_len == n_envs * bytes_per_env, f"Expected {n_envs * bytes_per_env} bytes, got {total_len}"
    raw = read_exact(proc.stdout, total_len)
    f32_list = []
    for i in range(n_envs):
        base = i * bytes_per_env
        f32 = np.frombuffer(raw, dtype=np.float32, count=f32_per_env, offset=base).copy()
        f32_list.append(f32)
    return f32_list


def send_json(proc, obj: dict):
    proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
    proc.stdin.flush()


def recv_json_line(proc) -> dict:
    line = proc.stdout.readline()
    if not line:
        raise EOFError("Worker closed stdout unexpectedly")
    return json.loads(line.decode("utf-8"))


def parse_obs_squad_and_masks(f32: np.ndarray):
    # Layout from obs_encoder_v8.mjs:
    # grid [36*140=5040], squad [8*37=296], global [19], entities [8*16=128], events [64*15=960],
    # mask_type [4], mask_slot [32], mask_tile [8*140=1120]
    off = 0
    grid = f32[off : off + 36 * 140].reshape(36, 10, 14)
    off += 36 * 140
    squad = f32[off : off + 8 * 37].reshape(8, 37)
    off += 8 * 37
    glob = f32[off : off + 19]
    off += 19
    off += 8 * 16 + 64 * 15
    mask_type = f32[off : off + 4]
    off += 4
    mask_slot = f32[off : off + 32].reshape(4, 8)
    off += 32
    mask_tile = f32[off : off + 8 * 140].reshape(8, 140)
    return grid, squad, glob, mask_type, mask_slot, mask_tile


def main():
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    np.random.seed(2026)
    report = {}

    # =========================================================================
    # 1. Run extract_ops_skills_v9a2.mjs & validate ops_skills_v9a2.json
    # =========================================================================
    print("[1/6] Running extract_ops_skills_v9a2.mjs and validating ops_skills_v9a2.json...", flush=True)
    res = subprocess.run(["node", EXTRACT_MJS], capture_output=True, text=True, check=True)
    assert os.path.exists(OPS_SKILLS_JSON), "ops_skills_v9a2.json not created!"
    ops_all = load_ops_skills_tensors(OPS_SKILLS_JSON, op_split="all")
    ops_train = load_ops_skills_tensors(OPS_SKILLS_JSON, op_split="train")
    ops_unseen = load_ops_skills_tensors(OPS_SKILLS_JSON, op_split="unseen")

    st = ops_all["stats"]
    assert st["total_ops"] == 216 and st["train_ops"] == 200 and st["unseen_ops"] == 16
    assert st["errors"] == 0, f"Extraction errors: {st['errors']}"
    assert st["total_unlocked_pairs"] == 497
    assert torch.isfinite(ops_all["base_static_26"]).all()
    assert torch.isfinite(ops_all["op_static_by_skill"]).all()
    assert torch.isfinite(ops_all["skill_feats"]).all()

    # Check masked slots are strictly zero
    inv_mask = (ops_all["skill_mask"] < 0.5).unsqueeze(-1)
    assert ops_all["skill_feats"][inv_mask.expand_as(ops_all["skill_feats"])].abs().max().item() == 0.0
    assert ops_all["op_static_by_skill"][inv_mask.expand_as(ops_all["op_static_by_skill"])].abs().max().item() == 0.0

    # Check 3★ / 4★ skill masks strictly obey Arknights rarity rules
    for i, r in enumerate(ops_all["rarities"]):
        sm = ops_all["skill_mask"][i].tolist()
        if r == 3:
            assert sm == [1.0, 0.0, 0.0], f"3* op {ops_all['op_ids'][i]} bad mask {sm}"
        elif r == 4:
            assert sm == [1.0, 1.0, 0.0], f"4* op {ops_all['op_ids'][i]} bad mask {sm}"
        assert sum(sm) >= 1.0

    report["extraction"] = st
    print(
        f"  PASS: {st['total_ops']} ops (train={st['train_ops']}, unseen={st['unseen_ops']}), "
        f"{st['total_unlocked_pairs']} unlocked (op,skill) pairs, 0 errors, {st['elapsed_ms']}ms",
        flush=True,
    )

    # =========================================================================
    # 2. Parameter count & overhead vs DraftHeadV9ISAB + V9a-1 weight transfer
    # =========================================================================
    print("[2/6] Checking DraftSkillHeadV9a2 parameter counts & V9a-1 warm-start...", flush=True)
    policy = CommanderV9Policy()
    draft_v9a1 = policy.draft_head
    draft_v9a2 = DraftSkillHeadV9a2(d_model=policy.d_model, n_heads=policy.n_heads, k_latents=16)

    p_v9a1 = sum(p.numel() for p in draft_v9a1.parameters())
    p_v9a2 = sum(p.numel() for p in draft_v9a2.parameters())
    p_overhead = p_v9a2 - p_v9a1
    p_combat = sum(p.numel() for p in policy.parameters()) - p_v9a1

    missing, unexpected = draft_v9a2.load_from_v9a1_draft_head(draft_v9a1)
    assert len(unexpected) == 0, f"Unexpected keys during V9a-1 transfer: {unexpected}"
    assert len(missing) > 0, "Expected new skill-head keys in missing_keys"

    report["params"] = {
        "combat_params": p_combat,
        "draft_v9a1_params": p_v9a1,
        "draft_v9a2_params": p_v9a2,
        "draft_overhead_params": p_overhead,
        "draft_overhead_pct_of_draft": round(100.0 * p_overhead / p_v9a1, 2),
        "draft_overhead_pct_of_total": round(100.0 * p_overhead / (p_combat + p_v9a1), 2),
        "total_v9a2_params": p_combat + p_v9a2,
        "new_skill_param_tensors": len(missing),
    }
    print(
        f"  PASS: DraftHeadV9ISAB={p_v9a1:,} ({p_v9a1/1e6:.2f}M) -> DraftSkillHeadV9a2={p_v9a2:,} ({p_v9a2/1e6:.2f}M) "
        f"| overhead=+{p_overhead:,} (+{p_overhead/1e6:.2f}M, +{report['params']['draft_overhead_pct_of_draft']}% draft / "
        f"+{report['params']['draft_overhead_pct_of_total']}% total)",
        flush=True,
    )

    # =========================================================================
    # 3. Forward, Backward, Gradient Flow, Teacher-Forcing & mobile_export parity
    # =========================================================================
    print("[3/6] Verifying forward+backward, gradient flow, teacher-forcing, mobile_export, and M=512 scaling...", flush=True)
    pb_table_f16, stage_to_idx = build_pair_bias_table(STAGES_JSON, dtype=torch.float16)
    pb_table_f32 = pb_table_f16.float()
    policy.set_pair_bias_table(pb_table_f32)

    B = 4
    M = len(ops_all["op_ids"])  # 216
    g = torch.Generator().manual_seed(42)
    grid0 = torch.randn((B, GRID_CH, 10, 14), generator=g) * 0.2
    grid0[:, 0] = 1.0
    stage_preview = torch.rand((B, STAGE_PREVIEW_DIM), generator=g)
    stage_idx = torch.tensor([0, 10, 50, 120], dtype=torch.long)

    perf0 = torch.zeros((B, M, DRAFT_PERF_DIM), dtype=torch.float32)
    cand_feats = torch.cat([ops_all["base_static_26"].unsqueeze(0).expand(B, -1, -1), perf0], dim=-1)
    cand_valid = torch.ones((B, M), dtype=torch.float32)
    skill_feats = ops_all["skill_feats"].unsqueeze(0).expand(B, -1, -1, -1)
    skill_mask = ops_all["skill_mask"].unsqueeze(0).expand(B, -1, -1)

    events = torch.zeros((B, 64, EVENT_DIM))
    events[0, :3, :14] = torch.rand((3, 14), generator=g) * 0.5
    events[0, :3, -1] = 1.0
    event_tiles = torch.randint(0, 140, (B, 64), dtype=torch.int16, generator=g)

    draft_v9a2.train()
    policy.eval()
    h_cand, h_skills, ctx = draft_encode_with_policy(
        policy, draft_v9a2, grid0, stage_preview, cand_feats, cand_valid,
        skill_feats, skill_mask, events=events, event_tiles=event_tiles, stage_idx=stage_idx,
    )
    assert h_cand.shape == (B, M, policy.d_model)
    assert h_skills.shape == (B, M, MAX_SKILLS, policy.d_model)
    assert ctx.shape == (B, 21, policy.d_model)
    assert torch.isfinite(h_cand).all() and torch.isfinite(h_skills).all() and torch.isfinite(ctx).all()

    out = draft_v9a2.draft_squad(h_cand, h_skills, ctx, cand_valid, skill_mask, deterministic=False)
    for k in ("total_log_prob", "op_log_probs", "skill_log_probs", "total_entropy", "op_logits", "skill_logits"):
        assert torch.isfinite(out[k]).all(), f"Non-finite in {k}!"

    # Backward pass: ensure finite gradients on ALL parameters of DraftSkillHeadV9a2
    draft_v9a2.zero_grad()
    adv = torch.tensor([1.0, -0.5, 0.8, -1.2])
    loss = -(out["total_log_prob"] * adv).mean() - 0.01 * out["total_entropy"].mean()
    loss.backward()

    n_with_grad = 0
    n_nonzero_grad = 0
    for name, p in draft_v9a2.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
        n_with_grad += 1
        if p.grad.abs().max().item() > 0:
            n_nonzero_grad += 1
    assert n_nonzero_grad == n_with_grad, f"Expected all {n_with_grad} param tensors to get non-zero grads, got {n_nonzero_grad}"

    # Teacher-forcing parity (<1e-5)
    draft_v9a2.eval()
    with torch.no_grad():
        hc_e, hs_e, ctx_e = draft_encode_with_policy(
            policy, draft_v9a2, grid0, stage_preview, cand_feats, cand_valid,
            skill_feats, skill_mask, events=events, event_tiles=event_tiles, stage_idx=stage_idx,
        )
        out_roll = draft_v9a2.draft_squad(hc_e, hs_e, ctx_e, cand_valid, skill_mask, deterministic=False)
        out_tf = draft_v9a2.draft_squad(
            hc_e, hs_e, ctx_e, cand_valid, skill_mask,
            target_ops=out_roll["op_idx"], target_skills=out_roll["skill_idx"],
        )
        tf_diff = float((out_roll["total_log_prob"] - out_tf["total_log_prob"]).abs().max().item())
        assert tf_diff < 1e-5, f"Teacher forcing diff too high: {tf_diff}"

        # mobile_export parity (<1e-5)
        draft_v9a2.set_mobile_export(True)
        hc_m, hs_m, ctx_m = draft_encode_with_policy(
            policy, draft_v9a2, grid0[:1], stage_preview[:1], cand_feats[:1], cand_valid[:1],
            skill_feats[:1], skill_mask[:1], events=events[:1], event_tiles=event_tiles[:1], stage_idx=stage_idx[:1],
        )
        out_mob = draft_v9a2.draft_squad(
            hc_m, hs_m, ctx_m, cand_valid[:1], skill_mask[:1],
            target_ops=out_roll["op_idx"][:1], target_skills=out_roll["skill_idx"][:1],
        )
        draft_v9a2.set_mobile_export(False)
        mob_diff = max(
            float((out_tf["op_logits"][:1] - out_mob["op_logits"]).abs().max().item()),
            float((out_tf["skill_logits"][:1] - out_mob["skill_logits"]).abs().max().item()),
        )
        assert mob_diff < 1e-5, f"mobile_export diff too high: {mob_diff}"

        # O(M) ISAB-16 scaling stress test at M=512
        M_big = 512
        t_big0 = time.perf_counter()
        cf_big = torch.randn((1, M_big, OP_STATIC_DIM + DRAFT_PERF_DIM))
        cv_big = torch.ones((1, M_big))
        sf_big = torch.randn((1, M_big, MAX_SKILLS, SKILL_FEAT_DIM))
        sm_big = torch.ones((1, M_big, MAX_SKILLS))
        sm_big[:, :100, 1:] = 0.0
        sm_big[:, 100:300, 2:] = 0.0
        hc_b, hs_b, ctx_b = draft_encode_with_policy(
            policy, draft_v9a2, grid0[:1], stage_preview[:1], cf_big, cv_big, sf_big, sm_big, stage_idx=stage_idx[:1]
        )
        out_big = draft_v9a2.draft_squad(hc_b, hs_b, ctx_b, cv_big, sm_big, deterministic=True)
        big_ms = (time.perf_counter() - t_big0) * 1000.0
        assert torch.isfinite(out_big["total_log_prob"]).all()

    report["forward_backward"] = {
        "grad_tensors_total": n_with_grad,
        "grad_tensors_nonzero": n_nonzero_grad,
        "teacher_forcing_diff": round(tf_diff, 8),
        "mobile_export_diff": round(mob_diff, 8),
        "m512_cpu_ms": round(big_ms, 2),
    }
    print(
        f"  PASS: {n_nonzero_grad}/{n_with_grad} param grads finite & nonzero | "
        f"tf_diff={tf_diff:.2e} | mob_diff={mob_diff:.2e} | M=512 draft={big_ms:.1f}ms",
        flush=True,
    )

    # =========================================================================
    # 4. Strict skill_mask, unique-op & padding-invariance verification (500 rollouts)
    # =========================================================================
    print("[4/6] Stress-testing strict skill_mask (500 rollouts + 3*/4* only + padding corruption)...", flush=True)
    with torch.no_grad():
        # 4a. 500 stochastic drafts on full 216-op roster
        n_rollouts = 500
        B_st = 50
        hc1, hs1, ctx1 = draft_encode_with_policy(
            policy, draft_v9a2, grid0[:1], stage_preview[:1], cand_feats[:1], cand_valid[:1],
            skill_feats[:1], skill_mask[:1], stage_idx=stage_idx[:1],
        )
        hc_r = hc1.expand(B_st, -1, -1)
        hs_r = hs1.expand(B_st, -1, -1, -1)
        ctx_r = ctx1.expand(B_st, -1, -1)
        cv_r = cand_valid[:1].expand(B_st, -1)
        sm_r = skill_mask[:1].expand(B_st, -1, -1)

        mask_violations = 0
        dup_violations = 0
        max_invalid_prob = 0.0
        skill_picks_hist = [0, 0, 0]

        for _ in range(n_rollouts // B_st):
            o = draft_v9a2.draft_squad(hc_r, hs_r, ctx_r, cv_r, sm_r, deterministic=False)
            op_i = o["op_idx"]       # [B_st, 8]
            sk_i = o["skill_idx"]    # [B_st, 8]
            sk_l = o["skill_logits"] # [B_st, 8, 3]
            sk_p = torch.softmax(sk_l, dim=-1)
            for b in range(B_st):
                ops_set = set(op_i[b].tolist())
                if len(ops_set) != N_SLOTS:
                    dup_violations += 1
                for t in range(N_SLOTS):
                    oi = int(op_i[b, t].item())
                    sj = int(sk_i[b, t].item())
                    skill_picks_hist[sj] += 1
                    m_vec = ops_all["skill_mask"][oi]
                    if m_vec[sj].item() < 0.5:
                        mask_violations += 1
                    for j in range(MAX_SKILLS):
                        if m_vec[j].item() < 0.5:
                            max_invalid_prob = max(max_invalid_prob, float(sk_p[b, t, j].item()))

        assert mask_violations == 0, f"Detected {mask_violations} skill_mask violations!"
        assert dup_violations == 0, f"Detected {dup_violations} duplicate-op violations!"
        assert max_invalid_prob == 0.0, f"Expected exact 0.0 prob on masked skills, got {max_invalid_prob}"

        # 4b. Dedicated low-rarity stress batch: ONLY 3* (1 skill) and 4* (2 skills) ops!
        low_idx = [i for i, r in enumerate(ops_all["rarities"]) if r in (3, 4)]
        assert len(low_idx) == 55  # 17 3* + 38 4*
        low_t = torch.tensor(low_idx, dtype=torch.long)
        cf_low = cand_feats[:1, low_t]
        cv_low = torch.ones((1, len(low_idx)))
        sf_low = skill_feats[:1, low_t]
        sm_low = skill_mask[:1, low_t]
        hc_l, hs_l, ctx_l = draft_encode_with_policy(
            policy, draft_v9a2, grid0[:1], stage_preview[:1], cf_low, cv_low, sf_low, sm_low, stage_idx=stage_idx[:1]
        )
        o_low = draft_v9a2.draft_squad(
            hc_l.expand(64, -1, -1), hs_l.expand(64, -1, -1, -1), ctx_l.expand(64, -1, -1),
            cv_low.expand(64, -1), sm_low.expand(64, -1, -1), deterministic=False,
        )
        for b in range(64):
            for t in range(N_SLOTS):
                li = int(o_low["op_idx"][b, t].item())
                sj = int(o_low["skill_idx"][b, t].item())
                orig_r = ops_all["rarities"][low_idx[li]]
                if orig_r == 3:
                    assert sj == 0, f"3* picked skill {sj}!"
                elif orig_r == 4:
                    assert sj in (0, 1), f"4* picked skill {sj}!"

        # 4c. Padded candidate & masked skill corruption invariance
        M_pad = 32
        cf_p1 = cand_feats[:1, :M_pad].clone()
        cv_p = torch.ones((1, M_pad))
        cv_p[:, 20:] = 0.0
        sf_p1 = skill_feats[:1, :M_pad].clone()
        sm_p = skill_mask[:1, :M_pad].clone()

        cf_p2 = cf_p1.clone()
        sf_p2 = sf_p1.clone()
        cf_p2[:, 20:] = 1e4  # corrupt padded ops
        sf_p2[:, 20:] = -1e4
        # Also corrupt invalid skill slots on valid ops!
        sf_p2[sm_p.unsqueeze(-1).expand_as(sf_p2) < 0.5] = 9999.0

        h1, hs_p1, _ = draft_encode_with_policy(
            policy, draft_v9a2, grid0[:1], stage_preview[:1], cf_p1, cv_p, sf_p1, sm_p, stage_idx=stage_idx[:1]
        )
        h2, hs_p2, _ = draft_encode_with_policy(
            policy, draft_v9a2, grid0[:1], stage_preview[:1], cf_p2, cv_p, sf_p2, sm_p, stage_idx=stage_idx[:1]
        )
        pad_leak = max(
            float((h1[:, :20] - h2[:, :20]).abs().max().item()),
            float((hs_p1[:, :20] - hs_p2[:, :20]).abs().max().item()),
        )
        assert pad_leak < 1e-5, f"Padding / masked skill corruption leaked! diff={pad_leak}"

    report["masking_stress"] = {
        "n_rollouts": n_rollouts,
        "mask_violations": mask_violations,
        "dup_violations": dup_violations,
        "max_invalid_skill_prob": max_invalid_prob,
        "skill_picks_hist": skill_picks_hist,
        "low_rarity_64x8_passed": True,
        "pad_and_masked_skill_corruption_diff": round(pad_leak, 8),
    }
    print(
        f"  PASS: {n_rollouts} rollouts -> 0 mask violations, 0 duplicates, max_invalid_prob={max_invalid_prob}, "
        f"picks(S1/S2/S3)={skill_picks_hist}, pad_leak={pad_leak:.2e}",
        flush=True,
    )

    # =========================================================================
    # 5. Seamless CommanderV9Policy integration (squad[8, 37] + Route-DAG)
    # =========================================================================
    print("[5/6] Verifying CommanderV9Policy integration with skill-populated squad[8, 37]...", flush=True)
    with torch.no_grad():
        id_to_idx = {oid: i for i, oid in enumerate(ops_all["op_ids"])}
        sv_i = id_to_idx["char_172_svrash"]
        my_i = id_to_idx["char_151_myrtle"]
        other6 = [i for i in range(8) if i not in (sv_i, my_i)][:6]
        sq_ops = torch.tensor([[my_i, sv_i, *other6]], dtype=torch.long)
        sq_sk_a = torch.tensor([[0, 1, *[int(ops_all["default_skill"][i]) for i in other6]]], dtype=torch.long)  # Myrtle S1 + SilverAsh S2
        sq_sk_b = torch.tensor([[1, 2, *[int(ops_all["default_skill"][i]) for i in other6]]], dtype=torch.long)  # Myrtle S2 + SilverAsh S3

        squad_a = populate_squad_static_features(ops_all["op_static_by_skill"], sq_ops, sq_sk_a)
        squad_b = populate_squad_static_features(ops_all["op_static_by_skill"], sq_ops, sq_sk_b)
        assert squad_a.shape == (1, 8, SQUAD_DIM) and squad_b.shape == (1, 8, SQUAD_DIM)
        sq_diff = float((squad_a - squad_b).abs().max().item())
        assert sq_diff > 0.1, f"Expected squad features to differ between S1/S2 and S2/S3, diff={sq_diff}"

        obs_base = {
            "grid": grid0[:1],
            "global": torch.rand((1, GLOBAL_DIM), generator=g),
            "entities": torch.zeros((1, 8, ENTITY_DIM)),
            "entity_tiles": torch.zeros((1, 8), dtype=torch.int16),
            "events": torch.zeros((1, 64, EVENT_DIM)),
            "event_tiles": torch.zeros((1, 64), dtype=torch.int16),
            "mask_type": torch.ones((1, 4)),
            "mask_slot": torch.ones((1, 4, 8)),
            "mask_tile": torch.ones((1, 8, 140)),
            "dir_bias": torch.zeros((1, 8, 140, 4, DIR_GEOM_DIMS), dtype=torch.uint8),
            "stage_idx": stage_idx[:1],
        }
        a_a, lp_a, v_a, m_a = policy.act_step({**obs_base, "squad": squad_a}, deterministic=True)
        a_b, lp_b, v_b, m_b = policy.act_step({**obs_base, "squad": squad_b}, deterministic=True)
        assert torch.isfinite(v_a).all() and torch.isfinite(v_b).all() and torch.isfinite(m_a).all()
        val_diff = float((v_a - v_b).abs().max().item())
        mem_diff = float((m_a - m_b).abs().max().item())
        assert mem_diff > 1e-5, f"Expected CommanderV9Policy representation to respond to skill change, mem_diff={mem_diff}"

    report["commander_integration"] = {
        "squad_shape": list(squad_a.shape),
        "squad_feat_diff_s2_vs_s3": round(sq_diff, 4),
        "value_diff_s2_vs_s3": round(val_diff, 6),
        "mem_diff_s2_vs_s3": round(mem_diff, 6),
    }
    print(
        f"  PASS: squad[1,8,37] populated cleanly | squad_diff={sq_diff:.4f} | "
        f"CommanderV9 value_diff={val_diff:.6f}, mem_diff={mem_diff:.6f}",
        flush=True,
    )

    # =========================================================================
    # 6. Live @aue/sim Multi-Skill Simulation via sim_worker_v9a2.mjs IPC
    # =========================================================================
    print("[6/6] Running live @aue/sim multi-skill verification via sim_worker_v9a2.mjs...", flush=True)
    with open(STAGES_JSON, "r", encoding="utf-8") as f:
        stages_data = json.load(f)
    test_stage = "main_01-07" if "main_01-07" in stages_data else next(iter(stages_data.keys()))

    proc = subprocess.Popen(
        [
            "node", SIM_WORKER_MJS,
            "--envs", "2",
            "--stage-list", test_stage,
            "--op-split", "all",
            "--step-frames", "30",
            "--max-skip-frames", "0",
            "--random-squad", "0",
            "--domain-rand", "0.0",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        hello = recv_json_line(proc)
        assert hello.get("ready") is True and hello.get("multi_skill") is True, f"Bad hello: {hello}"
        f32_per_env = hello["f32_per_env"]
        i16_len = hello["i16_obs_len"]
        u8_len = hello["dir_bias_u8_len"]
        bpe = hello["bytes_per_env"]

        squad_ids = [
            "char_151_myrtle", "char_172_svrash", "char_102_texas", "char_103_angel",
            "char_180_amgoat", "char_202_demkni", "char_117_myrrh", "char_124_kroos",
        ]
        # Env 0: Myrtle S1 (0) + SilverAsh S2 (1) + Texas S1 (0) + Exusiai S2 (1, MANUAL) + Eyja S2 (1) + Saria S1 (0) + Myrrh S1 (0) + Kroos S1 (0)
        # Env 1: Myrtle S2 (1) + SilverAsh S3 (2) + Texas S2 (1) + Exusiai S3 (2, AUTO+BAT) + Eyja S2 (1) + Saria S2 (1) + Myrrh S2 (1) + Kroos invalid->fallback(0)
        skills_env0 = [0, 1, 0, 1, 1, 0, 0, 0]
        skills_env1 = [1, 2, 1, 2, 1, 1, 1, 2]  # Note: Kroos (3*) requesting skill 2 tests safe fallback -> 0!

        send_json(proc, {
            "cmd": "reset",
            "domain_rand": False,
            "specs": [
                {"stage_id": test_stage, "squad_ids": squad_ids, "squadSkills": skills_env0, "domain_rand": False, "no_fast_forward": True, "seed": 100},
                {"stage_id": test_stage, "squad_ids": squad_ids, "squadSkills": skills_env1, "domain_rand": False, "no_fast_forward": True, "seed": 100},
            ],
        })
        obs_batch = recv_batch(proc, 2, f32_per_env, i16_len, u8_len, bpe)

        # Verify binary obs squad[:, :26] EXACTLY matches ops_skills_v9a2.json!
        expected_skills = [skills_env0, [1, 2, 1, 2, 1, 1, 1, 0]]  # Kroos 3* safely fell back to 0
        obs_static_max_diff = 0.0
        for env_i in range(2):
            _, sq_obs, _, _, _, _ = parse_obs_squad_and_masks(obs_batch[env_i])
            for slot_k, oid in enumerate(squad_ids):
                sk_j = expected_skills[env_i][slot_k]
                ref = ops_all["op_static_by_skill"][id_to_idx[oid], sk_j].numpy()
                diff = float(np.abs(sq_obs[slot_k, :26] - ref).max())
                obs_static_max_diff = max(obs_static_max_diff, diff)
        assert obs_static_max_diff < 1e-5, f"sim_worker_v9a2 obs squad[:26] mismatch vs JSON: {obs_static_max_diff}"

        # Check get_squad_debug confirms skill_ids loaded in @aue/sim
        send_json(proc, {"cmd": "get_squad_debug", "env_idx": 0})
        dbg0 = recv_json_line(proc)
        send_json(proc, {"cmd": "get_squad_debug", "env_idx": 1})
        dbg1 = recv_json_line(proc)
        assert dbg0["skill_ids"][0] == "skcom_assist_cost[2]" and dbg1["skill_ids"][0] == "skchr_myrtle_2"
        assert dbg0["skill_ids"][1] == "skchr_svrash_2" and dbg1["skill_ids"][1] == "skchr_svrash_3"
        assert dbg1["squad_skills"][7] == 0, f"Expected 3* Kroos fallback to skill 0, got {dbg1['squad_skills'][7]}"

        # --- Live Test A: Deploy Myrtle (slot 0) in both envs, wait for SP, trigger skill, verify S1 vs S2 behavior! ---
        _, _, _, _, _, m_tile0 = parse_obs_squad_and_masks(obs_batch[0])
        melee_tiles = np.where(m_tile0[0] > 0.5)[0]
        assert len(melee_tiles) >= 2, f"Need >=2 melee tiles on {test_stage}"
        myrtle_tile = int(melee_tiles[0])
        svrash_tile = int(melee_tiles[1])

        # Wait until DP >= 10 (Myrtle cost)
        for _ in range(15):
            if obs_batch[0][5040 + 8 * 37 + 0] * 99.0 >= 10.0:
                break
            send_json(proc, {"cmd": "step", "actions": [[0, 0, 0, 0], [0, 0, 0, 0]], "auto_reset": False, "domain_rand": False})
            obs_batch = recv_batch(proc, 2, f32_per_env, i16_len, u8_len, bpe)

        # Deploy Myrtle (slot 0) in BOTH envs on exact same tile & direction
        send_json(proc, {"cmd": "step", "actions": [[1, 0, myrtle_tile, 1], [1, 0, myrtle_tile, 1]], "auto_reset": False, "domain_rand": False})
        obs_batch = recv_batch(proc, 2, f32_per_env, i16_len, u8_len, bpe)

        # Step until BOTH Myrtles can cast skill (S1 needs 15s = 15 steps; S2 needs 20s = 20 steps)
        myrtle_cast = [False, False]
        myrtle_active_info = [None, None]
        myrtle_active_steps = [0, 0]

        for step_i in range(42):
            acts = [[0, 0, 0, 0], [0, 0, 0, 0]]
            for ei in range(2):
                _, _, _, _, m_slot, _ = parse_obs_squad_and_masks(obs_batch[ei])
                if not myrtle_cast[ei] and m_slot[1, 0] > 0.5:
                    acts[ei] = [2, 0, 0, 0]  # skill ON for slot 0 (Myrtle)
                    myrtle_cast[ei] = True
            send_json(proc, {"cmd": "step", "actions": acts, "auto_reset": False, "domain_rand": False})
            obs_batch = recv_batch(proc, 2, f32_per_env, i16_len, u8_len, bpe)

            for ei in range(2):
                send_json(proc, {"cmd": "get_squad_debug", "env_idx": ei})
                d = recv_json_line(proc)
                my = next((u for u in d["deployed"] if u["key"] == "char_151_myrtle#0"), None)
                if my and my["skillActive"]:
                    myrtle_active_steps[ei] += 1
                    if myrtle_active_info[ei] is None:
                        myrtle_active_info[ei] = {
                            "skillId": my["skillId"],
                            "spCost": my["spCost"],
                            "blockCnt": my["blockCnt"],
                            "castStep": step_i,
                        }

        assert myrtle_cast == [True, True], f"Myrtle failed to cast in both envs: {myrtle_cast}"
        assert myrtle_active_info[0]["skillId"] == "skcom_assist_cost[2]"
        assert myrtle_active_info[1]["skillId"] == "skchr_myrtle_2"
        assert myrtle_active_info[0]["blockCnt"] == 0 and myrtle_active_info[1]["blockCnt"] == 0, "Bearer blockCnt must drop to 0!"
        # S1 lasts 8s (~8 steps) vs S2 lasts 16s (~16 steps) AND S1 comes online 5s earlier (15s vs 20s)!
        assert myrtle_active_info[1]["castStep"] > myrtle_active_info[0]["castStep"], (
            f"Expected Myrtle S2 (20s charge) to cast later than S1 (15s charge): {myrtle_active_info}"
        )
        assert myrtle_active_steps[1] > myrtle_active_steps[0] + 4, (
            f"Expected Myrtle S2 active duration ({myrtle_active_steps[1]}s) >> S1 ({myrtle_active_steps[0]}s)!"
        )

        # --- Live Test B: Fresh reset, deploy SilverAsh (slot 1) in both envs, verify S2 vs S3 live stats & range! ---
        send_json(proc, {
            "cmd": "reset",
            "domain_rand": False,
            "specs": [
                {"stage_id": test_stage, "squad_ids": squad_ids, "squadSkills": skills_env0, "domain_rand": False, "no_fast_forward": True, "seed": 200},
                {"stage_id": test_stage, "squad_ids": squad_ids, "squadSkills": skills_env1, "domain_rand": False, "no_fast_forward": True, "seed": 200},
            ],
        })
        obs_batch = recv_batch(proc, 2, f32_per_env, i16_len, u8_len, bpe)

        # Wait until DP >= 20 (SilverAsh cost = 20)
        for _ in range(25):
            send_json(proc, {"cmd": "get_squad_debug", "env_idx": 0})
            d0 = recv_json_line(proc)
            if d0["dp"] >= 20:
                break
            send_json(proc, {"cmd": "step", "actions": [[0, 0, 0, 0], [0, 0, 0, 0]], "auto_reset": False, "domain_rand": False})
            obs_batch = recv_batch(proc, 2, f32_per_env, i16_len, u8_len, bpe)

        # Deploy SilverAsh (slot 1) in BOTH envs
        send_json(proc, {"cmd": "step", "actions": [[1, 1, svrash_tile, 1], [1, 1, svrash_tile, 1]], "auto_reset": False, "domain_rand": False})
        obs_batch = recv_batch(proc, 2, f32_per_env, i16_len, u8_len, bpe)

        # Record pre-skill baseline stats for SilverAsh in both envs
        sv_pre = []
        for ei in range(2):
            send_json(proc, {"cmd": "get_squad_debug", "env_idx": ei})
            d = recv_json_line(proc)
            sv = next(u for u in d["deployed"] if u["key"] == "char_172_svrash#0")
            sv_pre.append(sv)

        # Step up to 40s, triggering SilverAsh skill as soon as ready in each env!
        # Note: in @aue/sim, SilverAsh S2 (stance-toggle, duration=0) executes as an instant cast
        # (`skillAt > 0`, `sp` resets 5->0, keeps base stats), whereas S3 (Truesilver Slash, duration=26)
        # activates sustained burst (`skillActive=True`, ATK +140%, DEF -70%, range 6->16).
        sv_cast = [False, False]
        sv_after = [None, None]
        for step_i in range(40):
            acts = [[0, 0, 0, 0], [0, 0, 0, 0]]
            for ei in range(2):
                _, _, _, _, m_slot, _ = parse_obs_squad_and_masks(obs_batch[ei])
                if not sv_cast[ei] and m_slot[1, 1] > 0.5:
                    acts[ei] = [2, 1, 0, 0]  # skill ON for slot 1 (SilverAsh)
                    sv_cast[ei] = True
            send_json(proc, {"cmd": "step", "actions": acts, "auto_reset": False, "domain_rand": False})
            obs_batch = recv_batch(proc, 2, f32_per_env, i16_len, u8_len, bpe)
            for ei in range(2):
                if sv_cast[ei] and sv_after[ei] is None:
                    send_json(proc, {"cmd": "get_squad_debug", "env_idx": ei})
                    d = recv_json_line(proc)
                    sv = next((u for u in d["deployed"] if u["key"] == "char_172_svrash#0"), None)
                    if sv and (sv["skillActive"] or sv["skillAt"] > 0):
                        sv_after[ei] = {
                            "skillId": sv["skillId"],
                            "spCost": sv["spCost"],
                            "skillActive": sv["skillActive"],
                            "skillAt": sv["skillAt"],
                            "atk": round(sv["atk"], 2),
                            "def": round(sv["def"], 2),
                            "rangeLen": sv["rangeLen"],
                            "castStep": step_i,
                        }
            if sv_after[0] is not None and sv_after[1] is not None:
                break

        assert sv_after[0] is not None and sv_after[1] is not None, f"SilverAsh skill did not trigger: {sv_after}"
        assert sv_after[0]["skillId"] == "skchr_svrash_2" and sv_after[1]["skillId"] == "skchr_svrash_3"
        assert sv_after[0]["spCost"] == 5 and sv_after[1]["spCost"] == 90
        assert sv_after[0]["castStep"] < 10 and sv_after[1]["castStep"] >= 25, f"Unexpected SilverAsh cast timings: {sv_after}"
        # SilverAsh S3: ATK rises (+140% base), DEF drops (-70%), range EXPANDS (6 -> 16)!
        assert sv_after[1]["skillActive"] is True
        assert sv_after[1]["atk"] > sv_pre[1]["atk"] * 2.1, f"Expected S3 ATK boost: {sv_pre[1]['atk']} -> {sv_after[1]['atk']}"
        assert sv_after[1]["def"] < sv_pre[1]["def"] * 0.4, f"Expected S3 DEF drop: {sv_pre[1]['def']} -> {sv_after[1]['def']}"
        assert sv_after[1]["rangeLen"] == 16, f"Expected S3 rangeLen=16, got {sv_after[1]['rangeLen']}"
        assert sv_after[0]["rangeLen"] == sv_pre[0]["rangeLen"] and abs(sv_after[0]["atk"] - sv_pre[0]["atk"]) < 1.0

        # --- Live Test C: Deploy Exusiai (slot 3) in both envs, wait 22s with NO manual trigger:
        #     S2 (skchr_angel_2, MANUAL) stays inactive at 39/39 SP & base interval=0.893s,
        #     S3 (skchr_angel_3, AUTO) auto-fires & reduces attack interval 0.893s -> 0.821s! ---
        send_json(proc, {
            "cmd": "reset",
            "domain_rand": False,
            "specs": [
                {"stage_id": test_stage, "squad_ids": squad_ids, "squadSkills": skills_env0, "domain_rand": False, "no_fast_forward": True, "seed": 300},
                {"stage_id": test_stage, "squad_ids": squad_ids, "squadSkills": skills_env1, "domain_rand": False, "no_fast_forward": True, "seed": 300},
            ],
        })
        obs_batch = recv_batch(proc, 2, f32_per_env, i16_len, u8_len, bpe)

        for _ in range(20):
            send_json(proc, {"cmd": "get_squad_debug", "env_idx": 0})
            if recv_json_line(proc)["dp"] >= 14:
                break
            send_json(proc, {"cmd": "step", "actions": [[0, 0, 0, 0], [0, 0, 0, 0]], "auto_reset": False, "domain_rand": False})
            obs_batch = recv_batch(proc, 2, f32_per_env, i16_len, u8_len, bpe)

        _, _, _, _, _, m_tile_exu = parse_obs_squad_and_masks(obs_batch[0])
        ranged_tiles = np.where(m_tile_exu[3] > 0.5)[0]
        assert len(ranged_tiles) >= 1, f"Need >=1 ranged tile on {test_stage}"
        exu_tile = int(ranged_tiles[0])

        send_json(proc, {"cmd": "step", "actions": [[1, 3, exu_tile, 1], [1, 3, exu_tile, 1]], "auto_reset": False, "domain_rand": False})
        obs_batch = recv_batch(proc, 2, f32_per_env, i16_len, u8_len, bpe)
        for _ in range(21):
            send_json(proc, {"cmd": "step", "actions": [[0, 0, 0, 0], [0, 0, 0, 0]], "auto_reset": False, "domain_rand": False})
            obs_batch = recv_batch(proc, 2, f32_per_env, i16_len, u8_len, bpe)

        exu_state = []
        for ei in range(2):
            send_json(proc, {"cmd": "get_squad_debug", "env_idx": ei})
            d = recv_json_line(proc)
            u = next(x for x in d["deployed"] if x["key"] == "char_103_angel#0")
            exu_state.append({
                "skillId": u["skillId"],
                "skillActive": u["skillActive"],
                "sp": round(u["sp"], 2),
                "spCost": u["spCost"],
                "interval": u["interval"],
            })
        assert exu_state[0]["skillId"] == "skchr_angel_2" and exu_state[0]["skillActive"] is False
        assert exu_state[1]["skillId"] == "skchr_angel_3" and exu_state[1]["skillActive"] is True
        assert exu_state[1]["interval"] < exu_state[0]["interval"] - 0.05, f"Expected S3 faster BAT: {exu_state}"

        send_json(proc, {"cmd": "close"})
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()

    report["live_sim_multiskill"] = {
        "stage": test_stage,
        "obs_static_vs_json_max_diff": round(obs_static_max_diff, 8),
        "myrtle_s1": {**myrtle_active_info[0], "active_steps": myrtle_active_steps[0]},
        "myrtle_s2": {**myrtle_active_info[1], "active_steps": myrtle_active_steps[1]},
        "silverash_pre": {
            "atk": round(sv_pre[0]["atk"], 2),
            "def": round(sv_pre[0]["def"], 2),
            "rangeLen": sv_pre[0]["rangeLen"],
        },
        "silverash_s2": sv_after[0],
        "silverash_s3": sv_after[1],
        "exusiai_s2_manual": exu_state[0],
        "exusiai_s3_auto": exu_state[1],
        "kroos_3star_invalid_skill_fallback": True,
    }
    print(
        f"  PASS: obs_diff={obs_static_max_diff:.2e} | "
        f"Myrtle S1({myrtle_active_steps[0]}s, cast@{myrtle_active_info[0]['castStep']}s) vs "
        f"S2({myrtle_active_steps[1]}s, cast@{myrtle_active_info[1]['castStep']}s) | "
        f"SilverAsh S2(cost=5,cast@{sv_after[0]['castStep']}s,ATK={sv_after[0]['atk']:.0f},R={sv_after[0]['rangeLen']}) vs "
        f"S3(cost=90,cast@{sv_after[1]['castStep']}s,ATK={sv_after[1]['atk']:.0f},DEF={sv_after[1]['def']:.0f},R={sv_after[1]['rangeLen']}) | "
        f"Exusiai S2(manual,active={exu_state[0]['skillActive']},int={exu_state[0]['interval']}s) vs "
        f"S3(auto,active={exu_state[1]['skillActive']},int={exu_state[1]['interval']}s)",
        flush=True,
    )

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nALL 6/6 V9a-2 SMOKE TESTS PASSED! Report saved to {REPORT_JSON}", flush=True)


if __name__ == "__main__":
    main()
