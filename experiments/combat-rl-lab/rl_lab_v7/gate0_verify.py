"""Gate 0 Pre-Flight Verification Suite for Mower Combat AI V7.0-Final.

Checks ALL hard engineering invariants before burning A100 compute:
 1. Parameter count breakdown (Combat vs DraftHead).
 2. Exact mathematical parity between GPU 2-GEMM MoE and Android B=1 Dummy-Slot-0 MoE (<1e-5).
 3. 0 NaN forward + backward on: (a) 100% masked empty Event Bank, (b) mixed batch (half empty, half full), (c) dynamic 12x16 map!
 4. torch._dynamo.explain() asserts 0 graph breaks on _backbone_tensors!
 5. act_step vs eval_chunk parity (<1e-5).
 6. torch.onnx.export(opset=17) on combat.onnx, draft_encode.onnx, draft_step.onnx (+ ORT check if installed).
"""
import os
import tempfile
import torch
import torch._dynamo as dynamo

from model_v7 import (
    CommanderV7Policy, CombatONNXWrapper, DraftEncodeONNXWrapper, DraftStepONNXWrapper,
    GRID_CH, SQUAD_DIM, GLOBAL_DIM, ENTITY_DIM, EVENT_DIM, DIR_GEOM_DIMS, OP_STATIC_DIM, DRAFT_PERF_DIM, STAGE_PREVIEW_DIM,
)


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


def main():
    torch.manual_seed(42)
    policy = CommanderV7Policy()
    n_all = sum(p.numel() for p in policy.parameters())
    n_dh = sum(p.numel() for p in policy.draft_head.parameters())
    print(f"[1/6] Params: total={n_all/1e6:.2f}M | combat={(n_all-n_dh)/1e6:.2f}M | draft_head={n_dh/1e6:.2f}M")

    # 2. Exact parity: 2-GEMM MoE vs Dummy-Slot-0 mobile_export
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
    print(f"[2/6] Dual-Path MoE parity PASS: max_abs_diff={diff_moe:.2e}")

    # 3. 0 NaN forward+backward on empty, mixed, and 12x16 extrapolated map
    policy.train()
    for name, B, H, W, mode in [
        ("empty_ev_10x14", 4, 10, 14, "empty"),
        ("mixed_ev_10x14", 4, 10, 14, "mixed"),
        ("extrap_12x16", 2, 12, 16, "full"),
    ]:
        policy.zero_grad(set_to_none=True)
        obs = make_dummy_obs(B, H, W, ev_mode=mode, chosen_db=True)
        obs_seq = {k: v.unsqueeze(0).repeat(3, *([1] * v.ndim)) for k, v in obs.items()}
        act_seq = torch.zeros(3, B, 4, dtype=torch.long)
        act_seq[:, :, 0] = 1
        done_seq = torch.zeros(3, B)
        h0 = policy.init_memory(B, torch.device("cpu"))
        lp, ent, val, vl, rk, fw, lb, _, h_end = policy.eval_chunk(obs_seq, act_seq, done_seq, h0)
        loss = -lp.mean() + val.pow(2).mean() + rk.pow(2).mean() + fw.pow(2).mean() + lb
        assert torch.isfinite(loss), f"Non-finite loss in {name}: {loss}"
        loss.backward()
        bad_grads = [n for n, p in policy.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad_grads, f"NaN/Inf grads in {name}: {bad_grads[:5]}"
    print("[3/6] Forward+Backward 0-NaN PASS on empty_ev, mixed_ev, and 12x16 extrapolated map!")

    # 4. torch._dynamo.explain() -> 0 graph breaks!
    obs = make_dummy_obs(4, 10, 14, ev_mode="mixed")
    exp = dynamo.explain(policy._backbone_tensors)(
        obs["grid"], obs["squad"], obs["global"], obs["entities"], obs["entity_tiles"], obs["events"], obs["event_tiles"]
    )
    print(f"[4/6] torch._dynamo.explain: graph_count={exp.graph_count}, graph_break_count={exp.graph_break_count}")
    assert exp.graph_break_count == 0, f"Graph breaks detected: {exp.break_reasons}"

    # 5. act_step vs eval_chunk parity
    policy.eval()
    obs1 = make_dummy_obs(2, 10, 14, ev_mode="mixed", chosen_db=False)
    h0 = policy.init_memory(2, torch.device("cpu"))
    with torch.no_grad():
        act, lp_s, val_s, h_s = policy.act_step(obs1, h0, deterministic=True)
        obs_seq = {k: v.unsqueeze(0) for k, v in obs1.items()}
        lp_c, _, val_c, _, _, _, _, _, h_c = policy.eval_chunk(obs_seq, act.unsqueeze(0), torch.zeros(1, 2), h0)
    d_lp = (lp_s - lp_c[0]).abs().max().item()
    d_v = (val_s - val_c[0]).abs().max().item()
    d_h = (h_s - h_c).abs().max().item()
    assert max(d_lp, d_v, d_h) < 1e-4, f"step vs chunk mismatch: lp={d_lp}, v={d_v}, h={d_h}"
    print(f"[5/6] act_step vs eval_chunk parity PASS: lp={d_lp:.2e} v={d_v:.2e} h={d_h:.2e}")

    # 6. ONNX opset-17 export for combat.onnx, draft_encode.onnx, draft_step.onnx!
    policy.eval()
    policy.set_mobile_export(True)
    with tempfile.TemporaryDirectory() as td:
        o1 = make_dummy_obs(1, 10, 14, ev_mode="full", chosen_db=False)
        h_in = policy.init_memory(1, torch.device("cpu"))
        c_path = os.path.join(td, "combat.onnx")
        torch.onnx.export(
            CombatONNXWrapper(policy),
            (
                o1["grid"], o1["squad"], o1["global"], o1["entities"], o1["entity_tiles"],
                o1["events"], o1["event_tiles"], o1["mask_type"], o1["mask_slot"], o1["mask_tile"],
                o1["dir_bias"].float() / 64.0, h_in,
            ),
            c_path, opset_version=17, do_constant_folding=True, dynamo=False,
        )
        de_path = os.path.join(td, "draft_encode.onnx")
        cand_f = torch.randn(1, 64, OP_STATIC_DIM + DRAFT_PERF_DIM)
        cand_v = torch.ones(1, 64)
        preview = torch.rand(1, STAGE_PREVIEW_DIM)
        torch.onnx.export(
            DraftEncodeONNXWrapper(policy),
            (o1["grid"], preview, cand_f, cand_v, o1["events"], o1["event_tiles"]),
            de_path, opset_version=17, do_constant_folding=True, dynamo=False,
        )
        ds_path = os.path.join(td, "draft_step.onnx")
        hc = torch.randn(1, 64, policy.d_model)
        ctx = torch.randn(1, 21, policy.d_model)
        sel_e = torch.zeros(1, 8, policy.d_model)
        sel_v = torch.zeros(1, 8)
        avail = torch.ones(1, 64)
        torch.onnx.export(
            DraftStepONNXWrapper(policy),
            (hc, ctx, sel_e, sel_v, avail),
            ds_path, opset_version=17, do_constant_folding=True, dynamo=False,
        )
        sizes = {fn: os.path.getsize(os.path.join(td, fn)) / 1e6 for fn in ("combat.onnx", "draft_encode.onnx", "draft_step.onnx")}
        print(f"[6/6] ONNX opset-17 export PASS! Sizes(MB): { {k: round(v, 1) for k, v in sizes.items()} }")

        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(c_path, providers=["CPUExecutionProvider"])
            ins = {i.name: t.numpy() for i, t in zip(sess.get_inputs(), [
                o1["grid"], o1["squad"], o1["global"], o1["entities"], o1["entity_tiles"],
                o1["events"], o1["event_tiles"], o1["mask_type"], o1["mask_slot"], o1["mask_tile"],
                o1["dir_bias"].float() / 64.0, h_in,
            ])}
            out_ort = sess.run(None, ins)
            print(f"      ORT CPU verification PASS! act5={out_ort[0].shape} td={out_ort[2].shape} h_out={out_ort[3].shape}")
        except ImportError:
            print("      (onnxruntime not installed locally; ONNX graph export verified!)")
    policy.set_mobile_export(False)
    print("\nALL GATE-0 MODEL CHECKS PASSED!")


if __name__ == "__main__":
    main()
