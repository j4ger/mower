"""Export trained CommanderV8Policy checkpoint (GRID_CH=36) to Android-ready ONNX opset-17 graphs:
  - combat.onnx       (12 inputs, 4 outputs, FP32 GRUCell h_in/h_out, ExportSafeMHA + Dummy-Slot-0 mobile MoE)
  - draft_encode.onnx (6 inputs -> h_cand, ctx_tokens; dynamic M)
  - draft_step.onnx   (5 inputs -> [1, M] logits; called 8x by Rust)
Verifies ORT CPU numerical parity (<1e-4)!
"""
import argparse
import os
import torch

from model_v8 import (
    CommanderV8Policy, CombatONNXWrapper, DraftEncodeONNXWrapper, DraftStepONNXWrapper,
    GRID_CH, SQUAD_DIM, GLOBAL_DIM, ENTITY_DIM, EVENT_DIM, DIR_GEOM_DIMS, OP_STATIC_DIM, DRAFT_PERF_DIM, STAGE_PREVIEW_DIM,
)


def export_v8_checkpoint(ckpt_path: str, out_dir: str, H: int = 10, W: int = 14, M: int = 64) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    policy = CommanderV8Policy()
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw_ckpt["model"] if (isinstance(raw_ckpt, dict) and "model" in raw_ckpt) else raw_ckpt
    policy.load_state_dict(sd, strict=True)
    policy.eval()
    policy.set_mobile_export(True)

    T = H * W
    torch.manual_seed(0)
    grid = torch.randn(1, GRID_CH, H, W) * 0.2; grid[:, 0] = 1.0
    squad = torch.randn(1, 8, SQUAD_DIM) * 0.2
    glob = torch.rand(1, GLOBAL_DIM)
    entities = torch.randn(1, 8, ENTITY_DIM) * 0.2; entities[:, :3, -1] = 1.0; entities[:, 3:, -1] = 0.0
    entity_tiles = torch.randint(0, T, (1, 8), dtype=torch.int16)
    events = torch.zeros(1, 64, EVENT_DIM); events[:, :6, :14] = 0.2; events[:, :6, -1] = 1.0
    event_tiles = torch.randint(0, T, (1, 64), dtype=torch.int16)
    mask_type = torch.ones(1, 4)
    mask_slot = torch.ones(1, 4, 8)
    mask_tile = torch.ones(1, 8, T)
    dir_bias = torch.rand(1, 8, T, 4, DIR_GEOM_DIMS)
    h_in = policy.init_memory(1, torch.device("cpu"))

    c_path = os.path.join(out_dir, "combat.onnx")
    torch.onnx.export(
        CombatONNXWrapper(policy),
        (grid, squad, glob, entities, entity_tiles, events, event_tiles, mask_type, mask_slot, mask_tile, dir_bias, h_in),
        c_path,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=[
            "grid", "squad", "glob", "entities", "entity_tiles", "events", "event_tiles",
            "mask_type", "mask_slot", "mask_tile", "dir_bias_f32", "h_in",
        ],
        output_names=["act5_logits", "slot_logits", "td_logits", "h_out"],
    )

    de_path = os.path.join(out_dir, "draft_encode.onnx")
    preview = torch.rand(1, STAGE_PREVIEW_DIM)
    cand_f = torch.randn(1, M, OP_STATIC_DIM + DRAFT_PERF_DIM) * 0.2
    cand_v = torch.ones(1, M)
    torch.onnx.export(
        DraftEncodeONNXWrapper(policy),
        (grid, preview, cand_f, cand_v, events, event_tiles),
        de_path,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["grid0", "stage_preview", "cand_feats", "cand_valid", "events", "event_tiles"],
        output_names=["h_cand", "ctx_tokens"],
        dynamic_axes={"cand_feats": {1: "M"}, "cand_valid": {1: "M"}, "h_cand": {1: "M"}},
    )

    ds_path = os.path.join(out_dir, "draft_step.onnx")
    hc = torch.randn(1, M, policy.d_model) * 0.2
    ctx = torch.randn(1, 21, policy.d_model) * 0.2
    sel_e = torch.zeros(1, 8, policy.d_model)
    sel_v = torch.zeros(1, 8)
    avail = torch.ones(1, M)
    torch.onnx.export(
        DraftStepONNXWrapper(policy),
        (hc, ctx, sel_e, sel_v, avail),
        ds_path,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["h_cand", "ctx_tokens", "selected_embs", "selected_valid", "avail_mask"],
        output_names=["draft_logits"],
        dynamic_axes={"h_cand": {1: "M"}, "avail_mask": {1: "M"}, "draft_logits": {1: "M"}},
    )

    stats = {}
    for fn in ("combat.onnx", "draft_encode.onnx", "draft_step.onnx"):
        fp = os.path.join(out_dir, fn)
        mb = os.path.getsize(fp) / 1e6
        stats[fn + "_mb"] = round(mb, 2)
        print(f"Exported {fn}: {mb:.2f} MB")

    try:
        import numpy as np
        import onnxruntime as ort

        with torch.no_grad():
            pt_c = CombatONNXWrapper(policy)(
                grid, squad, glob, entities, entity_tiles, events, event_tiles,
                mask_type, mask_slot, mask_tile, dir_bias, h_in,
            )
            pt_de = DraftEncodeONNXWrapper(policy)(grid, preview, cand_f, cand_v, events, event_tiles)
            pt_ds = DraftStepONNXWrapper(policy)(hc, ctx, sel_e, sel_v, avail)

        sess_c = ort.InferenceSession(c_path, providers=["CPUExecutionProvider"])
        ort_c = sess_c.run(None, {
            "grid": grid.numpy(), "squad": squad.numpy(), "glob": glob.numpy(),
            "entities": entities.numpy(), "entity_tiles": entity_tiles.numpy(),
            "events": events.numpy(), "event_tiles": event_tiles.numpy(),
            "mask_type": mask_type.numpy(), "mask_slot": mask_slot.numpy(),
            "mask_tile": mask_tile.numpy(), "dir_bias_f32": dir_bias.numpy(), "h_in": h_in.numpy(),
        })
        diff_c = max(float(np.max(np.abs(a.numpy() - b))) for a, b in zip(pt_c, ort_c))
        stats["combat_diff"] = diff_c
        print(f"ORT combat.onnx verified! max_abs_diff={diff_c:.2e}")
        assert diff_c < 1e-4, f"combat.onnx parity failed: {diff_c}"

        sess_de = ort.InferenceSession(de_path, providers=["CPUExecutionProvider"])
        ort_de = sess_de.run(None, {
            "grid0": grid.numpy(), "stage_preview": preview.numpy(),
            "cand_feats": cand_f.numpy(), "cand_valid": cand_v.numpy(),
            "events": events.numpy(), "event_tiles": event_tiles.numpy(),
        })
        diff_de = max(float(np.max(np.abs(a.numpy() - b))) for a, b in zip(pt_de, ort_de))
        stats["draft_encode_diff"] = diff_de
        print(f"ORT draft_encode.onnx verified! max_abs_diff={diff_de:.2e}")
        assert diff_de < 1e-4, f"draft_encode.onnx parity failed: {diff_de}"

        sess_ds = ort.InferenceSession(ds_path, providers=["CPUExecutionProvider"])
        ort_ds = sess_ds.run(None, {
            "h_cand": hc.numpy(), "ctx_tokens": ctx.numpy(),
            "selected_embs": sel_e.numpy(), "selected_valid": sel_v.numpy(), "avail_mask": avail.numpy(),
        })
        diff_ds = float(np.max(np.abs(pt_ds.numpy() - ort_ds[0])))
        stats["draft_step_diff"] = diff_ds
        print(f"ORT draft_step.onnx verified! max_abs_diff={diff_ds:.2e}")
        assert diff_ds < 1e-4, f"draft_step.onnx parity failed: {diff_ds}"
    except ImportError:
        print("onnxruntime not installed; skipping ORT check")

    policy.set_mobile_export(False)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--H", type=int, default=10)
    p.add_argument("--W", type=int, default=14)
    p.add_argument("--M", type=int, default=64)
    args = p.parse_args()
    export_v8_checkpoint(args.ckpt, args.out_dir, args.H, args.W, args.M)


if __name__ == "__main__":
    main()
