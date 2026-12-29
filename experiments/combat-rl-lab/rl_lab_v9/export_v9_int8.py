"""V9a-1 ARM64-Friendly True-INT8 (QUInt8 U8U8 + FP32 Router/Heads) ONNX Exporter & Parity Gate.

Exports:
  - combat_fp32.onnx + combat_int8_u8u8.onnx
    * Excludes `router` and output heads (`action_head`, `slot_q`, `slot_k`, `td_out`, `td_geom_skip`, `risk_head`)
      from INT8 quantization so routing & action logits retain full FP32 fidelity!
    * Rewrites every 3D MoE `Gather(W_fp32, ek) -> MatMul(act, w)` into ARMv8.2 UDOT-native `U8U8`:
      `DynamicQuantizeLinear(act) -> (aq: u8, as: f32, az: u8)`
      `Gather(W_u8, ek) -> wq [K, N] (u8)`
      `Gather(W_zp, ek) -> wz [N] (u8)`
      `Gather(W_sc, ek) -> ws [N] (f32)`
      `MatMulInteger(aq, wq, az, wz) -> Cast(f32) -> Mul(as * ws)`
      (Zero `DequantizeLinear`, zero `int8` sign-flip tax on ARM64 NEON UDOT!)
  - draft_encode_fp32.onnx + draft_encode_int8.onnx (O(M) ISAB-16, dynamic M)
  - draft_step_fp32.onnx + draft_step_int8.onnx (dynamic M)
  - Built-in Parity Gate (>= 16 diverse frames): asserts `act5_top1 >= 95%`, `td_top1 >= 95%`, `max_kl < 0.02`,
    `DequantizeLinear == 0`, and verified FP32 routers & heads!
"""
import argparse
from collections import Counter, defaultdict
import json
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

from model_v9 import (
    CommanderV9Policy,
    CombatONNXWrapperV9,
    DraftEncodeONNXWrapperV9,
    DraftStepONNXWrapperV9,
    GRID_CH,
    SQUAD_DIM,
    GLOBAL_DIM,
    ENTITY_DIM,
    EVENT_DIM,
    DIR_GEOM_DIMS,
    OP_STATIC_DIM,
    DRAFT_PERF_DIM,
    STAGE_PREVIEW_DIM,
)
from route_dag_v9 import PAIR_BIAS_CH


FP32_EXCLUDE_SUBSTRINGS = (
    "router",
    "action_head",
    "slot_q",
    "slot_k",
    "td_out",
    "td_geom_skip",
    "risk_head",
)


def _find_excluded_linear_nodes(model: onnx.ModelProto) -> list[str]:
    """Identify every MatMul/Gemm node belonging to routers or output heads (by node name OR weight input name).
    Note: ORT quantize_dynamic internally runs replace_gemm_with_matmul() which appends `_MatMul` to Gemm node
    names BEFORE checking `nodes_to_exclude`, so we include both `<name>` and `<name>_MatMul`!
    """
    excluded = []
    for idx, node in enumerate(model.graph.node):
        if node.op_type not in ("MatMul", "Gemm"):
            continue
        haystack = [node.name or ""] + list(node.input) + list(node.output)
        joined = " ".join(haystack).lower()
        if any(sub in joined for sub in FP32_EXCLUDE_SUBSTRINGS):
            if not node.name:
                node.name = f"v9_fp32_keep_{idx}"
            excluded.append(node.name)
            if node.op_type == "Gemm":
                excluded.append(node.name + "_MatMul")
    return sorted(set(excluded))


def rewrite_moe_to_u8u8_and_quantize(fp32_onnx_path: str, out_onnx_path: str) -> dict:
    """Rewrite 3D MoE Gather->MatMul to ARM64-native QUInt8 (U8U8) + quantize remaining dense layers to QUInt8,
    strictly keeping routers & output heads in FP32 and emitting ZERO DequantizeLinear nodes!
    """
    model = onnx.load(fp32_onnx_path)
    g = model.graph
    init_map = {init.name: init for init in g.initializer}

    prod_map = {}
    for node in g.node:
        for out in node.output:
            prod_map[out] = node

    # Locate all 3D MoE Gather(W_fp32, ek) -> MatMul(act, w) sites
    targets = []
    for idx_n, node in enumerate(g.node):
        if node.op_type != "MatMul":
            continue
        w_name = node.input[1]
        g_node = prod_map.get(w_name)
        if g_node is None or g_node.op_type != "Gather":
            continue
        wt_name = g_node.input[0]
        if wt_name not in init_map:
            continue
        w_init = init_map[wt_name]
        if len(w_init.dims) != 3 or w_init.data_type != TensorProto.FLOAT:
            continue
        targets.append((idx_n, node, g_node, wt_name))

    quantized_tables = {}
    tables_to_remove = set()
    new_inits = []

    # Per-expert, per-output-column asymmetric QUInt8 quantization: W ≈ (W_u8 - zp) * scale
    for _, _, _, wt_name in targets:
        if wt_name in quantized_tables:
            continue
        W = numpy_helper.to_array(init_map[wt_name]).astype(np.float32)  # [E, K, N]
        w_min = np.minimum(W.min(axis=1), 0.0)  # [E, N]
        w_max = np.maximum(W.max(axis=1), 0.0)  # [E, N]
        scale = np.maximum((w_max - w_min) / 255.0, 1e-8).astype(np.float32)  # [E, N]
        zp = np.clip(np.round(-w_min / scale), 0, 255).astype(np.uint8)       # [E, N]
        W_q = np.clip(
            np.round(W / scale[:, None, :] + zp[:, None, :].astype(np.float32)),
            0,
            255,
        ).astype(np.uint8)  # [E, K, N]

        q_name = wt_name + "_u8"
        z_name = wt_name + "_u8_zp"
        s_name = wt_name + "_u8_scale"
        new_inits.append(numpy_helper.from_array(W_q, q_name))
        new_inits.append(numpy_helper.from_array(zp, z_name))
        new_inits.append(numpy_helper.from_array(scale, s_name))
        quantized_tables[wt_name] = (q_name, z_name, s_name)
        tables_to_remove.add(wt_name)

    target_mm_ids = {id(mm) for _, mm, _, _ in targets}
    target_g_ids = {id(gn) for _, _, gn, _ in targets}
    mm_info = {id(mm): (gn, wt_name) for _, mm, gn, wt_name in targets}

    dql_cache = {}
    new_nodes = []
    uid = 0

    for node in g.node:
        if id(node) in target_g_ids:
            continue
        if id(node) in target_mm_ids:
            g_node, wt_name = mm_info[id(node)]
            q_name, z_name, s_name = quantized_tables[wt_name]
            act_name = node.input[0]
            idx_name = g_node.input[1]
            out_name = node.output[0]
            uid += 1
            pfx = f"v9_moe_u8u8_{uid}"

            if act_name not in dql_cache:
                aq, as_, az = f"{pfx}_aq", f"{pfx}_as", f"{pfx}_az"
                new_nodes.append(helper.make_node("DynamicQuantizeLinear", [act_name], [aq, as_, az], name=f"{pfx}_dql"))
                dql_cache[act_name] = (aq, as_, az)
            aq, as_, az = dql_cache[act_name]

            wq, wz, ws = f"{pfx}_wq", f"{pfx}_wz", f"{pfx}_ws"
            mm_i32, mm_f32, sc = f"{pfx}_i32", f"{pfx}_f32", f"{pfx}_sc"
            new_nodes.extend([
                helper.make_node("Gather", [q_name, idx_name], [wq], axis=0, name=f"{pfx}_gather_q"),
                helper.make_node("Gather", [z_name, idx_name], [wz], axis=0, name=f"{pfx}_gather_zp"),
                helper.make_node("Gather", [s_name, idx_name], [ws], axis=0, name=f"{pfx}_gather_s"),
                helper.make_node("MatMulInteger", [aq, wq, az, wz], [mm_i32], name=f"{pfx}_mmi"),
                helper.make_node("Cast", [mm_i32], [mm_f32], to=TensorProto.FLOAT, name=f"{pfx}_cast"),
                helper.make_node("Mul", [as_, ws], [sc], name=f"{pfx}_mul_sc"),
                helper.make_node("Mul", [mm_f32, sc], [out_name], name=f"{pfx}_mul_out"),
            ])
        else:
            new_nodes.append(node)

    kept_inits = [init for init in g.initializer if init.name not in tables_to_remove]
    del g.initializer[:]
    g.initializer.extend(kept_inits + new_inits)
    del g.node[:]
    g.node.extend(new_nodes)

    excluded_nodes = _find_excluded_linear_nodes(model)

    mid_path = out_onnx_path + ".mid.onnx"
    onnx.save(model, mid_path)

    # Quantize all remaining standard MatMul / Gemm / Conv to QUInt8 (U8U8),
    # excluding Gather (keeps biases & our U8U8 MoE untouched, 0 DequantizeLinear!) and FP32 routers/heads!
    quantize_dynamic(
        mid_path,
        out_onnx_path,
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm", "Conv"],
        nodes_to_exclude=excluded_nodes,
        extra_options={"DefaultTensorType": TensorProto.FLOAT},
    )
    os.remove(mid_path)
    return {
        "rewritten_gather_matmuls": len(targets),
        "quantized_3d_tables": len(quantized_tables),
        "shared_dql_nodes": len(dql_cache),
        "excluded_fp32_nodes": excluded_nodes,
    }


def inspect_onnx_graph(path: str) -> dict:
    m = onnx.load(path)
    g = m.graph
    ops = Counter(n.op_type for n in g.node)
    dtype_bytes = defaultdict(int)
    elem_sz = {
        TensorProto.FLOAT: 4,
        TensorProto.UINT8: 1,
        TensorProto.INT8: 1,
        TensorProto.INT64: 8,
        TensorProto.INT32: 4,
        TensorProto.FLOAT16: 2,
    }
    fp32_routers = []
    quantized_routers = []
    quantized_heads = []
    big_u8, big_s8, big_fp32 = 0, 0, 0

    for init in g.initializer:
        n = int(np.prod(init.dims)) if init.dims else 1
        dt_name = TensorProto.DataType.Name(init.data_type)
        dtype_bytes[dt_name] += n * elem_sz.get(init.data_type, 4)
        lname = init.name.lower()
        if "router" in lname and "weight" in lname:
            if init.data_type == TensorProto.FLOAT:
                fp32_routers.append(init.name)
            else:
                quantized_routers.append(init.name)
        elif any(h in lname for h in ("action_head", "slot_q", "slot_k", "td_out", "td_geom_skip", "risk_head")) and "weight" in lname:
            if init.data_type != TensorProto.FLOAT:
                quantized_heads.append(init.name)
        if n >= 50000:
            if init.data_type == TensorProto.UINT8:
                big_u8 += 1
            elif init.data_type == TensorProto.INT8:
                big_s8 += 1
            elif init.data_type == TensorProto.FLOAT:
                big_fp32 += 1

    return {
        "file_mb": round(os.path.getsize(path) / 1e6, 2),
        "MatMul_fp32": ops.get("MatMul", 0),
        "Gemm_fp32": ops.get("Gemm", 0),
        "MatMulInteger": ops.get("MatMulInteger", 0),
        "ConvInteger": ops.get("ConvInteger", 0),
        "DequantizeLinear": ops.get("DequantizeLinear", 0),
        "DynamicQuantizeLinear": ops.get("DynamicQuantizeLinear", 0),
        "Gather": ops.get("Gather", 0),
        "dtype_mb": {k: round(v / 1e6, 2) for k, v in dtype_bytes.items()},
        "big_u8_count": big_u8,
        "big_s8_count": big_s8,
        "big_fp32_count": big_fp32,
        "fp32_router_weights": len(fp32_routers),
        "quantized_router_weights": len(quantized_routers),
        "quantized_head_weights": len(quantized_heads),
    }


def make_synthetic_combat_feed(
    d_model: int,
    seed: int,
    H: int = 10,
    W: int = 14,
    pair_bias_np: np.ndarray | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    T = H * W
    grid = (rng.standard_normal((1, GRID_CH, H, W)) * 0.35).astype(np.float32)
    grid[:, 0] = 1.0
    squad = (rng.standard_normal((1, 8, SQUAD_DIM)) * 0.35).astype(np.float32)
    glob = rng.random((1, GLOBAL_DIM)).astype(np.float32)
    n_ent = int(rng.integers(1, 9))
    entities = (rng.standard_normal((1, 8, ENTITY_DIM)) * 0.35).astype(np.float32)
    entities[:, :n_ent, -1] = 1.0
    entities[:, n_ent:, -1] = 0.0
    entity_tiles = rng.integers(0, T, size=(1, 8), dtype=np.int16)
    events = np.zeros((1, 64, EVENT_DIM), dtype=np.float32)
    if seed % 2 == 0:
        n_ev = int(rng.integers(2, 16))
        events[:, :n_ev, :14] = rng.random((1, n_ev, 14)).astype(np.float32) * 0.4
        events[:, :n_ev, -1] = 1.0
    event_tiles = rng.integers(0, T, size=(1, 64), dtype=np.int16)
    # Realistic Arknights combat action masks (varied phases: early deploy, mid combat, skill burst, retreat)
    phase = seed % 4
    if phase == 0:
        mask_type = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)  # early deploy
    elif phase == 1:
        mask_type = np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32)  # deploy or retreat
    elif phase == 2:
        mask_type = np.array([[0.0, 1.0, 0.0, 1.0]], dtype=np.float32)  # skill-ready combat
    else:
        mask_type = np.array([[1.0, 1.0, 0.0, 1.0]], dtype=np.float32)  # full options
    mask_slot = np.zeros((1, 4, 8), dtype=np.float32)
    ready_slots = rng.choice(8, size=int(rng.integers(2, 5)), replace=False)
    deployed_slots = np.setdiff1d(np.arange(8), ready_slots)
    mask_slot[0, 0, ready_slots] = 1.0
    if len(deployed_slots) > 0:
        mask_slot[0, 1, deployed_slots[:2]] = 1.0
        mask_slot[0, 3, deployed_slots] = 1.0
    else:
        mask_slot[0, 1, 0] = 1.0
        mask_slot[0, 3, 0] = 1.0
    # Shared map terrain masks (melee slots 0..3 share melee tiles, ranged slots 4..7 share ranged tiles)
    melee_tiles = (rng.random((T,)) > 0.65).astype(np.float32)
    ranged_tiles = (rng.random((T,)) > 0.70).astype(np.float32)
    melee_tiles[0] = 1.0
    ranged_tiles[1] = 1.0
    mask_tile = np.zeros((1, 8, T), dtype=np.float32)
    mask_tile[0, :4] = melee_tiles[None, :]
    mask_tile[0, 4:] = ranged_tiles[None, :]
    # Realistic directional geometry features (concentrated on buildable tiles with clear best facing)
    dir_bias = (rng.random((1, 8, T, 4, DIR_GEOM_DIMS)) * 0.6).astype(np.float32)
    best_t = int(rng.integers(0, T))
    best_d = int(rng.integers(0, 4))
    mask_tile[0, :, best_t] = 1.0
    dir_bias[0, :, best_t, best_d, :3] += 1.2
    dir_bias *= mask_tile[:, :, :, None, None]
    h_in = (rng.standard_normal((1, 16, d_model)) * 0.15).astype(np.float32)
    if pair_bias_np is None:
        pb = np.zeros((1, T, T, PAIR_BIAS_CH), dtype=np.float32)
        pb[:, :, :, 0] = rng.uniform(-1.0, 1.0, size=(1, T, T)).astype(np.float32) * 0.3
        pb[:, :, :, 1] = (rng.random((1, T, T)) < 0.05).astype(np.float32)
        pb[:, :, :, 2] = (rng.random((1, T, T)) < 0.02).astype(np.float32)
        pb[:, :, :, 3] = rng.choice([-1.0, 0.0, 1.0], size=(1, T, T), p=[0.02, 0.96, 0.02]).astype(np.float32)
    else:
        pb = pair_bias_np.astype(np.float32)
        if pb.ndim == 3:
            pb = pb[None, ...]
    return {
        "grid": grid,
        "squad": squad,
        "glob": glob,
        "entities": entities,
        "entity_tiles": entity_tiles,
        "events": events,
        "event_tiles": event_tiles,
        "mask_type": mask_type,
        "mask_slot": mask_slot,
        "mask_tile": mask_tile,
        "dir_bias_f32": dir_bias,
        "h_in": h_in,
        "pair_bias": pb,
    }


def _kl_div_logits(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    """Compute KL(softmax(p) || softmax(q)) safely in float64."""
    p = p_logits.astype(np.float64).reshape(-1)
    q = q_logits.astype(np.float64).reshape(-1)
    p = p - np.max(p)
    q = q - np.max(q)
    lp = p - np.log(np.sum(np.exp(p)))
    lq = q - np.log(np.sum(np.exp(q)))
    prob_p = np.exp(lp)
    kl = np.sum(np.where(prob_p > 1e-12, prob_p * (lp - lq), 0.0))
    return float(max(0.0, kl))


def run_parity_gate(
    fp32_path: str,
    int8_path: str,
    d_model: int,
    n_frames: int = 16,
    H: int = 10,
    W: int = 14,
    pair_bias_pool: np.ndarray | None = None,
    min_top1: float = 0.95,
    max_kl_limit: float = 0.02,
) -> dict:
    """Built-in Parity Gate over >=16 frames: asserts act5_top1 >= 95%, td_top1 >= 95%, max_kl < 0.02."""
    assert n_frames >= 16, f"Parity gate requires >= 16 frames, got {n_frames}"
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_fp32 = ort.InferenceSession(fp32_path, so, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(int8_path, so, providers=["CPUExecutionProvider"])

    act5_hits = 0
    td_hits = 0
    kl_a5_list = []
    kl_td_list = []
    rel_l2_h = []

    for i in range(n_frames):
        pb_i = None
        if pair_bias_pool is not None and len(pair_bias_pool) > 0:
            pb_i = pair_bias_pool[i % len(pair_bias_pool)]
        feed = make_synthetic_combat_feed(d_model, seed=1000 + i * 17, H=H, W=W, pair_bias_np=pb_i)
        o_fp = sess_fp32.run(None, feed)
        o_q = sess_int8.run(None, feed)

        if int(np.argmax(o_fp[0])) == int(np.argmax(o_q[0])):
            act5_hits += 1
        if int(np.argmax(o_fp[2])) == int(np.argmax(o_q[2])):
            td_hits += 1

        kl_a5_list.append(_kl_div_logits(o_fp[0], o_q[0]))
        kl_td_list.append(_kl_div_logits(o_fp[2], o_q[2]))
        denom = max(float(np.linalg.norm(o_fp[3])), 1e-6)
        rel_l2_h.append(float(np.linalg.norm(o_fp[3] - o_q[3])) / denom)

    act5_top1 = act5_hits / n_frames
    td_top1 = td_hits / n_frames
    max_kl_a5 = max(kl_a5_list)
    max_kl_td = max(kl_td_list)
    max_kl = max(max_kl_a5, max_kl_td)

    res = {
        "n_frames": n_frames,
        "act5_top1": round(act5_top1, 4),
        "td_top1": round(td_top1, 4),
        "max_kl_a5": round(max_kl_a5, 6),
        "max_kl_td": round(max_kl_td, 6),
        "max_kl": round(max_kl, 6),
        "mean_h_out_rel_l2": round(float(np.mean(rel_l2_h)), 4),
        "passed": (act5_top1 >= min_top1) and (td_top1 >= min_top1) and (max_kl < max_kl_limit),
    }
    assert act5_top1 >= min_top1, f"Parity gate FAILED: act5_top1={act5_top1:.3f} < {min_top1}"
    assert td_top1 >= min_top1, f"Parity gate FAILED: td_top1={td_top1:.3f} < {min_top1}"
    assert max_kl < max_kl_limit, f"Parity gate FAILED: max_kl={max_kl:.5f} >= {max_kl_limit}"
    return res


def export_v9_int8(
    policy: CommanderV9Policy,
    out_dir: str,
    H: int = 10,
    W: int = 14,
    M: int = 64,
    n_parity_frames: int = 16,
    export_draft: bool = True,
    pair_bias_pool: np.ndarray | None = None,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    policy.eval()
    policy.set_mobile_export(True)

    feed0 = make_synthetic_combat_feed(policy.d_model, seed=42, H=H, W=W)
    c_args = tuple(
        torch.from_numpy(feed0[k])
        for k in (
            "grid", "squad", "glob", "entities", "entity_tiles",
            "events", "event_tiles", "mask_type", "mask_slot", "mask_tile",
            "dir_bias_f32", "h_in", "pair_bias",
        )
    )

    c_fp32 = os.path.join(out_dir, "combat_fp32.onnx")
    c_int8 = os.path.join(out_dir, "combat_int8_u8u8.onnx")

    torch.onnx.export(
        CombatONNXWrapperV9(policy),
        c_args,
        c_fp32,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=[
            "grid", "squad", "glob", "entities", "entity_tiles",
            "events", "event_tiles", "mask_type", "mask_slot", "mask_tile",
            "dir_bias_f32", "h_in", "pair_bias",
        ],
        output_names=["act5_logits", "slot_logits", "td_logits", "h_out"],
    )

    # Verify PyTorch <-> FP32 ONNX exact parity first
    with torch.no_grad():
        pt_out = CombatONNXWrapperV9(policy)(*c_args)
    so_chk = ort.SessionOptions()
    so_chk.intra_op_num_threads = 4
    ort_fp32 = ort.InferenceSession(c_fp32, so_chk, providers=["CPUExecutionProvider"]).run(None, feed0)
    pt_fp32_diff = max(float(np.max(np.abs(a.numpy() - b))) for a, b in zip(pt_out, ort_fp32))
    assert pt_fp32_diff < 1e-4, f"PyTorch vs FP32 ONNX parity failed: {pt_fp32_diff}"

    # Rewrite 3D MoE Gather->MatMul to U8U8 + quantize remaining layers (FP32 routers & heads)
    rw_info = rewrite_moe_to_u8u8_and_quantize(c_fp32, c_int8)
    g_fp32 = inspect_onnx_graph(c_fp32)
    g_int8 = inspect_onnx_graph(c_int8)

    assert g_int8["DequantizeLinear"] == 0, f"Expected 0 DequantizeLinear, got {g_int8['DequantizeLinear']}"
    assert g_int8["big_s8_count"] == 0, f"Expected pure U8U8 (0 big INT8 weights), got {g_int8['big_s8_count']}"
    assert g_int8["quantized_router_weights"] == 0, f"Routers must stay FP32! Found quantized: {g_int8['quantized_router_weights']}"
    assert g_int8["quantized_head_weights"] == 0, f"Output heads must stay FP32! Found quantized: {g_int8['quantized_head_weights']}"
    assert g_int8["fp32_router_weights"] == policy.n_moe_layers, (
        f"Expected {policy.n_moe_layers} FP32 routers, got {g_int8['fp32_router_weights']}"
    )

    parity = run_parity_gate(
        c_fp32, c_int8, d_model=policy.d_model, n_frames=n_parity_frames, H=H, W=W, pair_bias_pool=pair_bias_pool
    )

    stats = {
        "pt_vs_fp32_max_abs_diff": round(pt_fp32_diff, 7),
        "rewrite": rw_info,
        "combat_fp32": g_fp32,
        "combat_int8_u8u8": g_int8,
        "parity_gate": parity,
    }

    if export_draft:
        de_fp32 = os.path.join(out_dir, "draft_encode_fp32.onnx")
        de_int8 = os.path.join(out_dir, "draft_encode_int8.onnx")
        ds_fp32 = os.path.join(out_dir, "draft_step_fp32.onnx")
        ds_int8 = os.path.join(out_dir, "draft_step_int8.onnx")

        preview = torch.rand(1, STAGE_PREVIEW_DIM)
        cand_f = torch.randn(1, M, OP_STATIC_DIM + DRAFT_PERF_DIM) * 0.2
        cand_v = torch.ones(1, M)
        grid0 = torch.from_numpy(feed0["grid"])
        ev0 = torch.from_numpy(feed0["events"])
        evt0 = torch.from_numpy(feed0["event_tiles"])
        pb0 = torch.from_numpy(feed0["pair_bias"])

        torch.onnx.export(
            DraftEncodeONNXWrapperV9(policy),
            (grid0, preview, cand_f, cand_v, ev0, evt0, pb0),
            de_fp32,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
            input_names=["grid0", "stage_preview", "cand_feats", "cand_valid", "events", "event_tiles", "pair_bias"],
            output_names=["h_cand", "ctx_tokens"],
            dynamic_axes={"cand_feats": {1: "M"}, "cand_valid": {1: "M"}, "h_cand": {1: "M"}},
        )
        quantize_dynamic(de_fp32, de_int8, weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm", "Conv"])

        hc = torch.randn(1, M, policy.d_model) * 0.2
        ctx = torch.randn(1, 21, policy.d_model) * 0.2
        sel_e = torch.zeros(1, 8, policy.d_model)
        sel_v = torch.zeros(1, 8)
        avail = torch.ones(1, M)
        torch.onnx.export(
            DraftStepONNXWrapperV9(policy),
            (hc, ctx, sel_e, sel_v, avail),
            ds_fp32,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
            input_names=["h_cand", "ctx_tokens", "selected_embs", "selected_valid", "avail_mask"],
            output_names=["draft_logits"],
            dynamic_axes={"h_cand": {1: "M"}, "avail_mask": {1: "M"}, "draft_logits": {1: "M"}},
        )
        quantize_dynamic(ds_fp32, ds_int8, weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm", "Conv"])
        stats["draft_encode_int8_mb"] = round(os.path.getsize(de_int8) / 1e6, 2)
        stats["draft_step_int8_mb"] = round(os.path.getsize(ds_int8) / 1e6, 2)

    policy.set_mobile_export(False)
    with open(os.path.join(out_dir, "export_v9_report.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="Path to V9 checkpoint (.pt); if omitted, exports freshly initialized model")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--H", type=int, default=10)
    p.add_argument("--W", type=int, default=14)
    p.add_argument("--M", type=int, default=64)
    p.add_argument("--parity-frames", type=int, default=16)
    p.add_argument("--skip-draft", action="store_true")
    args = p.parse_args()

    policy = CommanderV9Policy()
    if args.ckpt:
        raw_ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        sd = raw_ckpt["model"] if (isinstance(raw_ckpt, dict) and "model" in raw_ckpt) else raw_ckpt
        policy.load_state_dict(sd, strict=True)
        print(f"Loaded checkpoint: {args.ckpt}", flush=True)
    else:
        print("No --ckpt specified; exporting freshly initialized CommanderV9Policy.", flush=True)

    stats = export_v9_int8(
        policy, args.out_dir, H=args.H, W=args.W, M=args.M,
        n_parity_frames=args.parity_frames, export_draft=not args.skip_draft,
    )
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
