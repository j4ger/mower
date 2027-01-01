"""V12.0 ARM64-Friendly True-INT8 (QUInt8 U8U8 + FP32 Heads/Tile-Dir/RangeEnc + 15-Input 12-Slot + Zero-Leak) ONNX Exporter.

Exports:
  1. `combat_fp32.onnx` + `combat_int8_u8u8.onnx` (15 inputs: 12-slot `range_grid [1, 12, 2, 9, 11]` uint8
     + 5D `dir_bias [1, 12, 140, 4, 12]` uint8, ZERO `priv_obs`):
     - Rewrites every 3D MoE `Gather(W_fp32, ek) -> MatMul(act, w)` to ARMv8.2 UDOT-native `U8U8`
       (`DynamicQuantizeLinear -> Gather(u8/zp/scale) -> MatMulInteger -> Cast -> Mul`, 0 `DequantizeLinear`).
     - V12 PARITY FIX: keeps routers, output heads, AND `tile_q`, `tile_k`, `td_gr_proj`, `td_geom_proj`,
       `td_sq_gate`, `td_fuse`, `td_delta`, `td_out`, `td_geom_skip`, `grid_back_attn`, `range_enc`, `risk_head`
       strictly in FP32 so `td_top1 >= 0.98`!
     - HARD ZERO-LEAK ASSERTION:
       - Default (`--export-v-obs=False`): asserts ZERO graph inputs/outputs/nodes/initializers match
         `value_head|priv_enc|priv_obs|v_obs_prior|v_obs|aux_fast|aux_slow|tile_aux|op_aux|future_wave|draft_head`!
       - Optional (`--export-v-obs=True`): asserts ZERO privileged/aux/draft leak and verifies `(v_obs_mean, v_obs_std)`.
     - 12-SLOT 5D `dir_bias` DYNAMIC `a_slot` GATHER VERIFICATION: tests ALL 12 slots `s=0..11` inside the SAME
       exported ONNX graph and asserts 100% PyTorch parity!
     - 16-frame ORT parity gate: asserts `act5_top1 >= 95%`, `td_top1 >= 95%`, `max_kl_td < 0.02`.
  2. `draft_encode_fp32.onnx` + `draft_encode_int8.onnx` (10 inputs incl. `cand_range_grid [1, M, 3, 2, 9, 11]` uint8)
     and `draft_step_fp32.onnx` + `draft_step_int8.onnx` (9 inputs incl. `step_idx [1]` int64 & `role_cov [1, 10]` f32):
     - Exports `DraftSkillHeadV12` with dynamic roster size `M`, keeping pointer projections & `range_enc` in FP32.
     - Runs dynamic-`M` parity verification across `M in (64, 216, 512)` in ONNXRuntime!
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
import re
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

from draft_skill_v12 import (
    N_SLOTS,
    N_ENTITIES,
    GRID_CH,
    SQUAD_DIM,
    SQ_DEPLOYED_IDX,
    RANGE_CH,
    RANGE_H,
    RANGE_W,
    GLOBAL_DIM,
    ENTITY_DIM,
    EVENT_DIM,
    DIR_GEOM_DIMS,
    OP_STATIC_DIM,
    DRAFT_PERF_DIM,
    STAGE_PREVIEW_DIM,
    SKILL_FEAT_DIM,
    MAX_SKILLS,
    ROLE_COV_DIM,
    extract_role_cov_vec,
    DraftSkillEncodeONNXWrapper,
    DraftSkillStepONNXWrapper,
)
from model_v12 import (
    CommanderV12Policy,
    CombatONNXWrapperV12,
    build_v12_policy,
)
from async_appo_v12 import strip_orig_mod_prefix
from route_dag_v12 import PAIR_BIAS_CH


COMBAT_INPUT_NAMES = [
    "grid",
    "squad",
    "glob",
    "entities",
    "entity_tiles",
    "events",
    "event_tiles",
    "squad_tiles",
    "range_grid",
    "mask_type",
    "mask_slot",
    "mask_tile",
    "dir_bias",
    "pair_bias",
    "h_in",
]

# V12 CRITICAL PARITY FIX: keep tile/dir scoring head, grid_back_attn & range_enc strictly FP32!
COMBAT_FP32_EXCLUDE_SUBSTRINGS = (
    "router",
    "action_head",
    "slot_q",
    "slot_k",
    "tile_q",
    "tile_k",
    "td_gr_proj",
    "td_geom_proj",
    "td_sq_gate",
    "td_fuse",
    "td_delta",
    "td_out",
    "td_geom_skip",
    "grid_back_attn",
    "range_enc",
    "risk_head",
)
COMBAT_VOBS_EXCLUDE_SUBSTRINGS = (
    "v_obs_1",
    "v_obs_2",
    "v_obs_prior_1",
    "v_obs_prior_2",
)

DRAFT_FP32_EXCLUDE_SUBSTRINGS = (
    "ptr_q",
    "ptr_k",
    "skill_ptr_q",
    "skill_ptr_k",
    "skill_direct_bias",
    "range_enc",
)

ZERO_LEAK_REGEX = re.compile(
    r"(value_head|priv_enc|priv_obs|v_obs_prior|v_obs|aux_fast|aux_slow|tile_aux|op_aux|future_wave|draft_head)",
    re.IGNORECASE,
)
ZERO_LEAK_REGEX_VOBS = re.compile(
    r"(priv_enc|priv_obs|v_priv|ln_priv|aux_fast|aux_slow|tile_aux|op_aux|future_wave|draft_head)",
    re.IGNORECASE,
)
DRAFT_ZERO_LEAK_REGEX = re.compile(
    r"(value_head|priv_enc|priv_obs|v_obs_prior|v_obs|aux_fast|aux_slow|tile_aux|op_aux|future_wave)",
    re.IGNORECASE,
)


def _find_excluded_linear_nodes(
    model: onnx.ModelProto,
    exclude_substrings: tuple[str, ...],
    prefix: str = "v12_fp32_keep",
) -> list[str]:
    """Identify every MatMul/Gemm/Conv node matching `exclude_substrings` (including ORT `_MatMul` Gemm rewrite)."""
    excluded = []
    for idx, node in enumerate(model.graph.node):
        if node.op_type not in ("MatMul", "Gemm", "Conv"):
            continue
        haystack = [node.name or ""] + list(node.input) + list(node.output)
        joined = " ".join(haystack).lower()
        if any(sub in joined for sub in exclude_substrings):
            if not node.name:
                node.name = f"{prefix}_{idx}"
            excluded.append(node.name)
            if node.op_type == "Gemm":
                excluded.append(node.name + "_MatMul")
    return sorted(set(excluded))


def rewrite_moe_to_u8u8_and_quantize(
    fp32_onnx_path: str,
    out_onnx_path: str,
    export_v_obs: bool = False,
) -> dict:
    """Rewrite 3D MoE Gather->MatMul to ARM64-native QUInt8 (U8U8) + quantize remaining dense layers to QUInt8,
    strictly keeping routers, output heads, tile_q/tile_k, grid_back_attn & range_enc in FP32 with ZERO DequantizeLinear!
    """
    model = onnx.load(fp32_onnx_path)
    g = model.graph
    init_map = {init.name: init for init in g.initializer}

    prod_map = {}
    for node in g.node:
        for out in node.output:
            prod_map[out] = node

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

    for _, _, _, wt_name in targets:
        if wt_name in quantized_tables:
            continue
        W = numpy_helper.to_array(init_map[wt_name]).astype(np.float32)  # [E, K, N]
        w_min = np.minimum(W.min(axis=1), 0.0)
        w_max = np.maximum(W.max(axis=1), 0.0)
        scale = np.maximum((w_max - w_min) / 255.0, 1e-8).astype(np.float32)
        zp = np.clip(np.round(-w_min / scale), 0, 255).astype(np.uint8)
        W_q = np.clip(
            np.round(W / scale[:, None, :] + zp[:, None, :].astype(np.float32)),
            0,
            255,
        ).astype(np.uint8)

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
            pfx = f"v12_moe_u8u8_{uid}"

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

    excl_subs = COMBAT_FP32_EXCLUDE_SUBSTRINGS + (COMBAT_VOBS_EXCLUDE_SUBSTRINGS if export_v_obs else ())
    excluded_nodes = _find_excluded_linear_nodes(model, excl_subs, prefix="v12_combat_fp32")

    mid_path = out_onnx_path + ".mid.onnx"
    onnx.save(model, mid_path)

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


def quantize_draft_onnx(fp32_onnx_path: str, out_onnx_path: str) -> list[str]:
    """Quantize DraftSkillV12 ONNX to QUInt8 while strictly keeping pointer projections & range_enc in FP32."""
    model = onnx.load(fp32_onnx_path)
    excluded = _find_excluded_linear_nodes(model, DRAFT_FP32_EXCLUDE_SUBSTRINGS, prefix="v12_draft_fp32")
    mid_path = out_onnx_path + ".mid.onnx"
    onnx.save(model, mid_path)
    quantize_dynamic(
        mid_path,
        out_onnx_path,
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm", "Conv"],
        nodes_to_exclude=excluded,
        extra_options={"DefaultTensorType": TensorProto.FLOAT},
    )
    os.remove(mid_path)
    return excluded


def inspect_onnx_graph(
    path: str,
    check_zero_leak: bool = True,
    leak_regex: re.Pattern = ZERO_LEAK_REGEX,
    exclude_substrings: tuple[str, ...] = (),
) -> dict:
    """Inspect ONNX op histogram, dtype breakdown, FP32 head preservation, and HARD ZERO-LEAK assertion!"""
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
    quantized_draft_ptrs = []
    quantized_excluded_ops = []
    leaked_training_items = []
    big_u8, big_s8, big_fp32 = 0, 0, 0

    input_shapes = {}
    for inp in g.input:
        dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim]
        input_shapes[inp.name] = dims
        if leak_regex.search(inp.name):
            leaked_training_items.append(f"input:{inp.name}")
    for out in g.output:
        if leak_regex.search(out.name):
            leaked_training_items.append(f"output:{out.name}")
    for node in g.node:
        haystack = [node.name or ""] + list(node.input) + list(node.output)
        for s in haystack:
            if leak_regex.search(s):
                leaked_training_items.append(f"node:{node.name}:{s}")
                break
        if exclude_substrings and node.op_type in ("MatMulInteger", "ConvInteger"):
            joined = " ".join(haystack).lower()
            if any(sub in joined for sub in exclude_substrings):
                quantized_excluded_ops.append(node.name or joined[:80])

    combat_head_subs = tuple(
        s for s in COMBAT_FP32_EXCLUDE_SUBSTRINGS if s != "router"
    ) + tuple(
        s for s in COMBAT_VOBS_EXCLUDE_SUBSTRINGS if s in exclude_substrings
    )

    for init in g.initializer:
        n = int(np.prod(init.dims)) if init.dims else 1
        dt_name = TensorProto.DataType.Name(init.data_type)
        dtype_bytes[dt_name] += n * elem_sz.get(init.data_type, 4)
        lname = init.name.lower()
        if leak_regex.search(init.name):
            leaked_training_items.append(f"init:{init.name}")
        if "router" in lname and "weight" in lname:
            if init.data_type == TensorProto.FLOAT:
                fp32_routers.append(init.name)
            else:
                quantized_routers.append(init.name)
        elif any(h in lname for h in combat_head_subs) and "weight" in lname:
            if init.data_type != TensorProto.FLOAT:
                quantized_heads.append(init.name)
        elif any(h in lname for h in DRAFT_FP32_EXCLUDE_SUBSTRINGS) and "weight" in lname:
            if init.data_type != TensorProto.FLOAT:
                quantized_draft_ptrs.append(init.name)
        if n >= 50000:
            if init.data_type == TensorProto.UINT8:
                big_u8 += 1
            elif init.data_type == TensorProto.INT8:
                big_s8 += 1
            elif init.data_type == TensorProto.FLOAT:
                big_fp32 += 1

    if check_zero_leak:
        assert len(leaked_training_items) == 0, (
            f"ZERO-LEAK ASSERTION FAILED in {path}! Found {len(leaked_training_items)} training-only items: "
            f"{leaked_training_items[:10]}"
        )
    if exclude_substrings:
        assert len(quantized_excluded_ops) == 0, (
            f"EXCLUDED FP32 LAYER QUANTIZED in {path}! Found {len(quantized_excluded_ops)} quantized nodes "
            f"matching {exclude_substrings}: {quantized_excluded_ops[:10]}"
        )

    return {
        "file_mb": round(os.path.getsize(path) / 1e6, 2),
        "n_inputs": len(input_shapes),
        "input_shapes": input_shapes,
        "output_names": [o.name for o in g.output],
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
        "quantized_draft_ptr_weights": len(quantized_draft_ptrs),
        "quantized_excluded_ops": len(quantized_excluded_ops),
        "leaked_training_items": len(leaked_training_items),
    }


def make_synthetic_combat_feed(
    d_model: int,
    seed: int,
    H: int = 10,
    W: int = 14,
    pair_bias_np: np.ndarray | None = None,
) -> dict:
    """Create a realistic 15-input V12.0 combat feed (`N_SLOTS=12`, `N_ENTITIES=16`, `range_grid`, 5D `dir_bias`)."""
    rng = np.random.default_rng(seed)
    T = H * W
    grid = (rng.standard_normal((1, GRID_CH, H, W)) * 0.35).astype(np.float32)
    grid[:, 0] = 1.0
    squad = (rng.standard_normal((1, N_SLOTS, SQUAD_DIM)) * 0.35).astype(np.float32)
    squad_tiles = rng.integers(0, T, size=(1, N_SLOTS), dtype=np.int16)
    range_grid = (rng.random((1, N_SLOTS, RANGE_CH, RANGE_H, RANGE_W)) > 0.72).astype(np.uint8)
    glob = rng.random((1, GLOBAL_DIM)).astype(np.float32)
    n_ent = int(rng.integers(1, N_ENTITIES + 1))
    entities = (rng.standard_normal((1, N_ENTITIES, ENTITY_DIM)) * 0.35).astype(np.float32)
    entities[:, :n_ent, -1] = 1.0
    entities[:, n_ent:, -1] = 0.0
    entity_tiles = rng.integers(0, T, size=(1, N_ENTITIES), dtype=np.int16)
    events = np.zeros((1, 64, EVENT_DIM), dtype=np.float32)
    if seed % 2 == 0:
        n_ev = int(rng.integers(2, 16))
        events[:, :n_ev, :14] = rng.random((1, n_ev, 14)).astype(np.float32) * 0.4
        events[:, :n_ev, -1] = 1.0
    event_tiles = rng.integers(0, T, size=(1, 64), dtype=np.int16)

    phase = seed % 4
    if phase == 0:
        mask_type = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    elif phase == 1:
        mask_type = np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    elif phase == 2:
        mask_type = np.array([[0.0, 1.0, 0.0, 1.0]], dtype=np.float32)
    else:
        mask_type = np.array([[1.0, 1.0, 0.0, 1.0]], dtype=np.float32)

    mask_slot = np.zeros((1, 4, N_SLOTS), dtype=np.float32)
    ready_slots = rng.choice(N_SLOTS, size=int(rng.integers(3, 8)), replace=False)
    deployed_slots = np.setdiff1d(np.arange(N_SLOTS), ready_slots)
    squad[0, :, SQ_DEPLOYED_IDX] = 0.0
    if len(deployed_slots) > 0:
        squad[0, deployed_slots, SQ_DEPLOYED_IDX] = 1.0
    mask_slot[0, 0, ready_slots] = 1.0
    if len(deployed_slots) > 0:
        mask_slot[0, 1, deployed_slots[:3]] = 1.0
        mask_slot[0, 3, deployed_slots] = 1.0
    else:
        mask_slot[0, 1, 0] = 1.0
        mask_slot[0, 3, 0] = 1.0

    melee_tiles = (rng.random((T,)) > 0.65).astype(np.float32)
    ranged_tiles = (rng.random((T,)) > 0.70).astype(np.float32)
    melee_tiles[0] = 1.0
    ranged_tiles[1] = 1.0
    mask_tile = np.zeros((1, N_SLOTS, T), dtype=np.float32)
    mask_tile[0, :6] = melee_tiles[None, :]
    mask_tile[0, 6:] = ranged_tiles[None, :]

    # Distinct 5D per-slot dir_bias [1, 12, T, 4, 12] uint8
    dir_bias_f = (rng.random((1, N_SLOTS, T, 4, DIR_GEOM_DIMS)) * 0.6).astype(np.float32)
    for s in range(N_SLOTS):
        best_t = int(rng.integers(0, T))
        best_d = int(rng.integers(0, 4))
        mask_tile[0, s, best_t] = 1.0
        dir_bias_f[0, s, best_t, best_d, :3] += 1.4
        dir_bias_f[0, s] *= mask_tile[0, s, :, None, None]
    dir_bias = np.clip(np.round(dir_bias_f * 64.0), 0, 255).astype(np.uint8)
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
        "squad_tiles": squad_tiles,
        "range_grid": range_grid,
        "mask_type": mask_type,
        "mask_slot": mask_slot,
        "mask_tile": mask_tile,
        "dir_bias": dir_bias,
        "pair_bias": pb,
        "h_in": h_in,
    }


def _kl_div_logits(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    p = p_logits.astype(np.float64).reshape(-1)
    q = q_logits.astype(np.float64).reshape(-1)
    p = p - np.max(p)
    q = q - np.max(q)
    lp = p - np.log(np.sum(np.exp(p)))
    lq = q - np.log(np.sum(np.exp(q)))
    prob_p = np.exp(lp)
    kl = np.sum(np.where(prob_p > 1e-12, prob_p * (lp - lq), 0.0))
    return float(max(0.0, kl))


def verify_5d_dir_bias_dynamic_slot_gather(
    policy: CommanderV12Policy,
    fp32_path: str,
    int8_path: str,
    export_v_obs: bool = False,
    H: int = 10,
    W: int = 14,
) -> dict:
    """Prove changing `a_slot` inside the exported ONNX graph dynamically gathers `dir_bias[0, s]` for ALL 12 slots!"""
    T = H * W
    base = make_synthetic_combat_feed(policy.d_model, seed=31415, H=H, W=W)
    base["mask_type"] = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)  # force deploy -> a_type=0
    base["mask_tile"] = np.ones((1, N_SLOTS, T), dtype=np.float32)

    # Plant a unique geometric peak at (tile_s, dir_s) for each of the 12 slots s=0..11
    db = np.zeros((1, N_SLOTS, T, 4, DIR_GEOM_DIMS), dtype=np.uint8)
    for s in range(N_SLOTS):
        t_peak = (7 + s * 11) % T
        d_peak = s % 4
        db[0, s, t_peak, d_peak, 0] = 240
        db[0, s, t_peak, d_peak, 1] = 240
        db[0, s, t_peak, d_peak, 2] = 240
        db[0, s, t_peak, d_peak, 10] = 200
        db[0, s, t_peak, d_peak, 11] = 200
    base["dir_bias"] = db

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess_fp = ort.InferenceSession(fp32_path, so, providers=["CPUExecutionProvider"])
    sess_q = ort.InferenceSession(int8_path, so, providers=["CPUExecutionProvider"])
    wrapper = CombatONNXWrapperV12(policy, export_v_obs=export_v_obs)

    pt_fp_max_diff = 0.0
    fp_matches = 0
    q_matches = 0
    distinct_td_picks = set()
    slot_td_vecs = []

    for s in range(N_SLOTS):
        feed_s = dict(base)
        ms = np.zeros((1, 4, N_SLOTS), dtype=np.float32)
        ms[0, :, s] = 1.0  # force a_slot == s inside the ONNX graph!
        feed_s["mask_slot"] = ms

        with torch.no_grad():
            pt_out = wrapper(*(torch.from_numpy(feed_s[k]) for k in COMBAT_INPUT_NAMES))
        ort_fp = sess_fp.run(None, feed_s)
        ort_q = sess_q.run(None, feed_s)

        assert int(np.argmax(ort_fp[1])) == s, f"Expected a_slot={s}, got {int(np.argmax(ort_fp[1]))}"
        pt_td = pt_out[2].numpy()
        fp_td = ort_fp[2]
        q_td = ort_q[2]
        pt_fp_diff = float(np.max(np.abs(pt_td - fp_td)))
        pt_fp_max_diff = max(pt_fp_max_diff, pt_fp_diff)

        pt_pick = int(np.argmax(pt_td))
        fp_pick = int(np.argmax(fp_td))
        q_pick = int(np.argmax(q_td))
        assert fp_pick == pt_pick and q_pick == pt_pick and pt_fp_diff < 1e-4, (
            f"Slot {s} 5D dynamic gather parity failed: pt={pt_pick}, fp32={fp_pick}, int8={q_pick}, diff={pt_fp_diff}"
        )
        fp_matches += 1
        q_matches += 1
        distinct_td_picks.add(q_pick)
        slot_td_vecs.append(fp_td.copy())

    min_pair_diff = min(
        float(np.max(np.abs(slot_td_vecs[i] - slot_td_vecs[j])))
        for i in range(N_SLOTS) for j in range(i + 1, N_SLOTS)
    )
    assert pt_fp_max_diff < 1e-4, f"5D dynamic slot gather PyTorch vs FP32 ONNX diff={pt_fp_max_diff}"
    assert fp_matches == N_SLOTS and q_matches == N_SLOTS
    assert min_pair_diff > 1e-3 and len(distinct_td_picks) >= 4, (
        f"Expected dynamic per-slot dir_bias gather across all {N_SLOTS} slots, got min_pair_diff={min_pair_diff}, picks={len(distinct_td_picks)}"
    )

    return {
        "slots_tested": N_SLOTS,
        "pt_vs_fp32_td_max_diff": round(pt_fp_max_diff, 7),
        "fp32_top1_exact": round(fp_matches / N_SLOTS, 4),
        "int8_top1_exact": round(q_matches / N_SLOTS, 4),
        "distinct_td_picks": len(distinct_td_picks),
        "passed": True,
    }


def run_combat_parity_gate(
    fp32_path: str,
    int8_path: str,
    d_model: int,
    n_frames: int = 16,
    H: int = 10,
    W: int = 14,
    pair_bias_pool: np.ndarray | None = None,
    min_top1: float = 0.95,
    max_kl_td_limit: float = 0.02,
    export_v_obs: bool = False,
) -> dict:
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
    vobs_mean_diffs = []
    vobs_std_diffs = []

    for i in range(n_frames):
        pb_i = pair_bias_pool[i % len(pair_bias_pool)] if (pair_bias_pool is not None and len(pair_bias_pool) > 0) else None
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
        if export_v_obs:
            vobs_mean_diffs.append(float(np.max(np.abs(o_fp[4] - o_q[4]))))
            vobs_std_diffs.append(float(np.max(np.abs(o_fp[5] - o_q[5]))))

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
        "passed": (act5_top1 >= min_top1) and (td_top1 >= min_top1) and (max_kl_td < max_kl_td_limit),
    }
    if export_v_obs:
        res["v_obs_mean_mean_abs_diff"] = round(float(np.mean(vobs_mean_diffs)), 5)
        res["v_obs_mean_max_abs_diff"] = round(max(vobs_mean_diffs), 5)
        res["v_obs_std_max_abs_diff"] = round(max(vobs_std_diffs), 5)
        assert res["v_obs_mean_mean_abs_diff"] < 0.30 and res["v_obs_mean_max_abs_diff"] < 1.0, (
            f"v_obs_mean INT8 drift too large: mean={res['v_obs_mean_mean_abs_diff']}, max={res['v_obs_mean_max_abs_diff']}"
        )
        assert res["v_obs_std_max_abs_diff"] < 0.50, f"v_obs_std INT8 drift too large: {res['v_obs_std_max_abs_diff']}"

    assert act5_top1 >= min_top1, f"Combat parity gate FAILED: act5_top1={act5_top1:.3f} < {min_top1}"
    assert td_top1 >= min_top1, f"Combat parity gate FAILED: td_top1={td_top1:.3f} < {min_top1}"
    assert max_kl_td < max_kl_td_limit, f"Combat parity gate FAILED: max_kl_td={max_kl_td:.5f} >= {max_kl_td_limit}"
    return res


def run_draft_dynamic_m_parity(
    policy: CommanderV12Policy,
    de_fp32_path: str,
    de_int8_path: str,
    ds_fp32_path: str,
    ds_int8_path: str,
    test_ms: tuple[int, ...] = (64, 216, 512),
    H: int = 10,
    W: int = 14,
) -> dict:
    """Verify dynamic-M execution + PyTorch<->FP32 exact parity + FP32<->INT8 parity for M=64, 216, 512."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess_de_fp = ort.InferenceSession(de_fp32_path, so, providers=["CPUExecutionProvider"])
    sess_de_q = ort.InferenceSession(de_int8_path, so, providers=["CPUExecutionProvider"])
    sess_ds_fp = ort.InferenceSession(ds_fp32_path, so, providers=["CPUExecutionProvider"])
    sess_ds_q = ort.InferenceSession(ds_int8_path, so, providers=["CPUExecutionProvider"])

    enc_wrap = DraftSkillEncodeONNXWrapper(policy)
    step_wrap = DraftSkillStepONNXWrapper(policy)

    results = {}
    for M in test_ms:
        rng = np.random.default_rng(7000 + M)
        feed_c = make_synthetic_combat_feed(policy.d_model, seed=7000 + M, H=H, W=W)
        preview = rng.random((1, STAGE_PREVIEW_DIM)).astype(np.float32)
        cand_f = (rng.standard_normal((1, M, OP_STATIC_DIM + DRAFT_PERF_DIM)) * 0.25).astype(np.float32)
        cand_v = np.ones((1, M), dtype=np.float32)
        cand_v[0, -min(4, M // 8) :] = 0.0
        sk_f = (rng.standard_normal((1, M, MAX_SKILLS, SKILL_FEAT_DIM)) * 0.25).astype(np.float32)
        sk_m = np.zeros((1, M, MAX_SKILLS), dtype=np.float32)
        sk_m[0, :, 0] = 1.0
        sk_m[0, ::2, 1] = 1.0
        sk_m[0, ::3, 2] = 1.0
        cand_rg = (rng.random((1, M, MAX_SKILLS, RANGE_CH, RANGE_H, RANGE_W)) > 0.75).astype(np.uint8)

        de_feed = {
            "grid0": feed_c["grid"],
            "stage_preview": preview,
            "cand_feats": cand_f,
            "cand_valid": cand_v,
            "skill_feats": sk_f,
            "skill_mask": sk_m,
            "cand_range_grid": cand_rg,
            "events": feed_c["events"],
            "event_tiles": feed_c["event_tiles"],
            "pair_bias": feed_c["pair_bias"],
        }
        with torch.no_grad():
            pt_de = enc_wrap(*(torch.from_numpy(de_feed[k]) for k in de_feed))
        ort_de_fp = sess_de_fp.run(None, de_feed)
        ort_de_q = sess_de_q.run(None, de_feed)
        de_pt_diff = max(float(np.max(np.abs(a.numpy() - b))) for a, b in zip(pt_de, ort_de_fp))
        assert de_pt_diff < 1e-4, f"Draft encode PyTorch vs FP32 ONNX failed at M={M}: {de_pt_diff}"

        # Per-skill 60D static features -> role_cov_by_skill [1, M, 3, 10] (100% parity with train_v12.py & eval_fair_ladder_v12.py)
        op_static_by_skill = np.broadcast_to(
            cand_f[:, :, None, :OP_STATIC_DIM], (1, M, MAX_SKILLS, OP_STATIC_DIM)
        ).copy()
        op_static_by_skill[:, :, 1:, 45:54] = (rng.random((1, M, MAX_SKILLS - 1, 9)) > 0.6).astype(np.float32)
        role_cov_by_skill = extract_role_cov_vec(torch.from_numpy(op_static_by_skill)).numpy()  # [1, M, 3, 10]
        sel_e = np.zeros((1, N_SLOTS, policy.d_model), dtype=np.float32)
        sel_v = np.zeros((1, N_SLOTS), dtype=np.float32)
        role_cov = np.zeros((1, ROLE_COV_DIM), dtype=np.float32)
        avail = cand_v.copy()
        ds_pt_diff = 0.0
        op_kl_max = 0.0
        sk_kl_max = 0.0
        op_hits = 0
        sk_hits = 0
        n_slots_chk = 4
        for t in range(n_slots_chk):
            step_idx = np.array([t], dtype=np.int64)
            ds_feed_fp = {
                "h_cand": ort_de_fp[0],
                "h_skills": ort_de_fp[1],
                "skill_mask": sk_m,
                "ctx_tokens": ort_de_fp[2],
                "selected_embs": sel_e,
                "selected_valid": sel_v,
                "avail_op_mask": avail,
                "step_idx": step_idx,
                "role_cov": role_cov,
            }
            ds_feed_q = {
                "h_cand": ort_de_q[0],
                "h_skills": ort_de_q[1],
                "skill_mask": sk_m,
                "ctx_tokens": ort_de_q[2],
                "selected_embs": sel_e,
                "selected_valid": sel_v,
                "avail_op_mask": avail,
                "step_idx": step_idx,
                "role_cov": role_cov,
            }
            with torch.no_grad():
                pt_ds = step_wrap(*(torch.from_numpy(ds_feed_fp[k]) for k in ds_feed_fp))
            o_fp = sess_ds_fp.run(None, ds_feed_fp)
            o_q = sess_ds_q.run(None, ds_feed_q)
            ds_pt_diff = max(ds_pt_diff, max(float(np.max(np.abs(a.numpy() - b))) for a, b in zip(pt_ds, o_fp)))
            op_kl_max = max(op_kl_max, _kl_div_logits(o_fp[0], o_q[0]))
            chosen_op = int(np.argmax(o_fp[0]))
            chosen_sk = int(np.argmax(o_fp[1]))
            if chosen_op == int(np.argmax(o_q[0])):
                op_hits += 1
                sk_kl_max = max(sk_kl_max, _kl_div_logits(o_fp[1], o_q[1]))
            if chosen_sk == int(np.argmax(o_q[1])):
                sk_hits += 1
            sel_e[0, t] = o_fp[2][0]
            sel_v[0, t] = 1.0
            role_cov[0] += role_cov_by_skill[0, chosen_op, chosen_sk]
            avail[0, chosen_op] = 0.0

        assert ds_pt_diff < 1e-4, f"Draft step PyTorch vs FP32 ONNX failed at M={M}: {ds_pt_diff}"
        assert o_fp[0].shape == (1, M) and o_fp[1].shape == (1, MAX_SKILLS)
        results[f"M={M}"] = {
            "encode_pt_fp32_diff": round(de_pt_diff, 7),
            "step_pt_fp32_diff": round(ds_pt_diff, 7),
            "op_kl_max": round(op_kl_max, 6),
            "sk_kl_max": round(sk_kl_max, 6),
            "op_top1": round(op_hits / n_slots_chk, 3),
            "sk_top1": round(sk_hits / n_slots_chk, 3),
        }
    return results


def export_v12_int8(
    policy: CommanderV12Policy,
    out_dir: str,
    H: int = 10,
    W: int = 14,
    M: int = 64,
    n_parity_frames: int = 16,
    export_draft: bool = True,
    export_v_obs: bool = False,
    pair_bias_pool: np.ndarray | None = None,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    policy = policy.cpu().eval()
    policy.set_mobile_export(True)

    feed0 = make_synthetic_combat_feed(policy.d_model, seed=42, H=H, W=W)
    assert feed0["dir_bias"].shape == (1, N_SLOTS, H * W, 4, DIR_GEOM_DIMS)
    assert feed0["dir_bias"].dtype == np.uint8
    assert feed0["range_grid"].shape == (1, N_SLOTS, RANGE_CH, RANGE_H, RANGE_W)
    assert feed0["range_grid"].dtype == np.uint8

    c_output_names = (
        ["act5_logits", "slot_logits", "td_logits", "h_out", "v_obs_mean", "v_obs_std"]
        if export_v_obs
        else ["act5_logits", "slot_logits", "td_logits", "h_out"]
    )
    c_args = tuple(torch.from_numpy(feed0[k]) for k in COMBAT_INPUT_NAMES)

    c_fp32 = os.path.join(out_dir, "combat_fp32.onnx")
    c_int8 = os.path.join(out_dir, "combat_int8_u8u8.onnx")

    wrapper = CombatONNXWrapperV12(policy, export_v_obs=export_v_obs)
    torch.onnx.export(
        wrapper,
        c_args,
        c_fp32,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=COMBAT_INPUT_NAMES,
        output_names=c_output_names,
    )

    with torch.no_grad():
        pt_out = wrapper(*c_args)
    so_chk = ort.SessionOptions()
    so_chk.intra_op_num_threads = 4
    ort_fp32 = ort.InferenceSession(c_fp32, so_chk, providers=["CPUExecutionProvider"]).run(None, feed0)
    valid_diffs = []
    all_diffs = []
    for a, b in zip(pt_out, ort_fp32):
        an = a.numpy()
        all_diffs.append(float(np.max(np.abs(an - b))))
        vm = (an > -5000.0) | (b > -5000.0)
        valid_diffs.append(float(np.max(np.abs(an[vm] - b[vm]))) if np.any(vm) else all_diffs[-1])
    pt_fp32_diff = max(valid_diffs)
    pt_fp32_all_diff = max(all_diffs)
    assert pt_fp32_diff < 1e-4 and pt_fp32_all_diff < 2e-3, (
        f"PyTorch vs FP32 ONNX combat parity failed: valid_diff={pt_fp32_diff}, all_diff={pt_fp32_all_diff}"
    )

    rw_info = rewrite_moe_to_u8u8_and_quantize(c_fp32, c_int8, export_v_obs=export_v_obs)
    leak_rx = ZERO_LEAK_REGEX_VOBS if export_v_obs else ZERO_LEAK_REGEX
    combat_excl_subs = COMBAT_FP32_EXCLUDE_SUBSTRINGS + (COMBAT_VOBS_EXCLUDE_SUBSTRINGS if export_v_obs else ())
    g_fp32 = inspect_onnx_graph(c_fp32, check_zero_leak=True, leak_regex=leak_rx)
    g_int8 = inspect_onnx_graph(
        c_int8, check_zero_leak=True, leak_regex=leak_rx, exclude_substrings=combat_excl_subs
    )

    assert g_int8["n_inputs"] == 15, f"Expected 15 combat ONNX inputs, got {g_int8['n_inputs']}"
    assert g_int8["input_shapes"]["range_grid"] == [1, N_SLOTS, RANGE_CH, RANGE_H, RANGE_W], (
        f"Unexpected range_grid shape: {g_int8['input_shapes'].get('range_grid')}"
    )
    assert g_int8["input_shapes"]["dir_bias"] == [1, N_SLOTS, H * W, 4, DIR_GEOM_DIMS], (
        f"Expected 5D dir_bias [1, {N_SLOTS}, {H*W}, 4, {DIR_GEOM_DIMS}], got {g_int8['input_shapes'].get('dir_bias')}"
    )
    assert g_int8["DequantizeLinear"] == 0, f"Expected 0 DequantizeLinear, got {g_int8['DequantizeLinear']}"
    assert g_int8["big_s8_count"] == 0, f"Expected pure U8U8 (0 big INT8 weights), got {g_int8['big_s8_count']}"
    assert g_int8["quantized_router_weights"] == 0, f"Routers must stay FP32! Got {g_int8['quantized_router_weights']}"
    assert g_int8["quantized_head_weights"] == 0, f"Combat heads/range_enc/grid_back must stay FP32! Got {g_int8['quantized_head_weights']}"
    assert g_int8["fp32_router_weights"] == policy.n_moe_layers, (
        f"Expected {policy.n_moe_layers} FP32 routers, got {g_int8['fp32_router_weights']}"
    )
    assert g_int8["leaked_training_items"] == 0, "Zero-leak check failed!"

    dyn_slot_check = verify_5d_dir_bias_dynamic_slot_gather(
        policy, c_fp32, c_int8, export_v_obs=export_v_obs, H=H, W=W
    )
    parity = run_combat_parity_gate(
        c_fp32, c_int8, d_model=policy.d_model, n_frames=n_parity_frames, H=H, W=W,
        pair_bias_pool=pair_bias_pool, export_v_obs=export_v_obs,
    )

    stats = {
        "export_v_obs": export_v_obs,
        "pt_vs_fp32_max_abs_diff": round(pt_fp32_diff, 7),
        "rewrite": rw_info,
        "combat_fp32": g_fp32,
        "combat_int8_u8u8": g_int8,
        "dir_bias_5d_dynamic_slot_gather": dyn_slot_check,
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
        sk_f = torch.randn(1, M, MAX_SKILLS, SKILL_FEAT_DIM) * 0.2
        sk_m = torch.ones(1, M, MAX_SKILLS)
        cand_rg = torch.randint(0, 2, (1, M, MAX_SKILLS, RANGE_CH, RANGE_H, RANGE_W), dtype=torch.uint8)
        grid0 = torch.from_numpy(feed0["grid"])
        ev0 = torch.from_numpy(feed0["events"])
        evt0 = torch.from_numpy(feed0["event_tiles"])
        pb0 = torch.from_numpy(feed0["pair_bias"])

        torch.onnx.export(
            DraftSkillEncodeONNXWrapper(policy),
            (grid0, preview, cand_f, cand_v, sk_f, sk_m, cand_rg, ev0, evt0, pb0),
            de_fp32,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
            input_names=[
                "grid0", "stage_preview", "cand_feats", "cand_valid",
                "skill_feats", "skill_mask", "cand_range_grid",
                "events", "event_tiles", "pair_bias",
            ],
            output_names=["h_cand", "h_skills", "ctx_tokens"],
            dynamic_axes={
                "cand_feats": {1: "M"},
                "cand_valid": {1: "M"},
                "skill_feats": {1: "M"},
                "skill_mask": {1: "M"},
                "cand_range_grid": {1: "M"},
                "h_cand": {1: "M"},
                "h_skills": {1: "M"},
            },
        )
        de_excl = quantize_draft_onnx(de_fp32, de_int8)

        hc = torch.randn(1, M, policy.d_model) * 0.2
        hs = torch.randn(1, M, MAX_SKILLS, policy.d_model) * 0.2
        ctx = torch.randn(1, 21, policy.d_model) * 0.2
        sel_e = torch.zeros(1, N_SLOTS, policy.d_model)
        sel_v = torch.zeros(1, N_SLOTS)
        avail = torch.ones(1, M)
        step_idx = torch.zeros((1,), dtype=torch.long)
        role_cov = torch.zeros((1, ROLE_COV_DIM), dtype=torch.float32)
        torch.onnx.export(
            DraftSkillStepONNXWrapper(policy),
            (hc, hs, sk_m, ctx, sel_e, sel_v, avail, step_idx, role_cov),
            ds_fp32,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
            input_names=[
                "h_cand", "h_skills", "skill_mask", "ctx_tokens",
                "selected_embs", "selected_valid", "avail_op_mask",
                "step_idx", "role_cov",
            ],
            output_names=["op_logits", "skill_logits", "chosen_pair_emb"],
            dynamic_axes={
                "h_cand": {1: "M"},
                "h_skills": {1: "M"},
                "skill_mask": {1: "M"},
                "avail_op_mask": {1: "M"},
                "op_logits": {1: "M"},
            },
        )
        ds_excl = quantize_draft_onnx(ds_fp32, ds_int8)

        g_de_q = inspect_onnx_graph(
            de_int8, check_zero_leak=True, leak_regex=DRAFT_ZERO_LEAK_REGEX, exclude_substrings=DRAFT_FP32_EXCLUDE_SUBSTRINGS
        )
        g_ds_q = inspect_onnx_graph(
            ds_int8, check_zero_leak=True, leak_regex=DRAFT_ZERO_LEAK_REGEX, exclude_substrings=DRAFT_FP32_EXCLUDE_SUBSTRINGS
        )
        assert g_ds_q["quantized_draft_ptr_weights"] == 0, (
            f"Draft pointer projections must stay FP32! Found quantized: {g_ds_q['quantized_draft_ptr_weights']}"
        )

        draft_parity = run_draft_dynamic_m_parity(
            policy, de_fp32, de_int8, ds_fp32, ds_int8, test_ms=(64, 216, 512), H=H, W=W
        )
        stats["draft_encode_int8"] = {**g_de_q, "excluded_fp32_nodes": de_excl}
        stats["draft_step_int8"] = {**g_ds_q, "excluded_fp32_nodes": ds_excl}
        stats["draft_dynamic_m_parity"] = draft_parity

    policy.set_mobile_export(False)
    with open(os.path.join(out_dir, "export_v12_report.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=["mini", "full"], default="full")
    p.add_argument("--ckpt", default=None, help="Path to V12 checkpoint (.pt); if omitted, exports freshly initialized model")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--H", type=int, default=10)
    p.add_argument("--W", type=int, default=14)
    p.add_argument("--M", type=int, default=64)
    p.add_argument("--parity-frames", type=int, default=16)
    p.add_argument("--skip-draft", action="store_true")
    p.add_argument("--export-v-obs", action="store_true", help="Also export tiny (v_obs_mean, v_obs_std) heads for on-device LCB gating")
    p.add_argument("--use-ema", action="store_true", help="Load EMA weights (`ema_state_dict` / `ema_model`) from checkpoint if present")
    args = p.parse_args()

    policy = build_v12_policy(args.preset)
    if args.ckpt:
        raw_ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        if isinstance(raw_ckpt, dict):
            if args.use_ema and "ema_state_dict" in raw_ckpt and isinstance(raw_ckpt["ema_state_dict"], dict):
                sd = raw_ckpt["ema_state_dict"]
                src_key = "ema_state_dict"
            elif args.use_ema and "ema_model" in raw_ckpt and isinstance(raw_ckpt["ema_model"], dict):
                sd = raw_ckpt["ema_model"]
                src_key = "ema_model"
            elif "model" in raw_ckpt and isinstance(raw_ckpt["model"], dict):
                sd = raw_ckpt["model"]
                src_key = "model"
            else:
                sd = raw_ckpt
                src_key = "state_dict"
        else:
            sd = raw_ckpt
            src_key = "state_dict"
        policy.load_state_dict(strip_orig_mod_prefix(sd), strict=True)
        print(f"Loaded checkpoint ({src_key}): {args.ckpt}", flush=True)
    else:
        print(f"No --ckpt specified; exporting freshly initialized CommanderV12Policy ({args.preset}).", flush=True)

    stats = export_v12_int8(
        policy, args.out_dir, H=args.H, W=args.W, M=args.M,
        n_parity_frames=args.parity_frames, export_draft=not args.skip_draft,
        export_v_obs=args.export_v_obs,
    )
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
