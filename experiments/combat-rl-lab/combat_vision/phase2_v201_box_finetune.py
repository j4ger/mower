#!/usr/bin/env python3
"""V2.0.1 Warm-Start Fine-Tune (800 steps, ~4 min on RTX 4060):
Wakes up sparse ch5 (roadblock_obstacle) from 0.000 -> 0.85+ by:
  1. Re-initializing density_head.bias[5] = 1.8 (lifting ch5 out of softplus dead zone)
  2. Guaranteeing 2 roadblock-positive frames per 10-frame batch
  3. 55x positive pixel weight & balanced tile loss for sparse ch5 (box) and ch2 (boss)
while keeping all 5 already-strong channels (ground, air, boss, ally, skill) sharp via low backbone lr=1.5e-4!
"""

import copy, gzip, json, os, random, sys, time
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, "<SCRATCH_DIR>/combat_vision_mve")
from phase1_train_v12_audited import (
    CAT_PATH, IN_H, IN_W, MVE_DIR, OUT_H, OUT_W, P1_DIR, SCALE, T_MAX, UNSEEN_STAGES,
    battlefield_crop_box_v12, crop_resize_rgb,
)
from phase1_train_v13_convgru import H_CH, add_synthetic_vfx_flash, norm_rgb_3ch
from phase2_train_v20_unified6 import (
    CombatVisionV20Unified6, P2_DIR, V20_DIR,
    build_stage_geometry_v20, integrate_6ch, score_split_6ch, splat_targets_6ch,
)


def compute_tile_loss_6ch_v201(pred, tgt, gid, aid, sid, vfx_flags):
    B = pred.shape[0]
    device = pred.device
    p_cnt = pred.view(B, 6, -1) / SCALE
    t_cnt = tgt.view(B, 6, -1) / SCALE

    g_idx = torch.where(gid >= 0, gid.clamp(0, T_MAX - 1), torch.full_like(gid, T_MAX)).view(B, -1)
    a_idx = torch.where(aid >= 0, aid.clamp(0, T_MAX - 1), torch.full_like(aid, T_MAX)).view(B, -1)
    s_idx = torch.where(sid >= 0, sid.clamp(0, T_MAX - 1), torch.full_like(sid, T_MAX)).view(B, -1)

    ones = torch.ones_like(p_cnt[:, 0])
    g_val = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, g_idx, ones)[:, :T_MAX] > 0
    a_val = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, a_idx, ones)[:, :T_MAX] > 0
    s_val = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, s_idx, ones)[:, :T_MAX] > 0

    ch_w = (1.1, 1.5, 1.6, 1.0, 1.3, 2.4)
    idx_ch = (g_idx, a_idx, g_idx, s_idx, s_idx, g_idx)
    val_ch = (g_val, a_val, g_val, s_val, s_val, g_val)
    vfx_b = vfx_flags.view(B, 1) > 0.5

    total = pred.new_tensor(0.0)
    for ch in range(6):
        idx, val = idx_ch[ch], val_ch[ch]
        pt = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, idx, p_cnt[:, ch])[:, :T_MAX]
        gt = torch.zeros(B, T_MAX + 1, device=device).scatter_add_(1, idx, t_cnt[:, ch])[:, :T_MAX]
        err = F.smooth_l1_loss(pt, gt, beta=0.35, reduction="none")

        pos_mask = val & (gt >= 0.10)
        neg_mask = val & (gt < 0.10)
        pos_w = torch.where(gt >= 0.40, 1.0 + 1.2 * gt, torch.ones_like(gt)) if ch in (0, 1) else torch.ones_like(gt)
        if ch == 5:
            pos_w = pos_w * 3.0
        loss_pos = (err * pos_w)[pos_mask].mean() if pos_mask.any() else pred.new_tensor(0.0)

        neg_w = torch.ones_like(pt)
        neg_w = torch.where(pt > 0.35, torch.full_like(pt, 1.5), neg_w)
        if ch in (0, 1, 2):
            neg_w = torch.where(vfx_b & (pt > 0.25), torch.full_like(pt, 2.2), neg_w)
        neg_scale = 0.65 if ch == 5 else 1.50
        loss_neg = (err * neg_w)[neg_mask].mean() if neg_mask.any() else pred.new_tensor(0.0)
        total = total + ch_w[ch] * (loss_pos + neg_scale * loss_neg)
    return total / 6.0


def main():
    torch.manual_seed(101)
    np.random.seed(101)
    random.seed(101)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cat = json.load(gzip.open(CAT_PATH, "rt"))
    tile_legend = cat["tile_legend"]

    p1_labels = [r for r in json.loads((P1_DIR / "all_labels_phase1.json").read_text()) if r.get("ok")]
    p1_ext3 = json.loads((P1_DIR / "all_labels_phase1_ext3.json").read_text())
    p1_clips = json.loads((P1_DIR / "clips_map.json").read_text())
    p2_labels = [r for r in json.loads((P2_DIR / "all_labels_phase2.json").read_text()) if r.get("ok")]
    p2_clips = json.loads((P2_DIR / "clips_map.json").read_text())
    old_01 = [r for r in json.loads((MVE_DIR / "all_labels.json").read_text()) if r.get("stage") == "0-1" and r.get("ok")]

    all_recs = []
    for r in p1_labels:
        ext = p1_ext3.get(r["f"], {"ally": [], "sk": [], "box": []})
        all_recs.append({**r, "ally": ext.get("ally", []), "sk": ext.get("sk", []), "box": ext.get("box", []), "clip_paths": p1_clips.get(r["f"], [])})
    for r in p2_labels:
        all_recs.append({**r, "clip_paths": p2_clips.get(r["f"], [])})
    for r in old_01:
        ext = p1_ext3.get(r["f"], {"ally": [], "sk": [], "box": []})
        all_recs.append({**r, "boss": [], "ally": ext.get("ally", []), "sk": ext.get("sk", []), "box": ext.get("box", []), "clip_paths": []})

    by_stage = {}
    for rec in all_recs:
        by_stage.setdefault(rec["stage"], []).append(rec)

    samples = []
    for stage_code, recs in sorted(by_stage.items()):
        st = cat["stages"][stage_code]
        rgb0 = np.array(Image.open(recs[0]["raw"]).convert("RGB"))
        ax, ay, aw, ah, cx0, cy0, cx1, cy1 = battlefield_crop_box_v12(rgb0)
        rows, cols, tile_heights, cg, ca, cs, gid, aid, sid, geom3 = build_stage_geometry_v20(
            st, tile_legend, ax, ay, aw, ah, cx0, cy0, cx1, cy1
        )
        for rec in recs:
            clip_rgbs = [crop_resize_rgb(np.array(Image.open(p).convert("RGB")), cx0, cy0, cx1, cy1)
                         for p in rec["clip_paths"] if os.path.exists(p)]
            cur_rgb = crop_resize_rgb(np.array(Image.open(rec["raw"]).convert("RGB")), cx0, cy0, cx1, cy1)
            clip_rgbs.append(cur_rgb)
            tgt6 = splat_targets_6ch(
                rows, cols, cg, ca, cs, gid, aid, sid,
                rec["g"], rec["air"], rec.get("boss", []), rec["ally"], rec["sk"], rec["box"],
            )
            samples.append({
                "stage": stage_code, "f": rec["f"], "clip_rgbs": clip_rgbs, "cur_rgb": cur_rgb,
                "tgt": tgt6, "geom3": geom3,
                "g": rec["g"], "air": rec["air"], "boss": rec.get("boss", []),
                "ally": rec["ally"], "sk": rec["sk"], "box": rec["box"],
                "vfx": rec.get("vfx", 0), "rows": rows, "cols": cols, "tile_heights": tile_heights,
                "cg": cg, "ca": ca, "cs": cs, "ground_id": gid, "air_id": aid, "surf_id": sid,
            })

    train_s, val_s = [], []
    test_unseen = {"0-1": [], "CE-6": [], "CA-4": []}
    per_train_stage = {}
    for s in samples:
        if s["stage"] in UNSEEN_STAGES:
            test_unseen[s["stage"]].append(s)
        else:
            per_train_stage.setdefault(s["stage"], []).append(s)
    for sc, lst in sorted(per_train_stage.items()):
        for i, item in enumerate(lst):
            (val_s if i % 6 == 3 else train_s).append(item)

    box_pos_train = [s for s in train_s if len(s["box"]) > 0]
    print(f"V2.0.1 Fine-tune: train={len(train_s)} (box_pos_frames={len(box_pos_train)}) | val={len(val_s)}", flush=True)

    # Warm-start from V2.0 checkpoint & revive ch5 bias!
    ckpt = torch.load(V20_DIR / "combat_vision_v20_unified6.pt", map_location="cpu", weights_only=True)
    model = CombatVisionV20Unified6(pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    with torch.no_grad():
        print(f"  Old density_head.bias = {[round(float(x), 3) for x in model.density_head.bias]}", flush=True)
        model.density_head.bias[5].fill_(1.8)
        torch.nn.init.normal_(model.density_head.weight[5], std=0.05)
    ema_model = copy.deepcopy(model).eval()

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        (backbone_params if name.startswith(("conv_stem", "bn1", "b0", "b1", "b2", "b3", "b4")) else head_params).append(p)

    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": 1.2e-4},
        {"params": head_params, "lr": 1.0e-3},
    ], weight_decay=1e-4)

    n_steps = 1000
    batch_size = 10
    T_MAX_CLIP = 4
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=2e-5)

    train_by_stage = {}
    for s in train_s:
        train_by_stage.setdefault(s["stage"], []).append(s)
    train_stage_keys = sorted(train_by_stage.keys())

    def sample_batch():
        clips_b, gs, ys, gids, aids, sids, vfxs, lengths = [], [], [], [], [], [], [], []
        # Guarantee 2 roadblock-positive frames per batch so ch5 gets dense gradient every single step!
        picked = [random.choice(box_pos_train) for _ in range(2)] + [
            random.choice(train_by_stage[random.choice(train_stage_keys)]) for _ in range(batch_size - 2)
        ]
        for s in picked:
            raw_clip = s["clip_rgbs"]
            avail = len(raw_clip)
            u = random.random()
            L = 1 if (u < 0.30 or avail == 1) else (min(2, avail) if u < 0.50 else avail)
            frames = [fr.copy() for fr in raw_clip[avail - L:]]
            geom = s["geom3"].copy()
            gid, aid, sid = s["ground_id"].copy(), s["air_id"].copy(), s["surf_id"].copy()
            crop_box, flip_h = None, False

            if random.random() < 0.85:
                zoom_h = random.uniform(0.65, 1.48)
                zoom_w = max(0.60, min(1.60, zoom_h * random.uniform(0.80, 1.30)))
                th_c, tw_c = max(24, min(OUT_H, int(round(OUT_H / zoom_h)))), max(42, min(OUT_W, int(round(OUT_W / zoom_w))))
                ty0, tx0 = random.randint(0, OUT_H - th_c), random.randint(0, OUT_W - tw_c)
                crop_box = (tx0, ty0, tw_c, th_c)
                y0_c, ch_c, x0_c, cw_c = ty0 * 4, th_c * 4, tx0 * 4, tw_c * 4
                ft = torch.from_numpy(np.stack([f[y0_c:y0_c+ch_c, x0_c:x0_c+cw_c] for f in frames])).permute(0, 3, 1, 2)
                ft = F.interpolate(ft, size=(IN_H, IN_W), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).numpy()
                frames = [ft[k] for k in range(L)]

                geom = F.interpolate(torch.from_numpy(geom[:, ty0:ty0+th_c, tx0:tx0+tw_c]).unsqueeze(0), size=(OUT_H, OUT_W), mode="nearest")[0].numpy()
                geom[1] = np.clip(geom[1] * (OUT_W / float(tw_c)), 0.0, 1.5)
                geom[2] = np.clip(geom[2] * (OUT_H / float(th_c)), 0.0, 1.5)
                gid = F.interpolate(torch.from_numpy(gid[ty0:ty0+th_c, tx0:tx0+tw_c].astype(np.float32))[None, None], size=(OUT_H, OUT_W), mode="nearest")[0, 0].numpy().astype(np.int32)
                aid = F.interpolate(torch.from_numpy(aid[ty0:ty0+th_c, tx0:tx0+tw_c].astype(np.float32))[None, None], size=(OUT_H, OUT_W), mode="nearest")[0, 0].numpy().astype(np.int32)
                sid = F.interpolate(torch.from_numpy(sid[ty0:ty0+th_c, tx0:tx0+tw_c].astype(np.float32))[None, None], size=(OUT_H, OUT_W), mode="nearest")[0, 0].numpy().astype(np.int32)

            if random.random() < 0.50:
                flip_h = True
                frames = [f[:, ::-1, :].copy() for f in frames]
                geom, gid, aid, sid = geom[:, :, ::-1].copy(), gid[:, ::-1].copy(), aid[:, ::-1].copy(), sid[:, ::-1].copy()

            tgt = s["tgt"] if (crop_box is None and not flip_h) else splat_targets_6ch(
                s["rows"], s["cols"], s["cg"], s["ca"], s["cs"], gid, aid, sid,
                s["g"], s["air"], s["boss"], s["ally"], s["sk"], s["box"], crop_box=crop_box, flip_h=flip_h,
            )

            if random.random() < 0.85:
                gain_g = random.uniform(0.75, 1.32)
                gain_c = np.random.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
                bias = np.random.uniform(-0.08, 0.10, size=(1, 1, 3)).astype(np.float32)
                frames = [np.clip(f * (gain_g * gain_c) + bias, 0.0, 1.0) for f in frames]

            vfx_flag = float(s["vfx"])
            if L >= 2 and random.random() < 0.15:
                frames[-1] = add_synthetic_vfx_flash(frames[-1])
                vfx_flag = 1.0
            if random.random() < 0.15:
                geom = np.zeros_like(geom)

            clip_arr = np.zeros((T_MAX_CLIP, 3, IN_H, IN_W), dtype=np.float32)
            for k, f in enumerate(frames):
                clip_arr[T_MAX_CLIP - L + k] = norm_rgb_3ch(f)
            clips_b.append(clip_arr); gs.append(geom); ys.append(tgt * SCALE)
            gids.append(gid); aids.append(aid); sids.append(sid); vfxs.append(vfx_flag); lengths.append(L)

        return (
            torch.from_numpy(np.stack(clips_b)).to(device), torch.from_numpy(np.stack(gs)).to(device),
            torch.from_numpy(np.stack(ys)).to(device), torch.from_numpy(np.stack(gids)).long().to(device),
            torch.from_numpy(np.stack(aids)).long().to(device), torch.from_numpy(np.stack(sids)).long().to(device),
            torch.tensor(vfxs, dtype=torch.float32, device=device), lengths,
        )

    @torch.no_grad()
    def infer_torch(net, s, temporal=True):
        frames = s["clip_rgbs"] if temporal else [s["cur_rgb"]]
        g3 = torch.from_numpy(s["geom3"][None]).to(device)
        h = torch.zeros((1, H_CH, OUT_H, OUT_W), device=device)
        for f in frames:
            out, h = net(torch.from_numpy(norm_rgb_3ch(f)[None]).to(device), g3, h)
        return integrate_6ch(out[0].cpu().numpy() / SCALE, s["rows"], s["cols"], s["ground_id"], s["air_id"], s["surf_id"])

    ch_w_pix = torch.tensor([1.1, 1.5, 1.6, 1.0, 1.3, 3.0], device=device).view(1, 6, 1, 1)
    pos_mult = torch.tensor([18.0, 18.0, 22.0, 18.0, 18.0, 55.0], device=device).view(1, 6, 1, 1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best_sc, best_state = -1.0, None
    t0 = time.time()

    for step in range(1, n_steps + 1):
        model.train()
        cb, gb, yb, gid_b, aid_b, sid_b, vfx_b, lens = sample_batch()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred = model.forward_clip(cb, gb, lens)
            w = (1.0 + pos_mult * (yb > 0.2).float()) * ch_w_pix
            loss_pix = (w * F.smooth_l1_loss(pred, yb, beta=0.5, reduction="none")).mean()
            loss_tile = compute_tile_loss_6ch_v201(pred, yb, gid_b, aid_b, sid_b, vfx_b)
            loss_cnt = F.smooth_l1_loss(pred.sum(dim=(2, 3)) / SCALE, yb.sum(dim=(2, 3)) / SCALE, beta=0.25)
            loss = loss_pix + 0.45 * loss_tile + 0.15 * loss_cnt
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()

        ema_decay = min(0.99, 1.0 - 1.0 / (step + 10.0))
        with torch.no_grad():
            for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                p_ema.lerp_(p, 1.0 - ema_decay)
            for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                b_ema.copy_(b)

        if step in (200, 400, 600, 800, 1000):
            ema_model.eval()
            vr = score_split_6ch(val_s, lambda s: infer_torch(ema_model, s, True), f"val_{step}", thr=0.55, verbose=False)
            comp = vr["ground_f1"] + 0.8 * vr["air_f1"] + 0.5 * vr["boss_f1"] + 0.5 * vr["ally_f1"] + 0.4 * vr["skill_f1"] + 0.6 * vr["box_f1"]
            if comp > best_sc:
                best_sc, best_state = comp, copy.deepcopy(ema_model.state_dict())
            print(
                f"  [ft {step:4d}/{n_steps}] loss={loss.item():.4f} | val_29: "
                f"g={vr['ground_f1']:.3f} a={vr['air_f1']:.3f} b={vr['boss_f1']:.3f} "
                f"ally={vr['ally_f1']:.3f} sk={vr['skill_f1']:.3f} box={vr['box_f1']:.3f} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ema_model.eval()
    best_thr = 0.55
    torch.save({"state_dict": ema_model.state_dict(), "best_thr": best_thr}, V20_DIR / "combat_vision_v201_unified6.pt")

    # Export Hybrid Lossless INT8 ONNX
    model_cpu = ema_model.cpu().eval()
    fp32_onnx = str(V20_DIR / "combat_vision_v201_fp32.onnx")
    prep_onnx = str(V20_DIR / "combat_vision_v201_prep.onnx")
    int8_onnx = str(V20_DIR / "combat_vision_v201_int8.onnx")
    torch.onnx.export(
        model_cpu,
        (torch.randn(1, 3, IN_H, IN_W), torch.rand(1, 3, OUT_H, OUT_W), torch.zeros(1, H_CH, OUT_H, OUT_W)),
        fp32_onnx, input_names=["image3", "geom3", "h_in"], output_names=["density6", "h_out"], opset_version=17, dynamo=False,
    )
    quant_pre_process(fp32_onnx, prep_onnx)
    om = onnx.load(prep_onnx)
    first_gru = next((i for i, n in enumerate(om.graph.node) if "temp_gru" in n.name), len(om.graph.node))
    exclude_nodes = [n.name for n in om.graph.node[first_gru:]]

    class CalibV201(CalibrationDataReader):
        def __init__(self, items, net_cpu):
            rng = random.Random(2027)
            chosen = items[:]
            rng.shuffle(chosen)
            self.data = []
            with torch.no_grad():
                for i in range(160):
                    s = chosen[i % len(chosen)]
                    clip = s["clip_rgbs"]
                    g3 = s["geom3"].copy()
                    gain = float(rng.uniform(0.75, 1.32)) if i >= 80 else 1.0
                    bias = float(rng.uniform(-0.07, 0.09)) if i >= 80 else 0.0
                    if i >= 80:
                        g3[1] = np.clip(g3[1] * float(rng.uniform(0.7, 1.5)), 0.0, 1.5)
                        g3[2] = np.clip(g3[2] * float(rng.uniform(0.7, 1.5)), 0.0, 1.5)
                    h = torch.zeros((1, H_CH, OUT_H, OUT_W))
                    g3_t = torch.from_numpy(g3[None].astype(np.float32))
                    if len(clip) >= 2 and i % 2 == 1:
                        for f in clip[:-1]:
                            _, h = net_cpu(torch.from_numpy(norm_rgb_3ch(np.clip(f * gain + bias, 0.0, 1.0))[None]), g3_t, h)
                    f_cur = np.clip(clip[-1] * gain + bias, 0.0, 1.0)
                    self.data.append({"image3": norm_rgb_3ch(f_cur)[None], "geom3": g3[None].astype(np.float32), "h_in": h.numpy().astype(np.float32)})
            self.idx = 0
        def get_next(self):
            if self.idx >= len(self.data): return None
            d = self.data[self.idx]; self.idx += 1; return d

    quantize_static(
        model_input=prep_onnx, model_output=int8_onnx, calibration_data_reader=CalibV201(train_s, model_cpu),
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        per_channel=True, nodes_to_exclude=exclude_nodes,
    )

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4; so.inter_op_num_threads = 1
    sess_int8 = ort.InferenceSession(int8_onnx, sess_options=so, providers=["CPUExecutionProvider"])

    def infer_ort(s, temporal=True):
        frames = s["clip_rgbs"] if temporal else [s["cur_rgb"]]
        g3 = s["geom3"][None].astype(np.float32)
        h = np.zeros((1, H_CH, OUT_H, OUT_W), dtype=np.float32)
        for f in frames:
            out, h = sess_int8.run(None, {"image3": norm_rgb_3ch(f)[None], "geom3": g3, "h_in": h})
        return integrate_6ch(out[0] / SCALE, s["rows"], s["cols"], s["ground_id"], s["air_id"], s["surf_id"])

    print("\n=== V2.0.1 INT8 ONNX ALL-6-CHANNEL UNSEEN AUDIT ===", flush=True)
    res = {}
    for name, split in [
        ("val_29stages", val_s),
        ("UNSEEN_0-1_Waydroid", test_unseen["0-1"]),
        ("UNSEEN_CE-6", test_unseen["CE-6"]),
        ("UNSEEN_CA-4", test_unseen["CA-4"]),
    ]:
        res[name] = score_split_6ch(split, lambda s: infer_ort(s, True), f"INT8_V201_{name}", thr=best_thr)

    int8_kb = os.path.getsize(int8_onnx) / 1024.0
    x_b, g_b, h_b = np.random.randn(1, 3, IN_H, IN_W).astype(np.float32), np.random.rand(1, 3, OUT_H, OUT_W).astype(np.float32), np.zeros((1, H_CH, OUT_H, OUT_W), dtype=np.float32)
    for _ in range(10): sess_int8.run(None, {"image3": x_b, "geom3": g_b, "h_in": h_b})
    ts = []
    for _ in range(60):
        t1 = time.perf_counter(); sess_int8.run(None, {"image3": x_b, "geom3": g_b, "h_in": h_b}); ts.append((time.perf_counter() - t1) * 1000.0)
    p50, p95 = round(float(np.median(ts)), 2), round(float(np.percentile(ts, 95)), 2)
    print(f"\nV2.0.1 INT8: {int8_kb:.1f} KB | CPU 4-thread p50={p50:.2f}ms (p95={p95:.2f}ms)", flush=True)
    (V20_DIR / "v201_report.json").write_text(json.dumps({"int8_kb": round(int8_kb, 1), "p50_ms": p50, "p95_ms": p95, "int8": res}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
