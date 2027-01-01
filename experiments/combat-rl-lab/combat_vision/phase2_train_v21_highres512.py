#!/usr/bin/env python3
"""CombatVision V2.1 High-Res (512x288 -> 72x128 stride-4) Controlled Ablation:
Warm-starts directly from V2.0.1 (100% fully convolutional -> exact 1:1 weight transfer!),
fine-tunes 1,600 steps (~11 min on RTX 4060) at 1.78x sharper pixel resolution (512x288)
to test whether higher resolution boosts unseen CA-4 drones, skill_ready badges & bosses,
and benchmarks Hybrid Lossless INT8 size & CPU 4-thread latency vs V2.0.1 (384x224 @ 4.01 ms)!
"""

import copy, gzip, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

sys.path.insert(0, "<SCRATCH_DIR>/combat_vision_mve")
from phase1_train_v12_audited import (
    CAT_PATH, IMAGENET_MEAN, IMAGENET_STD, MVE_DIR, P1_DIR, SCALE, T_MAX, UNSEEN_STAGES, WZ_HIGH,
    battlefield_crop_box_v12, project_pt,
)
from phase1_train_v13_convgru import H_CH, add_synthetic_vfx_flash, norm_rgb_3ch
from phase2_train_v20_unified6 import CombatVisionV20Unified6, P2_DIR, V20_DIR, integrate_6ch, score_split_6ch
from phase2_v201_box_finetune import compute_tile_loss_6ch_v201

IN_W, IN_H = 512, 288
OUT_W, OUT_H = 128, 72  # exact stride-4!


def crop_resize_hr(rgb_np: np.ndarray, cx0, cy0, cx1, cy1) -> np.ndarray:
    im = Image.fromarray(rgb_np).crop((cx0, cy0, cx1, cy1)).resize((IN_W, IN_H), Image.Resampling.BILINEAR)
    return np.array(im, dtype=np.float32) / 255.0


def build_geom_hr(st: dict, tile_legend: dict, x0, y0, aw, ah, cx0, cy0, cx1, cy1):
    rows, cols, g, view = st["r"], st["c"], st["g"], st["v"]
    cw, ch = cx1 - cx0, cy1 - cy0

    def to_out(px, py):
        return ((px - cx0) / cw * OUT_W, (py - cy0) / ch * OUT_H)

    def tile_center_out(r, c, wz):
        wx, wy = c - (cols - 1) * 0.5, r - (rows - 1) * 0.5
        return to_out(*project_pt(wx, wy, wz, view, x0, y0, aw, ah))

    def tile_poly_out(r, c, wz):
        wx, wy = c - (cols - 1) * 0.5, r - (rows - 1) * 0.5
        return [
            to_out(*project_pt(wx - 0.5, wy - 0.5, wz, view, x0, y0, aw, ah)),
            to_out(*project_pt(wx + 0.5, wy - 0.5, wz, view, x0, y0, aw, ah)),
            to_out(*project_pt(wx + 0.5, wy + 0.5, wz, view, x0, y0, aw, ah)),
            to_out(*project_pt(wx - 0.5, wy + 0.5, wz, view, x0, y0, aw, ah)),
        ]

    gid_i, aid_i, sid_i = Image.new("I", (OUT_W, OUT_H), -1), Image.new("I", (OUT_W, OUT_H), -1), Image.new("I", (OUT_W, OUT_H), -1)
    gd, ad, sd = ImageDraw.Draw(gid_i), ImageDraw.Draw(aid_i), ImageDraw.Draw(sid_i)
    cg, ca, cs, th, twh = {}, {}, {}, {}, {}

    for r in range(rows - 1, -1, -1):
        for c in range(cols):
            h_t, _, tk = tile_legend[g[r * cols + c]]
            h_t = int(h_t)
            th[(r, c)] = (h_t, tk)
            tid = r * cols + c
            p0 = tile_poly_out(r, c, 0.0)
            ad.polygon(p0, fill=tid)
            ca[(r, c)] = tile_center_out(r, c, 0.0)
            tw = 0.5 * (abs(p0[1][0] - p0[0][0]) + abs(p0[2][0] - p0[3][0]))
            th_px = 0.5 * (abs(p0[3][1] - p0[0][1]) + abs(p0[2][1] - p0[1][1]))
            # Normalize by 16.0 (12.0 * 128/96) so scale matches V2.0.1 range [0, 1.5]!
            twh[tid] = (min(1.5, tw / 16.0), min(1.5, th_px / 16.0))
            if h_t == 0 and tk not in ("tile_forbidden", "tile_hole"):
                gd.polygon(p0, fill=tid)
                sd.polygon(p0, fill=tid)
                cg[(r, c)] = tile_center_out(r, c, 0.0)
                cs[(r, c)] = cg[(r, c)]

    for r in range(rows - 1, -1, -1):
        for c in range(cols):
            h_t, tk = th[(r, c)]
            if h_t > 0 and tk == "tile_wall":
                tid = r * cols + c
                tp, bp = tile_poly_out(r, c, WZ_HIGH), tile_poly_out(r, c, 0.0)
                skirt = [bp[0], bp[1], tp[1], tp[0]]
                gd.polygon(tp, fill=-1); gd.polygon(skirt, fill=-1)
                sd.polygon(skirt, fill=-1); sd.polygon(tp, fill=tid)
                cs[(r, c)] = tile_center_out(r, c, WZ_HIGH)

    gid, aid, sid = np.array(gid_i, dtype=np.int32), np.array(aid_i, dtype=np.int32), np.array(sid_i, dtype=np.int32)
    geom3 = np.zeros((3, OUT_H, OUT_W), dtype=np.float32)
    geom3[0] = (gid >= 0).astype(np.float32)
    for tid, (wn, hn) in twh.items():
        m = (aid == tid)
        if m.any():
            geom3[1][m] = wn; geom3[2][m] = hn
    return rows, cols, th, cg, ca, cs, gid, aid, sid, geom3


def splat_hr(rows, cols, cg, ca, cs, gid, aid, sid, g_l, a_l, b_l, al_l, sk_l, bx_l, crop_box=None, flip_h=False):
    tgt = np.zeros((6, OUT_H, OUT_W), dtype=np.float32)
    yy, xx = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
    if crop_box is not None:
        tx0, ty0, tw_c, th_c = crop_box
        sx, sy = OUT_W / float(tw_c), OUT_H / float(th_c)
    else:
        tx0, ty0, sx, sy = 0, 0, 1.0, 1.0
    sig_x, sig_y = max(1.1, min(4.2, 1.9 * sx)), max(1.1, min(4.2, 1.9 * sy))

    def map_pt(cx, cy):
        nx, ny = (cx - tx0) * sx, (cy - ty0) * sy
        return ((OUT_W - 1.0) - nx if flip_h else nx), ny

    def splat(ch, lst, cmap, imap, bin_p=False):
        for it in lst:
            r, c = it[0], it[1]
            cnt = 1 if bin_p else it[2]
            if (r, c) not in cmap or cnt <= 0:
                continue
            tm = (imap == (r * cols + c))
            if not tm.any():
                continue
            cx, cy = map_pt(*cmap[(r, c)])
            if not (-2.0 <= cx <= OUT_W + 1.0 and -2.0 <= cy <= OUT_H + 1.0):
                ys, xs = np.where(tm); cx, cy = float(xs.mean()), float(ys.mean())
            k = np.exp(-0.5 * (((xx - cx) / sig_x) ** 2 + ((yy - cy) / sig_y) ** 2)) * tm
            s = float(k.sum())
            if s > 1e-6:
                tgt[ch] += k * (float(cnt) / s)

    splat(0, g_l, cg, gid); splat(0, b_l, cg, gid); splat(1, a_l, ca, aid)
    splat(2, b_l, cg, gid); splat(3, al_l, cs, sid, True); splat(4, sk_l, cs, sid, True); splat(5, bx_l, cg, gid, True)
    return tgt


def forward_clip_hr(net, clip_bt, geom3, lengths):
    B, T, C, H, W = clip_bt.shape
    g_rep = geom3.unsqueeze(1).expand(B, T, 3, OUT_H, OUT_W).reshape(B * T, 3, OUT_H, OUT_W)
    p4_all = net.encode_frame(clip_bt.reshape(B * T, C, H, W), g_rep).view(B, T, 64, OUT_H, OUT_W)
    x_all = net.temp_in(p4_all.reshape(B * T, 64, OUT_H, OUT_W)).view(B, T, H_CH, OUT_H, OUT_W)
    h = p4_all.new_zeros((B, H_CH, OUT_H, OUT_W))
    for t in range(T):
        active = torch.tensor([1.0 if t >= (T - L) else 0.0 for L in lengths], device=h.device, dtype=h.dtype).view(B, 1, 1, 1)
        h = active * net.temp_gru(x_all[:, t], h) + (1.0 - active) * h
    return 0.5 * F.softplus(2.0 * net.density_head(F.relu6(p4_all[:, -1] + net.temp_out(h))) - 5.0)


def main():
    torch.manual_seed(2027)
    np.random.seed(2027)
    random.seed(2027)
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
    for sc, recs in sorted(by_stage.items()):
        st = cat["stages"][sc]
        rgb0 = np.array(Image.open(recs[0]["raw"]).convert("RGB"))
        ax, ay, aw, ah, cx0, cy0, cx1, cy1 = battlefield_crop_box_v12(rgb0)
        rows, cols, th, cg, ca, cs, gid, aid, sid, geom3 = build_geom_hr(st, tile_legend, ax, ay, aw, ah, cx0, cy0, cx1, cy1)
        for rec in recs:
            clip_rgbs = [crop_resize_hr(np.array(Image.open(p).convert("RGB")), cx0, cy0, cx1, cy1) for p in rec["clip_paths"] if os.path.exists(p)]
            cur_rgb = crop_resize_hr(np.array(Image.open(rec["raw"]).convert("RGB")), cx0, cy0, cx1, cy1)
            clip_rgbs.append(cur_rgb)
            tgt6 = splat_hr(rows, cols, cg, ca, cs, gid, aid, sid, rec["g"], rec["air"], rec.get("boss", []), rec["ally"], rec["sk"], rec["box"])
            samples.append({
                "stage": sc, "f": rec["f"], "clip_rgbs": clip_rgbs, "cur_rgb": cur_rgb,
                "tgt": tgt6, "geom3": geom3,
                "g": rec["g"], "air": rec["air"], "boss": rec.get("boss", []),
                "ally": rec["ally"], "sk": rec["sk"], "box": rec["box"], "vfx": rec.get("vfx", 0),
                "rows": rows, "cols": cols, "tile_heights": th, "cg": cg, "ca": ca, "cs": cs,
                "ground_id": gid, "air_id": aid, "surf_id": sid,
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
    ckpt = torch.load(V20_DIR / "combat_vision_v201_unified6.pt", map_location="cpu", weights_only=True)
    model = CombatVisionV20Unified6(pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    ema_model = copy.deepcopy(model).eval()
    print(f"V2.1 High-Res (512x288 -> 72x128) warm-started from V2.0.1 | train={len(train_s)} val={len(val_s)}", flush=True)

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        (backbone_params if name.startswith(("conv_stem", "bn1", "b0", "b1", "b2", "b3", "b4")) else head_params).append(p)
    opt = torch.optim.AdamW([{"params": backbone_params, "lr": 2.5e-4}, {"params": head_params, "lr": 1.0e-3}], weight_decay=1e-4)

    n_steps = 1600
    batch_size = 8
    T_MAX_CLIP = 4
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=2e-5)

    train_by_stage = {}
    for s in train_s:
        train_by_stage.setdefault(s["stage"], []).append(s)
    train_stage_keys = sorted(train_by_stage.keys())

    def sample_batch():
        clips_b, gs, ys, gids, aids, sids, vfxs, lengths = [], [], [], [], [], [], [], []
        picked = [random.choice(box_pos_train)] + [random.choice(train_by_stage[random.choice(train_stage_keys)]) for _ in range(batch_size - 1)]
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
                zh = random.uniform(0.68, 1.45)
                zw = max(0.62, min(1.55, zh * random.uniform(0.82, 1.28)))
                th_c, tw_c = max(32, min(OUT_H, int(round(OUT_H / zh)))), max(56, min(OUT_W, int(round(OUT_W / zw))))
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

            tgt = s["tgt"] if (crop_box is None and not flip_h) else splat_hr(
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
    def infer_torch(net, s):
        g3 = torch.from_numpy(s["geom3"][None]).to(device)
        h = torch.zeros((1, H_CH, OUT_H, OUT_W), device=device)
        for f in s["clip_rgbs"]:
            out, h = net(torch.from_numpy(norm_rgb_3ch(f)[None]).to(device), g3, h)
        return integrate_6ch(out[0].cpu().numpy() / SCALE, s["rows"], s["cols"], s["ground_id"], s["air_id"], s["surf_id"])

    ch_w_pix = torch.tensor([1.1, 1.5, 1.6, 1.0, 1.3, 2.8], device=device).view(1, 6, 1, 1)
    pos_mult = torch.tensor([18.0, 18.0, 22.0, 18.0, 18.0, 50.0], device=device).view(1, 6, 1, 1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best_sc, best_state = -1.0, None
    t0 = time.time()

    for step in range(1, n_steps + 1):
        model.train()
        cb, gb, yb, gid_b, aid_b, sid_b, vfx_b, lens = sample_batch()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred = forward_clip_hr(model, cb, gb, lens)
            w = (1.0 + pos_mult * (yb > 0.2).float()) * ch_w_pix
            loss_pix = (w * F.smooth_l1_loss(pred, yb, beta=0.5, reduction="none")).mean()
            loss_tile = compute_tile_loss_6ch_v201(pred, yb, gid_b, aid_b, sid_b, vfx_b)
            loss_cnt = F.smooth_l1_loss(pred.sum(dim=(2, 3)) / SCALE, yb.sum(dim=(2, 3)) / SCALE, beta=0.25)
            loss = loss_pix + 0.45 * loss_tile + 0.15 * loss_cnt
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()

        ema_decay = min(0.992, 1.0 - 1.0 / (step + 12.0))
        with torch.no_grad():
            for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                p_ema.lerp_(p, 1.0 - ema_decay)
            for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                b_ema.copy_(b)

        if step in (400, 800, 1200, 1600):
            ema_model.eval()
            vr = score_split_6ch(val_s, lambda s: infer_torch(ema_model, s), f"val_{step}", thr=0.55, verbose=False)
            comp = vr["ground_f1"] + 0.8 * vr["air_f1"] + 0.5 * vr["boss_f1"] + 0.5 * vr["ally_f1"] + 0.4 * vr["skill_f1"] + 0.5 * vr["box_f1"]
            if comp > best_sc:
                best_sc, best_state = comp, copy.deepcopy(ema_model.state_dict())
            print(
                f"  [hr {step:4d}/{n_steps}] loss={loss.item():.4f} | val_29: "
                f"g={vr['ground_f1']:.3f} a={vr['air_f1']:.3f} b={vr['boss_f1']:.3f} "
                f"ally={vr['ally_f1']:.3f} sk={vr['skill_f1']:.3f} box={vr['box_f1']:.3f} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ema_model.eval()
    torch.save({"state_dict": ema_model.state_dict(), "best_thr": 0.55}, V20_DIR / "combat_vision_v21_hr512.pt")

    model_cpu = ema_model.cpu().eval()
    fp32_onnx = str(V20_DIR / "combat_vision_v21_hr512_fp32.onnx")
    prep_onnx = str(V20_DIR / "combat_vision_v21_hr512_prep.onnx")
    int8_onnx = str(V20_DIR / "combat_vision_v21_hr512_int8.onnx")
    torch.onnx.export(
        model_cpu,
        (torch.randn(1, 3, IN_H, IN_W), torch.rand(1, 3, OUT_H, OUT_W), torch.zeros(1, H_CH, OUT_H, OUT_W)),
        fp32_onnx, input_names=["image3", "geom3", "h_in"], output_names=["density6", "h_out"], opset_version=17, dynamo=False,
    )
    quant_pre_process(fp32_onnx, prep_onnx)
    om = onnx.load(prep_onnx)
    first_gru = next((i for i, n in enumerate(om.graph.node) if "temp_gru" in n.name), len(om.graph.node))
    exclude_nodes = [n.name for n in om.graph.node[first_gru:]]

    class CalibHR(CalibrationDataReader):
        def __init__(self, items, net_cpu):
            rng = random.Random(2027)
            chosen = items[:]; rng.shuffle(chosen)
            self.data = []
            with torch.no_grad():
                for i in range(128):
                    s = chosen[i % len(chosen)]
                    g3 = s["geom3"].copy()
                    gain = float(rng.uniform(0.75, 1.32)) if i >= 64 else 1.0
                    bias = float(rng.uniform(-0.07, 0.09)) if i >= 64 else 0.0
                    if i >= 64:
                        g3[1] = np.clip(g3[1] * float(rng.uniform(0.7, 1.5)), 0.0, 1.5)
                        g3[2] = np.clip(g3[2] * float(rng.uniform(0.7, 1.5)), 0.0, 1.5)
                    h = torch.zeros((1, H_CH, OUT_H, OUT_W))
                    g3_t = torch.from_numpy(g3[None].astype(np.float32))
                    if len(s["clip_rgbs"]) >= 2 and i % 2 == 1:
                        for f in s["clip_rgbs"][:-1]:
                            _, h = net_cpu(torch.from_numpy(norm_rgb_3ch(np.clip(f * gain + bias, 0.0, 1.0))[None]), g3_t, h)
                    f_cur = np.clip(s["clip_rgbs"][-1] * gain + bias, 0.0, 1.0)
                    self.data.append({"image3": norm_rgb_3ch(f_cur)[None], "geom3": g3[None].astype(np.float32), "h_in": h.numpy().astype(np.float32)})
            self.idx = 0
        def get_next(self):
            if self.idx >= len(self.data): return None
            d = self.data[self.idx]; self.idx += 1; return d

    quantize_static(
        model_input=prep_onnx, model_output=int8_onnx, calibration_data_reader=CalibHR(train_s, model_cpu),
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        per_channel=True, nodes_to_exclude=exclude_nodes,
    )

    so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1
    sess_int8 = ort.InferenceSession(int8_onnx, sess_options=so, providers=["CPUExecutionProvider"])

    def infer_ort(s):
        g3 = s["geom3"][None].astype(np.float32)
        h = np.zeros((1, H_CH, OUT_H, OUT_W), dtype=np.float32)
        for f in s["clip_rgbs"]:
            out, h = sess_int8.run(None, {"image3": norm_rgb_3ch(f)[None], "geom3": g3, "h_in": h})
        return integrate_6ch(out[0] / SCALE, s["rows"], s["cols"], s["ground_id"], s["air_id"], s["surf_id"])

    print("\n=== V2.1 High-Res (512x288) INT8 ONNX UNSEEN AUDIT ===", flush=True)
    res = {}
    for name, split in [
        ("val_29stages", val_s),
        ("UNSEEN_0-1_Waydroid", test_unseen["0-1"]),
        ("UNSEEN_CE-6", test_unseen["CE-6"]),
        ("UNSEEN_CA-4", test_unseen["CA-4"]),
    ]:
        res[name] = score_split_6ch(split, infer_ort, f"INT8_V21_HR512_{name}", thr=0.55)

    int8_kb = os.path.getsize(int8_onnx) / 1024.0
    x_b, g_b, h_b = np.random.randn(1, 3, IN_H, IN_W).astype(np.float32), np.random.rand(1, 3, OUT_H, OUT_W).astype(np.float32), np.zeros((1, H_CH, OUT_H, OUT_W), dtype=np.float32)
    for _ in range(10): sess_int8.run(None, {"image3": x_b, "geom3": g_b, "h_in": h_b})
    ts = []
    for _ in range(60):
        t1 = time.perf_counter(); sess_int8.run(None, {"image3": x_b, "geom3": g_b, "h_in": h_b}); ts.append((time.perf_counter() - t1) * 1000.0)
    p50, p95 = round(float(np.median(ts)), 2), round(float(np.percentile(ts, 95)), 2)
    print(f"\nV2.1 High-Res 512x288 INT8: {int8_kb:.1f} KB | CPU 4-thread p50={p50:.2f}ms (p95={p95:.2f}ms)", flush=True)
    (V20_DIR / "v21_hr512_report.json").write_text(json.dumps({"int8_kb": round(int8_kb, 1), "p50_ms": p50, "p95_ms": p95, "int8": res}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
