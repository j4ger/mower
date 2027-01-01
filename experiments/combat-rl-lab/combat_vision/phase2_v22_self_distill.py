#!/usr/bin/env python3
"""CombatVision V2.2 — Cross-Resolution Semi-Supervised Self-Distillation (Noisy Student):
  Teacher: FP32 EMA V2.1 (512x288 High-Res, 6-ch Streaming ConvGRU)
  Student: V2.0.1 (384x224 Fast, 815 KB / 4.0 ms INT8)
  Unlabeled Data: ~900 brand-new B4-gated 3-frame clips sampled strictly from the 29 TRAINING videos
                  (ZERO frames from unseen 0-1, CE-6, or CA-4!).
  Goal: Test whether cross-resolution self-distillation transfers 512x288 sharpness & temporal stability
        into the 4.0 ms 384x224 INT8 student!
"""

import copy, gzip, json, os, random, sys, time
from pathlib import Path
import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, "<SCRATCH_DIR>/combat_vision_mve")
from phase1_extract_and_som import read_frame_at
from phase1_train_v12_audited import (
    CAT_PATH, IN_H, IN_W, MVE_DIR, OUT_H, OUT_W, P1_DIR, SCALE, T_MAX, UNSEEN_STAGES,
    battlefield_crop_box_v12, crop_resize_rgb,
)
from phase1_train_v13_convgru import H_CH, add_synthetic_vfx_flash, norm_rgb_3ch
from phase2_train_v20_unified6 import (
    CombatVisionV20Unified6, P2_DIR, V20_DIR,
    build_stage_geometry_v20, integrate_6ch, score_split_6ch, splat_targets_6ch,
)
from phase2_v201_box_finetune import compute_tile_loss_6ch_v201
from phase2_train_v21_highres512 import OUT_H as HR_OH, OUT_W as HR_OW, build_geom_hr, crop_resize_hr


def bf_small(rgb):
    h, w, _ = rgb.shape
    return cv2.resize(rgb[int(h*0.08):int(h*0.82), int(w*0.10):int(w*0.90)], (192, 112)).astype(np.float32) / 255.0


def main():
    torch.manual_seed(303)
    np.random.seed(303)
    random.seed(303)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cat = json.load(gzip.open(CAT_PATH, "rt"))
    tile_legend = cat["tile_legend"]

    # 1. Load Gold Labeled Data (identical splits!)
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

    stage_geom_384 = {}
    stage_geom_512 = {}
    samples = []
    for sc, recs in sorted(by_stage.items()):
        st = cat["stages"][sc]
        rgb0 = np.array(Image.open(recs[0]["raw"]).convert("RGB"))
        ax, ay, aw, ah, cx0, cy0, cx1, cy1 = battlefield_crop_box_v12(rgb0)
        g384 = build_stage_geometry_v20(st, tile_legend, ax, ay, aw, ah, cx0, cy0, cx1, cy1)
        g512 = build_geom_hr(st, tile_legend, ax, ay, aw, ah, cx0, cy0, cx1, cy1)
        stage_geom_384[sc] = (ax, ay, aw, ah, cx0, cy0, cx1, cy1, g384)
        stage_geom_512[sc] = g512
        rows, cols, th, cg, ca, cs, gid, aid, sid, geom3 = g384
        for rec in recs:
            clip_rgbs = [crop_resize_rgb(np.array(Image.open(p).convert("RGB")), cx0, cy0, cx1, cy1) for p in rec["clip_paths"] if os.path.exists(p)]
            cur_rgb = crop_resize_rgb(np.array(Image.open(rec["raw"]).convert("RGB")), cx0, cy0, cx1, cy1)
            clip_rgbs.append(cur_rgb)
            tgt6 = splat_targets_6ch(rows, cols, cg, ca, cs, gid, aid, sid, rec["g"], rec["air"], rec.get("boss", []), rec["ally"], rec["sk"], rec["box"])
            samples.append({
                "stage": sc, "f": rec["f"], "clip_rgbs": clip_rgbs, "cur_rgb": cur_rgb,
                "tgt": tgt6, "geom3": geom3, "is_pseudo": False,
                "g": rec["g"], "air": rec["air"], "boss": rec.get("boss", []),
                "ally": rec["ally"], "sk": rec["sk"], "box": rec["box"], "vfx": rec.get("vfx", 0),
                "rows": rows, "cols": cols, "tile_heights": th, "cg": cg, "ca": ca, "cs": cs,
                "ground_id": gid, "air_id": aid, "surf_id": sid,
            })

    train_gold, val_s = [], []
    test_unseen = {"0-1": [], "CE-6": [], "CA-4": []}
    per_train_stage = {}
    for s in samples:
        if s["stage"] in UNSEEN_STAGES:
            test_unseen[s["stage"]].append(s)
        else:
            per_train_stage.setdefault(s["stage"], []).append(s)
    for sc, lst in sorted(per_train_stage.items()):
        for i, item in enumerate(lst):
            (val_s if i % 6 == 3 else train_gold).append(item)

    # 2. Mine ~750 NEW B4-gated unlabeled 3-frame clips strictly from the 29 TRAINING videos & pseudo-label with V2.1 (512x288) Teacher!
    print("=== STEP 1: Mining & Pseudo-Labeling Unlabeled Clips from 29 Train Videos with V2.1 (512x288) Teacher ===", flush=True)
    teacher = CombatVisionV20Unified6(pretrained=False).to(device)
    teacher.load_state_dict(torch.load(V20_DIR / "combat_vision_v21_hr512.pt", map_location="cpu", weights_only=True)["state_dict"])
    teacher.eval()

    m1 = json.loads((P1_DIR / "manifest.json").read_text())
    m2 = json.loads((P2_DIR / "manifest.json").read_text())
    vid_info = {}
    for s in m1["stages"] + m2["stages"]:
        sc = s["stage"]
        if sc not in UNSEEN_STAGES and sc in stage_geom_384:
            vid_info[sc] = s

    pseudo_samples = []
    t_mine = time.time()
    with torch.no_grad():
        for sc, info in sorted(vid_info.items()):
            cap = cv2.VideoCapture(info["video"])
            dur = float(info["dur"])
            t_lo = float(info.get("t_start", dur * 0.14)) + 6.0
            t_hi = float(info.get("t_end", dur * 0.88)) - 2.0
            if t_hi <= t_lo + 10:
                cap.release(); continue

            ax, ay, aw, ah, cx0, cy0, cx1, cy1, g384 = stage_geom_384[sc]
            rows, cols, th, cg, ca, cs, gid, aid, sid, geom3_384 = g384
            _, _, _, _, _, _, gid_h, aid_h, sid_h, geom3_512 = stage_geom_512[sc]
            g3_h_t = torch.from_numpy(geom3_512[None]).to(device)

            # Sample 30 offset timestamps per train video (offset by half-stride from labeled timestamps!)
            cand_ts = np.linspace(t_lo + 1.3, t_hi - 0.7, 30)
            kept_sc = 0
            for idx, ts in enumerate(cand_ts):
                fr_t = read_frame_at(cap, float(ts))
                fr_m1 = read_frame_at(cap, float(ts) - 0.25)
                fr_m2 = read_frame_at(cap, float(ts) - 0.50)
                if fr_t is None or fr_m1 is None or fr_m2 is None:
                    continue
                sm_t, sm_1, sm_2 = bf_small(fr_t), bf_small(fr_m1), bf_small(fr_m2)
                d1 = np.abs(sm_t - sm_1).mean(axis=2)
                d2 = np.abs(sm_1 - sm_2).mean(axis=2)
                if (
                    float(d1.mean()) > 0.080 or float(np.percentile(d1, 75)) > 0.040 or float(d1.mean()) < 0.0015
                    or float(d2.mean()) > 0.080 or float(np.percentile(d2, 75)) > 0.040 or float(d2.mean()) < 0.0015
                ):
                    continue

                # Run 512x288 Teacher over [t-0.50, t-0.25, t] and require high-confidence active battle (ally >= 1)
                h = torch.zeros((1, H_CH, HR_OH, HR_OW), device=device)
                for fr in (fr_m2, fr_m1, fr_t):
                    hr = crop_resize_hr(fr, cx0, cy0, cx1, cy1)
                    out_h, h = teacher(torch.from_numpy(norm_rgb_3ch(hr)[None]).to(device), g3_h_t, h)
                pm = integrate_6ch(out_h[0].cpu().numpy() / SCALE, rows, cols, gid_h, aid_h, sid_h)
                n_ally = int((pm[3] >= 0.60).sum())
                if n_ally < 1:
                    continue

                # Convert high-confidence teacher predictions into clean pseudo tile targets!
                g_l, a_l, b_l, al_l, sk_l, bx_l = [], [], [], [], [], []
                for r in range(rows):
                    for c in range(cols):
                        if pm[0][r, c] >= 0.58:
                            g_l.append([r, c, max(1, int(round(float(pm[0][r, c]))))])
                        if pm[1][r, c] >= 0.58:
                            a_l.append([r, c, max(1, int(round(float(pm[1][r, c]))))])
                        if pm[2][r, c] >= 0.55:
                            b_l.append([r, c, 1])
                        if pm[3][r, c] >= 0.62:
                            al_l.append([r, c])
                        if pm[4][r, c] >= 0.58:
                            sk_l.append([r, c])
                        if pm[5][r, c] >= 0.58:
                            bx_l.append([r, c])

                # Also distill teacher's exact soft density map downsampled cleanly to 56x96 (integral-preserving!)
                t_soft_hr = out_h[0].cpu() / SCALE  # [6, 72, 128]
                t_soft_384 = F.interpolate(t_soft_hr.unsqueeze(0), size=(OUT_H, OUT_W), mode="bilinear", align_corners=False)[0].numpy()
                # Preserve exact area integral on 72x128 -> 56x96 downsample: multiply by (72*128)/(56*96) = 16/9!
                t_soft_384 *= float(HR_OH * HR_OW) / float(OUT_H * OUT_W)

                clip_384 = [crop_resize_rgb(fr, cx0, cy0, cx1, cy1) for fr in (fr_m2, fr_m1, fr_t)]
                pseudo_samples.append({
                    "stage": sc, "f": f"{sc}_u{idx:02d}", "clip_rgbs": clip_384, "cur_rgb": clip_384[-1],
                    "tgt": t_soft_384.astype(np.float32), "geom3": geom3_384, "is_pseudo": True,
                    "g": g_l, "air": a_l, "boss": b_l, "ally": al_l, "sk": sk_l, "box": bx_l, "vfx": 0,
                    "rows": rows, "cols": cols, "tile_heights": th, "cg": cg, "ca": ca, "cs": cs,
                    "ground_id": gid, "air_id": aid, "surf_id": sid,
                })
                kept_sc += 1
            cap.release()
    del teacher
    torch.cuda.empty_cache()
    print(f"Mined {len(pseudo_samples)} clean temporally-verified pseudo-labeled clips in {time.time()-t_mine:.1f}s!", flush=True)

    # 3. Train V2.2 Student (384x224, 4.0 ms!) on 60% Gold + 40% High-Res Teacher Soft-Distilled Pseudo Clips!
    print("\n=== STEP 2: Distilling 512x288 Teacher -> V2.2 Fast 384x224 Student ===", flush=True)
    ckpt = torch.load(V20_DIR / "combat_vision_v201_unified6.pt", map_location="cpu", weights_only=True)
    model = CombatVisionV20Unified6(pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    ema_model = copy.deepcopy(model).eval()

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        (backbone_params if name.startswith(("conv_stem", "bn1", "b0", "b1", "b2", "b3", "b4")) else head_params).append(p)
    opt = torch.optim.AdamW([{"params": backbone_params, "lr": 1.8e-4}, {"params": head_params, "lr": 8e-4}], weight_decay=1e-4)

    n_steps = 1600
    batch_size = 10
    T_MAX_CLIP = 4
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=2e-5)

    gold_by_st = {}
    for s in train_gold:
        gold_by_st.setdefault(s["stage"], []).append(s)
    gold_keys = sorted(gold_by_st.keys())
    box_gold = [s for s in train_gold if len(s["box"]) > 0]

    def sample_batch():
        clips_b, gs, ys, gids, aids, sids, vfxs, lengths = [], [], [], [], [], [], [], []
        # 1 box-gold + 5 random-gold + 4 pseudo-teacher = 60% gold / 40% cross-res distilled pseudo!
        picked = (
            [random.choice(box_gold)]
            + [random.choice(gold_by_st[random.choice(gold_keys)]) for _ in range(5)]
            + [random.choice(pseudo_samples) for _ in range(4)]
        )
        for s in picked:
            raw_clip = s["clip_rgbs"]
            avail = len(raw_clip)
            u = random.random()
            L = 1 if (u < 0.25 or avail == 1) else (min(2, avail) if u < 0.45 else avail)
            frames = [fr.copy() for fr in raw_clip[avail - L:]]
            geom = s["geom3"].copy()
            gid, aid, sid = s["ground_id"].copy(), s["air_id"].copy(), s["surf_id"].copy()
            crop_box, flip_h = None, False

            if random.random() < 0.85:
                zh = random.uniform(0.65, 1.48)
                zw = max(0.60, min(1.60, zh * random.uniform(0.80, 1.30)))
                th_c, tw_c = max(24, min(OUT_H, int(round(OUT_H / zh)))), max(42, min(OUT_W, int(round(OUT_W / zw))))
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

            if s["is_pseudo"]:
                # Warp teacher's soft density map with integral preservation!
                t_map = s["tgt"]
                if crop_box is not None:
                    tx0, ty0, tw_c, th_c = crop_box
                    tc = t_map[:, ty0:ty0+th_c, tx0:tx0+tw_c]
                    t_map = F.interpolate(torch.from_numpy(tc).unsqueeze(0), size=(OUT_H, OUT_W), mode="bilinear", align_corners=False)[0].numpy()
                    t_map *= float(th_c * tw_c) / float(OUT_H * OUT_W)
                if flip_h:
                    t_map = t_map[:, :, ::-1].copy()
                tgt = t_map.astype(np.float32)
            else:
                tgt = s["tgt"] if (crop_box is None and not flip_h) else splat_targets_6ch(
                    s["rows"], s["cols"], s["cg"], s["ca"], s["cs"], gid, aid, sid,
                    s["g"], s["air"], s["boss"], s["ally"], s["sk"], s["box"], crop_box=crop_box, flip_h=flip_h,
                )

            if random.random() < 0.88:
                gain_g = random.uniform(0.75, 1.32)
                gain_c = np.random.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
                bias = np.random.uniform(-0.08, 0.10, size=(1, 1, 3)).astype(np.float32)
                frames = [np.clip(f * (gain_g * gain_c) + bias, 0.0, 1.0) for f in frames]
            if random.random() < 0.35:
                ds_h = random.choice([112, 144, 168])
                ds_w = int(round(ds_h * IN_W / IN_H))
                ft = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
                ft = F.interpolate(F.interpolate(ft, size=(ds_h, ds_w), mode="bilinear", align_corners=False), size=(IN_H, IN_W), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).numpy()
                frames = [ft[k] for k in range(L)]

            vfx_flag = float(s["vfx"])
            if L >= 2 and random.random() < 0.18:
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
                f"  [distill {step:4d}/{n_steps}] loss={loss.item():.4f} | val_29: "
                f"g={vr['ground_f1']:.3f} a={vr['air_f1']:.3f} b={vr['boss_f1']:.3f} "
                f"ally={vr['ally_f1']:.3f} sk={vr['skill_f1']:.3f} box={vr['box_f1']:.3f} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ema_model.eval()
    torch.save({"state_dict": ema_model.state_dict(), "best_thr": 0.55}, V20_DIR / "combat_vision_v22_distilled384.pt")

    # Export Hybrid Lossless INT8 ONNX
    model_cpu = ema_model.cpu().eval()
    fp32_onnx = str(V20_DIR / "combat_vision_v22_distilled384_fp32.onnx")
    prep_onnx = str(V20_DIR / "combat_vision_v22_distilled384_prep.onnx")
    int8_onnx = str(V20_DIR / "combat_vision_v22_distilled384_int8.onnx")
    torch.onnx.export(
        model_cpu,
        (torch.randn(1, 3, IN_H, IN_W), torch.rand(1, 3, OUT_H, OUT_W), torch.zeros(1, H_CH, OUT_H, OUT_W)),
        fp32_onnx, input_names=["image3", "geom3", "h_in"], output_names=["density6", "h_out"], opset_version=17, dynamo=False,
    )
    quant_pre_process(fp32_onnx, prep_onnx)
    om = onnx.load(prep_onnx)
    first_gru = next((i for i, n in enumerate(om.graph.node) if "temp_gru" in n.name), len(om.graph.node))
    exclude_nodes = [n.name for n in om.graph.node[first_gru:]]

    class CalibV22(CalibrationDataReader):
        def __init__(self, items, net_cpu):
            rng = random.Random(2027)
            chosen = items[:]; rng.shuffle(chosen)
            self.data = []
            with torch.no_grad():
                for i in range(160):
                    s = chosen[i % len(chosen)]
                    g3 = s["geom3"].copy()
                    gain = float(rng.uniform(0.75, 1.32)) if i >= 80 else 1.0
                    bias = float(rng.uniform(-0.07, 0.09)) if i >= 80 else 0.0
                    if i >= 80:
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
        model_input=prep_onnx, model_output=int8_onnx, calibration_data_reader=CalibV22(train_gold, model_cpu),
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

    print("\n=== V2.2 Cross-Res Self-Distilled 384x224 INT8 ONNX UNSEEN AUDIT ===", flush=True)
    res = {}
    for name, split in [
        ("val_29stages", val_s),
        ("UNSEEN_0-1_Waydroid", test_unseen["0-1"]),
        ("UNSEEN_CE-6", test_unseen["CE-6"]),
        ("UNSEEN_CA-4", test_unseen["CA-4"]),
    ]:
        res[name] = score_split_6ch(split, infer_ort, f"INT8_V22_DISTILL384_{name}", thr=0.55)

    int8_kb = os.path.getsize(int8_onnx) / 1024.0
    x_b, g_b, h_b = np.random.randn(1, 3, IN_H, IN_W).astype(np.float32), np.random.rand(1, 3, OUT_H, OUT_W).astype(np.float32), np.zeros((1, H_CH, OUT_H, OUT_W), dtype=np.float32)
    for _ in range(10): sess_int8.run(None, {"image3": x_b, "geom3": g_b, "h_in": h_b})
    ts = []
    for _ in range(60):
        t1 = time.perf_counter(); sess_int8.run(None, {"image3": x_b, "geom3": g_b, "h_in": h_b}); ts.append((time.perf_counter() - t1) * 1000.0)
    p50, p95 = round(float(np.median(ts)), 2), round(float(np.percentile(ts, 95)), 2)
    print(f"\nV2.2 Self-Distilled 384x224 INT8: {int8_kb:.1f} KB | CPU 4-thread p50={p50:.2f}ms (p95={p95:.2f}ms)", flush=True)
    (V20_DIR / "v22_distill384_report.json").write_text(json.dumps({
        "n_pseudo": len(pseudo_samples), "int8_kb": round(int8_kb, 1), "p50_ms": p50, "p95_ms": p95, "int8": res
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
