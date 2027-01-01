# CombatVision V1.2 Technical Design Specification

> Goal: Upgrade our standalone combat-only crowd-density perception net (`V1.1 -> V1.2`) to maximize cross-stage, cross-aspect-ratio (`16:9 -> 20:9`), aerial drone, stacked-enemy, VFX-heavy, and dynamic roadblock-stage generalization while keeping **< 1 MB INT8 ONNX**, **< 4.5 ms CPU 4-thread**, **zero quantization drop**, **100% MIT cleanliness**, and **complete isolation from `MowerUIEncoder v1.2` (FP32 safety sentinel)**.

---

## 1. Exact ONNX I/O Interface (Static Shapes, 2 Inputs -> 1 Output)

| Tensor | Name | Shape | Dtype | Semantics & Runtime Cost |
| :--- | :--- | :--- | :--- | :--- |
| Input 1 | `image6` | `[1, 6, 224, 384]` | `float32` | `ch[0..3]`: ImageNet-normalized current battlefield crop `(cur_rgb - mean) / std`; `ch[3..6]`: scaled short-term temporal motion difference `2.0 * |cur_rgb(t) - cur_rgb(t_prev)|` (or all-zeros when `t_prev` unavailable / post-resync / paused / bullet-time) |
| Input 2 | `geom4` | `[1, 4, 56, 96]` | `float32` | Static-per-stage (or recomputed in `0.15 ms` when a roadblock changes) Z-buffered 3D-projected geometric prior at stride-4 resolution (see §2) |
| Output | `density3` | `[1, 3, 56, 96]` | `float32` | Non-negative crowd-density map `× 100.0`: `ch[0]=ground_total (normal + boss)`, `ch[1]=air (drones)`, `ch[2]=elite_boss` |

### Why 2 Inputs (`image6` + `geom4`) Instead of 10-Channel Stem Input?
1. ImageNet-pretrained `MobileNetV2-100` conv stem (`3×3` stride-2) expects natural RGB/edge features; injecting 4 geometric masks at the stem pollutes pretrained low-level filters and wastes FLOPs computing convs on static geometry every frame.
2. Injecting `geom4` at the **FPN Neck (`p4: 56×96` and downsampled `p8: 28×48`)** keeps the backbone clean, adds `< 0.1 ms` runtime overhead, and lets Rust pre-compute `geom4` **ONCE per stage entry** (or re-compute in `0.15 ms` only when a roadblock is placed/destroyed).

---

## 2. Exact Definition of `geom4: [4, 56, 96]` (100% Derived from `stages_catalog.json.gz`, Roadblock-Safe)

Given stage tile grid `g` (`rows × cols`), camera `v`, active battlefield crop `[cx0, cy0, cx1, cy1]`, elevated height `wz = -0.30`, and optional dynamic obstacle set `blocked_tiles` (initially empty; updated live in Rust when roadblocks are placed or auto-cleared when enemy density `> 0.5` walks through a blocked tile):

1. **`geom[0]` — `walkable_ground_mask` (`[0.0, 1.0]`)**:
   - Z-buffered screen-space mask of ALL walkable ground tiles (`h_t == 0 && tk not in ("tile_forbidden", "tile_hole")`), with elevated block top-faces (`wz = -0.30`) and south vertical skirts erased to `0.0`.
   - **Roadblock-invariant**: Includes ALL main lanes AND detour lanes! Tells the FPN exact 3D floor-plane boundaries so tall sprites/Bosses whose bodies extend onto elevated tiles above their feet get pulled DOWN onto the true walkable ground tile.
2. **`geom[1]` — `soft_bfs_corridor` (`[0.0, 1.0]`)**:
   - Multi-source BFS from all `tile_start` tiles to all `tile_end` tiles over `walkable_ground \ blocked_tiles`:
     - Any tile on a shortest path (`d_start[t] + d_end[t] <= min_path_len + 2`, i.e., slack `+2` to cover wide corridors and slight detours) → **`1.0`**;
     - Any other reachable walkable ground tile (`d_start[t] < inf && d_end[t] < inf`) → **`0.50`** (NEVER `0.0`! Guarantees detour lanes around unknown player-placed boxes remain warm!);
     - Unreachable ground tiles (e.g., dead-end spawns or sealed-off pocket) → **`0.20`**;
     - Highground / forbidden / hole → **`0.0`**.
   - Note: If `blocked_tiles` accidentally disconnects all paths (impossible in Arknights gameplay), fall back to `blocked_tiles = empty`.
3. **`geom[2]` — `portal_flow_air_prior` (`[-1.0, +1.0]`)**:
   - Encodes spawn/goal topology for BOTH ground & aerial units (over ALL non-forbidden tiles, including elevated tiles where drones fly!):
     - On `tile_flystart` tiles → **`+1.0`**; on `tile_start` tiles → **`+0.75`**;
     - On `tile_end` (blue defense box) tiles → **`-1.0`**;
     - On all other non-forbidden tiles → smooth signed normalized potential `(d_end_euclid - d_spawn_euclid) / (d_end_euclid + d_spawn_euclid + 1e-4) * 0.5` (weighted toward `tile_flystart` when present, else `tile_start`), clipped to `[-0.5, +0.5]`.
   - Tells the FPN immediately where enemy spawns, air-drone portals, and defense goals are located and which direction enemies flow!
4. **`geom[3]` — `tile_scale_map` (`[0.0, 1.5]`)**:
   - For every pixel belonging to a non-forbidden tile `t` (using `air_id` full-map tessellation), value = `sqrt(tile_pixel_area_in_56x96) / 10.0` (typically `~0.55` on dense `10×13` maps like `CA-4`/`WR-8`, `~0.95` on large-tile `6×9` `20:9` maps like `0-1`), and `0.0` outside the map.
   - Eliminates cross-resolution / cross-aspect-ratio (`16:9` vs `20:9`) scale ambiguity so the FPN automatically adapts its receptive field & Gaussian spread to the exact pixel size of 1 tile!

---

## 3. Temporal Motion Input `image6[3..6]` — Short-Term Motion Diff (`t_prev = t - 0.5s`)

- **Why replacing `|cur - t0_bg|` with `|cur(t) - cur(t - Δt)|` (`Δt = 0.5s`)**:
  - In V1.1, `NoDiff` (`0.792`, unseen `CE-6: 0.729`) tied/beat `WithDiff` (`0.799`, `CE-6: 0.700`) because `|cur - t0_bg|` lights up permanently deployed allied operators, roadblocks, summons, and map lighting changes just as strongly as enemies.
  - Short-term motion `|cur(t) - cur(t - 0.5s)|` gives `≈ 0` on static terrain, roadblocks, AND idle allied operators, while walking enemies and flying drones produce sharp motion silhouettes!
  - At Android 4 fps runtime (`250 ms`/frame), `t - 0.5s` is simply the frame from 2 ticks ago (`prev2_rgb`), requiring zero `t=0` empty capture and working seamlessly on mid-battle takeover!
- **Training & Runtime Edge-Case Handling**:
  - **Variable game speed (`1×` vs `2×`) & `0.2×` bullet-time**: During training, randomly sample `Δt ∈ {0.25s, 0.50s, 1.00s}` (we extract `t - 0.5s` and `t - 1.0s` from the 16 videos, plus `p=0.35` full motion-channel dropout to all-zeros!).
  - **Why `35%` motion-channel dropout (increased from `25%`)**:
    1. Guarantees full accuracy on **blocked/stationary enemies**, **fixed bosses (e.g., Quintus)**, **single-frame / first-frame-after-resync**, and **Android `0.2×` bullet-time / pause recovery**;
    2. Ensures zero degradation on our **`0-1` Waydroid single-screenshot test set** (where `t_prev` does not exist, so `motion = 0`!).
  - **Runtime gate in Rust**: Zero out `image6[3..6]` automatically if `in_bullet_time || camera_settling || frames_since_resync < 2 || mean_abs_diff > 0.28` (prevents corrupted diff across scene transitions or camera pan!).

---

## 4. Backbone & Neck Architecture (`CombatVisionV12`)

- **Backbone**: ImageNet-pretrained **`MobileNetV2-100`** truncated strictly to stride-16 (`blocks[0..4]`, `542K` params, **100% pure `Conv2d + BN + ReLU6`**, zero `HardSwish`/SE!).
  - 6-channel `conv_stem`: `ch[0..3]` initialized from ImageNet weights; `ch[3..6]` initialized with `0.25 × ImageNet` weights (or small zero-mean scaled copy).
- **Geometric Fusion FPN (`W = 80`, pure `ReLU6`)**:
  - `c4` (`24ch @ 56×96`), `c8` (`32ch @ 28×48`), `c16` (`96ch @ 14×24`).
  - `geom_p4`: `Conv2d(4, 16, 3, padding=1) + BN + ReLU6` on `geom4` (`56×96`).
  - `geom_p8`: `AvgPool2d(2)` of `geom4` → `Conv2d(4, 16, 3, padding=1) + BN + ReLU6` (`28×48`).
  - Top-down fusion:
    - `p16 = lat16(c16)` (`80ch @ 14×24`)
    - `p8 = smooth8(lat8(c8) + up(p16) + fuse8(geom_p8))` (`80ch @ 28×48`) — using additive residual projection `fuse8: 16->80` (zero-init BN gamma or standard BN so geometry starts gentle!)
    - `p4 = smooth4(cat([lat4(c4) + up(p8), geom_p4]))` (`96 -> 80 -> 64 @ 56×96`)
  - Output head: `density_head = Conv2d(64, 3, 1)` → `F.softplus(logits - 1.5)` (kept in FP32 via `nodes_to_exclude` for exact lossless density integration!).
- **Total Params**: `~0.60M` → **Static QDQ INT8 ONNX `~810 KB`**, **CPU 4-thread `~3.5–3.8 ms`**!

---

## 5. Training Augmentations & Anti-Shortcut Invariants

1. **Synchronized Geometric Crop/Zoom/Flip**:
   - Anisotropic random crop (`zoom_h ∈ [0.62, 1.50]`, `aspect_stretch = zoom_w / zoom_h ∈ [0.75, 1.38]`, `p=0.88`) and horizontal flip (`p=0.50`) applied **synchronously** to `cur_rgb`, `prev_rgb`, `tgt [3, 56, 96]`, `geom4 [4, 56, 96]`, AND integer tile-ID maps `ground_id [56, 96]` / `air_id [56, 96]` (using **nearest-neighbor** resize for `ground_id` / `air_id`, and **rescaling `geom[3]` (`tile_scale_map`) by `sqrt(zoom_h * zoom_w)`** so the tile-scale channel stays 100% physically accurate after zoom!!).
2. **Virtual Roadblock Rerouting Augmentation (`p=0.30`) + Prior Dropout (`p=0.30`)**:
   - On `30%` of training samples, randomly select `1–2` tiles on the stage's shortest path (that do NOT contain a GT enemy in that frame, or any random walkable tile!) as virtual roadblocks, recompute `geom[1]` (`soft_bfs_corridor`), forcing the model to handle shifted/rerouted corridors;
   - On `30%` of training samples, zero out `geom[1..2]` completely (`route + portal dropout`) so the CNN NEVER hallucinates enemies on empty route tiles;
   - On `10%` of training samples, zero out ALL of `geom4` so the model degrades gracefully even if geometry is degraded.
3. **Photometric & Device Domain Augmentation**:
   - Sunlit/dark gain `0.75..1.32`, mild per-channel balance `0.90..1.10`, half-res Android capture blur (`p=0.35`), mild Gaussian noise (`p=0.35`), motion-channel dropout (`p=0.35`).

---

## 6. Objective Function — Aligned Pixel + Differentiable Tile-Integral + VFX Hard-Negative Loss

For each sample in a mini-batch (`B = 16`, `SCALE = 100.0`):
1. **Pixel Density Loss (`L_pix`)**:
   - Same proven weighted SmoothL1 (`w = (1 + 18 * (yb > 0.2)) * ch_w`, `ch_w = [1.0, 1.6, 1.8]`, `beta = 0.5`).
2. **Differentiable Per-Tile Integral Loss (`L_tile`, NEW!)**:
   - Using `scatter_add_` over the warped `ground_id` (for `ch0`, `ch2`) and `air_id` (for `ch1`) masks, compute the EXACT predicted count `pred_tile[c, tid]` and GT count `gt_tile[c, tid]` for every visible tile `tid` in the crop!
   - Wait: when a tile is partially clipped by a random crop boundary, its `gt_tile` is automatically the exact integral of `tgt` inside that tile's remaining visible pixels (`scatter_add_` of `yb / SCALE` over the same `ground_id`/`air_id`!), so **crop-edge tiles have ZERO label mismatch!**
   - Compute per-tile loss:
     - Positive / Stacked tiles (`gt_tile >= 0.4`): Huber (`beta=0.35`) weighted by **`1.0 + 1.5 * gt_tile`** (gives **`4×` stronger gradient on stacked `>=2` tiles** to crush `stack_ge2_mae`!!);
     - Empty tiles (`gt_tile < 0.1`): Huber weighted by **`1.0`** normally, and **`3.5×` hard-negative weight** when `pred_tile > 0.25` AND (`vfx == 1` OR `pred_tile > 0.35`) — directly crushes VFX & ally FPs!
3. **Total Loss**: `L = L_pix + 0.40 * L_tile + 0.15 * L_frame_cnt`.

---

## 7. Quantization, Verification & Strict Unseen-Stage A/B Benchmark

- **Static QDQ INT8**: `quant_pre_process` → `QUInt8` activations, `QInt8` per-channel weights, 96-frame multi-stage calibration covering BOTH `WithMotion` and `NoMotion`, excluding ONLY the final 3 regression tail nodes (`density_head`, `Sub`, `Softplus`).
- **Strict A/B Comparison vs `V1.1` on IDENTICAL splits (ZERO extra Flash tokens!)**:
  1. `val_14stages` (`72` frames): `WithMotion` & `NoMotion`
  2. `UNSEEN CE-6` (`16` frames): `WithMotion` & `NoMotion`
  3. `UNSEEN CA-4` (`21` frames): `WithMotion` & `NoMotion` (key aerial drone check!)
  4. `UNSEEN 0-1 Waydroid 20:9` (`10` frames): `NoMotion` (tests real-device 20:9 + `tile_scale_map` + `geom4`!)
  5. **Roadblock Stress Test (NEW!)**: Evaluate `1-7` val frames AND `CE-6` unseen frames with **corrupted/rerouted `geom[1]` (virtual roadblocks blocking the real lane!)** to PROVE `CombatVision V1.2` does NOT lose recall when a player manually rearranges boxes!
