//! CombatVision V2.1 / V2.2（6 通道流式 ConvGRU INT8 ONNX）端侧视觉感知后端。
//!
//! 为什么把图像预处理、3 平面 Z-buffer 地块 ID 光栅化与 ConvGRU 隐藏态收敛在纯 `std + ort` 模块：
//! - 遵守帧铁律与零新依赖约束：直接从 `ImageReader` 原始 RGBA 切片按 `stride_bytes` 双线性缩放并归一化至
//!   NCHW `image3` 预分配缓冲，全程无 Java `Bitmap`、无 `image`/`ndarray` 外部 crate；
//! - 启动期自动从 ONNX 输入 `image3`/`geom3`/`h_in` 推导分辨率，一套代码无缝兼容 V2.2 (`384×224 → 96×56`)
//!   与 V2.1 (`512×288 → 128×72`)，并以 `denom = 12.0 * (out_w / 96.0)` 保持 `geom3` 尺度不变性；
//! - 3 平面 Z-buffer 光栅（`ground_id` / `air_id` / `surf_id`）仅在 `(stage, frame_w, frame_h, active_rect)`
//!   变化时重建一次，4 FPS 热循环直接查表对 6 通道密度图做 `0.01 × sum` 积分。

use std::path::Path;
use std::time::Instant;

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::{Outlet, TensorElementType, TensorRef};

use crate::combat::backend::{check_tensor_port, PortDesc, V7_GRID_W_PAD, V7_TILES_PAD};
use crate::combat::geometry::detect_active_viewport;
use crate::combat::stage::{CameraProjection, StagePreset, StageStaticFields};
use crate::combat::types::CombatError;
use crate::perception::ui_encoder::shared_ort_env;

/// 高台世界坐标高度偏移（与 `stage.rs` `Arknights-Tile-Pos` 及 `phase2_train_v20_unified6.py` 逐位一致）。
const WZ_HIGH: f64 = -0.40;

/// CombatVision V2 固定通道数：6 通道密度输出、3 通道几何引导、16 通道 ConvGRU 隐藏态。
pub const CV2_DENSITY_CHANNELS: usize = 6;
pub const CV2_GEOM_CHANNELS: usize = 3;
pub const CV2_HIDDEN_CHANNELS: usize = 16;

/// 密度图积分缩放系数（训练期目标按 ×100 放大以避免 FP16/INT8 下溢，推理期乘回 `0.01`）。
const DENSITY_INTEGRAL_SCALE: f32 = 0.01;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_INV_STD: [f32; 3] = [1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225];

/// CombatVision V2 单帧 6 通道逐格积分结果（所有数组均按 V7/V11/V12 填充格点 `p_idx = r_v7 * 14 + c` 索引）。
#[derive(Clone, Debug)]
pub struct CombatVisionFrame {
    /// `ch0`: 地面敌人期望数量（在 `ground_id` 平面积分）
    pub ground_enemy: [f32; V7_TILES_PAD],
    /// `ch1`: 空中敌人期望数量（在 `air_id` 平面积分）
    pub air_enemy: [f32; V7_TILES_PAD],
    /// `ch2`: 精英/领袖敌人期望数量（在 `ground_id` 平面积分）
    pub elite_boss: [f32; V7_TILES_PAD],
    /// `ch3`: 已部署友方存在概率/数量（在 `surf_id` 平面积分）
    pub ally_present: [f32; V7_TILES_PAD],
    /// `ch4`: 友方手动技能就绪信号（在 `surf_id` 平面积分）
    pub skill_ready: [f32; V7_TILES_PAD],
    /// `ch5`: 动态路障/障碍物信号（在 `ground_id` 平面积分）
    pub roadblock: [f32; V7_TILES_PAD],
    /// 单帧端到端视觉推理耗时（含预处理、ONNX 与密度积分，毫秒）
    pub infer_ms: f32,
    pub in_w: usize,
    pub in_h: usize,
    /// 诊断摘要计数（按融合阈值统计的激活地块数）
    pub ground_count: u32,
    pub air_count: u32,
    pub boss_count: u32,
    pub ally_count: u32,
    pub skill_count: u32,
    pub roadblock_count: u32,
}

impl Default for CombatVisionFrame {
    fn default() -> Self {
        Self {
            ground_enemy: [0.0; V7_TILES_PAD],
            air_enemy: [0.0; V7_TILES_PAD],
            elite_boss: [0.0; V7_TILES_PAD],
            ally_present: [0.0; V7_TILES_PAD],
            skill_ready: [0.0; V7_TILES_PAD],
            roadblock: [0.0; V7_TILES_PAD],
            infer_ms: 0.0,
            in_w: 0,
            in_h: 0,
            ground_count: 0,
            air_count: 0,
            boss_count: 0,
            ally_count: 0,
            skill_count: 0,
            roadblock_count: 0,
        }
    }
}

/// 精简诊断快照（保存在快锁 `SessionState` 中供 `diagnostics_summary()` 零阻塞读取）。
#[derive(Clone, Copy, Debug, Default)]
pub struct CombatVisionSummary {
    pub in_w: usize,
    pub in_h: usize,
    pub infer_ms: f32,
    pub ground_count: u32,
    pub air_count: u32,
    pub boss_count: u32,
    pub ally_count: u32,
    pub skill_count: u32,
    pub roadblock_count: u32,
}

impl From<&CombatVisionFrame> for CombatVisionSummary {
    fn from(f: &CombatVisionFrame) -> Self {
        Self {
            in_w: f.in_w,
            in_h: f.in_h,
            infer_ms: f.infer_ms,
            ground_count: f.ground_count,
            air_count: f.air_count,
            boss_count: f.boss_count,
            ally_count: f.ally_count,
            skill_count: f.skill_count,
            roadblock_count: f.roadblock_count,
        }
    }
}

/// 居中 16:9 视口 + `[0.02, 0.87]` 纵向裁剪像素框（与训练管线逐像素一致）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VisionCropRect {
    pub cx0: f32,
    pub cy0: f32,
    pub cx1: f32,
    pub cy1: f32,
}

impl VisionCropRect {
    #[inline]
    pub fn from_active_rect(active_rect: (u32, u32, u32, u32)) -> Self {
        let (ax, ay, aw, ah) = active_rect;
        let ax_f = ax as f32;
        let ay_f = ay as f32;
        let aw_f = aw.max(1) as f32;
        let ah_f = ah.max(1) as f32;

        let scale = ah_f.min(aw_f * (9.0 / 16.0));
        let vp_w = scale * (16.0 / 9.0);
        let vp_x0 = ax_f + (aw_f - vp_w) * 0.5;

        let max_x0 = (ax + aw.max(1) - 1) as f32;
        let max_x1 = (ax + aw.max(1)) as f32;
        let cx0 = vp_x0.round().clamp(ax_f, max_x0);
        let cx1 = (vp_x0 + vp_w).round().clamp(cx0 + 1.0, max_x1);

        let max_y0 = (ay + ah.max(1) - 1) as f32;
        let max_y1 = (ay + ah.max(1)) as f32;
        let cy0 = (ay_f + (ah_f * 0.02).round()).clamp(ay_f, max_y0);
        let cy1 = (ay_f + (ah_f * 0.87).round()).clamp(cy0 + 1.0, max_y1);

        Self { cx0, cy0, cx1, cy1 }
    }

    #[inline]
    pub fn width(self) -> f32 {
        (self.cx1 - self.cx0).max(1.0)
    }

    #[inline]
    pub fn height(self) -> f32 {
        (self.cy1 - self.cy0).max(1.0)
    }
}

/// 已校验通过的 CombatVision V2 ONNX 契约分辨率。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ValidatedVisionContract {
    pub in_h: usize,
    pub in_w: usize,
    pub out_h: usize,
    pub out_w: usize,
}

const MAX_VISION_SIDE: i64 = 2048;

/// 纯函数校验 CombatVision V2 ONNX I/O 契约并自动推导 `(in_h, in_w, out_h, out_w)`。
pub(crate) fn validate_vision_io_contract(
    inputs: &[PortDesc<'_>],
    outputs: &[PortDesc<'_>],
) -> Result<ValidatedVisionContract, CombatError> {
    let find_in = |name: &str| inputs.iter().find(|p| p.name == name);
    let find_out = |name: &str| outputs.iter().find(|p| p.name == name);

    let img_port = find_in("image3").ok_or_else(|| {
        CombatError::ModelLoadFailed("CombatVision ONNX 缺少必需输入 'image3'".into())
    })?;
    let geom_port = find_in("geom3").ok_or_else(|| {
        CombatError::ModelLoadFailed("CombatVision ONNX 缺少必需输入 'geom3'".into())
    })?;
    let h_in_port = find_in("h_in").ok_or_else(|| {
        CombatError::ModelLoadFailed("CombatVision ONNX 缺少必需输入 'h_in'".into())
    })?;
    let dens_port = find_out("density6").ok_or_else(|| {
        CombatError::ModelLoadFailed("CombatVision ONNX 缺少必需输出 'density6'".into())
    })?;
    let h_out_port = find_out("h_out").ok_or_else(|| {
        CombatError::ModelLoadFailed("CombatVision ONNX 缺少必需输出 'h_out'".into())
    })?;

    let img_shape = check_tensor_port(
        img_port,
        TensorElementType::Float32,
        &[Some(1), Some(3), None, None],
        &[true, false, false, false],
    )?;
    let geom_shape = check_tensor_port(
        geom_port,
        TensorElementType::Float32,
        &[Some(1), Some(CV2_GEOM_CHANNELS as i64), None, None],
        &[true, false, false, false],
    )?;
    let h_in_shape = check_tensor_port(
        h_in_port,
        TensorElementType::Float32,
        &[Some(1), Some(CV2_HIDDEN_CHANNELS as i64), None, None],
        &[true, false, false, false],
    )?;

    let (in_h, in_w) = (img_shape[2], img_shape[3]);
    let (out_h, out_w) = (geom_shape[2], geom_shape[3]);
    if in_h <= 0 || in_w <= 0 || in_h > MAX_VISION_SIDE || in_w > MAX_VISION_SIDE {
        return Err(CombatError::ModelLoadFailed(format!(
            "CombatVision image3 空间维度非法: [{in_h}, {in_w}]"
        )));
    }
    if out_h <= 0 || out_w <= 0 || out_h > MAX_VISION_SIDE || out_w > MAX_VISION_SIDE {
        return Err(CombatError::ModelLoadFailed(format!(
            "CombatVision geom3 空间维度非法: [{out_h}, {out_w}]"
        )));
    }
    if in_h != out_h * 4 || in_w != out_w * 4 {
        return Err(CombatError::ModelLoadFailed(format!(
            "CombatVision 分辨率必须满足 in == out * 4，实际 image3=[{in_h},{in_w}] vs geom3=[{out_h},{out_w}]"
        )));
    }
    if (h_in_shape[2] > 0 && h_in_shape[2] != out_h) || (h_in_shape[3] > 0 && h_in_shape[3] != out_w)
    {
        return Err(CombatError::ModelLoadFailed(format!(
            "CombatVision h_in 空间尺寸 [{}, {}] 与 geom3 [{out_h}, {out_w}] 不匹配",
            h_in_shape[2], h_in_shape[3]
        )));
    }

    check_tensor_port(
        dens_port,
        TensorElementType::Float32,
        &[
            Some(1),
            Some(CV2_DENSITY_CHANNELS as i64),
            Some(out_h),
            Some(out_w),
        ],
        &[true, false, true, true],
    )?;
    check_tensor_port(
        h_out_port,
        TensorElementType::Float32,
        &[
            Some(1),
            Some(CV2_HIDDEN_CHANNELS as i64),
            Some(out_h),
            Some(out_w),
        ],
        &[true, false, true, true],
    )?;

    Ok(ValidatedVisionContract {
        in_h: in_h as usize,
        in_w: in_w as usize,
        out_h: out_h as usize,
        out_w: out_w as usize,
    })
}

/// 缓存键：关卡标识、相机视点、帧尺寸与有效非黑边视口任一变化时重建 3 平面 Z-buffer 光栅与 `geom3`。
#[derive(Clone, Debug, PartialEq, Eq)]
struct GeomCacheKey {
    stage_code: String,
    rows: u8,
    cols: u8,
    view_bits: [u32; 3],
    frame_w: u32,
    frame_h: u32,
    active_rect: (u32, u32, u32, u32),
}

/// 3 平面 Z-buffer 地块 ID 图与 `geom3` 预计算结果（支持独立单测）。
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct RasterizedTilePlanes {
    pub out_h: usize,
    pub out_w: usize,
    pub ground_id: Vec<i16>,
    pub air_id: Vec<i16>,
    pub surf_id: Vec<i16>,
    pub geom3: Vec<f32>,
}

/// 在像素中心 `(x + 0.5, y + 0.5)` 光栅化凸四边形 `[v0, v1, v2, v3]` 到定长 `i16` 平面。
fn rasterize_convex_quad(
    plane: &mut [i16],
    out_w: usize,
    out_h: usize,
    quad: [(f32, f32); 4],
    value: i16,
) {
    // 计算有向面积（2×）并排除退化共线四边形
    let area2 = (quad[1].0 - quad[0].0) * (quad[2].1 - quad[0].1)
        - (quad[1].1 - quad[0].1) * (quad[2].0 - quad[0].0)
        + (quad[2].0 - quad[0].0) * (quad[3].1 - quad[0].1)
        - (quad[2].1 - quad[0].1) * (quad[3].0 - quad[0].0);
    if !area2.is_finite() || area2.abs() < 1e-6 {
        return;
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(qx, qy) in &quad {
        if !qx.is_finite() || !qy.is_finite() {
            return;
        }
        min_x = min_x.min(qx);
        min_y = min_y.min(qy);
        max_x = max_x.max(qx);
        max_y = max_y.max(qy);
    }

    if max_x < 0.0 || max_y < 0.0 || min_x >= out_w as f32 || min_y >= out_h as f32 {
        return;
    }

    let x0 = (min_x.floor().max(0.0) as usize).min(out_w.saturating_sub(1));
    let y0 = (min_y.floor().max(0.0) as usize).min(out_h.saturating_sub(1));
    let x1 = (max_x.ceil().max(0.0) as usize).min(out_w);
    let y1 = (max_y.ceil().max(0.0) as usize).min(out_h);

    let dx0 = quad[1].0 - quad[0].0;
    let dy0 = quad[1].1 - quad[0].1;
    let dx1 = quad[2].0 - quad[1].0;
    let dy1 = quad[2].1 - quad[1].1;
    let dx2 = quad[3].0 - quad[2].0;
    let dy2 = quad[3].1 - quad[2].1;
    let dx3 = quad[0].0 - quad[3].0;
    let dy3 = quad[0].1 - quad[3].1;

    for y in y0..y1 {
        let py = y as f32 + 0.5;
        let row_off = y * out_w;
        for x in x0..x1 {
            let px = x as f32 + 0.5;
            let e0 = dx0 * (py - quad[0].1) - dy0 * (px - quad[0].0);
            let e1 = dx1 * (py - quad[1].1) - dy1 * (px - quad[1].0);
            let e2 = dx2 * (py - quad[2].1) - dy2 * (px - quad[2].0);
            let e3 = dx3 * (py - quad[3].1) - dy3 * (px - quad[3].0);
            let inside = (e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0 && e3 >= 0.0)
                || (e0 <= 0.0 && e1 <= 0.0 && e2 <= 0.0 && e3 <= 0.0);
            if inside {
                plane[row_off + x] = value;
            }
        }
    }
}

#[inline]
fn is_walkable_ground_tile(height: u8, tile_key: &str) -> bool {
    height == 0
        && tile_key != "tile_forbidden"
        && tile_key != "forbidden"
        && tile_key != "tile_hole"
        && tile_key != "hole"
}

#[inline]
fn is_elevated_wall_tile(height: u8, tile_key: &str) -> bool {
    height > 0 && (tile_key == "tile_wall" || tile_key == "wall")
}

/// 预计算 3 平面 Z-buffer 地块 ID 图（按 `p_idx = r_v7 * 14 + c` 编码）与尺度不变 `geom3 [3, out_h, out_w]`。
pub(crate) fn build_tile_planes_and_geom3(
    preset: &StagePreset,
    fields: &StageStaticFields,
    active_rect: (u32, u32, u32, u32),
    out_w: usize,
    out_h: usize,
    ground_id: &mut Vec<i16>,
    air_id: &mut Vec<i16>,
    surf_id: &mut Vec<i16>,
    geom3: &mut Vec<f32>,
) {
    let plane_len = out_w * out_h;
    ground_id.resize(plane_len, -1);
    air_id.resize(plane_len, -1);
    surf_id.resize(plane_len, -1);
    geom3.resize(CV2_GEOM_CHANNELS * plane_len, 0.0);

    ground_id.fill(-1);
    air_id.fill(-1);
    surf_id.fill(-1);
    geom3.fill(0.0);

    let (ax, ay, aw, ah) = active_rect;
    let crop = VisionCropRect::from_active_rect(active_rect);
    let crop_w = crop.width();
    let crop_h = crop.height();
    let cam = CameraProjection::new(aw.max(1), ah.max(1), preset.view, preset.view_side);

    let rows = fields.rows as usize;
    let cols = fields.cols as usize;
    let half_w = (cols as f64 - 1.0) * 0.5;
    let half_h = (rows as f64 - 1.0) * 0.5;

    let project_pt = |wx: f64, wy: f64, wz: f64| -> Option<(f32, f32)> {
        let (nx, ny) = cam.project_world_unclamped(wx, wy, wz, false, [0.0; 3])?;
        let px = ax as f32 + nx * aw as f32;
        let py = ay as f32 + ny * ah as f32;
        let ox = (px - crop.cx0) / crop_w * out_w as f32;
        let oy = (py - crop.cy0) / crop_h * out_h as f32;
        Some((ox, oy))
    };

    let project_quad = |r: usize, c: usize, wz: f64| -> Option<[(f32, f32); 4]> {
        let wx = c as f64 - half_w;
        let wy = r as f64 - half_h;
        Some([
            project_pt(wx - 0.5, wy - 0.5, wz)?,
            project_pt(wx + 0.5, wy - 0.5, wz)?,
            project_pt(wx + 0.5, wy + 0.5, wz)?,
            project_pt(wx - 0.5, wy + 0.5, wz)?,
        ])
    };

    let mut tile_tw = [0.0f32; V7_TILES_PAD];
    let mut tile_th = [0.0f32; V7_TILES_PAD];

    // Pass 1（由远及近 r = rows-1 ..= 0）：所有格写入 air_id，可行走地面格写入 ground_id / surf_id
    for r in (0..rows).rev() {
        for c in 0..cols {
            let s_idx = r * cols + c;
            let p_idx = r * V7_GRID_W_PAD + c;
            let tid = p_idx as i16;
            let Some(p0) = project_quad(r, c, 0.0) else {
                continue;
            };
            tile_tw[p_idx] = 0.5 * ((p0[1].0 - p0[0].0).abs() + (p0[2].0 - p0[3].0).abs());
            tile_th[p_idx] = 0.5 * ((p0[3].1 - p0[0].1).abs() + (p0[2].1 - p0[1].1).abs());

            rasterize_convex_quad(air_id, out_w, out_h, p0, tid);

            let tile = &fields.tiles_v7[s_idx];
            if is_walkable_ground_tile(tile.height, &tile.tile_key) {
                rasterize_convex_quad(ground_id, out_w, out_h, p0, tid);
                rasterize_convex_quad(surf_id, out_w, out_h, p0, tid);
            }
        }
    }

    // Pass 2（由远及近 r = rows-1 ..= 0）：高台墙体遮挡地面与裙边，并在 surf_id 顶面注册自身 ID
    for r in (0..rows).rev() {
        for c in 0..cols {
            let s_idx = r * cols + c;
            let tile = &fields.tiles_v7[s_idx];
            if !is_elevated_wall_tile(tile.height, &tile.tile_key) {
                continue;
            }
            let p_idx = r * V7_GRID_W_PAD + c;
            let tid = p_idx as i16;
            let (Some(bp), Some(tp)) = (project_quad(r, c, 0.0), project_quad(r, c, WZ_HIGH))
            else {
                continue;
            };
            // 前裙边四边形：[bp[0], bp[1], tp[1], tp[0]]（墙体底前缘 -> 顶前缘）
            let skirt = [bp[0], bp[1], tp[1], tp[0]];

            // ground_id：高台顶面与前裙边均不可作为地面敌人落点，覆写为 -1
            rasterize_convex_quad(ground_id, out_w, out_h, skirt, -1);
            rasterize_convex_quad(ground_id, out_w, out_h, tp, -1);

            // surf_id：先用 -1 遮蔽前裙边（消除背后地面泄露），再在高台顶面写入 tid
            rasterize_convex_quad(surf_id, out_w, out_h, skirt, -1);
            rasterize_convex_quad(surf_id, out_w, out_h, tp, tid);
        }
    }

    // 构造尺度不变 geom3 [3, out_h, out_w]
    let denom = 12.0 * (out_w as f32 / 96.0);
    let inv_denom = 1.0 / denom.max(1e-6);
    for idx in 0..plane_len {
        if ground_id[idx] >= 0 {
            geom3[idx] = 1.0;
        }
        let aid = air_id[idx];
        if aid >= 0 {
            let p_idx = aid as usize;
            geom3[plane_len + idx] = (tile_tw[p_idx] * inv_denom).min(1.5);
            geom3[2 * plane_len + idx] = (tile_th[p_idx] * inv_denom).min(1.5);
        }
    }
}

/// 直接从原始 RGBA 切片按 `VisionCropRect` 双线性缩放并执行 ImageNet 归一化写入 NCHW `image3` 缓冲。
pub(crate) fn preprocess_rgba_to_image3(
    rgba: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    crop: VisionCropRect,
    in_w: usize,
    in_h: usize,
    image3_buf: &mut [f32],
) {
    let plane = in_w * in_h;
    debug_assert_eq!(image3_buf.len(), 3 * plane);

    let crop_w = crop.width();
    let crop_h = crop.height();
    let max_x = (width as usize - 1) as f32;
    let max_y = (height as usize - 1) as f32;
    let lo_x = crop.cx0.clamp(0.0, max_x);
    let hi_x = (crop.cx1 - 1.0).clamp(lo_x, max_x);
    let lo_y = crop.cy0.clamp(0.0, max_y);
    let hi_y = (crop.cy1 - 1.0).clamp(lo_y, max_y);

    let scale_x = crop_w / (in_w as f32);
    let scale_y = crop_h / (in_h as f32);
    const INV_255: f32 = 1.0 / 255.0;

    let (r_plane, gb_plane) = image3_buf.split_at_mut(plane);
    let (g_plane, b_plane) = gb_plane.split_at_mut(plane);

    for y in 0..in_h {
        let src_y = (crop.cy0 + (y as f32 + 0.5) * scale_y - 0.5).clamp(lo_y, hi_y);
        let y0 = src_y.floor() as usize;
        let y1 = (y0 + 1).min(height as usize - 1);
        let wy = src_y - y0 as f32;
        let wy0 = 1.0 - wy;
        let row0 = y0 * stride;
        let row1 = y1 * stride;
        let dst_row = y * in_w;

        for x in 0..in_w {
            let src_x = (crop.cx0 + (x as f32 + 0.5) * scale_x - 0.5).clamp(lo_x, hi_x);
            let x0 = src_x.floor() as usize;
            let x1 = (x0 + 1).min(width as usize - 1);
            let wx = src_x - x0 as f32;
            let wx0 = 1.0 - wx;

            let w00 = wy0 * wx0;
            let w01 = wy0 * wx;
            let w10 = wy * wx0;
            let w11 = wy * wx;

            let i00 = row0 + x0 * 4;
            let i01 = row0 + x1 * 4;
            let i10 = row1 + x0 * 4;
            let i11 = row1 + x1 * 4;

            let r = (rgba[i00] as f32 * w00
                + rgba[i01] as f32 * w01
                + rgba[i10] as f32 * w10
                + rgba[i11] as f32 * w11)
                * INV_255;
            let g = (rgba[i00 + 1] as f32 * w00
                + rgba[i01 + 1] as f32 * w01
                + rgba[i10 + 1] as f32 * w10
                + rgba[i11 + 1] as f32 * w11)
                * INV_255;
            let b = (rgba[i00 + 2] as f32 * w00
                + rgba[i01 + 2] as f32 * w01
                + rgba[i10 + 2] as f32 * w10
                + rgba[i11 + 2] as f32 * w11)
                * INV_255;

            let dst = dst_row + x;
            r_plane[dst] = (r - IMAGENET_MEAN[0]) * IMAGENET_INV_STD[0];
            g_plane[dst] = (g - IMAGENET_MEAN[1]) * IMAGENET_INV_STD[1];
            b_plane[dst] = (b - IMAGENET_MEAN[2]) * IMAGENET_INV_STD[2];
        }
    }
}

/// 将 6 通道输出密度图 `[6, out_h, out_w]` 分别按 `ground_id` / `air_id` / `surf_id` 积分并乘以 `0.01`。
pub(crate) fn integrate_density6(
    density6: &[f32],
    out_w: usize,
    out_h: usize,
    ground_id: &[i16],
    air_id: &[i16],
    surf_id: &[i16],
    in_w: usize,
    in_h: usize,
    infer_ms: f32,
) -> Result<CombatVisionFrame, CombatError> {
    let plane = out_w * out_h;
    if density6.len() != CV2_DENSITY_CHANNELS * plane {
        return Err(CombatError::InferenceFailed(format!(
            "CombatVision density6 长度异常: expected={}, got={}",
            CV2_DENSITY_CHANNELS * plane,
            density6.len()
        )));
    }
    if ground_id.len() != plane || air_id.len() != plane || surf_id.len() != plane {
        return Err(CombatError::InferenceFailed(
            "CombatVision 地块 ID 平面长度与输出空间尺寸不一致".into(),
        ));
    }

    let mut frame = CombatVisionFrame {
        infer_ms,
        in_w,
        in_h,
        ..CombatVisionFrame::default()
    };

    let ch0 = &density6[0..plane];
    let ch1 = &density6[plane..2 * plane];
    let ch2 = &density6[2 * plane..3 * plane];
    let ch3 = &density6[3 * plane..4 * plane];
    let ch4 = &density6[4 * plane..5 * plane];
    let ch5 = &density6[5 * plane..6 * plane];

    for idx in 0..plane {
        let gid = ground_id[idx];
        if gid >= 0 && (gid as usize) < V7_TILES_PAD {
            let t = gid as usize;
            frame.ground_enemy[t] += ch0[idx];
            frame.elite_boss[t] += ch2[idx];
            frame.roadblock[t] += ch5[idx];
        }
        let aid = air_id[idx];
        if aid >= 0 && (aid as usize) < V7_TILES_PAD {
            let t = aid as usize;
            frame.air_enemy[t] += ch1[idx];
        }
        let sid = surf_id[idx];
        if sid >= 0 && (sid as usize) < V7_TILES_PAD {
            let t = sid as usize;
            frame.ally_present[t] += ch3[idx];
            frame.skill_ready[t] += ch4[idx];
        }
    }

    for t in 0..V7_TILES_PAD {
        frame.ground_enemy[t] = (frame.ground_enemy[t] * DENSITY_INTEGRAL_SCALE).max(0.0);
        frame.air_enemy[t] = (frame.air_enemy[t] * DENSITY_INTEGRAL_SCALE).max(0.0);
        frame.elite_boss[t] = (frame.elite_boss[t] * DENSITY_INTEGRAL_SCALE).max(0.0);
        frame.ally_present[t] = (frame.ally_present[t] * DENSITY_INTEGRAL_SCALE).max(0.0);
        frame.skill_ready[t] = (frame.skill_ready[t] * DENSITY_INTEGRAL_SCALE).max(0.0);
        frame.roadblock[t] = (frame.roadblock[t] * DENSITY_INTEGRAL_SCALE).max(0.0);

        if frame.ground_enemy[t] >= 0.55 {
            frame.ground_count = frame.ground_count.saturating_add(1);
        }
        if frame.air_enemy[t] >= 0.55 {
            frame.air_count = frame.air_count.saturating_add(1);
        }
        if frame.elite_boss[t] >= 0.50 {
            frame.boss_count = frame.boss_count.saturating_add(1);
        }
        if frame.ally_present[t] >= 0.55 {
            frame.ally_count = frame.ally_count.saturating_add(1);
        }
        if frame.skill_ready[t] >= 0.50 {
            frame.skill_count = frame.skill_count.saturating_add(1);
        }
        if frame.roadblock[t] >= 0.50 {
            frame.roadblock_count = frame.roadblock_count.saturating_add(1);
        }
    }

    Ok(frame)
}

/// CombatVision V2.1 / V2.2 流式 ConvGRU INT8 ONNX 推理后端（全预分配缓冲，4 FPS 热循环零堆分配）。
pub struct CombatVisionBackend {
    session: Session,
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    image3_buf: Vec<f32>,
    geom3_buf: Vec<f32>,
    h_buf: Vec<f32>,
    ground_id: Vec<i16>,
    air_id: Vec<i16>,
    surf_id: Vec<i16>,
    cached_key: Option<GeomCacheKey>,
}

impl CombatVisionBackend {
    /// 加载 CombatVision V2.1/V2.2 ONNX 模型，复用进程级共享 ORT 环境并在构造期自动推导分辨率。
    pub fn new(ort_lib_path: &str, model_path: &str) -> Result<Self, CombatError> {
        let env = shared_ort_env(ort_lib_path).map_err(CombatError::InitFailed)?;
        let path = Path::new(model_path);
        if !path.is_file() {
            return Err(CombatError::ModelLoadFailed(format!(
                "找不到 CombatVision ONNX 模型: {}",
                path.display()
            )));
        }

        let session = Session::builder(&env)
            .map_err(|e| CombatError::ModelLoadFailed(format!("CV2 Session::builder: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| CombatError::ModelLoadFailed(format!("CV2 opt level: {e}")))?
            .with_intra_threads(4)
            .map_err(|e| CombatError::ModelLoadFailed(format!("CV2 intra_threads: {e}")))?
            .with_inter_threads(1)
            .map_err(|e| CombatError::ModelLoadFailed(format!("CV2 inter_threads: {e}")))?
            .with_intra_op_spinning(false)
            .map_err(|e| CombatError::ModelLoadFailed(format!("CV2 spin control: {e}")))?
            .commit_from_file(path)
            .map_err(|e| CombatError::ModelLoadFailed(format!("加载 CombatVision ONNX 失败: {e}")))?;

        let in_descs: Vec<PortDesc<'_>> = session
            .inputs()
            .iter()
            .map(|o: &Outlet| PortDesc {
                name: o.name(),
                dtype: o.dtype(),
            })
            .collect();
        let out_descs: Vec<PortDesc<'_>> = session
            .outputs()
            .iter()
            .map(|o: &Outlet| PortDesc {
                name: o.name(),
                dtype: o.dtype(),
            })
            .collect();
        let contract = validate_vision_io_contract(&in_descs, &out_descs)?;

        let in_plane = contract.in_h * contract.in_w;
        let out_plane = contract.out_h * contract.out_w;

        Ok(Self {
            session,
            in_w: contract.in_w,
            in_h: contract.in_h,
            out_w: contract.out_w,
            out_h: contract.out_h,
            image3_buf: vec![0.0f32; 3 * in_plane],
            geom3_buf: vec![0.0f32; CV2_GEOM_CHANNELS * out_plane],
            h_buf: vec![0.0f32; CV2_HIDDEN_CHANNELS * out_plane],
            ground_id: vec![-1i16; out_plane],
            air_id: vec![-1i16; out_plane],
            surf_id: vec![-1i16; out_plane],
            cached_key: None,
        })
    }

    #[inline]
    pub fn input_size(&self) -> (usize, usize) {
        (self.in_w, self.in_h)
    }

    #[inline]
    pub fn output_size(&self) -> (usize, usize) {
        (self.out_w, self.out_h)
    }

    /// 清零 ConvGRU 隐藏态（切关、重同步、暂停、视口漂移、10° 拖拽偏转或黑屏过渡帧时必须调用）。
    #[inline]
    pub fn reset_hidden(&mut self) {
        self.h_buf.fill(0.0);
    }

    /// 失效 3 平面 Z-buffer 地块 ID 图与 `geom3` 缓存（热编辑同名 `stage.json` 后重加载关卡时强制重建光栅）。
    #[inline]
    pub fn invalidate_geom_cache(&mut self) {
        self.cached_key = None;
    }

    /// 只读访问当前 ConvGRU 隐藏态缓冲（供诊断与测试）。
    #[inline]
    pub fn hidden_state(&self) -> &[f32] {
        &self.h_buf
    }

    /// 消费单帧原始 RGBA_8888 字节执行 4 FPS 流式视觉推理（`active_rect` 传 `None` 时自动探测黑边）。
    #[allow(clippy::too_many_arguments)]
    pub fn infer(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        active_rect: Option<(u32, u32, u32, u32)>,
        preset: &StagePreset,
        fields: &StageStaticFields,
    ) -> Result<CombatVisionFrame, CombatError> {
        let t0 = Instant::now();
        if width == 0 || height == 0 {
            return Err(CombatError::InvalidFrame(format!(
                "CombatVision 帧尺寸为 0: {width}x{height}"
            )));
        }
        let row_bytes = (width as usize) * 4;
        let stride = if stride_bytes == 0 {
            row_bytes
        } else {
            stride_bytes
        };
        if stride < row_bytes {
            return Err(CombatError::InvalidFrame(format!(
                "CombatVision stride({stride}) < width*4({row_bytes})"
            )));
        }
        let min_required = (height as usize - 1)
            .saturating_mul(stride)
            .saturating_add(row_bytes);
        if rgba.len() < min_required {
            return Err(CombatError::InvalidFrame(format!(
                "CombatVision RGBA 缓冲不足: required>={min_required}, got={}",
                rgba.len()
            )));
        }

        let rect = active_rect.unwrap_or_else(|| detect_active_viewport(rgba, width, height, stride));
        let key = GeomCacheKey {
            stage_code: preset.stage_code.clone(),
            rows: fields.rows,
            cols: fields.cols,
            view_bits: [
                preset.view[0].to_bits(),
                preset.view[1].to_bits(),
                preset.view[2].to_bits(),
            ],
            frame_w: width,
            frame_h: height,
            active_rect: rect,
        };
        if self.cached_key.as_ref() != Some(&key) {
            build_tile_planes_and_geom3(
                preset,
                fields,
                rect,
                self.out_w,
                self.out_h,
                &mut self.ground_id,
                &mut self.air_id,
                &mut self.surf_id,
                &mut self.geom3_buf,
            );
            // 几何投影变化时同步清空过期 ConvGRU 隐藏态，防止错位特征残留
            self.h_buf.fill(0.0);
            self.cached_key = Some(key);
        }

        let crop = VisionCropRect::from_active_rect(rect);
        preprocess_rgba_to_image3(
            rgba,
            width,
            height,
            stride,
            crop,
            self.in_w,
            self.in_h,
            &mut self.image3_buf,
        );

        let t_image3 = TensorRef::from_array_view((
            [1usize, 3, self.in_h, self.in_w],
            self.image3_buf.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 CV2 image3 视图失败: {e}")))?;
        let t_geom3 = TensorRef::from_array_view((
            [1usize, CV2_GEOM_CHANNELS, self.out_h, self.out_w],
            self.geom3_buf.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 CV2 geom3 视图失败: {e}")))?;
        let t_h_in = TensorRef::from_array_view((
            [1usize, CV2_HIDDEN_CHANNELS, self.out_h, self.out_w],
            self.h_buf.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 CV2 h_in 视图失败: {e}")))?;

        let outputs = self
            .session
            .run(ort::inputs![
                "image3" => t_image3,
                "geom3" => t_geom3,
                "h_in" => t_h_in,
            ])
            .map_err(|e| CombatError::InferenceFailed(format!("CV2 Session::run 失败: {e}")))?;

        let (d_shape, d_slice) = outputs
            .get("density6")
            .ok_or_else(|| CombatError::InferenceFailed("CV2 输出缺少 density6".into()))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 CV2 density6 失败: {e}")))?;
        let (h_shape, h_slice) = outputs
            .get("h_out")
            .ok_or_else(|| CombatError::InferenceFailed("CV2 输出缺少 h_out".into()))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 CV2 h_out 失败: {e}")))?;

        if d_shape.len() != 4
            || d_shape[0] != 1
            || d_shape[1] != CV2_DENSITY_CHANNELS as i64
            || d_shape[2] != self.out_h as i64
            || d_shape[3] != self.out_w as i64
        {
            return Err(CombatError::InferenceFailed(format!(
                "CV2 density6 形状异常: expected=[1, 6, {}, {}], got={d_shape}",
                self.out_h, self.out_w
            )));
        }
        if h_shape.len() != 4
            || h_shape[0] != 1
            || h_shape[1] != CV2_HIDDEN_CHANNELS as i64
            || h_shape[2] != self.out_h as i64
            || h_shape[3] != self.out_w as i64
        {
            return Err(CombatError::InferenceFailed(format!(
                "CV2 h_out 形状异常: expected=[1, 16, {}, {}], got={h_shape}",
                self.out_h, self.out_w
            )));
        }
        if d_slice.iter().any(|v| !v.is_finite()) || h_slice.iter().any(|v| !v.is_finite()) {
            return Err(CombatError::InferenceFailed(
                "CV2 输出 density6/h_out 包含 NaN/Inf".into(),
            ));
        }

        self.h_buf.copy_from_slice(h_slice);
        let infer_ms = t0.elapsed().as_secs_f32() * 1000.0;
        integrate_density6(
            d_slice,
            self.out_w,
            self.out_h,
            &self.ground_id,
            &self.air_id,
            &self.surf_id,
            self.in_w,
            self.in_h,
            infer_ms,
        )
    }
}

/// 便捷离线辅助（供单测直接检查 3 平面 Z-buffer 光栅化与 `geom3` 尺度不变性）。
#[cfg(test)]
pub(crate) fn rasterize_stage_for_test(
    preset: &StagePreset,
    fields: &StageStaticFields,
    active_rect: (u32, u32, u32, u32),
    out_w: usize,
    out_h: usize,
) -> RasterizedTilePlanes {
    let mut ground_id = Vec::new();
    let mut air_id = Vec::new();
    let mut surf_id = Vec::new();
    let mut geom3 = Vec::new();
    build_tile_planes_and_geom3(
        preset,
        fields,
        active_rect,
        out_w,
        out_h,
        &mut ground_id,
        &mut air_id,
        &mut surf_id,
        &mut geom3,
    );
    RasterizedTilePlanes {
        out_h,
        out_w,
        ground_id,
        air_id,
        surf_id,
        geom3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::combat::stage::{BuildableKind, RowOrigin, StageTilePreset};

    fn sample_wall_stage() -> StagePreset {
        // 6×9 精简关卡（类似 0-1），(2,4) 为高台墙体，(3,4) 为其后方可行走地面道路
        let mut tiles = Vec::with_capacity(6 * 9);
        for r in 0..6u8 {
            for c in 0..9u8 {
                let (height, buildable, tile_key) = if r == 0 || r == 5 {
                    (1, BuildableKind::None, "tile_forbidden")
                } else if r == 3 && c == 0 {
                    (0, BuildableKind::None, "tile_end")
                } else if r == 2 && c == 8 {
                    (0, BuildableKind::None, "tile_start")
                } else if (r == 1 || r == 4) && (1..=7).contains(&c) {
                    (1, BuildableKind::Ranged, "tile_wall")
                } else if r == 2 && c == 4 {
                    (1, BuildableKind::Ranged, "tile_wall")
                } else if c == 0 || c == 8 {
                    (1, BuildableKind::None, "tile_forbidden")
                } else {
                    (0, BuildableKind::Melee, "tile_road")
                };
                tiles.push(StageTilePreset {
                    row: r,
                    col: c,
                    height,
                    buildable,
                    tile_key: tile_key.to_string(),
                });
            }
        }
        StagePreset {
            schema_version: 1,
            stage_code: "0-1-test".into(),
            rows: 6,
            cols: 9,
            row_origin: RowOrigin::BottomUp,
            view: [0.0, -4.81, -7.76],
            view_side: [0.59751, -5.31, -8.642108],
            initial_dp: 10.0,
            dp_rate_per_sec: 1.0,
            deploy_limit: 8,
            life_points: 3,
            tiles,
            squad_defaults: Vec::new(),
            stage_preview: None,
            avg_def_norm: None,
            avg_res_norm: None,
            ri: Vec::new(),
        }
    }

    #[test]
    fn vision_io_contract_supports_v22_384_and_v21_512_and_rejects_mismatch() {
        use ort::value::{Shape, SymbolicDimensions};

        let tensor = |ty: TensorElementType, dims: &[i64]| ort::value::ValueType::Tensor {
            ty,
            shape: Shape::new(dims.iter().copied()),
            dimension_symbols: SymbolicDimensions::empty(dims.len()),
        };

        for (in_h, in_w, out_h, out_w) in [(224i64, 384i64, 56i64, 96i64), (288, 512, 72, 128)] {
            let ins = [
                ("image3", tensor(TensorElementType::Float32, &[1, 3, in_h, in_w])),
                ("geom3", tensor(TensorElementType::Float32, &[1, 3, out_h, out_w])),
                ("h_in", tensor(TensorElementType::Float32, &[1, 16, out_h, out_w])),
            ];
            let outs = [
                ("density6", tensor(TensorElementType::Float32, &[1, 6, out_h, out_w])),
                ("h_out", tensor(TensorElementType::Float32, &[1, 16, out_h, out_w])),
            ];
            let in_p: Vec<_> = ins.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
            let out_p: Vec<_> = outs.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
            let c = validate_vision_io_contract(&in_p, &out_p).unwrap();
            assert_eq!(c.in_h, in_h as usize);
            assert_eq!(c.in_w, in_w as usize);
            assert_eq!(c.out_h, out_h as usize);
            assert_eq!(c.out_w, out_w as usize);
        }

        // 非 4× 倍率与错误通道数必须拒绝
        let bad_ins = [
            ("image3", tensor(TensorElementType::Float32, &[1, 3, 224, 384])),
            ("geom3", tensor(TensorElementType::Float32, &[1, 3, 72, 128])),
            ("h_in", tensor(TensorElementType::Float32, &[1, 16, 72, 128])),
        ];
        let bad_outs = [
            ("density6", tensor(TensorElementType::Float32, &[1, 6, 72, 128])),
            ("h_out", tensor(TensorElementType::Float32, &[1, 16, 72, 128])),
        ];
        let in_p: Vec<_> = bad_ins.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let out_p: Vec<_> = bad_outs.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        assert!(matches!(
            validate_vision_io_contract(&in_p, &out_p),
            Err(CombatError::ModelLoadFailed(_))
        ));
    }

    #[test]
    fn quad_rasterizer_excludes_wall_top_and_skirt_from_ground_includes_top_in_surf_and_geom3_is_scale_invariant() {
        let preset = sample_wall_stage();
        let fields = preset.precompute_static_fields();

        let p96 = rasterize_stage_for_test(&preset, &fields, (0, 0, 2400, 1080), 96, 56);
        let p128 = rasterize_stage_for_test(&preset, &fields, (0, 0, 2400, 1080), 128, 72);

        let wall_tid = (2 * V7_GRID_W_PAD + 4) as i16;
        let road_tid = (3 * V7_GRID_W_PAD + 4) as i16;
        let forb_tid = (0 * V7_GRID_W_PAD + 4) as i16;

        // 1) ground_id 绝不包含高台墙体或 tile_forbidden，且包含地面道路
        assert!(
            !p96.ground_id.contains(&wall_tid),
            "elevated wall must NOT appear in ground_id"
        );
        assert!(
            !p96.ground_id.contains(&forb_tid),
            "tile_forbidden must NOT appear in ground_id"
        );
        assert!(
            p96.ground_id.contains(&road_tid),
            "walkable road must appear in ground_id"
        );

        // 2) surf_id 包含高台墙体顶面 AND 地面道路，且排除 tile_forbidden
        let wall_surf_px = p96.surf_id.iter().filter(|&&id| id == wall_tid).count();
        assert!(wall_surf_px >= 8, "wall top must be rasterized into surf_id: {wall_surf_px}");
        assert!(p96.surf_id.contains(&road_tid));
        assert!(!p96.surf_id.contains(&forb_tid));

        // 3) 所有位于 surf_id == wall_tid 的像素，其 ground_id 必须为 -1（高台顶面彻底遮蔽地面）
        for idx in 0..p96.surf_id.len() {
            if p96.surf_id[idx] == wall_tid {
                assert_eq!(
                    p96.ground_id[idx], -1,
                    "wall top pixel {idx} must be occluded (-1) in ground_id"
                );
            }
        }

        // 4) air_id 包含所有地块（含高台、地面与禁区）
        assert!(p96.air_id.contains(&wall_tid));
        assert!(p96.air_id.contains(&road_tid));
        assert!(p96.air_id.contains(&forb_tid));

        // 5) geom3 尺度不变性：96×56 与 128×72 在同一地面格 (3, 4) 上的 ch1/ch2 均值几乎完全相等
        let mean_ch = |planes: &RasterizedTilePlanes, ch: usize, target_tid: i16| -> f32 {
            let n = planes.out_w * planes.out_h;
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for i in 0..n {
                if planes.air_id[i] == target_tid {
                    sum += planes.geom3[ch * n + i];
                    cnt += 1;
                }
            }
            assert!(cnt > 0);
            sum / cnt as f32
        };
        let tw_96 = mean_ch(&p96, 1, road_tid);
        let tw_128 = mean_ch(&p128, 1, road_tid);
        let th_96 = mean_ch(&p96, 2, road_tid);
        let th_128 = mean_ch(&p128, 2, road_tid);
        assert!(tw_96 > 0.1 && tw_96 <= 1.5);
        assert!(th_96 > 0.1 && th_96 <= 1.5);
        assert!(
            (tw_96 - tw_128).abs() < 1e-3,
            "geom3 ch1 must be scale-invariant between 96x56 ({tw_96}) and 128x72 ({tw_128})"
        );
        // 96×56 与 128×72 纵横比存在 28/27 (56/96 ÷ 72/128) 的离散分辨率因子，按该比例折算后精确一致
        let expected_th_ratio = (56.0f32 / 96.0) / (72.0 / 128.0);
        assert!(
            ((th_96 / th_128) - expected_th_ratio).abs() < 1e-3,
            "geom3 ch2 ratio must match aspect ratio factor {expected_th_ratio}: 96x56={th_96}, 128x72={th_128}"
        );
    }

    #[test]
    fn integrate_density6_applies_001_scale_and_routes_each_channel_to_exact_plane() {
        let out_w = 4usize;
        let out_h = 2usize;
        let plane = out_w * out_h;
        let t_ground = 3 * V7_GRID_W_PAD + 5;
        let t_air = 1 * V7_GRID_W_PAD + 2;
        let t_wall = 2 * V7_GRID_W_PAD + 4;

        let mut ground_id = vec![-1i16; plane];
        let mut air_id = vec![-1i16; plane];
        let mut surf_id = vec![-1i16; plane];
        ground_id[0] = t_ground as i16;
        ground_id[1] = t_ground as i16;
        air_id[2] = t_air as i16;
        surf_id[3] = t_wall as i16;
        surf_id[4] = t_wall as i16;

        let mut density6 = vec![0.0f32; CV2_DENSITY_CHANNELS * plane];
        // ch0 ground_enemy: 40 + 60 = 100 -> *0.01 = 1.0
        density6[0 * plane + 0] = 40.0;
        density6[0 * plane + 1] = 60.0;
        // ch1 air_enemy: 150 -> *0.01 = 1.5
        density6[1 * plane + 2] = 150.0;
        // ch2 elite_boss: 80 -> *0.01 = 0.8
        density6[2 * plane + 0] = 80.0;
        // ch3 ally_present on wall: 55 + 45 = 100 -> 1.0
        density6[3 * plane + 3] = 55.0;
        density6[3 * plane + 4] = 45.0;
        // ch4 skill_ready on wall: 70 -> 0.7
        density6[4 * plane + 3] = 70.0;
        // ch5 roadblock on ground: 90 -> 0.9
        density6[5 * plane + 1] = 90.0;

        let frame = integrate_density6(
            &density6,
            out_w,
            out_h,
            &ground_id,
            &air_id,
            &surf_id,
            384,
            224,
            4.2,
        )
        .unwrap();

        assert!((frame.ground_enemy[t_ground] - 1.0).abs() < 1e-6);
        assert!((frame.air_enemy[t_air] - 1.5).abs() < 1e-6);
        assert!((frame.elite_boss[t_ground] - 0.8).abs() < 1e-6);
        assert!((frame.ally_present[t_wall] - 1.0).abs() < 1e-6);
        assert!((frame.skill_ready[t_wall] - 0.7).abs() < 1e-6);
        assert!((frame.roadblock[t_ground] - 0.9).abs() < 1e-6);
        assert_eq!(frame.ground_count, 1);
        assert_eq!(frame.air_count, 1);
        assert_eq!(frame.boss_count, 1);
        assert_eq!(frame.ally_count, 1);
        assert_eq!(frame.skill_count, 1);
        assert_eq!(frame.roadblock_count, 1);
    }

    #[test]
    fn preprocess_rgba_to_image3_applies_crop_stride_and_imagenet_normalization() {
        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4 + 32;
        let mut rgba = vec![0u8; stride * (h as usize)];
        // 用固定常量 RGB (128, 64, 192) 填充全画面，验证双线性缩放 + ImageNet 归一化精确匹配
        for y in 0..h as usize {
            let row = y * stride;
            for x in 0..w as usize {
                let off = row + x * 4;
                rgba[off] = 128;
                rgba[off + 1] = 64;
                rgba[off + 2] = 192;
                rgba[off + 3] = 255;
            }
        }
        let crop = VisionCropRect::from_active_rect((0, 0, w, h));
        assert!((crop.cy0 - (h as f32 * 0.02).round()).abs() < 1e-3);
        assert!((crop.cy1 - (h as f32 * 0.87).round()).abs() < 1e-3);

        let in_w = 32usize;
        let in_h = 16usize;
        let mut buf = vec![0.0f32; 3 * in_w * in_h];
        preprocess_rgba_to_image3(&rgba, w, h, stride, crop, in_w, in_h, &mut buf);

        let exp_r = (128.0 / 255.0 - IMAGENET_MEAN[0]) * IMAGENET_INV_STD[0];
        let exp_g = (64.0 / 255.0 - IMAGENET_MEAN[1]) * IMAGENET_INV_STD[1];
        let exp_b = (192.0 / 255.0 - IMAGENET_MEAN[2]) * IMAGENET_INV_STD[2];
        let plane = in_w * in_h;
        assert!((buf[0] - exp_r).abs() < 1e-4);
        assert!((buf[plane] - exp_g).abs() < 1e-4);
        assert!((buf[2 * plane] - exp_b).abs() < 1e-4);
        assert!(buf.iter().all(|v| v.is_finite()));
    }
}
