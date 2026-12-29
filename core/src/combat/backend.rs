//! 实时作战策略后端抽象、零模型演示后端与 ONNX V7 推理后端。
//!
//! 为什么把 `DemoHeuristicBackend` 与 `OrtV7Backend` 统一在 `CombatBackend` trait 下：
//! - 遵守帧铁律：所有后端直接读取 `ImageReader` 原始 RGBA 切片并原生支持 `stride_bytes` 行对齐，
//!   Kotlin 侧无需为了去 padding 额外拷贝或构造 Java `Bitmap`；
//! - `DemoHeuristicBackend` 零模型、零堆分配采样，使真机在未下发 V7 权重前即可端到端跑通
//!   `Capture -> Rust -> GhostOverlay -> Accessibility` 全链路；
//! - `OrtV7Backend` 严格对齐 `CombatONNXWrapper`（12 输入 + 4 输出 + `[1, 16, 384]` 递归记忆 `h_in`/`h_out`），
//!   复用 `perception::ui_encoder::shared_ort_env` 进程级单例并在构造期校验 I/O 契约、推理期严禁索引 panic。

use std::path::Path;
use std::time::Instant;

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;

use crate::combat::geometry::{dock_slot_box, tile_box, DockSpec, GridSpec, ScreenLayout};
use crate::combat::types::{CombatDirection, CombatError, CombatIntent, NormRect};
use crate::perception::ui_encoder::shared_ort_env;

/// `CombatONNXWrapper` 固定特征维度常量（与训练/导出端严格逐维对齐）。
pub const V7_GRID_H_PAD: usize = 10;
pub const V7_GRID_W_PAD: usize = 14;
pub const V7_TILES_PAD: usize = V7_GRID_H_PAD * V7_GRID_W_PAD;
pub const V7_GRID_CHANNELS: usize = 32;
pub const V7_SQUAD_SLOTS: usize = 8;
pub const V7_SQUAD_FEAT: usize = 37;
pub const V7_GLOB_FEAT: usize = 19;
pub const V7_ENTITIES_MAX: usize = 8;
pub const V7_ENTITY_FEAT: usize = 16;
pub const V7_EVENTS_MAX: usize = 64;
pub const V7_EVENT_FEAT: usize = 15;
pub const V7_MASK_TYPES: usize = 4;
pub const V7_DIRS: usize = 4;
pub const V7_DIR_BIAS_FEAT: usize = 8;
pub const V7_ACT5_CLASSES: usize = 5;

/// V7 递归工作记忆张量形状 `[1, 16, 384]`（6144 个 FP32 浮点）。
pub const V7_MEM_BATCH: usize = 1;
pub const V7_MEM_SLOTS: usize = 16;
pub const V7_MEM_DIM: usize = 384;
pub const V7_MEM_LEN: usize = V7_MEM_BATCH * V7_MEM_SLOTS * V7_MEM_DIM;

/// `CombatONNXWrapper` 必选的 12 个输入名与 4 个输出名。
pub const V7_REQUIRED_INPUTS: [&str; 12] = [
    "grid",
    "squad",
    "glob",
    "entities",
    "entity_tiles",
    "events",
    "event_tiles",
    "mask_type",
    "mask_slot",
    "mask_tile",
    "dir_bias_f32",
    "h_in",
];
pub const V7_REQUIRED_OUTPUTS: [&str; 4] = ["act5_logits", "slot_logits", "td_logits", "h_out"];

/// 单帧输入观测包（零拷贝借用底层 RGBA 缓冲与可选结构化 V7 张量批）。
pub struct CombatFrameObs<'a> {
    pub rgba: &'a [u8],
    pub width: u32,
    pub height: u32,
    /// 行步长（字节）；`0` 表示紧密排列 `width * 4`，非零时直接对应 Android `Image.Plane.rowStride`。
    pub stride_bytes: u32,
    pub timestamp_ms: u64,
    pub external_danger: bool,
    pub layout: ScreenLayout,
    pub grid: GridSpec,
    pub dock: DockSpec,
    /// 可选结构化 V7 观测张量批；未挂载视觉到 V7 编码器时为 `None`，`OrtV7Backend` 安全返回 `Wait`。
    pub v7_batch: Option<&'a V7TensorBatch>,
}

impl<'a> CombatFrameObs<'a> {
    /// 校验帧宽高、行步长与缓冲字节数，返回有效的行步长（字节）。
    ///
    /// 为什么允许末行不含尾部 padding：
    /// Android `ImageReader` 某些驱动返回缓冲长度为 `(height - 1) * rowStride + width * 4`，
    /// 严格按此下界校验可兼容真机与紧密缓冲，且绝不越界读取。
    pub fn validate_and_stride(&self) -> Result<usize, CombatError> {
        if self.width == 0 || self.height == 0 {
            return Err(CombatError::InvalidFrame(format!(
                "帧尺寸为 0: {}x{}",
                self.width, self.height
            )));
        }
        let row_bytes = (self.width as usize)
            .checked_mul(4)
            .ok_or_else(|| CombatError::InvalidFrame("帧行字节数乘法溢出".into()))?;
        let stride = if self.stride_bytes == 0 {
            row_bytes
        } else {
            self.stride_bytes as usize
        };
        if stride < row_bytes {
            return Err(CombatError::InvalidFrame(format!(
                "stride_bytes({stride}) 小于 width*4({row_bytes})"
            )));
        }
        let min_required = (self.height as usize - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or_else(|| CombatError::InvalidFrame("帧缓冲长度计算溢出".into()))?;
        if self.rgba.len() < min_required {
            return Err(CombatError::InvalidFrame(format!(
                "RGBA 缓冲不足: required>={min_required}, got={}",
                self.rgba.len()
            )));
        }
        Ok(stride)
    }
}

/// 策略后端原始输出（送入 `IntentToGesturePlanner` 做安全门控与手势合成）。
#[derive(Clone, Debug, PartialEq)]
pub struct RawCombatOutput {
    pub intent: CombatIntent,
    pub confidence: f32,
    /// 可选目标棋盘格（仅 `Deploy` 或显式视觉追踪后端填充；V7 的非部署意图恒为 `None`，避免未训练 `td_logits` 误导）。
    pub target_tile: Option<(u8, u8)>,
    pub latency_ms: f32,
    /// 可选诊断备注（如未挂载 V7 观测编码器时的 `"waiting_v7_obs"`）。
    pub note: Option<String>,
}

/// 作战推理后端统一抽象。
pub trait CombatBackend: Send {
    fn name(&self) -> &str;
    fn model_ready(&self) -> bool;
    fn infer(&mut self, obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError>;
    fn reset_memory(&mut self);
}

/// 零模型、零 Bitmap 启发式演示后端。
///
/// 为什么使用 ROI 亮度/色度能量采样 + 确定性战术周期：
/// - 真实消费屏幕原始 RGBA 像素（暗屏/黑屏不误触发，亮卡槽与高能量地块优先被选中）；
/// - 稳定周期性产出 `Deploy` -> `Wait` -> `SkillOn` -> `Wait` -> `Retreat` -> `Wait`，
///   便于在真机上即时验证幽灵覆层绘制、冷却节流与三段式无障碍手势执行。
pub struct DemoHeuristicBackend {
    phase: u8,
    active_unit: Option<(u8, u8, u8)>,
}

impl Default for DemoHeuristicBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl DemoHeuristicBackend {
    pub fn new() -> Self {
        Self {
            phase: 0,
            active_unit: None,
        }
    }
}

/// 在归一化矩形内采样 `samples_per_axis × samples_per_axis` 个像素点，返回 `(平均亮度, 综合能量)`。
/// 全程零堆分配，严格按 `stride` 寻址。
fn sample_roi_luma_energy(
    rgba: &[u8],
    w: u32,
    h: u32,
    stride: usize,
    rect: NormRect,
    samples_per_axis: usize,
) -> (f32, f32) {
    let sw = w as usize;
    let sh = h as usize;
    let x0 = ((rect.x0 * w as f32).floor() as usize).min(sw.saturating_sub(1));
    let y0 = ((rect.y0 * h as f32).floor() as usize).min(sh.saturating_sub(1));
    let x1 = ((rect.x1 * w as f32).ceil() as usize).clamp(x0 + 1, sw);
    let y1 = ((rect.y1 * h as f32).ceil() as usize).clamp(y0 + 1, sh);

    let span_x = x1 - x0;
    let span_y = y1 - y0;
    let n = samples_per_axis.max(1);

    let mut sum_luma = 0.0f32;
    let mut sum_chroma = 0.0f32;
    let mut min_luma = 1.0f32;
    let mut max_luma = 0.0f32;
    let mut count = 0u32;

    for iy in 0..n {
        let py = y0 + (iy * span_y + span_y / 2) / n;
        let py = py.min(y1 - 1);
        let row_off = py * stride;
        for ix in 0..n {
            let px = x0 + (ix * span_x + span_x / 2) / n;
            let px = px.min(x1 - 1);
            let idx = row_off + px * 4;
            let r = rgba[idx] as f32 / 255.0;
            let g = rgba[idx + 1] as f32 / 255.0;
            let b = rgba[idx + 2] as f32 / 255.0;
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            let cmax = r.max(g).max(b);
            let cmin = r.min(g).min(b);
            sum_luma += luma;
            sum_chroma += cmax - cmin;
            min_luma = min_luma.min(luma);
            max_luma = max_luma.max(luma);
            count += 1;
        }
    }

    if count == 0 {
        return (0.0, 0.0);
    }
    let inv = 1.0 / count as f32;
    let mean_luma = sum_luma * inv;
    let mean_chroma = sum_chroma * inv;
    let contrast = max_luma - min_luma;
    let energy = (0.55 * mean_luma + 0.30 * mean_chroma + 0.15 * contrast).clamp(0.0, 1.0);
    (mean_luma, energy)
}

impl CombatBackend for DemoHeuristicBackend {
    fn name(&self) -> &str {
        "demo-heuristic-v1"
    }

    fn model_ready(&self) -> bool {
        true
    }

    fn reset_memory(&mut self) {
        self.phase = 0;
        self.active_unit = None;
    }

    fn infer(&mut self, obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
        let t0 = Instant::now();
        let stride = obs.validate_and_stride()?;
        obs.grid.validate()?;
        obs.dock.validate()?;

        // 1) 扫描底部待部署槽位，选取亮度/色度能量最高的卡槽（模拟可用高光卡片）
        let mut best_slot = 0u8;
        let mut best_dock_score = -1.0f32;
        let mut max_dock_luma = 0.0f32;
        for slot in 0..obs.dock.slot_count {
            if let Some(rect) = dock_slot_box(&obs.layout, &obs.dock, slot) {
                let (luma, energy) =
                    sample_roi_luma_energy(obs.rgba, obs.width, obs.height, stride, rect, 4);
                max_dock_luma = max_dock_luma.max(luma);
                if energy > best_dock_score {
                    best_dock_score = energy;
                    best_slot = slot;
                }
            }
        }

        // 2) 扫描战场网格（优先内圈可部署区），选取能量最高的目标格
        let r_start = if obs.grid.rows >= 3 { 1 } else { 0 };
        let r_end = if obs.grid.rows >= 3 {
            obs.grid.rows - 1
        } else {
            obs.grid.rows
        };
        let c_start = if obs.grid.cols >= 3 { 1 } else { 0 };
        let c_end = if obs.grid.cols >= 3 {
            obs.grid.cols - 1
        } else {
            obs.grid.cols
        };

        let mut best_row = r_start;
        let mut best_col = c_start;
        let mut best_tile_score = -1.0f32;
        let mut sum_grid_luma = 0.0f32;
        let mut sampled_tiles = 0u32;

        for r in r_start..r_end {
            for c in c_start..c_end {
                if let Some(rect) = tile_box(&obs.layout, &obs.grid, r, c) {
                    let (luma, energy) =
                        sample_roi_luma_energy(obs.rgba, obs.width, obs.height, stride, rect, 3);
                    sum_grid_luma += luma;
                    sampled_tiles += 1;
                    if energy > best_tile_score {
                        best_tile_score = energy;
                        best_row = r;
                        best_col = c;
                    }
                }
            }
        }
        let mean_grid_luma = if sampled_tiles > 0 {
            sum_grid_luma / sampled_tiles as f32
        } else {
            0.0
        };

        // 暗屏/纯黑过渡帧：安全待命，不触发任何演示手势
        if max_dock_luma < 0.08 && mean_grid_luma < 0.08 {
            return Ok(RawCombatOutput {
                intent: CombatIntent::Wait,
                confidence: 0.65,
                target_tile: None,
                latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
                note: None,
            });
        }

        // 若外部修改了网格或槽位配置导致旧记录越界，自动清空演示追踪状态
        if let Some((s, r, c)) = self.active_unit {
            if s >= obs.dock.slot_count || r >= obs.grid.rows || c >= obs.grid.cols {
                self.active_unit = None;
                self.phase = 0;
            }
        }

        // 3) 根据四个相邻地块的能量选择朝向，使演示部署方向真实响应画面分布
        let pick_direction = |row: u8, col: u8| -> CombatDirection {
            let candidates = [
                (CombatDirection::Up, row.checked_sub(1).map(|nr| (nr, col))),
                (
                    CombatDirection::Right,
                    (col + 1 < obs.grid.cols).then_some((row, col + 1)),
                ),
                (
                    CombatDirection::Down,
                    (row + 1 < obs.grid.rows).then_some((row + 1, col)),
                ),
                (
                    CombatDirection::Left,
                    col.checked_sub(1).map(|nc| (row, nc)),
                ),
            ];
            let mut best_dir = CombatDirection::Right;
            let mut best_dir_score = -1.0f32;
            for (dir, neighbor) in candidates {
                if let Some((nr, nc)) = neighbor {
                    if let Some(rect) = tile_box(&obs.layout, &obs.grid, nr, nc) {
                        let (_, energy) = sample_roi_luma_energy(
                            obs.rgba, obs.width, obs.height, stride, rect, 2,
                        );
                        if energy > best_dir_score {
                            best_dir_score = energy;
                            best_dir = dir;
                        }
                    }
                }
            }
            best_dir
        };

        let base_conf = (0.70 + 0.24 * best_dock_score.max(best_tile_score).clamp(0.0, 1.0))
            .clamp(0.70, 0.95);

        let (intent, target_tile) = match self.phase {
            0 => {
                if best_dock_score >= 0.12 {
                    let dir = pick_direction(best_row, best_col);
                    self.active_unit = Some((best_slot, best_row, best_col));
                    self.phase = 1;
                    (
                        CombatIntent::Deploy {
                            slot: best_slot,
                            row: best_row,
                            col: best_col,
                            dir,
                        },
                        Some((best_row, best_col)),
                    )
                } else {
                    (CombatIntent::Wait, None)
                }
            }
            1 => {
                self.phase = 2;
                (CombatIntent::Wait, None)
            }
            2 => {
                if let Some((slot, row, col)) = self.active_unit {
                    self.phase = 3;
                    (CombatIntent::SkillOn { slot }, Some((row, col)))
                } else {
                    self.phase = 0;
                    (CombatIntent::Wait, None)
                }
            }
            3 => {
                self.phase = 4;
                (CombatIntent::Wait, None)
            }
            4 => {
                if let Some((slot, row, col)) = self.active_unit.take() {
                    self.phase = 5;
                    (CombatIntent::Retreat { slot }, Some((row, col)))
                } else {
                    self.phase = 0;
                    (CombatIntent::Wait, None)
                }
            }
            _ => {
                self.phase = 0;
                (CombatIntent::Wait, None)
            }
        };

        Ok(RawCombatOutput {
            intent,
            confidence: base_conf,
            target_tile,
            latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
            note: None,
        })
    }
}

/// `CombatONNXWrapper` 结构化观测输入批（对应 12 输入中的 11 个单帧观测张量，第 12 个 `h_in` 由 `OrtV7Backend` 持久化维护）。
#[derive(Clone, Debug)]
pub struct V7TensorBatch {
    pub rows: u8,
    pub cols: u8,
    /// `grid`: `[1, 32, H, W]` (`f32`)
    pub grid: Vec<f32>,
    /// `squad`: `[1, 8, 37]` (`f32`)
    pub squad: Vec<f32>,
    /// `glob`: `[1, 19]` (`f32`)
    pub glob: Vec<f32>,
    /// `entities`: `[1, 8, 16]` (`f32`)
    pub entities: Vec<f32>,
    /// `entity_tiles`: `[1, 8]` (`i16`)
    pub entity_tiles: Vec<i16>,
    /// `events`: `[1, 64, 15]` (`f32`)
    pub events: Vec<f32>,
    /// `event_tiles`: `[1, 64]` (`i16`)
    pub event_tiles: Vec<i16>,
    /// `mask_type`: `[1, 4]` (`f32`)
    pub mask_type: Vec<f32>,
    /// `mask_slot`: `[1, 4, 8]` (`f32`)
    pub mask_slot: Vec<f32>,
    /// `mask_tile`: `[1, 8, H * W]` (`f32`)
    pub mask_tile: Vec<f32>,
    /// `dir_bias_f32`: `[1, 8, H * W, 4, 8]` (`f32`)
    pub dir_bias_f32: Vec<f32>,
}

impl V7TensorBatch {
    /// 构建指定 `(rows, cols)` 的全零合法 V7 观测批（便于单测与占位初始化）。
    pub fn zeros(rows: u8, cols: u8) -> Result<Self, CombatError> {
        if rows == 0 || cols == 0 {
            return Err(CombatError::InvalidConfig(format!(
                "V7TensorBatch 行列数必须 >= 1，实际: {rows}x{cols}"
            )));
        }
        let hw = (rows as usize) * (cols as usize);
        Ok(Self {
            rows,
            cols,
            grid: vec![0.0; V7_GRID_CHANNELS * hw],
            squad: vec![0.0; V7_SQUAD_SLOTS * V7_SQUAD_FEAT],
            glob: vec![0.0; V7_GLOB_FEAT],
            entities: vec![0.0; V7_ENTITIES_MAX * V7_ENTITY_FEAT],
            entity_tiles: vec![0; V7_ENTITIES_MAX],
            events: vec![0.0; V7_EVENTS_MAX * V7_EVENT_FEAT],
            event_tiles: vec![0; V7_EVENTS_MAX],
            mask_type: vec![0.0; V7_MASK_TYPES],
            mask_slot: vec![0.0; V7_MASK_TYPES * V7_SQUAD_SLOTS],
            mask_tile: vec![0.0; V7_SQUAD_SLOTS * hw],
            dir_bias_f32: vec![0.0; V7_SQUAD_SLOTS * hw * V7_DIRS * V7_DIR_BIAS_FEAT],
        })
    }

    /// 严格校验全部 11 个观测张量的元素数量与浮点有限性，防止形状失配或 NaN/Inf 污染推理。
    pub fn validate(&self, expected_rows: u8, expected_cols: u8) -> Result<(), CombatError> {
        if self.rows == 0 || self.cols == 0 {
            return Err(CombatError::InferenceFailed(format!(
                "V7TensorBatch 维度非法: {}x{}",
                self.rows, self.cols
            )));
        }
        if self.rows != expected_rows || self.cols != expected_cols {
            return Err(CombatError::InferenceFailed(format!(
                "V7TensorBatch 网格尺寸({}x{}) 与配置({}x{}) 不一致",
                self.rows, self.cols, expected_rows, expected_cols
            )));
        }
        let hw = (self.rows as usize) * (self.cols as usize);

        let check_f32 = |name: &str, v: &[f32], expected: usize| -> Result<(), CombatError> {
            if v.len() != expected {
                return Err(CombatError::InferenceFailed(format!(
                    "V7 输入 {name} 长度异常: expected={expected}, got={}",
                    v.len()
                )));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(CombatError::InferenceFailed(format!(
                    "V7 输入 {name} 包含 NaN/Inf"
                )));
            }
            Ok(())
        };
        let check_i16 = |name: &str, v: &[i16], expected: usize| -> Result<(), CombatError> {
            if v.len() != expected {
                return Err(CombatError::InferenceFailed(format!(
                    "V7 输入 {name} 长度异常: expected={expected}, got={}",
                    v.len()
                )));
            }
            Ok(())
        };

        check_f32("grid", &self.grid, V7_GRID_CHANNELS * hw)?;
        check_f32("squad", &self.squad, V7_SQUAD_SLOTS * V7_SQUAD_FEAT)?;
        check_f32("glob", &self.glob, V7_GLOB_FEAT)?;
        check_f32("entities", &self.entities, V7_ENTITIES_MAX * V7_ENTITY_FEAT)?;
        check_i16("entity_tiles", &self.entity_tiles, V7_ENTITIES_MAX)?;
        check_f32("events", &self.events, V7_EVENTS_MAX * V7_EVENT_FEAT)?;
        check_i16("event_tiles", &self.event_tiles, V7_EVENTS_MAX)?;
        check_f32("mask_type", &self.mask_type, V7_MASK_TYPES)?;
        check_f32("mask_slot", &self.mask_slot, V7_MASK_TYPES * V7_SQUAD_SLOTS)?;
        check_f32("mask_tile", &self.mask_tile, V7_SQUAD_SLOTS * hw)?;
        check_f32(
            "dir_bias_f32",
            &self.dir_bias_f32,
            V7_SQUAD_SLOTS * hw * V7_DIRS * V7_DIR_BIAS_FEAT,
        )?;

        Ok(())
    }

    /// 校验已按 V7 静态画布（通常为 `10x14`）填充的观测批是否合法覆盖当前逻辑关卡尺寸 `(stage_rows, stage_cols)`。
    ///
    /// 为什么区分 `validate` 与 `validate_for_stage`：
    /// `combat_v70b_int8.onnx` 导出为静态 `[1, 32, 10, 14]` 网格，小图（如 `1-7` 的 `7x11`）
    /// 落在左上逻辑索引 `0..7 × 0..11`，外围 padding 由 `grid[ch0]=0` 与 `mask_tile=0` 屏蔽。
    pub fn validate_for_stage(&self, stage_rows: u8, stage_cols: u8) -> Result<(), CombatError> {
        if stage_rows == 0 || stage_cols == 0 {
            return Err(CombatError::InferenceFailed(format!(
                "逻辑关卡网格维度非法: {stage_rows}x{stage_cols}"
            )));
        }
        if self.rows < stage_rows || self.cols < stage_cols {
            return Err(CombatError::InferenceFailed(format!(
                "V7TensorBatch 画布({}x{}) 小于当前关卡({stage_rows}x{stage_cols})",
                self.rows, self.cols
            )));
        }
        self.validate(self.rows, self.cols)
    }
}

/// `CombatONNXWrapper` 4 输出张量解码与严格形状/有限性校验（纯 Rust，便于离线单测）。
///
/// 对齐 `model_v7.py` 与 `obs_encoder_v7.mjs` 契约：
/// - `act5_logits`: `[1, 5]` -> `[Wait, Deploy, SkillOn, SkillOff, Retreat]`
/// - `slot_logits`: `[1, 8]` -> 8 槽位打分（仅在 `0..min(dock.slot_count, 8)` 内取 argmax）
/// - `td_logits`: `[1, H * W * 4]` -> 联合 (地块, 朝向) 打分：`a_td = argmax(td_logits)`，
///   `tile_idx = a_td / 4`，`dir_idx = a_td % 4`（`0=Up, 1=Right, 2=Down, 3=Left`）
/// - `h_out`: `[1, 16, 384]`（6144 个有限 FP32）
///
/// 为什么非 `Deploy` 意图的 `target_tile` 强制为 `None`：
/// V7 训练中 `td_logits` 仅在部署动作上施加监督，技能/撤退动作必须从会话侧已部署追踪表
/// `deployed_slots` 获取真实干员坐标，严禁把未监督的 `td_logits` 峰值当作目标地块。
pub fn decode_v7_outputs(
    act5_logits: &[f32],
    slot_logits: &[f32],
    td_logits: &[f32],
    h_out: &[f32],
    grid: &GridSpec,
    dock: &DockSpec,
    latency_ms: f32,
) -> Result<RawCombatOutput, CombatError> {
    // 前置校验配置，确保 rows/cols/slot_count 严格 >= 1，杜绝任何除零 panic
    grid.validate()?;
    dock.validate()?;

    if !latency_ms.is_finite() || latency_ms < 0.0 {
        return Err(CombatError::InferenceFailed(format!(
            "latency_ms 非法: {latency_ms}"
        )));
    }
    if act5_logits.len() != V7_ACT5_CLASSES {
        return Err(CombatError::InferenceFailed(format!(
            "act5_logits 长度应为 {V7_ACT5_CLASSES}，实际: {}",
            act5_logits.len()
        )));
    }
    if slot_logits.len() != V7_SQUAD_SLOTS {
        return Err(CombatError::InferenceFailed(format!(
            "slot_logits 长度应为 {V7_SQUAD_SLOTS}，实际: {}",
            slot_logits.len()
        )));
    }
    let expected_td = (grid.rows as usize)
        .checked_mul(grid.cols as usize)
        .and_then(|hw| hw.checked_mul(V7_DIRS))
        .ok_or_else(|| CombatError::InferenceFailed("td_logits 期望长度溢出".into()))?;
    if td_logits.len() != expected_td {
        return Err(CombatError::InferenceFailed(format!(
            "td_logits 长度应为 {expected_td} ({}*{}*4)，实际: {}",
            grid.rows,
            grid.cols,
            td_logits.len()
        )));
    }
    if h_out.len() != V7_MEM_LEN {
        return Err(CombatError::InferenceFailed(format!(
            "h_out 长度应为 {V7_MEM_LEN} ([1,16,384])，实际: {}",
            h_out.len()
        )));
    }

    let check_finite = |name: &str, slice: &[f32]| -> Result<(), CombatError> {
        if slice.iter().any(|v| !v.is_finite()) {
            return Err(CombatError::InferenceFailed(format!(
                "V7 输出 {name} 包含 NaN/Inf"
            )));
        }
        Ok(())
    };
    check_finite("act5_logits", act5_logits)?;
    check_finite("slot_logits", slot_logits)?;
    check_finite("td_logits", td_logits)?;
    check_finite("h_out", h_out)?;

    let (action_idx, confidence) = softmax_argmax(act5_logits);
    let slot_limit = (dock.slot_count as usize).min(V7_SQUAD_SLOTS);
    let (slot_idx, _) = argmax(&slot_logits[..slot_limit]);
    let (a_td, _) = argmax(td_logits);

    let tile_idx = a_td / V7_DIRS;
    let dir_idx = a_td % V7_DIRS;
    let slot = slot_idx as u8;
    let row = (tile_idx / grid.cols as usize) as u8;
    let col = (tile_idx % grid.cols as usize) as u8;
    let dir = match dir_idx {
        0 => CombatDirection::Up,
        1 => CombatDirection::Right,
        2 => CombatDirection::Down,
        _ => CombatDirection::Left,
    };

    let (intent, target_tile) = match action_idx {
        0 => (CombatIntent::Wait, None),
        1 => (
            CombatIntent::Deploy {
                slot,
                row,
                col,
                dir,
            },
            Some((row, col)),
        ),
        2 => (CombatIntent::SkillOn { slot }, None),
        3 => (CombatIntent::SkillOff { slot }, None),
        _ => (CombatIntent::Retreat { slot }, None),
    };

    Ok(RawCombatOutput {
        intent,
        confidence,
        target_tile,
        latency_ms,
        note: None,
    })
}

fn argmax(logits: &[f32]) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, best_v)
}

fn softmax_argmax(logits: &[f32]) -> (usize, f32) {
    let (best_i, max_v) = argmax(logits);
    let mut sum_exp = 0.0f32;
    for &v in logits {
        sum_exp += (v - max_v).exp();
    }
    let prob = if sum_exp > 0.0 && sum_exp.is_finite() {
        (1.0 / sum_exp).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (best_i, prob)
}

/// 基于 ONNX Runtime 的 V7 递归记忆作战后端（持有 `[1, 16, 384]` FP32 `h_mem`）。
pub struct OrtV7Backend {
    session: Session,
    h_mem: Vec<f32>,
    backend_name: String,
}

impl OrtV7Backend {
    /// 加载 `CombatONNXWrapper` ONNX 模型，复用进程级共享 ORT 环境，并校验全部 12 输入 + 4 输出契约。
    pub fn new(ort_lib_path: &str, model_path: &str) -> Result<Self, CombatError> {
        let env = shared_ort_env(ort_lib_path).map_err(CombatError::InitFailed)?;
        let path = Path::new(model_path);
        if !path.is_file() {
            return Err(CombatError::ModelLoadFailed(format!(
                "找不到 V7 作战 ONNX 模型: {}",
                path.display()
            )));
        }

        let session = Session::builder(&env)
            .map_err(|e| CombatError::ModelLoadFailed(format!("Session::builder: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| CombatError::ModelLoadFailed(format!("opt level: {e}")))?
            .with_intra_threads(4)
            .map_err(|e| CombatError::ModelLoadFailed(format!("intra_threads: {e}")))?
            .with_inter_threads(1)
            .map_err(|e| CombatError::ModelLoadFailed(format!("inter_threads: {e}")))?
            .with_intra_op_spinning(false)
            .map_err(|e| CombatError::ModelLoadFailed(format!("spin control: {e}")))?
            .commit_from_file(path)
            .map_err(|e| CombatError::ModelLoadFailed(format!("加载 V7 ONNX 失败: {e}")))?;

        // 构造期校验全部 12 输入与 4 输出名称，避免在战斗中途才暴露模型导出不匹配
        let input_names: Vec<&str> = session.inputs().iter().map(|i| i.name()).collect();
        for req in V7_REQUIRED_INPUTS {
            if !input_names.contains(&req) {
                return Err(CombatError::ModelLoadFailed(format!(
                    "V7 ONNX 缺少必需输入 '{req}'（现有输入: {input_names:?}）"
                )));
            }
        }
        let output_names: Vec<&str> = session.outputs().iter().map(|o| o.name()).collect();
        for req in V7_REQUIRED_OUTPUTS {
            if !output_names.contains(&req) {
                return Err(CombatError::ModelLoadFailed(format!(
                    "V7 ONNX 缺少必需输出 '{req}'（现有输出: {output_names:?}）"
                )));
            }
        }

        let stem = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("v7.onnx");

        Ok(Self {
            session,
            h_mem: vec![0.0f32; V7_MEM_LEN],
            backend_name: format!("ort-v7:{stem}"),
        })
    }

    /// 只读访问当前递归记忆缓冲（长度恒为 6144）。
    pub fn h_mem(&self) -> &[f32] {
        &self.h_mem
    }
}

impl CombatBackend for OrtV7Backend {
    fn name(&self) -> &str {
        &self.backend_name
    }

    fn model_ready(&self) -> bool {
        true
    }

    fn reset_memory(&mut self) {
        self.h_mem.fill(0.0);
    }

    fn infer(&mut self, obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
        let t0 = Instant::now();
        obs.grid.validate()?;
        obs.dock.validate()?;

        // 尚未挂载视觉到 V7 编码器时，安全待命且绝不 panic 或污染 h_mem
        let Some(batch) = obs.v7_batch else {
            return Ok(RawCombatOutput {
                intent: CombatIntent::Wait,
                confidence: 0.0,
                target_tile: None,
                latency_ms: 0.0,
                note: Some("waiting_v7_obs".to_string()),
            });
        };

        batch.validate_for_stage(obs.grid.rows, obs.grid.cols)?;
        if self.h_mem.len() != V7_MEM_LEN || self.h_mem.iter().any(|v| !v.is_finite()) {
            return Err(CombatError::InferenceFailed(
                "内部 h_mem 长度或数值异常".into(),
            ));
        }

        let h = batch.rows as usize;
        let w = batch.cols as usize;
        let hw = h * w;

        // 零拷贝视图构造全部 12 个输入张量，消除 4 FPS 热循环中每帧 ~143 KB+ 的 Vec 克隆分配
        let t_grid =
            TensorRef::from_array_view(([1usize, V7_GRID_CHANNELS, h, w], batch.grid.as_slice()))
                .map_err(|e| CombatError::InferenceFailed(format!("构造 grid 张量视图失败: {e}")))?;
        let t_squad = TensorRef::from_array_view((
            [1usize, V7_SQUAD_SLOTS, V7_SQUAD_FEAT],
            batch.squad.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 squad 张量视图失败: {e}")))?;
        let t_glob =
            TensorRef::from_array_view(([1usize, V7_GLOB_FEAT], batch.glob.as_slice()))
                .map_err(|e| CombatError::InferenceFailed(format!("构造 glob 张量视图失败: {e}")))?;
        let t_entities = TensorRef::from_array_view((
            [1usize, V7_ENTITIES_MAX, V7_ENTITY_FEAT],
            batch.entities.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 entities 张量视图失败: {e}")))?;
        let t_entity_tiles = TensorRef::from_array_view((
            [1usize, V7_ENTITIES_MAX],
            batch.entity_tiles.as_slice(),
        ))
        .map_err(|e| {
            CombatError::InferenceFailed(format!("构造 entity_tiles 张量视图失败: {e}"))
        })?;
        let t_events = TensorRef::from_array_view((
            [1usize, V7_EVENTS_MAX, V7_EVENT_FEAT],
            batch.events.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 events 张量视图失败: {e}")))?;
        let t_event_tiles = TensorRef::from_array_view((
            [1usize, V7_EVENTS_MAX],
            batch.event_tiles.as_slice(),
        ))
        .map_err(|e| {
            CombatError::InferenceFailed(format!("构造 event_tiles 张量视图失败: {e}"))
        })?;
        let t_mask_type =
            TensorRef::from_array_view(([1usize, V7_MASK_TYPES], batch.mask_type.as_slice()))
                .map_err(|e| {
                    CombatError::InferenceFailed(format!("构造 mask_type 张量视图失败: {e}"))
                })?;
        let t_mask_slot = TensorRef::from_array_view((
            [1usize, V7_MASK_TYPES, V7_SQUAD_SLOTS],
            batch.mask_slot.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 mask_slot 张量视图失败: {e}")))?;
        let t_mask_tile = TensorRef::from_array_view((
            [1usize, V7_SQUAD_SLOTS, hw],
            batch.mask_tile.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 mask_tile 张量视图失败: {e}")))?;
        let t_dir_bias = TensorRef::from_array_view((
            [1usize, V7_SQUAD_SLOTS, hw, V7_DIRS, V7_DIR_BIAS_FEAT],
            batch.dir_bias_f32.as_slice(),
        ))
        .map_err(|e| {
            CombatError::InferenceFailed(format!("构造 dir_bias_f32 张量视图失败: {e}"))
        })?;
        let t_h_in = TensorRef::from_array_view((
            [V7_MEM_BATCH, V7_MEM_SLOTS, V7_MEM_DIM],
            self.h_mem.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 h_in 张量视图失败: {e}")))?;

        let outputs = self
            .session
            .run(ort::inputs![
                "grid" => t_grid,
                "squad" => t_squad,
                "glob" => t_glob,
                "entities" => t_entities,
                "entity_tiles" => t_entity_tiles,
                "events" => t_events,
                "event_tiles" => t_event_tiles,
                "mask_type" => t_mask_type,
                "mask_slot" => t_mask_slot,
                "mask_tile" => t_mask_tile,
                "dir_bias_f32" => t_dir_bias,
                "h_in" => t_h_in,
            ])
            .map_err(|e| CombatError::InferenceFailed(format!("V7 Session::run 失败: {e}")))?;

        // 严禁使用 outputs["..."] 索引，统一通过 .get(...).ok_or_else(...) 防止任何 panic
        let (act5_shape, act5_slice) = outputs
            .get("act5_logits")
            .ok_or_else(|| CombatError::InferenceFailed("V7 输出缺少 act5_logits".into()))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 act5_logits 失败: {e}")))?;
        let (slot_shape, slot_slice) = outputs
            .get("slot_logits")
            .ok_or_else(|| CombatError::InferenceFailed("V7 输出缺少 slot_logits".into()))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 slot_logits 失败: {e}")))?;
        let (td_shape, td_slice) = outputs
            .get("td_logits")
            .ok_or_else(|| CombatError::InferenceFailed("V7 输出缺少 td_logits".into()))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 td_logits 失败: {e}")))?;
        let (mem_shape, mem_slice) = outputs
            .get("h_out")
            .ok_or_else(|| CombatError::InferenceFailed("V7 输出缺少 h_out".into()))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 h_out 失败: {e}")))?;

        let expected_td_dim = (hw * V7_DIRS) as i64;
        if act5_shape.len() != 2 || act5_shape[0] != 1 || act5_shape[1] != V7_ACT5_CLASSES as i64 {
            return Err(CombatError::InferenceFailed(format!(
                "act5_logits 形状应为 [1, {V7_ACT5_CLASSES}]，实际: {act5_shape}"
            )));
        }
        if slot_shape.len() != 2 || slot_shape[0] != 1 || slot_shape[1] != V7_SQUAD_SLOTS as i64 {
            return Err(CombatError::InferenceFailed(format!(
                "slot_logits 形状应为 [1, {V7_SQUAD_SLOTS}]，实际: {slot_shape}"
            )));
        }
        if td_shape.len() != 2 || td_shape[0] != 1 || td_shape[1] != expected_td_dim {
            return Err(CombatError::InferenceFailed(format!(
                "td_logits 形状应为 [1, {expected_td_dim}]，实际: {td_shape}"
            )));
        }
        if mem_shape.len() != 3
            || mem_shape[0] != V7_MEM_BATCH as i64
            || mem_shape[1] != V7_MEM_SLOTS as i64
            || mem_shape[2] != V7_MEM_DIM as i64
        {
            return Err(CombatError::InferenceFailed(format!(
                "h_out 形状应为 [1, 16, 384]，实际: {mem_shape}"
            )));
        }

        let latency_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let decode_grid = GridSpec::with_dimensions(batch.rows, batch.cols);
        let out = decode_v7_outputs(
            act5_slice,
            slot_slice,
            td_slice,
            mem_slice,
            &decode_grid,
            &obs.dock,
            latency_ms,
        )?;
        // 纵深防御：部署目标格必须严格落在当前关卡真实尺寸内，严禁落到 V7 padding 区域
        if let CombatIntent::Deploy { row, col, .. } = out.intent {
            if row >= obs.grid.rows || col >= obs.grid.cols {
                return Err(CombatError::InferenceFailed(format!(
                    "V7 解码部署格 ({row}, {col}) 落入关卡({}x{})外围 padding 区",
                    obs.grid.rows, obs.grid.cols
                )));
            }
        }

        // 仅在全部输出通过形状与有限性校验后才写回递归记忆，保证失败帧不污染状态
        self.h_mem.copy_from_slice(mem_slice);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paint_rect(
        buf: &mut [u8],
        w: u32,
        h: u32,
        stride: usize,
        rect: NormRect,
        rgba: [u8; 4],
    ) {
        let x0 = ((rect.x0 * w as f32).floor() as usize).min(w as usize);
        let y0 = ((rect.y0 * h as f32).floor() as usize).min(h as usize);
        let x1 = ((rect.x1 * w as f32).ceil() as usize).min(w as usize);
        let y1 = ((rect.y1 * h as f32).ceil() as usize).min(h as usize);
        for y in y0..y1 {
            let row = y * stride;
            for x in x0..x1 {
                let off = row + x * 4;
                buf[off..off + 4].copy_from_slice(&rgba);
            }
        }
    }

    #[test]
    fn demo_backend_waits_on_black_frame_and_cycles_intents_on_lit_frame() {
        let w = 640u32;
        let h = 360u32;
        let layout = ScreenLayout::new(w, h).unwrap();
        let grid = GridSpec::default_10x14();
        let dock = DockSpec::default();
        let mut backend = DemoHeuristicBackend::new();

        // 1) 全黑帧应安全返回 Wait
        let black = vec![0u8; (w * h * 4) as usize];
        let obs_black = CombatFrameObs {
            rgba: &black,
            width: w,
            height: h,
            stride_bytes: 0,
            timestamp_ms: 100,
            external_danger: false,
            layout,
            grid,
            dock,
            v7_batch: None,
        };
        let out0 = backend.infer(&obs_black).unwrap();
        assert_eq!(out0.intent, CombatIntent::Wait);

        // 2) 带行 padding（模拟 Android ImageReader rowStride）的高亮画面：
        //    点亮槽位 2 与地块 (4, 6)，验证确定性周期 Deploy -> Wait -> SkillOn -> Wait -> Retreat -> Wait
        let stride = (w as usize) * 4 + 64;
        let mut padded = vec![24u8; stride * (h as usize)];
        let slot2 = dock_slot_box(&layout, &dock, 2).unwrap();
        let tile46 = tile_box(&layout, &grid, 4, 6).unwrap();
        paint_rect(&mut padded, w, h, stride, slot2, [240, 210, 80, 255]);
        paint_rect(&mut padded, w, h, stride, tile46, [80, 230, 240, 255]);

        let make_obs = |ts: u64| CombatFrameObs {
            rgba: &padded,
            width: w,
            height: h,
            stride_bytes: stride as u32,
            timestamp_ms: ts,
            external_danger: false,
            layout,
            grid,
            dock,
            v7_batch: None,
        };

        let d1 = backend.infer(&make_obs(200)).unwrap();
        match d1.intent {
            CombatIntent::Deploy { slot, row, col, .. } => {
                assert_eq!(slot, 2);
                assert_eq!((row, col), (4, 6));
            }
            other => panic!("expected Deploy on step 1, got {other:?}"),
        }
        let d2 = backend.infer(&make_obs(300)).unwrap();
        assert_eq!(d2.intent, CombatIntent::Wait);

        let d3 = backend.infer(&make_obs(400)).unwrap();
        assert_eq!(d3.intent, CombatIntent::SkillOn { slot: 2 });
        assert_eq!(d3.target_tile, Some((4, 6)));

        let d4 = backend.infer(&make_obs(500)).unwrap();
        assert_eq!(d4.intent, CombatIntent::Wait);

        let d5 = backend.infer(&make_obs(600)).unwrap();
        assert_eq!(d5.intent, CombatIntent::Retreat { slot: 2 });
        assert_eq!(d5.target_tile, Some((4, 6)));

        let d6 = backend.infer(&make_obs(700)).unwrap();
        assert_eq!(d6.intent, CombatIntent::Wait);

        // reset_memory 应回到初始部署相位
        backend.reset_memory();
        let d7 = backend.infer(&make_obs(800)).unwrap();
        assert!(matches!(d7.intent, CombatIntent::Deploy { slot: 2, .. }));
    }

    #[test]
    fn frame_obs_accepts_last_row_without_trailing_padding_and_rejects_short_buf() {
        let w = 100u32;
        let h = 10u32;
        let stride = 512usize;
        let layout = ScreenLayout::new(w, h).unwrap();
        let grid = GridSpec::default_10x14();
        let dock = DockSpec::default();

        // Android ImageReader 常见长度: (h - 1) * stride + w * 4
        let android_len = (h as usize - 1) * stride + (w as usize) * 4;
        let ok_buf = vec![0u8; android_len];
        let obs_ok = CombatFrameObs {
            rgba: &ok_buf,
            width: w,
            height: h,
            stride_bytes: stride as u32,
            timestamp_ms: 0,
            external_danger: false,
            layout,
            grid,
            dock,
            v7_batch: None,
        };
        assert_eq!(obs_ok.validate_and_stride().unwrap(), stride);

        let short_buf = vec![0u8; android_len - 1];
        let obs_short = CombatFrameObs {
            rgba: &short_buf,
            width: w,
            height: h,
            stride_bytes: stride as u32,
            timestamp_ms: 0,
            external_danger: false,
            layout,
            grid,
            dock,
            v7_batch: None,
        };
        assert!(matches!(
            obs_short.validate_and_stride(),
            Err(CombatError::InvalidFrame(_))
        ));
    }

    #[test]
    fn v7_tensor_batch_validates_all_11_observation_tensors_and_finiteness() {
        let mut batch = V7TensorBatch::zeros(10, 14).unwrap();
        assert!(batch.validate(10, 14).is_ok());
        assert!(batch.validate(12, 16).is_err());

        batch.dir_bias_f32[17] = f32::NAN;
        assert!(matches!(
            batch.validate(10, 14),
            Err(CombatError::InferenceFailed(_))
        ));

        let mut bad_len = V7TensorBatch::zeros(10, 14).unwrap();
        bad_len.event_tiles.pop();
        assert!(matches!(
            bad_len.validate(10, 14),
            Err(CombatError::InferenceFailed(_))
        ));
    }

    #[test]
    fn decode_v7_outputs_decodes_joint_td_logits_and_clears_target_tile_for_non_deploy() {
        let grid = GridSpec::with_dimensions(10, 14);
        let dock = DockSpec::default();
        let h_out = vec![0.25f32; V7_MEM_LEN];
        let mut slot_logits = vec![0.0f32; V7_SQUAD_SLOTS];
        slot_logits[3] = 5.0;

        // 1) 验证联合 td_logits [1, 10*14*4=560] 在四个方向上的解码 (0=Up, 1=Right, 2=Down, 3=Left)
        let deploy_act = [-2.0f32, 4.5, -1.0, -1.0, -1.0];
        let cases = [
            (0usize, CombatDirection::Up),
            (1usize, CombatDirection::Right),
            (2usize, CombatDirection::Down),
            (3usize, CombatDirection::Left),
        ];
        for (dir_idx, expected_dir) in cases {
            let mut td_logits = vec![0.0f32; 10 * 14 * 4];
            let tile_idx = 2 * 14 + 5; // row=2, col=5
            td_logits[tile_idx * 4 + dir_idx] = 8.0;

            let decoded =
                decode_v7_outputs(&deploy_act, &slot_logits, &td_logits, &h_out, &grid, &dock, 9.5)
                    .unwrap();
            assert_eq!(
                decoded.intent,
                CombatIntent::Deploy {
                    slot: 3,
                    row: 2,
                    col: 5,
                    dir: expected_dir,
                }
            );
            assert_eq!(decoded.target_tile, Some((2, 5)));
            assert!(decoded.confidence > 0.95 && decoded.confidence <= 1.0);
        }

        // 2) SkillOn / SkillOff / Retreat 的 target_tile 必须恒为 None（绝不被未训练 td_logits 误导）
        let mut td_peak = vec![0.0f32; 10 * 14 * 4];
        td_peak[(7 * 14 + 9) * 4 + 1] = 12.0;
        for (act_idx, expected_intent) in [
            (2usize, CombatIntent::SkillOn { slot: 3 }),
            (3usize, CombatIntent::SkillOff { slot: 3 }),
            (4usize, CombatIntent::Retreat { slot: 3 }),
        ] {
            let mut act = [-2.0f32; 5];
            act[act_idx] = 5.0;
            let decoded =
                decode_v7_outputs(&act, &slot_logits, &td_peak, &h_out, &grid, &dock, 8.0).unwrap();
            assert_eq!(decoded.intent, expected_intent);
            assert_eq!(
                decoded.target_tile, None,
                "non-Deploy V7 intent must never populate target_tile from td_logits"
            );
        }

        // 3) 拒绝 cols == 0 / rows == 0（杜绝除零 panic）
        let mut bad_grid = grid;
        bad_grid.cols = 0;
        assert!(matches!(
            decode_v7_outputs(&deploy_act, &slot_logits, &td_peak, &h_out, &bad_grid, &dock, 5.0),
            Err(CombatError::InvalidConfig(_))
        ));

        // 4) 拒绝非有限 latency_ms、错误 td_logits 长度（例如 140 而非 560）以及含 NaN 的 h_out
        assert!(matches!(
            decode_v7_outputs(&deploy_act, &slot_logits, &td_peak, &h_out, &grid, &dock, f32::NAN),
            Err(CombatError::InferenceFailed(_))
        ));
        assert!(matches!(
            decode_v7_outputs(
                &deploy_act,
                &slot_logits,
                &vec![0.0f32; 140],
                &h_out,
                &grid,
                &dock,
                5.0
            ),
            Err(CombatError::InferenceFailed(_))
        ));
        let mut bad_mem = h_out;
        bad_mem[123] = f32::NAN;
        assert!(matches!(
            decode_v7_outputs(&deploy_act, &slot_logits, &td_peak, &bad_mem, &grid, &dock, 5.0),
            Err(CombatError::InferenceFailed(_))
        ));
    }
}
