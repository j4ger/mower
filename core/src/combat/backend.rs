//! 实时作战策略后端抽象、零模型演示后端与 ONNX V7 / V11-85M 推理后端。
//!
//! 为什么把 `DemoHeuristicBackend` 与 `OrtCombatBackend` 统一在 `CombatBackend` trait 下：
//! - 遵守帧铁律：所有后端直接读取 `ImageReader` 原始 RGBA 切片并原生支持 `stride_bytes` 行对齐，
//!   Kotlin 侧无需为了去 padding 额外拷贝或构造 Java `Bitmap`；
//! - `DemoHeuristicBackend` 零模型、零堆分配采样，使真机在未下发模型权重前即可端到端跑通
//!   `Capture -> Rust -> GhostOverlay -> Accessibility` 全链路；
//! - `OrtCombatBackend`（兼容别名 `OrtV7Backend`）构造期自动识别 V7（12 输入 + 4 输出 + `[1, 16, 384]`）
//!   与 V11-85M（14 输入含 5D `u8` `dir_bias` 与 4 通道 `pair_bias` + 4 必需输出 + 可选成对 `v_obs_mean`/`v_obs_std`
//!   + 动态 `[1, 16, d_model]` 递归记忆），复用 `perception::ui_encoder::shared_ort_env` 进程级单例并在构造期
//!   严格校验 I/O 形状/类型契约、推理期严禁索引 panic。

use std::path::Path;
use std::time::Instant;

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::{Outlet, TensorElementType, TensorRef, ValueType};

use crate::combat::geometry::{dock_slot_box, tile_box, DockSpec, GridSpec, ScreenLayout};
use crate::combat::types::{CombatDirection, CombatError, CombatIntent, NormRect};
use crate::perception::ui_encoder::shared_ort_env;

/// 作战策略 ONNX 模型代际版本（构造期由输入端口名与 `grid` 通道数自动识别，无需修改 FFI 签名）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombatModelVersion {
    /// V7 12 输入（`dir_bias_f32`）+ 4 输出 + 固定 `[1, 16, 384]` 递归记忆。
    V7,
    /// V11-85M 14 输入（5D `u8` `dir_bias` + `squad_tiles` + `pair_bias`）+ 可选 `v_obs` + 1 Hz GRU 步进。
    V11,
    /// V12-88M 15 输入（38 通道 `grid` + 12 槽位 + 60 维干员原语 + `range_grid` + 36 维 `glob` + 16 实体）+ 可选 `v_obs` + 1 Hz GRU 步进。
    V12,
    /// V13 15 输入（48 通道 `grid` 含 6 通道路线情报与 4 通道 Try-1 空间失败快照 + DeltaNet `[1, 16, mem_dim]`）+ 可选 `v_obs` + 1 Hz 步进。
    V13,
}

impl CombatModelVersion {
    /// 返回当前模型版本支持的最大编队槽位数（V7/V11 为 8，V12/V13 为 12）。
    #[inline]
    pub const fn max_squad_slots(self) -> usize {
        match self {
            CombatModelVersion::V7 | CombatModelVersion::V11 => V7_SQUAD_SLOTS,
            CombatModelVersion::V12 | CombatModelVersion::V13 => V12_SQUAD_SLOTS,
        }
    }
}

/// 全子系统统一支持的最大逻辑编队槽位上限（V12 为 12，V7/V11 仅使用前 8 槽）。
pub const MAX_SQUAD_SLOTS: usize = 12;

/// `CombatONNXWrapper` V7 固定特征维度常量（与训练/导出端严格逐维对齐）。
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

/// `CombatONNXWrapper` V7 必选的 12 个输入名与 4 个输出名。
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

/// V11-85M 固定特征维度与 1 Hz GRU 步进节拍常量（严格对齐 `obs_encoder_v11.mjs` 与 `export_v11_int8.py`）。
pub const V11_GRID_CHANNELS: usize = 38;
pub const V11_OP_STATIC_DIM: usize = 45;
pub const V11_SQUAD_DYN_DIM: usize = 14;
pub const V11_SQUAD_FEAT: usize = 59;
pub const V11_GLOB_FEAT: usize = 27;
pub const V11_ENTITY_FEAT: usize = 18;
pub const V11_DIR_BIAS_FEAT: usize = 12;
pub const V11_PAIR_BIAS_CH: usize = 4;
pub const V11_MEM_SLOTS: usize = 16;
pub const V11_MEM_DIM_FULL: usize = 448;
pub const V11_MEM_DIM_MINI: usize = 224;
/// V11 策略网络在训练期按 1 Hz 步进更新 GRU 记忆；运行时用此间隔做门控，同时保持 4 FPS 视觉追踪与安全熔断。
pub const V11_POLICY_STEP_MS: u64 = 1000;

/// V11-85M 必选的 14 个输入名、4 个必选输出名与 2 个成对可选价值观测输出名。
pub const V11_REQUIRED_INPUTS: [&str; 14] = [
    "grid",
    "squad",
    "glob",
    "entities",
    "entity_tiles",
    "events",
    "event_tiles",
    "squad_tiles",
    "mask_type",
    "mask_slot",
    "mask_tile",
    "dir_bias",
    "h_in",
    "pair_bias",
];
pub const V11_REQUIRED_OUTPUTS: [&str; 4] = ["act5_logits", "slot_logits", "td_logits", "h_out"];
pub const V11_OPTIONAL_VOBS_OUTPUTS: [&str; 2] = ["v_obs_mean", "v_obs_std"];

/// V12-88M 固定特征维度与 1 Hz GRU 步进节拍常量（12 槽位 + 60D 原语 + `range_grid [2,9,11]` + 36D `glob` + 16 实体）。
pub const V12_SQUAD_SLOTS: usize = 12;
pub const V12_OP_STATIC_DIM: usize = 60;
pub const V12_SQUAD_DYN_DIM: usize = 14;
pub const V12_SQUAD_DIM: usize = V12_OP_STATIC_DIM + V12_SQUAD_DYN_DIM;
pub const V12_GLOB_DIM: usize = 36;
pub const V12_ENTITIES: usize = 16;
pub const V12_RANGE_CH: usize = 2;
pub const V12_RANGE_H: usize = 9;
pub const V12_RANGE_W: usize = 11;
pub const V12_RANGE_SIZE: usize = V12_RANGE_CH * V12_RANGE_H * V12_RANGE_W;
pub const V12_POLICY_STEP_MS: u64 = 1000;

/// V12-88M 必选的 15 个输入名与 4 个必选输出名（可选价值观测复用 `V11_OPTIONAL_VOBS_OUTPUTS`）。
pub const V12_REQUIRED_INPUTS: [&str; 15] = [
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
];
pub const V12_REQUIRED_OUTPUTS: [&str; 4] = ["act5_logits", "slot_logits", "td_logits", "h_out"];

/// V13 专属常量：与 V12 复用完全相同的 15 个输入端口，唯一结构差异为 `grid` 扩展至 48 通道（38 + 6 路线情报 + 4 Try-1 失败快照）。
pub const V13_GRID_CHANNELS: usize = 48;
pub const V13_POLICY_STEP_MS: u64 = 1000;

/// V13 与 V12 共用同一观测张量容器结构（仅 `grid` 通道数为 48 vs 38），消除热循环重复定义与堆分配。
pub type V13TensorBatch = V12TensorBatch;

/// 将 V11 `dir_bias` 浮点值按固定 `scale = 64` 量化为 `u8`（与导出端 `dequant = x / 64.0` 逐位对齐）。
#[inline]
pub fn quant_dir_bias_u8(v: f32) -> u8 {
    if !v.is_finite() || v <= 0.0 {
        0
    } else {
        ((v * 64.0 + 0.5).floor() as i32).clamp(0, 255) as u8
    }
}

/// 单帧输入观测包（零拷贝借用底层 RGBA 缓冲与可选结构化 V7 / V11 张量批）。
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
    /// 可选结构化 V7 观测张量批；未挂载视觉编码器时为 `None`，V7 后端安全返回 `Wait`。
    pub v7_batch: Option<&'a V7TensorBatch>,
    /// 可选结构化 V11 观测张量批；V11 模型未就绪或非策略步时为 `None`，V11 后端安全返回 `Wait`。
    pub v11_batch: Option<&'a V11TensorBatch>,
    /// 可选结构化 V12 观测张量批；V12 模型未就绪或非策略步时为 `None`，V12 后端安全返回 `Wait`。
    pub v12_batch: Option<&'a V12TensorBatch>,
    /// 可选结构化 V13 观测张量批（48 通道 `grid`）；V13 模型未就绪或非策略步时为 `None`，V13 后端安全返回 `Wait`。
    pub v13_batch: Option<&'a V13TensorBatch>,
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
    /// 可选目标棋盘格（仅 `Deploy` 或显式视觉追踪后端填充；V7/V11 的非部署意图恒为 `None`，避免未训练 `td_logits` 误导）。
    pub target_tile: Option<(u8, u8)>,
    pub latency_ms: f32,
    /// 可选诊断备注（如未挂载观测编码器时的 `"waiting_v7_obs"` / `"waiting_v11_obs"`）。
    pub note: Option<String>,
    /// 可选 V11 价值观测诊断 `(v_obs_mean, v_obs_std)`；V7 与未导出价值头的模型恒为 `None`。
    pub v_obs: Option<(f32, f32)>,
    /// `act5_logits` 香农熵（nats，由已有 logits 直接算出，零额外 ONNX 调用；启发式/Mock 后端为 `0.0`）。
    pub h_act5: f32,
    /// `slot_logits` 香农熵（nats，零额外 ONNX 调用；启发式/Mock 后端为 `0.0`）。
    pub h_slot: f32,
    /// `td_logits` 香农熵（nats，零额外 ONNX 调用；启发式/Mock 后端为 `0.0`）。
    pub h_td: f32,
}

/// 作战推理后端统一抽象。
pub trait CombatBackend: Send {
    fn name(&self) -> &str;
    fn model_ready(&self) -> bool;
    fn infer(&mut self, obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError>;
    fn reset_memory(&mut self);

    /// 返回策略模型观测协议版本（默认 V7，确保历史 Mock 与演示后端零改动兼容）。
    fn model_version(&self) -> CombatModelVersion {
        CombatModelVersion::V7
    }

    /// 返回当前策略模型支持的最大逻辑编队槽位数（V7/V11 为 8，V12 为 12）。
    fn max_squad_slots(&self) -> usize {
        self.model_version().max_squad_slots()
    }

    /// 返回策略推理门控步长（毫秒）；`0` 表示逐帧推理，V11/V12 返回 `1000` 以匹配 1 Hz GRU 训练节拍。
    fn policy_step_interval_ms(&self) -> u64 {
        0
    }

    /// 冻结递归记忆的前瞻推理（用于半步危机探测）：
    /// 读取当前 `h_mem` 运行前向推理，候选 `h_out` 仅暂存而不覆写 `h_mem`，
    /// 由调用方随后经 `commit_peek()` 提交或 `discard_peek()` 零漂移丢弃。
    fn step_peek(&mut self, obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
        self.infer(obs)
    }

    /// 提交最近一次 `step_peek` 缓存的候选递归记忆 `h_out` 为新的 `h_mem`。
    fn commit_peek(&mut self) {}

    /// 丢弃最近一次 `step_peek` 缓存的候选递归记忆，保持原 `h_mem` 逐位不变。
    fn discard_peek(&mut self) {}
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
                v_obs: None,
                h_act5: 0.0,
                h_slot: 0.0,
                h_td: 0.0,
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
            v_obs: None,
            h_act5: 0.0,
            h_slot: 0.0,
            h_td: 0.0,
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

/// V11-85M 结构化观测输入批（对应 14 输入中的 13 个单帧观测张量，第 14 个 `h_in` 由 `OrtCombatBackend` 持久化维护）。
///
/// 为什么 `dir_bias_u8` 采用 5D `[1, 8, H*W, 4, 12]` `u8` 而非 `f32`：
/// V11 导出图在内部以 `Cast(u8->f32) * (1/64)` 反量化，既将每帧传输带宽压缩 4×（53.76 KB），
/// 也让 `OrtCombatBackend::new` 能在构造期硬拒绝误导出的 4D 或浮点张量。
#[derive(Clone, Debug)]
pub struct V11TensorBatch {
    pub rows: u8,
    pub cols: u8,
    /// `grid`: `[1, 38, H, W]` (`f32`)
    pub grid: Vec<f32>,
    /// `squad`: `[1, 8, 59]` (`f32`)
    pub squad: Vec<f32>,
    /// `glob`: `[1, 27]` (`f32`)
    pub glob: Vec<f32>,
    /// `entities`: `[1, 8, 18]` (`f32`)
    pub entities: Vec<f32>,
    /// `entity_tiles`: `[1, 8]` (`i16`)
    pub entity_tiles: Vec<i16>,
    /// `events`: `[1, 64, 15]` (`f32`)
    pub events: Vec<f32>,
    /// `event_tiles`: `[1, 64]` (`i16`)
    pub event_tiles: Vec<i16>,
    /// `squad_tiles`: `[1, 8]` (`i16`) — 已部署干员格点 `r * W + c`，未部署填 `0`
    pub squad_tiles: Vec<i16>,
    /// `mask_type`: `[1, 4]` (`f32`)
    pub mask_type: Vec<f32>,
    /// `mask_slot`: `[1, 4, 8]` (`f32`)
    pub mask_slot: Vec<f32>,
    /// `mask_tile`: `[1, 8, H * W]` (`f32`)
    pub mask_tile: Vec<f32>,
    /// `dir_bias`: `[1, 8, H * W, 4, 12]` (`u8`, scale=64)
    pub dir_bias_u8: Vec<u8>,
    /// `pair_bias`: `[1, H * W, H * W, 4]` (`f32`)
    pub pair_bias: Vec<f32>,
}

impl V11TensorBatch {
    /// 构建指定 `(rows, cols)` 的全零合法 V11 观测批（通常为 `10×14` 静态画布）。
    pub fn zeros(rows: u8, cols: u8) -> Result<Self, CombatError> {
        if rows == 0 || cols == 0 {
            return Err(CombatError::InvalidConfig(format!(
                "V11TensorBatch 行列数必须 >= 1，实际: {rows}x{cols}"
            )));
        }
        let hw = (rows as usize) * (cols as usize);
        Ok(Self {
            rows,
            cols,
            grid: vec![0.0; V11_GRID_CHANNELS * hw],
            squad: vec![0.0; V7_SQUAD_SLOTS * V11_SQUAD_FEAT],
            glob: vec![0.0; V11_GLOB_FEAT],
            entities: vec![0.0; V7_ENTITIES_MAX * V11_ENTITY_FEAT],
            entity_tiles: vec![0; V7_ENTITIES_MAX],
            events: vec![0.0; V7_EVENTS_MAX * V7_EVENT_FEAT],
            event_tiles: vec![0; V7_EVENTS_MAX],
            squad_tiles: vec![0; V7_SQUAD_SLOTS],
            mask_type: vec![0.0; V7_MASK_TYPES],
            mask_slot: vec![0.0; V7_MASK_TYPES * V7_SQUAD_SLOTS],
            mask_tile: vec![0.0; V7_SQUAD_SLOTS * hw],
            dir_bias_u8: vec![0u8; V7_SQUAD_SLOTS * hw * V7_DIRS * V11_DIR_BIAS_FEAT],
            pair_bias: vec![0.0; hw * hw * V11_PAIR_BIAS_CH],
        })
    }

    /// 严格校验全部 13 个单帧观测张量的元素数量、索引合法性与浮点有限性。
    pub fn validate(&self, expected_rows: u8, expected_cols: u8) -> Result<(), CombatError> {
        if self.rows == 0 || self.cols == 0 {
            return Err(CombatError::InferenceFailed(format!(
                "V11TensorBatch 维度非法: {}x{}",
                self.rows, self.cols
            )));
        }
        if self.rows != expected_rows || self.cols != expected_cols {
            return Err(CombatError::InferenceFailed(format!(
                "V11TensorBatch 网格尺寸({}x{}) 与配置({}x{}) 不一致",
                self.rows, self.cols, expected_rows, expected_cols
            )));
        }
        let hw = (self.rows as usize) * (self.cols as usize);

        let check_f32 = |name: &str, v: &[f32], expected: usize| -> Result<(), CombatError> {
            if v.len() != expected {
                return Err(CombatError::InferenceFailed(format!(
                    "V11 输入 {name} 长度异常: expected={expected}, got={}",
                    v.len()
                )));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(CombatError::InferenceFailed(format!(
                    "V11 输入 {name} 包含 NaN/Inf"
                )));
            }
            Ok(())
        };
        let check_i16 = |name: &str, v: &[i16], expected: usize| -> Result<(), CombatError> {
            if v.len() != expected {
                return Err(CombatError::InferenceFailed(format!(
                    "V11 输入 {name} 长度异常: expected={expected}, got={}",
                    v.len()
                )));
            }
            if v.iter().any(|&t| t < 0 || (t as usize) >= hw) {
                return Err(CombatError::InferenceFailed(format!(
                    "V11 输入 {name} 包含越界格点索引（有效范围 0..{hw}）"
                )));
            }
            Ok(())
        };

        check_f32("grid", &self.grid, V11_GRID_CHANNELS * hw)?;
        check_f32("squad", &self.squad, V7_SQUAD_SLOTS * V11_SQUAD_FEAT)?;
        check_f32("glob", &self.glob, V11_GLOB_FEAT)?;
        check_f32("entities", &self.entities, V7_ENTITIES_MAX * V11_ENTITY_FEAT)?;
        check_i16("entity_tiles", &self.entity_tiles, V7_ENTITIES_MAX)?;
        check_f32("events", &self.events, V7_EVENTS_MAX * V7_EVENT_FEAT)?;
        check_i16("event_tiles", &self.event_tiles, V7_EVENTS_MAX)?;
        check_i16("squad_tiles", &self.squad_tiles, V7_SQUAD_SLOTS)?;
        check_f32("mask_type", &self.mask_type, V7_MASK_TYPES)?;
        check_f32("mask_slot", &self.mask_slot, V7_MASK_TYPES * V7_SQUAD_SLOTS)?;
        check_f32("mask_tile", &self.mask_tile, V7_SQUAD_SLOTS * hw)?;

        let expected_dir_bias = V7_SQUAD_SLOTS * hw * V7_DIRS * V11_DIR_BIAS_FEAT;
        if self.dir_bias_u8.len() != expected_dir_bias {
            return Err(CombatError::InferenceFailed(format!(
                "V11 输入 dir_bias 长度异常: expected={expected_dir_bias}, got={}",
                self.dir_bias_u8.len()
            )));
        }
        check_f32("pair_bias", &self.pair_bias, hw * hw * V11_PAIR_BIAS_CH)?;

        Ok(())
    }

    /// 校验已按静态画布（`10×14`）填充的 V11 观测批是否合法覆盖当前逻辑关卡尺寸 `(stage_rows, stage_cols)`。
    pub fn validate_for_stage(&self, stage_rows: u8, stage_cols: u8) -> Result<(), CombatError> {
        if stage_rows == 0 || stage_cols == 0 {
            return Err(CombatError::InferenceFailed(format!(
                "逻辑关卡网格维度非法: {stage_rows}x{stage_cols}"
            )));
        }
        if self.rows < stage_rows || self.cols < stage_cols {
            return Err(CombatError::InferenceFailed(format!(
                "V11TensorBatch 画布({}x{}) 小于当前关卡({stage_rows}x{stage_cols})",
                self.rows, self.cols
            )));
        }
        self.validate(self.rows, self.cols)
    }
}

/// V12-88M 结构化观测输入批（对应 15 输入中的 14 个单帧观测张量，第 15 个 `h_in` 由 `OrtCombatBackend` 持久化维护）。
#[derive(Clone, Debug)]
pub struct V12TensorBatch {
    pub rows: u8,
    pub cols: u8,
    /// `grid`: `[1, 38, H, W]` (`f32`)
    pub grid: Vec<f32>,
    /// `squad`: `[1, 12, 74]` (`f32`)
    pub squad: Vec<f32>,
    /// `glob`: `[1, 36]` (`f32`)
    pub glob: Vec<f32>,
    /// `entities`: `[1, 16, 18]` (`f32`)
    pub entities: Vec<f32>,
    /// `entity_tiles`: `[1, 16]` (`i16`)
    pub entity_tiles: Vec<i16>,
    /// `events`: `[1, 64, 15]` (`f32`)
    pub events: Vec<f32>,
    /// `event_tiles`: `[1, 64]` (`i16`)
    pub event_tiles: Vec<i16>,
    /// `squad_tiles`: `[1, 12]` (`i16`)
    pub squad_tiles: Vec<i16>,
    /// `range_grid`: `[1, 12, 2, 9, 11]` (`u8`)
    pub range_grid_u8: Vec<u8>,
    /// `mask_type`: `[1, 4]` (`f32`)
    pub mask_type: Vec<f32>,
    /// `mask_slot`: `[1, 4, 12]` (`f32`)
    pub mask_slot: Vec<f32>,
    /// `mask_tile`: `[1, 12, H * W]` (`f32`)
    pub mask_tile: Vec<f32>,
    /// `dir_bias`: `[1, 12, H * W, 4, 12]` (`u8`, scale=64)
    pub dir_bias_u8: Vec<u8>,
    /// `pair_bias`: `[1, H * W, H * W, 4]` (`f32`)
    pub pair_bias: Vec<f32>,
}

impl V12TensorBatch {
    /// 构建指定 `(rows, cols)` 的全零合法 V12 观测批（38 通道 `grid`，通常为 `10×14` 静态画布）。
    pub fn zeros(rows: u8, cols: u8) -> Result<Self, CombatError> {
        Self::zeros_with_grid_channels(rows, cols, V11_GRID_CHANNELS)
    }

    /// 构建指定 `(rows, cols)` 的全零合法 V13 观测批（48 通道 `grid`，通常为 `10×14` 静态画布）。
    pub fn zeros_v13(rows: u8, cols: u8) -> Result<Self, CombatError> {
        Self::zeros_with_grid_channels(rows, cols, V13_GRID_CHANNELS)
    }

    /// 按显式 `grid_channels`（38=V12 / 48=V13）构建全零观测批，保证 V12/V13 共用统一张量结构。
    pub fn zeros_with_grid_channels(
        rows: u8,
        cols: u8,
        grid_channels: usize,
    ) -> Result<Self, CombatError> {
        if rows == 0 || cols == 0 {
            return Err(CombatError::InvalidConfig(format!(
                "V12/V13 TensorBatch 行列数必须 >= 1，实际: {rows}x{cols}"
            )));
        }
        if grid_channels != V11_GRID_CHANNELS && grid_channels != V13_GRID_CHANNELS {
            return Err(CombatError::InvalidConfig(format!(
                "V12/V13 TensorBatch grid_channels 必须为 {V11_GRID_CHANNELS} 或 {V13_GRID_CHANNELS}，实际: {grid_channels}"
            )));
        }
        let hw = (rows as usize) * (cols as usize);
        Ok(Self {
            rows,
            cols,
            grid: vec![0.0; grid_channels * hw],
            squad: vec![0.0; V12_SQUAD_SLOTS * V12_SQUAD_DIM],
            glob: vec![0.0; V12_GLOB_DIM],
            entities: vec![0.0; V12_ENTITIES * V11_ENTITY_FEAT],
            entity_tiles: vec![0; V12_ENTITIES],
            events: vec![0.0; V7_EVENTS_MAX * V7_EVENT_FEAT],
            event_tiles: vec![0; V7_EVENTS_MAX],
            squad_tiles: vec![0; V12_SQUAD_SLOTS],
            range_grid_u8: vec![0u8; V12_SQUAD_SLOTS * V12_RANGE_SIZE],
            mask_type: vec![0.0; V7_MASK_TYPES],
            mask_slot: vec![0.0; V7_MASK_TYPES * V12_SQUAD_SLOTS],
            mask_tile: vec![0.0; V12_SQUAD_SLOTS * hw],
            dir_bias_u8: vec![0u8; V12_SQUAD_SLOTS * hw * V7_DIRS * V11_DIR_BIAS_FEAT],
            pair_bias: vec![0.0; hw * hw * V11_PAIR_BIAS_CH],
        })
    }

    /// 严格校验 V12（38 通道 `grid`）全部 14 个单帧观测张量的元素数量、格点边界与浮点有限性。
    pub fn validate(&self, expected_rows: u8, expected_cols: u8) -> Result<(), CombatError> {
        self.validate_for_channels(expected_rows, expected_cols, V11_GRID_CHANNELS)
    }

    /// 按显式 `expected_grid_channels`（38=V12 / 48=V13）严格校验全部 14 个单帧观测张量。
    pub fn validate_for_channels(
        &self,
        expected_rows: u8,
        expected_cols: u8,
        expected_grid_channels: usize,
    ) -> Result<(), CombatError> {
        let tag = if expected_grid_channels == V13_GRID_CHANNELS {
            "V13"
        } else {
            "V12"
        };
        if self.rows == 0 || self.cols == 0 {
            return Err(CombatError::InferenceFailed(format!(
                "{tag}TensorBatch 维度非法: {}x{}",
                self.rows, self.cols
            )));
        }
        if self.rows != expected_rows || self.cols != expected_cols {
            return Err(CombatError::InferenceFailed(format!(
                "{tag}TensorBatch 网格尺寸({}x{}) 与配置({}x{}) 不一致",
                self.rows, self.cols, expected_rows, expected_cols
            )));
        }
        let hw = (self.rows as usize) * (self.cols as usize);

        let check_f32 = |name: &str, v: &[f32], expected: usize| -> Result<(), CombatError> {
            if v.len() != expected {
                return Err(CombatError::InferenceFailed(format!(
                    "{tag} 输入 {name} 长度异常: expected={expected}, got={}",
                    v.len()
                )));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(CombatError::InferenceFailed(format!(
                    "{tag} 输入 {name} 包含 NaN/Inf"
                )));
            }
            Ok(())
        };
        let check_i16 = |name: &str, v: &[i16], expected: usize| -> Result<(), CombatError> {
            if v.len() != expected {
                return Err(CombatError::InferenceFailed(format!(
                    "{tag} 输入 {name} 长度异常: expected={expected}, got={}",
                    v.len()
                )));
            }
            if v.iter().any(|&t| t < 0 || (t as usize) >= hw) {
                return Err(CombatError::InferenceFailed(format!(
                    "{tag} 输入 {name} 包含越界格点索引（有效范围 0..{hw}）"
                )));
            }
            Ok(())
        };

        check_f32("grid", &self.grid, expected_grid_channels * hw)?;
        check_f32("squad", &self.squad, V12_SQUAD_SLOTS * V12_SQUAD_DIM)?;
        check_f32("glob", &self.glob, V12_GLOB_DIM)?;
        check_f32("entities", &self.entities, V12_ENTITIES * V11_ENTITY_FEAT)?;
        check_i16("entity_tiles", &self.entity_tiles, V12_ENTITIES)?;
        check_f32("events", &self.events, V7_EVENTS_MAX * V7_EVENT_FEAT)?;
        check_i16("event_tiles", &self.event_tiles, V7_EVENTS_MAX)?;
        check_i16("squad_tiles", &self.squad_tiles, V12_SQUAD_SLOTS)?;
        let expected_rg = V12_SQUAD_SLOTS * V12_RANGE_SIZE;
        if self.range_grid_u8.len() != expected_rg {
            return Err(CombatError::InferenceFailed(format!(
                "{tag} 输入 range_grid 长度异常: expected={expected_rg}, got={}",
                self.range_grid_u8.len()
            )));
        }
        check_f32("mask_type", &self.mask_type, V7_MASK_TYPES)?;
        check_f32("mask_slot", &self.mask_slot, V7_MASK_TYPES * V12_SQUAD_SLOTS)?;
        check_f32("mask_tile", &self.mask_tile, V12_SQUAD_SLOTS * hw)?;

        let expected_dir_bias = V12_SQUAD_SLOTS * hw * V7_DIRS * V11_DIR_BIAS_FEAT;
        if self.dir_bias_u8.len() != expected_dir_bias {
            return Err(CombatError::InferenceFailed(format!(
                "{tag} 输入 dir_bias 长度异常: expected={expected_dir_bias}, got={}",
                self.dir_bias_u8.len()
            )));
        }
        check_f32("pair_bias", &self.pair_bias, hw * hw * V11_PAIR_BIAS_CH)?;
        Ok(())
    }

    /// 校验已按静态画布（`10×14`）填充的 V12（38 通道）观测批是否合法覆盖当前逻辑关卡尺寸。
    pub fn validate_for_stage(&self, stage_rows: u8, stage_cols: u8) -> Result<(), CombatError> {
        self.validate_for_stage_channels(stage_rows, stage_cols, V11_GRID_CHANNELS)
    }

    /// 校验已按静态画布填充的 V12/V13 观测批是否合法覆盖当前逻辑关卡尺寸与期望 `grid` 通道数。
    pub fn validate_for_stage_channels(
        &self,
        stage_rows: u8,
        stage_cols: u8,
        expected_grid_channels: usize,
    ) -> Result<(), CombatError> {
        if stage_rows == 0 || stage_cols == 0 {
            return Err(CombatError::InferenceFailed(format!(
                "逻辑关卡网格维度非法: {stage_rows}x{stage_cols}"
            )));
        }
        if self.rows < stage_rows || self.cols < stage_cols {
            return Err(CombatError::InferenceFailed(format!(
                "V12/V13 TensorBatch 画布({}x{}) 小于当前关卡({stage_rows}x{stage_cols})",
                self.rows, self.cols
            )));
        }
        self.validate_for_channels(self.rows, self.cols, expected_grid_channels)
    }
}

/// 通用 V7 / V11 策略输出解码与严格形状/有限性校验（纯 Rust，便于离线单测）。
///
/// 对齐 `model_v7.py` / `model_v11.py` 共享动作头契约：
/// - `act5_logits`: `[1, 5]` -> `[Wait, Deploy, SkillOn, SkillOff, Retreat]`
/// - `slot_logits`: `[1, 8]` -> 8 槽位打分（仅在 `0..min(dock.slot_count, 8)` 内取 argmax）
/// - `td_logits`: `[1, H * W * 4]` -> 联合 (地块, 朝向) 打分：`a_td = argmax(td_logits)`，
///   `tile_idx = a_td / 4`，`dir_idx = a_td % 4`（`0=Up, 1=Right, 2=Down, 3=Left`）
/// - `h_out`: `[1, 16, d_model]`（总元素数必须严格等于 `expected_mem_len` 且全有限）
/// - `v_obs`: 可选 `(v_obs_mean, v_obs_std)`，若存在必须双有限
///
/// 为什么非 `Deploy` 意图的 `target_tile` 强制为 `None`：
/// 训练中 `td_logits` 仅在部署动作上施加监督，技能/撤退动作必须从会话侧已部署追踪表
/// `deployed_slots` 获取真实干员坐标，严禁把未监督的 `td_logits` 峰值当作目标地块。
#[allow(clippy::too_many_arguments)]
pub fn decode_combat_outputs(
    act5_logits: &[f32],
    slot_logits: &[f32],
    td_logits: &[f32],
    h_out: &[f32],
    expected_mem_len: usize,
    grid: &GridSpec,
    dock: &DockSpec,
    latency_ms: f32,
    v_obs: Option<(f32, f32)>,
) -> Result<RawCombatOutput, CombatError> {
    // 前置校验配置，确保 rows/cols/slot_count 严格 >= 1，杜绝任何除零 panic
    grid.validate()?;
    dock.validate()?;

    if !latency_ms.is_finite() || latency_ms < 0.0 {
        return Err(CombatError::InferenceFailed(format!(
            "latency_ms 非法: {latency_ms}"
        )));
    }
    if expected_mem_len == 0 {
        return Err(CombatError::InferenceFailed(
            "expected_mem_len 不能为 0".into(),
        ));
    }
    if act5_logits.len() != V7_ACT5_CLASSES {
        return Err(CombatError::InferenceFailed(format!(
            "act5_logits 长度应为 {V7_ACT5_CLASSES}，实际: {}",
            act5_logits.len()
        )));
    }
    if slot_logits.len() != V7_SQUAD_SLOTS && slot_logits.len() != V12_SQUAD_SLOTS {
        return Err(CombatError::InferenceFailed(format!(
            "slot_logits 长度应为 {V7_SQUAD_SLOTS} 或 {V12_SQUAD_SLOTS}，实际: {}",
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
    if h_out.len() != expected_mem_len {
        return Err(CombatError::InferenceFailed(format!(
            "h_out 长度应为 {expected_mem_len}，实际: {}",
            h_out.len()
        )));
    }
    if let Some((m, s)) = v_obs {
        if !m.is_finite() || !s.is_finite() {
            return Err(CombatError::InferenceFailed(format!(
                "v_obs 包含非有限数值: ({m}, {s})"
            )));
        }
    }

    let check_finite = |name: &str, slice: &[f32]| -> Result<(), CombatError> {
        if slice.iter().any(|v| !v.is_finite()) {
            return Err(CombatError::InferenceFailed(format!(
                "策略输出 {name} 包含 NaN/Inf"
            )));
        }
        Ok(())
    };
    check_finite("act5_logits", act5_logits)?;
    check_finite("slot_logits", slot_logits)?;
    check_finite("td_logits", td_logits)?;
    check_finite("h_out", h_out)?;

    let (action_idx, confidence) = softmax_argmax(act5_logits);
    // V12 (12 槽位) 由 mask_slot 精确屏蔽空槽，允许使用完整 12 槽即便 DockSpec.slot_count 仍为默认 8；
    // V7/V11 (8 槽位) 维持既有 min(dock.slot_count, 8) 约束。
    let slot_limit = if slot_logits.len() == V12_SQUAD_SLOTS {
        V12_SQUAD_SLOTS
    } else {
        (dock.slot_count as usize).min(V7_SQUAD_SLOTS)
    };
    let (slot_idx, _) = argmax(&slot_logits[..slot_limit]);
    let (a_td, _) = argmax(td_logits);
    let h_act5 = shannon_entropy_logits(act5_logits);
    let h_slot = shannon_entropy_logits(&slot_logits[..slot_limit]);
    let h_td = shannon_entropy_logits(td_logits);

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
        v_obs,
        h_act5,
        h_slot,
        h_td,
    })
}

/// 从已有 logits 计算香农熵（nats，对屏蔽大负值数值稳定，零额外分配与推理）。
pub(crate) fn shannon_entropy_logits(logits: &[f32]) -> f32 {
    if logits.is_empty() {
        return 0.0;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return 0.0;
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            let diff = (v - max_v) as f64;
            if diff > -60.0 {
                sum_exp += diff.exp();
            }
        }
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return 0.0;
    }
    let mut entropy = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            let diff = (v - max_v) as f64;
            if diff > -60.0 {
                let p = diff.exp() / sum_exp;
                if p > 1e-12 {
                    entropy -= p * p.ln();
                }
            }
        }
    }
    entropy.max(0.0) as f32
}

/// V7 兼容解码封装（固定校验 `h_out` 长度为 `V7_MEM_LEN = 6144`，`v_obs = None`）。
pub fn decode_v7_outputs(
    act5_logits: &[f32],
    slot_logits: &[f32],
    td_logits: &[f32],
    h_out: &[f32],
    grid: &GridSpec,
    dock: &DockSpec,
    latency_ms: f32,
) -> Result<RawCombatOutput, CombatError> {
    decode_combat_outputs(
        act5_logits,
        slot_logits,
        td_logits,
        h_out,
        V7_MEM_LEN,
        grid,
        dock,
        latency_ms,
        None,
    )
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

/// 已校验通过的 ONNX I/O 契约摘要（由纯函数生成，便于离线单测校验逻辑而无需加载真实 `.so`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ValidatedOnnxContract {
    version: CombatModelVersion,
    mem_dim: usize,
    has_v_obs: bool,
}

/// 端口元数据视图（解耦 `ort::value::Outlet`，使离线单测与 `vision.rs` 可直接复用）。
pub(crate) struct PortDesc<'a> {
    pub name: &'a str,
    pub dtype: &'a ValueType,
}

/// 严格校验单端口的元素类型与张量维数；`expected_dims[i] == Some(d)` 时要求静态维精确匹配 `d`（`-1` 动态维按参数控制）。
pub(crate) fn check_tensor_port(
    port: &PortDesc<'_>,
    expected_ty: TensorElementType,
    expected_dims: &[Option<i64>],
    allow_dynamic_at: &[bool],
) -> Result<Vec<i64>, CombatError> {
    let ValueType::Tensor { ty, shape, .. } = port.dtype else {
        return Err(CombatError::ModelLoadFailed(format!(
            "ONNX 端口 '{}' 不是张量类型: {:?}",
            port.name, port.dtype
        )));
    };
    if *ty != expected_ty {
        return Err(CombatError::ModelLoadFailed(format!(
            "ONNX 端口 '{}' 元素类型应为 {expected_ty:?}，实际: {ty:?}",
            port.name
        )));
    }
    if shape.len() != expected_dims.len() {
        return Err(CombatError::ModelLoadFailed(format!(
            "ONNX 端口 '{}' 秩(rank)应为 {}，实际: {} (shape={shape})",
            port.name,
            expected_dims.len(),
            shape.len()
        )));
    }
    for (idx, (&actual, (&exp, &allow_dyn))) in shape
        .iter()
        .zip(expected_dims.iter().zip(allow_dynamic_at.iter()))
        .enumerate()
    {
        if let Some(e) = exp {
            if actual != e && !(allow_dyn && actual < 0) {
                return Err(CombatError::ModelLoadFailed(format!(
                    "ONNX 端口 '{}' 第 {idx} 维应为 {e}，实际: {actual} (shape={shape})",
                    port.name
                )));
            }
        }
    }
    Ok(shape.iter().copied().collect())
}

/// 构造期允许的最大递归记忆维度上限（防止畸形 ONNX 元数据导致巨额堆分配）。
const MAX_ONNX_MEM_DIM: i64 = 4096;

/// 自动识别并校验 V7（12 输入）或 V11-85M（14 输入 + 5D `u8` `dir_bias` + 动态 `d_model` + 成对可选 `v_obs`）I/O 契约。
fn validate_onnx_io_contract(
    inputs: &[PortDesc<'_>],
    outputs: &[PortDesc<'_>],
) -> Result<ValidatedOnnxContract, CombatError> {
    let find_in = |name: &str| inputs.iter().find(|p| p.name == name);
    let find_out = |name: &str| outputs.iter().find(|p| p.name == name);
    let input_names: Vec<&str> = inputs.iter().map(|i| i.name).collect();
    let output_names: Vec<&str> = outputs.iter().map(|o| o.name).collect();

    let looks_v12 = find_in("range_grid").is_some()
        && find_in("dir_bias").is_some()
        && find_in("squad_tiles").is_some()
        && find_in("pair_bias").is_some();
    let looks_v11 = !looks_v12
        && find_in("dir_bias").is_some()
        && find_in("squad_tiles").is_some()
        && find_in("pair_bias").is_some();
    let looks_v7 = find_in("dir_bias_f32").is_some();

    if looks_v12 && !looks_v7 {
        if inputs.len() != V12_REQUIRED_INPUTS.len() {
            return Err(CombatError::ModelLoadFailed(format!(
                "V12/V13 ONNX 输入端口数量应为 {}，实际: {} ({input_names:?})",
                V12_REQUIRED_INPUTS.len(),
                inputs.len()
            )));
        }
        for req in V12_REQUIRED_INPUTS {
            if find_in(req).is_none() {
                return Err(CombatError::ModelLoadFailed(format!(
                    "V12/V13 ONNX 缺少必需输入 '{req}'（现有输入: {input_names:?}）"
                )));
            }
        }
        for req in V12_REQUIRED_OUTPUTS {
            if find_out(req).is_none() {
                return Err(CombatError::ModelLoadFailed(format!(
                    "V12/V13 ONNX 缺少必需输出 '{req}'（现有输出: {output_names:?}）"
                )));
            }
        }

        // V12 与 V13 共享完全一致的 15 个输入端口名，通过 `grid.shape[1]`（38 vs 48）在构造期自动分流
        let grid_shape = check_tensor_port(
            find_in("grid").unwrap(),
            TensorElementType::Float32,
            &[
                Some(1),
                None,
                Some(V7_GRID_H_PAD as i64),
                Some(V7_GRID_W_PAD as i64),
            ],
            &[true, false, true, true],
        )?;
        let version = match grid_shape[1] {
            c if c == V11_GRID_CHANNELS as i64 => CombatModelVersion::V12,
            c if c == V13_GRID_CHANNELS as i64 => CombatModelVersion::V13,
            other => {
                return Err(CombatError::ModelLoadFailed(format!(
                    "V12/V13 ONNX grid 通道数应为 {V11_GRID_CHANNELS} (V12) 或 {V13_GRID_CHANNELS} (V13)，实际: {other}"
                )));
            }
        };
        let vtag = if version == CombatModelVersion::V13 {
            "V13"
        } else {
            "V12"
        };
        check_tensor_port(
            find_in("squad").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V12_SQUAD_SLOTS as i64), Some(V12_SQUAD_DIM as i64)],
            &[true, false, false],
        )?;
        check_tensor_port(
            find_in("glob").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V12_GLOB_DIM as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_in("entities").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V12_ENTITIES as i64), Some(V11_ENTITY_FEAT as i64)],
            &[true, false, false],
        )?;
        check_tensor_port(
            find_in("entity_tiles").unwrap(),
            TensorElementType::Int16,
            &[Some(1), Some(V12_ENTITIES as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_in("events").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_EVENTS_MAX as i64), Some(V7_EVENT_FEAT as i64)],
            &[true, false, false],
        )?;
        check_tensor_port(
            find_in("event_tiles").unwrap(),
            TensorElementType::Int16,
            &[Some(1), Some(V7_EVENTS_MAX as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_in("squad_tiles").unwrap(),
            TensorElementType::Int16,
            &[Some(1), Some(V12_SQUAD_SLOTS as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_in("range_grid").unwrap(),
            TensorElementType::Uint8,
            &[
                Some(1),
                Some(V12_SQUAD_SLOTS as i64),
                Some(V12_RANGE_CH as i64),
                Some(V12_RANGE_H as i64),
                Some(V12_RANGE_W as i64),
            ],
            &[true, false, false, false, false],
        )?;
        check_tensor_port(
            find_in("mask_type").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_MASK_TYPES as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_in("mask_slot").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_MASK_TYPES as i64), Some(V12_SQUAD_SLOTS as i64)],
            &[true, false, false],
        )?;
        check_tensor_port(
            find_in("mask_tile").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V12_SQUAD_SLOTS as i64), Some(V7_TILES_PAD as i64)],
            &[true, false, true],
        )?;
        check_tensor_port(
            find_in("dir_bias").unwrap(),
            TensorElementType::Uint8,
            &[
                Some(1),
                Some(V12_SQUAD_SLOTS as i64),
                Some(V7_TILES_PAD as i64),
                Some(V7_DIRS as i64),
                Some(V11_DIR_BIAS_FEAT as i64),
            ],
            &[true, false, true, false, false],
        )?;
        check_tensor_port(
            find_in("pair_bias").unwrap(),
            TensorElementType::Float32,
            &[
                Some(1),
                Some(V7_TILES_PAD as i64),
                Some(V7_TILES_PAD as i64),
                Some(V11_PAIR_BIAS_CH as i64),
            ],
            &[true, true, true, false],
        )?;

        let h_in_shape = check_tensor_port(
            find_in("h_in").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V11_MEM_SLOTS as i64), None],
            &[true, false, false],
        )?;
        let d_model = h_in_shape[2];
        if d_model <= 0 || d_model > MAX_ONNX_MEM_DIM {
            return Err(CombatError::ModelLoadFailed(format!(
                "{vtag} ONNX h_in 的 d_model 必须在 1..={MAX_ONNX_MEM_DIM} 内，实际: {d_model}"
            )));
        }
        let mem_dim = d_model as usize;

        check_tensor_port(
            find_out("act5_logits").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_ACT5_CLASSES as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_out("slot_logits").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V12_SQUAD_SLOTS as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_out("td_logits").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some((V7_TILES_PAD * V7_DIRS) as i64)],
            &[true, true],
        )?;
        check_tensor_port(
            find_out("h_out").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V11_MEM_SLOTS as i64), Some(d_model)],
            &[true, false, false],
        )?;

        let mean_port = find_out(V11_OPTIONAL_VOBS_OUTPUTS[0]);
        let std_port = find_out(V11_OPTIONAL_VOBS_OUTPUTS[1]);
        let has_v_obs = match (mean_port, std_port) {
            (Some(mp), Some(sp)) => {
                for p in [mp, sp] {
                    if !matches!(
                        p.dtype,
                        ValueType::Tensor {
                            ty: TensorElementType::Float32,
                            ..
                        }
                    ) {
                        return Err(CombatError::ModelLoadFailed(format!(
                            "{vtag} ONNX 可选输出 '{}' 必须为 Float32 张量，实际: {:?}",
                            p.name, p.dtype
                        )));
                    }
                }
                true
            }
            (None, None) => false,
            _ => {
                return Err(CombatError::ModelLoadFailed(format!(
                    "{vtag} ONNX 可选输出 v_obs_mean 与 v_obs_std 必须成对存在（现有输出: {output_names:?}）"
                )));
            }
        };

        return Ok(ValidatedOnnxContract {
            version,
            mem_dim,
            has_v_obs,
        });
    }

    if looks_v11 && !looks_v7 {
        if inputs.len() != V11_REQUIRED_INPUTS.len() {
            return Err(CombatError::ModelLoadFailed(format!(
                "V11 ONNX 输入端口数量应为 {}，实际: {} ({input_names:?})",
                V11_REQUIRED_INPUTS.len(),
                inputs.len()
            )));
        }
        for req in V11_REQUIRED_INPUTS {
            if find_in(req).is_none() {
                return Err(CombatError::ModelLoadFailed(format!(
                    "V11 ONNX 缺少必需输入 '{req}'（现有输入: {input_names:?}）"
                )));
            }
        }
        for req in V11_REQUIRED_OUTPUTS {
            if find_out(req).is_none() {
                return Err(CombatError::ModelLoadFailed(format!(
                    "V11 ONNX 缺少必需输出 '{req}'（现有输出: {output_names:?}）"
                )));
            }
        }

        // 逐一严格校验全部 14 个 V11 输入端口的元素类型与形状（特别是 5D u8 dir_bias 与 4 通道 pair_bias）
        check_tensor_port(
            find_in("grid").unwrap(),
            TensorElementType::Float32,
            &[
                Some(1),
                Some(V11_GRID_CHANNELS as i64),
                Some(V7_GRID_H_PAD as i64),
                Some(V7_GRID_W_PAD as i64),
            ],
            &[true, false, true, true],
        )?;
        check_tensor_port(
            find_in("squad").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_SQUAD_SLOTS as i64), Some(V11_SQUAD_FEAT as i64)],
            &[true, false, false],
        )?;
        check_tensor_port(
            find_in("glob").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V11_GLOB_FEAT as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_in("entities").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_ENTITIES_MAX as i64), Some(V11_ENTITY_FEAT as i64)],
            &[true, false, false],
        )?;
        check_tensor_port(
            find_in("entity_tiles").unwrap(),
            TensorElementType::Int16,
            &[Some(1), Some(V7_ENTITIES_MAX as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_in("events").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_EVENTS_MAX as i64), Some(V7_EVENT_FEAT as i64)],
            &[true, false, false],
        )?;
        check_tensor_port(
            find_in("event_tiles").unwrap(),
            TensorElementType::Int16,
            &[Some(1), Some(V7_EVENTS_MAX as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_in("squad_tiles").unwrap(),
            TensorElementType::Int16,
            &[Some(1), Some(V7_SQUAD_SLOTS as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_in("mask_type").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_MASK_TYPES as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_in("mask_slot").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_MASK_TYPES as i64), Some(V7_SQUAD_SLOTS as i64)],
            &[true, false, false],
        )?;
        check_tensor_port(
            find_in("mask_tile").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_SQUAD_SLOTS as i64), Some(V7_TILES_PAD as i64)],
            &[true, false, true],
        )?;
        // 关键硬校验：dir_bias 必须是 5D [1, 8, 140, 4, 12] Uint8，拒绝 4D 或浮点误导出
        check_tensor_port(
            find_in("dir_bias").unwrap(),
            TensorElementType::Uint8,
            &[
                Some(1),
                Some(V7_SQUAD_SLOTS as i64),
                Some(V7_TILES_PAD as i64),
                Some(V7_DIRS as i64),
                Some(V11_DIR_BIAS_FEAT as i64),
            ],
            &[true, false, true, false, false],
        )?;
        check_tensor_port(
            find_in("pair_bias").unwrap(),
            TensorElementType::Float32,
            &[
                Some(1),
                Some(V7_TILES_PAD as i64),
                Some(V7_TILES_PAD as i64),
                Some(V11_PAIR_BIAS_CH as i64),
            ],
            &[true, true, true, false],
        )?;

        // 动态提取 h_in 的 d_model（支持 Full 448 / Mini 224 等合理正整数宽度，防畸形元数据巨额分配）
        let h_in_shape = check_tensor_port(
            find_in("h_in").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V11_MEM_SLOTS as i64), None],
            &[true, false, false],
        )?;
        let d_model = h_in_shape[2];
        if d_model <= 0 || d_model > MAX_ONNX_MEM_DIM {
            return Err(CombatError::ModelLoadFailed(format!(
                "V11 ONNX h_in 的 d_model 必须在 1..={MAX_ONNX_MEM_DIM} 内，实际: {d_model}"
            )));
        }
        let mem_dim = d_model as usize;

        // 构造期同步校验全部 4 个必需输出的 dtype 与秩，防止导出头不匹配在战局中途才暴露
        check_tensor_port(
            find_out("act5_logits").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_ACT5_CLASSES as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_out("slot_logits").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_SQUAD_SLOTS as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_out("td_logits").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some((V7_TILES_PAD * V7_DIRS) as i64)],
            &[true, true],
        )?;
        check_tensor_port(
            find_out("h_out").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V11_MEM_SLOTS as i64), Some(d_model)],
            &[true, false, false],
        )?;

        // 可选价值观测头 v_obs_mean / v_obs_std 必须成对出现，缺一则报错以防导出截断
        let mean_port = find_out(V11_OPTIONAL_VOBS_OUTPUTS[0]);
        let std_port = find_out(V11_OPTIONAL_VOBS_OUTPUTS[1]);
        let has_v_obs = match (mean_port, std_port) {
            (Some(mp), Some(sp)) => {
                for p in [mp, sp] {
                    if !matches!(
                        p.dtype,
                        ValueType::Tensor {
                            ty: TensorElementType::Float32,
                            ..
                        }
                    ) {
                        return Err(CombatError::ModelLoadFailed(format!(
                            "V11 ONNX 可选输出 '{}' 必须为 Float32 张量，实际: {:?}",
                            p.name, p.dtype
                        )));
                    }
                }
                true
            }
            (None, None) => false,
            _ => {
                return Err(CombatError::ModelLoadFailed(format!(
                    "V11 ONNX 可选输出 v_obs_mean 与 v_obs_std 必须成对存在（现有输出: {output_names:?}）"
                )));
            }
        };

        return Ok(ValidatedOnnxContract {
            version: CombatModelVersion::V11,
            mem_dim,
            has_v_obs,
        });
    }

    if looks_v7 && !looks_v11 {
        if inputs.len() != V7_REQUIRED_INPUTS.len() {
            return Err(CombatError::ModelLoadFailed(format!(
                "V7 ONNX 输入端口数量应为 {}，实际: {} ({input_names:?})",
                V7_REQUIRED_INPUTS.len(),
                inputs.len()
            )));
        }
        for req in V7_REQUIRED_INPUTS {
            if find_in(req).is_none() {
                return Err(CombatError::ModelLoadFailed(format!(
                    "V7 ONNX 缺少必需输入 '{req}'（现有输入: {input_names:?}）"
                )));
            }
        }
        for req in V7_REQUIRED_OUTPUTS {
            if find_out(req).is_none() {
                return Err(CombatError::ModelLoadFailed(format!(
                    "V7 ONNX 缺少必需输出 '{req}'（现有输出: {output_names:?}）"
                )));
            }
        }
        check_tensor_port(
            find_out("act5_logits").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_ACT5_CLASSES as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_out("slot_logits").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_SQUAD_SLOTS as i64)],
            &[true, false],
        )?;
        check_tensor_port(
            find_out("td_logits").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some((V7_TILES_PAD * V7_DIRS) as i64)],
            &[true, true],
        )?;
        check_tensor_port(
            find_out("h_out").unwrap(),
            TensorElementType::Float32,
            &[Some(1), Some(V7_MEM_SLOTS as i64), Some(V7_MEM_DIM as i64)],
            &[true, false, false],
        )?;
        return Ok(ValidatedOnnxContract {
            version: CombatModelVersion::V7,
            mem_dim: V7_MEM_DIM,
            has_v_obs: false,
        });
    }

    Err(CombatError::ModelLoadFailed(format!(
        "无法识别作战 ONNX 模型版本（既不匹配 V7 12 输入也不匹配 V11 14 输入；现有输入: {input_names:?}）"
    )))
}

/// 基于 ONNX Runtime 的统一作战递归记忆后端（自动兼容 V7 12 输入与 V11-85M 14 输入）。
pub struct OrtCombatBackend {
    session: Session,
    version: CombatModelVersion,
    mem_dim: usize,
    has_v_obs: bool,
    h_mem: Vec<f32>,
    /// 半步危机前瞻 `step_peek` 暂存的候选 `h_out`；未显式 `commit_peek` 前绝不覆写 `h_mem`。
    pending_h_out: Option<Vec<f32>>,
    backend_name: String,
}

/// 100% 向后兼容旧类型名别名。
pub type OrtV7Backend = OrtCombatBackend;

impl OrtCombatBackend {
    /// 加载 V7 或 V11-85M ONNX 模型，复用进程级共享 ORT 环境，并在构造期严格校验全部 I/O 契约。
    pub fn new(ort_lib_path: &str, model_path: &str) -> Result<Self, CombatError> {
        let env = shared_ort_env(ort_lib_path).map_err(CombatError::InitFailed)?;
        let path = Path::new(model_path);
        if !path.is_file() {
            return Err(CombatError::ModelLoadFailed(format!(
                "找不到作战 ONNX 模型: {}",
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
            .map_err(|e| CombatError::ModelLoadFailed(format!("加载作战 ONNX 失败: {e}")))?;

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
        let contract = validate_onnx_io_contract(&in_descs, &out_descs)?;

        let backend_name = match contract.version {
            CombatModelVersion::V7 => {
                let stem = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("v7.onnx");
                format!("ort-v7:{stem}")
            }
            CombatModelVersion::V11 => {
                let stem = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("v11.onnx");
                format!("ort-v11:{stem}")
            }
            CombatModelVersion::V12 => {
                if contract.has_v_obs {
                    "ort-v12-vobs".to_string()
                } else {
                    "ort-v12".to_string()
                }
            }
            CombatModelVersion::V13 => {
                if contract.has_v_obs {
                    format!("ort-v13(d{},vobs)", contract.mem_dim)
                } else {
                    format!("ort-v13(d{})", contract.mem_dim)
                }
            }
        };
        let mem_len = V11_MEM_SLOTS * contract.mem_dim;

        Ok(Self {
            session,
            version: contract.version,
            mem_dim: contract.mem_dim,
            has_v_obs: contract.has_v_obs,
            h_mem: vec![0.0f32; mem_len],
            pending_h_out: None,
            backend_name,
        })
    }

    /// 只读访问当前递归记忆缓冲（V7 长度 6144；V11 长度 `16 * d_model`）。
    pub fn h_mem(&self) -> &[f32] {
        &self.h_mem
    }

    #[inline]
    pub fn version(&self) -> CombatModelVersion {
        self.version
    }

    #[inline]
    pub fn mem_dim(&self) -> usize {
        self.mem_dim
    }

    #[inline]
    pub fn has_v_obs(&self) -> bool {
        self.has_v_obs
    }

    fn infer_v7(
        &mut self,
        obs: &CombatFrameObs<'_>,
        t0: Instant,
        peek: bool,
    ) -> Result<RawCombatOutput, CombatError> {
        self.pending_h_out = None;
        // 尚未挂载视觉到 V7 编码器时，安全待命且绝不 panic 或污染 h_mem
        let Some(batch) = obs.v7_batch else {
            return Ok(RawCombatOutput {
                intent: CombatIntent::Wait,
                confidence: 0.0,
                target_tile: None,
                latency_ms: 0.0,
                note: Some("waiting_v7_obs".to_string()),
                v_obs: None,
                h_act5: 0.0,
                h_slot: 0.0,
                h_td: 0.0,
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

        // 仅在全部输出通过形状与有限性校验后才写回或暂存递归记忆，保证失败帧与丢弃前瞻不污染状态
        if peek {
            self.pending_h_out = Some(mem_slice.to_vec());
        } else {
            self.h_mem.copy_from_slice(mem_slice);
        }
        Ok(out)
    }

    fn infer_v11(
        &mut self,
        obs: &CombatFrameObs<'_>,
        t0: Instant,
        peek: bool,
    ) -> Result<RawCombatOutput, CombatError> {
        self.pending_h_out = None;
        // 尚未挂载关卡预设或视觉编码尚未产出合法帧时，安全待命且绝不污染 h_mem
        let Some(batch) = obs.v11_batch else {
            return Ok(RawCombatOutput {
                intent: CombatIntent::Wait,
                confidence: 0.0,
                target_tile: None,
                latency_ms: 0.0,
                note: Some("waiting_v11_obs".to_string()),
                v_obs: None,
                h_act5: 0.0,
                h_slot: 0.0,
                h_td: 0.0,
            });
        };

        batch.validate_for_stage(obs.grid.rows, obs.grid.cols)?;
        let expected_mem_len = V11_MEM_SLOTS * self.mem_dim;
        if self.h_mem.len() != expected_mem_len || self.h_mem.iter().any(|v| !v.is_finite()) {
            return Err(CombatError::InferenceFailed(
                "V11 内部 h_mem 长度或数值异常".into(),
            ));
        }

        let h = batch.rows as usize;
        let w = batch.cols as usize;
        let hw = h * w;

        // 零拷贝视图构造全部 14 个 V11 输入张量
        let t_grid =
            TensorRef::from_array_view(([1usize, V11_GRID_CHANNELS, h, w], batch.grid.as_slice()))
                .map_err(|e| CombatError::InferenceFailed(format!("构造 V11 grid 视图失败: {e}")))?;
        let t_squad = TensorRef::from_array_view((
            [1usize, V7_SQUAD_SLOTS, V11_SQUAD_FEAT],
            batch.squad.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 V11 squad 视图失败: {e}")))?;
        let t_glob =
            TensorRef::from_array_view(([1usize, V11_GLOB_FEAT], batch.glob.as_slice()))
                .map_err(|e| CombatError::InferenceFailed(format!("构造 V11 glob 视图失败: {e}")))?;
        let t_entities = TensorRef::from_array_view((
            [1usize, V7_ENTITIES_MAX, V11_ENTITY_FEAT],
            batch.entities.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 V11 entities 视图失败: {e}")))?;
        let t_entity_tiles = TensorRef::from_array_view((
            [1usize, V7_ENTITIES_MAX],
            batch.entity_tiles.as_slice(),
        ))
        .map_err(|e| {
            CombatError::InferenceFailed(format!("构造 V11 entity_tiles 视图失败: {e}"))
        })?;
        let t_events = TensorRef::from_array_view((
            [1usize, V7_EVENTS_MAX, V7_EVENT_FEAT],
            batch.events.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 V11 events 视图失败: {e}")))?;
        let t_event_tiles = TensorRef::from_array_view((
            [1usize, V7_EVENTS_MAX],
            batch.event_tiles.as_slice(),
        ))
        .map_err(|e| {
            CombatError::InferenceFailed(format!("构造 V11 event_tiles 视图失败: {e}"))
        })?;
        let t_squad_tiles = TensorRef::from_array_view((
            [1usize, V7_SQUAD_SLOTS],
            batch.squad_tiles.as_slice(),
        ))
        .map_err(|e| {
            CombatError::InferenceFailed(format!("构造 V11 squad_tiles 视图失败: {e}"))
        })?;
        let t_mask_type =
            TensorRef::from_array_view(([1usize, V7_MASK_TYPES], batch.mask_type.as_slice()))
                .map_err(|e| {
                    CombatError::InferenceFailed(format!("构造 V11 mask_type 视图失败: {e}"))
                })?;
        let t_mask_slot = TensorRef::from_array_view((
            [1usize, V7_MASK_TYPES, V7_SQUAD_SLOTS],
            batch.mask_slot.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 V11 mask_slot 视图失败: {e}")))?;
        let t_mask_tile = TensorRef::from_array_view((
            [1usize, V7_SQUAD_SLOTS, hw],
            batch.mask_tile.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 V11 mask_tile 视图失败: {e}")))?;
        let t_dir_bias = TensorRef::from_array_view((
            [1usize, V7_SQUAD_SLOTS, hw, V7_DIRS, V11_DIR_BIAS_FEAT],
            batch.dir_bias_u8.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 V11 dir_bias 视图失败: {e}")))?;
        let t_h_in = TensorRef::from_array_view((
            [V7_MEM_BATCH, V11_MEM_SLOTS, self.mem_dim],
            self.h_mem.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 V11 h_in 视图失败: {e}")))?;
        let t_pair_bias = TensorRef::from_array_view((
            [1usize, hw, hw, V11_PAIR_BIAS_CH],
            batch.pair_bias.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 V11 pair_bias 视图失败: {e}")))?;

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
                "squad_tiles" => t_squad_tiles,
                "mask_type" => t_mask_type,
                "mask_slot" => t_mask_slot,
                "mask_tile" => t_mask_tile,
                "dir_bias" => t_dir_bias,
                "h_in" => t_h_in,
                "pair_bias" => t_pair_bias,
            ])
            .map_err(|e| CombatError::InferenceFailed(format!("V11 Session::run 失败: {e}")))?;

        let (act5_shape, act5_slice) = outputs
            .get("act5_logits")
            .ok_or_else(|| CombatError::InferenceFailed("V11 输出缺少 act5_logits".into()))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 act5_logits 失败: {e}")))?;
        let (slot_shape, slot_slice) = outputs
            .get("slot_logits")
            .ok_or_else(|| CombatError::InferenceFailed("V11 输出缺少 slot_logits".into()))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 slot_logits 失败: {e}")))?;
        let (td_shape, td_slice) = outputs
            .get("td_logits")
            .ok_or_else(|| CombatError::InferenceFailed("V11 输出缺少 td_logits".into()))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 td_logits 失败: {e}")))?;
        let (mem_shape, mem_slice) = outputs
            .get("h_out")
            .ok_or_else(|| CombatError::InferenceFailed("V11 输出缺少 h_out".into()))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 h_out 失败: {e}")))?;

        let expected_td_dim = (hw * V7_DIRS) as i64;
        if act5_shape.len() != 2 || act5_shape[0] != 1 || act5_shape[1] != V7_ACT5_CLASSES as i64 {
            return Err(CombatError::InferenceFailed(format!(
                "V11 act5_logits 形状应为 [1, {V7_ACT5_CLASSES}]，实际: {act5_shape}"
            )));
        }
        if slot_shape.len() != 2 || slot_shape[0] != 1 || slot_shape[1] != V7_SQUAD_SLOTS as i64 {
            return Err(CombatError::InferenceFailed(format!(
                "V11 slot_logits 形状应为 [1, {V7_SQUAD_SLOTS}]，实际: {slot_shape}"
            )));
        }
        if td_shape.len() != 2 || td_shape[0] != 1 || td_shape[1] != expected_td_dim {
            return Err(CombatError::InferenceFailed(format!(
                "V11 td_logits 形状应为 [1, {expected_td_dim}]，实际: {td_shape}"
            )));
        }
        if mem_shape.len() != 3
            || mem_shape[0] != V7_MEM_BATCH as i64
            || mem_shape[1] != V11_MEM_SLOTS as i64
            || mem_shape[2] != self.mem_dim as i64
        {
            return Err(CombatError::InferenceFailed(format!(
                "V11 h_out 形状应为 [1, {V11_MEM_SLOTS}, {}]，实际: {mem_shape}",
                self.mem_dim
            )));
        }

        // 可选价值观测头（若模型导出则严格校验标量元素数与有限性）
        let v_obs = if self.has_v_obs {
            let (_, mean_slice) = outputs
                .get(V11_OPTIONAL_VOBS_OUTPUTS[0])
                .ok_or_else(|| CombatError::InferenceFailed("V11 输出缺少 v_obs_mean".into()))?
                .try_extract_tensor::<f32>()
                .map_err(|e| CombatError::InferenceFailed(format!("读取 v_obs_mean 失败: {e}")))?;
            let (_, std_slice) = outputs
                .get(V11_OPTIONAL_VOBS_OUTPUTS[1])
                .ok_or_else(|| CombatError::InferenceFailed("V11 输出缺少 v_obs_std".into()))?
                .try_extract_tensor::<f32>()
                .map_err(|e| CombatError::InferenceFailed(format!("读取 v_obs_std 失败: {e}")))?;
            if mean_slice.len() != 1 || std_slice.len() != 1 {
                return Err(CombatError::InferenceFailed(format!(
                    "V11 v_obs 输出应为单元素，实际: mean={}, std={}",
                    mean_slice.len(),
                    std_slice.len()
                )));
            }
            let (m, s) = (mean_slice[0], std_slice[0]);
            if !m.is_finite() || !s.is_finite() {
                return Err(CombatError::InferenceFailed(format!(
                    "V11 v_obs 输出包含 NaN/Inf: ({m}, {s})"
                )));
            }
            Some((m, s))
        } else {
            None
        };

        let latency_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let decode_grid = GridSpec::with_dimensions(batch.rows, batch.cols);
        let out = decode_combat_outputs(
            act5_slice,
            slot_slice,
            td_slice,
            mem_slice,
            expected_mem_len,
            &decode_grid,
            &obs.dock,
            latency_ms,
            v_obs,
        )?;

        if let CombatIntent::Deploy { row, col, .. } = out.intent {
            if row >= obs.grid.rows || col >= obs.grid.cols {
                return Err(CombatError::InferenceFailed(format!(
                    "V11 解码部署格 ({row}, {col}) 落入关卡({}x{})外围 padding 区",
                    obs.grid.rows, obs.grid.cols
                )));
            }
        }

        // 仅在全部输出通过校验后写回或暂存递归记忆，保证异常帧与未提交前瞻不污染 GRU 状态
        if peek {
            self.pending_h_out = Some(mem_slice.to_vec());
        } else {
            self.h_mem.copy_from_slice(mem_slice);
        }
        Ok(out)
    }

    /// 统一执行 V12（38 通道 `grid`）与 V13（48 通道 `grid` + DeltaNet `h_in`）的 15 输入零拷贝推理。
    fn infer_v12_or_v13(
        &mut self,
        obs: &CombatFrameObs<'_>,
        t0: Instant,
        is_v13: bool,
        peek: bool,
    ) -> Result<RawCombatOutput, CombatError> {
        self.pending_h_out = None;
        let (tag, grid_ch, waiting_note, batch_opt) = if is_v13 {
            ("V13", V13_GRID_CHANNELS, "waiting_v13_obs", obs.v13_batch)
        } else {
            ("V12", V11_GRID_CHANNELS, "waiting_v12_obs", obs.v12_batch)
        };
        let Some(batch) = batch_opt else {
            return Ok(RawCombatOutput {
                intent: CombatIntent::Wait,
                confidence: 0.0,
                target_tile: None,
                latency_ms: 0.0,
                note: Some(waiting_note.to_string()),
                v_obs: None,
                h_act5: 0.0,
                h_slot: 0.0,
                h_td: 0.0,
            });
        };

        batch.validate_for_stage_channels(obs.grid.rows, obs.grid.cols, grid_ch)?;
        let expected_mem_len = V11_MEM_SLOTS * self.mem_dim;
        if self.h_mem.len() != expected_mem_len || self.h_mem.iter().any(|v| !v.is_finite()) {
            return Err(CombatError::InferenceFailed(format!(
                "{tag} 内部 h_mem 长度或数值异常"
            )));
        }

        let h = batch.rows as usize;
        let w = batch.cols as usize;
        let hw = h * w;

        // 零拷贝视图构造全部 15 个 V12/V13 输入张量（严格按导出顺序绑定）
        let t_grid = TensorRef::from_array_view(([1usize, grid_ch, h, w], batch.grid.as_slice()))
            .map_err(|e| CombatError::InferenceFailed(format!("构造 {tag} grid 视图失败: {e}")))?;
        let t_squad = TensorRef::from_array_view((
            [1usize, V12_SQUAD_SLOTS, V12_SQUAD_DIM],
            batch.squad.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 {tag} squad 视图失败: {e}")))?;
        let t_glob =
            TensorRef::from_array_view(([1usize, V12_GLOB_DIM], batch.glob.as_slice()))
                .map_err(|e| CombatError::InferenceFailed(format!("构造 {tag} glob 视图失败: {e}")))?;
        let t_entities = TensorRef::from_array_view((
            [1usize, V12_ENTITIES, V11_ENTITY_FEAT],
            batch.entities.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 {tag} entities 视图失败: {e}")))?;
        let t_entity_tiles = TensorRef::from_array_view((
            [1usize, V12_ENTITIES],
            batch.entity_tiles.as_slice(),
        ))
        .map_err(|e| {
            CombatError::InferenceFailed(format!("构造 {tag} entity_tiles 视图失败: {e}"))
        })?;
        let t_events = TensorRef::from_array_view((
            [1usize, V7_EVENTS_MAX, V7_EVENT_FEAT],
            batch.events.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 {tag} events 视图失败: {e}")))?;
        let t_event_tiles = TensorRef::from_array_view((
            [1usize, V7_EVENTS_MAX],
            batch.event_tiles.as_slice(),
        ))
        .map_err(|e| {
            CombatError::InferenceFailed(format!("构造 {tag} event_tiles 视图失败: {e}"))
        })?;
        let t_squad_tiles = TensorRef::from_array_view((
            [1usize, V12_SQUAD_SLOTS],
            batch.squad_tiles.as_slice(),
        ))
        .map_err(|e| {
            CombatError::InferenceFailed(format!("构造 {tag} squad_tiles 视图失败: {e}"))
        })?;
        let t_range_grid = TensorRef::from_array_view((
            [
                1usize,
                V12_SQUAD_SLOTS,
                V12_RANGE_CH,
                V12_RANGE_H,
                V12_RANGE_W,
            ],
            batch.range_grid_u8.as_slice(),
        ))
        .map_err(|e| {
            CombatError::InferenceFailed(format!("构造 {tag} range_grid 视图失败: {e}"))
        })?;
        let t_mask_type =
            TensorRef::from_array_view(([1usize, V7_MASK_TYPES], batch.mask_type.as_slice()))
                .map_err(|e| {
                    CombatError::InferenceFailed(format!("构造 {tag} mask_type 视图失败: {e}"))
                })?;
        let t_mask_slot = TensorRef::from_array_view((
            [1usize, V7_MASK_TYPES, V12_SQUAD_SLOTS],
            batch.mask_slot.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 {tag} mask_slot 视图失败: {e}")))?;
        let t_mask_tile = TensorRef::from_array_view((
            [1usize, V12_SQUAD_SLOTS, hw],
            batch.mask_tile.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 {tag} mask_tile 视图失败: {e}")))?;
        let t_dir_bias = TensorRef::from_array_view((
            [1usize, V12_SQUAD_SLOTS, hw, V7_DIRS, V11_DIR_BIAS_FEAT],
            batch.dir_bias_u8.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 {tag} dir_bias 视图失败: {e}")))?;
        let t_pair_bias = TensorRef::from_array_view((
            [1usize, hw, hw, V11_PAIR_BIAS_CH],
            batch.pair_bias.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 {tag} pair_bias 视图失败: {e}")))?;
        let t_h_in = TensorRef::from_array_view((
            [V7_MEM_BATCH, V11_MEM_SLOTS, self.mem_dim],
            self.h_mem.as_slice(),
        ))
        .map_err(|e| CombatError::InferenceFailed(format!("构造 {tag} h_in 视图失败: {e}")))?;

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
                "squad_tiles" => t_squad_tiles,
                "range_grid" => t_range_grid,
                "mask_type" => t_mask_type,
                "mask_slot" => t_mask_slot,
                "mask_tile" => t_mask_tile,
                "dir_bias" => t_dir_bias,
                "pair_bias" => t_pair_bias,
                "h_in" => t_h_in,
            ])
            .map_err(|e| CombatError::InferenceFailed(format!("{tag} Session::run 失败: {e}")))?;

        let (act5_shape, act5_slice) = outputs
            .get("act5_logits")
            .ok_or_else(|| CombatError::InferenceFailed(format!("{tag} 输出缺少 act5_logits")))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 act5_logits 失败: {e}")))?;
        let (slot_shape, slot_slice) = outputs
            .get("slot_logits")
            .ok_or_else(|| CombatError::InferenceFailed(format!("{tag} 输出缺少 slot_logits")))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 slot_logits 失败: {e}")))?;
        let (td_shape, td_slice) = outputs
            .get("td_logits")
            .ok_or_else(|| CombatError::InferenceFailed(format!("{tag} 输出缺少 td_logits")))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 td_logits 失败: {e}")))?;
        let (mem_shape, mem_slice) = outputs
            .get("h_out")
            .ok_or_else(|| CombatError::InferenceFailed(format!("{tag} 输出缺少 h_out")))?
            .try_extract_tensor::<f32>()
            .map_err(|e| CombatError::InferenceFailed(format!("读取 h_out 失败: {e}")))?;

        let expected_td_dim = (hw * V7_DIRS) as i64;
        if act5_shape.len() != 2 || act5_shape[0] != 1 || act5_shape[1] != V7_ACT5_CLASSES as i64 {
            return Err(CombatError::InferenceFailed(format!(
                "{tag} act5_logits 形状应为 [1, {V7_ACT5_CLASSES}]，实际: {act5_shape}"
            )));
        }
        if slot_shape.len() != 2 || slot_shape[0] != 1 || slot_shape[1] != V12_SQUAD_SLOTS as i64 {
            return Err(CombatError::InferenceFailed(format!(
                "{tag} slot_logits 形状应为 [1, {V12_SQUAD_SLOTS}]，实际: {slot_shape}"
            )));
        }
        if td_shape.len() != 2 || td_shape[0] != 1 || td_shape[1] != expected_td_dim {
            return Err(CombatError::InferenceFailed(format!(
                "{tag} td_logits 形状应为 [1, {expected_td_dim}]，实际: {td_shape}"
            )));
        }
        if mem_shape.len() != 3
            || mem_shape[0] != V7_MEM_BATCH as i64
            || mem_shape[1] != V11_MEM_SLOTS as i64
            || mem_shape[2] != self.mem_dim as i64
        {
            return Err(CombatError::InferenceFailed(format!(
                "{tag} h_out 形状应为 [1, {V11_MEM_SLOTS}, {}]，实际: {mem_shape}",
                self.mem_dim
            )));
        }

        let v_obs = if self.has_v_obs {
            let (_, mean_slice) = outputs
                .get(V11_OPTIONAL_VOBS_OUTPUTS[0])
                .ok_or_else(|| CombatError::InferenceFailed(format!("{tag} 输出缺少 v_obs_mean")))?
                .try_extract_tensor::<f32>()
                .map_err(|e| CombatError::InferenceFailed(format!("读取 v_obs_mean 失败: {e}")))?;
            let (_, std_slice) = outputs
                .get(V11_OPTIONAL_VOBS_OUTPUTS[1])
                .ok_or_else(|| CombatError::InferenceFailed(format!("{tag} 输出缺少 v_obs_std")))?
                .try_extract_tensor::<f32>()
                .map_err(|e| CombatError::InferenceFailed(format!("读取 v_obs_std 失败: {e}")))?;
            if mean_slice.len() != 1 || std_slice.len() != 1 {
                return Err(CombatError::InferenceFailed(format!(
                    "{tag} v_obs 输出应为单元素，实际: mean={}, std={}",
                    mean_slice.len(),
                    std_slice.len()
                )));
            }
            let (m, s) = (mean_slice[0], std_slice[0]);
            if !m.is_finite() || !s.is_finite() {
                return Err(CombatError::InferenceFailed(format!(
                    "{tag} v_obs 输出包含 NaN/Inf: ({m}, {s})"
                )));
            }
            Some((m, s))
        } else {
            None
        };

        let latency_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let decode_grid = GridSpec::with_dimensions(batch.rows, batch.cols);
        let out = decode_combat_outputs(
            act5_slice,
            slot_slice,
            td_slice,
            mem_slice,
            expected_mem_len,
            &decode_grid,
            &obs.dock,
            latency_ms,
            v_obs,
        )?;

        if let CombatIntent::Deploy { row, col, .. } = out.intent {
            if row >= obs.grid.rows || col >= obs.grid.cols {
                return Err(CombatError::InferenceFailed(format!(
                    "{tag} 解码部署格 ({row}, {col}) 落入关卡({}x{})外围 padding 区",
                    obs.grid.rows, obs.grid.cols
                )));
            }
        }

        if peek {
            self.pending_h_out = Some(mem_slice.to_vec());
        } else {
            self.h_mem.copy_from_slice(mem_slice);
        }
        Ok(out)
    }
}

impl CombatBackend for OrtCombatBackend {
    fn name(&self) -> &str {
        &self.backend_name
    }

    fn model_ready(&self) -> bool {
        true
    }

    fn model_version(&self) -> CombatModelVersion {
        self.version
    }

    fn policy_step_interval_ms(&self) -> u64 {
        match self.version {
            CombatModelVersion::V7 => 0,
            CombatModelVersion::V11 => V11_POLICY_STEP_MS,
            CombatModelVersion::V12 => V12_POLICY_STEP_MS,
            CombatModelVersion::V13 => V13_POLICY_STEP_MS,
        }
    }

    fn reset_memory(&mut self) {
        self.h_mem.fill(0.0);
        self.pending_h_out = None;
    }

    fn infer(&mut self, obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
        let t0 = Instant::now();
        obs.grid.validate()?;
        obs.dock.validate()?;
        match self.version {
            CombatModelVersion::V7 => self.infer_v7(obs, t0, false),
            CombatModelVersion::V11 => self.infer_v11(obs, t0, false),
            CombatModelVersion::V12 => self.infer_v12_or_v13(obs, t0, false, false),
            CombatModelVersion::V13 => self.infer_v12_or_v13(obs, t0, true, false),
        }
    }

    fn step_peek(&mut self, obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
        let t0 = Instant::now();
        obs.grid.validate()?;
        obs.dock.validate()?;
        match self.version {
            CombatModelVersion::V7 => self.infer_v7(obs, t0, true),
            CombatModelVersion::V11 => self.infer_v11(obs, t0, true),
            CombatModelVersion::V12 => self.infer_v12_or_v13(obs, t0, false, true),
            CombatModelVersion::V13 => self.infer_v12_or_v13(obs, t0, true, true),
        }
    }

    fn commit_peek(&mut self) {
        if let Some(next_h) = self.pending_h_out.take() {
            if next_h.len() == self.h_mem.len() {
                self.h_mem = next_h;
            }
        }
    }

    fn discard_peek(&mut self) {
        self.pending_h_out = None;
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
            v11_batch: None,
            v12_batch: None,
            v13_batch: None,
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
            v11_batch: None,
            v12_batch: None,
            v13_batch: None,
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
            v11_batch: None,
            v12_batch: None,
            v13_batch: None,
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
            v11_batch: None,
            v12_batch: None,
            v13_batch: None,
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

    #[test]
    fn quant_dir_bias_u8_handles_boundaries_rounding_and_non_finite() {
        assert_eq!(quant_dir_bias_u8(0.0), 0);
        assert_eq!(quant_dir_bias_u8(-1.5), 0);
        assert_eq!(quant_dir_bias_u8(f32::NAN), 0);
        assert_eq!(quant_dir_bias_u8(f32::NEG_INFINITY), 0);
        assert_eq!(quant_dir_bias_u8(f32::INFINITY), 0);
        assert_eq!(quant_dir_bias_u8(1.0), 64);
        assert_eq!(quant_dir_bias_u8(0.5), 32);
        assert_eq!(quant_dir_bias_u8(0.25), 16);
        assert_eq!(quant_dir_bias_u8(3.5), 224);
        assert_eq!(quant_dir_bias_u8(4.0), 255);
        assert_eq!(quant_dir_bias_u8(10.0), 255);
    }

    #[test]
    fn v11_tensor_batch_validates_all_13_observation_tensors_finiteness_and_tile_bounds() {
        let mut batch = V11TensorBatch::zeros(10, 14).unwrap();
        assert_eq!(batch.grid.len(), V11_GRID_CHANNELS * 140);
        assert_eq!(batch.squad.len(), 8 * V11_SQUAD_FEAT);
        assert_eq!(batch.glob.len(), V11_GLOB_FEAT);
        assert_eq!(batch.entities.len(), 8 * V11_ENTITY_FEAT);
        assert_eq!(batch.squad_tiles.len(), 8);
        assert_eq!(batch.dir_bias_u8.len(), 8 * 140 * 4 * V11_DIR_BIAS_FEAT);
        assert_eq!(batch.pair_bias.len(), 140 * 140 * V11_PAIR_BIAS_CH);
        assert!(batch.validate(10, 14).is_ok());
        assert!(batch.validate_for_stage(7, 11).is_ok());
        assert!(batch.validate_for_stage(11, 14).is_err());

        batch.pair_bias[99] = f32::INFINITY;
        assert!(matches!(
            batch.validate(10, 14),
            Err(CombatError::InferenceFailed(_))
        ));

        let mut bad_tile = V11TensorBatch::zeros(10, 14).unwrap();
        bad_tile.squad_tiles[0] = 140;
        assert!(matches!(
            bad_tile.validate(10, 14),
            Err(CombatError::InferenceFailed(_))
        ));

        let mut bad_dir = V11TensorBatch::zeros(10, 14).unwrap();
        bad_dir.dir_bias_u8.pop();
        assert!(matches!(
            bad_dir.validate(10, 14),
            Err(CombatError::InferenceFailed(_))
        ));
    }

    #[test]
    fn decode_combat_outputs_supports_dynamic_v11_memory_and_optional_v_obs() {
        let grid = GridSpec::with_dimensions(10, 14);
        let dock = DockSpec::default();
        let act5 = [-1.0f32, 3.0, -2.0, -2.0, -2.0];
        let mut slot_logits = vec![0.0f32; V7_SQUAD_SLOTS];
        slot_logits[5] = 4.0;
        let mut td_logits = vec![0.0f32; 10 * 14 * 4];
        td_logits[(4 * 14 + 3) * 4 + 2] = 6.0; // (4, 3) Down

        for mem_dim in [V11_MEM_DIM_FULL, V11_MEM_DIM_MINI] {
            let h_out = vec![0.1f32; V11_MEM_SLOTS * mem_dim];
            let out = decode_combat_outputs(
                &act5,
                &slot_logits,
                &td_logits,
                &h_out,
                V11_MEM_SLOTS * mem_dim,
                &grid,
                &dock,
                12.5,
                Some((0.72, 0.14)),
            )
            .unwrap();
            assert_eq!(
                out.intent,
                CombatIntent::Deploy {
                    slot: 5,
                    row: 4,
                    col: 3,
                    dir: CombatDirection::Down,
                }
            );
            assert_eq!(out.v_obs, Some((0.72, 0.14)));
        }

        // 非有限 v_obs 必须拒绝
        let h_out = vec![0.0f32; V11_MEM_SLOTS * V11_MEM_DIM_FULL];
        assert!(matches!(
            decode_combat_outputs(
                &act5,
                &slot_logits,
                &td_logits,
                &h_out,
                h_out.len(),
                &grid,
                &dock,
                5.0,
                Some((f32::NAN, 0.1)),
            ),
            Err(CombatError::InferenceFailed(_))
        ));
    }

    #[test]
    fn onnx_io_contract_auto_detects_v7_and_v11_and_rejects_malformed_dir_bias_or_partial_vobs() {
        use ort::value::{Shape, SymbolicDimensions};

        let tensor = |ty: TensorElementType, dims: &[i64]| ValueType::Tensor {
            ty,
            shape: Shape::new(dims.iter().copied()),
            dimension_symbols: SymbolicDimensions::empty(dims.len()),
        };

        let make_v11_inputs = |dir_bias_ty: TensorElementType, dir_bias_dims: &[i64], d_model: i64| {
            vec![
                ("grid", tensor(TensorElementType::Float32, &[1, 38, 10, 14])),
                ("squad", tensor(TensorElementType::Float32, &[1, 8, 59])),
                ("glob", tensor(TensorElementType::Float32, &[1, 27])),
                ("entities", tensor(TensorElementType::Float32, &[1, 8, 18])),
                ("entity_tiles", tensor(TensorElementType::Int16, &[1, 8])),
                ("events", tensor(TensorElementType::Float32, &[1, 64, 15])),
                ("event_tiles", tensor(TensorElementType::Int16, &[1, 64])),
                ("squad_tiles", tensor(TensorElementType::Int16, &[1, 8])),
                ("mask_type", tensor(TensorElementType::Float32, &[1, 4])),
                ("mask_slot", tensor(TensorElementType::Float32, &[1, 4, 8])),
                ("mask_tile", tensor(TensorElementType::Float32, &[1, 8, 140])),
                ("dir_bias", tensor(dir_bias_ty, dir_bias_dims)),
                ("h_in", tensor(TensorElementType::Float32, &[1, 16, d_model])),
                ("pair_bias", tensor(TensorElementType::Float32, &[1, 140, 140, 4])),
            ]
        };
        let make_v11_outputs = |d_model: i64, with_mean: bool, with_std: bool| {
            let mut v = vec![
                ("act5_logits", tensor(TensorElementType::Float32, &[1, 5])),
                ("slot_logits", tensor(TensorElementType::Float32, &[1, 8])),
                ("td_logits", tensor(TensorElementType::Float32, &[1, 560])),
                ("h_out", tensor(TensorElementType::Float32, &[1, 16, d_model])),
            ];
            if with_mean {
                v.push(("v_obs_mean", tensor(TensorElementType::Float32, &[1])));
            }
            if with_std {
                v.push(("v_obs_std", tensor(TensorElementType::Float32, &[1])));
            }
            v
        };

        // 1) V11 Full (d_model=448) 带成对 v_obs 通过
        let ins_full = make_v11_inputs(TensorElementType::Uint8, &[1, 8, 140, 4, 12], 448);
        let outs_full = make_v11_outputs(448, true, true);
        let in_p: Vec<_> = ins_full.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let out_p: Vec<_> = outs_full.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let c_full = validate_onnx_io_contract(&in_p, &out_p).unwrap();
        assert_eq!(c_full.version, CombatModelVersion::V11);
        assert_eq!(c_full.mem_dim, 448);
        assert!(c_full.has_v_obs);

        // 2) V11 Mini (d_model=224) 不带 v_obs 通过
        let ins_mini = make_v11_inputs(TensorElementType::Uint8, &[1, 8, 140, 4, 12], 224);
        let outs_mini = make_v11_outputs(224, false, false);
        let in_p: Vec<_> = ins_mini.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let out_p: Vec<_> = outs_mini.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let c_mini = validate_onnx_io_contract(&in_p, &out_p).unwrap();
        assert_eq!(c_mini.version, CombatModelVersion::V11);
        assert_eq!(c_mini.mem_dim, 224);
        assert!(!c_mini.has_v_obs);

        // 3) 4D dir_bias 必须以 ModelLoadFailed 拒绝
        let ins_4d = make_v11_inputs(TensorElementType::Uint8, &[8, 140, 4, 12], 448);
        let in_p: Vec<_> = ins_4d.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let out_p: Vec<_> = outs_full.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        assert!(matches!(
            validate_onnx_io_contract(&in_p, &out_p),
            Err(CombatError::ModelLoadFailed(_))
        ));

        // 4) Float32 dir_bias 必须以 ModelLoadFailed 拒绝
        let ins_f32 = make_v11_inputs(TensorElementType::Float32, &[1, 8, 140, 4, 12], 448);
        let in_p: Vec<_> = ins_f32.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        assert!(matches!(
            validate_onnx_io_contract(&in_p, &out_p),
            Err(CombatError::ModelLoadFailed(_))
        ));

        // 5) 仅导出 v_obs_mean 缺 v_obs_std 必须以 ModelLoadFailed 拒绝
        let outs_half = make_v11_outputs(448, true, false);
        let in_p: Vec<_> = ins_full.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let out_p: Vec<_> = outs_half.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        assert!(matches!(
            validate_onnx_io_contract(&in_p, &out_p),
            Err(CombatError::ModelLoadFailed(_))
        ));

        // 6) 拒绝额外未知输入、超大 d_model (> 4096) 与非 Float32 动作输出
        let mut ins_extra = ins_full.clone();
        ins_extra.push(("unexpected_input", tensor(TensorElementType::Float32, &[1])));
        let in_p: Vec<_> = ins_extra.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let out_p: Vec<_> = outs_full.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        assert!(matches!(
            validate_onnx_io_contract(&in_p, &out_p),
            Err(CombatError::ModelLoadFailed(_))
        ));

        let ins_huge_mem = make_v11_inputs(TensorElementType::Uint8, &[1, 8, 140, 4, 12], 8192);
        let outs_huge_mem = make_v11_outputs(8192, false, false);
        let in_p: Vec<_> = ins_huge_mem.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let out_p: Vec<_> = outs_huge_mem.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        assert!(matches!(
            validate_onnx_io_contract(&in_p, &out_p),
            Err(CombatError::ModelLoadFailed(_))
        ));

        // 7) V7 12 输入自动识别为 CombatModelVersion::V7 (mem_dim=384)
        let v7_ins: Vec<(&str, ValueType)> = V7_REQUIRED_INPUTS
            .iter()
            .map(|&n| (n, tensor(TensorElementType::Float32, &[1])))
            .collect();
        let v7_outs: Vec<(&str, ValueType)> = vec![
            ("act5_logits", tensor(TensorElementType::Float32, &[1, 5])),
            ("slot_logits", tensor(TensorElementType::Float32, &[1, 8])),
            ("td_logits", tensor(TensorElementType::Float32, &[1, 560])),
            ("h_out", tensor(TensorElementType::Float32, &[1, 16, 384])),
        ];
        let in_p: Vec<_> = v7_ins.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let out_p: Vec<_> = v7_outs.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let c_v7 = validate_onnx_io_contract(&in_p, &out_p).unwrap();
        assert_eq!(c_v7.version, CombatModelVersion::V7);
        assert_eq!(c_v7.mem_dim, V7_MEM_DIM);
        assert!(!c_v7.has_v_obs);

        // 8) V12 15 输入（含 range_grid u8 [1,12,2,9,11]、12 槽、74D squad、36D glob、16 实体）自动识别为 V12
        let make_v12_inputs = |rg_ty: TensorElementType, d_model: i64| {
            vec![
                ("grid", tensor(TensorElementType::Float32, &[1, 38, 10, 14])),
                ("squad", tensor(TensorElementType::Float32, &[1, 12, 74])),
                ("glob", tensor(TensorElementType::Float32, &[1, 36])),
                ("entities", tensor(TensorElementType::Float32, &[1, 16, 18])),
                ("entity_tiles", tensor(TensorElementType::Int16, &[1, 16])),
                ("events", tensor(TensorElementType::Float32, &[1, 64, 15])),
                ("event_tiles", tensor(TensorElementType::Int16, &[1, 64])),
                ("squad_tiles", tensor(TensorElementType::Int16, &[1, 12])),
                ("range_grid", tensor(rg_ty, &[1, 12, 2, 9, 11])),
                ("mask_type", tensor(TensorElementType::Float32, &[1, 4])),
                ("mask_slot", tensor(TensorElementType::Float32, &[1, 4, 12])),
                ("mask_tile", tensor(TensorElementType::Float32, &[1, 12, 140])),
                ("dir_bias", tensor(TensorElementType::Uint8, &[1, 12, 140, 4, 12])),
                ("pair_bias", tensor(TensorElementType::Float32, &[1, 140, 140, 4])),
                ("h_in", tensor(TensorElementType::Float32, &[1, 16, d_model])),
            ]
        };
        let v12_outs = vec![
            ("act5_logits", tensor(TensorElementType::Float32, &[1, 5])),
            ("slot_logits", tensor(TensorElementType::Float32, &[1, 12])),
            ("td_logits", tensor(TensorElementType::Float32, &[1, 560])),
            ("h_out", tensor(TensorElementType::Float32, &[1, 16, 448])),
            ("v_obs_mean", tensor(TensorElementType::Float32, &[1])),
            ("v_obs_std", tensor(TensorElementType::Float32, &[1])),
        ];
        let v12_ins = make_v12_inputs(TensorElementType::Uint8, 448);
        let in_p: Vec<_> = v12_ins.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let out_p: Vec<_> = v12_outs.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let c_v12 = validate_onnx_io_contract(&in_p, &out_p).unwrap();
        assert_eq!(c_v12.version, CombatModelVersion::V12);
        assert_eq!(c_v12.mem_dim, 448);
        assert!(c_v12.has_v_obs);

        // range_grid 非 Uint8 必须拒绝
        let v12_bad_rg = make_v12_inputs(TensorElementType::Float32, 448);
        let in_p: Vec<_> = v12_bad_rg.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        assert!(matches!(
            validate_onnx_io_contract(&in_p, &out_p),
            Err(CombatError::ModelLoadFailed(_))
        ));
    }

    #[test]
    fn v12_tensor_batch_and_12_slot_decode_work_end_to_end() {
        let mut batch = V12TensorBatch::zeros(10, 14).unwrap();
        assert_eq!(batch.squad.len(), 12 * 74);
        assert_eq!(batch.glob.len(), 36);
        assert_eq!(batch.entities.len(), 16 * 18);
        assert_eq!(batch.range_grid_u8.len(), 12 * 2 * 9 * 11);
        assert_eq!(batch.dir_bias_u8.len(), 12 * 140 * 4 * 12);
        assert!(batch.validate_for_stage(6, 9).is_ok());

        batch.range_grid_u8.pop();
        assert!(matches!(
            batch.validate(10, 14),
            Err(CombatError::InferenceFailed(_))
        ));

        // 解码 12 槽 slot_logits：即便 DockSpec.slot_count 默认为 8，V12 仍可正确选出槽位 10
        let grid = GridSpec::with_dimensions(10, 14);
        let dock = DockSpec::default();
        assert_eq!(dock.slot_count, 8);
        let act5 = [-2.0f32, 5.0, -2.0, -2.0, -2.0];
        let mut slot_logits = vec![-1.0f32; V12_SQUAD_SLOTS];
        slot_logits[10] = 6.0;
        let mut td_logits = vec![0.0f32; 10 * 14 * 4];
        td_logits[(2 * 14 + 3) * 4 + 1] = 7.0;
        let h_out = vec![0.0f32; V11_MEM_SLOTS * V11_MEM_DIM_FULL];
        let out = decode_combat_outputs(
            &act5,
            &slot_logits,
            &td_logits,
            &h_out,
            h_out.len(),
            &grid,
            &dock,
            11.0,
            Some((0.85, 0.12)),
        )
        .unwrap();
        assert_eq!(
            out.intent,
            CombatIntent::Deploy {
                slot: 10,
                row: 2,
                col: 3,
                dir: CombatDirection::Right,
            }
        );
        assert_eq!(out.v_obs, Some((0.85, 0.12)));
    }

    #[test]
    fn onnx_io_contract_auto_detects_v13_48ch_deltanet_2048_and_rejects_bad_grid_ch() {
        use ort::value::{Shape, SymbolicDimensions};

        let tensor = |ty: TensorElementType, dims: &[i64]| ValueType::Tensor {
            ty,
            shape: Shape::new(dims.iter().copied()),
            dimension_symbols: SymbolicDimensions::empty(dims.len()),
        };

        let make_v13_inputs = |grid_ch: i64, mem_dim: i64| {
            vec![
                ("grid", tensor(TensorElementType::Float32, &[1, grid_ch, 10, 14])),
                ("squad", tensor(TensorElementType::Float32, &[1, 12, 74])),
                ("glob", tensor(TensorElementType::Float32, &[1, 36])),
                ("entities", tensor(TensorElementType::Float32, &[1, 16, 18])),
                ("entity_tiles", tensor(TensorElementType::Int16, &[1, 16])),
                ("events", tensor(TensorElementType::Float32, &[1, 64, 15])),
                ("event_tiles", tensor(TensorElementType::Int16, &[1, 64])),
                ("squad_tiles", tensor(TensorElementType::Int16, &[1, 12])),
                ("range_grid", tensor(TensorElementType::Uint8, &[1, 12, 2, 9, 11])),
                ("mask_type", tensor(TensorElementType::Float32, &[1, 4])),
                ("mask_slot", tensor(TensorElementType::Float32, &[1, 4, 12])),
                ("mask_tile", tensor(TensorElementType::Float32, &[1, 12, 140])),
                ("dir_bias", tensor(TensorElementType::Uint8, &[1, 12, 140, 4, 12])),
                ("pair_bias", tensor(TensorElementType::Float32, &[1, 140, 140, 4])),
                ("h_in", tensor(TensorElementType::Float32, &[1, 16, mem_dim])),
            ]
        };
        let make_v13_outputs = |mem_dim: i64, with_vobs: bool| {
            let mut v = vec![
                ("act5_logits", tensor(TensorElementType::Float32, &[1, 5])),
                ("slot_logits", tensor(TensorElementType::Float32, &[1, 12])),
                ("td_logits", tensor(TensorElementType::Float32, &[1, 560])),
                ("h_out", tensor(TensorElementType::Float32, &[1, 16, mem_dim])),
            ];
            if with_vobs {
                v.push(("v_obs_mean", tensor(TensorElementType::Float32, &[1])));
                v.push(("v_obs_std", tensor(TensorElementType::Float32, &[1])));
            }
            v
        };

        // 1) V13 Full DeltaNet (48ch grid, mem_dim=2048, v_obs=true)
        let ins = make_v13_inputs(48, 2048);
        let outs = make_v13_outputs(2048, true);
        let in_p: Vec<_> = ins.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let out_p: Vec<_> = outs.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let c = validate_onnx_io_contract(&in_p, &out_p).unwrap();
        assert_eq!(c.version, CombatModelVersion::V13);
        assert_eq!(c.version.max_squad_slots(), 12);
        assert_eq!(c.mem_dim, 2048);
        assert!(c.has_v_obs);

        // 2) V13 Mini DeltaNet (48ch grid, mem_dim=576, v_obs=false)
        let ins_m = make_v13_inputs(48, 576);
        let outs_m = make_v13_outputs(576, false);
        let in_p: Vec<_> = ins_m.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let out_p: Vec<_> = outs_m.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let c_m = validate_onnx_io_contract(&in_p, &out_p).unwrap();
        assert_eq!(c_m.version, CombatModelVersion::V13);
        assert_eq!(c_m.mem_dim, 576);
        assert!(!c_m.has_v_obs);

        // 3) 非法 grid 通道数（如 40）必须以 ModelLoadFailed 拒绝
        let ins_bad = make_v13_inputs(40, 2048);
        let in_p: Vec<_> = ins_bad.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        let out_p: Vec<_> = outs.iter().map(|(n, d)| PortDesc { name: n, dtype: d }).collect();
        assert!(matches!(
            validate_onnx_io_contract(&in_p, &out_p),
            Err(CombatError::ModelLoadFailed(_))
        ));

        // 4) V13 48-ch TensorBatch 校验与 V12 38-ch 互不混淆
        let v13_b = V13TensorBatch::zeros_v13(10, 14).unwrap();
        assert_eq!(v13_b.grid.len(), V13_GRID_CHANNELS * V7_TILES_PAD);
        assert!(v13_b.validate_for_stage_channels(7, 11, V13_GRID_CHANNELS).is_ok());
        assert!(matches!(
            v13_b.validate_for_stage_channels(7, 11, V11_GRID_CHANNELS),
            Err(CombatError::InferenceFailed(_))
        ));
    }

    #[test]
    #[ignore = "需设置 ORT_DYLIB_PATH 与 MOWER_V13_TEST_ONNX 指向真实 V13 ONNX 权重"]
    fn ort_v13_live_smoke() {
        let ort_path = std::env::var("ORT_DYLIB_PATH").expect("ORT_DYLIB_PATH must be set");
        let model_path =
            std::env::var("MOWER_V13_TEST_ONNX").expect("MOWER_V13_TEST_ONNX must be set");

        let mut backend = OrtCombatBackend::new(&ort_path, &model_path)
            .expect("OrtCombatBackend::new 应成功加载真实 V13 ONNX");
        assert_eq!(backend.version(), CombatModelVersion::V13);
        assert_eq!(backend.max_squad_slots(), 12);
        assert_eq!(backend.policy_step_interval_ms(), V13_POLICY_STEP_MS);
        assert!(
            backend.name().starts_with("ort-v13(d"),
            "unexpected backend_name: {}",
            backend.name()
        );
        assert_eq!(backend.h_mem().len(), V11_MEM_SLOTS * backend.mem_dim());

        // 构造一个带真实地形掩码的 48 通道 V13 观测批并连续步进 2 帧，验证真实推理延迟、非 NaN 与 DeltaNet 状态更新
        let mut batch = V13TensorBatch::zeros_v13(10, 14).unwrap();
        for r in 0..7usize {
            for c in 0..11usize {
                let p = r * 14 + c;
                batch.grid[0 * 140 + p] = 1.0; // valid tile
                batch.grid[1 * 140 + p] = 1.0; // buildable melee
                batch.grid[5 * 140 + p] = 1.0; // ground path
                batch.grid[38 * 140 + p] = 0.8; // route_intel ch0
                batch.grid[39 * 140 + p] = 0.3; // high_def_ratio
                batch.mask_tile[0 * 140 + p] = 1.0;
            }
        }
        batch.mask_type[0] = 1.0;
        batch.mask_slot[0] = 1.0;
        batch.glob[0] = 0.25;
        batch.glob[1] = 1.0;
        batch.glob[2] = 1.0;
        batch.glob[6] = 1.0;
        batch.glob[11] = 77.0 / 140.0;
        batch.glob[19] = 1.0;

        let rgba = vec![128u8; 640 * 360 * 4];
        let layout = ScreenLayout::new(640, 360).unwrap();
        let grid = GridSpec::with_dimensions(7, 11);
        let dock = DockSpec::default();
        let obs = CombatFrameObs {
            rgba: &rgba,
            width: 640,
            height: 360,
            stride_bytes: 0,
            timestamp_ms: 1000,
            external_danger: false,
            layout,
            grid,
            dock,
            v7_batch: None,
            v11_batch: None,
            v12_batch: None,
            v13_batch: Some(&batch),
        };

        let out1 = backend.infer(&obs).expect("V13 step 1 推理应成功");
        assert!(out1.confidence.is_finite() && (0.0..=1.0).contains(&out1.confidence));
        assert!(
            backend.h_mem().iter().any(|&v| v.abs() > 1e-7),
            "DeltaNet h_mem 应在推理后更新为非零"
        );
        let out2 = backend.infer(&obs).expect("V13 step 2 推理应成功");
        assert!(out2.confidence.is_finite() && (0.0..=1.0).contains(&out2.confidence));

        println!(
            "ort_v13_live_smoke OK: name={} mem_dim={} v_obs={:?} step1={:.2}ms ({:?}) step2={:.2}ms ({:?})",
            backend.name(),
            backend.mem_dim(),
            out2.v_obs,
            out1.latency_ms,
            out1.intent,
            out2.latency_ms,
            out2.intent
        );

        backend.reset_memory();
        assert!(backend.h_mem().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn decode_combat_outputs_computes_shannon_entropies_accurately() {
        let grid = GridSpec::with_dimensions(2, 2);
        let dock = DockSpec::default();
        let h_out = vec![0.0f32; V7_MEM_LEN];

        // 1) 完全均匀 logits -> 最大熵 ln(N)
        let uniform_act5 = [0.0f32; V7_ACT5_CLASSES];
        let uniform_slot = [0.0f32; V7_SQUAD_SLOTS];
        let uniform_td = [0.0f32; 2 * 2 * V7_DIRS];
        let out_u = decode_combat_outputs(
            &uniform_act5,
            &uniform_slot,
            &uniform_td,
            &h_out,
            V7_MEM_LEN,
            &grid,
            &dock,
            1.0,
            None,
        )
        .unwrap();
        assert!((out_u.h_act5 - (V7_ACT5_CLASSES as f32).ln()).abs() < 1e-4);
        assert!((out_u.h_slot - (V7_SQUAD_SLOTS as f32).ln()).abs() < 1e-4);
        assert!((out_u.h_td - (16.0f32).ln()).abs() < 1e-4);

        // 2) 确定性尖峰 + 大负值屏蔽项 -> 熵趋近 0.0，绝不 NaN
        let mut sharp_act5 = [-1e9f32; V7_ACT5_CLASSES];
        sharp_act5[1] = 10.0;
        let mut sharp_slot = [-1e9f32; V7_SQUAD_SLOTS];
        sharp_slot[0] = 5.0;
        sharp_slot[1] = 5.0; // 两项等概 -> ln(2)
        let mut sharp_td = [-1e9f32; 16];
        sharp_td[3] = 8.0;
        let out_s = decode_combat_outputs(
            &sharp_act5,
            &sharp_slot,
            &sharp_td,
            &h_out,
            V7_MEM_LEN,
            &grid,
            &dock,
            1.0,
            None,
        )
        .unwrap();
        assert!(out_s.h_act5 < 1e-5 && out_s.h_act5 >= 0.0);
        assert!((out_s.h_slot - 2.0f32.ln()).abs() < 1e-4);
        assert!(out_s.h_td < 1e-5 && out_s.h_td >= 0.0);
    }
}
