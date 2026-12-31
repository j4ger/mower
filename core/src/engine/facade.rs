//! 除草机 v2 统一 UniFFI 门面（`MowerEngine`，ADR-0006）。
//!
//! 为什么收敛为单一 FFI 门面对象：
//! - 进程内仅加载 1 次 `MowerUIEncoder` 与 1 次 `PP-OCRv4`（托管在独立 `OcrWorker` 后台线程），
//!   热改 `DailyPlan` 只需重建纯 Rust `PipelineEngine`，免去重初始化 ONNX Session；
//! - `on_frame` 主循环永不因 `det+rec` 阻塞：每帧只跑 `FrameDiff`（<0.05ms）+ `UiEncoder`（~13ms）
//!   + `TemporalSmoother`（普通屏 2-of-3 / 高危 1 帧零延迟），OCR 由后台线程异步回填并按 `screen_epoch` 防过期；
//! - `EngineTick` 作为 Kotlin 唯一真相源：同时携带 `cancel_pending`、`status_glyph`、`notify_changed`、
//!   任务进度 `reports` 与非阻塞关注项 `attentions`。

use std::sync::{Arc, Mutex};

use crate::combat::estimator::compute_dhash_rgba;
use crate::combat::types::NormRect;
use crate::engine::event_log::{EventLog, LogEntry};
use crate::engine::nav::ScreenGraph;
use crate::engine::pipeline::PipelineEngine;
use crate::engine::safety::{ActionGuard, SafetyPreGate};
use crate::engine::task::{DailyPlan, TaskReport};
use crate::engine::world::{AccountLedger, AttentionItem, OcrResultKind, UiFlags, WorldState};
use crate::perception::motion::FrameDiff;
use crate::perception::ocr::OcrEngine;
use crate::perception::ocr_worker::{OcrJobKind, OcrWorker};
use crate::perception::probes::extract_local_probes;
use crate::perception::smoother::TemporalSmoother;
use crate::perception::ui_encoder::UiEncoder;
use crate::tasks::build_tasks;
use crate::types::{FrameRateMode, StopReason};
use crate::Action;

#[derive(uniffi::Error, Debug)]
pub enum EngineError {
    InvalidPlan(String),
    ModelInitFailed(String),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineError::InvalidPlan(m) => write!(f, "日常计划 JSON 无效: {m}"),
            EngineError::ModelInitFailed(m) => write!(f, "感知模型初始化失败: {m}"),
        }
    }
}

/// 带业务标签的归一化 OCR 区域 `[x0, y0, x1, y1]`（供单帧批量 OCR 与编队视觉探针共用）。
#[derive(uniffi::Record, Clone, Debug, PartialEq)]
pub struct NamedOcrRoi {
    pub tag: String,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

/// 批量 OCR 中单个标签区域对应的文本识别结果。
#[derive(uniffi::Record, Clone, Debug, PartialEq)]
pub struct OcrTaggedLine {
    pub tag: String,
    pub text: String,
    pub score: f32,
}

/// 异步单帧多 ROI 批量 OCR 回传结果包（严格绑定 `screen_epoch` 与采图时间戳 `captured_at_ms`）。
#[derive(uniffi::Record, Clone, Debug, PartialEq)]
pub struct OcrBatchResult {
    pub key: String,
    pub screen_epoch: u64,
    pub captured_at_ms: u64,
    pub lines: Vec<OcrTaggedLine>,
}

/// 编队界面单张干员槽位卡片的轻量像素视觉探针输出。
#[derive(uniffi::Record, Clone, Debug, PartialEq)]
pub struct SquadCardVisualProbe {
    pub index: u8,
    pub occupied: bool,
    pub portrait_dhash: u64,
    pub elite_tier: u8,
    pub portrait_r: u8,
    pub portrait_g: u8,
    pub portrait_b: u8,
    pub class_r: u8,
    pub class_g: u8,
    pub class_b: u8,
}

/// 每帧跨 FFI 回传给 Kotlin 的单一真相源状态包。
#[derive(uniffi::Record, Clone, Debug)]
pub struct EngineTick {
    pub action: Action,
    pub note: String,
    pub screen: Option<String>,
    pub task_id: String,
    pub task_label: String,
    pub task_index: u32,
    pub task_total: u32,
    pub frame_rate: FrameRateMode,
    /// P0 安全信号：要求 Kotlin 立即取消无障碍延迟队列中全部在途手势。
    pub cancel_pending: bool,
    /// 单一真相源状态字（悬浮球与面板共用）：停/待/战/结/完/导/招/商/领/基。
    pub status_glyph: String,
    /// 是否需要刷新常驻通知（消除 4fps 通知栏轰炸）。
    pub notify_changed: bool,
    pub done: bool,
    pub stop: Option<StopReason>,
    pub stop_hint: Option<String>,
    pub reports: Vec<TaskReport>,
    /// 本次运行累积的非阻塞待关注事项（如公招保留的「高级资深干员」槽位）。
    pub attentions: Vec<AttentionItem>,
    /// 当前账本记录的理智值（未校准时为 -1）。
    pub sanity: i64,
}

struct EngineInner {
    motion: FrameDiff,
    smoother: TemporalSmoother,
    world: WorldState,
    pipeline: PipelineEngine,
    event_log: EventLog,
    last_logged_task_index: usize,
    shadow_mode: bool,
    last_notify_key: String,
    /// 已完成待 Kotlin `poll_ocr_batches()` 取走的批量 OCR 结果（避免与 `on_frame` 日常任务回收冲突）。
    pending_ocr_batches: Vec<OcrBatchResult>,
}

impl EngineInner {
    fn from_plan(plan: &DailyPlan, now_ms: u64) -> Self {
        let mut ledger = AccountLedger::default();
        // 若用户在刷理智配置中手动填了初始理智，先写入账本作为 OCR 校准前的初值
        for cfg in &plan.tasks {
            if let crate::engine::task::TaskConfig::FarmSanity {
                enabled: true,
                initial_sanity: Some(s),
                cost_per_round,
                ..
            } = cfg
            {
                ledger.sanity = Some((*s, (*s).max(120)));
                ledger.stage_cost = Some(*cost_per_round);
                break;
            }
        }
        let event_log = EventLog::new(plan.clone(), ledger.clone(), now_ms);
        let tasks = build_tasks(plan);
        let pipeline = PipelineEngine::new(
            tasks,
            ScreenGraph::arknights_default(),
            SafetyPreGate::new(),
            ActionGuard::new(),
            ledger,
        );
        let mut world = WorldState::default();
        world.now_ms = now_ms;
        Self {
            motion: FrameDiff::new(),
            smoother: TemporalSmoother::new(),
            world,
            pipeline,
            event_log,
            last_logged_task_index: 0,
            shadow_mode: plan.shadow_mode,
            last_notify_key: String::new(),
            pending_ocr_batches: Vec::new(),
        }
    }
}

/// 导出给 Kotlin 的 v2 单一核心引擎对象（内部 Mutex 承载可变状态）。
#[derive(uniffi::Object)]
pub struct MowerEngine {
    encoder: UiEncoder,
    ocr_worker: Option<OcrWorker>,
    has_ocr: bool,
    inner: Mutex<EngineInner>,
}

/// 返回默认日常计划 JSON（避免 Kotlin 侧手写漂移）。
#[uniffi::export]
pub fn default_daily_plan_json() -> String {
    serde_json::to_string(&DailyPlan::default()).unwrap_or_else(|_| "{}".into())
}

/// 编队界面单帧轻量视觉探针（纯像素 <0.2ms）：
/// - 对每张干员卡片判定是否非空（区分深灰 `+` 空槽与真实立绘）；
/// - 使用与战斗底栏 Re-ID 完全一致的 `compute_dhash_rgba` 算法提取上中部立绘 64-bit dHash；
/// - 探测左下 LV 圆上方精英化徽标局部亮边密度（保守阈值，杜绝 E0 误报 E2）；
/// - 采样左上职业徽标平均 RGB。
#[uniffi::export]
pub fn probe_squad_cards(
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    card_boxes: Vec<NamedOcrRoi>,
) -> Vec<SquadCardVisualProbe> {
    probe_squad_cards_slice(&rgba, width, height, &card_boxes)
}

fn probe_squad_cards_slice(
    rgba: &[u8],
    width: u32,
    height: u32,
    card_boxes: &[NamedOcrRoi],
) -> Vec<SquadCardVisualProbe> {
    let sw = width as usize;
    let sh = height as usize;
    let stride = sw.saturating_mul(4);
    if sw == 0 || sh == 0 || rgba.len() < stride.saturating_mul(sh) {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(card_boxes.len());
    for (idx, roi) in card_boxes.iter().enumerate() {
        if !roi.x0.is_finite()
            || !roi.y0.is_finite()
            || !roi.x1.is_finite()
            || !roi.y1.is_finite()
        {
            out.push(SquadCardVisualProbe {
                index: idx as u8,
                occupied: false,
                portrait_dhash: 0,
                elite_tier: 0,
                portrait_r: 0,
                portrait_g: 0,
                portrait_b: 0,
                class_r: 0,
                class_g: 0,
                class_b: 0,
            });
            continue;
        }
        let x0 = roi.x0.clamp(0.0, 1.0);
        let y0 = roi.y0.clamp(0.0, 1.0);
        let x1 = roi.x1.clamp(0.0, 1.0);
        let y1 = roi.y1.clamp(0.0, 1.0);
        let bw = x1 - x0;
        let bh = y1 - y0;
        if bw <= 1e-4 || bh <= 1e-4 {
            out.push(SquadCardVisualProbe {
                index: idx as u8,
                occupied: false,
                portrait_dhash: 0,
                elite_tier: 0,
                portrait_r: 0,
                portrait_g: 0,
                portrait_b: 0,
                class_r: 0,
                class_g: 0,
                class_b: 0,
            });
            continue;
        }

        // 1) 上中部立绘框（x: 15%..85%, y: 12%..62%），与战斗底栏截取的人物上半身一致
        let portrait_rect = NormRect {
            x0: x0 + bw * 0.15,
            y0: y0 + bh * 0.12,
            x1: x0 + bw * 0.85,
            y1: y0 + bh * 0.62,
        };
        let (mean_luma, luma_std, mean_chroma) =
            sample_rect_luma_std_chroma(rgba, width, height, stride, portrait_rect, 8);
        // 深灰 `+` 空槽色度极低且亮度方差小；真实立绘具备显著色度或明暗对比度
        let occupied = mean_chroma >= 0.055
            || luma_std >= 0.11
            || (mean_luma >= 0.28 && luma_std >= 0.07);
        let portrait_dhash = if occupied {
            compute_dhash_rgba(rgba, width, height, stride, portrait_rect)
        } else {
            0
        };

        let (portrait_r, portrait_g, portrait_b) = if occupied {
            sample_rect_mean_rgb_u8(rgba, width, height, stride, portrait_rect, 6)
        } else {
            (0, 0, 0)
        };

        // 2) 左下 LV 圆上方精英化徽标探测（x: 4%..34%, y: 54%..72%）：
        //    同时校验亮像素占比与局部亮度梯度边密度，避免纯白衣物误判为 E2 羽翼徽标
        let elite_tier = if occupied {
            let elite_rect = NormRect {
                x0: x0 + bw * 0.04,
                y0: y0 + bh * 0.54,
                x1: x0 + bw * 0.34,
                y1: y0 + bh * 0.72,
            };
            probe_elite_chevron_tier(rgba, width, height, stride, elite_rect)
        } else {
            0
        };

        // 3) 左上角职业徽标均值 RGB（x: 6%..22%, y: 4%..18%）
        let class_rect = NormRect {
            x0: x0 + bw * 0.06,
            y0: y0 + bh * 0.04,
            x1: x0 + bw * 0.22,
            y1: y0 + bh * 0.18,
        };
        let (class_r, class_g, class_b) =
            sample_rect_mean_rgb_u8(rgba, width, height, stride, class_rect, 4);

        out.push(SquadCardVisualProbe {
            index: idx as u8,
            occupied,
            portrait_dhash,
            elite_tier,
            portrait_r,
            portrait_g,
            portrait_b,
            class_r,
            class_g,
            class_b,
        });
    }
    out
}

fn sample_rect_luma_std_chroma(
    rgba: &[u8],
    w: u32,
    h: u32,
    stride: usize,
    rect: NormRect,
    n: usize,
) -> (f32, f32, f32) {
    let sw = w as usize;
    let sh = h as usize;
    let x0 = ((rect.x0 * w as f32).floor() as usize).min(sw.saturating_sub(1));
    let y0 = ((rect.y0 * h as f32).floor() as usize).min(sh.saturating_sub(1));
    let x1 = ((rect.x1 * w as f32).ceil() as usize).clamp(x0 + 1, sw);
    let y1 = ((rect.y1 * h as f32).ceil() as usize).clamp(y0 + 1, sh);
    let span_x = x1 - x0;
    let span_y = y1 - y0;
    let n = n.max(1);

    let mut sum_l = 0.0f32;
    let mut sum_l2 = 0.0f32;
    let mut sum_c = 0.0f32;
    for iy in 0..n {
        let py = (y0 + (iy * span_y + span_y / 2) / n).min(y1 - 1);
        let row_off = py * stride;
        for ix in 0..n {
            let px = (x0 + (ix * span_x + span_x / 2) / n).min(x1 - 1);
            let idx = row_off + px * 4;
            let r = rgba[idx] as f32 * (1.0 / 255.0);
            let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
            let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            let chroma = r.max(g).max(b) - r.min(g).min(b);
            sum_l += luma;
            sum_l2 += luma * luma;
            sum_c += chroma;
        }
    }
    let inv = 1.0 / (n * n) as f32;
    let mean_l = sum_l * inv;
    let var_l = (sum_l2 * inv - mean_l * mean_l).max(0.0);
    (mean_l, var_l.sqrt(), sum_c * inv)
}

fn probe_elite_chevron_tier(
    rgba: &[u8],
    w: u32,
    h: u32,
    stride: usize,
    rect: NormRect,
) -> u8 {
    let sw = w as usize;
    let sh = h as usize;
    let x0 = ((rect.x0 * w as f32).floor() as usize).min(sw.saturating_sub(1));
    let y0 = ((rect.y0 * h as f32).floor() as usize).min(sh.saturating_sub(1));
    let x1 = ((rect.x1 * w as f32).ceil() as usize).clamp(x0 + 1, sw);
    let y1 = ((rect.y1 * h as f32).ceil() as usize).clamp(y0 + 1, sh);
    let span_x = x1 - x0;
    let span_y = y1 - y0;

    const NX: usize = 12;
    const NY: usize = 10;
    let mut lumas = [[0.0f32; NX]; NY];
    let mut bright_px = 0usize;

    for iy in 0..NY {
        let py = (y0 + (iy * span_y + span_y / 2) / NY).min(y1 - 1);
        let row_off = py * stride;
        for ix in 0..NX {
            let px = (x0 + (ix * span_x + span_x / 2) / NX).min(x1 - 1);
            let idx = row_off + px * 4;
            let r = rgba[idx] as f32 * (1.0 / 255.0);
            let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
            let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            let chroma = r.max(g).max(b) - r.min(g).min(b);
            lumas[iy][ix] = luma;
            if luma >= 0.80 && chroma <= 0.14 {
                bright_px += 1;
            }
        }
    }

    let mut edge_px = 0usize;
    for iy in 0..NY {
        for ix in 0..NX {
            let cur = lumas[iy][ix];
            let dx = if ix + 1 < NX {
                (cur - lumas[iy][ix + 1]).abs()
            } else {
                0.0
            };
            let dy = if iy + 1 < NY {
                (cur - lumas[iy + 1][ix]).abs()
            } else {
                0.0
            };
            if (cur >= 0.72 || dx.max(dy) >= 0.30) && dx.max(dy) >= 0.24 {
                edge_px += 1;
            }
        }
    }

    let total = (NX * NY) as f32;
    let bright_ratio = bright_px as f32 / total;
    let edge_ratio = edge_px as f32 / total;
    // 保守阈值：要求纯白低色度亮像素 + 极高局部锐边密度（仅真正金属白徽标触发），避免浅发/白衣误判 E1
    if (0.16..=0.58).contains(&bright_ratio) && edge_ratio >= 0.18 {
        2
    } else if (0.11..=0.42).contains(&bright_ratio) && edge_ratio >= 0.13 {
        1
    } else {
        0
    }
}

fn sample_rect_mean_rgb_u8(
    rgba: &[u8],
    w: u32,
    h: u32,
    stride: usize,
    rect: NormRect,
    n: usize,
) -> (u8, u8, u8) {
    let sw = w as usize;
    let sh = h as usize;
    let x0 = ((rect.x0 * w as f32).floor() as usize).min(sw.saturating_sub(1));
    let y0 = ((rect.y0 * h as f32).floor() as usize).min(sh.saturating_sub(1));
    let x1 = ((rect.x1 * w as f32).ceil() as usize).clamp(x0 + 1, sw);
    let y1 = ((rect.y1 * h as f32).ceil() as usize).clamp(y0 + 1, sh);
    let span_x = x1 - x0;
    let span_y = y1 - y0;
    let n = n.max(1);

    let mut sum_r = 0u32;
    let mut sum_g = 0u32;
    let mut sum_b = 0u32;
    for iy in 0..n {
        let py = (y0 + (iy * span_y + span_y / 2) / n).min(y1 - 1);
        let row_off = py * stride;
        for ix in 0..n {
            let px = (x0 + (ix * span_x + span_x / 2) / n).min(x1 - 1);
            let idx = row_off + px * 4;
            sum_r += rgba[idx] as u32;
            sum_g += rgba[idx + 1] as u32;
            sum_b += rgba[idx + 2] as u32;
        }
    }
    let cnt = (n * n) as u32;
    ((sum_r / cnt) as u8, (sum_g / cnt) as u8, (sum_b / cnt) as u8)
}

#[uniffi::export]
impl MowerEngine {
    #[uniffi::constructor]
    pub fn new(
        ort_lib_path: String,
        ui_model_dir: String,
        ocr_model_dir: Option<String>,
        plan_json: String,
        now_ms: u64,
    ) -> Result<Self, EngineError> {
        let plan: DailyPlan = if plan_json.trim().is_empty() {
            DailyPlan::default()
        } else {
            serde_json::from_str(&plan_json)
                .map_err(|e| EngineError::InvalidPlan(e.to_string()))?
        };
        let encoder = UiEncoder::new(ort_lib_path.clone(), ui_model_dir)
            .map_err(|e| EngineError::ModelInitFailed(e.to_string()))?;
        let ocr_worker = match ocr_model_dir {
            Some(dir) if !dir.is_empty() => match OcrEngine::new(ort_lib_path, dir) {
                Ok(engine) => Some(OcrWorker::new(Arc::new(engine))),
                Err(e) => {
                    eprintln!("mower-core: v2 OCR 初始化失败，降级为仅 UI 模型: {e}");
                    None
                }
            },
            _ => None,
        };
        let has_ocr = ocr_worker.is_some();
        Ok(Self {
            encoder,
            ocr_worker,
            has_ocr,
            inner: Mutex::new(EngineInner::from_plan(&plan, now_ms)),
        })
    }

    /// 热更新日常计划并重建纯 Rust 流水线，无需重新加载 ONNX 模型。
    pub fn update_plan(&self, plan_json: String, now_ms: u64) -> Result<(), EngineError> {
        let plan: DailyPlan = serde_json::from_str(&plan_json)
            .map_err(|e| EngineError::InvalidPlan(e.to_string()))?;
        let mut inner = self.inner.lock().unwrap();
        let new_epoch = inner.smoother.screen_epoch().wrapping_add(1);
        *inner = EngineInner::from_plan(&plan, now_ms);
        if let Some(worker) = &self.ocr_worker {
            worker.on_epoch_changed(new_epoch);
        }
        Ok(())
    }

    /// 通知目标游戏前后台切换（切后台时立即挂起并取消在途手势，回前台前请调用 `resync`）。
    pub fn set_foreground(&self, in_foreground: bool) {
        let mut inner = self.inner.lock().unwrap();
        let now_ms = inner.world.now_ms;
        inner.pipeline.set_target_in_foreground(in_foreground);
        inner.event_log.push(LogEntry::SetForeground {
            now_ms,
            in_foreground,
        });
    }

    /// 恢复一律重同步：清空运动基线与防抖窗口、递增 `screen_epoch` 作废旧 OCR、平移全部超时基线。
    pub fn resync(&self, now_ms: u64) {
        let mut inner = self.inner.lock().unwrap();
        inner.motion.reset();
        inner.smoother.reset();
        let ep = inner.smoother.screen_epoch();
        inner.world.screen_epoch = ep;
        inner.world.stable_screen = None;
        inner.world.prune_stale_ocr();
        inner.pending_ocr_batches.clear();
        inner.pipeline.on_resync(now_ms);
        inner.event_log.push(LogEntry::Resync { now_ms });
        if let Some(worker) = &self.ocr_worker {
            worker.on_epoch_changed(ep);
        }
    }

    /// 返回当前屏时代编号（与 `TemporalSmoother` 及 `OcrWorker` 严格同步）。
    pub fn current_screen_epoch(&self) -> u64 {
        self.inner.lock().unwrap().smoother.screen_epoch()
    }

    /// 提交单帧多 ROI 异步批量 OCR（即使处于 `shadow_mode == true` 的 `COMBAT_AI` 模式也照常可用）：
    /// 整帧仅包装 1 份 `Arc<Vec<u8>>` 并占用 1 个 `OcrWorker` 配额，避免多槽位识别爆队列或爆内存。
    pub fn submit_ocr_batch(
        &self,
        rgba: Vec<u8>,
        width: u32,
        height: u32,
        key: String,
        rois: Vec<NamedOcrRoi>,
        captured_at_ms: u64,
    ) -> bool {
        if !self.has_ocr || rois.is_empty() || width == 0 || height == 0 {
            return false;
        }
        let Some(worker) = &self.ocr_worker else {
            return false;
        };
        let min_bytes = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if rgba.len() < min_bytes {
            return false;
        }
        let mut pairs = Vec::with_capacity(rois.len());
        for roi in rois {
            if !roi.x0.is_finite()
                || !roi.y0.is_finite()
                || !roi.x1.is_finite()
                || !roi.y1.is_finite()
                || !(0.0..=1.0).contains(&roi.x0)
                || !(0.0..=1.0).contains(&roi.y0)
                || !(0.0..=1.0).contains(&roi.x1)
                || !(0.0..=1.0).contains(&roi.y1)
                || roi.x0 >= roi.x1
                || roi.y0 >= roi.y1
            {
                return false;
            }
            pairs.push((roi.tag, [roi.x0, roi.y0, roi.x1, roi.y1]));
        }
        let epoch = self.inner.lock().unwrap().smoother.screen_epoch();
        worker
            .submit_at(
                epoch,
                key,
                Arc::new(rgba),
                width,
                height,
                OcrJobKind::BatchRecRois { rois: pairs },
                captured_at_ms,
            )
            .is_some()
    }

    /// 非阻塞回收当前 `screen_epoch` 下全部已完成的批量 OCR 结果（不丢失日常任务的非批量快照）。
    pub fn poll_ocr_batches(&self) -> Vec<OcrBatchResult> {
        let mut inner = self.inner.lock().unwrap();
        let ep = inner.smoother.screen_epoch();
        if let Some(worker) = &self.ocr_worker {
            for snap in worker.drain_valid(ep) {
                match snap.result {
                    OcrResultKind::BatchLines(lines) => {
                        inner.pending_ocr_batches.push(OcrBatchResult {
                            key: snap.key,
                            screen_epoch: snap.screen_epoch,
                            captured_at_ms: snap.captured_at_ms,
                            lines: lines
                                .into_iter()
                                .map(|(tag, l)| OcrTaggedLine {
                                    tag,
                                    text: l.text,
                                    score: l.score,
                                })
                                .collect(),
                        });
                    }
                    _ => {
                        inner.world.insert_ocr(snap);
                    }
                }
            }
        }
        inner.pending_ocr_batches.retain(|b| b.screen_epoch == ep);
        std::mem::take(&mut inner.pending_ocr_batches)
    }

    /// 导出环形决策事件日志（JSONL，无像素，供 `FAIL_SAFE` 落盘与开发机 100% 离线复现）。
    pub fn export_event_log_jsonl(&self) -> String {
        self.inner.lock().unwrap().event_log.export_jsonl()
    }

    /// 返回当前已加载模型与配置摘要（供调试页与日志显示）。
    pub fn summary(&self) -> String {
        let inner = self.inner.lock().unwrap();
        format!(
            "{}{}{}",
            self.encoder.summary(),
            if self.has_ocr { " + PP-OCRv4(async)" } else { "" },
            if inner.shadow_mode { " [SHADOW]" } else { "" }
        )
    }

    /// 每帧主入口：永不因 OCR 阻塞采帧与高危熔断。
    pub fn on_frame(
        &self,
        frame: Vec<u8>,
        width: u32,
        height: u32,
        now_ms: u64,
    ) -> EngineTick {
        let pred = match self.encoder.classify_rgba_slice(&frame, width, height) {
            Ok(p) => p,
            Err(e) => {
                let inner = self.inner.lock().unwrap();
                return EngineTick {
                    action: Action::Wait { ms: 500 },
                    note: format!("视觉推理异常: {e}"),
                    screen: inner.world.stable_screen.clone(),
                    task_id: String::new(),
                    task_label: String::new(),
                    task_index: 0,
                    task_total: inner.pipeline.reports().len() as u32,
                    frame_rate: FrameRateMode::Low,
                    cancel_pending: false,
                    status_glyph: "导".into(),
                    notify_changed: false,
                    done: false,
                    stop: None,
                    stop_hint: None,
                    reports: inner.pipeline.reports().to_vec(),
                    attentions: inner.pipeline.ledger().attentions.clone(),
                    sanity: inner.pipeline.ledger().sanity.map(|(c, _)| c as i64).unwrap_or(-1),
                };
            }
        };

        let mut inner = self.inner.lock().unwrap();
        let motion = inner.motion.update(&frame, width, height, now_ms);
        let smooth = inner
            .smoother
            .update(pred.screen.as_deref(), pred.is_danger, now_ms);

        if smooth.epoch_changed {
            inner.pending_ocr_batches.clear();
            if let Some(worker) = &self.ocr_worker {
                worker.on_epoch_changed(smooth.screen_epoch);
            }
        }

        // 更新纯值 WorldState 快照并回收同 screen_epoch 的异步 OCR 结果
        inner.world.now_ms = now_ms;
        inner.world.frame_w = width;
        inner.world.frame_h = height;
        inner.world.stable_screen = smooth.stable_screen.clone();
        inner.world.raw_screen = pred.screen.clone();
        inner.world.raw_similarity = pred.similarity;
        inner.world.flags = UiFlags::from(&pred);
        inner.world.danger_now = smooth.danger_now;
        inner.world.screen_epoch = smooth.screen_epoch;
        inner.world.screen_entered_ms = smooth.screen_entered_ms;
        inner.world.motion = motion;
        inner.world.probes =
            extract_local_probes(&frame, width, height, smooth.stable_screen.as_deref());
        inner.world.prune_stale_ocr();

        let mut drained_ocr = Vec::new();
        if let Some(worker) = &self.ocr_worker {
            for snap in worker.drain_valid(smooth.screen_epoch) {
                match snap.result {
                    OcrResultKind::BatchLines(lines) => {
                        // 批量 OCR 快照单独缓存给 poll_ocr_batches()，防止 shadow/COMBAT_AI 帧循环静默吞掉结果
                        inner.pending_ocr_batches.push(OcrBatchResult {
                            key: snap.key,
                            screen_epoch: snap.screen_epoch,
                            captured_at_ms: snap.captured_at_ms,
                            lines: lines
                                .into_iter()
                                .map(|(tag, l)| OcrTaggedLine {
                                    tag,
                                    text: l.text,
                                    score: l.score,
                                })
                                .collect(),
                        });
                    }
                    _ => {
                        drained_ocr.push(snap.clone());
                        inner.world.insert_ocr(snap);
                    }
                }
            }
        }

        if inner.shadow_mode {
            let tag = if smooth.danger_now { " [DANGER_VETO]" } else { "" };
            let note = format!(
                "shadow: {} (raw={} sim={:.3} 2nd={}@{:.3} dng={:.2} load={:.2} {:.1}ms ep={}){tag}",
                smooth.stable_screen.as_deref().unwrap_or("UNKNOWN"),
                pred.raw_state,
                pred.similarity,
                pred.second_state,
                pred.second_similarity,
                pred.is_danger_or_pay,
                pred.is_loading_trans,
                pred.infer_ms,
                smooth.screen_epoch,
            );
            let sanity = inner.pipeline.ledger().sanity.map(|(c, _)| c as i64).unwrap_or(-1);
            return EngineTick {
                action: Action::DoNothing,
                note,
                screen: smooth.stable_screen,
                task_id: "shadow".into(),
                task_label: "影子模式".into(),
                task_index: 0,
                task_total: inner.pipeline.reports().len() as u32,
                frame_rate: FrameRateMode::Low,
                cancel_pending: smooth.danger_now,
                status_glyph: if smooth.danger_now { "停".into() } else { "导".into() },
                notify_changed: false,
                done: false,
                stop: None,
                stop_hint: None,
                reports: inner.pipeline.reports().to_vec(),
                attentions: inner.pipeline.ledger().attentions.clone(),
                sanity,
            };
        }

        let world_snapshot = inner.world.clone();
        let ptick = inner.pipeline.tick(&world_snapshot);

        // 记录帧事件摘要（含本帧回填的完整 OCR 快照，无像素）供故障离线回放
        if ptick.task_index != inner.last_logged_task_index {
            inner.last_logged_task_index = ptick.task_index;
            let ledger_snap = inner.pipeline.ledger().clone();
            inner.event_log.push(LogEntry::TaskCheckpoint {
                now_ms,
                task_index: ptick.task_index,
                ledger: ledger_snap,
            });
        }
        inner.event_log.push(LogEntry::Frame {
            now_ms,
            frame_w: width,
            frame_h: height,
            stable_screen: world_snapshot.stable_screen.clone(),
            screen_epoch: world_snapshot.screen_epoch,
            screen_entered_ms: world_snapshot.screen_entered_ms,
            raw_screen: world_snapshot.raw_screen.clone(),
            raw_similarity: world_snapshot.raw_similarity,
            danger_now: world_snapshot.danger_now,
            flags: world_snapshot.flags,
            motion: world_snapshot.motion,
            probes: world_snapshot.probes,
            drained_ocr,
            task_id: ptick.task_id.clone(),
            task_index: ptick.task_index,
            status_glyph: ptick.status_glyph.clone(),
            action: ptick.action,
            stop: ptick.stop,
            note: ptick.note.clone(),
        });

        // 若当前任务声明 NeedOcr 且 OCR 工人就绪，投递异步作业（绝不阻塞主帧循环）
        if let (Some(req), Some(worker)) = (ptick.ocr_request.as_ref(), self.ocr_worker.as_ref()) {
            let frame_arc = Arc::new(frame);
            let _ = worker.submit(
                smooth.screen_epoch,
                req.key.clone(),
                frame_arc,
                width,
                height,
                req.kind.clone(),
            );
        }

        let sanity = inner
            .pipeline
            .ledger()
            .sanity
            .map(|(c, _)| c as i64)
            .unwrap_or(-1);
        let notify_key = format!(
            "{}|{}/{}|{}|{}|{:?}|{}|{}",
            ptick.task_id,
            ptick.task_index,
            ptick.task_total,
            ptick.status_glyph,
            ptick.done,
            ptick.stop,
            sanity,
            ptick.attentions.len()
        );
        let notify_changed = notify_key != inner.last_notify_key;
        if notify_changed {
            inner.last_notify_key = notify_key;
        }

        EngineTick {
            action: ptick.action,
            note: format!(
                "{} [sim={:.2} dng={:.2} {:.1}ms]",
                ptick.note, pred.similarity, pred.is_danger_or_pay, pred.infer_ms
            ),
            screen: smooth.stable_screen,
            task_id: ptick.task_id,
            task_label: ptick.task_label,
            task_index: ptick.task_index as u32,
            task_total: ptick.task_total as u32,
            frame_rate: ptick.frame_rate,
            cancel_pending: ptick.cancel_pending,
            status_glyph: ptick.status_glyph,
            notify_changed,
            done: ptick.done,
            stop: ptick.stop,
            stop_hint: ptick.stop_hint,
            reports: ptick.reports,
            attentions: ptick.attentions,
            sanity,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_daily_plan_json_is_valid() {
        let s = default_daily_plan_json();
        let parsed: DailyPlan = serde_json::from_str(&s).expect("默认计划 JSON 应能反序列化");
        assert!(!parsed.tasks.is_empty());
        let tasks = build_tasks(&parsed);
        assert!(!tasks.is_empty());
    }

    #[test]
    fn probe_squad_cards_distinguishes_empty_occupied_elite_and_matches_estimator_dhash() {
        let w = 800u32;
        let h = 450u32;
        let stride = (w as usize) * 4;
        let mut rgba = vec![28u8; stride * (h as usize)];

        let card0 = NamedOcrRoi {
            tag: "slot_0".into(),
            x0: 0.05,
            y0: 0.10,
            x1: 0.20,
            y1: 0.85,
        };
        let card1 = NamedOcrRoi {
            tag: "slot_1".into(),
            x0: 0.25,
            y0: 0.10,
            x1: 0.40,
            y1: 0.85,
        };
        let card2 = NamedOcrRoi {
            tag: "slot_2".into(),
            x0: 0.45,
            y0: 0.10,
            x1: 0.60,
            y1: 0.85,
        };

        // card0: 保持深灰均匀空槽（仅画细浅灰十字）
        // card1: 绘制高对比彩色立绘 + 蓝色职业徽标 + E0（精英区纯白衣物，不应误报 E2）
        let paint_box = |buf: &mut [u8], r: NormRect, px: [u8; 4]| {
            let x0 = (r.x0 * w as f32).floor() as usize;
            let y0 = (r.y0 * h as f32).floor() as usize;
            let x1 = ((r.x1 * w as f32).ceil() as usize).min(w as usize);
            let y1 = ((r.y1 * h as f32).ceil() as usize).min(h as usize);
            for y in y0..y1 {
                for x in x0..x1 {
                    let off = y * stride + x * 4;
                    buf[off..off + 4].copy_from_slice(&px);
                }
            }
        };

        // 为 card1 与 card2 绘制彩色阶梯纹理立绘
        for (card, accent) in [(&card1, [220u8, 60, 40, 255]), (&card2, [40u8, 180, 230, 255])] {
            let bw = card.x1 - card.x0;
            let bh = card.y1 - card.y0;
            let p_x0 = ((card.x0 + bw * 0.15) * w as f32).floor() as usize;
            let p_y0 = ((card.y0 + bh * 0.12) * h as f32).floor() as usize;
            let p_x1 = ((card.x0 + bw * 0.85) * w as f32).ceil() as usize;
            let p_y1 = ((card.y0 + bh * 0.62) * h as f32).ceil() as usize;
            for y in p_y0..p_y1 {
                for x in p_x0..p_x1 {
                    let off = y * stride + x * 4;
                    let pat = ((x - p_x0) / 8 + (y - p_y0) / 8) % 2 == 0;
                    let px = if pat { accent } else { [35, 35, 45, 255] };
                    rgba[off..off + 4].copy_from_slice(&px);
                }
            }
            // 左上职业徽标
            paint_box(
                &mut rgba,
                NormRect {
                    x0: card.x0 + bw * 0.06,
                    y0: card.y0 + bh * 0.04,
                    x1: card.x0 + bw * 0.22,
                    y1: card.y0 + bh * 0.18,
                },
                accent,
            );
        }

        // card1 精英区铺纯白（模拟 E0 干员白衣服）-> 梯度密度为 0，必须判为 E0 而非 E2
        {
            let bw = card1.x1 - card1.x0;
            let bh = card1.y1 - card1.y0;
            paint_box(
                &mut rgba,
                NormRect {
                    x0: card1.x0 + bw * 0.04,
                    y0: card1.y0 + bh * 0.54,
                    x1: card1.x0 + bw * 0.34,
                    y1: card1.y0 + bh * 0.72,
                },
                [245, 245, 245, 255],
            );
        }

        // card2 精英区绘制多道高对比白银羽翼条纹（模拟 E2 徽标）
        {
            let bw = card2.x1 - card2.x0;
            let bh = card2.y1 - card2.y0;
            let ex0 = ((card2.x0 + bw * 0.04) * w as f32).floor() as usize;
            let ey0 = ((card2.y0 + bh * 0.54) * h as f32).floor() as usize;
            let ex1 = ((card2.x0 + bw * 0.34) * w as f32).ceil() as usize;
            let ey1 = ((card2.y0 + bh * 0.72) * h as f32).ceil() as usize;
            for y in ey0..ey1 {
                for x in ex0..ex1 {
                    let stripe = ((x - ex0) / 3 + (y - ey0) / 3) % 2 == 0;
                    let off = y * stride + x * 4;
                    let px = if stripe {
                        [248, 248, 248, 255]
                    } else {
                        [24, 24, 28, 255]
                    };
                    rgba[off..off + 4].copy_from_slice(&px);
                }
            }
        }

        let probes = probe_squad_cards(
            rgba.clone(),
            w,
            h,
            vec![card0, card1.clone(), card2],
        );
        assert_eq!(probes.len(), 3);
        assert!(!probes[0].occupied);
        assert_eq!(probes[0].portrait_dhash, 0);
        assert_eq!(probes[0].elite_tier, 0);

        assert!(probes[1].occupied);
        assert_ne!(probes[1].portrait_dhash, 0);
        assert_eq!(
            probes[1].elite_tier, 0,
            "uniform bright cloth must NEVER false-positive as E1/E2"
        );
        assert!(probes[1].class_r > 200 && probes[1].class_b < 60);

        // 验证 dHash 与 estimator::compute_dhash_rgba 逐位一致
        let bw1 = card1.x1 - card1.x0;
        let bh1 = card1.y1 - card1.y0;
        let expected_hash = compute_dhash_rgba(
            &rgba,
            w,
            h,
            stride,
            NormRect {
                x0: card1.x0 + bw1 * 0.15,
                y0: card1.y0 + bh1 * 0.12,
                x1: card1.x0 + bw1 * 0.85,
                y1: card1.y0 + bh1 * 0.62,
            },
        );
        assert_eq!(probes[1].portrait_dhash, expected_hash);

        assert!(probes[2].occupied);
        assert_eq!(probes[2].elite_tier, 2);
        assert!(probes[2].class_b > 200 && probes[2].class_r < 60);
    }
}
