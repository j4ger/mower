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

use crate::engine::event_log::{EventLog, LogEntry};
use crate::engine::nav::ScreenGraph;
use crate::engine::pipeline::PipelineEngine;
use crate::engine::safety::{ActionGuard, SafetyPreGate};
use crate::engine::task::{DailyPlan, TaskReport};
use crate::engine::world::{AccountLedger, AttentionItem, UiFlags, WorldState};
use crate::perception::motion::FrameDiff;
use crate::perception::ocr::OcrEngine;
use crate::perception::ocr_worker::OcrWorker;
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
        inner.pipeline.on_resync(now_ms);
        inner.event_log.push(LogEntry::Resync { now_ms });
        if let Some(worker) = &self.ocr_worker {
            worker.on_epoch_changed(ep);
        }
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
                drained_ocr.push(snap.clone());
                inner.world.insert_ocr(snap);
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
}
