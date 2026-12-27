//! 强类型日常任务契约（`DailyTask`）与可序列化日常计划（`DailyPlan`）。
//!
//! 为什么用强类型 Rust trait 取代旧版扁平 `TaskDef` 边表：
//! - 公招 4 槽位、寻字选关、信用商店、基建换班都需要承载局部状态机（槽位序号、已刷新次数、房间队列），
//!   硬塞进扁平路由守卫会导致大量脆弱的自环技巧；
//! - `DailyTask::tick(&mut self, &WorldState, &mut AccountLedger) -> TaskStep` 彻底与 ONNX/Android 解耦，
//!   使得每个日常任务都能通过纯 Rust 剧本仿真做穷举回归测试；
//! - `DailyPlan` 以 `serde` JSON 跨 UniFFI 边界透传，新增任务类型或配置字段时不必频繁破坏 FFI ABI。

use serde::{Deserialize, Serialize};

use crate::perception::ocr_worker::OcrJobKind;
use crate::engine::world::{AccountLedger, WorldState};
use crate::types::{FrameRateMode, StopReason};
use crate::Action;

/// 日常任务向异步 OCR 工人发出的读字请求。
#[derive(Clone, Debug, PartialEq)]
pub struct OcrRequest {
    /// 逻辑结果键，用于回填 `WorldState::ocr` 以及同 `screen_epoch` 去重。
    pub key: String,
    /// 底层 OCR 作业类型（复用 `core::ocr_worker::OcrJobKind`）。
    pub kind: OcrJobKind,
    /// 可选局部裁剪 ROI（归一化 `[x0, y0, x1, y1]`）。
    ///
    /// 为什么在 `RecRoi` 之外额外保留可选 `roi`：
    /// 寻字选关、公招词条、商店货架常需在指定面板区域内跑 `DetRec`，
    /// 通过局部 ROI 裁剪既能压低 PP-OCRv4 `det` 延迟，又能避免识别到背景干扰文字。
    pub roi: Option<[f32; 4]>,
}

impl OcrRequest {
    /// 构造固定 ROI 单行识别请求（`rec-only`）。
    pub fn rec_roi(key: impl Into<String>, roi: [f32; 4]) -> Self {
        Self {
            key: key.into(),
            kind: OcrJobKind::RecRoi { roi },
            roi: Some(roi),
        }
    }

    /// 构造全屏文本检测与识别请求（`det + rec`）。
    pub fn det_rec(key: impl Into<String>, max_side: u32) -> Self {
        Self {
            key: key.into(),
            kind: OcrJobKind::DetRec { max_side },
            roi: None,
        }
    }

    /// 构造带局部裁剪 ROI 的文本检测与识别请求（局部 `det + rec`）。
    pub fn det_rec_roi(key: impl Into<String>, roi: [f32; 4], max_side: u32) -> Self {
        Self {
            key: key.into(),
            kind: OcrJobKind::DetRecRoi { roi, max_side },
            roi: Some(roi),
        }
    }
}

/// 发出交互动作后，编排器用于判断该动作是否已生效的预期条件。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expect {
    /// 期望切换至指定目标屏集合之一（到达即推进，无需死等固定时长）。
    ScreenIn(&'static [&'static str]),
    /// 期望至少经过 `min_wait_ms` 且画面帧间差分重新落定（`motion.is_settled`）。
    UiSettled { min_wait_ms: u64 },
    /// 期望至少经过指定冷却毫秒数（用于同屏动画或连续翻页节流）。
    ElapsedMs(u64),
}

/// 单个日常任务在每帧 `tick` 后交由 `PipelineEngine` 执行的指令。
#[derive(Clone, Debug, PartialEq)]
pub enum TaskStep {
    /// 委托 `ScreenGraph` 自动多跳导航至 `goals` 中的任一屏幕。
    NavigateTo {
        goals: &'static [&'static str],
        timeout_ms: u64,
    },
    /// 声明当前决策缺少某项 OCR 字段，请求后台工人异步识别并在回填后继续。
    NeedOcr(OcrRequest),
    /// 执行具体动作（将统一经过 `ActionGuard` 安全校验），并按 `expect` 控制推进节奏。
    Act {
        action: Action,
        expect: Expect,
        timeout_ms: u64,
        label: String,
    },
    /// 本帧无需动作（例如战斗等待、转场观察或节流），同时提供建议帧率档位。
    Wait { reason: String, rate: FrameRateMode },
    /// 当前任务进入终态，交由编排器记录报告并推进下一个任务。
    Finish(TaskOutcome),
}

/// 单个日常任务的结束语义。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TaskOutcome {
    /// 任务按预期收口（包含“理智耗尽导致刷图干净收工”等正常业务终点）。
    Done { summary: String },
    /// 因前置条件不满足或配置关闭而跳过，不影响后续任务。
    Skipped { reason: String },
    /// 任务出现异常或命中安全红线。
    Failed { stop: StopReason, detail: String },
}

/// 日常任务运行状态（跨 FFI 透出给 Kotlin 进度列表）。
#[derive(uniffi::Enum, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Pending,
    Running,
    Done,
    Skipped,
    Failed,
}

/// 单个任务的结构化执行报告，汇总于每帧 `PipelineTick` 及收工卡片。
#[derive(uniffi::Record, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskReport {
    pub id: String,
    pub label: String,
    pub status: TaskStatus,
    pub summary: String,
}

fn default_true() -> bool {
    true
}

/// 单项日常任务的配置（带标签 JSON，便于前后端扩展与向后兼容）。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TaskConfig {
    /// 签到、邮件与每日/周常任务领取。
    CheckinMailMissions {
        enabled: bool,
        claim_mail: bool,
        claim_missions: bool,
    },
    /// 好友访问与信用商店购买。
    CreditMall { enabled: bool, visit_friends: bool },
    /// 公开招募自动化（含高资非阻塞 `AttentionItem` 保留）。
    Recruit {
        enabled: bool,
        max_slots: u8,
        allow_refresh: bool,
    },
    /// 基建收菜、疲劳巡检换班与线索收发（Phase 3 协程任务）。
    Base {
        enabled: bool,
        #[serde(default = "default_true")]
        collect_notifications: bool,
        #[serde(default = "default_true")]
        shift_tired_operators: bool,
        #[serde(default = "default_true")]
        visit_clues: bool,
        #[serde(default)]
        use_drones: bool,
    },
    /// 刷理智作战（续刷上次作战或寻字选关；理智不足仅结束本任务）。
    FarmSanity {
        enabled: bool,
        target_stage: Option<String>,
        max_rounds: u32,
        cost_per_round: u32,
        initial_sanity: Option<u32>,
        allow_refill: bool,
    },
}

impl TaskConfig {
    /// 该任务在当前计划中是否启用。
    pub fn is_enabled(&self) -> bool {
        match *self {
            TaskConfig::CheckinMailMissions { enabled, .. }
            | TaskConfig::CreditMall { enabled, .. }
            | TaskConfig::Recruit { enabled, .. }
            | TaskConfig::Base { enabled, .. }
            | TaskConfig::FarmSanity { enabled, .. } => enabled,
        }
    }
}

/// 完整的日常执行计划（序列化为 `plan_json` 跨 FFI 传入 `MowerEngine`）。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DailyPlan {
    pub tasks: Vec<TaskConfig>,
    /// 影子模式：仅运行感知、安全监测与诊断输出，绝不注入点击。
    #[serde(default)]
    pub shadow_mode: bool,
}

impl Default for DailyPlan {
    fn default() -> Self {
        Self {
            tasks: vec![
                TaskConfig::CheckinMailMissions {
                    enabled: true,
                    claim_mail: true,
                    claim_missions: true,
                },
                TaskConfig::CreditMall {
                    enabled: true,
                    visit_friends: true,
                },
                TaskConfig::Recruit {
                    enabled: true,
                    max_slots: 4,
                    allow_refresh: true,
                },
                TaskConfig::FarmSanity {
                    enabled: true,
                    target_stage: None,
                    max_rounds: 10,
                    cost_per_round: 6,
                    initial_sanity: None,
                    allow_refill: false,
                },
            ],
            shadow_mode: false,
        }
    }
}

/// 编排器在下一帧唤醒任务前注入的上一步执行回执（供 `CoroTask` 区分冷却、硬拦截与期望超时）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum LastStepFeedback {
    #[default]
    None,
    /// 上一步 `TaskStep::Act` 满足了 `Expect` 条件。
    PendingSatisfied,
    /// 上一步 `TaskStep::Act` 超过 `timeout_ms` 仍未满足 `Expect`。
    PendingTimedOut,
    /// 上一步动作被 `ActionGuard` 冷却节流拦截（不应消耗业务重试计数）。
    BlockedCooldown { remain_ms: u64 },
    /// 上一步动作命中 `ActionGuard` 硬禁区或非法坐标（禁止静默重试）。
    BlockedForbidden(String),
}

/// 所有强类型日常子状态机共享的统一接口。
pub trait DailyTask: Send {
    /// 稳定任务标识（如 `"recruit"`、`"farm_sanity"`、`"base"`）。
    fn id(&self) -> &'static str;
    /// 面向 UI 展示的中文任务名称。
    fn label(&self) -> &'static str;
    /// 单字状态字（悬浮球与面板共用，如 `招`/`商`/`领`/`基`/`战`）。
    fn status_glyph(&self) -> &'static str {
        match self.id() {
            "recruit" => "招",
            "credit_mall" => "商",
            "checkin_mail_missions" | "missions" | "mail" | "checkin" => "领",
            "base" | "base_shift" => "基",
            "farm_sanity" | "stage_select" => "战",
            _ => "待",
        }
    }
    /// 启动或重跑本任务前重置局部状态与计时基线。
    fn reset(&mut self, now_ms: u64);
    /// 外部重同步（切后台/展开面板/亮屏恢复）：丢弃瞬时计时与动作假设，不扣减业务漂移预算。
    fn on_resync(&mut self, now_ms: u64);
    /// 运行期漂移重同步（例如 L1 关闭意外弹窗后发现被踢回主页）：默认等价于 `on_resync`，
    /// 协程任务覆写为 `ResyncCause::Drift` 以受有界漂移预算约束。
    fn on_drift_resync(&mut self, now_ms: u64) {
        self.on_resync(now_ms);
    }
    /// 接收编排器对上一步动作的回执（冷却拦截 / 硬禁区 / `PendingAct` 超时或满足）。
    fn on_step_feedback(&mut self, _feedback: LastStepFeedback) {}
    /// 声明本任务主动接管的业务模态屏名（例如 `reward_popup`、`sanity_refill_potion`、`dialog_confirm`），
    /// 供 L1 单帧未知模态框守卫精准放行，同时拦截未声明的未知弹窗。
    fn allowed_modals(&self) -> &'static [&'static str] {
        &[
            "reward_popup",
            "dialog_confirm",
            "sanity_refill_potion",
            "battle_proxy_mistake_dialog",
            "mall_credit_buy_popup",
        ]
    }
    /// 基于只读世界快照与共享账号账本，输出本帧执行指令。
    fn tick(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep;
    /// 返回简短的当前进度摘要（供进度条与报告复用）。
    fn progress_summary(&self) -> String;
    /// 当前阶段建议的采帧帧率档位（默认交互期 `Low`）。
    fn frame_rate_hint(&self) -> FrameRateMode {
        FrameRateMode::Low
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daily_plan_default_json_roundtrip_is_lossless() {
        let plan = DailyPlan::default();
        let json = serde_json::to_string_pretty(&plan).expect("DailyPlan 序列化应成功");
        let parsed: DailyPlan = serde_json::from_str(&json).expect("DailyPlan 反序列化应成功");
        assert_eq!(parsed, plan);
        assert!(!parsed.shadow_mode);
        assert_eq!(parsed.tasks.len(), 4);
        assert!(parsed.tasks.iter().all(TaskConfig::is_enabled));

        // 确认 tagged enum 的 JSON 字段格式清晰稳定
        assert!(json.contains("\"type\": \"checkin_mail_missions\""));
        assert!(json.contains("\"type\": \"credit_mall\""));
        assert!(json.contains("\"type\": \"recruit\""));
        assert!(json.contains("\"type\": \"farm_sanity\""));
    }

    #[test]
    fn ocr_request_helpers_preserve_kind_and_roi() {
        let r1 = OcrRequest::rec_roi("sanity", [0.7, 0.02, 0.98, 0.09]);
        assert_eq!(r1.key, "sanity");
        assert_eq!(
            r1.kind,
            OcrJobKind::RecRoi {
                roi: [0.7, 0.02, 0.98, 0.09]
            }
        );
        assert_eq!(r1.roi, Some([0.7, 0.02, 0.98, 0.09]));

        let r2 = OcrRequest::det_rec("full", 960);
        assert_eq!(r2.kind, OcrJobKind::DetRec { max_side: 960 });
        assert_eq!(r2.roi, None);

        let r3 = OcrRequest::det_rec_roi("tags", [0.2, 0.4, 0.8, 0.75], 640);
        assert_eq!(
            r3.kind,
            OcrJobKind::DetRecRoi {
                roi: [0.2, 0.4, 0.8, 0.75],
                max_side: 640
            }
        );
        assert_eq!(r3.roi, Some([0.2, 0.4, 0.8, 0.75]));
    }
}
