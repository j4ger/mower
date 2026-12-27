//! 多任务日常编排引擎（`PipelineEngine`）。
//!
//! 为什么把任务编排、全局导航、安全门禁与账号账本收口在同一个纯 Rust 引擎内：
//! - 隔离任务级正常收口与全局故障：例如 `FarmSanity` 理智不足返回 `Done` 后，
//!   流水线自动推进后续 `Missions` / `CreditMall` 等不消耗理智的任务，绝不误停整条日常；
//! - `AttentionItem` 跨任务持久留存在共享 `AccountLedger` 中，即使公招刷出高资保留槽位，
//!   仍继续跑完所有剩余日常并在收工时一并透出给 Kotlin 汇总通知；
//! - 所有帧必经 `SafetyPreGate`（决策前熔断）与 `ActionGuard`（出口消毒），
//!   让每个 `DailyTask` 专注业务状态机本身而无需重复实现安全逻辑。

use crate::engine::nav::ScreenGraph;
use crate::engine::safety::{ActionGuard, BlockKind, SafetyPreGate, SafetyVerdict};
use crate::engine::task::{
    DailyTask, Expect, LastStepFeedback, OcrRequest, TaskOutcome, TaskReport, TaskStatus, TaskStep,
};
use crate::engine::world::{AccountLedger, AttentionItem, WorldState};
use crate::types::{FrameRateMode, Pos, StopReason, NAV_BASE_H, NAV_BASE_W};
use crate::Action;

/// 导航期间同一条边连续发出后仍无进展的最大容忍次数，达到即升级 `StopReason::StepStuck`。
const MAX_SAME_NAV_EDGE_TRIES: u32 = 3;
/// 导航期间未知屏首次返回试探等待时间（毫秒）。
const UNKNOWN_FIRST_BACK_MS: u64 = 8_000;
/// 导航期间未知屏两次返回试探的间隔（毫秒，对应 8s / 16s 两档）。
const UNKNOWN_BACK_STEP_MS: u64 = 8_000;
/// 导航期间未知屏最长观察上限（毫秒），超过即 `StopReason::UnknownScreen`。
const UNKNOWN_FAILSAFE_MS: u64 = 24_000;

/// L1 系统级白名单弹窗两次关闭动作之间的最小节流间隔（毫秒）。
const L1_DISMISS_INTERVAL_MS: u64 = 1_200;
/// L1 系统级白名单弹窗连续关闭最大尝试次数（被 Back 冷却拦截不计次），超过触发 `DismissTimeout`。
const MAX_L1_DISMISS_TRIES: u32 = 6;
/// L1 系统级白名单弹窗总处理超时上限（毫秒），超过触发 `DismissTimeout`。
const L1_DISMISS_TIMEOUT_MS: u64 = 20_000;
/// L1 未知模态框守卫最长挂起时间（毫秒），超时升级 `UnknownScreen` 防止静默死等。
const L1_UNKNOWN_MODAL_TIMEOUT_MS: u64 = 12_000;
/// Head B 模态弹窗覆盖概率阈值（用于单帧未知模态框防误点守卫）。
const MODAL_OVERLAY_THRESHOLD: f32 = 0.5;

/// L1 全局无害弹窗拦截器的运行期状态（冻结 L2 业务状态机并带节流与熔断）。
#[derive(Clone, Debug, Default)]
struct L1InterruptState {
    active: bool,
    started_ms: Option<u64>,
    last_issued_ms: Option<u64>,
    dismiss_tries: u32,
    /// 未知模态框守卫连续挂起起点（超时升级 `UnknownScreen`）。
    unknown_modal_since_ms: Option<u64>,
    /// L2 业务最近一次运行时的稳定屏（用于在 L1 关闭弹窗后检测是否被踢回 `home`）。
    last_l2_screen: Option<String>,
}

impl L1InterruptState {
    fn reset_interrupt(&mut self) {
        self.active = false;
        self.started_ms = None;
        self.last_issued_ms = None;
        self.dismiss_tries = 0;
        self.unknown_modal_since_ms = None;
    }

    fn reset_all(&mut self) {
        self.reset_interrupt();
        self.last_l2_screen = None;
    }
}

/// 判断给定屏名是否属于 L1 系统/登录级无害白名单弹窗（严格对齐 82 屏 `model_meta.json`）。
///
/// 为什么不包含 `reward_popup` / `sanity_refill_potion` / `dialog_confirm` 等屏：
/// 那些属于业务动作直接触发的交互回执或决策框，必须透传给 L2 业务任务/协程显式处理。
fn is_l1_system_popup(screen: &str) -> bool {
    matches!(
        screen,
        "announcement"
            | "daily_checkin_calendar"
            | "event_checkin"
            | "tutorial_popup"
            | "nav_menu"
            | "daily_checkin_reward"
    )
}

/// 根据 L1 系统级白名单弹窗类型生成对应的安全关闭动作。
fn l1_popup_dismiss_action(screen: &str, fw: u32, fh: u32) -> Option<Action> {
    let (w, h) = if fw == 0 || fh == 0 {
        (NAV_BASE_W, NAV_BASE_H)
    } else {
        (fw, fh)
    };
    match screen {
        "announcement"
        | "daily_checkin_calendar"
        | "event_checkin"
        | "tutorial_popup"
        | "nav_menu" => Some(Action::Back),
        "daily_checkin_reward" => {
            let (x, y) = Pos::Rel {
                anchor: "ct",
                dx: 0,
                dy: 120,
            }
            .resolve(w, h);
            Some(Action::Tap { x, y })
        }
        _ => None,
    }
}

/// 编排器每帧输出的完整决策与诊断快照（单一真相源）。
#[derive(Clone, Debug)]
pub struct PipelineTick {
    pub action: Action,
    pub note: String,
    pub task_id: String,
    pub task_label: String,
    pub task_index: usize,
    pub task_total: usize,
    pub frame_rate: FrameRateMode,
    pub cancel_pending: bool,
    /// 单一真相源状态字：`停`/`待`/`战`/`结`/`完`/`导`/`招`/`商`/`领`/`基`。
    pub status_glyph: String,
    pub stop: Option<StopReason>,
    pub stop_hint: Option<String>,
    pub ocr_request: Option<OcrRequest>,
    pub reports: Vec<TaskReport>,
    pub attentions: Vec<AttentionItem>,
    pub done: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EngineState {
    Running,
    Done,
    FailSafe,
}

#[derive(Clone, Debug, Default)]
struct NavTracker {
    nav_started_ms: Option<u64>,
    last_from: Option<String>,
    last_to: Option<String>,
    last_label: Option<String>,
    last_issued_ms: u64,
    last_settle_ms: u64,
    same_edge_count: u32,
    unknown_since_ms: Option<u64>,
    unknown_back_issued: u32,
}

impl NavTracker {
    fn reset(&mut self) {
        self.nav_started_ms = None;
        self.last_from = None;
        self.last_to = None;
        self.last_label = None;
        self.last_issued_ms = 0;
        self.last_settle_ms = 0;
        self.same_edge_count = 0;
        self.unknown_since_ms = None;
        self.unknown_back_issued = 0;
    }

    fn clear_edge(&mut self) {
        self.last_from = None;
        self.last_to = None;
        self.last_label = None;
        self.last_issued_ms = 0;
        self.last_settle_ms = 0;
        self.same_edge_count = 0;
    }

    fn clear_unknown(&mut self) {
        self.unknown_since_ms = None;
        self.unknown_back_issued = 0;
    }
}

#[derive(Clone, Debug)]
struct PendingAct {
    issued_ms: u64,
    expect: Expect,
    timeout_ms: u64,
    label: String,
}

impl PendingAct {
    fn is_satisfied(&self, world: &WorldState) -> bool {
        let elapsed = world.now_ms.saturating_sub(self.issued_ms);
        match self.expect {
            Expect::ScreenIn(screens) => world
                .stable_screen
                .as_deref()
                .is_some_and(|s| screens.contains(&s)),
            Expect::UiSettled { min_wait_ms } => elapsed >= min_wait_ms && world.motion.is_settled,
            Expect::ElapsedMs(ms) => elapsed >= ms,
        }
    }

    fn is_timed_out(&self, now_ms: u64) -> bool {
        self.timeout_ms > 0 && now_ms.saturating_sub(self.issued_ms) >= self.timeout_ms
    }
}

/// 多任务日常流水线编排器。
pub struct PipelineEngine {
    tasks: Vec<Box<dyn DailyTask>>,
    reports: Vec<TaskReport>,
    current_index: usize,
    current_started: bool,
    graph: ScreenGraph,
    safety: SafetyPreGate,
    guard: ActionGuard,
    ledger: AccountLedger,
    state: EngineState,
    stop_reason: Option<StopReason>,
    stop_detail: Option<String>,
    /// 非高危任务级失败时是否立即停机（默认 `true`，遵守“宁停不乱点”保守策略）。
    fail_fast_on_task_error: bool,
    nav: NavTracker,
    pending_act: Option<PendingAct>,
    l1: L1InterruptState,
    /// 待在下一帧唤醒当前任务前交付的执行回执（冷却拦截 / 硬禁区 / `PendingAct` 结果）。
    deferred_feedback: Option<LastStepFeedback>,
}

impl PipelineEngine {
    /// 组装多任务编排引擎。
    pub fn new(
        tasks: Vec<Box<dyn DailyTask>>,
        graph: ScreenGraph,
        safety: SafetyPreGate,
        guard: ActionGuard,
        ledger: AccountLedger,
    ) -> Self {
        let reports = tasks
            .iter()
            .map(|t| TaskReport {
                id: t.id().to_string(),
                label: t.label().to_string(),
                status: TaskStatus::Pending,
                summary: String::new(),
            })
            .collect();
        Self {
            tasks,
            reports,
            current_index: 0,
            current_started: false,
            graph,
            safety,
            guard,
            ledger,
            state: EngineState::Running,
            stop_reason: None,
            stop_detail: None,
            fail_fast_on_task_error: true,
            nav: NavTracker::default(),
            pending_act: None,
            l1: L1InterruptState::default(),
            deferred_feedback: None,
        }
    }

    /// 配置非高危任务级失败时是否跳过继续（`DangerScreen` 始终无条件整条流水线熔断）。
    pub fn with_fail_fast_on_task_error(mut self, fail_fast: bool) -> Self {
        self.fail_fast_on_task_error = fail_fast;
        self
    }

    /// 透传目标游戏前后台状态至前置安全门禁。
    pub fn set_target_in_foreground(&mut self, in_foreground: bool) {
        self.safety.set_target_in_foreground(in_foreground);
    }

    /// 只读访问共享账号账本（含全部 `AttentionItem`）。
    pub fn ledger(&self) -> &AccountLedger {
        &self.ledger
    }

    /// 可变访问共享账号账本（供外层引擎同步 OCR 校准字段）。
    pub fn ledger_mut(&mut self) -> &mut AccountLedger {
        &mut self.ledger
    }

    /// 当前各任务执行报告快照。
    pub fn reports(&self) -> &[TaskReport] {
        &self.reports
    }

    /// 编排器是否已进入终态（`Done` 或 `FailSafe`）。
    pub fn is_terminal(&self) -> bool {
        self.state != EngineState::Running
    }

    /// 遵守“恢复一律重同步”硬约束：清空安全计时、动作冷却、导航边、L1 弹窗计时与在途动作期望，并通知当前任务。
    pub fn on_resync(&mut self, now_ms: u64) {
        self.safety.reset();
        self.guard.reset();
        self.nav.reset();
        self.pending_act = None;
        self.l1.reset_all();
        self.deferred_feedback = None;
        if self.state == EngineState::Running
            && self.current_started
            && self.current_index < self.tasks.len()
        {
            self.tasks[self.current_index].on_resync(now_ms);
        }
    }

    /// 每帧主入口：依次执行前置安全熔断 → 任务步进/导航 → 后置动作护栏消毒。
    pub fn tick(&mut self, world: &WorldState) -> PipelineTick {
        // 终态锁定：绝不因后续帧把已停机引擎重新唤醒
        match self.state {
            EngineState::Done => {
                let stop = self.stop_reason.or(Some(StopReason::RoundsDone));
                return self.build_tick(
                    Action::DoNothing,
                    self.stop_detail
                        .clone()
                        .unwrap_or_else(|| "全部日常任务已完成".into()),
                    FrameRateMode::Idle,
                    false,
                    "完",
                    stop,
                    None,
                    true,
                );
            }
            EngineState::FailSafe => {
                let stop = self.stop_reason.or(Some(StopReason::UnknownScreen));
                return self.build_tick(
                    Action::PauseCapture,
                    self.stop_detail
                        .clone()
                        .unwrap_or_else(|| "已进入 FAIL_SAFE 停机状态，等待人工处理".into()),
                    FrameRateMode::Idle,
                    true,
                    "停",
                    stop,
                    None,
                    false,
                );
            }
            EngineState::Running => {}
        }

        // 1. 最高优先级前置安全熔断（覆盖导航、OCR、在途动作等待等一切阶段）
        match self.safety.check(world) {
            SafetyVerdict::Allow => {}
            SafetyVerdict::Hold {
                reason,
                cancel_pending,
            } => {
                return self.build_tick(
                    Action::Wait { ms: 500 },
                    reason,
                    FrameRateMode::Low,
                    cancel_pending,
                    "待",
                    None,
                    None,
                    false,
                );
            }
            SafetyVerdict::FailSafe {
                stop,
                reason,
                cancel_pending,
            } => {
                return self.enter_failsafe(stop, reason, cancel_pending);
            }
        }

        // 空任务计划：直接干净收工
        if self.tasks.is_empty() {
            return self.enter_done("计划中无可执行任务，直接收工".into());
        }

        // 1.5 L1 全局无害弹窗拦截 + 单帧未知模态框守卫（处理期间冻结 L2 业务任务，且必经 L3 ActionGuard）
        if let Some(l1_tick) = self.check_l1_interrupts(world) {
            return l1_tick;
        }

        // 2. 检查上一个 `TaskStep::Act` 的期望条件：未满足且未超时则节流等待，避免同帧狂点
        if let Some(pending) = self.pending_act.as_ref() {
            if pending.is_satisfied(world) {
                self.pending_act = None;
                self.deferred_feedback = Some(LastStepFeedback::PendingSatisfied);
            } else if pending.is_timed_out(world.now_ms) {
                self.pending_act = None;
                self.deferred_feedback = Some(LastStepFeedback::PendingTimedOut);
            } else {
                let label = pending.label.clone();
                let glyph = self.glyph_for_world(world, false);
                let rate = self.current_task_rate_hint();
                return self.build_tick(
                    Action::Wait { ms: 250 },
                    format!("等待动作生效: {label}"),
                    rate,
                    false,
                    glyph,
                    None,
                    None,
                    false,
                );
            }
        }

        // 3. 驱动当前任务；若任务返回 `Finish`（Done/Skipped），本帧无缝推进到下一任务
        let max_hops = self.tasks.len().saturating_add(1);
        for _ in 0..max_hops {
            if self.current_index >= self.tasks.len() {
                return self.enter_done("全部日常任务已完成".into());
            }

            if !self.current_started {
                self.tasks[self.current_index].reset(world.now_ms);
                self.current_started = true;
                self.deferred_feedback = None;
                self.reports[self.current_index].status = TaskStatus::Running;
            }

            if let Some(fb) = self.deferred_feedback.take() {
                self.tasks[self.current_index].on_step_feedback(fb);
            }

            if let Some(screen) = world.stable_screen.as_deref() {
                if !is_l1_system_popup(screen) {
                    self.l1.last_l2_screen = Some(screen.to_string());
                }
            }

            let step = self.tasks[self.current_index].tick(world, &mut self.ledger);
            let progress = self.tasks[self.current_index].progress_summary();
            if !progress.is_empty() {
                self.reports[self.current_index].summary = progress;
            }

            match step {
                TaskStep::NavigateTo { goals, timeout_ms } => {
                    return self.handle_navigate(world, goals, timeout_ms);
                }
                TaskStep::NeedOcr(req) => {
                    self.nav.reset();
                    let note = format!("请求异步 OCR: {}", req.key);
                    let glyph = self.glyph_for_world(world, false);
                    return self.build_tick(
                        Action::Wait { ms: 250 },
                        note,
                        FrameRateMode::Low,
                        false,
                        glyph,
                        None,
                        Some(req),
                        false,
                    );
                }
                TaskStep::Act {
                    action,
                    expect,
                    timeout_ms,
                    label,
                } => {
                    self.nav.reset();
                    let guarded =
                        self.guard
                            .guard(action, world.stable_screen.as_deref(), world.now_ms);
                    let note = match &guarded.warning {
                        Some(w) if guarded.blocked => format!("{label}（被护栏拦截: {w}）"),
                        Some(w) => format!("{label}（{w}）"),
                        None => label.clone(),
                    };
                    if let Some(kind) = guarded.block_kind {
                        match kind {
                            BlockKind::Cooldown { remain_ms } => {
                                self.deferred_feedback =
                                    Some(LastStepFeedback::BlockedCooldown { remain_ms });
                                let glyph = self.glyph_for_world(world, false);
                                return self.build_tick(
                                    Action::Wait {
                                        ms: remain_ms.clamp(100, 400) as u32,
                                    },
                                    note,
                                    FrameRateMode::Low,
                                    false,
                                    glyph,
                                    None,
                                    None,
                                    false,
                                );
                            }
                            BlockKind::HardForbidden => {
                                self.deferred_feedback = Some(LastStepFeedback::BlockedForbidden(
                                    guarded
                                        .warning
                                        .clone()
                                        .unwrap_or_else(|| "命中 ActionGuard 硬禁区".into()),
                                ));
                            }
                        }
                    } else if !matches!(guarded.action, Action::DoNothing) {
                        self.pending_act = Some(PendingAct {
                            issued_ms: world.now_ms,
                            expect,
                            timeout_ms,
                            label,
                        });
                    }
                    let glyph = self.glyph_for_world(world, false);
                    let rate = self.current_task_rate_hint();
                    return self.build_tick(
                        guarded.action,
                        note,
                        rate,
                        false,
                        glyph,
                        None,
                        None,
                        false,
                    );
                }
                TaskStep::Wait { reason, rate } => {
                    self.nav.reset();
                    let glyph = self.glyph_for_wait(world);
                    return self.build_tick(
                        Action::Wait {
                            ms: rate.interval_ms() as u32,
                        },
                        reason,
                        rate,
                        false,
                        glyph,
                        None,
                        None,
                        false,
                    );
                }
                TaskStep::Finish(outcome) => {
                    self.nav.reset();
                    self.pending_act = None;
                    self.deferred_feedback = None;
                    match outcome {
                        TaskOutcome::Done { summary } => {
                            self.reports[self.current_index].status = TaskStatus::Done;
                            self.reports[self.current_index].summary = summary;
                            self.current_index += 1;
                            self.current_started = false;
                            continue;
                        }
                        TaskOutcome::Skipped { reason } => {
                            self.reports[self.current_index].status = TaskStatus::Skipped;
                            self.reports[self.current_index].summary = reason;
                            self.current_index += 1;
                            self.current_started = false;
                            continue;
                        }
                        TaskOutcome::Failed { stop, detail } => {
                            self.reports[self.current_index].status = TaskStatus::Failed;
                            self.reports[self.current_index].summary = detail.clone();
                            // 高危红线永不跳过；非高危任务级失败默认按保守策略停机，可配置跳过
                            if stop == StopReason::DangerScreen || self.fail_fast_on_task_error {
                                return self.enter_failsafe(stop, detail, true);
                            }
                            self.current_index += 1;
                            self.current_started = false;
                            continue;
                        }
                    }
                }
            }
        }

        self.enter_done("全部日常任务已完成".into())
    }

    /// L1 全局无害弹窗拦截与单帧未知模态框防误点守卫。
    ///
    /// 返回 `Some(PipelineTick)` 时本帧冻结 L2 业务任务；返回 `None` 时放行给 L2。
    fn check_l1_interrupts(&mut self, world: &WorldState) -> Option<PipelineTick> {
        let stable = world.stable_screen.as_deref();
        let raw = world.raw_screen.as_deref();

        // 1) 稳定屏命中系统/登录级白名单弹窗：节流关闭 + 必经 ActionGuard + 超限熔断
        if let Some(screen) = stable.filter(|s| is_l1_system_popup(s)) {
            self.pending_act = None;
            self.nav.clear_edge();
            self.l1.active = true;
            let started = match self.l1.started_ms {
                Some(t) if world.now_ms >= t => t,
                _ => {
                    self.l1.started_ms = Some(world.now_ms);
                    world.now_ms
                }
            };
            if world.now_ms.saturating_sub(started) > L1_DISMISS_TIMEOUT_MS {
                return Some(self.enter_failsafe(
                    StopReason::DismissTimeout,
                    format!(
                        "L1 系统弹窗({screen})清理超过 {}s 仍未退出 → FAIL_SAFE",
                        L1_DISMISS_TIMEOUT_MS / 1_000
                    ),
                    true,
                ));
            }
            if let Some(last) = self.l1.last_issued_ms {
                if world.now_ms >= last
                    && world.now_ms.saturating_sub(last) < L1_DISMISS_INTERVAL_MS
                {
                    return Some(self.build_tick(
                        Action::Wait { ms: 250 },
                        format!("L1 等待弹窗关闭生效({screen})"),
                        FrameRateMode::Low,
                        false,
                        "待",
                        None,
                        None,
                        false,
                    ));
                }
            }
            if self.l1.dismiss_tries >= MAX_L1_DISMISS_TRIES {
                return Some(self.enter_failsafe(
                    StopReason::DismissTimeout,
                    format!(
                        "L1 系统弹窗({screen})连续尝试 {} 次仍未退出 → FAIL_SAFE",
                        self.l1.dismiss_tries
                    ),
                    true,
                ));
            }
            let raw_action = l1_popup_dismiss_action(screen, world.frame_w, world.frame_h)?;
            let guarded = self.guard.guard(raw_action, Some(screen), world.now_ms);
            if let Some(kind) = guarded.block_kind {
                return match kind {
                    BlockKind::Cooldown { remain_ms } => Some(self.build_tick(
                        Action::Wait {
                            ms: remain_ms.clamp(100, 400) as u32,
                        },
                        format!(
                            "L1 弹窗({screen})等待护栏冷却（剩余 {remain_ms}ms）"
                        ),
                        FrameRateMode::Low,
                        false,
                        "待",
                        None,
                        None,
                        false,
                    )),
                    BlockKind::HardForbidden => Some(self.enter_failsafe(
                        StopReason::RouterError,
                        guarded
                            .warning
                            .unwrap_or_else(|| format!("L1 弹窗({screen})关闭动作被硬拦截")),
                        true,
                    )),
                };
            }
            self.l1.dismiss_tries += 1;
            self.l1.last_issued_ms = Some(world.now_ms);
            return Some(self.build_tick(
                guarded.action,
                format!(
                    "L1 关闭系统弹窗({screen}) ({}/{})",
                    self.l1.dismiss_tries, MAX_L1_DISMISS_TRIES
                ),
                FrameRateMode::Low,
                false,
                "待",
                None,
                None,
                false,
            ));
        }

        // 2) 刚刚退出 L1 系统弹窗：若发现页面被踢回主页且 L2 原本不在主页，注入漂移重同步
        if self.l1.active {
            self.l1.reset_interrupt();
            if stable == Some("home")
                && self
                    .l1
                    .last_l2_screen
                    .as_deref()
                    .is_some_and(|prev| prev != "home")
                && self.current_started
                && self.current_index < self.tasks.len()
            {
                self.pending_act = None;
                self.nav.reset();
                self.tasks[self.current_index].on_drift_resync(world.now_ms);
            }
        }

        // 3) 单帧新弹窗防误点守卫（消除 2-of-3 平滑滞后窗内的 TOCTOU 盲点）
        //    3a) 原始单帧已看到 L1 系统弹窗但防抖尚未切过去：先 Hold 1 帧让 L1 接管，禁止 L2 误点
        if let Some(r) = raw {
            if is_l1_system_popup(r) && stable != Some(r) {
                return Some(self.build_tick(
                    Action::Wait { ms: 250 },
                    format!("L1 检测到新系统弹窗({r})淡入，暂缓动作等待稳定"),
                    FrameRateMode::Low,
                    false,
                    "待",
                    None,
                    None,
                    false,
                ));
            }
        }
        //    3b) Head B 单帧 `modal_overlay >= 0.5` 且既非 L1 白名单、也非当前任务显式允许的业务模态框：
        //        先 Hold 防盲点，持续超 12s 升级 `UnknownScreen` 停机并触发故障落盘（含 events.jsonl），绝不静默死等。
        if world.flags.modal_overlay >= MODAL_OVERLAY_THRESHOLD {
            let allowed = self
                .tasks
                .get(self.current_index)
                .map(|t| t.allowed_modals())
                .unwrap_or(&[]);
            let candidate = raw.or(stable);
            let permitted = candidate
                .is_some_and(|s| is_l1_system_popup(s) || allowed.contains(&s));
            if !permitted {
                let since = match self.l1.unknown_modal_since_ms {
                    Some(t) if world.now_ms >= t => t,
                    _ => {
                        self.l1.unknown_modal_since_ms = Some(world.now_ms);
                        world.now_ms
                    }
                };
                if world.now_ms.saturating_sub(since) > L1_UNKNOWN_MODAL_TIMEOUT_MS {
                    return Some(self.enter_failsafe(
                        StopReason::UnknownScreen,
                        format!(
                            "未知模态框({})持续超过 {}s → FAIL_SAFE（宁停不乱点，可补 overlay 原型）",
                            candidate.unwrap_or("UNKNOWN"),
                            L1_UNKNOWN_MODAL_TIMEOUT_MS / 1_000
                        ),
                        true,
                    ));
                }
                return Some(self.build_tick(
                    Action::Wait { ms: 250 },
                    format!(
                        "L1 未知模态框守卫(raw={}) → 暂缓动作拒盲点",
                        candidate.unwrap_or("UNKNOWN")
                    ),
                    FrameRateMode::Low,
                    false,
                    "待",
                    None,
                    None,
                    false,
                ));
            }
        }

        self.l1.unknown_modal_since_ms = None;
        None
    }

    /// 处理 `TaskStep::NavigateTo`：全局 BFS 导航 + 到达即推进 + 同边卡死 3 次升级 + 未知屏安全降级链。
    fn handle_navigate(
        &mut self,
        world: &WorldState,
        goals: &[&str],
        timeout_ms: u64,
    ) -> PipelineTick {
        let nav_start = *self.nav.nav_started_ms.get_or_insert(world.now_ms);

        // 1. 未知屏安全降级阶梯：8s / 16s 返回试探，超 24s 升级 UnknownScreen
        let Some(screen) = world.stable_screen.as_deref() else {
            self.nav.clear_edge();
            let since = *self.nav.unknown_since_ms.get_or_insert(world.now_ms);
            let elapsed = world.now_ms.saturating_sub(since);
            if elapsed < UNKNOWN_FIRST_BACK_MS {
                return self.build_tick(
                    Action::Wait { ms: 500 },
                    format!("导航中未知屏观察 ({:.1}s)", elapsed as f64 / 1_000.0),
                    FrameRateMode::Low,
                    false,
                    "待",
                    None,
                    None,
                    false,
                );
            }
            if elapsed > UNKNOWN_FAILSAFE_MS {
                return self.enter_failsafe(
                    StopReason::UnknownScreen,
                    "导航期间连续未知屏超过 24s → FAIL_SAFE（宁停不乱点）".into(),
                    true,
                );
            }
            let rung = ((elapsed - UNKNOWN_FIRST_BACK_MS) / UNKNOWN_BACK_STEP_MS).min(1) as u32;
            if self.nav.unknown_back_issued > rung {
                return self.build_tick(
                    Action::Wait { ms: 500 },
                    "未知屏返回试探观察中".into(),
                    FrameRateMode::Low,
                    false,
                    "待",
                    None,
                    None,
                    false,
                );
            }
            let guarded = self.guard.guard(Action::Back, None, world.now_ms);
            if guarded.blocked {
                return self.build_tick(
                    Action::Wait { ms: 500 },
                    guarded
                        .warning
                        .unwrap_or_else(|| "未知屏返回试探等待冷却".into()),
                    FrameRateMode::Low,
                    false,
                    "待",
                    None,
                    None,
                    false,
                );
            }
            self.nav.unknown_back_issued += 1;
            return self.build_tick(
                guarded.action,
                format!(
                    "导航未知屏 → 返回键试探 ({}/2)",
                    self.nav.unknown_back_issued
                ),
                FrameRateMode::Low,
                false,
                "导",
                None,
                None,
                false,
            );
        };

        self.nav.clear_unknown();

        // 已在目标屏：立即清导航态并交出空操作，下一帧由任务直接进入业务分支
        if goals.contains(&screen) {
            self.nav.reset();
            let glyph = self.glyph_for_world(world, false);
            return self.build_tick(
                Action::DoNothing,
                format!("已抵达目标屏({screen})"),
                FrameRateMode::Low,
                false,
                glyph,
                None,
                None,
                false,
            );
        }

        // 导航总超时保护
        if timeout_ms > 0 && world.now_ms.saturating_sub(nav_start) > timeout_ms {
            return self.enter_failsafe(
                StopReason::StepStuck,
                format!(
                    "导航至 {goals:?} 超时（>{}ms，当前屏 {screen}）",
                    timeout_ms
                ),
                true,
            );
        }

        // 2. 到达即推进：只要离开了上一跳的出发屏，立即清除旧边计数并规划下一跳；
        //    仍在出发屏时，在 settle 窗口内等待转场，窗口过后进入同边卡死判定。
        if self.nav.last_from.is_some() {
            if self.nav.last_from.as_deref() != Some(screen) {
                self.nav.clear_edge();
            } else if world.now_ms.saturating_sub(self.nav.last_issued_ms) < self.nav.last_settle_ms
            {
                let note = format!(
                    "导航转场中({screen} → {})",
                    self.nav.last_to.as_deref().unwrap_or("?")
                );
                return self.build_tick(
                    Action::Wait { ms: 250 },
                    note,
                    FrameRateMode::Low,
                    false,
                    "导",
                    None,
                    None,
                    false,
                );
            }
        }

        // 3. 查 `ScreenGraph` 获取最短安全下一跳
        let Some(hop) =
            self.graph
                .next_hop(screen, goals, &world.flags, (world.frame_w, world.frame_h))
        else {
            return self.build_tick(
                Action::Wait { ms: 500 },
                format!("当前屏({screen})暂无安全导航边可达 {goals:?}，观察等待"),
                FrameRateMode::Low,
                false,
                "待",
                None,
                None,
                false,
            );
        };

        // 同边卡死守卫：同一条边连续发出 3 次且 settle 后仍停在原屏 → 升级 StepStuck
        let is_same_edge = self.nav.last_from.as_deref() == Some(screen)
            && self.nav.last_to.as_deref() == Some(hop.to)
            && self.nav.last_label.as_deref() == Some(hop.label);
        if is_same_edge && self.nav.same_edge_count >= MAX_SAME_NAV_EDGE_TRIES {
            return self.enter_failsafe(
                StopReason::StepStuck,
                format!(
                    "导航边 {} ({screen} → {}) 连续 {} 次无进展 → FAIL_SAFE",
                    hop.label, hop.to, self.nav.same_edge_count
                ),
                true,
            );
        }

        let guarded = self.guard.guard(hop.action, Some(screen), world.now_ms);
        if guarded.blocked {
            return self.build_tick(
                Action::Wait { ms: 250 },
                format!(
                    "导航 {} 暂缓（{}）",
                    hop.label,
                    guarded.warning.unwrap_or_else(|| "护栏拦截".into())
                ),
                FrameRateMode::Low,
                false,
                "导",
                None,
                None,
                false,
            );
        }

        if is_same_edge {
            self.nav.same_edge_count += 1;
        } else {
            self.nav.last_from = Some(screen.to_string());
            self.nav.last_to = Some(hop.to.to_string());
            self.nav.last_label = Some(hop.label.to_string());
            self.nav.same_edge_count = 1;
        }
        self.nav.last_issued_ms = world.now_ms;
        self.nav.last_settle_ms = hop.settle_ms;

        let note = match guarded.warning {
            Some(w) => format!("导航: {} ({screen} → {}) [{w}]", hop.label, hop.to),
            None => format!("导航: {} ({screen} → {})", hop.label, hop.to),
        };
        self.build_tick(
            guarded.action,
            note,
            FrameRateMode::Low,
            false,
            "导",
            None,
            None,
            false,
        )
    }

    fn enter_done(&mut self, detail: String) -> PipelineTick {
        self.state = EngineState::Done;
        self.stop_reason = Some(StopReason::RoundsDone);
        self.stop_detail = Some(detail.clone());
        self.nav.reset();
        self.pending_act = None;
        self.l1.reset_all();
        self.deferred_feedback = None;
        self.build_tick(
            Action::DoNothing,
            detail,
            FrameRateMode::Idle,
            false,
            "完",
            Some(StopReason::RoundsDone),
            None,
            true,
        )
    }

    fn enter_failsafe(
        &mut self,
        stop: StopReason,
        detail: String,
        cancel_pending: bool,
    ) -> PipelineTick {
        self.state = EngineState::FailSafe;
        self.stop_reason = Some(stop);
        self.stop_detail = Some(detail.clone());
        self.nav.reset();
        self.pending_act = None;
        self.l1.reset_all();
        self.deferred_feedback = None;
        self.build_tick(
            Action::PauseCapture,
            detail,
            FrameRateMode::Idle,
            cancel_pending,
            "停",
            Some(stop),
            None,
            false,
        )
    }

    fn current_task_rate_hint(&self) -> FrameRateMode {
        self.tasks
            .get(self.current_index)
            .map(|t| t.frame_rate_hint())
            .unwrap_or(FrameRateMode::Idle)
    }

    /// 根据当前屏幕与任务语义返回唯一状态字（`战`/`结`/`导`/`招`/`商`/`领`/`基`/`待`）。
    fn glyph_for_world(&self, world: &WorldState, navigating: bool) -> &'static str {
        if let Some(screen) = world.stable_screen.as_deref() {
            if screen == "battle_running" {
                return "战";
            }
            if matches!(screen, "battle_result_win" | "battle_result_fail") {
                return "结";
            }
        }
        if navigating {
            return "导";
        }
        self.tasks
            .get(self.current_index)
            .map(|t| t.status_glyph())
            .unwrap_or("待")
    }

    fn glyph_for_wait(&self, world: &WorldState) -> &'static str {
        match world.stable_screen.as_deref() {
            Some("battle_running") => "战",
            Some("battle_result_win" | "battle_result_fail") => "结",
            _ => "待",
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_tick(
        &self,
        action: Action,
        note: String,
        frame_rate: FrameRateMode,
        cancel_pending: bool,
        status_glyph: &'static str,
        stop: Option<StopReason>,
        ocr_request: Option<OcrRequest>,
        done: bool,
    ) -> PipelineTick {
        let (task_id, task_label) = self
            .tasks
            .get(self.current_index)
            .map(|t| (t.id().to_string(), t.label().to_string()))
            .unwrap_or_else(|| ("pipeline".to_string(), "日常流水线".to_string()));
        PipelineTick {
            action,
            note,
            task_id,
            task_label,
            task_index: self.current_index.min(self.tasks.len()),
            task_total: self.tasks.len(),
            frame_rate,
            cancel_pending,
            status_glyph: status_glyph.to_string(),
            stop,
            stop_hint: stop.map(|r| r.hint().to_string()),
            ocr_request,
            reports: self.reports.clone(),
            attentions: self.ledger.attentions.clone(),
            done,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::world::{AttentionLevel, UiFlags};

    fn world_at(now_ms: u64, screen: Option<&str>) -> WorldState {
        WorldState {
            now_ms,
            frame_w: 2656,
            frame_h: 1220,
            stable_screen: screen.map(str::to_string),
            flags: UiFlags {
                has_back_bar: 0.95,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Mock 公招任务：先导航到 `recruit`，发现「高级资深干员」后写入 `AttentionItem` 并干净 `Done`。
    struct MockRecruitTask {
        recorded: bool,
    }

    impl MockRecruitTask {
        fn new() -> Self {
            Self { recorded: false }
        }
    }

    impl DailyTask for MockRecruitTask {
        fn id(&self) -> &'static str {
            "recruit"
        }

        fn label(&self) -> &'static str {
            "公开招募"
        }

        fn reset(&mut self, _now_ms: u64) {
            self.recorded = false;
        }

        fn on_resync(&mut self, _now_ms: u64) {}

        fn tick(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
            if world.stable_screen.as_deref() != Some("recruit") {
                return TaskStep::NavigateTo {
                    goals: &["recruit"],
                    timeout_ms: 30_000,
                };
            }
            if !self.recorded {
                ledger.push_attention(AttentionItem {
                    task_id: self.id().into(),
                    level: AttentionLevel::Highlight,
                    title: "稀有公招词条".into(),
                    detail: "高级资深干员".into(),
                    created_at_ms: world.now_ms,
                });
                self.recorded = true;
            }
            TaskStep::Finish(TaskOutcome::Done {
                summary: "已保留高资槽位并完成其余公招".into(),
            })
        }

        fn progress_summary(&self) -> String {
            "处理公招槽位".into()
        }
    }

    /// Mock 刷理智任务：进入 `stage_detail` 后发现理智不足，干净结束 `Done`（不触发 FAIL_SAFE）。
    struct MockFarmSanityTask;

    impl DailyTask for MockFarmSanityTask {
        fn id(&self) -> &'static str {
            "farm_sanity"
        }

        fn label(&self) -> &'static str {
            "刷理智"
        }

        fn reset(&mut self, _now_ms: u64) {}

        fn on_resync(&mut self, _now_ms: u64) {}

        fn tick(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
            if world.stable_screen.as_deref() != Some("stage_detail") {
                return TaskStep::NavigateTo {
                    goals: &["stage_detail"],
                    timeout_ms: 30_000,
                };
            }
            ledger.sanity = Some((3, 135));
            TaskStep::Finish(TaskOutcome::Done {
                summary: "理智不足（3 < 6），本任务干净收工".into(),
            })
        }

        fn progress_summary(&self) -> String {
            "检查理智并刷图".into()
        }
    }

    /// Mock 每日任务领奖：导航到 `missions` 并点一次一键领取后 `Done`。
    struct MockMissionsTask {
        claimed: bool,
    }

    impl MockMissionsTask {
        fn new() -> Self {
            Self { claimed: false }
        }
    }

    impl DailyTask for MockMissionsTask {
        fn id(&self) -> &'static str {
            "missions"
        }

        fn label(&self) -> &'static str {
            "每日任务"
        }

        fn reset(&mut self, _now_ms: u64) {
            self.claimed = false;
        }

        fn on_resync(&mut self, _now_ms: u64) {}

        fn tick(&mut self, world: &WorldState, _ledger: &mut AccountLedger) -> TaskStep {
            if world.stable_screen.as_deref() != Some("missions") {
                return TaskStep::NavigateTo {
                    goals: &["missions"],
                    timeout_ms: 30_000,
                };
            }
            if !self.claimed {
                self.claimed = true;
                return TaskStep::Act {
                    action: Action::Tap { x: 0.85, y: 0.18 },
                    expect: Expect::ElapsedMs(500),
                    timeout_ms: 3_000,
                    label: "一键领取每日任务".into(),
                };
            }
            TaskStep::Finish(TaskOutcome::Done {
                summary: "每日/周常奖励已领完".into(),
            })
        }

        fn progress_summary(&self) -> String {
            "领取每日奖励".into()
        }
    }

    fn make_three_task_pipeline() -> PipelineEngine {
        PipelineEngine::new(
            vec![
                Box::new(MockRecruitTask::new()),
                Box::new(MockFarmSanityTask),
                Box::new(MockMissionsTask::new()),
            ],
            ScreenGraph::arknights_default(),
            SafetyPreGate::new(),
            ActionGuard::new(),
            AccountLedger::default(),
        )
    }

    #[test]
    fn three_task_pipeline_preserves_attention_and_continues_after_low_sanity() {
        let mut engine = make_three_task_pipeline();

        // 1) 从主页出发：MockRecruit 导航 home → recruit
        let t1 = engine.tick(&world_at(1_000, Some("home")));
        assert_eq!(t1.task_id, "recruit");
        assert_eq!(t1.status_glyph, "导");
        assert!(matches!(t1.action, Action::Tap { .. }));

        // 2) 抵达 recruit：MockRecruit 记录「高级资深干员」并 Done，无缝切入 MockFarmSanity 并开始导航回主页
        let t2 = engine.tick(&world_at(2_000, Some("recruit")));
        assert_eq!(t2.task_id, "farm_sanity");
        assert_eq!(t2.action, Action::Back);
        assert_eq!(t2.reports[0].status, TaskStatus::Done);
        assert_eq!(t2.attentions.len(), 1);
        assert_eq!(t2.attentions[0].detail, "高级资深干员");

        // 3) 沿 recruit → home → terminal → stage_detail 到达关卡详情
        let t3 = engine.tick(&world_at(4_000, Some("home")));
        assert!(matches!(t3.action, Action::Tap { .. }));
        let t4 = engine.tick(&world_at(6_000, Some("terminal")));
        assert!(matches!(t4.action, Action::Tap { .. }));

        // 4) 抵达 stage_detail：MockFarmSanity 因理智不足干净 Done，流水线自动继续 MockMissions
        let t5 = engine.tick(&world_at(8_000, Some("stage_detail")));
        assert_eq!(t5.task_id, "missions");
        assert_eq!(t5.reports[1].status, TaskStatus::Done);
        assert!(!t5.done);

        // 5) 抵达 missions：先执行一次领取点击，等待 500ms 后完成整条流水线
        let t6 = engine.tick(&world_at(10_000, Some("missions")));
        assert_eq!(t6.task_id, "missions");
        assert_eq!(t6.status_glyph, "领");
        assert!(matches!(t6.action, Action::Tap { .. }));

        // 冷却未满时节流等待
        let t7 = engine.tick(&world_at(10_200, Some("missions")));
        assert!(matches!(t7.action, Action::Wait { .. }));

        // 满 500ms 满足 Expect::ElapsedMs(500)，推进并完成全部 3 个任务
        let t8 = engine.tick(&world_at(10_600, Some("missions")));
        assert!(t8.done);
        assert_eq!(t8.status_glyph, "完");
        assert_eq!(t8.stop, Some(StopReason::RoundsDone));
        assert_eq!(t8.reports.len(), 3);
        assert!(t8.reports.iter().all(|r| r.status == TaskStatus::Done));
        assert_eq!(t8.attentions.len(), 1);
        assert_eq!(t8.attentions[0].detail, "高级资深干员");
    }

    #[test]
    fn single_danger_frame_mid_pipeline_immediately_failsafes_and_cancels_pending() {
        let mut engine = make_three_task_pipeline();

        let _ = engine.tick(&world_at(1_000, Some("home")));

        // 中途插入 1 帧高危屏
        let mut danger_world = world_at(1_300, Some("danger_originium_exchange"));
        danger_world.danger_now = true;
        let tick = engine.tick(&danger_world);
        assert_eq!(tick.stop, Some(StopReason::DangerScreen));
        assert!(tick.cancel_pending);
        assert_eq!(tick.action, Action::PauseCapture);
        assert_eq!(tick.status_glyph, "停");
        assert!(!tick.done);

        // 进入终态后即使恢复普通帧也不得自动唤醒
        let after = engine.tick(&world_at(2_000, Some("home")));
        assert_eq!(after.stop, Some(StopReason::DangerScreen));
        assert_eq!(after.action, Action::PauseCapture);
        assert!(after.cancel_pending);
    }

    #[test]
    fn navigate_to_walks_multi_hop_via_screen_graph_and_advances_immediately() {
        let mut engine = PipelineEngine::new(
            vec![Box::new(MockRecruitTask::new())],
            ScreenGraph::arknights_default(),
            SafetyPreGate::new(),
            ActionGuard::new(),
            AccountLedger::default(),
        );

        // 从 stage_detail 出发多跳导航：stage_detail → stage_map → terminal → home → recruit
        // 注意：间隔 2_000ms 以满足 ActionGuard 1.8s 的 Back 全局冷却
        let t1 = engine.tick(&world_at(1_000, Some("stage_detail")));
        assert_eq!(t1.action, Action::Back);
        assert_eq!(t1.status_glyph, "导");

        let t2 = engine.tick(&world_at(3_000, Some("stage_map")));
        assert_eq!(t2.action, Action::Back);

        let t3 = engine.tick(&world_at(5_000, Some("terminal")));
        assert_eq!(t3.action, Action::Back);

        let t4 = engine.tick(&world_at(7_000, Some("home")));
        assert!(matches!(t4.action, Action::Tap { .. }));

        // 一旦到达 recruit，立即推进 MockRecruitTask 并完成整条流水线
        let t5 = engine.tick(&world_at(8_000, Some("recruit")));
        assert!(t5.done);
        assert_eq!(t5.stop, Some(StopReason::RoundsDone));
        assert_eq!(t5.attentions.len(), 1);
        assert_eq!(t5.attentions[0].detail, "高级资深干员");
    }

    #[test]
    fn navigate_same_edge_stuck_three_times_escalates_to_step_stuck() {
        let mut engine = PipelineEngine::new(
            vec![Box::new(MockRecruitTask::new())],
            ScreenGraph::arknights_default(),
            SafetyPreGate::new(),
            ActionGuard::new(),
            AccountLedger::default(),
        );

        // home → recruit 的 settle_ms 为 2500ms；每 3s 仍在 home 导致同边连发 3 次
        for i in 0..3u64 {
            let t = engine.tick(&world_at(1_000 + i * 3_000, Some("home")));
            assert!(
                matches!(t.action, Action::Tap { .. }),
                "第 {} 次应正常尝试点击",
                i + 1
            );
            assert_eq!(t.stop, None);
        }

        // 第 3 次 settle 后仍停在 home → 升级 StepStuck FAIL_SAFE，绝不继续盲点
        let stuck = engine.tick(&world_at(10_000, Some("home")));
        assert_eq!(stuck.stop, Some(StopReason::StepStuck));
        assert_eq!(stuck.action, Action::PauseCapture);
        assert!(stuck.cancel_pending);
    }

    #[test]
    fn navigate_unknown_screen_probes_back_at_8s_16s_then_failsafes_at_24s() {
        let mut engine = PipelineEngine::new(
            vec![Box::new(MockRecruitTask::new())],
            ScreenGraph::arknights_default(),
            SafetyPreGate::new(),
            ActionGuard::new(),
            AccountLedger::default(),
        );

        // 0s ~ 7s：仅观察等待，不发动作
        let t0 = engine.tick(&world_at(1_000, None));
        assert!(matches!(t0.action, Action::Wait { .. }));
        let t1 = engine.tick(&world_at(8_500, None));
        assert!(matches!(t1.action, Action::Wait { .. }));

        // 满 8s（1_000 + 8_000 = 9_000）：第 1 次返回试探
        let b1 = engine.tick(&world_at(9_000, None));
        assert_eq!(b1.action, Action::Back);

        // 12s：同一档位不重复狂发
        let w_mid = engine.tick(&world_at(13_000, None));
        assert!(matches!(w_mid.action, Action::Wait { .. }));

        // 满 16s（1_000 + 16_000 = 17_000）：第 2 次返回试探
        let b2 = engine.tick(&world_at(17_000, None));
        assert_eq!(b2.action, Action::Back);

        // 超 24s（1_000 + 24_001 = 25_001）：升级 UnknownScreen 停机
        let fs = engine.tick(&world_at(25_001, None));
        assert_eq!(fs.stop, Some(StopReason::UnknownScreen));
        assert_eq!(fs.action, Action::PauseCapture);
        assert!(fs.cancel_pending);
    }

    #[test]
    fn on_resync_clears_nav_and_safety_timers() {
        let mut engine = PipelineEngine::new(
            vec![Box::new(MockRecruitTask::new())],
            ScreenGraph::arknights_default(),
            SafetyPreGate::new(),
            ActionGuard::new(),
            AccountLedger::default(),
        );

        // 连续两次在 home 触发同边导航
        let _ = engine.tick(&world_at(1_000, Some("home")));
        let _ = engine.tick(&world_at(4_000, Some("home")));

        // 暂停恢复后重同步：清空导航边计数与安全计时，恢复后首帧不误判超时或卡死
        engine.on_resync(600_000);
        let resumed = engine.tick(&world_at(601_000, Some("home")));
        assert!(matches!(resumed.action, Action::Tap { .. }));
        assert_eq!(resumed.stop, None);
    }

    #[test]
    fn l1_dismisses_system_popups_throttled_and_failsafes_after_limit() {
        let mut engine = make_three_task_pipeline();

        // 1) announcement 发 Back 关闭
        let t1 = engine.tick(&world_at(1_000, Some("announcement")));
        assert_eq!(t1.action, Action::Back);
        assert!(t1.note.contains("L1"));

        // 2) 1200ms 节流窗内不重复狂发
        let t2 = engine.tick(&world_at(1_500, Some("announcement")));
        assert!(matches!(t2.action, Action::Wait { .. }));

        // 3) 超过 1200ms 但在 1800ms Back 冷却内：被 ActionGuard 冷却拦截，不计入重试次数
        let t3 = engine.tick(&world_at(2_400, Some("announcement")));
        assert!(matches!(t3.action, Action::Wait { .. }));
        assert!(t3.note.contains("冷却"));

        // 4) daily_checkin_reward 走顶部点击关闭
        let t4 = engine.tick(&world_at(3_000, Some("daily_checkin_reward")));
        assert!(matches!(t4.action, Action::Tap { .. }));

        // 5) 连续关闭至上限（共 6 次）后第 7 次触发 DismissTimeout 熔断
        for i in 2..MAX_L1_DISMISS_TRIES {
            let t = engine.tick(&world_at(3_000 + (i as u64) * 2_000, Some("daily_checkin_reward")));
            assert!(matches!(t.action, Action::Tap { .. }));
            assert_eq!(t.stop, None);
        }
        let fs = engine.tick(&world_at(16_000, Some("daily_checkin_reward")));
        assert_eq!(fs.stop, Some(StopReason::DismissTimeout));
        assert_eq!(fs.action, Action::PauseCapture);
        assert!(fs.cancel_pending);
    }

    #[test]
    fn l1_holds_single_frame_unknown_modal_without_passing_clicks_to_l2() {
        let mut engine = PipelineEngine::new(
            vec![Box::new(MockMissionsTask::new())],
            ScreenGraph::arknights_default(),
            SafetyPreGate::new(),
            ActionGuard::new(),
            AccountLedger::default(),
        );

        // 稳定屏仍停留在 missions（2-of-3 滞后窗），但单帧 Head B modal_overlay 已亮起且 raw_screen 未知
        let mut w = world_at(1_000, Some("missions"));
        w.raw_screen = None;
        w.flags.modal_overlay = 0.85;
        let held = engine.tick(&w);
        assert!(matches!(held.action, Action::Wait { .. }));
        assert!(held.note.contains("未知模态框守卫"));

        // 持续超过 12s 仍为未知模态框：必须升级 UnknownScreen FAIL_SAFE，绝不无限挂起
        let mut w_timeout = w.clone();
        w_timeout.now_ms = 13_500;
        let fs = engine.tick(&w_timeout);
        assert_eq!(fs.stop, Some(StopReason::UnknownScreen));
        assert_eq!(fs.action, Action::PauseCapture);
        assert!(fs.cancel_pending);

        // 若单帧 modal_overlay 是任务声明允许的 reward_popup，则放行给 L2
        let mut engine2 = PipelineEngine::new(
            vec![Box::new(MockMissionsTask::new())],
            ScreenGraph::arknights_default(),
            SafetyPreGate::new(),
            ActionGuard::new(),
            AccountLedger::default(),
        );
        let mut w_allowed = world_at(1_500, Some("missions"));
        w_allowed.raw_screen = Some("reward_popup".into());
        w_allowed.flags.modal_overlay = 0.90;
        let allowed = engine2.tick(&w_allowed);
        assert!(matches!(allowed.action, Action::Tap { .. }));
    }

    #[test]
    fn l1_triggers_drift_resync_when_popup_kicks_user_back_to_home() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        struct SpyTask {
            drift_count: Arc<AtomicUsize>,
        }
        impl DailyTask for SpyTask {
            fn id(&self) -> &'static str {
                "spy"
            }
            fn label(&self) -> &'static str {
                "观测任务"
            }
            fn reset(&mut self, _now_ms: u64) {}
            fn on_resync(&mut self, _now_ms: u64) {}
            fn on_drift_resync(&mut self, _now_ms: u64) {
                self.drift_count.fetch_add(1, Ordering::SeqCst);
            }
            fn tick(&mut self, _world: &WorldState, _ledger: &mut AccountLedger) -> TaskStep {
                TaskStep::Wait {
                    reason: "spy".into(),
                    rate: FrameRateMode::Low,
                }
            }
            fn progress_summary(&self) -> String {
                "spy".into()
            }
        }

        let drift_count = Arc::new(AtomicUsize::new(0));
        let mut engine = PipelineEngine::new(
            vec![Box::new(SpyTask {
                drift_count: Arc::clone(&drift_count),
            })],
            ScreenGraph::arknights_default(),
            SafetyPreGate::new(),
            ActionGuard::new(),
            AccountLedger::default(),
        );

        // 任务在 recruit 中运行
        let _ = engine.tick(&world_at(1_000, Some("recruit")));
        // 突然弹出 announcement，L1 接管关闭
        let p = engine.tick(&world_at(2_000, Some("announcement")));
        assert_eq!(p.action, Action::Back);
        assert_eq!(drift_count.load(Ordering::SeqCst), 0);

        // 弹窗关完被踢回 home（原在 recruit）→ 注入 on_drift_resync
        let _ = engine.tick(&world_at(4_000, Some("home")));
        assert_eq!(drift_count.load(Ordering::SeqCst), 1);
    }
}
