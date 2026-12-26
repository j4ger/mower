//! 刷理智作战子状态机（`FarmSanityTask`）。
//!
//! 为什么重写为强类型 `DailyTask` 而不是继续堆叠扁平边表：
//! - 支持「续刷上次作战」与「组合 `StageSelectTask` 寻字选关」双模式，复用同一套战斗/结算状态机；
//! - 在 `stage_detail` 画面稳定后通过异步 `NeedOcr` 实时校准当前理智与本关真实消耗（`-6/-18/-21/-36`），
//!   彻底告别硬编码 6 理智的误判；
//! - 理智不足或出现 `sanity_refill_potion`（且 `!allow_refill`）时返回 `TaskOutcome::Done`，
//!   让 `PipelineEngine` 继续执行后续不耗理智的日常任务（领任务/公招/信用商店），绝不阻塞整条日常计划；
//! - 结算期间严守“绝不盲点非预期屏”铁律，遇到 `dialog_confirm` 等未知弹窗立即 `Failed` 停机。

use crate::engine::task::{DailyTask, Expect, OcrRequest, TaskOutcome, TaskStep};
use crate::engine::world::{AccountLedger, AttentionItem, AttentionLevel, WorldState};
use crate::types::{
    stage_detail_cost_roi, stage_detail_sanity_roi, FrameRateMode, Pos, StopReason, NAV_BASE_H,
    NAV_BASE_W,
};
use crate::perception::ocr::{parse_sanity_text, parse_stage_cost_text};
use crate::tasks::stage_select::StageSelectTask;
use crate::Action;

/// 续刷上次作战时的多跳导航目标屏集合。
const RESUME_NAV_GOALS: &[&str] = &[
    "terminal",
    "stage_detail",
    "squad_prebattle",
    "battle_running",
    "battle_result_win",
];

/// `stage_detail` 理智读数 OCR 逻辑键。
pub const OCR_KEY_STAGE_SANITY: &str = "stage_sanity";
/// `stage_detail` 关卡消耗 OCR 逻辑键。
pub const OCR_KEY_STAGE_COST: &str = "stage_cost";

/// 理智读数最低置信度门槛（低于此值不覆盖账本）。
const SANITY_OCR_MIN_SCORE: f32 = 0.80;
/// 消耗读数最低置信度门槛。
const COST_OCR_MIN_SCORE: f32 = 0.75;
/// 单个 OCR 字段的最长等待时间（毫秒），超时后降级沿用配置/估算值，避免无 OCR 模型时死等。
const OCR_WAIT_TIMEOUT_MS: u64 = 5_000;
/// 战斗等待超时上限（5 分钟）。
const BATTLE_TIMEOUT_MS: u64 = 300_000;
/// 结算页连点节流间隔（毫秒），防止以帧率狂点多页掉落摘要。
const DISMISS_TAP_INTERVAL_MS: u64 = 1_500;
/// 结算阶段最长退出上限（90 秒）。
const DISMISS_TIMEOUT_MS: u64 = 90_000;
/// 导航总超时（毫秒）。
const NAV_TIMEOUT_MS: u64 = 30_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FarmPhase {
    /// 导航/选关/详情校准/战前编队。
    Prepare,
    /// 战斗进行中（低频 `FrameRateMode::Idle` 省电守望）。
    Battle,
    /// 战斗胜利结算与掉落弹窗退出期。
    Dismiss,
}

/// 刷理智作战任务。
pub struct FarmSanityTask {
    target_stage: Option<String>,
    max_rounds: u32,
    default_cost_per_round: u32,
    cost_per_round: u32,
    initial_sanity: Option<u32>,
    allow_refill: bool,

    phase: FarmPhase,
    rounds_done: u32,
    estimated_sanity: Option<u32>,
    spent_this_battle: bool,

    stage_selector: Option<StageSelectTask>,
    stage_selected: bool,

    sanity_checked_epoch: Option<u64>,
    cost_checked_epoch: Option<u64>,
    ocr_wait_since_ms: Option<u64>,

    battle_since_ms: Option<u64>,
    dismiss_since_ms: Option<u64>,
    last_dismiss_tap_ms: Option<u64>,
}

impl FarmSanityTask {
    /// 构造刷理智任务。`target_stage` 为 `None` 时走「续刷上次作战」，为 `Some(code)` 时组合 `StageSelectTask`。
    pub fn new(
        target_stage: Option<String>,
        max_rounds: u32,
        cost_per_round: u32,
        initial_sanity: Option<u32>,
        allow_refill: bool,
    ) -> Self {
        let normalized_stage = target_stage
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let stage_selector = normalized_stage.as_ref().map(StageSelectTask::new);
        let safe_cost = cost_per_round.max(1);
        Self {
            target_stage: normalized_stage,
            max_rounds,
            default_cost_per_round: safe_cost,
            cost_per_round: safe_cost,
            initial_sanity,
            allow_refill,
            phase: FarmPhase::Prepare,
            rounds_done: 0,
            estimated_sanity: initial_sanity,
            spent_this_battle: false,
            stage_selector,
            stage_selected: false,
            sanity_checked_epoch: None,
            cost_checked_epoch: None,
            ocr_wait_since_ms: None,
            battle_since_ms: None,
            dismiss_since_ms: None,
            last_dismiss_tap_ms: None,
        }
    }

    /// 已完成的完整作战轮数。
    pub fn rounds_done(&self) -> u32 {
        self.rounds_done
    }

    /// 当前采用的本关单轮理智消耗。
    pub fn current_cost_per_round(&self) -> u32 {
        self.cost_per_round
    }

    fn safe_frame(world: &WorldState) -> (u32, u32) {
        if world.frame_w == 0 || world.frame_h == 0 {
            (NAV_BASE_W, NAV_BASE_H)
        } else {
            (world.frame_w, world.frame_h)
        }
    }

    fn effective_sanity(&self, ledger: &AccountLedger) -> Option<u32> {
        ledger.sanity.map(|(cur, _)| cur).or(self.estimated_sanity)
    }

    fn effective_cost(&self, ledger: &AccountLedger) -> u32 {
        ledger.stage_cost.unwrap_or(self.cost_per_round).max(1)
    }

    fn sanity_exhausted_done() -> TaskStep {
        TaskStep::Finish(TaskOutcome::Done {
            summary: "理智不足，已收工".into(),
        })
    }

    fn handle_battle_failure(
        &self,
        screen: &str,
        world: &WorldState,
        ledger: &mut AccountLedger,
    ) -> TaskStep {
        let detail = format!("检测到 {screen}，代理指挥失误或作战失败，已立即停机保护");
        ledger.push_attention(AttentionItem {
            task_id: self.id().to_string(),
            level: AttentionLevel::Warning,
            title: "代理指挥失误或作战失败".into(),
            detail: detail.clone(),
            created_at_ms: world.now_ms,
        });
        TaskStep::Finish(TaskOutcome::Failed {
            stop: StopReason::BattleFailed,
            detail,
        })
    }

    fn enter_battle(&mut self, now_ms: u64, ledger: &mut AccountLedger) {
        self.phase = FarmPhase::Battle;
        self.battle_since_ms.get_or_insert(now_ms);
        self.dismiss_since_ms = None;
        self.last_dismiss_tap_ms = None;
        if !self.spent_this_battle {
            let cost = self.effective_cost(ledger);
            if let Some(est) = self.estimated_sanity.as_mut() {
                *est = est.saturating_sub(cost);
            }
            if let Some((cur, _)) = ledger.sanity.as_mut() {
                *cur = cur.saturating_sub(cost);
            }
            self.spent_this_battle = true;
        }
    }

    fn finish_one_round(&mut self, return_screen: &str) -> Option<TaskStep> {
        self.rounds_done += 1;
        self.phase = FarmPhase::Prepare;
        self.spent_this_battle = false;
        self.battle_since_ms = None;
        self.dismiss_since_ms = None;
        self.last_dismiss_tap_ms = None;
        self.ocr_wait_since_ms = None;

        // 指定关卡模式下，若结算后退到了地图或主页，需要重新经由 `StageSelectTask` 打开目标关；
        // 若直接回到 `stage_detail`，仍停留在同一目标关，可直接进入下一轮校准。
        if self.stage_selector.is_some() && return_screen != "stage_detail" {
            self.stage_selected = false;
            if let Some(selector) = self.stage_selector.as_mut() {
                selector.reset(0);
            }
        }

        if self.rounds_done >= self.max_rounds {
            return Some(TaskStep::Finish(TaskOutcome::Done {
                summary: format!("已完成 {} 轮作战", self.rounds_done),
            }));
        }
        None
    }

    fn handle_stage_detail(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
        if self.rounds_done >= self.max_rounds {
            return TaskStep::Finish(TaskOutcome::Done {
                summary: format!("已完成 {} 轮作战", self.rounds_done),
            });
        }

        // 详情抽屉滑入动画期间不发起 OCR 与点击，确保读数完整且不点偏。
        if !world.motion.is_settled {
            return TaskStep::Wait {
                reason: "等待关卡详情抽屉稳定".into(),
                rate: FrameRateMode::Low,
            };
        }

        let (fw, fh) = Self::safe_frame(world);

        // 1. 每个 `screen_epoch` 校准一次当前理智
        if self.sanity_checked_epoch != Some(world.screen_epoch) {
            if let Some(line) = world.ocr_line(OCR_KEY_STAGE_SANITY) {
                self.sanity_checked_epoch = Some(world.screen_epoch);
                self.ocr_wait_since_ms = None;
                if line.score >= SANITY_OCR_MIN_SCORE {
                    if let Some((cur, max)) = parse_sanity_text(&line.text) {
                        ledger.sanity = Some((cur, max));
                        self.estimated_sanity = Some(cur);
                    }
                }
            } else {
                let since = *self.ocr_wait_since_ms.get_or_insert(world.now_ms);
                if world.now_ms.saturating_sub(since) < OCR_WAIT_TIMEOUT_MS {
                    return TaskStep::NeedOcr(OcrRequest::rec_roi(
                        OCR_KEY_STAGE_SANITY,
                        stage_detail_sanity_roi(fw, fh),
                    ));
                }
                // 超时降级：不再阻塞，沿用已有账本或估算值
                self.sanity_checked_epoch = Some(world.screen_epoch);
                self.ocr_wait_since_ms = None;
            }
        }

        // 2. 每个 `screen_epoch` 校准一次本关真实消耗（覆盖默认的 6 理智）
        if self.cost_checked_epoch != Some(world.screen_epoch) {
            if let Some(line) = world.ocr_line(OCR_KEY_STAGE_COST) {
                self.cost_checked_epoch = Some(world.screen_epoch);
                self.ocr_wait_since_ms = None;
                if line.score >= COST_OCR_MIN_SCORE {
                    if let Some(cost) = parse_stage_cost_text(&line.text) {
                        ledger.stage_cost = Some(cost);
                        self.cost_per_round = cost;
                    }
                }
            } else {
                let since = *self.ocr_wait_since_ms.get_or_insert(world.now_ms);
                if world.now_ms.saturating_sub(since) < OCR_WAIT_TIMEOUT_MS {
                    return TaskStep::NeedOcr(OcrRequest::rec_roi(
                        OCR_KEY_STAGE_COST,
                        stage_detail_cost_roi(fw, fh),
                    ));
                }
                self.cost_checked_epoch = Some(world.screen_epoch);
                self.ocr_wait_since_ms = None;
            }
        }

        // 3. 预算闸：理智不足且不允许碎石/吃药时干净收工，绝不阻断后续日常任务
        let cost = self.effective_cost(ledger);
        if !self.allow_refill && self.effective_sanity(ledger).is_some_and(|cur| cur < cost) {
            return Self::sanity_exhausted_done();
        }

        // 4. 点击右下角蓝色「开始行动」进入编队确认页
        let (x, y) = Pos::Rel {
            anchor: "rb",
            dx: -194,
            dy: -86,
        }
        .resolve(fw, fh);
        TaskStep::Act {
            action: Action::Tap { x, y },
            expect: Expect::ScreenIn(&["squad_prebattle", "sanity_refill_potion"]),
            timeout_ms: 4_000,
            label: format!("点击关卡开始行动（消耗 {cost} 理智）"),
        }
    }

    fn handle_battle(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
        match world.stable_screen.as_deref() {
            Some("battle_running") => {
                let since = *self.battle_since_ms.get_or_insert(world.now_ms);
                if world.now_ms.saturating_sub(since) > BATTLE_TIMEOUT_MS {
                    return TaskStep::Finish(TaskOutcome::Failed {
                        stop: StopReason::BattleTimeout,
                        detail: format!(
                            "作战持续超过 {} 秒仍未结算，已安全停机",
                            BATTLE_TIMEOUT_MS / 1_000
                        ),
                    });
                }
                TaskStep::Wait {
                    reason: "作战进行中".into(),
                    rate: FrameRateMode::Idle,
                }
            }
            Some("battle_result_win" | "reward_popup") => {
                self.phase = FarmPhase::Dismiss;
                self.dismiss_since_ms = Some(world.now_ms);
                self.handle_dismiss(world, ledger)
            }
            Some("stage_detail" | "stage_map" | "home") => {
                let screen = world.stable_screen.as_deref().unwrap_or("stage_detail");
                if let Some(done) = self.finish_one_round(screen) {
                    return done;
                }
                self.handle_prepare(world, ledger)
            }
            None => {
                // 战斗切结算期间常出现短暂黑屏/过渡，沿用战斗超时守望而不盲点。
                let since = *self.battle_since_ms.get_or_insert(world.now_ms);
                if world.now_ms.saturating_sub(since) > BATTLE_TIMEOUT_MS {
                    return TaskStep::Finish(TaskOutcome::Failed {
                        stop: StopReason::BattleTimeout,
                        detail: "作战过渡画面持续超时，已安全停机".into(),
                    });
                }
                TaskStep::Wait {
                    reason: "等待作战画面恢复".into(),
                    rate: FrameRateMode::Idle,
                }
            }
            Some(unexpected) => TaskStep::Finish(TaskOutcome::Failed {
                stop: StopReason::UnknownScreen,
                detail: format!("作战期出现非预期界面({unexpected})，禁止盲点"),
            }),
        }
    }

    fn handle_dismiss(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
        let dismiss_since = *self.dismiss_since_ms.get_or_insert(world.now_ms);
        match world.stable_screen.as_deref() {
            Some("battle_result_win" | "reward_popup") => {
                if world.now_ms.saturating_sub(dismiss_since) > DISMISS_TIMEOUT_MS {
                    return TaskStep::Finish(TaskOutcome::Failed {
                        stop: StopReason::DismissTimeout,
                        detail: "结算页超时未能退出，已安全停机".into(),
                    });
                }
                if let Some(last_tap) = self.last_dismiss_tap_ms {
                    if world.now_ms.saturating_sub(last_tap) < DISMISS_TAP_INTERVAL_MS {
                        return TaskStep::Wait {
                            reason: "结算点击节流等待中".into(),
                            rate: FrameRateMode::Low,
                        };
                    }
                }
                let (fw, fh) = Self::safe_frame(world);
                let (x, y) = Pos::Rel {
                    anchor: "ct",
                    dx: 0,
                    dy: 180,
                }
                .resolve(fw, fh);
                self.last_dismiss_tap_ms = Some(world.now_ms);
                TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ElapsedMs(DISMISS_TAP_INTERVAL_MS),
                    timeout_ms: 2_500,
                    label: "点击顶部安全区关闭结算/掉落弹窗".into(),
                }
            }
            Some("stage_detail" | "stage_map" | "home") => {
                let screen = world.stable_screen.as_deref().unwrap_or("stage_detail");
                if let Some(done) = self.finish_one_round(screen) {
                    return done;
                }
                self.handle_prepare(world, ledger)
            }
            None => {
                // 多页掉落之间偶发短暂无识别帧：绝不盲点，仅观察等待至超时停机。
                if world.now_ms.saturating_sub(dismiss_since) > DISMISS_TIMEOUT_MS {
                    return TaskStep::Finish(TaskOutcome::Failed {
                        stop: StopReason::DismissTimeout,
                        detail: "结算过渡未知屏超时，已安全停机".into(),
                    });
                }
                TaskStep::Wait {
                    reason: "结算过渡观察中".into(),
                    rate: FrameRateMode::Low,
                }
            }
            Some(unexpected) => {
                // 严守安全红线：结算期若跳出 `dialog_confirm` 等非预期已知屏，禁止继续点结算位。
                TaskStep::Finish(TaskOutcome::Failed {
                    stop: StopReason::UnknownScreen,
                    detail: format!("结算期出现非预期界面({unexpected})，禁止盲点"),
                })
            }
        }
    }

    fn handle_prepare(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
        if self.rounds_done >= self.max_rounds {
            return TaskStep::Finish(TaskOutcome::Done {
                summary: format!("已完成 {} 轮作战", self.rounds_done),
            });
        }

        // 若已在战前编队、战斗或结算屏，直接顺势接管，避免无意义退出重进。
        match world.stable_screen.as_deref() {
            Some("battle_running") => {
                self.enter_battle(world.now_ms, ledger);
                return self.handle_battle(world, ledger);
            }
            Some("battle_result_win") => {
                self.phase = FarmPhase::Dismiss;
                self.dismiss_since_ms = Some(world.now_ms);
                return self.handle_dismiss(world, ledger);
            }
            Some("squad_prebattle") => {
                let cost = self.effective_cost(ledger);
                if !self.allow_refill && self.effective_sanity(ledger).is_some_and(|cur| cur < cost)
                {
                    return Self::sanity_exhausted_done();
                }
                let (fw, fh) = Self::safe_frame(world);
                let (x, y) = Pos::Rel {
                    anchor: "cc",
                    dx: 644,
                    dy: 203,
                }
                .resolve(fw, fh);
                return TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(&["battle_running"]),
                    timeout_ms: 5_000,
                    label: "点击编队界面开始行动".into(),
                };
            }
            _ => {}
        }

        // 指定关卡模式：先委托内部 `StageSelectTask` 打开目标关 `stage_detail`。
        if !self.stage_selected {
            if let Some(selector) = self.stage_selector.as_mut() {
                match selector.tick(world, ledger) {
                    TaskStep::Finish(TaskOutcome::Done { .. }) => {
                        self.stage_selected = true;
                        // 选关完成当天即处于 `stage_detail`，直接进入详情校准。
                    }
                    other => return other,
                }
            }
        }

        match world.stable_screen.as_deref() {
            Some("stage_detail") => self.handle_stage_detail(world, ledger),
            Some("terminal") if self.stage_selector.is_none() => {
                let (fw, fh) = Self::safe_frame(world);
                let (x, y) = Pos::Rel {
                    anchor: "cb",
                    dx: 656,
                    dy: -199,
                }
                .resolve(fw, fh);
                TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(&["stage_detail"]),
                    timeout_ms: 4_000,
                    label: "点击终端「前往上一次作战」".into(),
                }
            }
            _ => TaskStep::NavigateTo {
                goals: RESUME_NAV_GOALS,
                timeout_ms: NAV_TIMEOUT_MS,
            },
        }
    }
}

impl DailyTask for FarmSanityTask {
    fn id(&self) -> &'static str {
        "farm_sanity"
    }

    fn label(&self) -> &'static str {
        "刷理智作战"
    }

    fn reset(&mut self, now_ms: u64) {
        self.cost_per_round = self.default_cost_per_round;
        self.phase = FarmPhase::Prepare;
        self.rounds_done = 0;
        self.estimated_sanity = self.initial_sanity;
        self.spent_this_battle = false;
        self.stage_selected = false;
        self.sanity_checked_epoch = None;
        self.cost_checked_epoch = None;
        self.ocr_wait_since_ms = None;
        self.battle_since_ms = None;
        self.dismiss_since_ms = None;
        self.last_dismiss_tap_ms = None;
        if let Some(selector) = self.stage_selector.as_mut() {
            selector.reset(now_ms);
        }
    }

    fn on_resync(&mut self, now_ms: u64) {
        // 遵守“恢复一律重同步”铁律：平移全部超时基线并清零瞬时 OCR/节流计时，保留已刷轮数。
        if self.battle_since_ms.is_some() {
            self.battle_since_ms = Some(now_ms);
        }
        if self.dismiss_since_ms.is_some() {
            self.dismiss_since_ms = Some(now_ms);
        }
        self.last_dismiss_tap_ms = None;
        self.ocr_wait_since_ms = None;
        self.sanity_checked_epoch = None;
        self.cost_checked_epoch = None;
        if let Some(selector) = self.stage_selector.as_mut() {
            selector.on_resync(now_ms);
        }
    }

    fn tick(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
        // 同步配置初始理智到空账本，但不覆盖上游更精确的 OCR 读数
        if ledger.sanity.is_none() {
            if let Some(init) = self.initial_sanity {
                self.estimated_sanity.get_or_insert(init);
            }
        }

        // 最高优先级业务拦截：代理失误/战斗失败立即停机；理智药弹窗在未开代充时干净收工。
        if let Some(screen) = world.stable_screen.as_deref() {
            if matches!(screen, "battle_proxy_mistake_dialog" | "battle_result_fail") {
                return self.handle_battle_failure(screen, world, ledger);
            }
            if screen == "sanity_refill_potion" && !self.allow_refill {
                return Self::sanity_exhausted_done();
            }
        }

        match self.phase {
            FarmPhase::Prepare => self.handle_prepare(world, ledger),
            FarmPhase::Battle => self.handle_battle(world, ledger),
            FarmPhase::Dismiss => self.handle_dismiss(world, ledger),
        }
    }

    fn progress_summary(&self) -> String {
        let stage_tag = self.target_stage.as_deref().unwrap_or("上次作战");
        format!(
            "{stage_tag} {}/{} 轮 (-{}理智)",
            self.rounds_done, self.max_rounds, self.cost_per_round
        )
    }

    fn frame_rate_hint(&self) -> FrameRateMode {
        match self.phase {
            FarmPhase::Battle => FrameRateMode::Idle,
            FarmPhase::Prepare | FarmPhase::Dismiss => FrameRateMode::Low,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perception::motion::MotionState;
    use crate::engine::world::{OcrResultKind, OcrSnapshot};
    use crate::perception::ocr::OcrLine;

    fn world_at(now_ms: u64, screen: &str, epoch: u64) -> WorldState {
        WorldState {
            now_ms,
            frame_w: NAV_BASE_W,
            frame_h: NAV_BASE_H,
            stable_screen: Some(screen.to_string()),
            screen_epoch: epoch,
            motion: MotionState {
                changed_ratio: 0.0,
                still_for_ms: 400,
                is_settled: true,
            },
            ..Default::default()
        }
    }

    fn insert_line(world: &mut WorldState, req_id: u64, key: &str, text: &str) {
        world.insert_ocr(OcrSnapshot {
            request_id: req_id,
            screen_epoch: world.screen_epoch,
            key: key.to_string(),
            result: OcrResultKind::Line(OcrLine {
                text: text.to_string(),
                score: 0.98,
                infer_ms: 8.0,
            }),
            collected_at_ms: world.now_ms,
        });
    }

    #[test]
    fn two_round_loop_calibrates_18_sanity_cost_and_throttles_dismiss() {
        let mut task = FarmSanityTask::new(None, 2, 6, None, false);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        let mut now = 1_000u64;
        let mut epoch = 1u64;

        // 1) 主页 → NavigateTo；终端 → 点击「前往上一次作战」
        let home = world_at(now, "home", epoch);
        assert!(matches!(
            task.tick(&home, &mut ledger),
            TaskStep::NavigateTo { .. }
        ));

        now += 1_000;
        epoch += 1;
        let terminal = world_at(now, "terminal", epoch);
        assert!(matches!(
            task.tick(&terminal, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));

        for round in 0..2u32 {
            // 2) 进入 stage_detail，按序请求 stage_sanity 与 stage_cost OCR，把默认 6 校准为 18
            now += 2_000;
            epoch += 1;
            let mut detail = world_at(now, "stage_detail", epoch);
            match task.tick(&detail, &mut ledger) {
                TaskStep::NeedOcr(req) => assert_eq!(req.key, OCR_KEY_STAGE_SANITY),
                other => panic!("第 {round} 轮应请求理智 OCR，实得 {other:?}"),
            }

            let cur_sanity = 60 - round * 18;
            insert_line(
                &mut detail,
                100 + round as u64 * 2,
                OCR_KEY_STAGE_SANITY,
                &format!("{cur_sanity}/135"),
            );
            match task.tick(&detail, &mut ledger) {
                TaskStep::NeedOcr(req) => assert_eq!(req.key, OCR_KEY_STAGE_COST),
                other => panic!("第 {round} 轮应请求关卡消耗 OCR，实得 {other:?}"),
            }

            insert_line(
                &mut detail,
                101 + round as u64 * 2,
                OCR_KEY_STAGE_COST,
                "-18",
            );
            match task.tick(&detail, &mut ledger) {
                TaskStep::Act {
                    action: Action::Tap { .. },
                    ..
                } => {}
                other => panic!("第 {round} 轮校准后应点开始行动，实得 {other:?}"),
            }
            assert_eq!(ledger.sanity, Some((cur_sanity, 135)));
            assert_eq!(ledger.stage_cost, Some(18));
            assert_eq!(task.current_cost_per_round(), 18);

            // 3) 编队确认 → 开战（战斗期间帧率降为 Idle）
            now += 1_500;
            epoch += 1;
            let squad = world_at(now, "squad_prebattle", epoch);
            assert!(matches!(
                task.tick(&squad, &mut ledger),
                TaskStep::Act {
                    action: Action::Tap { .. },
                    ..
                }
            ));

            now += 2_000;
            epoch += 1;
            let battle = world_at(now, "battle_running", epoch);
            assert!(matches!(
                task.tick(&battle, &mut ledger),
                TaskStep::Wait {
                    rate: FrameRateMode::Idle,
                    ..
                }
            ));
            assert_eq!(task.frame_rate_hint(), FrameRateMode::Idle);

            // 4) 胜利结算 + 掉落弹窗：验证 1.5s 节流
            now += 60_000;
            epoch += 1;
            let win = world_at(now, "battle_result_win", epoch);
            assert!(matches!(
                task.tick(&win, &mut ledger),
                TaskStep::Act {
                    action: Action::Tap { .. },
                    ..
                }
            ));

            // 500ms 内处于节流窗口，不得连点
            let win_soon = world_at(now + 500, "battle_result_win", epoch);
            assert!(matches!(
                task.tick(&win_soon, &mut ledger),
                TaskStep::Wait { .. }
            ));

            // 1600ms 后弹出 reward_popup，允许再次点击
            now += 1_600;
            epoch += 1;
            let popup = world_at(now, "reward_popup", epoch);
            assert!(matches!(
                task.tick(&popup, &mut ledger),
                TaskStep::Act {
                    action: Action::Tap { .. },
                    ..
                }
            ));

            // 5) 回到 stage_detail，轮数 +1；第 2 轮完成直接 Done
            now += 2_000;
            epoch += 1;
            let back_detail = world_at(now, "stage_detail", epoch);
            let step = task.tick(&back_detail, &mut ledger);
            if round == 1 {
                assert!(matches!(step, TaskStep::Finish(TaskOutcome::Done { .. })));
            } else {
                // 第 1 轮结束后直接进入下一轮 OCR 校准
                assert!(matches!(step, TaskStep::NeedOcr(_)));
            }
        }

        assert_eq!(task.rounds_done(), 2);
    }

    #[test]
    fn sanity_refill_potion_and_low_ocr_sanity_finish_cleanly_as_done() {
        // 场景 A：遇到理智恢复弹窗且未开代充 → 干净 Done，不阻塞后续日常任务
        let mut task = FarmSanityTask::new(None, 5, 18, Some(100), false);
        let mut ledger = AccountLedger::default();
        task.reset(0);
        let potion = world_at(1_000, "sanity_refill_potion", 1);
        assert_eq!(
            task.tick(&potion, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done {
                summary: "理智不足，已收工".into(),
            })
        );

        // 场景 B：OCR 实读 12/135 且本关消耗 18 → 干净 Done
        let mut task2 = FarmSanityTask::new(None, 5, 6, None, false);
        let mut ledger2 = AccountLedger::default();
        task2.reset(0);
        let mut detail = world_at(2_000, "stage_detail", 2);
        insert_line(&mut detail, 1, OCR_KEY_STAGE_SANITY, "12/135");
        let _ = task2.tick(&detail, &mut ledger2);
        insert_line(&mut detail, 2, OCR_KEY_STAGE_COST, "-18");
        assert_eq!(
            task2.tick(&detail, &mut ledger2),
            TaskStep::Finish(TaskOutcome::Done {
                summary: "理智不足，已收工".into(),
            })
        );
    }

    #[test]
    fn proxy_mistake_dialog_and_unexpected_dismiss_screen_fail_safely() {
        let mut task = FarmSanityTask::new(None, 5, 6, Some(100), false);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 战斗期间遇代理指挥失误弹窗 → 写 Warning 并返回 BattleFailed
        let battle = world_at(1_000, "battle_running", 1);
        let _ = task.tick(&battle, &mut ledger);

        let mistake = world_at(5_000, "battle_proxy_mistake_dialog", 2);
        match task.tick(&mistake, &mut ledger) {
            TaskStep::Finish(TaskOutcome::Failed { stop, .. }) => {
                assert_eq!(stop, StopReason::BattleFailed);
            }
            other => panic!("代理失误弹窗应立即 BattleFailed，实得 {other:?}"),
        }
        assert_eq!(ledger.attentions.len(), 1);
        assert_eq!(ledger.attentions[0].level, AttentionLevel::Warning);

        // 结算期出现 dialog_confirm 绝不盲点，直接 UnknownScreen 停机
        let mut task2 = FarmSanityTask::new(None, 5, 6, Some(100), false);
        let mut ledger2 = AccountLedger::default();
        task2.reset(0);
        let win = world_at(1_000, "battle_result_win", 1);
        assert!(matches!(
            task2.tick(&win, &mut ledger2),
            TaskStep::Act { .. }
        ));
        let dialog = world_at(3_000, "dialog_confirm", 2);
        assert!(matches!(
            task2.tick(&dialog, &mut ledger2),
            TaskStep::Finish(TaskOutcome::Failed {
                stop: StopReason::UnknownScreen,
                ..
            })
        ));
    }
}
