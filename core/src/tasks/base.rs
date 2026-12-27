//! 协程版基建日常任务（`BaseTask`：待办一键收菜 + 疲劳换班巡检 + 会客室线索收发）。
//!
//! 为什么采用 `CoroTask` + `checkpoint` 持久/瞬时态分离结构：
//! - 基建流程包含待办抽屉收菜、进驻总览巡检与会客室线索三条独立子流程，任何中途切后台（`External`）
//!   或弹窗漂移（`Drift`）都不应丢失已完成子项，否则会重复开关抽屉或反复进入进驻总览；
//! - 结合 `WorldState.probes` 局部小控件探针（待办铃铛青蓝高亮、进驻总览橙红角标、低心情红/橙条计数），
//!   在无待办/无疲劳时零无效点击快速收工，严守「宁停不乱点」与绝不触碰任何 `danger_*` 屏的红线。

use crate::engine::coro::{CoroResult, CoroTask, ResyncCause, StepErr, TaskCtx};
use crate::engine::strategy::{BaseStrategy, MAX_BASE_COLLECT_TAPS, MAX_BASE_ROOMS_PER_RUN};
use crate::engine::task::{DailyTask, Expect, LastStepFeedback, TaskOutcome, TaskStep};
use crate::engine::world::{AccountLedger, AttentionItem, AttentionLevel, WorldState};
use crate::types::{FrameRateMode, Pos, StopReason};
use crate::Action;

const NAV_TIMEOUT_MS: u64 = 20_000;
const MAX_DRIFT_RESYNCS: u32 = 5;
const MAX_REWARD_DISMISSES: u32 = 5;

/// `base_overview` 右上角待办铃铛入口。
const BASE_BELL_BTN: Pos = Pos::Rel {
    anchor: "rt",
    dx: -95,
    dy: 140,
};
/// `base_notification_drawer` 底部左侧一键收获/交付/信赖按钮（收完后右侧按钮自动左移至此位）。
const BASE_DRAWER_COLLECT_BTN: Pos = Pos::Rel {
    anchor: "lb",
    dx: 260,
    dy: -60,
};
/// `base_overview` 左上角「进驻总览」按钮。
const BASE_ASSIGN_OVERVIEW_BTN: Pos = Pos::Rel {
    anchor: "lt",
    dx: 190,
    dy: 165,
};
/// `base_assign_overview` 首个房间进驻入口（右侧靠上干员槽区）。
const BASE_ASSIGN_FIRST_ROOM_BTN: Pos = Pos::Rel {
    anchor: "rc",
    dx: -180,
    dy: -160,
};
/// `base_room_assign` 右下角「清空选择」按钮。
const BASE_ROOM_CLEAR_BTN: Pos = Pos::Rel {
    anchor: "rb",
    dx: -360,
    dy: -60,
};
/// `base_room_assign` 右下角「确认」按钮。
const BASE_ROOM_CONFIRM_BTN: Pos = Pos::Rel {
    anchor: "rb",
    dx: -140,
    dy: -60,
};
/// `base_overview` 右上翼会客室入口。
const BASE_RECEPTION_ENTRY_BTN: Pos = Pos::Rel {
    anchor: "rt",
    dx: -360,
    dy: 290,
};
/// `base_room_reception` 左下「线索」按钮。
const BASE_RECEPTION_CLUES_BTN: Pos = Pos::Rel {
    anchor: "lb",
    dx: 185,
    dy: -95,
};
/// `base_reception_clues` 右侧「接收线索」页签。
const BASE_CLUES_RECEIVE_TAB: Pos = Pos::Rel {
    anchor: "rt",
    dx: -110,
    dy: 240,
};
/// `base_clues_receive` 右下角「全部接收」按钮。
const BASE_CLUES_RECEIVE_ALL_BTN: Pos = Pos::Rel {
    anchor: "rb",
    dx: -210,
    dy: -75,
};

/// 基建日常任务配置（可直接从外置纯数据策略 `BaseStrategy` 构造）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseTaskConfig {
    pub collect_notifications: bool,
    pub shift_tired_operators: bool,
    pub visit_clues: bool,
    pub use_drones: bool,
    pub max_collect_taps: u8,
    pub max_rooms_per_run: u8,
}

impl Default for BaseTaskConfig {
    fn default() -> Self {
        Self::from(&BaseStrategy::default())
    }
}

impl From<&BaseStrategy> for BaseTaskConfig {
    fn from(s: &BaseStrategy) -> Self {
        Self {
            collect_notifications: s.collect_notifications,
            shift_tired_operators: s.shift_tired_operators,
            visit_clues: s.visit_clues,
            use_drones: s.use_drones,
            max_collect_taps: s.max_collect_taps.min(MAX_BASE_COLLECT_TAPS),
            max_rooms_per_run: s.max_rooms_per_run.min(MAX_BASE_ROOMS_PER_RUN),
        }
    }
}

impl From<BaseStrategy> for BaseTaskConfig {
    fn from(s: BaseStrategy) -> Self {
        Self::from(&s)
    }
}

#[derive(Default)]
struct DurableProgress {
    notifications_done: bool,
    collect_taps: u8,
    shift_done: bool,
    low_mood_detected: u8,
    rooms_inspected: u8,
    rooms_shifted: u8,
    clues_done: bool,
    clues_received: bool,
}

impl DurableProgress {
    fn progress_epoch(&self) -> u16 {
        u16::from(self.notifications_done)
            + u16::from(self.shift_done) * 2
            + u16::from(self.clues_done) * 4
            + u16::from(self.collect_taps) * 8
            + u16::from(self.rooms_inspected) * 128
    }
}

/// 协程驱动的基建日常任务（`DailyTask: Send`）。
pub struct BaseTask {
    inner: CoroTask,
}

impl Default for BaseTask {
    fn default() -> Self {
        Self::new(BaseTaskConfig::default())
    }
}

impl BaseTask {
    /// 使用指定配置构造基建任务。
    pub fn new(config: BaseTaskConfig) -> Self {
        let inner = CoroTask::new(
            "base",
            "基建收菜与换班",
            "基",
            move |ctx, _now_ms| run_base_task(ctx, config.clone()),
        );
        Self { inner }
    }

    /// 直接从外置策略 `BaseStrategy` 构造基建任务。
    pub fn from_strategy(strategy: &BaseStrategy) -> Self {
        Self::new(BaseTaskConfig::from(strategy))
    }
}

impl DailyTask for BaseTask {
    fn id(&self) -> &'static str {
        self.inner.id()
    }

    fn label(&self) -> &'static str {
        self.inner.label()
    }

    fn status_glyph(&self) -> &'static str {
        self.inner.status_glyph()
    }

    fn allowed_modals(&self) -> &'static [&'static str] {
        self.inner.allowed_modals()
    }

    fn reset(&mut self, now_ms: u64) {
        self.inner.reset(now_ms);
    }

    fn on_resync(&mut self, now_ms: u64) {
        self.inner.on_resync(now_ms);
    }

    fn on_drift_resync(&mut self, now_ms: u64) {
        self.inner.on_drift_resync(now_ms);
    }

    fn on_step_feedback(&mut self, feedback: LastStepFeedback) {
        self.inner.on_step_feedback(feedback);
    }

    fn tick(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
        self.inner.tick(world, ledger)
    }

    fn progress_summary(&self) -> String {
        self.inner.progress_summary()
    }

    fn frame_rate_hint(&self) -> FrameRateMode {
        self.inner.frame_rate_hint()
    }
}

async fn run_base_task(ctx: TaskCtx, cfg: BaseTaskConfig) -> TaskOutcome {
    if !cfg.collect_notifications && !cfg.shift_tired_operators && !cfg.visit_clues {
        ctx.set_phase("基建子项均未启用");
        return TaskOutcome::Skipped {
            reason: "基建所有子项均已关闭".into(),
        };
    }

    let mut durable = DurableProgress::default();
    let mut drift_budget = MAX_DRIFT_RESYNCS;

    loop {
        let prev_epoch = durable.progress_epoch();
        match run_from_checkpoint(&ctx, &cfg, &mut durable).await {
            Ok(outcome) => return outcome,
            Err(StepErr::Resync(ResyncCause::External)) => {
                // 切后台/开关面板属于合法外部中断，不扣减漂移预算，保留 durable 已完成子项
            }
            Err(StepErr::Resync(ResyncCause::Drift)) => {
                if durable.progress_epoch() != prev_epoch {
                    drift_budget = MAX_DRIFT_RESYNCS;
                } else if drift_budget == 0 {
                    return TaskOutcome::Failed {
                        stop: StopReason::StepStuck,
                        detail: "基建任务连续非预期跳屏重同步超过上限".into(),
                    };
                } else {
                    drift_budget -= 1;
                }
            }
            Err(StepErr::Fatal { stop, detail }) => {
                return TaskOutcome::Failed { stop, detail };
            }
        }
    }
}

async fn run_from_checkpoint(
    ctx: &TaskCtx,
    cfg: &BaseTaskConfig,
    durable: &mut DurableProgress,
) -> CoroResult<TaskOutcome> {
    // 1. 统一先导航至基建总览并等待落定
    ctx.goto(&["base_overview"], NAV_TIMEOUT_MS).await?;
    let _ = ctx.wait_settled(Some("base_overview"), 2_000).await?;

    // 2. 待办抽屉一键收菜（产物 / 订单交付 / 干员信赖）
    if cfg.collect_notifications && !durable.notifications_done {
        collect_base_notifications(ctx, cfg, durable).await?;
    }

    // 3. 疲劳干员换班巡检（进驻总览 + 低心情探针 + 有界退出）
    if cfg.shift_tired_operators && !durable.shift_done {
        inspect_and_shift_tired(ctx, cfg, durable).await?;
    }

    // 4. 会客室线索收发
    if cfg.visit_clues && !durable.clues_done {
        visit_reception_clues(ctx, durable).await?;
    }

    ctx.set_phase("基建日常已完成");
    let drone_note = if cfg.use_drones {
        "/ 无人机=待手工"
    } else {
        ""
    };
    Ok(TaskOutcome::Done {
        summary: format!(
            "收菜={}次 / 疲劳巡检={}间(低心情{}, 换班{}) / 线索={}{}",
            durable.collect_taps,
            durable.rooms_inspected,
            durable.low_mood_detected,
            durable.rooms_shifted,
            if durable.clues_received {
                "已查收"
            } else if cfg.visit_clues {
                "已巡检"
            } else {
                "跳过"
            },
            drone_note
        ),
    })
}

async fn collect_base_notifications(
    ctx: &TaskCtx,
    cfg: &BaseTaskConfig,
    durable: &mut DurableProgress,
) -> CoroResult<()> {
    ctx.goto(&["base_overview"], NAV_TIMEOUT_MS).await?;
    let _ = ctx.wait_settled(Some("base_overview"), 1_500).await?;

    let bell_active = ctx.with_world(|w| w.probes.base_bell_active);
    if bell_active == Some(false) {
        ctx.set_phase("无基建待办铃铛，跳过收菜");
        durable.notifications_done = true;
        return Ok(());
    }

    ctx.set_phase("打开基建待办抽屉");
    ctx.tap(
        BASE_BELL_BTN,
        Expect::ScreenIn(&["base_notification_drawer"]),
        3_500,
        "点击右上角基建待办铃铛",
    )
    .await?;

    if !ctx.is_screen("base_notification_drawer") {
        // 抽屉未展开说明当前实际无待办条目，干净收敛避免死循环
        durable.notifications_done = true;
        return Ok(());
    }

    let _ = ctx
        .wait_settled(Some("base_notification_drawer"), 1_500)
        .await?;

    let max_taps = cfg.max_collect_taps.min(MAX_BASE_COLLECT_TAPS);
    let mut no_reward_streak: u8 = 0;

    while durable.collect_taps < max_taps && ctx.is_screen("base_notification_drawer") {
        durable.collect_taps += 1;
        ctx.set_phase(format!(
            "基建一键收菜 ({}/{})",
            durable.collect_taps, max_taps
        ));
        let _ = ctx
            .tap(
                BASE_DRAWER_COLLECT_BTN,
                Expect::ScreenIn(&["reward_popup", "base_overview"]),
                1_800,
                "点击基建待办一键收获/交付/信赖",
            )
            .await?;

        if ctx.is_screen("reward_popup") {
            no_reward_streak = 0;
            let _ = ctx
                .dismiss_rewards(
                    &["base_notification_drawer", "base_overview"],
                    MAX_REWARD_DISMISSES,
                    "收起基建收菜奖励弹窗",
                )
                .await?;
            continue;
        }
        if ctx.is_screen("base_overview") {
            break;
        }
        if !ctx.is_screen("base_notification_drawer") {
            return Err(StepErr::Resync(ResyncCause::Drift));
        }

        // 未弹奖励且仍留在抽屉内（可能是信赖轻提示或已无可领项）：连续 2 次即有界收敛
        no_reward_streak += 1;
        if no_reward_streak >= 2 {
            break;
        }
    }

    // 关闭待办抽屉并确保回到 base_overview
    if ctx.is_screen("base_notification_drawer") {
        ctx.set_phase("收起基建待办抽屉");
        ctx.act(
            Action::Back,
            Expect::ScreenIn(&["base_overview"]),
            3_000,
            "关闭基建待办抽屉",
        )
        .await?;
    }
    if !ctx.is_screen("base_overview") {
        ctx.goto(&["base_overview"], NAV_TIMEOUT_MS).await?;
    }
    durable.notifications_done = true;
    Ok(())
}

async fn inspect_and_shift_tired(
    ctx: &TaskCtx,
    cfg: &BaseTaskConfig,
    durable: &mut DurableProgress,
) -> CoroResult<()> {
    ctx.goto(&["base_overview"], NAV_TIMEOUT_MS).await?;
    let _ = ctx.wait_settled(Some("base_overview"), 1_500).await?;

    let assign_alert = ctx.with_world(|w| w.probes.base_assign_alert);
    if assign_alert == Some(false) {
        ctx.set_phase("无疲劳干员角标，跳过换班巡检");
        durable.shift_done = true;
        return Ok(());
    }

    ctx.set_phase("进入进驻总览巡检疲劳干员");
    ctx.tap(
        BASE_ASSIGN_OVERVIEW_BTN,
        Expect::ScreenIn(&["base_assign_overview"]),
        3_500,
        "点击左上「进驻总览」",
    )
    .await?;

    if ctx.is_screen("base_assign_overview") {
        let _ = ctx.wait_settled(Some("base_assign_overview"), 2_000).await?;
        let low_mood = ctx.with_world(|w| w.probes.low_mood_count);
        durable.low_mood_detected = durable.low_mood_detected.max(low_mood);

        let room_budget = cfg.max_rooms_per_run.min(MAX_BASE_ROOMS_PER_RUN);
        if low_mood > 0 && room_budget > 0 && durable.rooms_inspected < room_budget {
            ctx.set_phase(format!("发现 {low_mood} 名低心情干员，尝试进房核查"));
            ctx.tap(
                BASE_ASSIGN_FIRST_ROOM_BTN,
                Expect::ScreenIn(&["base_room_assign"]),
                2_500,
                "进入房间进驻页核查低心情干员",
            )
            .await?;

            durable.rooms_inspected = durable.rooms_inspected.saturating_add(1);

            if ctx.is_screen("base_room_assign") {
                let _ = ctx.wait_settled(Some("base_room_assign"), 1_500).await?;
                let room_low = ctx.with_world(|w| w.probes.low_mood_count);
                if room_low > 0 {
                    // 仅在房间内明确探到低心情条时才执行撤下与确认，严守「宁停不乱点」
                    ctx.set_phase("撤下低心情干员并确认");
                    ctx.tap(
                        BASE_ROOM_CLEAR_BTN,
                        Expect::ElapsedMs(600),
                        2_000,
                        "清空当前房间低心情干员选择",
                    )
                    .await?;
                    ctx.tap(
                        BASE_ROOM_CONFIRM_BTN,
                        Expect::ScreenIn(&["base_assign_overview", "base_overview"]),
                        2_500,
                        "确认房间干员变更",
                    )
                    .await?;
                    durable.rooms_shifted = durable.rooms_shifted.saturating_add(1);
                } else {
                    ctx.act(
                        Action::Back,
                        Expect::ScreenIn(&["base_assign_overview", "base_overview"]),
                        2_500,
                        "当前房间无低心情干员，安全返回",
                    )
                    .await?;
                }
            }
        }

        if durable.low_mood_detected > 0 || assign_alert == Some(true) {
            let detail = if durable.low_mood_detected > 0 {
                format!(
                    "进驻总览扫描到 {} 名低心情干员（已核查 {} 间，已撤下/换班 {} 间）",
                    durable.low_mood_detected, durable.rooms_inspected, durable.rooms_shifted
                )
            } else {
                "进驻总览存在疲劳提示角标，当前首屏未扫描到红条，建议检查宿舍/下层设施".into()
            };
            ctx.push_attention(AttentionItem {
                task_id: "base".into(),
                level: AttentionLevel::Info,
                title: "基建疲劳干员巡检".into(),
                detail,
                created_at_ms: ctx.now_ms(),
            });
        }
    }

    ctx.goto(&["base_overview"], NAV_TIMEOUT_MS).await?;
    durable.shift_done = true;
    Ok(())
}

async fn visit_reception_clues(ctx: &TaskCtx, durable: &mut DurableProgress) -> CoroResult<()> {
    ctx.goto(&["base_overview"], NAV_TIMEOUT_MS).await?;
    let _ = ctx.wait_settled(Some("base_overview"), 1_500).await?;

    ctx.set_phase("进入会客室检查线索");
    ctx.tap(
        BASE_RECEPTION_ENTRY_BTN,
        Expect::ScreenIn(&["base_room_reception", "base_reception_clues"]),
        3_500,
        "点击会客室入口",
    )
    .await?;

    if ctx.is_screen("base_room_reception") {
        let _ = ctx.wait_settled(Some("base_room_reception"), 1_500).await?;
        ctx.tap(
            BASE_RECEPTION_CLUES_BTN,
            Expect::ScreenIn(&["base_reception_clues"]),
            3_000,
            "打开会客室线索交流页",
        )
        .await?;
    }

    if ctx.is_screen("base_reception_clues") {
        let _ = ctx.wait_settled(Some("base_reception_clues"), 1_500).await?;
        ctx.set_phase("收取好友赠送线索");
        ctx.tap(
            BASE_CLUES_RECEIVE_TAB,
            Expect::ScreenIn(&["base_clues_receive"]),
            2_500,
            "打开接收线索列表",
        )
        .await?;

        if ctx.is_screen("base_clues_receive") {
            let _ = ctx.wait_settled(Some("base_clues_receive"), 1_200).await?;
            ctx.tap(
                BASE_CLUES_RECEIVE_ALL_BTN,
                Expect::ElapsedMs(900),
                2_500,
                "点击全部接收线索",
            )
            .await?;
            durable.clues_received = true;
            let _ = ctx
                .dismiss_rewards(
                    &[
                        "base_clues_receive",
                        "base_reception_clues",
                        "base_room_reception",
                        "base_overview",
                    ],
                    MAX_REWARD_DISMISSES,
                    "收起线索奖励弹窗",
                )
                .await?;
        }
    }

    ctx.goto(&["base_overview"], NAV_TIMEOUT_MS).await?;
    durable.clues_done = true;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::world::LocalProbes;
    use crate::perception::motion::MotionState;
    use crate::types::{NAV_BASE_H, NAV_BASE_W};

    fn world_with_probes(
        now_ms: u64,
        screen: &str,
        epoch: u64,
        probes: LocalProbes,
    ) -> WorldState {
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
            probes,
            ..Default::default()
        }
    }

    #[test]
    fn fast_finishes_when_bell_and_assign_alert_are_inactive() {
        let mut task = BaseTask::new(BaseTaskConfig {
            collect_notifications: true,
            shift_tired_operators: true,
            visit_clues: false,
            use_drones: false,
            max_collect_taps: 6,
            max_rooms_per_run: 4,
        });
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 先从 home 导航至 base_overview
        let w_home = world_with_probes(1_000, "home", 1, LocalProbes::default());
        assert!(matches!(
            task.tick(&w_home, &mut ledger),
            TaskStep::NavigateTo {
                goals: &["base_overview"],
                ..
            }
        ));

        // 到达 base_overview，探针报告无待办铃铛且无疲劳角标 → 零无效点击直接收工
        let w_idle = world_with_probes(
            2_000,
            "base_overview",
            2,
            LocalProbes {
                base_bell_active: Some(false),
                base_assign_alert: Some(false),
                ..Default::default()
            },
        );
        let step = task.tick(&w_idle, &mut ledger);
        assert!(matches!(
            step,
            TaskStep::Finish(TaskOutcome::Done { ref summary }) if summary.contains("收菜=0次")
        ));
        assert!(ledger.attentions.is_empty());
    }

    #[test]
    fn collects_notifications_from_drawer_and_dismisses_reward_popup() {
        let mut task = BaseTask::new(BaseTaskConfig {
            collect_notifications: true,
            shift_tired_operators: false,
            visit_clues: false,
            use_drones: false,
            max_collect_taps: 4,
            max_rooms_per_run: 0,
        });
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 1) 在 base_overview 探到青蓝铃铛 → 点击右上铃铛
        let w_bell = world_with_probes(
            1_000,
            "base_overview",
            1,
            LocalProbes {
                base_bell_active: Some(true),
                ..Default::default()
            },
        );
        assert!(matches!(
            task.tick(&w_bell, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ref label,
                ..
            } if label.contains("铃铛")
        ));

        // 2) 进入抽屉 → 第 1 次一键收获
        let w_drawer = world_with_probes(2_000, "base_notification_drawer", 2, LocalProbes::default());
        assert!(matches!(
            task.tick(&w_drawer, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ref label,
                ..
            } if label.contains("一键收获")
        ));

        // 3) 弹出 reward_popup → 点击顶部安全区收起
        let w_reward = world_with_probes(3_000, "reward_popup", 3, LocalProbes::default());
        assert!(matches!(
            task.tick(&w_reward, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ref label,
                ..
            } if label.contains("奖励弹窗")
        ));

        // 4) 回到抽屉，继续第 2 次收菜后自动关闭回到 base_overview → 完成
        let w_drawer2 = world_with_probes(4_000, "base_notification_drawer", 4, LocalProbes::default());
        assert!(matches!(
            task.tick(&w_drawer2, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ref label,
                ..
            } if label.contains("一键收获")
        ));

        let w_back_overview = world_with_probes(5_000, "base_overview", 5, LocalProbes::default());
        let done = task.tick(&w_back_overview, &mut ledger);
        assert!(matches!(
            done,
            TaskStep::Finish(TaskOutcome::Done { ref summary }) if summary.contains("收菜=2次")
        ));
    }

    #[test]
    fn inspects_tired_operators_on_assign_alert_and_records_attention() {
        let mut task = BaseTask::new(BaseTaskConfig {
            collect_notifications: false,
            shift_tired_operators: true,
            visit_clues: false,
            use_drones: false,
            max_collect_taps: 4,
            max_rooms_per_run: 2,
        });
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 1) base_overview 探到橙红疲劳角标 → 点击左上进驻总览
        let w_alert = world_with_probes(
            1_000,
            "base_overview",
            1,
            LocalProbes {
                base_assign_alert: Some(true),
                ..Default::default()
            },
        );
        assert!(matches!(
            task.tick(&w_alert, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ref label,
                ..
            } if label.contains("进驻总览")
        ));

        // 2) 进入 base_assign_overview 扫到 2 名低心情干员 → 尝试进房核查
        let w_assign = world_with_probes(
            2_000,
            "base_assign_overview",
            2,
            LocalProbes {
                low_mood_count: 2,
                ..Default::default()
            },
        );
        assert!(matches!(
            task.tick(&w_assign, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ref label,
                ..
            } if label.contains("进驻页")
        ));

        // 3) 进入 base_room_assign 确认存在低心情干员 → 清空并确认
        let w_room = world_with_probes(
            3_000,
            "base_room_assign",
            3,
            LocalProbes {
                low_mood_count: 1,
                ..Default::default()
            },
        );
        assert!(matches!(
            task.tick(&w_room, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ref label,
                ..
            } if label.contains("清空")
        ));
        let w_room2 = world_with_probes(
            3_800,
            "base_room_assign",
            3,
            LocalProbes {
                low_mood_count: 0,
                ..Default::default()
            },
        );
        assert!(matches!(
            task.tick(&w_room2, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ref label,
                ..
            } if label.contains("确认")
        ));

        // 4) 回到 base_assign_overview → 写入 Info 摘要并导航回 base_overview
        let w_after_assign = world_with_probes(4_600, "base_assign_overview", 4, LocalProbes::default());
        assert!(matches!(
            task.tick(&w_after_assign, &mut ledger),
            TaskStep::NavigateTo {
                goals: &["base_overview"],
                ..
            }
        ));
        assert_eq!(ledger.attentions.len(), 1);
        assert_eq!(ledger.attentions[0].level, AttentionLevel::Info);
        assert!(ledger.attentions[0].detail.contains("2 名低心情干员"));

        // 5) 回到 base_overview → 完成
        let w_done = world_with_probes(5_500, "base_overview", 5, LocalProbes::default());
        assert!(matches!(
            task.tick(&w_done, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done { ref summary })
                if summary.contains("低心情2") && summary.contains("换班1")
        ));
    }

    #[test]
    fn external_resync_preserves_collected_notifications_progress() {
        let mut task = BaseTask::new(BaseTaskConfig {
            collect_notifications: true,
            shift_tired_operators: true,
            visit_clues: false,
            use_drones: false,
            max_collect_taps: 3,
            max_rooms_per_run: 2,
        });
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 1) 完成收菜：开抽屉 → 一键收获 → 回到 base_overview（收菜完成，紧接着进入进驻总览）
        let w_bell = world_with_probes(
            1_000,
            "base_overview",
            1,
            LocalProbes {
                base_bell_active: Some(true),
                base_assign_alert: Some(true),
                ..Default::default()
            },
        );
        assert!(matches!(
            task.tick(&w_bell, &mut ledger),
            TaskStep::Act { ref label, .. } if label.contains("铃铛")
        ));

        let w_drawer = world_with_probes(2_000, "base_notification_drawer", 2, LocalProbes::default());
        assert!(matches!(
            task.tick(&w_drawer, &mut ledger),
            TaskStep::Act { ref label, .. } if label.contains("一键收获")
        ));

        // 抽屉收完自动回到 base_overview，此时收菜已完成，下一步请求点击进驻总览
        let w_after_collect = world_with_probes(
            3_000,
            "base_overview",
            3,
            LocalProbes {
                base_bell_active: Some(true),
                base_assign_alert: Some(true),
                ..Default::default()
            },
        );
        assert!(matches!(
            task.tick(&w_after_collect, &mut ledger),
            TaskStep::Act { ref label, .. } if label.contains("进驻总览")
        ));

        // 2) 此时发生切后台 External 重同步并落回 home
        task.on_resync(4_000);
        let w_home = world_with_probes(4_500, "home", 4, LocalProbes::default());
        assert!(matches!(
            task.tick(&w_home, &mut ledger),
            TaskStep::NavigateTo {
                goals: &["base_overview"],
                ..
            }
        ));

        // 3) 导航回 base_overview：即使探针仍为 Some(true)，也绝不回头重复点铃铛，直接继续点进驻总览！
        let w_resumed = world_with_probes(
            5_500,
            "base_overview",
            5,
            LocalProbes {
                base_bell_active: Some(true),
                base_assign_alert: Some(true),
                ..Default::default()
            },
        );
        assert!(matches!(
            task.tick(&w_resumed, &mut ledger),
            TaskStep::Act { ref label, .. } if label.contains("进驻总览")
        ));
    }

    #[test]
    fn visits_reception_clues_and_respects_all_disabled_skip() {
        let mut disabled = BaseTask::new(BaseTaskConfig {
            collect_notifications: false,
            shift_tired_operators: false,
            visit_clues: false,
            use_drones: false,
            max_collect_taps: 0,
            max_rooms_per_run: 0,
        });
        let mut ledger = AccountLedger::default();
        disabled.reset(0);
        let w_home = world_with_probes(1_000, "home", 1, LocalProbes::default());
        assert!(matches!(
            disabled.tick(&w_home, &mut ledger),
            TaskStep::Finish(TaskOutcome::Skipped { .. })
        ));

        // 开启会客室线索收发：base_overview -> base_room_reception -> base_reception_clues -> base_clues_receive -> base_overview
        let mut clues_task = BaseTask::new(BaseTaskConfig {
            collect_notifications: false,
            shift_tired_operators: false,
            visit_clues: true,
            use_drones: false,
            max_collect_taps: 0,
            max_rooms_per_run: 0,
        });
        clues_task.reset(0);

        let w_base = world_with_probes(1_000, "base_overview", 1, LocalProbes::default());
        assert!(matches!(
            clues_task.tick(&w_base, &mut ledger),
            TaskStep::Act { ref label, .. } if label.contains("会客室")
        ));
        let w_rec = world_with_probes(2_000, "base_room_reception", 2, LocalProbes::default());
        assert!(matches!(
            clues_task.tick(&w_rec, &mut ledger),
            TaskStep::Act { ref label, .. } if label.contains("线索交流")
        ));
        let w_clues = world_with_probes(3_000, "base_reception_clues", 3, LocalProbes::default());
        assert!(matches!(
            clues_task.tick(&w_clues, &mut ledger),
            TaskStep::Act { ref label, .. } if label.contains("接收线索")
        ));
        let w_recv = world_with_probes(4_000, "base_clues_receive", 4, LocalProbes::default());
        assert!(matches!(
            clues_task.tick(&w_recv, &mut ledger),
            TaskStep::Act { ref label, .. } if label.contains("全部接收")
        ));
        let w_recv_done = world_with_probes(5_000, "base_clues_receive", 4, LocalProbes::default());
        assert!(matches!(
            clues_task.tick(&w_recv_done, &mut ledger),
            TaskStep::NavigateTo {
                goals: &["base_overview"],
                ..
            }
        ));
        let w_back = world_with_probes(6_000, "base_overview", 5, LocalProbes::default());
        assert!(matches!(
            clues_task.tick(&w_back, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done { ref summary }) if summary.contains("线索=已查收")
        ));
    }

    #[test]
    fn base_task_future_stack_frame_stays_compact() {
        let probe_task = BaseTask::from_strategy(&BaseStrategy::default());
        assert_eq!(probe_task.id(), "base");
        assert_eq!(probe_task.status_glyph(), "基");

        // 真正测量 `run_base_task` 状态机 Future 栈帧，确保严格小于 4 KiB
        let measured = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let measured_clone = std::sync::Arc::clone(&measured);
        let mut spy = CoroTask::new("base_size_spy", "栈帧检测", "基", move |ctx, _| {
            let fut = run_base_task(ctx, BaseTaskConfig::default());
            measured_clone.store(
                std::mem::size_of_val(&fut),
                std::sync::atomic::Ordering::SeqCst,
            );
            fut
        });
        spy.reset(0);
        let sz = measured.load(std::sync::atomic::Ordering::SeqCst);
        assert!(
            sz > 0 && sz < 4096,
            "BaseTask 协程 Future 栈帧过大 ({sz} bytes)，应控制在 4 KiB 以内"
        );
    }
}
