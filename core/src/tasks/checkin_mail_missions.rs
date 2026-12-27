//! 签到、邮件与每日/周常任务领取（Phase 3 首个生产协程化日常任务：`CoroTask`）。
//!
//! 为什么优先把本任务迁移到 `CoroTask`：
//! - 直线业务流程（清首页弹窗 → 邮件一键领取 → 每日/周常一键领取）天然契合 `async fn` 顺序表达，
//!   同时涵盖 `goto` / `wait_settled` / `tap` / `dismiss_rewards` 与 `checkpoint` 持久/瞬时态分离；
//! - 在 `PipelineEngine` 内运行时，系统级登录弹窗已由 L1 拦截清理；本任务仍保留轻量前置清理兜底，
//!   既兼容独立单测直接驱动，又保证在 `checkpoint` 重同步后无缝跳过已领完的子项。

use crate::engine::coro::{CoroResult, CoroTask, ResyncCause, StepErr, TaskCtx};
use crate::engine::task::{
    DailyTask, Expect, LastStepFeedback, TaskOutcome, TaskStep,
};
use crate::engine::world::{AccountLedger, WorldState};
use crate::types::{FrameRateMode, Pos, StopReason};
use crate::Action;

const NAV_TIMEOUT_MS: u64 = 20_000;
const MAX_POPUP_DISMISSES: u8 = 8;
const MAX_REWARD_DISMISSES: u32 = 5;
const MAX_DRIFT_RESYNCS: u32 = 5;

const MAIL_CLAIM_ALL: Pos = Pos::Rel {
    anchor: "lb",
    dx: 185,
    dy: -75,
};
const MISSIONS_CLAIM_ALL: Pos = Pos::Rel {
    anchor: "rt",
    dx: -220,
    dy: 165,
};
const TOP_SAFE_DISMISS: Pos = Pos::Rel {
    anchor: "ct",
    dx: 0,
    dy: 120,
};

#[derive(Default)]
struct DurableProgress {
    popups_cleared: u8,
    mail_claimed: bool,
    missions_claimed: bool,
}

impl DurableProgress {
    fn epoch(&self) -> u8 {
        u8::from(self.mail_claimed) + u8::from(self.missions_claimed) * 2
    }
}

/// 签到、邮件与任务领取日常任务（内部由 `CoroTask` 零运行时协程驱动）。
pub struct CheckinMailMissionsTask {
    inner: CoroTask,
}

impl CheckinMailMissionsTask {
    /// 构造签到/邮件/任务领取任务。
    pub fn new(claim_mail: bool, claim_missions: bool) -> Self {
        let inner = CoroTask::new(
            "checkin_mail_missions",
            "签到/邮件/任务",
            "领",
            move |ctx, _now_ms| run_checkin_mail_missions(ctx, claim_mail, claim_missions),
        );
        Self { inner }
    }
}

impl DailyTask for CheckinMailMissionsTask {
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

async fn run_checkin_mail_missions(
    ctx: TaskCtx,
    claim_mail: bool,
    claim_missions: bool,
) -> TaskOutcome {
    let mut durable = DurableProgress::default();
    let mut drift_budget = MAX_DRIFT_RESYNCS;

    loop {
        let prev_epoch = durable.epoch();
        match run_from_checkpoint(&ctx, claim_mail, claim_missions, &mut durable).await {
            Ok(outcome) => return outcome,
            Err(StepErr::Resync(ResyncCause::External)) => {
                // 外部切后台/开关面板：不扣漂移预算，原地从最近 checkpoint 对账续跑
            }
            Err(StepErr::Resync(ResyncCause::Drift)) => {
                if durable.epoch() != prev_epoch {
                    drift_budget = MAX_DRIFT_RESYNCS;
                } else if drift_budget == 0 {
                    return TaskOutcome::Failed {
                        stop: StopReason::StepStuck,
                        detail: "签到/邮件/任务连续非预期跳屏重同步超过上限".into(),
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
    claim_mail: bool,
    claim_missions: bool,
    durable: &mut DurableProgress,
) -> CoroResult<TaskOutcome> {
    // 1. 前置清理兜底（在 PipelineEngine 中由 L1 接管；独立调用或残留奖励弹窗时此处安全清场）
    while durable.popups_cleared < MAX_POPUP_DISMISSES {
        let Some(screen) = ctx.screen() else {
            ctx.set_phase("等待首页或登录弹窗稳定识别");
            ctx.wait_once("等待首页或登录弹窗稳定识别", FrameRateMode::Low)
                .await?;
            continue;
        };
        match screen.as_str() {
            "announcement" | "daily_checkin_calendar" | "event_checkin" | "tutorial_popup" => {
                durable.popups_cleared += 1;
                ctx.set_phase(format!("清理登录弹窗 ({})", durable.popups_cleared));
                ctx.act(
                    Action::Back,
                    Expect::ScreenIn(&[
                        "home",
                        "daily_checkin_reward",
                        "reward_popup",
                        "announcement",
                        "daily_checkin_calendar",
                        "event_checkin",
                    ]),
                    3_000,
                    "关闭首页公告/签到弹窗",
                )
                .await?;
            }
            "daily_checkin_reward" | "reward_popup" => {
                durable.popups_cleared += 1;
                ctx.set_phase(format!("清理登录弹窗 ({})", durable.popups_cleared));
                ctx.tap(
                    TOP_SAFE_DISMISS,
                    Expect::ScreenIn(&[
                        "home",
                        "announcement",
                        "daily_checkin_calendar",
                        "event_checkin",
                    ]),
                    3_000,
                    "点击顶部安全区收起签到奖励弹窗",
                )
                .await?;
            }
            _ => break,
        }
    }

    // 2. 邮件一键收取
    if claim_mail && !durable.mail_claimed {
        ctx.set_phase("领取邮件中");
        ctx.goto(&["mail"], NAV_TIMEOUT_MS).await?;
        let _ = ctx.wait_settled(Some("mail"), 2_000).await?;
        ctx.tap(
            MAIL_CLAIM_ALL,
            Expect::ScreenIn(&["reward_popup"]),
            2_500,
            "点击邮件左下「收取全部」",
        )
        .await?;
        let _ = ctx
            .dismiss_rewards(&["mail", "home"], MAX_REWARD_DISMISSES, "收起邮件领取奖励弹窗")
            .await?;
        durable.mail_claimed = true;
    }

    // 3. 每日/周常任务一键领取
    if claim_missions && !durable.missions_claimed {
        ctx.set_phase("领取任务奖励中");
        ctx.goto(&["missions"], NAV_TIMEOUT_MS).await?;
        let _ = ctx.wait_settled(Some("missions"), 2_000).await?;
        ctx.tap(
            MISSIONS_CLAIM_ALL,
            Expect::ScreenIn(&["reward_popup"]),
            2_500,
            "点击任务右上「点击领取全部」",
        )
        .await?;
        let _ = ctx
            .dismiss_rewards(
                &["missions", "home"],
                MAX_REWARD_DISMISSES,
                "收起任务领取奖励弹窗",
            )
            .await?;
        durable.missions_claimed = true;
    }

    ctx.set_phase("签到/邮件/任务已完成");
    Ok(TaskOutcome::Done {
        summary: format!(
            "已清弹窗 {} / 邮件={} / 任务={}",
            durable.popups_cleared,
            if durable.mail_claimed { "已领" } else { "跳过" },
            if durable.missions_claimed {
                "已领"
            } else {
                "跳过"
            }
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perception::motion::MotionState;
    use crate::types::{NAV_BASE_H, NAV_BASE_W};

    fn settled_world(now_ms: u64, screen: &str, epoch: u64) -> WorldState {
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

    #[test]
    fn full_sequence_clears_popups_claims_mail_and_missions() {
        let mut task = CheckinMailMissionsTask::new(true, true);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 1) 开局公告与签到奖励弹窗安全清场
        let ann = settled_world(1_000, "announcement", 1);
        assert!(matches!(
            task.tick(&ann, &mut ledger),
            TaskStep::Act {
                action: Action::Back,
                ..
            }
        ));

        let checkin_reward = settled_world(2_000, "daily_checkin_reward", 2);
        assert!(matches!(
            task.tick(&checkin_reward, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));

        // 2) 回到 home 后请求导航至 mail
        let home = settled_world(3_000, "home", 3);
        assert!(matches!(
            task.tick(&home, &mut ledger),
            TaskStep::NavigateTo {
                goals: &["mail"],
                ..
            }
        ));

        // 3) 在 mail 点「收取全部」并收起 reward_popup
        let mail = settled_world(4_000, "mail", 4);
        assert!(matches!(
            task.tick(&mail, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ref label,
                ..
            } if label.contains("收取全部")
        ));

        let mail_reward = settled_world(5_000, "reward_popup", 5);
        assert!(matches!(
            task.tick(&mail_reward, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));

        // 回到 mail 后自动推进导航至 missions
        let mail_after = settled_world(6_000, "mail", 6);
        assert!(matches!(
            task.tick(&mail_after, &mut ledger),
            TaskStep::NavigateTo {
                goals: &["missions"],
                ..
            }
        ));

        // 4) 在 missions 点「点击领取全部」并收起 reward_popup → 完成
        let missions = settled_world(7_000, "missions", 7);
        assert!(matches!(
            task.tick(&missions, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ref label,
                ..
            } if label.contains("点击领取全部")
        ));

        let mission_reward = settled_world(8_000, "reward_popup", 8);
        assert!(matches!(
            task.tick(&mission_reward, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));

        let missions_after = settled_world(9_000, "missions", 9);
        assert!(matches!(
            task.tick(&missions_after, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done { .. })
        ));
    }

    #[test]
    fn respects_disabled_mail_and_missions_flags() {
        let mut task = CheckinMailMissionsTask::new(false, true);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        let home = settled_world(1_000, "home", 1);
        assert!(matches!(
            task.tick(&home, &mut ledger),
            TaskStep::NavigateTo {
                goals: &["missions"],
                ..
            }
        ));

        let mut task_none = CheckinMailMissionsTask::new(false, false);
        task_none.reset(0);
        assert!(matches!(
            task_none.tick(&home, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done { .. })
        ));
    }

    #[test]
    fn external_resync_mid_missions_preserves_already_claimed_mail() {
        let mut task = CheckinMailMissionsTask::new(true, true);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 完成邮件领取
        assert!(matches!(
            task.tick(&settled_world(1_000, "mail", 1), &mut ledger),
            TaskStep::Act { ref label, .. } if label.contains("收取全部")
        ));
        assert!(matches!(
            task.tick(&settled_world(2_000, "mail", 2), &mut ledger),
            TaskStep::NavigateTo { goals: &["missions"], .. }
        ));

        // 切后台重同步后落回 home：不应回头重领邮件，应直接继续导航 missions
        task.on_resync(3_000);
        let resumed = task.tick(&settled_world(3_500, "home", 3), &mut ledger);
        assert!(matches!(
            resumed,
            TaskStep::NavigateTo {
                goals: &["missions"],
                ..
            }
        ));
    }
}
