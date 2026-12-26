//! 签到、邮件与每日/周常任务领取子状态机（`CheckinMailMissionsTask`）。
//!
//! 为什么把签到弹窗清理、邮件领取与任务领取整合为一条顺序前置日常：
//! - 每日首次切回游戏常连续弹出登录公告、月历签到、活动签到与奖励遮罩，必须先安全清场回到 `home`；
//! - 随后按配置依次经由 `ScreenGraph` 导航至 `mail` 与 `missions`，点击固定锚定的一键领取按钮并收起 `reward_popup`，
//!   全链路零 OCR 依赖且坐标按 Unity `CanvasScaler` 跨宽高比稳定。

use crate::engine::task::{DailyTask, Expect, TaskOutcome, TaskStep};
use crate::engine::world::{AccountLedger, WorldState};
use crate::types::{FrameRateMode, Pos, NAV_BASE_H, NAV_BASE_W};
use crate::Action;

const NAV_TIMEOUT_MS: u64 = 20_000;
/// 首页签到/公告最多连续关闭次数，防止异常弹窗导致无限循环。
const MAX_POPUP_DISMISSES: u8 = 8;
/// 单次领取后最多连续收起的奖励弹窗次数（兼容同时弹出奖励与升级/成就）。
const MAX_REWARD_DISMISSES: u8 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    /// 清理登录公告/每日签到/活动签到/奖励弹窗直至回到干净界面。
    ClearHomePopups,
    /// 导航至邮件箱并点击左下「收取全部」。
    ClaimMail,
    /// 导航至任务页并点击右上「点击领取全部」。
    ClaimMissions,
    /// 全部子项处理完成。
    Done,
}

/// 签到、邮件与任务领取日常子状态机。
pub struct CheckinMailMissionsTask {
    claim_mail: bool,
    claim_missions: bool,

    stage: Stage,
    popups_cleared: u8,
    mail_tapped: bool,
    missions_tapped: bool,
    reward_dismisses: u8,
}

impl CheckinMailMissionsTask {
    /// 构造签到/邮件/任务领取任务。
    pub fn new(claim_mail: bool, claim_missions: bool) -> Self {
        Self {
            claim_mail,
            claim_missions,
            stage: Stage::ClearHomePopups,
            popups_cleared: 0,
            mail_tapped: false,
            missions_tapped: false,
            reward_dismisses: 0,
        }
    }

    fn safe_frame(world: &WorldState) -> (u32, u32) {
        if world.frame_w == 0 || world.frame_h == 0 {
            (NAV_BASE_W, NAV_BASE_H)
        } else {
            (world.frame_w, world.frame_h)
        }
    }

    fn next_stage_after_popups(&self) -> Stage {
        if self.claim_mail {
            Stage::ClaimMail
        } else if self.claim_missions {
            Stage::ClaimMissions
        } else {
            Stage::Done
        }
    }

    fn next_stage_after_mail(&self) -> Stage {
        if self.claim_missions {
            Stage::ClaimMissions
        } else {
            Stage::Done
        }
    }

    fn done_step(&mut self) -> TaskStep {
        self.stage = Stage::Done;
        TaskStep::Finish(TaskOutcome::Done {
            summary: format!(
                "已清弹窗 {} / 邮件={} / 任务={}",
                self.popups_cleared,
                if self.mail_tapped { "已领" } else { "跳过" },
                if self.missions_tapped {
                    "已领"
                } else {
                    "跳过"
                }
            ),
        })
    }

    fn handle_clear_popups(&mut self, world: &WorldState) -> TaskStep {
        if self.popups_cleared >= MAX_POPUP_DISMISSES {
            self.stage = self.next_stage_after_popups();
            return self.dispatch_stage(world);
        }

        let (fw, fh) = Self::safe_frame(world);
        match world.stable_screen.as_deref() {
            Some(
                "announcement" | "daily_checkin_calendar" | "event_checkin" | "tutorial_popup",
            ) => {
                self.popups_cleared += 1;
                TaskStep::Act {
                    action: Action::Back,
                    expect: Expect::ScreenIn(&[
                        "home",
                        "daily_checkin_reward",
                        "reward_popup",
                        "announcement",
                        "daily_checkin_calendar",
                        "event_checkin",
                    ]),
                    timeout_ms: 3_000,
                    label: "关闭首页公告/签到弹窗".into(),
                }
            }
            Some("daily_checkin_reward" | "reward_popup") => {
                self.popups_cleared += 1;
                let (x, y) = Pos::Rel {
                    anchor: "ct",
                    dx: 0,
                    dy: 120,
                }
                .resolve(fw, fh);
                TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(&[
                        "home",
                        "announcement",
                        "daily_checkin_calendar",
                        "event_checkin",
                    ]),
                    timeout_ms: 3_000,
                    label: "点击顶部安全区收起签到奖励弹窗".into(),
                }
            }
            None => TaskStep::Wait {
                reason: "等待首页或登录弹窗稳定识别".into(),
                rate: FrameRateMode::Low,
            },
            // 已到达 `home` 或其他非弹窗常规界面：进入邮件/任务阶段
            Some(_) => {
                self.stage = self.next_stage_after_popups();
                self.dispatch_stage(world)
            }
        }
    }

    fn handle_claim_mail(&mut self, world: &WorldState) -> TaskStep {
        let (fw, fh) = Self::safe_frame(world);
        match world.stable_screen.as_deref() {
            Some("reward_popup") if self.mail_tapped => {
                if self.reward_dismisses >= MAX_REWARD_DISMISSES {
                    self.reward_dismisses = 0;
                    self.stage = self.next_stage_after_mail();
                    return self.dispatch_stage(world);
                }
                self.reward_dismisses += 1;
                let (x, y) = Pos::Rel {
                    anchor: "ct",
                    dx: 0,
                    dy: 120,
                }
                .resolve(fw, fh);
                TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(&["mail", "home"]),
                    timeout_ms: 3_000,
                    label: "收起邮件领取奖励弹窗".into(),
                }
            }
            Some("mail") => {
                if self.mail_tapped {
                    self.reward_dismisses = 0;
                    self.stage = self.next_stage_after_mail();
                    return self.dispatch_stage(world);
                }
                if !world.motion.is_settled {
                    return TaskStep::Wait {
                        reason: "等待邮件列表稳定".into(),
                        rate: FrameRateMode::Low,
                    };
                }
                self.mail_tapped = true;
                self.reward_dismisses = 0;
                let (x, y) = Pos::Rel {
                    anchor: "lb",
                    dx: 185,
                    dy: -75,
                }
                .resolve(fw, fh);
                TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(&["reward_popup"]),
                    timeout_ms: 2_500,
                    label: "点击邮件左下「收取全部」".into(),
                }
            }
            _ => TaskStep::NavigateTo {
                goals: &["mail"],
                timeout_ms: NAV_TIMEOUT_MS,
            },
        }
    }

    fn handle_claim_missions(&mut self, world: &WorldState) -> TaskStep {
        let (fw, fh) = Self::safe_frame(world);
        match world.stable_screen.as_deref() {
            Some("reward_popup") if self.missions_tapped => {
                if self.reward_dismisses >= MAX_REWARD_DISMISSES {
                    return self.done_step();
                }
                self.reward_dismisses += 1;
                let (x, y) = Pos::Rel {
                    anchor: "ct",
                    dx: 0,
                    dy: 120,
                }
                .resolve(fw, fh);
                TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(&["missions", "home"]),
                    timeout_ms: 3_000,
                    label: "收起任务领取奖励弹窗".into(),
                }
            }
            Some("missions") => {
                if self.missions_tapped {
                    return self.done_step();
                }
                if !world.motion.is_settled {
                    return TaskStep::Wait {
                        reason: "等待任务列表稳定".into(),
                        rate: FrameRateMode::Low,
                    };
                }
                self.missions_tapped = true;
                self.reward_dismisses = 0;
                let (x, y) = Pos::Rel {
                    anchor: "rt",
                    dx: -220,
                    dy: 165,
                }
                .resolve(fw, fh);
                TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(&["reward_popup"]),
                    timeout_ms: 2_500,
                    label: "点击任务右上「点击领取全部」".into(),
                }
            }
            _ => TaskStep::NavigateTo {
                goals: &["missions"],
                timeout_ms: NAV_TIMEOUT_MS,
            },
        }
    }

    fn dispatch_stage(&mut self, world: &WorldState) -> TaskStep {
        match self.stage {
            Stage::ClearHomePopups => self.handle_clear_popups(world),
            Stage::ClaimMail => self.handle_claim_mail(world),
            Stage::ClaimMissions => self.handle_claim_missions(world),
            Stage::Done => self.done_step(),
        }
    }
}

impl DailyTask for CheckinMailMissionsTask {
    fn id(&self) -> &'static str {
        "checkin_mail_missions"
    }

    fn label(&self) -> &'static str {
        "签到/邮件/任务"
    }

    fn reset(&mut self, _now_ms: u64) {
        self.stage = Stage::ClearHomePopups;
        self.popups_cleared = 0;
        self.mail_tapped = false;
        self.missions_tapped = false;
        self.reward_dismisses = 0;
    }

    fn on_resync(&mut self, _now_ms: u64) {
        // 遵守“恢复一律重同步”铁律：清零连续弹窗计数，保留已领邮件/任务事实。
        self.reward_dismisses = 0;
    }

    fn tick(&mut self, world: &WorldState, _ledger: &mut AccountLedger) -> TaskStep {
        self.dispatch_stage(world)
    }

    fn progress_summary(&self) -> String {
        match self.stage {
            Stage::ClearHomePopups => format!("清理登录弹窗 ({})", self.popups_cleared),
            Stage::ClaimMail => "领取邮件中".into(),
            Stage::ClaimMissions => "领取任务奖励中".into(),
            Stage::Done => "签到/邮件/任务已完成".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perception::motion::MotionState;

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
}
