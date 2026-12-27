//! 强类型日常任务子状态机集合（`tasks`）。
//!
//! 为什么把 5 个日常任务拆分为独立子模块并通过 `build_tasks` 统一装配：
//! - 每个任务封装各自局部状态（选关滑动计数、公招 4 槽位、信用商店已购格、刷图轮数与 OCR 校准），
//!   避免在编排器中堆叠跨任务的全局分支；
//! - `build_tasks(&DailyPlan)` 严格按 `plan.tasks` 声明顺序过滤并构造已启用的 `DailyTask`，
//!   让用户通过 JSON 计划自由调整日常顺序与开关，无需改动 Rust 核心编排逻辑。

pub mod base;
pub mod checkin_mail_missions;
pub mod credit_mall;
pub mod farm_sanity;
pub mod recruit;
pub mod stage_select;

pub use base::{BaseTask, BaseTaskConfig};
pub use checkin_mail_missions::CheckinMailMissionsTask;
pub use credit_mall::CreditMallTask;
pub use farm_sanity::FarmSanityTask;
pub use recruit::RecruitTask;
pub use stage_select::StageSelectTask;

use crate::engine::task::{DailyPlan, DailyTask, TaskConfig};

/// 按 `plan.tasks` 顺序构建所有已启用的强类型日常任务实例。
pub fn build_tasks(plan: &DailyPlan) -> Vec<Box<dyn DailyTask>> {
    let mut out: Vec<Box<dyn DailyTask>> = Vec::with_capacity(plan.tasks.len());
    for cfg in &plan.tasks {
        if !cfg.is_enabled() {
            continue;
        }
        let task: Box<dyn DailyTask> = match cfg {
            TaskConfig::CheckinMailMissions {
                claim_mail,
                claim_missions,
                ..
            } => Box::new(CheckinMailMissionsTask::new(*claim_mail, *claim_missions)),
            TaskConfig::CreditMall { visit_friends, .. } => {
                Box::new(CreditMallTask::new(*visit_friends))
            }
            TaskConfig::Recruit {
                max_slots,
                allow_refresh,
                ..
            } => Box::new(RecruitTask::new(*max_slots, *allow_refresh)),
            TaskConfig::Base {
                collect_notifications,
                shift_tired_operators,
                visit_clues,
                use_drones,
                ..
            } => Box::new(BaseTask::new(BaseTaskConfig {
                collect_notifications: *collect_notifications,
                shift_tired_operators: *shift_tired_operators,
                visit_clues: *visit_clues,
                use_drones: *use_drones,
                ..BaseTaskConfig::default()
            })),
            TaskConfig::FarmSanity {
                target_stage,
                max_rounds,
                cost_per_round,
                initial_sanity,
                allow_refill,
                ..
            } => Box::new(FarmSanityTask::new(
                target_stage.clone(),
                *max_rounds,
                *cost_per_round,
                *initial_sanity,
                *allow_refill,
            )),
        };
        out.push(task);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_tasks_preserves_order_and_skips_disabled_entries() {
        let mut plan = DailyPlan::default();
        let all = build_tasks(&plan);
        let ids: Vec<&str> = all.iter().map(|t| t.id()).collect();
        assert_eq!(
            ids,
            vec![
                "checkin_mail_missions",
                "credit_mall",
                "recruit",
                "farm_sanity"
            ]
        );

        // 禁用信用商店后应保持剩余任务顺序不变
        if let TaskConfig::CreditMall { enabled, .. } = &mut plan.tasks[1] {
            *enabled = false;
        }
        let filtered = build_tasks(&plan);
        let filtered_ids: Vec<&str> = filtered.iter().map(|t| t.id()).collect();
        assert_eq!(
            filtered_ids,
            vec!["checkin_mail_missions", "recruit", "farm_sanity"]
        );
    }
}
