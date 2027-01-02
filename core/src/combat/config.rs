//! 实时作战策略物理参数与免费演习自动冲 3★ 配置收口模块（MIT-clean）。
//!
//! 为什么将策略物理预算、危机门控阈值、因果窗口与进展判据集中收口于 `config.rs`：
//! - 消除分散在估计器、会话与外环编排中的拍脑袋魔数，使每一项阈值均具备可审计的物理含义；
//! - 所有危机提前量统一由高速敌移动速度上界 `v_fast_enemy_tps` 与游戏时钟响应预算推导，
//!   在 `1×`/`2×` 倍速下自动伸缩而无 4 fps 测速差分噪声；
//! - 显式定义试次进展的字典序偏序（`TrialProgress`），为 Best-So-Far 空间锚点与停滞判定提供唯一真相源。

use serde::{Deserialize, Serialize};

/// 实时作战策略物理常量与门控参数配置。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CombatPolicyConfig {
    /// 保守高速敌移动速度上界（格/秒，用于零测速噪声的物理 ETA 危机距离阈值）。
    pub v_fast_enemy_tps: f32,
    /// 策略主循环标准游戏时钟步长（秒，对齐明日方舟 30 帧逻辑节拍）。
    pub policy_step_game_s: f32,
    /// 半步危机探查滞后预算（秒，半个策略间隔）。
    pub peek_lag_game_s: f32,
    /// 三段式部署拖拽在 0.2× 子弹时间内消耗的游戏时钟（秒：`0.56s * 0.2 = 0.112s`）。
    pub deploy_drag_bullet_game_s: f32,
    /// 抬指后 10° 侧视角相机回正所需的墙钟时间（秒，乘以 `speed_x` 换算为游戏时钟）。
    pub camera_settle_wall_s: f32,
    /// 短窗骤降血线阈值（占最大生命比例，默认 `0.25` 即 `>= 25%` 瞬时掉血）。
    pub burst_hp_drop_threshold: f32,
    /// 短窗骤降血线观测墙钟窗口（毫秒，默认 `600ms` 覆盖 4 fps 下连续 2~3 帧）。
    pub burst_hp_window_ms: u64,
    /// 重装职业（高阻挡近战）安全血线底线。
    pub hp_floor_defender: f32,
    /// 常规近战职业安全血线底线。
    pub hp_floor_melee: f32,
    /// 高台远程职业安全血线底线。
    pub hp_floor_ranged: f32,
    /// 跨步价值观测 `v_obs_mean` 警报骤降幅度（约 0.5× 单次漏怪奖励差分；仅作下一步半拍一次性锁存）。
    pub v_obs_alert_drop: f32,
    /// Clean-3★ 单局直通所需的全试次最低已部署干员血量裕度。
    pub clean_3s_min_hp: f32,
    /// Clean-3★ 单局直通所需的全试次未阻挡敌人距蓝门最小格距裕度。
    pub clean_3s_min_unblocked_dist: f32,
    /// 反事实因果分支回溯战略窗口时长（秒，`[max(0, t_first_leak - lookback), t_first_leak]`）。
    pub causal_window_lookback_s: f32,
    /// 战略窗口内最多纳入候选的非 Wait 关键决策数 `K`。
    pub causal_window_max_decisions: usize,
    /// 状态锚定窗时间容差（秒，抗真机 `±3s` 时钟漂移）。
    pub causal_anchor_t_tol_s: f32,
    /// 状态锚定窗击杀进度容差（`kills_ratio` 绝对误差）。
    pub causal_anchor_kills_tol: f32,
    /// 有效进展判定所需的击杀进度最小增幅。
    pub progress_kills_eps: f32,
    /// 有效进展判定所需的首漏时刻最小推迟量（秒）。
    pub progress_first_leak_eps_s: f32,
}

impl Default for CombatPolicyConfig {
    fn default() -> Self {
        Self {
            v_fast_enemy_tps: 1.6,
            policy_step_game_s: 1.0,
            peek_lag_game_s: 0.5,
            deploy_drag_bullet_game_s: 0.112,
            camera_settle_wall_s: 0.30,
            burst_hp_drop_threshold: 0.25,
            burst_hp_window_ms: 600,
            hp_floor_defender: 0.30,
            hp_floor_melee: 0.40,
            hp_floor_ranged: 0.55,
            v_obs_alert_drop: 1.0,
            clean_3s_min_hp: 0.35,
            clean_3s_min_unblocked_dist: 2.5,
            causal_window_lookback_s: 25.0,
            causal_window_max_decisions: 3,
            causal_anchor_t_tol_s: 4.0,
            causal_anchor_kills_tol: 0.10,
            progress_kills_eps: 0.05,
            progress_first_leak_eps_s: 5.0,
        }
    }
}

impl CombatPolicyConfig {
    /// 物理推导未阻挡敌人距蓝门危机距离阈值（格）：
    /// `v_fast_enemy_tps * (peek_lag_game_s + policy_step_game_s + deploy_drag_bullet_game_s + camera_settle_wall_s * speed_x)`。
    ///
    /// 默认参数下：
    /// - `1×` 约 `3.059` 格；
    /// - `2×` 约 `3.539` 格（相机回正为墙钟时间，2× 下游戏流逝翻倍）。
    #[inline]
    pub fn crisis_dist_threshold_tiles(&self, speed_x: f32) -> f32 {
        let clamped_speed = if speed_x.is_finite() {
            speed_x.clamp(1.0, 2.0)
        } else {
            1.0
        };
        let t_budget_game_s = self.peek_lag_game_s
            + self.policy_step_game_s
            + self.deploy_drag_bullet_game_s
            + self.camera_settle_wall_s * clamped_speed;
        (self.v_fast_enemy_tps * t_budget_game_s).max(0.0)
    }

    /// 按职业身板返回安全血线底线：高台远程最脆（默认 `0.55`），重装最耐打（默认 `0.30`），常规近战居中（默认 `0.40`）。
    #[inline]
    pub fn role_hp_floor(&self, is_defender: bool, is_ranged: bool) -> f32 {
        if is_ranged {
            self.hp_floor_ranged
        } else if is_defender {
            self.hp_floor_defender
        } else {
            self.hp_floor_melee
        }
    }
}

/// 免费演习自动冲 3★ 外环预算与稳态复验配置。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoThreeStarConfig {
    /// 单轮免费演习搜索最大试次预算。
    pub max_practice_trials: u32,
    /// 单关自动搜索最大墙钟耗时上限（分钟）。
    pub max_wall_minutes: u32,
    /// 非 Clean-3★（惊险擦边）时要求的连续 3★ 稳态复验局数（`P(误放行|p) = p^k`）。
    pub verification_streak: u8,
}

impl Default for AutoThreeStarConfig {
    fn default() -> Self {
        Self {
            max_practice_trials: 6,
            max_wall_minutes: 15,
            verification_streak: 2,
        }
    }
}

/// 单次试次可观测进展指标（用于字典序偏序比较与 Best-So-Far 锚点维护）。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrialProgress {
    pub won: bool,
    pub leaks: u32,
    pub kills_ratio: f32,
    pub first_leak_t_s: Option<f32>,
    pub op_deaths: u32,
}

impl TrialProgress {
    /// 严格字典序比较（用于 Best-So-Far 锚点选取，防退化试次覆写历史最优）：
    /// `won ↑` → `leaks ↓` → `kills_ratio ↑` → `op_deaths ↓` → `first_leak_t_s ↑`（无漏优于有漏）。
    pub fn is_better_than(&self, other: &Self) -> bool {
        if self.won != other.won {
            return self.won;
        }
        if self.leaks != other.leaks {
            return self.leaks < other.leaks;
        }
        let kr_self = if self.kills_ratio.is_finite() {
            self.kills_ratio
        } else {
            0.0
        };
        let kr_other = if other.kills_ratio.is_finite() {
            other.kills_ratio
        } else {
            0.0
        };
        if (kr_self - kr_other).abs() > 1e-4 {
            return kr_self > kr_other;
        }
        if self.op_deaths != other.op_deaths {
            return self.op_deaths < other.op_deaths;
        }
        match (self.first_leak_t_s, other.first_leak_t_s) {
            (None, Some(_)) => true,
            (Some(_), None) => false,
            (Some(a), Some(b)) => a > b + 1e-3,
            (None, None) => false,
        }
    }

    /// 带噪声滞回阈值的“实质性进展”偏序判定（供外环无进展计数与触发换人/换技能建议）：
    /// `(won ↑, leaks ↓, kills_ratio ↑≥eps, first_leak_t_s ↑≥eps_s, op_deaths ↓)`。
    pub fn has_meaningful_progress_over(&self, other: &Self, cfg: &CombatPolicyConfig) -> bool {
        if self.won != other.won {
            return self.won;
        }
        if self.leaks != other.leaks {
            return self.leaks < other.leaks;
        }
        let kr_self = if self.kills_ratio.is_finite() {
            self.kills_ratio
        } else {
            0.0
        };
        let kr_other = if other.kills_ratio.is_finite() {
            other.kills_ratio
        } else {
            0.0
        };
        if kr_self >= kr_other + cfg.progress_kills_eps {
            return true;
        }
        if kr_other >= kr_self + cfg.progress_kills_eps {
            return false;
        }
        match (self.first_leak_t_s, other.first_leak_t_s) {
            (None, Some(_)) => return true,
            (Some(_), None) => return false,
            (Some(a), Some(b)) => {
                if a >= b + cfg.progress_first_leak_eps_s {
                    return true;
                }
                if b >= a + cfg.progress_first_leak_eps_s {
                    return false;
                }
            }
            (None, None) => {}
        }
        self.op_deaths < other.op_deaths
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crisis_dist_threshold_scales_physically_with_speed() {
        let cfg = CombatPolicyConfig::default();
        let d1 = cfg.crisis_dist_threshold_tiles(1.0);
        let d2 = cfg.crisis_dist_threshold_tiles(2.0);
        assert!((d1 - 3.0592).abs() < 1e-3, "1x threshold expected ~3.06, got {d1}");
        assert!((d2 - 3.5392).abs() < 1e-3, "2x threshold expected ~3.54, got {d2}");
        assert!(d2 > d1);
        // 非有限或越界倍速自动夹紧在 [1.0, 2.0]
        assert_eq!(cfg.crisis_dist_threshold_tiles(f32::NAN), d1);
        assert_eq!(cfg.crisis_dist_threshold_tiles(0.5), d1);
        assert_eq!(cfg.crisis_dist_threshold_tiles(4.0), d2);
    }

    #[test]
    fn role_hp_floor_orders_ranged_above_melee_above_defender() {
        let cfg = CombatPolicyConfig::default();
        let def_floor = cfg.role_hp_floor(true, false);
        let melee_floor = cfg.role_hp_floor(false, false);
        let ranged_floor = cfg.role_hp_floor(false, true);
        assert_eq!(def_floor, 0.30);
        assert_eq!(melee_floor, 0.40);
        assert_eq!(ranged_floor, 0.55);
        assert!(ranged_floor > melee_floor && melee_floor > def_floor);
    }

    #[test]
    fn trial_progress_lexicographic_and_hysteresis_semantics() {
        let cfg = CombatPolicyConfig::default();
        let t_bad = TrialProgress {
            won: false,
            leaks: 3,
            kills_ratio: 0.40,
            first_leak_t_s: Some(30.0),
            op_deaths: 2,
        };
        let t_fewer_leaks = TrialProgress {
            won: false,
            leaks: 1,
            kills_ratio: 0.35,
            first_leak_t_s: Some(25.0),
            op_deaths: 3,
        };
        assert!(t_fewer_leaks.is_better_than(&t_bad));
        assert!(t_fewer_leaks.has_meaningful_progress_over(&t_bad, &cfg));
        assert!(!t_bad.has_meaningful_progress_over(&t_fewer_leaks, &cfg));

        // 相同漏怪下，击杀比增幅 < 0.05 不算实质进展，>= 0.05 才算
        let t_same_leak_small = TrialProgress {
            won: false,
            leaks: 1,
            kills_ratio: 0.38,
            first_leak_t_s: Some(27.0),
            op_deaths: 3,
        };
        assert!(t_same_leak_small.is_better_than(&t_fewer_leaks));
        assert!(!t_same_leak_small.has_meaningful_progress_over(&t_fewer_leaks, &cfg));

        let t_same_leak_big_kills = TrialProgress {
            won: false,
            leaks: 1,
            kills_ratio: 0.41,
            first_leak_t_s: Some(25.0),
            op_deaths: 3,
        };
        assert!(t_same_leak_big_kills.has_meaningful_progress_over(&t_fewer_leaks, &cfg));

        // 首漏推迟 >= 5.0s 构成实质进展
        let t_later_leak = TrialProgress {
            won: false,
            leaks: 1,
            kills_ratio: 0.36,
            first_leak_t_s: Some(31.0),
            op_deaths: 3,
        };
        assert!(t_later_leak.has_meaningful_progress_over(&t_fewer_leaks, &cfg));
    }
}
