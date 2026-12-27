//! 除草机 v2 核心共享基础类型与跨宽高比几何标定。
//!
//! 为什么单独收敛在 `core::types`：
//! - `Pos`（Unity `CanvasScaler(Expand, 16:9)` 锚定公式）与 `stage_detail_*_roi`
//!   被 `ScreenGraph` 与全部 `DailyTask` 共用；
//! - `FrameRateMode` 与 `StopReason` 直接跨 UniFFI 导出给 Kotlin 壳作为节流与停机单一真相源。

use serde::{Deserialize, Serialize};

/// 像素坐标基准分辨率（历史实测横屏全分辨率，供 `Pos::Px` 兜底使用）。
pub const NAV_BASE_W: u32 = 2656;
pub const NAV_BASE_H: u32 = 1220;

/// 动作坐标的三种写法。
///
/// * [`Pos::Px`]：按基准分辨率宽高各自归一化，适用于地图内容节点。
/// * [`Pos::Norm`]：直接相对当前帧宽高的归一化比例 `[0, 1]`，适用于全宽等分 `HorizontalLayoutGroup`（如终端底部 7 列页签栏）。
/// * [`Pos::Rel`]：锚点 + Unity 基准短边 `S` 千分比偏移，适用于贴边或居中锚定的 UI 框体按钮，
///   在 4:3 / 16:9 / 20:9 挖孔 / 21:9 宽屏上均稳定命中中心。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pos {
    Px { x: u32, y: u32 },
    Norm(f64, f64),
    /// `anchor`: `lt`/`tc`/`rt`/`lc`/`c`/`rc`/`lb`/`bc`/`rb`（含 `l`/`r` 定横向，含 `t`/`b` 定纵向，否则居中）
    Rel {
        anchor: &'static str,
        dx: i32,
        dy: i32,
    },
}

impl Pos {
    /// 将坐标解算为相对当前帧尺寸 `(fw, fh)` 的归一化坐标 `[0, 1]`。
    pub fn resolve(&self, fw: u32, fh: u32) -> (f64, f64) {
        match self {
            Pos::Px { x, y } => (*x as f64 / NAV_BASE_W as f64, *y as f64 / NAV_BASE_H as f64),
            Pos::Norm(x, y) => (x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)),
            Pos::Rel { anchor, dx, dy } => {
                // 横屏匹配 Unity CanvasScaler(Expand, 16:9)：宽屏（>=16:9）退化为 fh，
                // 窄横屏（如 4:3 平板）按宽 * 9/16 等比缩放，使按钮框体跨宽高比命中中心。
                let s = if fw > fh {
                    (fh as f64).min(fw as f64 * 9.0 / 16.0)
                } else {
                    fw.min(fh) as f64
                };
                let ax = match anchor.chars().next() {
                    Some('l') => 0.0,
                    Some('r') => fw as f64,
                    _ => fw as f64 / 2.0,
                };
                let ay = match anchor.chars().last() {
                    Some('t') => 0.0,
                    Some('b') => fh as f64,
                    _ => fh as f64 / 2.0,
                };
                (
                    (ax + *dx as f64 / 1000.0 * s) / fw as f64,
                    (ay + *dy as f64 / 1000.0 * s) / fh as f64,
                )
            }
        }
    }
}

/// `stage_detail` 右上角理智数字 ROI（归一化 `[x0, y0, x1, y1]`）。
///
/// 为什么选 `stage_detail` 而非主页作为主校准位：主页主题/看板娘会移动或遮挡理智区，
/// 而 `stage_detail` 右上角 `cur/max` 固定锚定在右上角（避开左侧大脑图标），
/// 经 4:3 / 16:9 / 20:9 / 21:9 / 真机 2656×1220 五档宽高比实测均完整包住数字。
pub fn stage_detail_sanity_roi(fw: u32, fh: u32) -> [f32; 4] {
    let w = fw.max(1) as f32;
    let h = fh.max(1) as f32;
    let u = h.min(w * 9.0 / 16.0);
    let x0 = ((w - 0.215 * u) / w).clamp(0.0, 1.0);
    let x1 = ((w - 0.015 * u) / w).clamp(0.0, 1.0);
    let y0 = (0.020 * u / h).clamp(0.0, 1.0);
    let y1 = (0.085 * u / h).clamp(0.0, 1.0);
    [x0, y0, x1, y1]
}

/// `stage_detail` 右下角「开始行动」按钮内单关理智消耗 ROI（例如 `-6` / `-18` / `-36`）。
pub fn stage_detail_cost_roi(fw: u32, fh: u32) -> [f32; 4] {
    let w = fw.max(1) as f32;
    let h = fh.max(1) as f32;
    let u = h.min(w * 9.0 / 16.0);
    let x0 = ((w - 0.145 * u) / w).clamp(0.0, 1.0);
    let x1 = ((w - 0.035 * u) / w).clamp(0.0, 1.0);
    let y0 = ((h - 0.072 * u) / h).clamp(0.0, 1.0);
    let y1 = ((h - 0.024 * u) / h).clamp(0.0, 1.0);
    [x0, y0, x1, y1]
}

/// 捕获帧率档位（plan §3.5）：导航/交互 `Low`（~4fps），战斗等待/收工 `Idle`（~1fps）。
#[derive(uniffi::Enum, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrameRateMode {
    Low,
    Idle,
}

impl FrameRateMode {
    /// 建议节流间隔（毫秒）。Kotlin 按此节流并下发 `setFrameRate` hint。
    pub fn interval_ms(self) -> u64 {
        match self {
            FrameRateMode::Low => 250,
            FrameRateMode::Idle => 1000,
        }
    }
}

/// 类型化停机原因（面向人的一句话提示全部收敛在 Rust 侧，Kotlin 不重复维护映射）。
#[derive(uniffi::Enum, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StopReason {
    /// 轮数跑满——正常收工
    RoundsDone,
    /// 预算/理智不足——正常收工
    BudgetExhausted,
    /// 认不出屏幕（含战斗中出现的意外屏）
    UnknownScreen,
    /// 动作发出后屏幕无变化：点了没反应
    StepStuck,
    /// 战斗超时（可能战斗失败/阵容不匹配）
    BattleTimeout,
    /// 结算页退不出去（多为多页摘要或点击位置不对）
    DismissTimeout,
    /// 决策层/导航图连续故障
    RouterError,
    /// 命中高危/付费/账户红线界面（ADR-0005 双头正交硬拦截）
    DangerScreen,
    /// 代理指挥失误或战斗失败（需人工检查队伍/重新录制代理）
    BattleFailed,
    /// 过渡加载持续超时（疑似断线、热更或界面卡死）
    LoadingTimeout,
}

impl StopReason {
    /// 面向人的一句话：**指向下一步动作**，而不是复述现象。
    pub fn hint(self) -> &'static str {
        match self {
            StopReason::RoundsDone => "按设定轮数跑完，正常收工",
            StopReason::BudgetExhausted => "理智不足，按预期收工——可调大入场理智或减少轮数",
            StopReason::UnknownScreen => "认不出当前画面：查看失败落帧，可补充 overlay 原型或排查界面异常",
            StopReason::StepStuck => "动作发出后画面没变化：检查该步点击坐标是否受界面变化影响",
            StopReason::BattleTimeout => "战斗长时间未结束：确认代理指挥能通关，或队伍配置有变",
            StopReason::DismissTimeout => "结算页长时间退不出去：可能有多页摘要或弹窗阻挡",
            StopReason::RouterError => "决策导航连续异常：检查 ScreenGraph 边表或任务状态机日志",
            StopReason::DangerScreen => "检测到高危/付费/账户敏感界面，已立即停机保护账号",
            StopReason::BattleFailed => "代理指挥失误或作战失败：请人工检查阵容并重新录制代理",
            StopReason::LoadingTimeout => "过渡加载超时：请检查网络连接或游戏是否卡死在加载页",
        }
    }

    /// 是否属于“预期内的正常收工”（面板据此决定用中性还是警示样式）。
    pub fn is_expected(self) -> bool {
        matches!(self, StopReason::RoundsDone | StopReason::BudgetExhausted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pos_rel_follows_unity_expand_across_aspects() {
        let btn = Pos::Rel {
            anchor: "rb",
            dx: -158,
            dy: -108,
        };
        // 16:9 (1920x1080): s = 1080
        let (x16, y16) = btn.resolve(1920, 1080);
        assert!((x16 - (1920.0 - 0.158 * 1080.0) / 1920.0).abs() < 1e-6);
        assert!((y16 - (1080.0 - 0.108 * 1080.0) / 1080.0).abs() < 1e-6);

        // 4:3 (1600x1200): s = min(1200, 1600 * 9/16) = 900
        let (x43, y43) = btn.resolve(1600, 1200);
        assert!((x43 - (1600.0 - 0.158 * 900.0) / 1600.0).abs() < 1e-6);
        assert!((y43 - (1200.0 - 0.108 * 900.0) / 1200.0).abs() < 1e-6);
    }

    #[test]
    fn stage_detail_rois_stay_within_unit_bounds() {
        for (w, h) in [(1920, 1080), (1600, 1200), (2400, 1080), (2352, 1008)] {
            for roi in [stage_detail_sanity_roi(w, h), stage_detail_cost_roi(w, h)] {
                assert!(roi[0] >= 0.0 && roi[0] < roi[2] && roi[2] <= 1.0);
                assert!(roi[1] >= 0.0 && roi[1] < roi[3] && roi[3] <= 1.0);
            }
        }
    }

    #[test]
    fn stop_reason_expected_classification() {
        assert!(StopReason::RoundsDone.is_expected());
        assert!(StopReason::BudgetExhausted.is_expected());
        assert!(!StopReason::DangerScreen.is_expected());
        assert!(!StopReason::UnknownScreen.is_expected());
        assert!(!StopReason::LoadingTimeout.is_expected());
    }
}
