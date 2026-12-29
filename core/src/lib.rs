//! 除草机（Mower）Rust 核心（v2）。
//!
//! 六层架构（见 `docs/architecture.md`）：
//! - `types`：跨宽高比几何标定（`Pos::Rel`）、帧率档位（`FrameRateMode`）与类型化停机原因（`StopReason`）；
//! - `perception`：端侧感知管线（`FrameDiff` / `UiEncoder v1.1` / `PP-OCRv4_mobile` / `OcrWorker` / `TemporalSmoother`）；
//! - `engine`：世界快照、安全门控、82 屏 `ScreenGraph`、`PipelineEngine` 与单一 UniFFI 门面 `MowerEngine`；
//! - `tasks`：强类型日常任务集（签到邮件任务、公开招募及求解器、刷理智、寻字选关、信用商店）。

uniffi::setup_scaffolding!("mower_core");

pub mod combat;
pub mod engine;
pub mod perception;
pub mod tasks;
pub mod types;

use serde::{Deserialize, Serialize};

/// 感知/决策核心输出的归一化动作契约。
///
/// Tap/Swipe 坐标为归一化值 `[0, 1]`（相对屏幕宽高），与设备分辨率无关；
/// 像素换算仅发生在 Android 无障碍注入边界。
#[derive(uniffi::Enum, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Action {
    DoNothing,
    Tap { x: f64, y: f64 },
    Swipe {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        ms: u32,
    },
    Wait { ms: u32 },
    PauseCapture,
    /// 系统返回键（无障碍 global action），用于安全导航返回或弹窗关闭
    Back,
}

#[uniffi::export]
pub fn core_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_exposed() {
        assert!(!core_version().is_empty());
    }
}
