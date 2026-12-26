//! 除草机（Mower）Rust 核心（v2）。
//!
//! 分层架构（ADR-0005 / ADR-0006）：
//! - 感知层：`ui_encoder`（MowerUIEncoder v1.1 离线双头模型）+ `ocr`（PP-OCRv4_mobile 离线 OCR）；
//! - 引擎基础设施：`core`（帧差分静止检测、时序滞回、异步 OCR 工人、安全门控、ScreenGraph 与 PipelineEngine）；
//! - 强类型日常任务：`tasks`（签到/邮件/任务、公开招募、刷理智、寻字选关、信用商店）与 `recruit` 求解器；
//! - 跨 FFI 门面：`core::engine::MowerEngine`（日常流水线）+ `Mower`（M1 最小帧回环验证壳）。

uniffi::setup_scaffolding!("mower_core");

use std::sync::Mutex;

pub mod core;
pub mod ocr;
pub mod recruit;
pub mod recruit_data;
pub mod tasks;
pub mod ui_encoder;

/// 感知/决策核心输出的动作。计划 §2「动作输出」契约。
///
/// 分辨率自适应管线：Tap/Swipe 坐标为**归一化值 [0,1]**（相对屏幕宽高），
/// 与设备分辨率无关；像素换算只发生在注入边界（Kotlin 知道真实屏幕尺寸）。
#[derive(uniffi::Enum, Clone, Copy, Debug, PartialEq)]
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
    /// 系统返回键（无障碍 global action），用于脱轨恢复/弹窗关闭
    Back,
}

/// 单帧感知结果。
#[derive(uniffi::Record, Clone, Debug)]
pub struct FrameStats {
    pub width: u32,
    pub height: u32,
    pub mean_luma: f32,
    /// 与上一帧的差分像素占比（T0 帧差分种子，0 = 完全静止）
    pub changed_ratio: f32,
    /// 连续静止帧计数（遇显著变化清零）
    pub still_frames: u64,
}

#[derive(uniffi::Record, Clone, Debug)]
pub struct FrameDecision {
    pub stats: FrameStats,
    pub action: Action,
}

#[derive(uniffi::Error, Debug)]
pub enum FrameError {
    ZeroDimension,
    SizeMismatch { expected: u64, got: u64 },
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FrameError::ZeroDimension => write!(f, "frame dimensions must be non-zero"),
            FrameError::SizeMismatch { expected, got } => {
                write!(f, "frame size mismatch: expected {expected} bytes, got {got}")
            }
        }
    }
}

/// T0 判静止的变化占比阈值：低于此比例视为静止。
const STILL_RATIO_THRESHOLD: f32 = 0.005;
/// 单像素亮度差超过该值才算“变化”，容忍采集链路的噪声。
const LUMA_DIFF_THRESHOLD: u8 = 12;
/// 心跳策略：连续静止多少帧后补一次中心点击。
const HEARTBEAT_TAP_AFTER: u64 = 10;

#[derive(Default)]
struct CoreState {
    prev_luma: Option<Vec<u8>>,
    width: u32,
    height: u32,
    still_frames: u64,
    /// M1 帧回环验证开关：开启后连续静止 HEARTBEAT_TAP_AFTER 帧输出一次中心 Tap。
    /// 默认关闭——空核本身遵守“宁停不乱点”。
    heartbeat_tap: bool,
}

#[derive(uniffi::Object)]
pub struct Mower {
    state: Mutex<CoreState>,
}

#[uniffi::export]
impl Mower {
    #[uniffi::constructor]
    pub fn new() -> Self {
        Mower { state: Mutex::new(CoreState::default()) }
    }

    pub fn enable_heartbeat_tap(&self) {
        self.state.lock().unwrap().heartbeat_tap = true;
    }

    /// 恢复运行前强制重同步：丢弃冻结的差分基线。
    pub fn reset(&self) {
        let mut s = self.state.lock().unwrap();
        s.prev_luma = None;
        s.still_frames = 0;
    }

    /// 连续静止帧计数（供 Kotlin 侧诊断用）。
    pub fn still_frames(&self) -> u64 {
        self.state.lock().unwrap().still_frames
    }

    /// 送入一帧 RGBA_8888，得到感知统计与决策动作。
    pub fn process_frame(
        &self,
        frame: Vec<u8>,
        width: u32,
        height: u32,
    ) -> Result<FrameDecision, FrameError> {
        if width == 0 || height == 0 {
            return Err(FrameError::ZeroDimension);
        }
        let expected = width as u64 * height as u64 * 4;
        if frame.len() as u64 != expected {
            return Err(FrameError::SizeMismatch { expected, got: frame.len() as u64 });
        }

        let mut s = self.state.lock().unwrap();

        let n = (width as usize) * (height as usize);
        let mut luma = Vec::with_capacity(n);
        for px in frame.chunks_exact(4) {
            let (r, g, b) = (px[0] as u32, px[1] as u32, px[2] as u32);
            luma.push(((r * 299 + g * 587 + b * 114) / 1000) as u8);
        }

        let mean_luma = luma.iter().map(|&l| l as f64).sum::<f64>() / n as f64;

        let (changed_ratio, still) = match &s.prev_luma {
            Some(prev) if prev.len() == luma.len() => {
                let changed = prev
                    .iter()
                    .zip(&luma)
                    .filter(|(a, b)| a.abs_diff(**b) > LUMA_DIFF_THRESHOLD)
                    .count();
                let ratio = changed as f32 / n as f32;
                (ratio, ratio < STILL_RATIO_THRESHOLD)
            }
            _ => (1.0, false),
        };

        s.still_frames = if still { s.still_frames + 1 } else { 0 };
        let still_frames = s.still_frames;

        s.prev_luma = Some(luma);
        s.width = width;
        s.height = height;

        let action = if s.heartbeat_tap && still_frames >= HEARTBEAT_TAP_AFTER {
            s.still_frames = 0;
            Action::Tap { x: 0.5, y: 0.5 } // 归一化屏幕中心
        } else {
            Action::DoNothing
        };

        Ok(FrameDecision {
            stats: FrameStats {
                width,
                height,
                mean_luma: mean_luma as f32,
                changed_ratio,
                still_frames,
            },
            action,
        })
    }
}

#[uniffi::export]
pub fn core_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_frame(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
        (0..w as usize * h as usize).flat_map(|_| rgba).collect()
    }

    #[test]
    fn version_is_exposed() {
        assert!(!core_version().is_empty());
    }

    #[test]
    fn rejects_size_mismatch() {
        let m = Mower::new();
        let err = m.process_frame(vec![0; 10], 2, 2).unwrap_err();
        assert!(matches!(err, FrameError::SizeMismatch { expected: 16, got: 10 }));
    }

    #[test]
    fn rejects_zero_dimension() {
        let m = Mower::new();
        assert!(matches!(m.process_frame(vec![], 0, 0), Err(FrameError::ZeroDimension)));
    }

    #[test]
    fn still_frames_accumulate_and_reset() {
        let m = Mower::new();
        let f = solid_frame(4, 4, [10, 20, 30, 255]);

        let d1 = m.process_frame(f.clone(), 4, 4).unwrap();
        // 首帧没有基线，不算静止
        assert!(d1.stats.changed_ratio > 0.5);
        assert_eq!(d1.stats.still_frames, 0);
        assert_eq!(d1.action, Action::DoNothing);

        let d2 = m.process_frame(f.clone(), 4, 4).unwrap();
        assert_eq!(d2.stats.changed_ratio, 0.0);
        assert_eq!(d2.stats.still_frames, 1);

        // 明显变化 → 清零
        let d3 = m.process_frame(solid_frame(4, 4, [200, 10, 10, 255]), 4, 4).unwrap();
        assert!(d3.stats.changed_ratio > 0.5);
        assert_eq!(d3.stats.still_frames, 0);
    }

    #[test]
    fn size_change_resets_baseline() {
        let m = Mower::new();
        m.process_frame(solid_frame(4, 4, [10, 20, 30, 255]), 4, 4).unwrap();
        let d = m.process_frame(solid_frame(2, 2, [10, 20, 30, 255]), 2, 2).unwrap();
        assert!(d.stats.changed_ratio > 0.5);
        assert_eq!(d.stats.still_frames, 0);
    }

    #[test]
    fn heartbeat_disabled_by_default() {
        let m = Mower::new();
        let f = solid_frame(4, 4, [10, 20, 30, 255]);
        for _ in 0..HEARTBEAT_TAP_AFTER + 2 {
            let d = m.process_frame(f.clone(), 4, 4).unwrap();
            assert_eq!(d.action, Action::DoNothing);
        }
    }

    #[test]
    fn heartbeat_taps_center_then_resets() {
        let m = Mower::new();
        m.enable_heartbeat_tap();
        let f = solid_frame(8, 6, [10, 20, 30, 255]);
        for i in 0..HEARTBEAT_TAP_AFTER {
            let d = m.process_frame(f.clone(), 8, 6).unwrap();
            assert_eq!(d.action, Action::DoNothing, "第 {} 帧不应点击", i);
        }
        let d = m.process_frame(f, 8, 6).unwrap();
        assert_eq!(d.action, Action::Tap { x: 0.5, y: 0.5 });
        // 点击后计数归零，不会连续点击
        assert_eq!(m.still_frames(), 0);
    }
}

