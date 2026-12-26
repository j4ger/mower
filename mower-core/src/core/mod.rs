//! 除草机 v2 核心基础设施层（纯 Rust，零 Android 依赖）。
//!
//! 将画面静止检测、时序滞回防抖、世界状态快照与异步 OCR 工人解耦，
//! 供上层强类型日常任务与无真机离线仿真测试共同复用。

pub mod engine;
pub mod motion;
pub mod nav;
pub mod ocr_worker;
pub mod pipeline;
pub mod safety;
pub mod smoother;
pub mod task;
pub mod types;
pub mod world;
