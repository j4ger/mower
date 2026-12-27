//! 端侧感知管线（纯离线，零 Android 依赖）。
//!
//! 职责边界：
//! - `motion`：64×36 帧差分静止检测；
//! - `probes`：亚毫秒局部小控件视觉探针（代理勾选框 / 基建铃铛 / 疲劳红点 / 心情条）；
//! - `ui_encoder`：`MowerUIEncoder v1.1` 双头视觉编码器与 `overlay_prototypes.json` 零重训扩展；
//! - `ocr`：`PP-OCRv4_mobile` 纯 Rust 后处理与识别；
//! - `ocr_worker`：独立后台异步 OCR 线程（带 `screen_epoch` 防过期）；
//! - `smoother`：普通屏 2-of-3 滞回平滑 + 高危 1 帧零延迟直通。

pub mod motion;
pub mod ocr;
pub mod ocr_worker;
pub mod probes;
pub mod smoother;
pub mod ui_encoder;
