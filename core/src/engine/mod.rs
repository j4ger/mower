//! 编排、协程执行器、安全门控、安全导航、环形事件日志与单一 UniFFI 门面（`MowerEngine`）。

pub mod coro;
pub mod event_log;
pub mod facade;
pub mod nav;
pub mod pipeline;
pub mod safety;
pub mod strategy;
pub mod task;
pub mod world;
