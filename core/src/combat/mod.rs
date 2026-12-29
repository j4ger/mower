//! 实时作战控制子系统（MIT-clean，零 GPL 依赖）。
//!
//! 模块边界：
//! - `types`：UniFFI 0.29 跨语言记录、枚举、错误与单一帧决策包 `CombatDecision`；
//! - `geometry`：Unity `CanvasScaler(Expand, 16:9)` 跨宽高比棋盘梯形、右锚定卡槽与轮盘几何；
//! - `backend`：`CombatBackend` 抽象、零模型 `DemoHeuristicBackend` 与严格对齐 `CombatONNXWrapper` 的 `OrtV7Backend`；
//! - `session`：含双锁隔离、安全熔断/冷却/结构性 Dry-Run 保证的 `IntentToGesturePlanner` 与 `CombatSession` 门面。

pub mod backend;
pub mod geometry;
pub mod session;
pub mod types;

pub use backend::{
    decode_v7_outputs, CombatBackend, CombatFrameObs, DemoHeuristicBackend, OrtV7Backend,
    RawCombatOutput, V7TensorBatch, V7_ACT5_CLASSES, V7_DIRS, V7_DIR_BIAS_FEAT, V7_ENTITIES_MAX,
    V7_ENTITY_FEAT, V7_EVENTS_MAX, V7_EVENT_FEAT, V7_GLOB_FEAT, V7_GRID_CHANNELS, V7_MASK_TYPES,
    V7_MEM_BATCH, V7_MEM_DIM, V7_MEM_LEN, V7_MEM_SLOTS, V7_REQUIRED_INPUTS, V7_REQUIRED_OUTPUTS,
    V7_SQUAD_FEAT, V7_SQUAD_SLOTS,
};
pub use geometry::{
    direction_drag_end, dock_slot_box, dock_slot_center, radial_retreat_point, radial_skill_point,
    radial_target_box, sanitize_norm, tile_box, tile_center, unity_scale, DockSpec, GridSpec,
    RadialSpec, ScreenLayout,
};
pub use session::{
    default_combat_config, CombatSession, IntentToGesturePlanner, PlannedFrame, MIN_COOLDOWN_MS,
};
pub use types::{
    CombatConfig, CombatDecision, CombatDirection, CombatError, CombatIntent, CombatMode,
    CombatTelemetry, GestureStep, GhostOverlayHint, NormArrow, NormRect,
};
