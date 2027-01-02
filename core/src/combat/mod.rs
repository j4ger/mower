//! 实时作战控制子系统（MIT-clean，零 GPL 依赖）。
//!
//! 模块边界：
//! - `types`：UniFFI 0.29 跨语言记录、枚举、错误与单一帧决策包 `CombatDecision`；
//! - `geometry`：Unity `CanvasScaler(Expand, 16:9)` 跨宽高比棋盘梯形、精确 3D 投影表、右锚定卡槽与轮盘几何；
//! - `stage`：MIT 关卡地形预设（`StagePreset`）、`Arknights-Tile-Pos` 4×4 相机投影与静态 BFS 距离场；
//! - `estimator`：零堆分配原始 RGBA -> V7/V11 张量批视觉状态估计器（`BattleStateEstimator`）；
//! - `backend`：`CombatBackend` 抽象、零模型 `DemoHeuristicBackend` 与自动兼容 V7/V11-85M 的 `OrtCombatBackend`；
//! - `config`：策略物理常量、危机预算公式、试次进展偏序与自动冲 3★ 配置收口；
//! - `settlement`：结算页星级确定性像素探针（`SettlementStarProbe`）；
//! - `session`：含双锁隔离、安全熔断/冷却/结构性 Dry-Run 保证的 `IntentToGesturePlanner` 与 `CombatSession` 门面。

pub mod backend;
pub mod config;
pub mod estimator;
pub mod geometry;
pub mod session;
pub mod settlement;
pub mod stage;
pub mod types;
pub mod vision;

pub use backend::{
    decode_combat_outputs, decode_v7_outputs, quant_dir_bias_u8, CombatBackend, CombatFrameObs,
    CombatModelVersion, DemoHeuristicBackend, OrtCombatBackend, OrtV7Backend, RawCombatOutput,
    V11TensorBatch, V12TensorBatch, V13TensorBatch, V7TensorBatch, MAX_SQUAD_SLOTS,
    V11_DIR_BIAS_FEAT, V11_ENTITY_FEAT, V11_GLOB_FEAT, V11_GRID_CHANNELS, V11_MEM_DIM_FULL,
    V11_MEM_DIM_MINI, V11_MEM_SLOTS, V11_OPTIONAL_VOBS_OUTPUTS, V11_OP_STATIC_DIM,
    V11_PAIR_BIAS_CH, V11_POLICY_STEP_MS, V11_REQUIRED_INPUTS, V11_REQUIRED_OUTPUTS,
    V11_SQUAD_DYN_DIM, V11_SQUAD_FEAT, V12_ENTITIES, V12_GLOB_DIM, V12_OP_STATIC_DIM,
    V12_POLICY_STEP_MS, V12_RANGE_CH, V12_RANGE_H, V12_RANGE_SIZE, V12_RANGE_W,
    V12_REQUIRED_INPUTS, V12_REQUIRED_OUTPUTS, V12_SQUAD_DIM, V12_SQUAD_DYN_DIM, V12_SQUAD_SLOTS,
    V13_GRID_CHANNELS, V13_POLICY_STEP_MS, V7_ACT5_CLASSES,
    V7_DIRS, V7_DIR_BIAS_FEAT, V7_ENTITIES_MAX, V7_ENTITY_FEAT, V7_EVENTS_MAX, V7_EVENT_FEAT,
    V7_GLOB_FEAT, V7_GRID_CHANNELS, V7_GRID_H_PAD, V7_GRID_W_PAD, V7_MASK_TYPES, V7_MEM_BATCH,
    V7_MEM_DIM, V7_MEM_LEN, V7_MEM_SLOTS, V7_REQUIRED_INPUTS, V7_REQUIRED_OUTPUTS, V7_SQUAD_FEAT,
    V7_SQUAD_SLOTS, V7_TILES_PAD,
};
pub use config::{AutoThreeStarConfig, CombatPolicyConfig, TrialProgress};
pub use estimator::{
    BattleStateEstimator, CausalBanKind, CausalBanPlan, CombatObsView, EstimatorStats,
    SlotPerfSummary, TileCoord, TrackedDeploy, TrialSpatialSnapshot, TrialSummary,
};
pub use settlement::{
    combat_probe_settlement_stars, probe_settlement_stars, probe_settlement_stars_with_stride,
    SettlementStarResult, SETTLEMENT_STAR_BOXES_VP,
};
pub use geometry::{
    direction_drag_end, dock_slot_box, dock_slot_box_phys, dock_slot_center,
    dock_slot_center_phys, radial_retreat_point, radial_skill_point, radial_target_box,
    resolve_tile_box, resolve_tile_center, sanitize_norm, tile_box, tile_center, unity_scale,
    DockSpec, GridSpec, RadialSpec, ScreenLayout, TileProjectionTable, MAX_PHYS_DOCK_SLOTS,
};
pub use session::{
    default_combat_config, CombatSession, IntentToGesturePlanner, PlannedFrame, MIN_COOLDOWN_MS,
};
pub use stage::{
    build_coarse_bfs_route_intel_6ch, decode_sparse_route_intel_6ch, is_tile_in_bitmask,
    BuildableKind, CameraProjection, DynamicBfsFields, RowOrigin, SquadSlotPreset, StagePreset,
    StageStaticFields, StageSummary, StageTilePreset,
};
pub use types::{
    CombatConfig, CombatDecision, CombatDirection, CombatError, CombatIntent, CombatMode,
    CombatTelemetry, GestureStep, GhostOverlayHint, NormArrow, NormRect,
};
pub use vision::{
    CombatVisionBackend, CombatVisionFrame, CombatVisionSummary, CV2_DENSITY_CHANNELS,
    CV2_GEOM_CHANNELS, CV2_HIDDEN_CHANNELS,
};
