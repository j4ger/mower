//! 实时作战手势规划器（`IntentToGesturePlanner`）与跨 FFI 会话门面（`CombatSession`）。
//!
//! 为什么把安全门控、冷却节流、双锁隔离与 Dry-Run 保证收敛在 Rust 单一路径：
//! - `CombatSession` 将快锁 `state` 与慢锁 `backend` 严格分离：释放 `state` 锁后再执行推理，
//!   推理完成后重新加锁复核 `in_foreground`/`mode`/`epoch`，保证 `set_mode`/`set_foreground`/`telemetry`
//!   永不被 ONNX 阻塞，且绝不向桌面竞态派发过时手势；
//! - 任何外部高危信号（`external_danger`）、切后台（`!in_foreground`）、推理异常（`InferenceFailed`）
//!   或坐标 NaN/Inf/越界，都在 1 帧内零延迟熔断为 `CombatIntent::FailSafe` 并置 `cancel_pending = true`、清空 `steps`；
//! - `CombatMode::DryRunPreview` 在规划出口做结构性强制清零 `steps` 并置 `ghost.dry_run = true`，
//!   且仅在 `ActiveControl` 实际放行手势后才更新 `deployed_slots`。

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

use crate::combat::backend::{
    CombatBackend, CombatFrameObs, DemoHeuristicBackend, OrtV7Backend, RawCombatOutput,
};
use crate::combat::geometry::{
    direction_drag_end, dock_slot_box, dock_slot_center, radial_retreat_point, radial_skill_point,
    radial_target_box, sanitize_norm, tile_box, tile_center, DockSpec, GridSpec, RadialSpec,
    ScreenLayout,
};
use crate::combat::types::{
    CombatConfig, CombatDecision, CombatError, CombatIntent, CombatMode, CombatTelemetry,
    GestureStep, GhostOverlayHint, NormArrow,
};

/// 强制最小手势发射间隔（毫秒），防止高频误操作或无障碍队列堆积。
pub const MIN_COOLDOWN_MS: u64 = 500;

/// 部署三段式手势时序常量（毫秒）。
const DEPLOY_DRAG_TO_TILE_MS: u32 = 220;
const DEPLOY_PAUSE_MS: u32 = 90;
const DEPLOY_DRAG_DIR_MS: u32 = 160;

/// 轮盘交互（技能/撤退）三段式手势时序常量（毫秒）。
const RADIAL_TAP_HOLD_MS: u32 = 50;
const RADIAL_OPEN_PAUSE_MS: u32 = 110;

/// V7 模型已加载但尚未挂载视觉观测编码器时的状态提示文案。
const WAITING_V7_OBS_NOTE: &str = "waiting_v7_obs";
const WAITING_V7_OBS_LABEL: &str = "V7就绪·待视觉编码";

/// 规划器单帧输出（不含外层遥测聚合）。
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedFrame {
    pub intent: CombatIntent,
    pub steps: Vec<GestureStep>,
    pub ghost: Option<GhostOverlayHint>,
    pub cancel_pending: bool,
    pub confidence: f32,
}

enum PendingSlotUpdate {
    Deployed { slot: u8, row: u8, col: u8 },
    Retreated { slot: u8 },
}

/// 意图到手势的纯 Rust 安全规划器。
pub struct IntentToGesturePlanner {
    last_emit_ms: Option<u64>,
    /// 记录已实际派发部署的槽位到棋盘坐标的映射，供后续 `SkillOn` / `SkillOff` / `Retreat` 定位干员。
    deployed_slots: HashMap<u8, (u8, u8)>,
}

impl Default for IntentToGesturePlanner {
    fn default() -> Self {
        Self::new()
    }
}

impl IntentToGesturePlanner {
    pub fn new() -> Self {
        Self {
            last_emit_ms: None,
            deployed_slots: HashMap::new(),
        }
    }

    /// 仅清空已部署槽位表（模式切换时调用，绝不重置冷却计时器）。
    pub fn clear_deployed_slots(&mut self) {
        self.deployed_slots.clear();
    }

    /// 完整重置冷却与已部署槽位表（仅在 `resync` 或后台切回前台重同步时调用）。
    pub fn reset(&mut self) {
        self.last_emit_ms = None;
        self.deployed_slots.clear();
    }

    /// 将单帧原始后端输出转换为经安全门控、冷却抑制与 Dry-Run 保证的 `PlannedFrame`。
    pub fn plan(
        &mut self,
        raw: &RawCombatOutput,
        config: &CombatConfig,
        layout: &ScreenLayout,
        now_ms: u64,
        in_foreground: bool,
        external_danger: bool,
    ) -> PlannedFrame {
        // 1) 外部高危信号：无条件 1 帧零延迟熔断 + 取消在途手势
        if external_danger {
            return Self::fail_safe("检测到外部高危或付费页面，立即熔断");
        }

        // 2) 关闭模式：静默待命
        if config.mode == CombatMode::Off {
            return PlannedFrame {
                intent: CombatIntent::Wait,
                steps: Vec::new(),
                ghost: None,
                cancel_pending: false,
                confidence: 0.0,
            };
        }

        // 3) 后台隐藏：非 Off 模式下立即 1 帧熔断 + 取消在途手势
        if !in_foreground {
            return Self::fail_safe("目标应用不在前台，立即熔断并取消在途手势");
        }

        // 4) 校验配置与置信度有限性（任何 NaN/Inf/越界必须立即 FailSafe）
        if let Err(e) = config.validate() {
            return Self::fail_safe(format!("配置数值异常: {e}"));
        }
        if !raw.confidence.is_finite() || !(0.0..=1.0).contains(&raw.confidence) {
            return Self::fail_safe(format!("后端输出置信度非法: {}", raw.confidence));
        }

        let is_dry_run = config.mode == CombatMode::DryRunPreview;

        // 5) 透传后端自报的 FailSafe
        if let CombatIntent::FailSafe { reason } = &raw.intent {
            return Self::fail_safe(reason.clone());
        }

        // 6) 低置信度保护：低于 min_confidence 的非 Wait 意图安全降级为 Wait（宁停不乱点）
        if !matches!(raw.intent, CombatIntent::Wait) && raw.confidence < config.min_confidence {
            return PlannedFrame {
                intent: CombatIntent::Wait,
                steps: Vec::new(),
                ghost: Some(GhostOverlayHint {
                    tile_box: None,
                    dock_box: None,
                    drag_arrow: None,
                    dir_vector: None,
                    radial_target: None,
                    badge_text: format!("低置信待命 ({:.0}%)", raw.confidence * 100.0),
                    confidence: raw.confidence,
                    dry_run: is_dry_run,
                }),
                cancel_pending: false,
                confidence: raw.confidence,
            };
        }

        // 7) 按意图合成手势序列与幽灵覆层提示（此时暂不修改 deployed_slots，待全部门控放行后再提交）
        let mut pending_slot_update: Option<PendingSlotUpdate> = None;
        let mut planned = match &raw.intent {
            CombatIntent::Wait => {
                let badge_text = if raw.note.as_deref() == Some(WAITING_V7_OBS_NOTE) {
                    WAITING_V7_OBS_LABEL.to_string()
                } else {
                    "待命观察".to_string()
                };
                PlannedFrame {
                    intent: CombatIntent::Wait,
                    steps: Vec::new(),
                    ghost: Some(GhostOverlayHint {
                        tile_box: None,
                        dock_box: None,
                        drag_arrow: None,
                        dir_vector: None,
                        radial_target: None,
                        badge_text,
                        confidence: raw.confidence,
                        dry_run: is_dry_run,
                    }),
                    cancel_pending: false,
                    confidence: raw.confidence,
                }
            }
            CombatIntent::Deploy {
                slot,
                row,
                col,
                dir,
            } => {
                let Some((dock_x, dock_y)) = dock_slot_center(layout, &config.dock, *slot) else {
                    return Self::fail_safe(format!("部署槽位越界或坐标非法: slot={slot}"));
                };
                let Some(dock_rect) = dock_slot_box(layout, &config.dock, *slot) else {
                    return Self::fail_safe(format!("部署槽位框体非法: slot={slot}"));
                };
                let Some((tile_x, tile_y)) = tile_center(layout, &config.grid, *row, *col) else {
                    return Self::fail_safe(format!("部署地块越界或坐标非法: ({row}, {col})"));
                };
                let Some(tile_rect) = tile_box(layout, &config.grid, *row, *col) else {
                    return Self::fail_safe(format!("部署地块框体非法: ({row}, {col})"));
                };
                let Some((dir_x, dir_y)) =
                    direction_drag_end(layout, &config.radial, (tile_x, tile_y), *dir)
                else {
                    return Self::fail_safe("部署朝向终点坐标非法");
                };

                let steps = vec![
                    GestureStep::Drag {
                        x1: dock_x,
                        y1: dock_y,
                        x2: tile_x,
                        y2: tile_y,
                        duration_ms: DEPLOY_DRAG_TO_TILE_MS,
                    },
                    GestureStep::Pause {
                        ms: DEPLOY_PAUSE_MS,
                    },
                    GestureStep::Drag {
                        x1: tile_x,
                        y1: tile_y,
                        x2: dir_x,
                        y2: dir_y,
                        duration_ms: DEPLOY_DRAG_DIR_MS,
                    },
                ];

                let ghost = GhostOverlayHint {
                    tile_box: Some(tile_rect),
                    dock_box: Some(dock_rect),
                    drag_arrow: Some(NormArrow {
                        x1: dock_x,
                        y1: dock_y,
                        x2: tile_x,
                        y2: tile_y,
                    }),
                    dir_vector: Some(NormArrow {
                        x1: tile_x,
                        y1: tile_y,
                        x2: dir_x,
                        y2: dir_y,
                    }),
                    radial_target: None,
                    badge_text: format!("部署 #{slot} ({row},{col}) {}", dir.glyph()),
                    confidence: raw.confidence,
                    dry_run: is_dry_run,
                };

                pending_slot_update = Some(PendingSlotUpdate::Deployed {
                    slot: *slot,
                    row: *row,
                    col: *col,
                });

                PlannedFrame {
                    intent: raw.intent.clone(),
                    steps,
                    ghost: Some(ghost),
                    cancel_pending: false,
                    confidence: raw.confidence,
                }
            }
            CombatIntent::SkillOn { slot }
            | CombatIntent::SkillOff { slot }
            | CombatIntent::Retreat { slot } => {
                if *slot >= config.dock.slot_count {
                    return Self::fail_safe(format!("目标槽位越界: slot={slot}"));
                }
                let Some((row, col)) = raw
                    .target_tile
                    .or_else(|| self.deployed_slots.get(slot).copied())
                else {
                    return Self::fail_safe(format!("未知已部署干员站位: slot={slot}"));
                };
                let Some((tile_x, tile_y)) = tile_center(layout, &config.grid, row, col) else {
                    return Self::fail_safe(format!("目标干员地块越界: ({row}, {col})"));
                };
                let Some(tile_rect) = tile_box(layout, &config.grid, row, col) else {
                    return Self::fail_safe(format!("目标干员框体非法: ({row}, {col})"));
                };

                let is_retreat = matches!(raw.intent, CombatIntent::Retreat { .. });
                let radial_pt = if is_retreat {
                    radial_retreat_point(layout, &config.radial, (tile_x, tile_y))
                } else {
                    radial_skill_point(layout, &config.radial, (tile_x, tile_y))
                };
                let Some((rad_x, rad_y)) = radial_pt else {
                    return Self::fail_safe("轮盘目标点坐标非法");
                };
                let Some(radial_rect) = radial_target_box(layout, &config.radial, (rad_x, rad_y))
                else {
                    return Self::fail_safe("轮盘目标框体非法");
                };

                let steps = vec![
                    GestureStep::Tap {
                        x: tile_x,
                        y: tile_y,
                        hold_ms: RADIAL_TAP_HOLD_MS,
                    },
                    GestureStep::Pause {
                        ms: RADIAL_OPEN_PAUSE_MS,
                    },
                    GestureStep::Tap {
                        x: rad_x,
                        y: rad_y,
                        hold_ms: RADIAL_TAP_HOLD_MS,
                    },
                ];

                let badge_text = match raw.intent {
                    CombatIntent::SkillOn { .. } => format!("技能开启 #{slot}"),
                    CombatIntent::SkillOff { .. } => format!("技能关闭 #{slot}"),
                    CombatIntent::Retreat { .. } => format!("撤退 #{slot}"),
                    _ => unreachable!(),
                };

                let ghost = GhostOverlayHint {
                    tile_box: Some(tile_rect),
                    dock_box: dock_slot_box(layout, &config.dock, *slot),
                    drag_arrow: None,
                    dir_vector: None,
                    radial_target: Some(radial_rect),
                    badge_text,
                    confidence: raw.confidence,
                    dry_run: is_dry_run,
                };

                if is_retreat {
                    pending_slot_update = Some(PendingSlotUpdate::Retreated { slot: *slot });
                }

                PlannedFrame {
                    intent: raw.intent.clone(),
                    steps,
                    ghost: Some(ghost),
                    cancel_pending: false,
                    confidence: raw.confidence,
                }
            }
            CombatIntent::FailSafe { reason } => Self::fail_safe(reason.clone()),
        };

        // 8) 纵深防御：逐条复核全部输出手势坐标是否严格有限且位于 [0.0, 1.0]
        if !Self::all_steps_valid(&planned.steps) {
            return Self::fail_safe("手势序列包含非有限或越界归一化坐标");
        }

        // 9) 主动控制冷却节流（硬下限 500ms）：仅在实际放行手势后才提交 deployed_slots 变更，
        //    冷却抑制期或 DryRunPreview 绝不污染已部署站位表。
        if config.mode == CombatMode::ActiveControl && !planned.steps.is_empty() {
            let eff_cooldown = config.cooldown_ms.max(MIN_COOLDOWN_MS);
            let cooled_down = match self.last_emit_ms {
                Some(prev_ms) => now_ms.saturating_sub(prev_ms) >= eff_cooldown,
                None => true,
            };
            if cooled_down {
                self.last_emit_ms = Some(now_ms);
                match pending_slot_update {
                    Some(PendingSlotUpdate::Deployed { slot, row, col }) => {
                        self.deployed_slots.insert(slot, (row, col));
                    }
                    Some(PendingSlotUpdate::Retreated { slot }) => {
                        self.deployed_slots.remove(&slot);
                    }
                    None => {}
                }
            } else {
                planned.steps.clear();
            }
        }

        // 10) 结构性 Dry-Run 保证：DryRunPreview 模式下永远清空手势并标记 dry_run = true
        if config.mode == CombatMode::DryRunPreview {
            planned.steps.clear();
            if let Some(ref mut g) = planned.ghost {
                g.dry_run = true;
            }
        }

        planned
    }

    fn fail_safe(reason: impl Into<String>) -> PlannedFrame {
        PlannedFrame {
            intent: CombatIntent::FailSafe {
                reason: reason.into(),
            },
            steps: Vec::new(),
            ghost: None,
            cancel_pending: true,
            confidence: 0.0,
        }
    }

    fn all_steps_valid(steps: &[GestureStep]) -> bool {
        for step in steps {
            match *step {
                GestureStep::Tap { x, y, .. } => {
                    if sanitize_norm(x, y).is_none() {
                        return false;
                    }
                }
                GestureStep::Drag { x1, y1, x2, y2, .. } => {
                    if sanitize_norm(x1, y1).is_none() || sanitize_norm(x2, y2).is_none() {
                        return false;
                    }
                }
                GestureStep::Pause { .. } => {}
            }
        }
        true
    }
}

struct SessionState {
    backend_name: String,
    model_ready: bool,
    config: CombatConfig,
    planner: IntentToGesturePlanner,
    in_foreground: bool,
    /// 从 `ActiveControl` 切出至 `Off`/`DryRunPreview` 时锁存一次性取消信号，
    /// 确保下一帧（即使在 `Off` 模式下）仍向 Kotlin 发送 `cancel_pending = true`。
    pending_cancel: bool,
    /// 重同步纪元：若推理期间发生 `resync` 或后台切回，丢弃过期推理输出。
    epoch: u64,
    last_frame_ms: Option<u64>,
    ema_fps: f32,
    last_latency_ms: f32,
    last_intent_label: String,
    last_confidence: f32,
    step_count: u64,
    fail_safe_reason: Option<String>,
    trial_idx: u32,
}

impl SessionState {
    fn snapshot_telemetry(&self) -> CombatTelemetry {
        CombatTelemetry {
            mode: self.config.mode,
            backend_name: self.backend_name.clone(),
            fps: self.ema_fps,
            latency_ms: self.last_latency_ms,
            last_intent_label: self.last_intent_label.clone(),
            confidence: self.last_confidence,
            step_count: self.step_count,
            fail_safe_reason: self.fail_safe_reason.clone(),
            trial_idx: self.trial_idx,
            model_ready: self.model_ready,
        }
    }

    fn update_fps(&mut self, timestamp_ms: u64) {
        if let Some(prev) = self.last_frame_ms {
            let dt = timestamp_ms.saturating_sub(prev);
            if dt > 0 && dt < 10_000 {
                let inst_fps = 1000.0 / dt as f32;
                self.ema_fps = if self.ema_fps <= 0.0 {
                    inst_fps
                } else {
                    0.7 * self.ema_fps + 0.3 * inst_fps
                };
            }
        }
        self.last_frame_ms = Some(timestamp_ms);
    }

    /// 统一处理模式切换副作用：仅在模式实际变化时清空 `deployed_slots`；
    /// 离开 `ActiveControl` 时锁存 `pending_cancel = true`；绝不重置冷却计时器。
    fn apply_mode_transition(&mut self, new_mode: CombatMode) {
        let old_mode = self.config.mode;
        if new_mode == old_mode {
            return;
        }
        self.config.mode = new_mode;
        self.planner.clear_deployed_slots();
        if old_mode == CombatMode::ActiveControl {
            self.pending_cancel = true;
        }
    }

    /// 执行状态侧重同步，返回是否需要在释放 `state` 锁后清空后端递归记忆。
    fn apply_resync_state(&mut self, reset_memory: bool) -> bool {
        self.epoch = self.epoch.wrapping_add(1);
        self.last_frame_ms = None;
        self.ema_fps = 0.0;
        self.last_latency_ms = 0.0;
        self.last_intent_label = "WAIT".to_string();
        self.last_confidence = 0.0;
        self.step_count = 0;
        self.fail_safe_reason = None;
        self.planner.reset();

        if reset_memory || !self.config.multi_trial_memory {
            self.trial_idx = 0;
            true
        } else {
            self.trial_idx = self.trial_idx.saturating_add(1);
            false
        }
    }

    fn record_fail_safe(&mut self, reason: String, latency_ms: f32) -> CombatDecision {
        self.pending_cancel = false;
        self.last_latency_ms = latency_ms;
        self.last_intent_label = "FAILSAFE".to_string();
        self.last_confidence = 0.0;
        self.fail_safe_reason = Some(reason.clone());
        let telemetry = self.snapshot_telemetry();
        CombatDecision {
            intent: CombatIntent::FailSafe { reason },
            steps: Vec::new(),
            ghost: None,
            cancel_pending: true,
            telemetry,
        }
    }
}

/// UniFFI 导出的实时作战会话门面。
///
/// 为什么拆分 `state` 快锁与 `backend` 慢锁（且永不同时持有双锁）：
/// - UniFFI 0.29 导出的 `Object` 方法仅支持 `&self`；
/// - 释放 `state` 锁后再运行推理，使 `set_mode(Off)`/`set_foreground(false)`/`telemetry()`
///   始终亚微秒返回，避免切后台时竞态派发手势到系统桌面。
#[derive(uniffi::Object)]
pub struct CombatSession {
    state: Mutex<SessionState>,
    backend: Mutex<Box<dyn CombatBackend>>,
}

impl CombatSession {
    /// Rust 内部构造器，支持注入任意 `CombatBackend`（含离线单测 Mock）。
    pub fn with_backend(
        backend: Box<dyn CombatBackend>,
        config: CombatConfig,
    ) -> Result<Self, CombatError> {
        config.validate()?;
        let backend_name = backend.name().to_string();
        let model_ready = backend.model_ready();
        Ok(Self {
            state: Mutex::new(SessionState {
                backend_name,
                model_ready,
                config,
                planner: IntentToGesturePlanner::new(),
                in_foreground: true,
                pending_cancel: false,
                epoch: 0,
                last_frame_ms: None,
                ema_fps: 0.0,
                last_latency_ms: 0.0,
                last_intent_label: "WAIT".to_string(),
                last_confidence: 0.0,
                step_count: 0,
                fail_safe_reason: None,
                trial_idx: 0,
            }),
            backend: Mutex::new(backend),
        })
    }

    /// 零拷贝切片入口，供 Rust 内部与离线基准测试复用。
    pub fn on_frame_slice(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        stride_bytes: u32,
        timestamp_ms: u64,
        external_danger: bool,
    ) -> Result<CombatDecision, CombatError> {
        let t0 = Instant::now();

        // Phase 1（快锁）：检查外部高危、Off、切后台并快照推理所需参数，随即释放 state 锁
        let (grid_snap, dock_snap, epoch_before) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.update_fps(timestamp_ms);

            if external_danger {
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                return Ok(st.record_fail_safe("检测到外部高危或付费页面，立即熔断".into(), ms));
            }

            if st.config.mode == CombatMode::Off {
                let cancel_pending = std::mem::take(&mut st.pending_cancel);
                st.last_latency_ms = t0.elapsed().as_secs_f32() * 1000.0;
                st.last_intent_label = "WAIT".to_string();
                st.last_confidence = 0.0;
                st.fail_safe_reason = None;
                let telemetry = st.snapshot_telemetry();
                return Ok(CombatDecision {
                    intent: CombatIntent::Wait,
                    steps: Vec::new(),
                    ghost: None,
                    cancel_pending,
                    telemetry,
                });
            }

            if !st.in_foreground {
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                return Ok(st.record_fail_safe(
                    "目标应用不在前台，立即熔断并取消在途手势".into(),
                    ms,
                ));
            }

            (st.config.grid, st.config.dock, st.epoch)
        };

        // Phase 2（无 state 锁，仅持有 backend 慢锁）：执行布局计算与策略推理
        let layout = ScreenLayout::new(width, height)?;
        let obs = CombatFrameObs {
            rgba,
            width,
            height,
            stride_bytes,
            timestamp_ms,
            external_danger,
            layout,
            grid: grid_snap,
            dock: dock_snap,
            v7_batch: None,
        };
        let infer_res = {
            let mut backend = self.backend.lock().unwrap_or_else(|e| e.into_inner());
            backend.infer(&obs)
        };

        // Phase 3（重获 state 快锁）：复核推理期间是否发生切后台、切模式或重同步，杜绝竞态派发
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

        if !st.in_foreground {
            return Ok(st.record_fail_safe(
                "推理期间应用切出前台，立即熔断并取消在途手势".into(),
                elapsed_ms,
            ));
        }

        if st.config.mode == CombatMode::Off {
            let cancel_pending = std::mem::take(&mut st.pending_cancel);
            st.last_latency_ms = elapsed_ms;
            st.last_intent_label = "WAIT".to_string();
            st.last_confidence = 0.0;
            st.fail_safe_reason = None;
            let telemetry = st.snapshot_telemetry();
            return Ok(CombatDecision {
                intent: CombatIntent::Wait,
                steps: Vec::new(),
                ghost: None,
                cancel_pending,
                telemetry,
            });
        }

        if st.epoch != epoch_before {
            let cancel_pending = std::mem::take(&mut st.pending_cancel);
            st.last_latency_ms = elapsed_ms;
            st.last_intent_label = "WAIT".to_string();
            st.last_confidence = 0.0;
            let telemetry = st.snapshot_telemetry();
            return Ok(CombatDecision {
                intent: CombatIntent::Wait,
                steps: Vec::new(),
                ghost: None,
                cancel_pending,
                telemetry,
            });
        }

        // 将推理失败（如 NaN/Inf logits 或 h_out 异常）就地转为 1 帧 FailSafe，而非向外抛错漏发 cancel_pending
        let raw = match infer_res {
            Ok(raw) => raw,
            Err(CombatError::InferenceFailed(reason)) => {
                st.step_count = st.step_count.saturating_add(1);
                return Ok(st.record_fail_safe(format!("策略推理异常: {reason}"), elapsed_ms));
            }
            Err(other) => return Err(other),
        };

        let cfg = st.config.clone();
        let in_fg = st.in_foreground;
        let planned = st
            .planner
            .plan(&raw, &cfg, &layout, timestamp_ms, in_fg, external_danger);

        let latched_cancel = std::mem::take(&mut st.pending_cancel);
        let cancel_pending = planned.cancel_pending || latched_cancel;

        st.step_count = st.step_count.saturating_add(1);
        st.last_latency_ms = elapsed_ms;
        st.last_intent_label = if matches!(planned.intent, CombatIntent::Wait)
            && raw.note.as_deref() == Some(WAITING_V7_OBS_NOTE)
        {
            WAITING_V7_OBS_LABEL.to_string()
        } else {
            planned.intent.label()
        };
        st.last_confidence = planned.confidence;
        st.fail_safe_reason = match &planned.intent {
            CombatIntent::FailSafe { reason } => Some(reason.clone()),
            _ => None,
        };

        let telemetry = st.snapshot_telemetry();
        Ok(CombatDecision {
            intent: planned.intent,
            steps: planned.steps,
            ghost: planned.ghost,
            cancel_pending,
            telemetry,
        })
    }
}

#[uniffi::export]
impl CombatSession {
    /// 创建零模型启发式演示会话（真机开箱即用）。
    #[uniffi::constructor]
    pub fn new_demo(config: CombatConfig) -> Result<Self, CombatError> {
        Self::with_backend(Box::new(DemoHeuristicBackend::new()), config)
    }

    /// 创建基于 ONNX Runtime V7 策略模型的作战会话。
    #[uniffi::constructor]
    pub fn new_ort(
        ort_lib_path: String,
        model_path: String,
        config: CombatConfig,
    ) -> Result<Self, CombatError> {
        config.validate()?;
        let backend = OrtV7Backend::new(&ort_lib_path, &model_path)?;
        Self::with_backend(Box::new(backend), config)
    }

    /// 切换运行模式（`Off` / `DryRunPreview` / `ActiveControl`）：
    /// - 仅在模式实际变化时清空 `deployed_slots`；
    /// - 离开 `ActiveControl` 时锁存一次性 `cancel_pending = true`；
    /// - 绝不重置冷却基线，防止通过反复切换模式绕过 500ms 硬冷却下限。
    pub fn set_mode(&self, mode: CombatMode) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.apply_mode_transition(mode);
    }

    /// 热更新作战配置（校验不通过时保持旧配置不变；绝不重置冷却基线）。
    pub fn update_config(&self, config: CombatConfig) -> Result<(), CombatError> {
        config.validate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let new_mode = config.mode;
        st.apply_mode_transition(new_mode);
        st.config = config;
        Ok(())
    }

    /// 通知目标游戏是否处于前台可见态：
    /// - 切后台后下一帧（及推理中帧）立即熔断并取消在途手势；
    /// - 从后台恢复至前台（`false -> true`）时自动执行重同步语义（清空已部署表/冷却/FPS，
    ///   并在未开启 `multi_trial_memory` 时重置后端递归记忆）。
    pub fn set_foreground(&self, in_foreground: bool) {
        let need_reset_backend = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let prev = st.in_foreground;
            st.in_foreground = in_foreground;
            if !prev && in_foreground {
                st.apply_resync_state(false)
            } else {
                false
            }
        };
        if need_reset_backend {
            let mut backend = self.backend.lock().unwrap_or_else(|e| e.into_inner());
            backend.reset_memory();
        }
    }

    /// 恢复重同步（锁屏、切后台、重开作战或无障碍重连后必须调用）：
    /// - 清空 FPS 基线、冷却基线、已部署追踪表与故障原因，重置步数；
    /// - 当 `reset_memory == true` 或未开启 `multi_trial_memory` 时清零递归记忆并将 `trial_idx` 归零；
    /// - 当 `reset_memory == false && multi_trial_memory == true` 时保留 `h_mem` 并递增 `trial_idx`。
    pub fn resync(&self, reset_memory: bool) {
        let need_reset_backend = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.apply_resync_state(reset_memory)
        };
        if need_reset_backend {
            let mut backend = self.backend.lock().unwrap_or_else(|e| e.into_inner());
            backend.reset_memory();
        }
    }

    /// 消费单帧原始 RGBA_8888 字节并返回原子决策包。
    ///
    /// `stride_bytes` 传 `0` 表示紧密排列 `width * 4`；在 Android 侧可直接传入
    /// `Image.Plane.rowStride`，避免 Kotlin 端拷贝去行填充。
    pub fn on_frame(
        &self,
        rgba: Vec<u8>,
        width: u32,
        height: u32,
        stride_bytes: u32,
        timestamp_ms: u64,
        external_danger: bool,
    ) -> Result<CombatDecision, CombatError> {
        self.on_frame_slice(
            &rgba,
            width,
            height,
            stride_bytes,
            timestamp_ms,
            external_danger,
        )
    }

    /// 读取当前遥测快照（仅持有快锁，绝不被推理阻塞）。
    pub fn telemetry(&self) -> CombatTelemetry {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.snapshot_telemetry()
    }
}

/// 生成默认作战配置（默认开启 `DryRunPreview` 安全预览模式，10×14 网格，8 槽位右锚定）。
#[uniffi::export]
pub fn default_combat_config() -> CombatConfig {
    CombatConfig {
        mode: CombatMode::DryRunPreview,
        grid: GridSpec::default_10x14(),
        dock: DockSpec::default(),
        radial: RadialSpec::default(),
        cooldown_ms: 600,
        min_confidence: 0.55,
        multi_trial_memory: false,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;
    use crate::combat::geometry::{dock_slot_box, tile_box};
    use crate::combat::types::{CombatDirection, NormRect};

    struct FixedBackend {
        outputs: Vec<Result<RawCombatOutput, CombatError>>,
        idx: usize,
        reset_calls: Arc<AtomicUsize>,
    }

    impl FixedBackend {
        fn new(outputs: Vec<RawCombatOutput>) -> Self {
            Self {
                outputs: outputs.into_iter().map(Ok).collect(),
                idx: 0,
                reset_calls: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn with_results(
            outputs: Vec<Result<RawCombatOutput, CombatError>>,
            reset_calls: Arc<AtomicUsize>,
        ) -> Self {
            Self {
                outputs,
                idx: 0,
                reset_calls,
            }
        }
    }

    impl CombatBackend for FixedBackend {
        fn name(&self) -> &str {
            "mock-fixed"
        }
        fn model_ready(&self) -> bool {
            true
        }
        fn infer(&mut self, _obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
            let out = self.outputs[self.idx % self.outputs.len()].clone();
            self.idx += 1;
            out
        }
        fn reset_memory(&mut self) {
            self.reset_calls.fetch_add(1, Ordering::SeqCst);
            self.idx = 0;
        }
    }

    fn make_lit_frame(w: u32, h: u32, stride: usize, cfg: &CombatConfig) -> Vec<u8> {
        let layout = ScreenLayout::new(w, h).unwrap();
        let mut buf = vec![20u8; stride * (h as usize)];
        let paint = |buf: &mut [u8], rect: NormRect, rgba: [u8; 4]| {
            let x0 = ((rect.x0 * w as f32).floor() as usize).min(w as usize);
            let y0 = ((rect.y0 * h as f32).floor() as usize).min(h as usize);
            let x1 = ((rect.x1 * w as f32).ceil() as usize).min(w as usize);
            let y1 = ((rect.y1 * h as f32).ceil() as usize).min(h as usize);
            for y in y0..y1 {
                let row = y * stride;
                for x in x0..x1 {
                    let off = row + x * 4;
                    buf[off..off + 4].copy_from_slice(&rgba);
                }
            }
        };
        paint(
            &mut buf,
            dock_slot_box(&layout, &cfg.dock, 1).unwrap(),
            [250, 220, 90, 255],
        );
        paint(
            &mut buf,
            tile_box(&layout, &cfg.grid, 5, 7).unwrap(),
            [70, 240, 240, 255],
        );
        buf
    }

    #[test]
    fn dry_run_preview_structurally_never_emits_steps_and_marks_ghost_dry_run() {
        let cfg = default_combat_config();
        assert_eq!(cfg.mode, CombatMode::DryRunPreview);
        let session = CombatSession::new_demo(cfg.clone()).unwrap();
        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4 + 64;
        let frame = make_lit_frame(w, h, stride, &cfg);

        for i in 0..8u64 {
            let dec = session
                .on_frame_slice(&frame, w, h, stride as u32, 1000 + i * 700, false)
                .unwrap();
            assert!(dec.steps.is_empty(), "DryRunPreview must NEVER emit steps");
            assert!(!dec.cancel_pending);
            let ghost = dec.ghost.expect("DryRunPreview should provide ghost hint");
            assert!(ghost.dry_run, "DryRunPreview ghost.dry_run must be true");
        }
        assert_eq!(session.telemetry().step_count, 8);
    }

    #[test]
    fn dry_run_and_cooldown_suppressed_deploy_do_not_mutate_deployed_slots() {
        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::DryRunPreview;
        cfg.cooldown_ms = 500;
        let frame = vec![0u8; 320 * 180 * 4];

        // 1) DryRunPreview 下规划 Deploy 后切到 ActiveControl，SkillOn(target_tile=None) 不应命中 DryRun 记录
        let backend = FixedBackend::new(vec![
            RawCombatOutput {
                intent: CombatIntent::Deploy {
                    slot: 1,
                    row: 3,
                    col: 5,
                    dir: CombatDirection::Right,
                },
                confidence: 0.95,
                target_tile: Some((3, 5)),
                latency_ms: 1.0,
                note: None,
            },
            RawCombatOutput {
                intent: CombatIntent::SkillOn { slot: 1 },
                confidence: 0.95,
                target_tile: None,
                latency_ms: 1.0,
                note: None,
            },
        ]);
        let sess = CombatSession::with_backend(Box::new(backend), cfg.clone()).unwrap();
        let d_dry = sess
            .on_frame_slice(&frame, 320, 180, 0, 1000, false)
            .unwrap();
        assert!(d_dry.steps.is_empty());

        sess.set_mode(CombatMode::ActiveControl);
        let d_skill = sess
            .on_frame_slice(&frame, 320, 180, 0, 1700, false)
            .unwrap();
        assert!(
            matches!(d_skill.intent, CombatIntent::FailSafe { .. }),
            "DryRunPreview must never pollute deployed_slots"
        );
        assert!(d_skill.steps.is_empty());

        // 2) ActiveControl 下冷却抑制的 Deploy 同样不能写入 deployed_slots
        let mut active_cfg = cfg;
        active_cfg.mode = CombatMode::ActiveControl;
        let backend2 = FixedBackend::new(vec![
            RawCombatOutput {
                intent: CombatIntent::Deploy {
                    slot: 0,
                    row: 2,
                    col: 4,
                    dir: CombatDirection::Right,
                },
                confidence: 0.95,
                target_tile: Some((2, 4)),
                latency_ms: 1.0,
                note: None,
            },
            RawCombatOutput {
                intent: CombatIntent::Deploy {
                    slot: 2,
                    row: 5,
                    col: 7,
                    dir: CombatDirection::Up,
                },
                confidence: 0.95,
                target_tile: Some((5, 7)),
                latency_ms: 1.0,
                note: None,
            },
            RawCombatOutput {
                intent: CombatIntent::SkillOn { slot: 2 },
                confidence: 0.95,
                target_tile: None,
                latency_ms: 1.0,
                note: None,
            },
        ]);
        let sess2 = CombatSession::with_backend(Box::new(backend2), active_cfg).unwrap();
        // t=1000ms: slot 0 真实部署
        let a1 = sess2
            .on_frame_slice(&frame, 320, 180, 0, 1000, false)
            .unwrap();
        assert_eq!(a1.steps.len(), 3);
        // t=1200ms (< 500ms 冷却): slot 2 被冷却抑制，steps=[] 且不写入 deployed_slots
        let a2 = sess2
            .on_frame_slice(&frame, 320, 180, 0, 1200, false)
            .unwrap();
        assert!(a2.steps.is_empty());
        // t=1600ms (>= 500ms): SkillOn slot 2 找不到已部署站位 -> FailSafe
        let a3 = sess2
            .on_frame_slice(&frame, 320, 180, 0, 1600, false)
            .unwrap();
        assert!(matches!(a3.intent, CombatIntent::FailSafe { .. }));
        assert!(a3.cancel_pending);
    }

    #[test]
    fn active_control_synthesizes_deploy_and_radial_gestures_with_500ms_cooldown_floor() {
        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::ActiveControl;
        // 故意配置小于 500ms 的冷却，验证规划器强制 500ms 下限
        cfg.cooldown_ms = 100;

        let backend = FixedBackend::new(vec![
            RawCombatOutput {
                intent: CombatIntent::Deploy {
                    slot: 1,
                    row: 4,
                    col: 6,
                    dir: CombatDirection::Right,
                },
                confidence: 0.92,
                target_tile: Some((4, 6)),
                latency_ms: 2.0,
                note: None,
            },
            RawCombatOutput {
                intent: CombatIntent::SkillOn { slot: 1 },
                confidence: 0.88,
                target_tile: None, // 通过部署追踪表解析站位 (4, 6)
                latency_ms: 2.0,
                note: None,
            },
            RawCombatOutput {
                intent: CombatIntent::Retreat { slot: 1 },
                confidence: 0.90,
                target_tile: None,
                latency_ms: 2.0,
                note: None,
            },
        ]);
        let session = CombatSession::with_backend(Box::new(backend), cfg).unwrap();
        let frame = vec![0u8; 320 * 180 * 4];

        // 1) t=1000ms: Deploy 正常发射 3 段手势（Drag 220ms -> Pause 90ms -> Drag 160ms）
        let d1 = session
            .on_frame_slice(&frame, 320, 180, 0, 1000, false)
            .unwrap();
        assert_eq!(d1.steps.len(), 3);
        assert!(matches!(
            d1.steps[0],
            GestureStep::Drag {
                duration_ms: 220,
                ..
            }
        ));
        assert_eq!(d1.steps[1], GestureStep::Pause { ms: 90 });
        assert!(matches!(
            d1.steps[2],
            GestureStep::Drag {
                duration_ms: 160,
                ..
            }
        ));
        assert!(!d1.ghost.as_ref().unwrap().dry_run);
        assert!(d1.ghost.as_ref().unwrap().drag_arrow.is_some());
        assert!(d1.ghost.as_ref().unwrap().dir_vector.is_some());

        // 幂等 set_mode(ActiveControl) 绝不能重置 500ms 冷却计时器
        session.set_mode(CombatMode::ActiveControl);

        // 2) t=1250ms（距上次 250ms < 500ms 硬下限）：手势被抑制为空，但 ghost 仍正常更新
        let d2 = session
            .on_frame_slice(&frame, 320, 180, 0, 1250, false)
            .unwrap();
        assert!(matches!(d2.intent, CombatIntent::SkillOn { slot: 1 }));
        assert!(
            d2.steps.is_empty(),
            "steps must be suppressed within 500ms floor even after idempotent set_mode"
        );
        assert!(
            d2.ghost.as_ref().unwrap().radial_target.is_some(),
            "ghost preview must stay smooth during cooldown"
        );

        // 3) t=1550ms（距 t=1000ms 已满 550ms >= 500ms）：Retreat 发射 3 段轮盘手势（Tap 50ms -> Pause 110ms -> Tap 50ms）
        let d3 = session
            .on_frame_slice(&frame, 320, 180, 0, 1550, false)
            .unwrap();
        assert!(matches!(d3.intent, CombatIntent::Retreat { slot: 1 }));
        assert_eq!(d3.steps.len(), 3);
        assert!(matches!(d3.steps[0], GestureStep::Tap { hold_ms: 50, .. }));
        assert_eq!(d3.steps[1], GestureStep::Pause { ms: 110 });
        assert!(matches!(d3.steps[2], GestureStep::Tap { hold_ms: 50, .. }));
    }

    #[test]
    fn leaving_active_control_latches_one_shot_cancel_pending_even_in_off_mode() {
        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::ActiveControl;
        let frame = vec![0u8; 320 * 180 * 4];

        // ActiveControl -> Off: 下一帧在 Off 模式下也必须发出一次性 cancel_pending = true
        let sess = CombatSession::new_demo(cfg.clone()).unwrap();
        sess.set_mode(CombatMode::Off);
        let d_off1 = sess
            .on_frame_slice(&frame, 320, 180, 0, 1000, false)
            .unwrap();
        assert_eq!(d_off1.intent, CombatIntent::Wait);
        assert!(d_off1.steps.is_empty());
        assert!(d_off1.cancel_pending, "leaving ActiveControl must latch cancel_pending");

        let d_off2 = sess
            .on_frame_slice(&frame, 320, 180, 0, 1500, false)
            .unwrap();
        assert!(!d_off2.cancel_pending, "latched cancel_pending must be one-shot");

        // ActiveControl -> DryRunPreview: 下一帧同样发出一次性 cancel_pending = true 且 steps=[]
        let sess2 = CombatSession::new_demo(cfg).unwrap();
        sess2.set_mode(CombatMode::DryRunPreview);
        let d_dry1 = sess2
            .on_frame_slice(&frame, 320, 180, 0, 1000, false)
            .unwrap();
        assert!(d_dry1.steps.is_empty());
        assert!(d_dry1.cancel_pending);

        let d_dry2 = sess2
            .on_frame_slice(&frame, 320, 180, 0, 1500, false)
            .unwrap();
        assert!(!d_dry2.cancel_pending);
    }

    #[test]
    fn fail_safe_trips_in_one_frame_on_danger_background_nan_oob_and_inference_error() {
        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::ActiveControl;
        let frame = vec![0u8; 320 * 180 * 4];

        // A) 外部高危信号 -> 1 帧熔断 + cancel_pending = true + steps = []
        let sess = CombatSession::new_demo(cfg.clone()).unwrap();
        let d_danger = sess
            .on_frame_slice(&frame, 320, 180, 0, 1000, true)
            .unwrap();
        assert!(matches!(d_danger.intent, CombatIntent::FailSafe { .. }));
        assert!(d_danger.cancel_pending);
        assert!(d_danger.steps.is_empty());
        assert!(d_danger.telemetry.fail_safe_reason.is_some());

        // B) 切后台 -> 1 帧熔断 + cancel_pending = true + steps = []
        sess.set_foreground(false);
        let d_bg = sess
            .on_frame_slice(&frame, 320, 180, 0, 1600, false)
            .unwrap();
        assert!(matches!(d_bg.intent, CombatIntent::FailSafe { .. }));
        assert!(d_bg.cancel_pending);
        assert!(d_bg.steps.is_empty());

        // C) 后端输出 NaN 置信度 -> FailSafe + cancel_pending = true + steps = []
        let nan_backend = FixedBackend::new(vec![RawCombatOutput {
            intent: CombatIntent::Deploy {
                slot: 0,
                row: 2,
                col: 3,
                dir: CombatDirection::Up,
            },
            confidence: f32::NAN,
            target_tile: Some((2, 3)),
            latency_ms: 1.0,
            note: None,
        }]);
        let sess_nan = CombatSession::with_backend(Box::new(nan_backend), cfg.clone()).unwrap();
        let d_nan = sess_nan
            .on_frame_slice(&frame, 320, 180, 0, 1000, false)
            .unwrap();
        assert!(matches!(d_nan.intent, CombatIntent::FailSafe { .. }));
        assert!(d_nan.cancel_pending);
        assert!(d_nan.steps.is_empty());

        // D) 后端输出越界 slot -> FailSafe + cancel_pending = true + steps = []
        let oob_backend = FixedBackend::new(vec![RawCombatOutput {
            intent: CombatIntent::Deploy {
                slot: 99,
                row: 2,
                col: 3,
                dir: CombatDirection::Left,
            },
            confidence: 0.95,
            target_tile: Some((2, 3)),
            latency_ms: 1.0,
            note: None,
        }]);
        let sess_oob = CombatSession::with_backend(Box::new(oob_backend), cfg.clone()).unwrap();
        let d_oob = sess_oob
            .on_frame_slice(&frame, 320, 180, 0, 1000, false)
            .unwrap();
        assert!(matches!(d_oob.intent, CombatIntent::FailSafe { .. }));
        assert!(d_oob.cancel_pending);
        assert!(d_oob.steps.is_empty());

        // E) 后端返回 InferenceFailed（如 NaN/Inf logits 或 h_out）-> 就地转为 1 帧 FailSafe 决策并写入遥测
        let err_backend = FixedBackend::with_results(
            vec![Err(CombatError::InferenceFailed("h_out 包含 NaN".into()))],
            Arc::new(AtomicUsize::new(0)),
        );
        let sess_err = CombatSession::with_backend(Box::new(err_backend), cfg.clone()).unwrap();
        let d_err = sess_err
            .on_frame_slice(&frame, 320, 180, 0, 1000, false)
            .unwrap();
        assert!(matches!(d_err.intent, CombatIntent::FailSafe { .. }));
        assert!(d_err.cancel_pending);
        assert!(d_err.steps.is_empty());
        assert!(d_err
            .telemetry
            .fail_safe_reason
            .as_deref()
            .unwrap_or("")
            .contains("h_out"));

        // F) 规划器遇到畸形 NaN 配置 -> FailSafe + cancel_pending = true + steps = []
        let mut planner = IntentToGesturePlanner::new();
        let mut bad_cfg = cfg;
        bad_cfg.grid.top_left_x = f32::NAN;
        let layout = ScreenLayout::new(1920, 1080).unwrap();
        let p = planner.plan(
            &RawCombatOutput {
                intent: CombatIntent::Deploy {
                    slot: 0,
                    row: 1,
                    col: 1,
                    dir: CombatDirection::Up,
                },
                confidence: 0.9,
                target_tile: Some((1, 1)),
                latency_ms: 1.0,
                note: None,
            },
            &bad_cfg,
            &layout,
            1000,
            true,
            false,
        );
        assert!(matches!(p.intent, CombatIntent::FailSafe { .. }));
        assert!(p.cancel_pending);
        assert!(p.steps.is_empty());
    }

    #[test]
    fn resync_and_foreground_return_clear_state_and_honor_memory_policy() {
        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::ActiveControl;
        cfg.multi_trial_memory = true;

        let sess = CombatSession::new_demo(cfg.clone()).unwrap();
        let frame = make_lit_frame(640, 360, 640 * 4, &cfg);

        // 先跑一帧建立步数与 FPS
        let d1 = sess
            .on_frame_slice(&frame, 640, 360, 0, 1000, false)
            .unwrap();
        assert_eq!(d1.telemetry.step_count, 1);
        assert_eq!(d1.telemetry.trial_idx, 0);

        // resync(false) + multi_trial_memory=true -> 保留记忆并递增 trial_idx，步数归零
        sess.resync(false);
        let t1 = sess.telemetry();
        assert_eq!(t1.trial_idx, 1);
        assert_eq!(t1.step_count, 0);
        assert_eq!(t1.fail_safe_reason, None);

        // resync(true) -> 强制清空记忆与 trial_idx
        sess.resync(true);
        let t2 = sess.telemetry();
        assert_eq!(t2.trial_idx, 0);
        assert_eq!(t2.step_count, 0);

        // 验证 set_foreground(false -> true) 触发重同步（清空 deployed_slots + 重置冷却 + 重置后端记忆）
        let mut single_trial_cfg = cfg;
        single_trial_cfg.multi_trial_memory = false;
        let resets = Arc::new(AtomicUsize::new(0));
        let backend = FixedBackend::with_results(
            vec![
                Ok(RawCombatOutput {
                    intent: CombatIntent::Deploy {
                        slot: 0,
                        row: 2,
                        col: 3,
                        dir: CombatDirection::Right,
                    },
                    confidence: 0.95,
                    target_tile: Some((2, 3)),
                    latency_ms: 1.0,
                    note: None,
                }),
                Ok(RawCombatOutput {
                    intent: CombatIntent::SkillOn { slot: 0 },
                    confidence: 0.95,
                    target_tile: None,
                    latency_ms: 1.0,
                    note: None,
                }),
            ],
            resets.clone(),
        );
        let sess_fg = CombatSession::with_backend(Box::new(backend), single_trial_cfg).unwrap();
        let small = vec![0u8; 320 * 180 * 4];
        let _ = sess_fg
            .on_frame_slice(&small, 320, 180, 0, 1000, false)
            .unwrap();
        assert_eq!(resets.load(Ordering::SeqCst), 0);

        // 切后台再切回前台 -> 触发 resync：后端 reset_memory 被调用，且冷却已重置（t=1100ms 仍可正常部署）
        sess_fg.set_foreground(false);
        sess_fg.set_foreground(true);
        assert_eq!(resets.load(Ordering::SeqCst), 1);

        let d_after = sess_fg
            .on_frame_slice(&small, 320, 180, 0, 1100, false)
            .unwrap();
        assert_eq!(
            d_after.steps.len(),
            3,
            "foreground return resync should reset cooldown and restart from fresh state"
        );
    }

    #[test]
    fn split_locks_prevent_mid_inference_race_and_keep_control_calls_non_blocking() {
        use std::sync::Barrier;
        use std::thread;

        struct BlockingBackend {
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
        }

        impl CombatBackend for BlockingBackend {
            fn name(&self) -> &str {
                "blocking-mock"
            }
            fn model_ready(&self) -> bool {
                true
            }
            fn infer(&mut self, _obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
                self.entered.wait();
                self.release.wait();
                Ok(RawCombatOutput {
                    intent: CombatIntent::Deploy {
                        slot: 0,
                        row: 3,
                        col: 5,
                        dir: CombatDirection::Right,
                    },
                    confidence: 0.99,
                    target_tile: Some((3, 5)),
                    latency_ms: 5.0,
                    note: None,
                })
            }
            fn reset_memory(&mut self) {}
        }

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::ActiveControl;
        let sess = Arc::new(
            CombatSession::with_backend(
                Box::new(BlockingBackend {
                    entered: entered.clone(),
                    release: release.clone(),
                }),
                cfg,
            )
            .unwrap(),
        );

        let sess_worker = sess.clone();
        let worker = thread::spawn(move || {
            let frame = vec![0u8; 320 * 180 * 4];
            sess_worker
                .on_frame_slice(&frame, 320, 180, 0, 1000, false)
                .unwrap()
        });

        // 等待推理线程进入 backend.infer（此时 state 快锁必须已释放）
        entered.wait();
        // telemetry() 与 set_foreground(false) 必须立即返回且绝不阻塞在 backend 慢锁上
        let _snap = sess.telemetry();
        sess.set_foreground(false);
        release.wait();

        let dec = worker.join().unwrap();
        assert!(
            matches!(dec.intent, CombatIntent::FailSafe { .. }),
            "mid-inference backgrounding must fail-safe instead of dispatching steps to launcher"
        );
        assert!(dec.steps.is_empty());
        assert!(dec.cancel_pending);
    }

    #[test]
    fn waiting_v7_obs_note_surfaces_explicit_label_in_ghost_and_telemetry() {
        let cfg = default_combat_config();
        let backend = FixedBackend::new(vec![RawCombatOutput {
            intent: CombatIntent::Wait,
            confidence: 0.0,
            target_tile: None,
            latency_ms: 0.0,
            note: Some("waiting_v7_obs".to_string()),
        }]);
        let sess = CombatSession::with_backend(Box::new(backend), cfg).unwrap();
        let frame = vec![0u8; 320 * 180 * 4];
        let dec = sess
            .on_frame_slice(&frame, 320, 180, 0, 1000, false)
            .unwrap();
        assert_eq!(dec.intent, CombatIntent::Wait);
        assert!(dec.steps.is_empty());
        assert_eq!(
            dec.ghost.as_ref().unwrap().badge_text,
            "V7就绪·待视觉编码"
        );
        assert_eq!(dec.telemetry.last_intent_label, "V7就绪·待视觉编码");
    }
}
