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
    CombatBackend, CombatFrameObs, DemoHeuristicBackend, OrtCombatBackend, RawCombatOutput,
    MAX_SQUAD_SLOTS,
};
use crate::combat::estimator::{
    frame_center_luma, BattleStateEstimator, CombatObsView, TrackedDeploy,
};
use crate::combat::geometry::{
    detect_active_viewport, direction_drag_end, dock_slot_box_phys, dock_slot_center_phys,
    radial_retreat_point, radial_skill_point, radial_target_box, resolve_tile_box,
    resolve_tile_center, resolve_tile_deploy_center, resolve_tile_side_center, sanitize_norm,
    DockSpec, GridSpec, RadialSpec, ScreenLayout, TileProjectionTable,
};
use crate::combat::stage::{SquadSlotPreset, StagePreset};
use crate::combat::types::{
    CombatConfig, CombatDecision, CombatDirection, CombatError, CombatIntent, CombatMode,
    CombatTelemetry, GestureStep, GhostOverlayHint, NormArrow,
};
use crate::combat::vision::{CombatVisionBackend, CombatVisionSummary};

/// 强制最小手势发射间隔（毫秒），防止高频误操作或无障碍队列堆积。
pub const MIN_COOLDOWN_MS: u64 = 500;

/// 闭环部署视觉确认窗口常量（毫秒/帧）。
const DEPLOY_CONFIRM_DELAY_MS: u64 = 400;
const DEPLOY_CONFIRM_TIMEOUT_MS: u64 = 2200;
const DEPLOY_CONFIRM_MIN_HITS: u8 = 2;
const DEPLOY_CONFIRM_MAX_PROBES: u8 = 5;

/// 单槽位部署失误自愈退避基准步长（毫秒）与最大连续档位（2.5s -> 5.0s -> 7.5s -> 10.0s）。
const DEPLOY_MISS_BACKOFF_BASE_MS: u64 = 2500;
const DEPLOY_MISS_BACKOFF_MAX_TIER: u8 = 4;

/// 已部署干员阵亡判定宽限与连续空地帧数（1.5s @ 4 fps）。
const DEATH_CHECK_GRACE_MS: u64 = 2500;
const DEATH_CONFIRM_EMPTY_FRAMES: u8 = 6;

/// 部署三段式手势时序常量（毫秒）：拖出卡片时游戏会切至 10° 侧视角 (`view_side`)，
/// 280ms 拖至侧视角格点确保相机平移完全落定再抬指，随后 100ms 展开朝向菱形、180ms 划出朝向。
const DEPLOY_DRAG_TO_TILE_MS: u32 = 280;
const DEPLOY_PAUSE_MS: u32 = 100;
const DEPLOY_DRAG_DIR_MS: u32 = 180;

/// 轮盘交互（技能/撤退）三段式手势时序常量（毫秒）。
const RADIAL_TAP_HOLD_MS: u32 = 50;
const RADIAL_OPEN_PAUSE_MS: u32 = 110;

/// 抬指后 10° 侧视角相机回正过渡保护窗口（毫秒）：期间时钟已恢复正常 `1×/2×`，仅抑制空间差分误检。
const CAMERA_SETTLE_MS: u64 = 300;

/// V11 1 Hz GRU 策略门控抖动容差（毫秒）：吸收 MediaProjection 帧时钟 ±40ms 抖动且不累积漂移。
const POLICY_JITTER_TOLERANCE_MS: u64 = 40;

/// 模型已加载但尚未挂载视觉观测编码器时的状态提示文案。
const WAITING_V7_OBS_NOTE: &str = "waiting_v7_obs";
const WAITING_V7_OBS_LABEL: &str = "V7就绪·待视觉编码";
const WAITING_V11_OBS_NOTE: &str = "waiting_v11_obs";
const WAITING_V11_OBS_LABEL: &str = "V11就绪·待视觉编码";
const WAITING_V12_OBS_NOTE: &str = "waiting_v12_obs";
const WAITING_V12_OBS_LABEL: &str = "V12就绪·待视觉编码";

/// 规划器单帧输出（不含外层遥测聚合）。
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedFrame {
    pub intent: CombatIntent,
    pub steps: Vec<GestureStep>,
    pub ghost: Option<GhostOverlayHint>,
    pub cancel_pending: bool,
    pub confidence: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TrackedUnit {
    row: u8,
    col: u8,
    dir: CombatDirection,
    deploy_ms: u64,
    deploy_seq: u64,
    absent_frames: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingDeploy {
    slot: u8,
    row: u8,
    col: u8,
    dir: CombatDirection,
    emit_ms: u64,
    /// 部署手势物理抬指时刻（发射时估算为 `emit_ms + total_dur_ms`，抬指回调到达时更新为真实抬指时刻），
    /// 用于与 DP OCR 采图时间戳比对，避免游戏已扣费后视觉确认再扣第二次。
    deploy_lift_ms: u64,
    confirm_hits: u8,
    probe_frames: u8,
}

enum PendingSlotUpdate {
    Deployed {
        slot: u8,
        row: u8,
        col: u8,
        dir: CombatDirection,
    },
    SkillOn {
        slot: u8,
    },
    Retreated {
        slot: u8,
    },
}

/// 规划器向视觉估计器回传的离散状态事件（用于费用扣减/返还、阵亡入库与清理过期幽灵覆层）。
#[derive(Default)]
struct EstimatorFeedback {
    /// 已确认部署 `(logical_slot, deploy_lift_ms)`。
    confirmed_deploy: Option<(u8, u64)>,
    pending_deploy_missed: bool,
    retreated_slot: Option<u8>,
    skill_on_slot: Option<u8>,
    died_units: Vec<(u8, u8, u8)>,
}

impl EstimatorFeedback {
    fn is_empty(&self) -> bool {
        self.confirmed_deploy.is_none()
            && self.retreated_slot.is_none()
            && self.skill_on_slot.is_none()
            && self.died_units.is_empty()
    }

    /// 任一离散站位事件发生（部署确认/回滚/阵亡）时，均需立即清掉过期的 `last_policy_ghost`。
    fn invalidated_ghost(&self) -> bool {
        self.confirmed_deploy.is_some()
            || self.pending_deploy_missed
            || !self.died_units.is_empty()
    }
}

/// 计算一组原子手势步骤的总物理执行时长（毫秒，用于对齐战术冷却与子弹时间窗口）。
pub(crate) fn steps_total_duration_ms(steps: &[GestureStep]) -> u64 {
    steps.iter().fold(0u64, |acc, step| {
        let d = match *step {
            GestureStep::Tap { hold_ms, .. } => hold_ms as u64,
            GestureStep::Drag { duration_ms, .. } => duration_ms as u64,
            GestureStep::Pause { ms } => ms as u64,
        };
        acc.saturating_add(d)
    })
}

/// 意图到手势的纯 Rust 安全规划器（含 2-of-3 闭环部署校验与阵亡摘除）。
pub struct IntentToGesturePlanner {
    last_emit_ms: Option<u64>,
    /// 与手势物理执行总时长对齐的冷却截止时间戳（`now + total_dur.max(300) + 200`），
    /// 防止 Rust 在 Kotlin `GestureExecutor` 仍在执行期间提前放行并错改内部状态。
    cooldown_until_ms: u64,
    /// 记录已确认部署的槽位站位、真实朝向与空地计数器。
    deployed_slots: HashMap<u8, TrackedUnit>,
    /// 单调递增部署序号（用于 V11 嘲讽与部署顺位排名）。
    next_deploy_seq: u64,
    /// 在途待视觉确认的部署手势（2-of-3 命中后转正，超时回滚解锁槽位）。
    pending_deploy: Option<PendingDeploy>,
    /// 单槽位部署失误退避截止时间戳（毫秒），避免策略反复拖放不兼容卡片空耗战斗窗口。
    slot_miss_until_ms: [u64; MAX_SQUAD_SLOTS],
    /// 单槽位连续部署失误次数（确认落地、重置或时钟回退时清零）。
    slot_consec_misses: [u8; MAX_SQUAD_SLOTS],
    /// 归因诊断统计。
    deploy_emitted: u32,
    deploy_confirmed: u32,
    deploy_missed: u32,
    op_deaths_detected: u32,
    skill_emitted: u32,
    retreat_emitted: u32,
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
            cooldown_until_ms: 0,
            deployed_slots: HashMap::new(),
            next_deploy_seq: 0,
            pending_deploy: None,
            slot_miss_until_ms: [0; MAX_SQUAD_SLOTS],
            slot_consec_misses: [0; MAX_SQUAD_SLOTS],
            deploy_emitted: 0,
            deploy_confirmed: 0,
            deploy_missed: 0,
            op_deaths_detected: 0,
            skill_emitted: 0,
            retreat_emitted: 0,
        }
    }

    /// 仅清空已部署槽位表与在途部署（模式切换时调用，绝不重置冷却计时器）。
    pub fn clear_deployed_slots(&mut self) {
        self.deployed_slots.clear();
        self.next_deploy_seq = 0;
        self.pending_deploy = None;
    }

    /// 完整重置冷却与已部署槽位表（仅在 `resync` 或后台切回前台重同步时调用）。
    pub fn reset(&mut self) {
        self.last_emit_ms = None;
        self.cooldown_until_ms = 0;
        self.deployed_slots.clear();
        self.next_deploy_seq = 0;
        self.pending_deploy = None;
        self.slot_miss_until_ms.fill(0);
        self.slot_consec_misses.fill(0);
    }

    /// 帧时间戳回退时重锚所有内部墙钟计时器，杜绝冷却/部署确认/阵亡检测因 `saturating_sub == 0` 永久死锁。
    fn on_clock_rollback(&mut self, now_ms: u64) {
        self.last_emit_ms = None;
        self.cooldown_until_ms = 0;
        self.slot_miss_until_ms.fill(0);
        self.slot_consec_misses.fill(0);
        if let Some(ref mut pd) = self.pending_deploy {
            pd.emit_ms = now_ms;
            pd.deploy_lift_ms = now_ms;
        }
        for unit in self.deployed_slots.values_mut() {
            unit.deploy_ms = now_ms;
        }
    }

    /// 记录在途部署手势的真实抬指时刻（由 `set_gesture_busy(false, now_ms)` 下降沿触发）。
    fn on_gesture_lift(&mut self, lift_ms: u64) {
        if let Some(ref mut pd) = self.pending_deploy {
            pd.deploy_lift_ms = lift_ms;
        }
    }

    /// 零堆分配导出当前处于部署失误退避冷却期的逻辑槽位掩码，交由 `BattleStateEstimator` 清零对应部署掩码，
    /// 使 V7/V11/V12 掩码 softmax 在下一次 1 Hz 策略步立即改选次优合法干员而非空转 Wait。
    pub fn deploy_cooldown_mask(&self, now_ms: u64) -> [bool; MAX_SQUAD_SLOTS] {
        let mut mask = [false; MAX_SQUAD_SLOTS];
        for k in 0..MAX_SQUAD_SLOTS {
            mask[k] = now_ms < self.slot_miss_until_ms[k];
        }
        mask
    }

    /// 零堆分配导出已确认部署的最多 12 槽位站位与真实朝向快照，供 `BattleStateEstimator` 构建严格动作掩码与覆盖场。
    pub fn deployed_slots_array(&self) -> [Option<TrackedDeploy>; MAX_SQUAD_SLOTS] {
        let mut out = [None; MAX_SQUAD_SLOTS];
        for (&slot, &unit) in &self.deployed_slots {
            if (slot as usize) < MAX_SQUAD_SLOTS {
                out[slot as usize] = Some(TrackedDeploy {
                    row: unit.row,
                    col: unit.col,
                    dir: unit.dir,
                    deploy_seq: unit.deploy_seq,
                });
            }
        }
        out
    }

    fn pending_deploy_snapshot(&self) -> Option<PendingDeploy> {
        self.pending_deploy
    }

    /// 根据本帧视觉探针推进 2-of-3 部署闭环确认与干员阵亡摘除，返回需同步给估计器的反馈事件。
    fn reconcile_visual_feedback(
        &mut self,
        now_ms: u64,
        pending_probe_hit: Option<bool>,
        empty_tile_flags: &[bool],
        feedback: &mut EstimatorFeedback,
    ) {
        // 1) 推进在途部署 2-of-3 闭环确认 FSM
        if let Some(mut pd) = self.pending_deploy {
            let elapsed = now_ms.saturating_sub(pd.emit_ms);
            if elapsed >= DEPLOY_CONFIRM_DELAY_MS {
                pd.probe_frames = pd.probe_frames.saturating_add(1);
                if pending_probe_hit.unwrap_or(false) {
                    pd.confirm_hits = pd.confirm_hits.saturating_add(1);
                }
                if pd.confirm_hits >= DEPLOY_CONFIRM_MIN_HITS {
                    self.next_deploy_seq = self.next_deploy_seq.saturating_add(1);
                    let seq = self.next_deploy_seq;
                    self.deployed_slots.insert(
                        pd.slot,
                        TrackedUnit {
                            row: pd.row,
                            col: pd.col,
                            dir: pd.dir,
                            deploy_ms: now_ms,
                            deploy_seq: seq,
                            absent_frames: 0,
                        },
                    );
                    self.pending_deploy = None;
                    if (pd.slot as usize) < MAX_SQUAD_SLOTS {
                        self.slot_consec_misses[pd.slot as usize] = 0;
                        self.slot_miss_until_ms[pd.slot as usize] = 0;
                    }
                    self.deploy_confirmed = self.deploy_confirmed.saturating_add(1);
                    feedback.confirmed_deploy = Some((pd.slot, pd.deploy_lift_ms));
                } else if pd.probe_frames >= DEPLOY_CONFIRM_MAX_PROBES
                    || elapsed >= DEPLOY_CONFIRM_TIMEOUT_MS
                {
                    // 部署手势未落地 -> 回滚解锁该槽位、计入手势失误并施加阶梯退避（2.5s -> 10s）
                    self.pending_deploy = None;
                    if (pd.slot as usize) < MAX_SQUAD_SLOTS {
                        let idx = pd.slot as usize;
                        let consec = self.slot_consec_misses[idx].saturating_add(1);
                        self.slot_consec_misses[idx] = consec;
                        let backoff_ms = DEPLOY_MISS_BACKOFF_BASE_MS
                            .saturating_mul(consec.min(DEPLOY_MISS_BACKOFF_MAX_TIER) as u64);
                        self.slot_miss_until_ms[idx] = now_ms.saturating_add(backoff_ms);
                    }
                    self.deploy_missed = self.deploy_missed.saturating_add(1);
                    feedback.pending_deploy_missed = true;
                } else {
                    self.pending_deploy = Some(pd);
                }
            }
        }

        // 2) 检测已确认部署干员是否阵亡（连续 6 帧地块空地化 -> 摘除并记入 EV_OP_DIED）
        let mut to_remove: Vec<(u8, u8, u8)> = Vec::new();
        for (&slot, unit) in &mut self.deployed_slots {
            if (slot as usize) >= empty_tile_flags.len() {
                continue;
            }
            if now_ms.saturating_sub(unit.deploy_ms) < DEATH_CHECK_GRACE_MS {
                unit.absent_frames = 0;
                continue;
            }
            if empty_tile_flags[slot as usize] {
                unit.absent_frames = unit.absent_frames.saturating_add(1);
                if unit.absent_frames >= DEATH_CONFIRM_EMPTY_FRAMES {
                    to_remove.push((slot, unit.row, unit.col));
                }
            } else {
                unit.absent_frames = 0;
            }
        }
        for (slot, r, c) in to_remove {
            self.deployed_slots.remove(&slot);
            self.op_deaths_detected = self.op_deaths_detected.saturating_add(1);
            feedback.died_units.push((slot, r, c));
        }
    }

    /// 将单帧原始后端输出转换为经安全门控、冷却抑制与 Dry-Run 保证的 `PlannedFrame`（使用 `GridSpec` 梯形投影）。
    pub fn plan(
        &mut self,
        raw: &RawCombatOutput,
        config: &CombatConfig,
        layout: &ScreenLayout,
        now_ms: u64,
        in_foreground: bool,
        external_danger: bool,
    ) -> PlannedFrame {
        self.plan_with_projection(
            raw,
            config,
            layout,
            None,
            now_ms,
            in_foreground,
            external_danger,
        )
    }

    /// 带可选精确 3D 投影表的规划入口；当挂载 `StagePreset` 时优先命中像素级 3D 地块中心与包围盒。
    #[allow(clippy::too_many_arguments)]
    pub fn plan_with_projection(
        &mut self,
        raw: &RawCombatOutput,
        config: &CombatConfig,
        layout: &ScreenLayout,
        tile_proj: Option<&TileProjectionTable>,
        now_ms: u64,
        in_foreground: bool,
        external_danger: bool,
    ) -> PlannedFrame {
        let mut ignored = EstimatorFeedback::default();
        self.plan_with_context(
            raw,
            config,
            layout,
            tile_proj,
            None,
            None,
            false,
            now_ms,
            in_foreground,
            external_danger,
            &mut ignored,
        )
    }

    /// 完整上下文规划入口：支持物理↔逻辑卡槽重映射、真实干员名徽章与 2-of-3 闭环部署确认。
    #[allow(clippy::too_many_arguments)]
    fn plan_with_context(
        &mut self,
        raw: &RawCombatOutput,
        config: &CombatConfig,
        layout: &ScreenLayout,
        tile_proj: Option<&TileProjectionTable>,
        dock_phys_map: Option<&[Option<u8>]>,
        slot_names: Option<&[String]>,
        use_closed_loop_deploy: bool,
        now_ms: u64,
        in_foreground: bool,
        external_danger: bool,
        feedback: &mut EstimatorFeedback,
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
                let badge_text = match raw.note.as_deref() {
                    Some(WAITING_V7_OBS_NOTE) => WAITING_V7_OBS_LABEL.to_string(),
                    Some(WAITING_V11_OBS_NOTE) => WAITING_V11_OBS_LABEL.to_string(),
                    Some(WAITING_V12_OBS_NOTE) => WAITING_V12_OBS_LABEL.to_string(),
                    _ => "待命观察".to_string(),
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
                // 使用 12 卡物理坐标投影解析重映射后的物理槽位（0..11），支持 9~12 人编队最左端低费开局干员
                let phys_slot = dock_phys_map
                    .and_then(|m| m.get(*slot as usize).copied().flatten())
                    .unwrap_or(*slot);
                let Some((dock_x, dock_y)) =
                    dock_slot_center_phys(layout, &config.dock, phys_slot)
                else {
                    return Self::fail_safe(format!(
                        "部署槽位越界或坐标非法: logical={slot}, phys={phys_slot}"
                    ));
                };
                let Some(dock_rect) = dock_slot_box_phys(layout, &config.dock, phys_slot) else {
                    return Self::fail_safe(format!(
                        "部署槽位框体非法: logical={slot}, phys={phys_slot}"
                    ));
                };
                let Some((tile_x, tile_y)) =
                    resolve_tile_center(layout, &config.grid, tile_proj, *row, *col)
                else {
                    return Self::fail_safe(format!("部署地块越界或坐标非法: ({row}, {col})"));
                };
                let Some(tile_rect) =
                    resolve_tile_box(layout, &config.grid, tile_proj, *row, *col)
                else {
                    return Self::fail_safe(format!("部署地块框体非法: ({row}, {col})"));
                };
                // 关键实机物理规律：手指从底栏拖出干员卡瞬间，明日方舟展开左侧干员面板并将相机切至 10° 侧视角 (`view_side`)，
                // 全图地块整体向右平移约 1 格（~160–210px @ 2400×1080，但不触发点选已部署干员的 0.56 相机居中）。
                // 因此实际落点与划向起点必须锚定在纯 `view_side` 格点，而 `tile_box` 保持正常视角以对齐预演观察画面。
                let (drop_x, drop_y) =
                    resolve_tile_deploy_center(layout, &config.grid, tile_proj, *row, *col)
                        .unwrap_or((tile_x, tile_y));
                let Some((dir_x, dir_y)) =
                    direction_drag_end(layout, &config.radial, (drop_x, drop_y), *dir)
                else {
                    return Self::fail_safe("部署朝向终点坐标非法");
                };
                let Some((ghost_dir_x, ghost_dir_y)) =
                    direction_drag_end(layout, &config.radial, (tile_x, tile_y), *dir)
                else {
                    return Self::fail_safe("幽灵朝向终点坐标非法");
                };

                let steps = vec![
                    GestureStep::Drag {
                        x1: dock_x,
                        y1: dock_y,
                        x2: drop_x,
                        y2: drop_y,
                        duration_ms: DEPLOY_DRAG_TO_TILE_MS,
                    },
                    GestureStep::Pause {
                        ms: DEPLOY_PAUSE_MS,
                    },
                    GestureStep::Drag {
                        x1: drop_x,
                        y1: drop_y,
                        x2: dir_x,
                        y2: dir_y,
                        duration_ms: DEPLOY_DRAG_DIR_MS,
                    },
                ];

                let real_name = slot_names
                    .and_then(|ns| ns.get(*slot as usize))
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty());
                let badge_text = match real_name {
                    Some(name) => format!("部署 {name} ({row},{col}) {}", dir.glyph()),
                    None if phys_slot != *slot => {
                        format!("部署 #{slot}->P{phys_slot} ({row},{col}) {}", dir.glyph())
                    }
                    None => format!("部署 #{slot} ({row},{col}) {}", dir.glyph()),
                };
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
                        x2: ghost_dir_x,
                        y2: ghost_dir_y,
                    }),
                    radial_target: None,
                    badge_text,
                    confidence: raw.confidence,
                    dry_run: is_dry_run,
                };

                pending_slot_update = Some(PendingSlotUpdate::Deployed {
                    slot: *slot,
                    row: *row,
                    col: *col,
                    dir: *dir,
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
                let max_slot = (config.dock.slot_count as usize).max(MAX_SQUAD_SLOTS);
                if (*slot as usize) >= max_slot {
                    return Self::fail_safe(format!("目标槽位越界: slot={slot}"));
                }
                let Some((row, col)) = raw
                    .target_tile
                    .or_else(|| self.deployed_slots.get(slot).map(|u| (u.row, u.col)))
                else {
                    // 仅在 DryRunPreview 预览模式安全降级为 Wait（预览不写 deployed_slots，避免无谓熔断中断观测）；
                    // ActiveControl 严守 100% 严格 FailSafe，绝不弱化安全锁。
                    if is_dry_run {
                        return PlannedFrame {
                            intent: CombatIntent::Wait,
                            steps: Vec::new(),
                            ghost: Some(GhostOverlayHint {
                                tile_box: None,
                                dock_box: dock_slot_box_phys(
                        layout,
                        &config.dock,
                        dock_phys_map
                            .and_then(|m| m.get(*slot as usize).copied().flatten())
                            .unwrap_or(*slot),
                    ),
                                drag_arrow: None,
                                dir_vector: None,
                                radial_target: None,
                                badge_text: format!("预览待命·未追踪槽位 #{slot}"),
                                confidence: raw.confidence,
                                dry_run: true,
                            }),
                            cancel_pending: false,
                            confidence: raw.confidence,
                        };
                    }
                    return Self::fail_safe(format!("未知已部署干员站位: slot={slot}"));
                };
                let Some((tile_x, tile_y)) =
                    resolve_tile_center(layout, &config.grid, tile_proj, row, col)
                else {
                    return Self::fail_safe(format!("目标干员地块越界: ({row}, {col})"));
                };
                let Some(tile_rect) = resolve_tile_box(layout, &config.grid, tile_proj, row, col)
                else {
                    return Self::fail_safe(format!("目标干员框体非法: ({row}, {col})"));
                };

                let is_retreat = matches!(raw.intent, CombatIntent::Retreat { .. });
                // 第 1 击选中干员后游戏切换至 10° 侧视角 (`view_side`)，第 2 击轮盘按钮必须以侧视角格点为锚点
                let radial_anchor =
                    resolve_tile_side_center(layout, &config.grid, tile_proj, row, col)
                        .unwrap_or((tile_x, tile_y));
                let radial_pt = if is_retreat {
                    radial_retreat_point(layout, &config.radial, radial_anchor)
                } else {
                    radial_skill_point(layout, &config.radial, radial_anchor)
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

                let real_name = slot_names
                    .and_then(|ns| ns.get(*slot as usize))
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty());
                let badge_text = match raw.intent {
                    CombatIntent::SkillOn { .. } => match real_name {
                        Some(name) => format!("开技能 {name}"),
                        None => format!("技能开启 #{slot}"),
                    },
                    CombatIntent::SkillOff { .. } => match real_name {
                        Some(name) => format!("关技能 {name}"),
                        None => format!("技能关闭 #{slot}"),
                    },
                    CombatIntent::Retreat { .. } => match real_name {
                        Some(name) => format!("撤退 {name}"),
                        None => format!("撤退 #{slot}"),
                    },
                    _ => unreachable!(),
                };

                let ghost = GhostOverlayHint {
                    tile_box: Some(tile_rect),
                    dock_box: dock_slot_box_phys(
                        layout,
                        &config.dock,
                        dock_phys_map
                            .and_then(|m| m.get(*slot as usize).copied().flatten())
                            .unwrap_or(*slot),
                    ),
                    drag_arrow: None,
                    dir_vector: None,
                    radial_target: Some(radial_rect),
                    badge_text,
                    confidence: raw.confidence,
                    dry_run: is_dry_run,
                };

                if is_retreat {
                    pending_slot_update = Some(PendingSlotUpdate::Retreated { slot: *slot });
                } else if matches!(raw.intent, CombatIntent::SkillOn { .. }) {
                    pending_slot_update = Some(PendingSlotUpdate::SkillOn { slot: *slot });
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

        // 9) 主动控制冷却节流（硬下限 500ms）与在途部署串行门控：
        //    在途三段式部署拖拽尚未完成落地确认/回滚前，不覆盖 `pending_deploy`、不叠加发第二条拖拽，
        //    冷却抑制期或 DryRunPreview 绝不污染已部署站位表。
        if config.mode == CombatMode::ActiveControl && !planned.steps.is_empty() {
            let eff_cooldown = config.cooldown_ms.max(MIN_COOLDOWN_MS);
            let cooled_down = match self.last_emit_ms {
                Some(prev_ms) => {
                    now_ms.saturating_sub(prev_ms) >= eff_cooldown
                        && now_ms >= self.cooldown_until_ms
                }
                None => now_ms >= self.cooldown_until_ms,
            };
            let busy_deploy = use_closed_loop_deploy && self.pending_deploy.is_some();
            if cooled_down && !busy_deploy {
                let total_dur_ms = steps_total_duration_ms(&planned.steps);
                let aligned_cd = total_dur_ms
                    .max(300)
                    .saturating_add(CAMERA_SETTLE_MS + 50);
                self.last_emit_ms = Some(now_ms);
                self.cooldown_until_ms = now_ms.saturating_add(eff_cooldown.max(aligned_cd));
                match pending_slot_update {
                    Some(PendingSlotUpdate::Deployed {
                        slot,
                        row,
                        col,
                        dir,
                    }) => {
                        self.deploy_emitted = self.deploy_emitted.saturating_add(1);
                        if use_closed_loop_deploy {
                            // 挂起等待 2-of-3 视觉确认落地，避免手势失败造成虚假已部署死锁
                            self.pending_deploy = Some(PendingDeploy {
                                slot,
                                row,
                                col,
                                dir,
                                emit_ms: now_ms,
                                deploy_lift_ms: now_ms.saturating_add(total_dur_ms),
                                confirm_hits: 0,
                                probe_frames: 0,
                            });
                        } else {
                            self.next_deploy_seq = self.next_deploy_seq.saturating_add(1);
                            let seq = self.next_deploy_seq;
                            self.deployed_slots.insert(
                                slot,
                                TrackedUnit {
                                    row,
                                    col,
                                    dir,
                                    deploy_ms: now_ms,
                                    deploy_seq: seq,
                                    absent_frames: 0,
                                },
                            );
                            if (slot as usize) < MAX_SQUAD_SLOTS {
                                self.slot_consec_misses[slot as usize] = 0;
                                self.slot_miss_until_ms[slot as usize] = 0;
                            }
                            self.deploy_confirmed = self.deploy_confirmed.saturating_add(1);
                            feedback.confirmed_deploy =
                                Some((slot, now_ms.saturating_add(total_dur_ms)));
                        }
                    }
                    Some(PendingSlotUpdate::SkillOn { slot }) => {
                        self.skill_emitted = self.skill_emitted.saturating_add(1);
                        feedback.skill_on_slot = Some(slot);
                    }
                    Some(PendingSlotUpdate::Retreated { slot }) => {
                        self.deployed_slots.remove(&slot);
                        self.retreat_emitted = self.retreat_emitted.saturating_add(1);
                        feedback.retreated_slot = Some(slot);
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

#[derive(Clone, Copy, Debug)]
struct PendingOcrHud {
    kills: Option<u32>,
    total_enemies: Option<u32>,
    life: Option<u32>,
    captured_at_ms: u64,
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
    /// 可选外部 OCR 费用校准值及采图时间戳 `(dp, captured_at_ms)`（单次消费后清空）。
    pending_ocr_dp: Option<(f32, u64)>,
    /// 可选外部同帧打包 OCR 顶栏战况读数（击杀数/总敌数/目标生命，单次消费后清空）。
    pending_ocr_hud: Option<PendingOcrHud>,
    /// 已加载关卡预设对应的兜底网格（防止外部 `update_config` 传入默认 10×14 配置时冲掉关卡真实行列数）。
    preset_grid: Option<GridSpec>,
    /// V11 1 Hz GRU 策略门控基准步长（毫秒，`0` 表示逐帧推理，V11 为 `1000`，2× 时动态缩为 `500`）。
    policy_interval_ms: u64,
    /// 最近一次有效策略步的墙钟锚点（供 1×->2× 切换时及时收紧下一次策略触发时刻）。
    last_policy_anchor_ms: Option<u64>,
    /// 下一次允许触发策略推理的墙钟时间戳（漂移补偿且无卡顿补发风暴）。
    next_policy_step_ms: Option<u64>,
    /// 实际执行的策略推理步数（与总捕获帧数 `step_count` 区分）。
    policy_step_count: u64,
    /// 最近一次策略步生成的幽灵覆层提示（在 1 Hz 门控中间帧复用，避免覆层闪烁）。
    last_policy_ghost: Option<GhostOverlayHint>,
    /// 最近一次 V11 价值观测诊断 `(mean, std)`。
    last_v_obs: Option<(f32, f32)>,
    /// 战斗 HUD 顶栏与 DP 徽章像素探针状态（每帧同步自 `BattleStateEstimator`）。
    battle_hud_present: bool,
    /// 战斗倍速探针防抖结果（`1` 或 `2`，默认 `1`）。
    detected_speed_x: u8,
    /// 外部无障碍执行器报告的手指物理在途标志（由 Kotlin `set_gesture_busy` 更新）。
    external_gesture_busy: bool,
    /// Rust 发射手势后本地锁定的物理子弹时间截止时间戳（`now + total_dur`），仅覆盖真实拖拽/选人期。
    bullet_time_until_ms: u64,
    /// 抬指后的相机回正尾保护截止时间戳（`lift_ms + 300` 或 `now + total_dur + 300`）：
    /// 期间时钟已恢复 `1×/2×`，仅抑制空间 `bg_diff`/`motion_diff` 与策略步推进。
    camera_settling_until_ms: u64,
    /// 12 槽位干员中文名缓存（供无双锁渲染幽灵覆层徽章）。
    squad_names: [String; MAX_SQUAD_SLOTS],
    /// CombatVision V2 是否成功挂载及其输入分辨率 `(in_w, in_h)`。
    cv2_enabled: bool,
    cv2_input_size: Option<(usize, usize)>,
    /// 最近一帧通过 epoch/foreground 校验的 CombatVision V2 诊断快照。
    last_cv2_summary: Option<CombatVisionSummary>,
    /// 若构造期加载 CombatVision 失败则记录降级警告，绝不阻断 V12 策略模型加载。
    cv2_load_warning: Option<String>,
}

impl SessionState {
    #[inline]
    fn is_in_bullet_time(&self, now_ms: u64) -> bool {
        self.external_gesture_busy || now_ms < self.bullet_time_until_ms
    }

    #[inline]
    fn is_camera_settling(&self, now_ms: u64) -> bool {
        !self.is_in_bullet_time(now_ms) && now_ms < self.camera_settling_until_ms
    }

    #[inline]
    fn is_motion_guarded(&self, now_ms: u64) -> bool {
        self.is_in_bullet_time(now_ms) || now_ms < self.camera_settling_until_ms
    }

    #[inline]
    fn effective_policy_interval_ms(&self) -> u64 {
        if self.policy_interval_ms == 0 {
            0
        } else {
            self.policy_interval_ms / (self.detected_speed_x.max(1) as u64)
        }
    }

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
            battle_hud_present: self.battle_hud_present,
            detected_speed_x: self.detected_speed_x,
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
        self.last_policy_ghost = None;
        if old_mode == CombatMode::Off || new_mode == CombatMode::Off {
            self.next_policy_step_ms = None;
        }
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
        self.policy_step_count = 0;
        self.last_policy_anchor_ms = None;
        self.next_policy_step_ms = None;
        self.last_policy_ghost = None;
        self.last_v_obs = None;
        self.last_cv2_summary = None;
        self.fail_safe_reason = None;
        self.pending_ocr_dp = None;
        self.pending_ocr_hud = None;
        self.battle_hud_present = false;
        self.detected_speed_x = 1;
        self.external_gesture_busy = false;
        self.bullet_time_until_ms = 0;
        self.camera_settling_until_ms = 0;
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
        self.last_policy_ghost = None;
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

/// 慢锁后端槽位：把策略推理后端、可选 CombatVision V2 视觉后端与视觉状态估计器聚合在同一慢锁中，绝不污染快锁 `state`。
struct CombatBackendSlot {
    /// 与 `SessionState.epoch` 对齐的慢锁纪元：在 Phase 2 入口立即校验，阻止旧帧污染重置后的隐藏态。
    slot_epoch: u64,
    backend: Box<dyn CombatBackend>,
    vision: Option<CombatVisionBackend>,
    estimator: BattleStateEstimator,
}

impl CombatBackendSlot {
    /// 仅在 `new_epoch` 严格新于当前 `slot_epoch`（支持 wrap-around）时前推纪元，防止并发重同步乱序回退。
    #[inline]
    fn advance_epoch(&mut self, new_epoch: u64) {
        if new_epoch != self.slot_epoch
            && new_epoch.wrapping_sub(self.slot_epoch) < (1u64 << 63)
        {
            self.slot_epoch = new_epoch;
        }
    }
}

/// UniFFI 导出的实时作战会话门面。
///
/// 为什么拆分 `state` 快锁与 `backend_slot` 慢锁（且永不同时持有双锁）：
/// - UniFFI 0.29 导出的 `Object` 方法仅支持 `&self`；
/// - 释放 `state` 锁后再运行视觉估计与 ONNX 推理，使 `set_mode(Off)`/`set_foreground(false)`/`telemetry()`
///   始终亚微秒返回，避免切后台时竞态派发手势到系统桌面。
#[derive(uniffi::Object)]
pub struct CombatSession {
    state: Mutex<SessionState>,
    backend_slot: Mutex<CombatBackendSlot>,
}

impl CombatSession {
    /// Rust 内部构造器，支持注入任意 `CombatBackend`（含离线单测 Mock）。
    pub fn with_backend(
        backend: Box<dyn CombatBackend>,
        config: CombatConfig,
    ) -> Result<Self, CombatError> {
        Self::with_backend_and_vision(backend, None, None, config)
    }

    /// Rust 内部构造器，支持同时注入 `CombatBackend` 与可选 `CombatVisionBackend`（含降级加载警告）。
    pub fn with_backend_and_vision(
        backend: Box<dyn CombatBackend>,
        vision: Option<CombatVisionBackend>,
        cv2_load_warning: Option<String>,
        config: CombatConfig,
    ) -> Result<Self, CombatError> {
        config.validate()?;
        let cv2_enabled = vision.is_some();
        let cv2_input_size = vision.as_ref().map(CombatVisionBackend::input_size);
        let mut backend_name = backend.name().to_string();
        if cv2_enabled {
            backend_name.push_str("+cv2");
        }
        let model_ready = backend.model_ready();
        let model_version = backend.model_version();
        let policy_interval_ms = backend.policy_step_interval_ms();
        let mut estimator = BattleStateEstimator::new();
        estimator.set_model_version(model_version);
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
                pending_ocr_dp: None,
                pending_ocr_hud: None,
                preset_grid: None,
                policy_interval_ms,
                last_policy_anchor_ms: None,
                next_policy_step_ms: None,
                policy_step_count: 0,
                last_policy_ghost: None,
                last_v_obs: None,
                battle_hud_present: false,
                detected_speed_x: 1,
                external_gesture_busy: false,
                bullet_time_until_ms: 0,
                camera_settling_until_ms: 0,
                squad_names: std::array::from_fn(|_| String::new()),
                cv2_enabled,
                cv2_input_size,
                last_cv2_summary: None,
                cv2_load_warning,
            }),
            backend_slot: Mutex::new(CombatBackendSlot {
                slot_epoch: 0,
                backend,
                vision,
                estimator,
            }),
        })
    }

    /// 读取可选 CombatVision 降级加载警告（用于诊断与测试，绝不阻塞推理）。
    pub fn cv2_load_warning(&self) -> Option<String> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.cv2_load_warning.clone()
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

        // Phase 1（快锁）：检查外部高危、Off、切后台、计算 1 Hz 策略门控并快照推理参数，随即释放 state 锁
        let (
            grid_snap,
            dock_snap,
            epoch_before,
            tracked_deployed,
            pending_deploy_snap,
            deploy_cooldown_mask,
            ocr_dp_snap,
            ocr_hud_snap,
            dt_s,
            in_bullet_time_now,
            camera_settling_now,
            due_for_policy,
        ) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            // 帧时钟回退保护（如模拟器重启/NTP 校准）：重锚策略门控、手势窗口与规划器计时器，防永久死锁
            if st.last_frame_ms.is_some_and(|prev| timestamp_ms < prev) {
                st.last_policy_anchor_ms = None;
                st.next_policy_step_ms = None;
                st.bullet_time_until_ms = 0;
                st.camera_settling_until_ms = 0;
                st.planner.on_clock_rollback(timestamp_ms);
            }
            let dt_s = match st.last_frame_ms {
                Some(prev) => (timestamp_ms.saturating_sub(prev) as f32 * 0.001).clamp(0.0, 2.0),
                None => 0.25,
            };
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

            let in_bullet_time_now = st.is_in_bullet_time(timestamp_ms);
            let camera_settling_now = st.is_camera_settling(timestamp_ms);
            let motion_guarded = st.is_motion_guarded(timestamp_ms);
            let eff_interval = st.effective_policy_interval_ms();
            // 手势在途（拖拽/选人子弹时间）及抬指后 300ms 相机回正期严禁推进 GRU 或并发发射第二条手势
            let due_for_policy = if motion_guarded {
                false
            } else if eff_interval == 0 {
                true
            } else {
                match st.next_policy_step_ms {
                    None => true,
                    Some(next_ms) => {
                        timestamp_ms.saturating_add(POLICY_JITTER_TOLERANCE_MS) >= next_ms
                    }
                }
            };

            (
                st.config.grid,
                st.config.dock,
                st.epoch,
                st.planner.deployed_slots_array(),
                st.planner.pending_deploy_snapshot(),
                st.planner.deploy_cooldown_mask(timestamp_ms),
                st.pending_ocr_dp.take(),
                st.pending_ocr_hud.take(),
                dt_s,
                in_bullet_time_now,
                camera_settling_now,
                due_for_policy,
            )
        };

        // Phase 2（无 state 锁，仅持有 backend_slot 慢锁）：校验帧缓冲、扣除黑边、4 FPS 视觉追踪 + 按门控执行策略推理
        let probe_layout = ScreenLayout::new(width, height)?;
        let probe_obs = CombatFrameObs {
            rgba,
            width,
            height,
            stride_bytes,
            timestamp_ms,
            external_danger,
            layout: probe_layout,
            grid: grid_snap,
            dock: dock_snap,
            v7_batch: None,
            v11_batch: None,
            v12_batch: None,
        };
        let validated_stride = probe_obs.validate_and_stride()?;
        let (ax, ay, aw, ah) = detect_active_viewport(rgba, width, height, validated_stride);
        let layout = ScreenLayout::with_active_rect(width, height, ax, ay, aw, ah)?;

        let phase2 = {
            let mut slot = self.backend_slot.lock().unwrap_or_else(|e| e.into_inner());
            if slot.slot_epoch != epoch_before {
                None
            } else {
                let CombatBackendSlot {
                    backend,
                    vision,
                    estimator,
                    ..
                } = &mut *slot;
                estimator.set_wall_time_ms(timestamp_ms);
                estimator.set_motion_guards(in_bullet_time_now, camera_settling_now);
                if let Some((dp, cap_ms)) = ocr_dp_snap {
                    estimator.set_ocr_dp_at(dp, cap_ms);
                }
                if let Some(hud) = ocr_hud_snap {
                    estimator.set_ocr_hud_at(
                        hud.kills,
                        hud.total_enemies,
                        hud.life,
                        hud.captured_at_ms,
                    );
                }
                let has_stage_preset = estimator.has_stage_preset();

                // 4 FPS CombatVision V2 推理：仅在有效亮画面且非 10° 拖拽偏转/视口漂移时运行；
                // 黑屏过渡、拖拽偏转或视口漂移时立即清零 ConvGRU 隐藏态防止错位污染。
                let spatial_suppressed = in_bullet_time_now || camera_settling_now;
                let active_rect = (layout.act_x0, layout.act_y0, layout.act_w, layout.act_h);
                let prev_rect = estimator.cached_active_rect();
                let rect_drifted = prev_rect.2 > 0
                    && (active_rect.0.abs_diff(prev_rect.0) > 4
                        || active_rect.1.abs_diff(prev_rect.1) > 4
                        || active_rect.2.abs_diff(prev_rect.2) > 4
                        || active_rect.3.abs_diff(prev_rect.3) > 4);
                let cv2_frame = if let Some(vis) = vision.as_mut() {
                    let luma = frame_center_luma(rgba, width, height, validated_stride);
                    if luma < 0.06 || spatial_suppressed || rect_drifted {
                        vis.reset_hidden();
                        None
                    } else if let Some((preset, fields)) = estimator.stage_preset_and_fields() {
                        match vis.infer(
                            rgba,
                            width,
                            height,
                            validated_stride,
                            Some(active_rect),
                            preset,
                            fields,
                        ) {
                            Ok(frame) => Some(frame),
                            Err(_) => {
                                vis.reset_hidden();
                                None
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                let cv2_summary = cv2_frame.as_ref().map(CombatVisionSummary::from);

                let obs_view = estimator.update_from_frame_with_vision(
                    rgba,
                    width,
                    height,
                    validated_stride,
                    &layout,
                    &dock_snap,
                    dt_s,
                    None,
                    &tracked_deployed,
                    pending_deploy_snap.map(|p| p.slot),
                    &deploy_cooldown_mask,
                    due_for_policy,
                    cv2_frame.as_ref(),
                );
                let res = if due_for_policy {
                    let (v7_batch, v11_batch, v12_batch) = match obs_view {
                        CombatObsView::None => (None, None, None),
                        CombatObsView::V7(b) => (Some(b), None, None),
                        CombatObsView::V11(b) => (None, Some(b), None),
                        CombatObsView::V12(b) => (None, None, Some(b)),
                    };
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
                        v7_batch,
                        v11_batch,
                        v12_batch,
                    };
                    Some(backend.infer(&obs))
                } else {
                    None
                };
                let tile_proj = estimator.tile_projection();
                let dock_phys_map = estimator.logical_to_physical_dock();
                let pending_probe_hit = pending_deploy_snap
                    .map(|p| estimator.probe_deploy_confirmed(p.slot, p.row, p.col));
                let mut empty_tile_flags = [false; MAX_SQUAD_SLOTS];
                for k in 0..MAX_SQUAD_SLOTS {
                    if let Some(unit) = tracked_deployed[k] {
                        empty_tile_flags[k] = estimator.is_tile_visually_empty(unit.row, unit.col);
                    }
                }
                let hud_present = estimator.battle_hud_present();
                let detected_speed_x = estimator.detected_speed_x();
                Some((
                    res,
                    tile_proj,
                    dock_phys_map,
                    has_stage_preset,
                    pending_probe_hit,
                    empty_tile_flags,
                    hud_present,
                    detected_speed_x,
                    cv2_summary,
                ))
            }
        };

        // 若在 Phase 2 获取慢锁前已发生 resync / 切关 / 回前台，立即返回中性 Wait，绝不污染重置态
        let Some((
            infer_res,
            tile_proj,
            dock_phys_map,
            has_stage_preset,
            pending_probe_hit,
            empty_tile_flags,
            hud_present,
            detected_speed_x,
            cv2_summary,
        )) = phase2
        else {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let cancel_pending = std::mem::take(&mut st.pending_cancel);
            st.last_latency_ms = t0.elapsed().as_secs_f32() * 1000.0;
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
        };

        // Phase 3（重获 state 快锁）：复核推理期间是否发生切后台、切模式或重同步，杜绝竞态派发
        let (decision, est_feedback) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
            st.battle_hud_present = hud_present;
            let prev_speed = st.detected_speed_x;
            st.detected_speed_x = detected_speed_x;
            // 1× -> 2× 提速瞬间立即收紧下一次 V11 策略步截止时刻（1000ms -> 500ms）
            if detected_speed_x > prev_speed && st.policy_interval_ms > 0 {
                if let (Some(anchor), Some(next_ms)) =
                    (st.last_policy_anchor_ms, st.next_policy_step_ms)
                {
                    let faster_next = anchor.saturating_add(st.effective_policy_interval_ms());
                    st.next_policy_step_ms = Some(next_ms.min(faster_next));
                }
            }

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

            // 仅在通过 epoch / foreground / mode != Off 复核后提交本帧 CV2 诊断快照
            if let Some(cv_sum) = cv2_summary {
                st.last_cv2_summary = Some(cv_sum);
            }

            let mut feedback = EstimatorFeedback::default();
            if has_stage_preset && st.config.mode == CombatMode::ActiveControl {
                st.planner.reconcile_visual_feedback(
                    timestamp_ms,
                    pending_probe_hit,
                    &empty_tile_flags,
                    &mut feedback,
                );
            }
            if feedback.invalidated_ghost() {
                st.last_policy_ghost = None;
            }

            // V11 1 Hz 门控中间帧：仅保持 4 FPS 视觉闭环确认/阵亡摘除，不覆写策略延迟/置信度，复用未过期的幽灵覆层防闪烁
            let Some(infer_res) = infer_res else {
                let cancel_pending = std::mem::take(&mut st.pending_cancel);
                st.step_count = st.step_count.saturating_add(1);
                let ghost = st.last_policy_ghost.clone();
                let telemetry = st.snapshot_telemetry();
                let dec = CombatDecision {
                    intent: CombatIntent::Wait,
                    steps: Vec::new(),
                    ghost,
                    cancel_pending,
                    telemetry,
                };
                drop(st);
                return Ok(self.apply_feedback_and_return(dec, feedback, timestamp_ms));
            };

            // 将推理失败（如 NaN/Inf logits 或 h_out 异常）就地转为 1 帧 FailSafe，且不推进策略步计数/时钟
            let mut raw = match infer_res {
                Ok(raw) => raw,
                Err(CombatError::InferenceFailed(reason)) => {
                    st.step_count = st.step_count.saturating_add(1);
                    return Ok(st.record_fail_safe(format!("策略推理异常: {reason}"), elapsed_ms));
                }
                Err(other) => return Err(other),
            };

            // 仅在实际完成有效策略推理（非 waiting_v7/v11/v12_obs 占位待命）时推进漂移补偿时钟（1×=1000ms / 2×=500ms）
            let is_waiting_obs = matches!(
                raw.note.as_deref(),
                Some(WAITING_V7_OBS_NOTE)
                    | Some(WAITING_V11_OBS_NOTE)
                    | Some(WAITING_V12_OBS_NOTE)
            );
            if !is_waiting_obs {
                let eff_interval = st.effective_policy_interval_ms();
                if eff_interval > 0 {
                    st.last_policy_anchor_ms = Some(timestamp_ms);
                    st.next_policy_step_ms = Some(match st.next_policy_step_ms {
                        None => timestamp_ms.saturating_add(eff_interval),
                        Some(prev_due) => {
                            let ideal_next = prev_due.saturating_add(eff_interval);
                            if ideal_next <= timestamp_ms {
                                timestamp_ms.saturating_add(eff_interval)
                            } else {
                                ideal_next
                            }
                        }
                    });
                }
                st.policy_step_count = st.policy_step_count.saturating_add(1);
            }

            // 若本帧 4 FPS 闭环刚摘除某阵亡干员，同时本帧 1 Hz 推理选中该干员的技能/撤退，
            // 安全降级为 Wait 并清空 ghost，避免竞态触发误报 FailSafe
            let evicted_target_slot = match raw.intent {
                CombatIntent::SkillOn { slot }
                | CombatIntent::SkillOff { slot }
                | CombatIntent::Retreat { slot } => {
                    feedback.died_units.iter().any(|&(s, _, _)| s == slot)
                }
                _ => false,
            };
            if evicted_target_slot {
                raw.intent = CombatIntent::Wait;
                raw.target_tile = None;
                raw.note = None;
            }

            let cfg = st.config.clone();
            let in_fg = st.in_foreground;
            let squad_names = st.squad_names.clone();
            let mut planned = st.planner.plan_with_context(
                &raw,
                &cfg,
                &layout,
                tile_proj.as_deref(),
                if has_stage_preset {
                    Some(&dock_phys_map[..])
                } else {
                    None
                },
                Some(&squad_names[..]),
                has_stage_preset,
                timestamp_ms,
                in_fg,
                external_danger,
                &mut feedback,
            );
            if evicted_target_slot {
                planned.ghost = None;
            }

            // 发射可执行手势时立即分离置位：
            // 1) `bullet_time_until_ms = now + total_dur`：仅在物理拖拽/选人期按 0.2× 推进游戏时钟；
            // 2) `camera_settling_until_ms = now + total_dur + 300ms`：抬指后时钟恢复 1×/2×，但继续抑制空间差分至相机回正。
            if !planned.steps.is_empty() {
                let total_dur_ms = steps_total_duration_ms(&planned.steps);
                let bt_until = timestamp_ms.saturating_add(total_dur_ms);
                let settle_until = bt_until.saturating_add(CAMERA_SETTLE_MS);
                st.bullet_time_until_ms = st.bullet_time_until_ms.max(bt_until);
                st.camera_settling_until_ms = st.camera_settling_until_ms.max(settle_until);
            }

            let latched_cancel = std::mem::take(&mut st.pending_cancel);
            let cancel_pending = planned.cancel_pending || latched_cancel;

            // ActiveControl 下被冷却/在途部署抑制的非 Wait 意图不缓存到 last_policy_ghost，防中间帧悬留过时覆层
            let action_suppressed = cfg.mode == CombatMode::ActiveControl
                && !matches!(planned.intent, CombatIntent::Wait | CombatIntent::FailSafe { .. })
                && planned.steps.is_empty();
            st.step_count = st.step_count.saturating_add(1);
            st.last_latency_ms = elapsed_ms;
            st.last_v_obs = raw.v_obs;
            st.last_policy_ghost = if action_suppressed {
                None
            } else {
                planned.ghost.clone()
            };
            st.last_intent_label = if matches!(planned.intent, CombatIntent::Wait) {
                match raw.note.as_deref() {
                    Some(WAITING_V7_OBS_NOTE) => WAITING_V7_OBS_LABEL.to_string(),
                    Some(WAITING_V11_OBS_NOTE) => WAITING_V11_OBS_LABEL.to_string(),
                    Some(WAITING_V12_OBS_NOTE) => WAITING_V12_OBS_LABEL.to_string(),
                    _ => planned.intent.label(),
                }
            } else {
                planned.intent.label()
            };
            st.last_confidence = planned.confidence;
            st.fail_safe_reason = match &planned.intent {
                CombatIntent::FailSafe { reason } => Some(reason.clone()),
                _ => None,
            };

            let telemetry = st.snapshot_telemetry();
            (
                CombatDecision {
                    intent: planned.intent,
                    steps: planned.steps,
                    ghost: planned.ghost,
                    cancel_pending,
                    telemetry,
                },
                feedback,
            )
        };

        Ok(self.apply_feedback_and_return(decision, est_feedback, timestamp_ms))
    }

    /// Phase 4（确保调用方已释放 `state` 快锁）：按需同步费用扣减/返还与阵亡事件给估计器，严守永不双锁。
    fn apply_feedback_and_return(
        &self,
        decision: CombatDecision,
        est_feedback: EstimatorFeedback,
        timestamp_ms: u64,
    ) -> CombatDecision {
        if !est_feedback.is_empty() {
            let mut slot = self.backend_slot.lock().unwrap_or_else(|e| e.into_inner());
            slot.estimator.set_wall_time_ms(timestamp_ms);
            if let Some((s, lift_ms)) = est_feedback.confirmed_deploy {
                slot.estimator.on_deploy_confirmed_at(s, lift_ms);
            }
            if let Some(s) = est_feedback.retreated_slot {
                slot.estimator.on_retreat_confirmed(s);
            }
            if let Some(s) = est_feedback.skill_on_slot {
                slot.estimator.on_skill_on(s);
            }
            for (s, r, c) in est_feedback.died_units {
                slot.estimator.record_op_died_slot(s, r, c);
            }
        }
        decision
    }
}

#[uniffi::export]
impl CombatSession {
    /// 创建零模型启发式演示会话（真机开箱即用）。
    #[uniffi::constructor]
    pub fn new_demo(config: CombatConfig) -> Result<Self, CombatError> {
        Self::with_backend(Box::new(DemoHeuristicBackend::new()), config)
    }

    /// 创建基于 ONNX Runtime V7 / V11-85M / V12-88M 策略模型的作战会话（构造期自动识别版本）。
    #[uniffi::constructor]
    pub fn new_ort(
        ort_lib_path: String,
        model_path: String,
        config: CombatConfig,
    ) -> Result<Self, CombatError> {
        Self::new_ort_with_vision(ort_lib_path, model_path, None, config)
    }

    /// 创建基于 ONNX Runtime 策略模型 + 可选 CombatVision V2.1/V2.2 流式视觉模型的作战会话。
    ///
    /// 为什么 CombatVision 加载失败时做安全降级而非直接返回 `Err`：
    /// 端侧可能仅下发了 V12 策略权重或视觉模型文件损坏；降级回退像素视觉估计并记录告警可保证作战仍可正常运行。
    #[uniffi::constructor]
    pub fn new_ort_with_vision(
        ort_lib_path: String,
        model_path: String,
        vision_model_path: Option<String>,
        config: CombatConfig,
    ) -> Result<Self, CombatError> {
        config.validate()?;
        let backend = OrtCombatBackend::new(&ort_lib_path, &model_path)?;
        let (vision, warning) = match vision_model_path.as_deref().map(str::trim) {
            Some(p) if !p.is_empty() => match CombatVisionBackend::new(&ort_lib_path, p) {
                Ok(v) => (Some(v), None),
                Err(e) => (None, Some(e.to_string())),
            },
            _ => (None, None),
        };
        Self::with_backend_and_vision(Box::new(backend), vision, warning, config)
    }

    /// 切换运行模式（`Off` / `DryRunPreview` / `ActiveControl`）：
    /// - 仅在模式实际变化时清空 `deployed_slots`；
    /// - 离开 `ActiveControl` 时锁存一次性 `cancel_pending = true`；
    /// - 绝不重置冷却基线，防止通过反复切换模式绕过 500ms 硬冷却下限。
    pub fn set_mode(&self, mode: CombatMode) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.apply_mode_transition(mode);
    }

    /// 热更新作战配置（校验不通过时保持旧配置不变；绝不重置冷却基线；保留已加载关卡预设网格）。
    pub fn update_config(&self, mut config: CombatConfig) -> Result<(), CombatError> {
        config.validate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let new_mode = config.mode;
        st.apply_mode_transition(new_mode);
        if let Some(pg) = st.preset_grid {
            if config.grid == GridSpec::default() {
                config.grid = pg;
            }
        }
        if st.config.grid != config.grid
            || st.config.dock != config.dock
            || st.config.radial != config.radial
        {
            st.last_policy_ghost = None;
        }
        st.config = config;
        Ok(())
    }

    /// 加载 MIT 关卡地形预设 JSON（如 `1-7`、`0-1`、`CE-6`、`LS-6`），激活视觉状态估计器与精确 3D 投影。
    ///
    /// 返回精简关卡摘要（例如 `"1-7 (7x11)"`），并同步更新 `GridSpec` 行列数与四角兜底梯形。
    pub fn load_stage_preset(&self, preset_json: String) -> Result<String, CombatError> {
        // 先无锁校验 JSON 合法性，防止非法预设误推进 epoch 或破坏现有关卡状态
        StagePreset::from_json(&preset_json)?;

        // 先在快锁下推进 epoch 并立即释放，使在途帧在 Phase 2/3 立刻感知到旧纪元并安全放弃
        let new_epoch = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.epoch = st.epoch.wrapping_add(1);
            st.epoch
        };

        // 再持有慢锁完成解析与预计算、重置后端/视觉隐藏态、失效几何缓存并同步 slot_epoch，严守永不同时持双锁
        let (summary_label, fallback_grid, squad_names) = {
            let mut slot = self.backend_slot.lock().unwrap_or_else(|e| e.into_inner());
            slot.advance_epoch(new_epoch);
            let summary = slot.estimator.load_stage_preset(&preset_json)?;
            let fallback = slot
                .estimator
                .fallback_grid_spec()
                .unwrap_or_else(|| GridSpec::with_dimensions(summary.rows, summary.cols));
            let names = slot.estimator.squad_names();
            slot.backend.reset_memory();
            if let Some(ref mut vis) = slot.vision {
                vis.reset_hidden();
                vis.invalidate_geom_cache();
            }
            (summary.format_label(), fallback, names)
        };

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.preset_grid = Some(fallback_grid);
        st.config.grid = fallback_grid;
        st.squad_names = squad_names;
        st.planner.reset();
        st.trial_idx = 0;
        st.policy_step_count = 0;
        st.step_count = 0;
        st.pending_ocr_dp = None;
        st.pending_ocr_hud = None;
        st.fail_safe_reason = None;
        st.last_policy_anchor_ms = None;
        st.next_policy_step_ms = None;
        st.last_policy_ghost = None;
        st.last_v_obs = None;
        st.last_cv2_summary = None;
        st.battle_hud_present = false;
        st.detected_speed_x = 1;
        st.external_gesture_busy = false;
        st.bullet_time_until_ms = 0;
        st.camera_settling_until_ms = 0;
        Ok(summary_label)
    }

    /// 注入编队识别得到的真实干员先验 JSON（`Vec<SquadSlotPreset>`），返回加载的有效干员数（`0..=8`）。
    /// 先持慢锁更新估计器，再持快锁刷新幽灵覆层名称表，严守永不同时持双锁。
    pub fn set_squad_presets(&self, presets_json: String) -> Result<u32, CombatError> {
        let presets: Vec<SquadSlotPreset> = serde_json::from_str(&presets_json)
            .map_err(|e| CombatError::InvalidConfig(format!("解析 SquadSlotPreset JSON 失败: {e}")))?;
        let (count, names) = {
            let mut slot = self.backend_slot.lock().unwrap_or_else(|e| e.into_inner());
            slot.estimator.set_squad_presets(presets);
            (
                slot.estimator.active_slot_count() as u32,
                slot.estimator.squad_names(),
            )
        };
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.squad_names = names;
        st.last_policy_ghost = None;
        Ok(count)
    }

    /// 通知目标游戏是否处于前台可见态：
    /// - 切后台后下一帧（及推理中帧）立即熔断并取消在途手势；
    /// - 从后台恢复至前台（`false -> true`）时自动执行重同步语义（清空已部署表/冷却/FPS、
    ///   重置视觉估计器时序基线，并在未开启 `multi_trial_memory` 时重置后端递归记忆）。
    pub fn set_foreground(&self, in_foreground: bool) {
        let (did_return, need_reset_backend, new_epoch) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let prev = st.in_foreground;
            st.in_foreground = in_foreground;
            if !prev && in_foreground {
                let need_reset = st.apply_resync_state(false);
                (true, need_reset, st.epoch)
            } else {
                (false, false, st.epoch)
            }
        };
        if did_return {
            let mut slot = self.backend_slot.lock().unwrap_or_else(|e| e.into_inner());
            slot.advance_epoch(new_epoch);
            slot.estimator.reset_for_trial(need_reset_backend);
            if let Some(ref mut vis) = slot.vision {
                vis.reset_hidden();
            }
            if need_reset_backend {
                slot.backend.reset_memory();
            }
        }
    }

    /// 恢复重同步（锁屏、切后台、重开作战或无障碍重连后必须调用）：
    /// - 清空 FPS 基线、冷却基线、已部署追踪表与故障原因，重置步数与视觉估计器时序基线；
    /// - 当 `reset_memory == true` 或未开启 `multi_trial_memory` 时清零递归记忆与事件银行并将 `trial_idx` 归零；
    /// - 当 `reset_memory == false && multi_trial_memory == true` 时保留 `h_mem` 与 Try-1 事件银行并递增 `trial_idx`。
    pub fn resync(&self, reset_memory: bool) {
        let (need_reset_backend, new_epoch) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let need_reset = st.apply_resync_state(reset_memory);
            (need_reset, st.epoch)
        };
        let mut slot = self.backend_slot.lock().unwrap_or_else(|e| e.into_inner());
        slot.advance_epoch(new_epoch);
        slot.estimator.reset_for_trial(need_reset_backend);
        if let Some(ref mut vis) = slot.vision {
            vis.reset_hidden();
        }
        if need_reset_backend {
            slot.backend.reset_memory();
        }
    }

    /// 开启新一轮试次（重置视觉估计器时序基线与 DP；遵循 `multi_trial_memory` 决定是否保留 `h_mem` 与事件银行）。
    pub fn reset_trial(&self) {
        self.resync(false);
    }

    /// 注入外部 OCR 读到的实时费用（向后兼容入口，转发至 `set_ocr_dp_at(dp, u64::MAX)`）。
    pub fn set_ocr_dp(&self, dp: f32) {
        self.set_ocr_dp_at(dp, u64::MAX);
    }

    /// 注入带采图时间戳的外部 OCR 实时费用（防部署/撤退后的异步旧帧费用回写污染 `dp_est`）。
    pub fn set_ocr_dp_at(&self, dp: f32, captured_at_ms: u64) {
        if dp.is_finite() && (0.0..=99.0).contains(&dp) {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.pending_ocr_dp = Some((dp, captured_at_ms));
        }
    }

    /// 注入同帧打包 OCR 读到的实时战斗 HUD（右下 DP + 顶栏击杀/总敌数 + 目标剩余生命点）。
    pub fn set_ocr_hud_at(
        &self,
        dp: Option<f32>,
        kills: Option<u32>,
        total_enemies: Option<u32>,
        life: Option<u32>,
        captured_at_ms: u64,
    ) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = dp {
            if v.is_finite() && (0.0..=99.0).contains(&v) {
                st.pending_ocr_dp = Some((v, captured_at_ms));
            }
        }
        if kills.is_some() || total_enemies.is_some() || life.is_some() {
            st.pending_ocr_hud = Some(PendingOcrHud {
                kills,
                total_enemies,
                life,
                captured_at_ms,
            });
        }
    }

    /// 注入开局 `t=0` 异步批 OCR 读到的底栏各物理卡槽费用（`p=0..11`，无效或未识别槽填 `-1`）。
    pub fn set_dock_costs_at(&self, phys_costs: Vec<i32>, _captured_at_ms: u64) {
        let mut arr = [None; crate::combat::geometry::MAX_PHYS_DOCK_SLOTS];
        for (p, &v) in phys_costs
            .iter()
            .take(crate::combat::geometry::MAX_PHYS_DOCK_SLOTS)
            .enumerate()
        {
            if (1..=99).contains(&v) {
                arr[p] = Some(v as u8);
            }
        }
        let mut slot = self.backend_slot.lock().unwrap_or_else(|e| e.into_inner());
        slot.estimator.set_dock_costs(arr);
    }

    /// 通知无障碍手势执行器进入/退出手指物理在途忙状态：
    /// - `busy == true`：进入 `0.2×` 子弹时间保护；
    /// - `busy == false` 且由忙转闲（真实抬指边沿）：立即解除子弹时间、更新在途部署 `deploy_lift_ms`，
    ///   并武装 `now_ms + 300ms` 相机回正尾保护（绝不擦除尚未结束的尾保护窗口）；
    /// - `busy == false` 稳态轮询：不抹除已武装的本地子弹时间或相机回正尾保护。
    pub fn set_gesture_busy(&self, busy: bool, now_ms: u64) {
        let (in_bt, settling) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let was_busy = st.external_gesture_busy;
            st.external_gesture_busy = busy;
            if !busy && was_busy {
                st.bullet_time_until_ms = 0;
                st.camera_settling_until_ms = st
                    .camera_settling_until_ms
                    .max(now_ms.saturating_add(CAMERA_SETTLE_MS));
                st.planner.on_gesture_lift(now_ms);
            }
            (st.is_in_bullet_time(now_ms), st.is_camera_settling(now_ms))
        };
        let mut slot = self.backend_slot.lock().unwrap_or_else(|e| e.into_inner());
        slot.estimator.set_motion_guards(in_bt, settling);
    }

    /// 显式手势被拒绝/取消回调：立刻同时清零子弹时间与相机回正保护，避免被拒手势白白卡顿感知与时钟 ~700ms。
    pub fn on_gesture_cancelled(&self) {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.external_gesture_busy = false;
            st.bullet_time_until_ms = 0;
            st.camera_settling_until_ms = 0;
        }
        let mut slot = self.backend_slot.lock().unwrap_or_else(|e| e.into_inner());
        slot.estimator.set_motion_guards(false, false);
    }

    /// 战斗暂停界面保态冻结：仅清除帧间时钟锚点与差分前置帧，完整保留已部署干员、`elapsed_s`、空地基线与费用。
    pub fn on_battle_pause(&self) {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.last_frame_ms = None;
            st.last_policy_anchor_ms = None;
            st.next_policy_step_ms = None;
            st.external_gesture_busy = false;
            st.bullet_time_until_ms = 0;
            st.camera_settling_until_ms = 0;
        }
        let mut slot = self.backend_slot.lock().unwrap_or_else(|e| e.into_inner());
        slot.estimator.on_battle_pause();
        if let Some(ref mut vis) = slot.vision {
            vis.reset_hidden();
        }
    }

    /// 导出归因压测诊断一行摘要（含费用估计、卡槽重映射、部署确认/失误、阵亡摘除、策略步数、HUD/倍速、可选价值观测与 CV2 状态）。
    pub fn diagnostics_summary(&self) -> String {
        let (em, ok, miss, died, sk, ret, dep_cnt, psteps, last_v_obs, hud, spd, cv2_en, cv2_sz, cv2_sum) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (
                st.planner.deploy_emitted,
                st.planner.deploy_confirmed,
                st.planner.deploy_missed,
                st.planner.op_deaths_detected,
                st.planner.skill_emitted,
                st.planner.retreat_emitted,
                st.planner.deployed_slots.len(),
                st.policy_step_count,
                st.last_v_obs,
                st.battle_hud_present,
                st.detected_speed_x,
                st.cv2_enabled,
                st.cv2_input_size,
                st.last_cv2_summary,
            )
        };
        let (est, bind_summary) = {
            let slot = self.backend_slot.lock().unwrap_or_else(|e| e.into_inner());
            (slot.estimator.stats(), slot.estimator.dock_binding_summary())
        };
        let mut summary = format!(
            "dp={:.1} dep={} em={} ok={} miss={} died={} sk={} ret={} remaps={} foes={} sr={} ev={}(prev={}) psteps={}",
            est.dp_est,
            dep_cnt,
            em,
            ok,
            miss,
            died,
            sk,
            ret,
            est.dock_remap_hits,
            est.active_enemies,
            est.skill_ready_tiles,
            est.visual_event_count,
            est.prev_trial_events,
            psteps
        );
        {
            use std::fmt::Write;
            if let Some((m, s)) = last_v_obs {
                let _ = write!(&mut summary, " vobs={m:.2}±{s:.2}");
            }
            let _ = write!(
                &mut summary,
                " hud={} spd={}x dock={} bind={}",
                if hud { 1 } else { 0 },
                spd,
                est.detected_dock_count,
                bind_summary,
            );
            if cv2_en {
                if let Some(c) = cv2_sum {
                    let _ = write!(
                        &mut summary,
                        " cv2={}x{}({:.1}ms) g={} a={} b={} al={} sk={} blk={}",
                        c.in_w,
                        c.in_h,
                        c.infer_ms,
                        c.ground_count,
                        c.air_count,
                        c.boss_count,
                        c.ally_count,
                        c.skill_count,
                        est.active_roadblocks,
                    );
                } else {
                    let (w, h) = cv2_sz.unwrap_or((0, 0));
                    let _ = write!(
                        &mut summary,
                        " cv2={w}x{h}(0.0ms) g=0 a=0 b=0 al=0 sk=0 blk={}",
                        est.active_roadblocks,
                    );
                }
            } else {
                let _ = write!(&mut summary, " cv2=off");
            }
        }
        summary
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
    use crate::combat::backend::V7_SQUAD_SLOTS;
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
                v_obs: None,
            },
            RawCombatOutput {
                intent: CombatIntent::SkillOn { slot: 1 },
                confidence: 0.95,
                target_tile: None,
                latency_ms: 1.0,
                note: None,
                v_obs: None,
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
                v_obs: None,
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
                v_obs: None,
            },
            RawCombatOutput {
                intent: CombatIntent::SkillOn { slot: 2 },
                confidence: 0.95,
                target_tile: None,
                latency_ms: 1.0,
                note: None,
                v_obs: None,
            },
        ]);
        let sess2 = CombatSession::with_backend(Box::new(backend2), active_cfg).unwrap();
        // t=1000ms: slot 0 真实部署（560ms -> 相机回正至 1860ms，冷却对齐至 1910ms）
        let a1 = sess2
            .on_frame_slice(&frame, 320, 180, 0, 1000, false)
            .unwrap();
        assert_eq!(a1.steps.len(), 3);
        // t=1870ms（相机回正已结束但仍 < 910ms 对齐冷却）：slot 2 被冷却抑制，steps=[] 且不写入 deployed_slots
        let a2 = sess2
            .on_frame_slice(&frame, 320, 180, 0, 1870, false)
            .unwrap();
        assert!(a2.steps.is_empty());
        // t=1920ms (>= 910ms 冷却)：SkillOn slot 2 找不到已部署站位 -> FailSafe
        let a3 = sess2
            .on_frame_slice(&frame, 320, 180, 0, 1920, false)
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
                v_obs: None,
            },
            RawCombatOutput {
                intent: CombatIntent::SkillOn { slot: 1 },
                confidence: 0.88,
                target_tile: None, // 通过部署追踪表解析站位 (4, 6)
                latency_ms: 2.0,
                note: None,
                v_obs: None,
            },
            RawCombatOutput {
                intent: CombatIntent::Retreat { slot: 1 },
                confidence: 0.90,
                target_tile: None,
                latency_ms: 2.0,
                note: None,
                v_obs: None,
            },
        ]);
        let session = CombatSession::with_backend(Box::new(backend), cfg).unwrap();
        let frame = vec![0u8; 320 * 180 * 4];

        // 1) t=1000ms: Deploy 正常发射 3 段手势（Drag 280ms -> Pause 100ms -> Drag 180ms）
        let d1 = session
            .on_frame_slice(&frame, 320, 180, 0, 1000, false)
            .unwrap();
        assert_eq!(d1.steps.len(), 3);
        assert!(matches!(
            d1.steps[0],
            GestureStep::Drag {
                duration_ms: 280,
                ..
            }
        ));
        assert_eq!(d1.steps[1], GestureStep::Pause { ms: 100 });
        assert!(matches!(
            d1.steps[2],
            GestureStep::Drag {
                duration_ms: 180,
                ..
            }
        ));
        assert!(!d1.ghost.as_ref().unwrap().dry_run);
        assert!(d1.ghost.as_ref().unwrap().drag_arrow.is_some());
        assert!(d1.ghost.as_ref().unwrap().dir_vector.is_some());

        // 幂等 set_mode(ActiveControl) 绝不能重置冷却计时器
        session.set_mode(CombatMode::ActiveControl);

        // 2) t=1870ms（相机回正 860ms 已过，但距 t=1000ms 仍 < 910ms 对齐冷却）：手势被抑制为空，但 ghost 仍正常更新
        let d2 = session
            .on_frame_slice(&frame, 320, 180, 0, 1870, false)
            .unwrap();
        assert!(matches!(d2.intent, CombatIntent::SkillOn { slot: 1 }));
        assert!(
            d2.steps.is_empty(),
            "steps must be suppressed within aligned cooldown floor even after idempotent set_mode"
        );
        assert!(
            d2.ghost.as_ref().unwrap().radial_target.is_some(),
            "ghost preview must stay smooth during cooldown"
        );

        // 3) t=1920ms（距 t=1000ms 已满 920ms >= 910ms）：Retreat 发射 3 段轮盘手势（Tap 50ms -> Pause 110ms -> Tap 50ms）
        let d3 = session
            .on_frame_slice(&frame, 320, 180, 0, 1920, false)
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
            v_obs: None,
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
            v_obs: None,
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
                v_obs: None,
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
                    v_obs: None,
                }),
                Ok(RawCombatOutput {
                    intent: CombatIntent::SkillOn { slot: 0 },
                    confidence: 0.95,
                    target_tile: None,
                    latency_ms: 1.0,
                    note: None,
                    v_obs: None,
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
                    v_obs: None,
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
            v_obs: None,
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

    #[test]
    fn dry_run_downgrades_untracked_skill_and_retreat_to_wait_while_active_stays_strict_failsafe() {
        let frame = vec![0u8; 320 * 180 * 4];
        let untracked_intents = [
            CombatIntent::SkillOn { slot: 1 },
            CombatIntent::SkillOff { slot: 1 },
            CombatIntent::Retreat { slot: 1 },
        ];

        // 1) DryRunPreview：未追踪槽位的技能/撤退安全降级为 Wait（不触发致命 FailSafe）
        let mut dry_cfg = default_combat_config();
        dry_cfg.mode = CombatMode::DryRunPreview;
        for intent in &untracked_intents {
            let backend = FixedBackend::new(vec![RawCombatOutput {
                intent: intent.clone(),
                confidence: 0.92,
                target_tile: None,
                latency_ms: 1.5,
                note: None,
                v_obs: None,
            }]);
            let sess = CombatSession::with_backend(Box::new(backend), dry_cfg.clone()).unwrap();
            let dec = sess
                .on_frame_slice(&frame, 320, 180, 0, 1000, false)
                .unwrap();
            assert_eq!(
                dec.intent,
                CombatIntent::Wait,
                "DryRunPreview should downgrade untracked {intent:?} to Wait"
            );
            assert!(dec.steps.is_empty());
            assert!(!dec.cancel_pending);
            assert!(dec.ghost.as_ref().unwrap().dry_run);
        }

        // 2) ActiveControl：必须保持 100% 严格 FailSafe + cancel_pending = true
        let mut act_cfg = default_combat_config();
        act_cfg.mode = CombatMode::ActiveControl;
        for intent in &untracked_intents {
            let backend = FixedBackend::new(vec![RawCombatOutput {
                intent: intent.clone(),
                confidence: 0.92,
                target_tile: None,
                latency_ms: 1.5,
                note: None,
                v_obs: None,
            }]);
            let sess = CombatSession::with_backend(Box::new(backend), act_cfg.clone()).unwrap();
            let dec = sess
                .on_frame_slice(&frame, 320, 180, 0, 1000, false)
                .unwrap();
            assert!(
                matches!(dec.intent, CombatIntent::FailSafe { .. }),
                "ActiveControl MUST fail-safe on untracked {intent:?}"
            );
            assert!(dec.steps.is_empty());
            assert!(dec.cancel_pending);
        }
    }

    #[test]
    fn load_stage_preset_assets_feeds_v7_batch_and_projects_bottom_up_without_flip() {
        struct InspectV7Backend {
            saw_batch: Arc<AtomicUsize>,
            deploy_row: u8,
        }

        impl CombatBackend for InspectV7Backend {
            fn name(&self) -> &str {
                "inspect-v7-mock"
            }
            fn model_ready(&self) -> bool {
                true
            }
            fn infer(&mut self, obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
                let batch = obs
                    .v7_batch
                    .expect("loaded stage preset must feed Some(&V7TensorBatch)");
                batch.validate_for_stage(obs.grid.rows, obs.grid.cols)?;
                self.saw_batch.fetch_add(1, Ordering::SeqCst);
                Ok(RawCombatOutput {
                    intent: CombatIntent::Deploy {
                        slot: 0,
                        row: self.deploy_row,
                        col: 5,
                        dir: CombatDirection::Right,
                    },
                    confidence: 0.95,
                    target_tile: Some((self.deploy_row, 5)),
                    latency_ms: 2.0,
                    note: None,
                    v_obs: None,
                })
            }
            fn reset_memory(&mut self) {}
        }

        // 验证 4 张 MIT 关卡预设资产全部合法加载
        let stages_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/combat/stages");
        for (code, exp_rows, exp_cols) in [
            ("1-7", 7u8, 11u8),
            ("0-1", 6, 9),
            ("CE-6", 6, 8),
            ("LS-6", 8, 9),
        ] {
            let json = std::fs::read_to_string(stages_dir.join(format!("{code}.json")))
                .unwrap_or_else(|e| panic!("failed to read {code}.json: {e}"));
            let preset = crate::combat::stage::StagePreset::from_json(&json).unwrap();
            assert_eq!(preset.rows, exp_rows);
            assert_eq!(preset.cols, exp_cols);
        }

        let json_1_7 = std::fs::read_to_string(stages_dir.join("1-7.json")).unwrap();
        let saw_bot = Arc::new(AtomicUsize::new(0));
        let sess_bot = CombatSession::with_backend(
            Box::new(InspectV7Backend {
                saw_batch: saw_bot.clone(),
                deploy_row: 1, // V7 bottom_up 靠近底行
            }),
            default_combat_config(),
        )
        .unwrap();
        let label = sess_bot.load_stage_preset(json_1_7.clone()).unwrap();
        assert_eq!(label, "1-7 (7x11)");

        let saw_top = Arc::new(AtomicUsize::new(0));
        let sess_top = CombatSession::with_backend(
            Box::new(InspectV7Backend {
                saw_batch: saw_top.clone(),
                deploy_row: 5, // V7 bottom_up 靠近顶行
            }),
            default_combat_config(),
        )
        .unwrap();
        sess_top.load_stage_preset(json_1_7).unwrap();

        let frame = vec![64u8; 640 * 360 * 4];
        let d_bot = sess_bot
            .on_frame_slice(&frame, 640, 360, 0, 1000, false)
            .unwrap();
        let d_top = sess_top
            .on_frame_slice(&frame, 640, 360, 0, 1000, false)
            .unwrap();

        assert_eq!(saw_bot.load(Ordering::SeqCst), 1);
        assert_eq!(saw_top.load(Ordering::SeqCst), 1);

        // 严格防上下翻转验证：V7 r=1（底侧）投影在屏幕上必须位于 r=5（顶侧）下方（y0 更大）
        let bot_box = d_bot.ghost.unwrap().tile_box.unwrap();
        let top_box = d_top.ghost.unwrap().tile_box.unwrap();
        assert!(
            bot_box.y0 > top_box.y1,
            "V7 row=1 (y={:.3}..{:.3}) must render strictly below row=5 (y={:.3}..{:.3})",
            bot_box.y0,
            bot_box.y1,
            top_box.y0,
            top_box.y1
        );

        // reset_trial 清理状态不崩溃且后续帧仍能产出有效批
        sess_bot.reset_trial();
        let _ = sess_bot
            .on_frame_slice(&frame, 640, 360, 0, 2000, false)
            .unwrap();
        assert_eq!(saw_bot.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn closed_loop_deploy_confirms_deducts_dp_rolls_back_misses_and_evicts_dead_units() {
        let stages_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/combat/stages");
        let json_1_7 = std::fs::read_to_string(stages_dir.join("1-7.json")).unwrap();

        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::ActiveControl;
        cfg.multi_trial_memory = true;
        cfg.cooldown_ms = 500;

        // 1) 部署发射 -> 未出现友方血条 -> 超时回滚（miss=1，ok=0）
        let wait_out = RawCombatOutput {
            intent: CombatIntent::Wait,
            confidence: 0.9,
            target_tile: None,
            latency_ms: 1.0,
            note: None,
            v_obs: None,
        };
        let dep_out = RawCombatOutput {
            intent: CombatIntent::Deploy {
                slot: 0,
                row: 3,
                col: 5,
                dir: CombatDirection::Left,
            },
            confidence: 0.95,
            target_tile: Some((3, 5)),
            latency_ms: 1.0,
            note: None,
            v_obs: None,
        };
        let backend = FixedBackend::new(vec![
            wait_out.clone(),
            wait_out.clone(),
            dep_out.clone(),
            // t=1750/2000/2250 位于 560+300=860ms（至 2360ms）手势+相机回正窗口内被延后，仅 t=2500/2750/3000 调用 3 次 infer
            wait_out.clone(),
            wait_out.clone(),
            wait_out.clone(),
            dep_out,
            wait_out.clone(),
            wait_out.clone(),
            wait_out.clone(),
            wait_out.clone(),
            wait_out.clone(),
            wait_out.clone(),
            wait_out.clone(),
            wait_out.clone(),
            wait_out.clone(),
            wait_out.clone(),
            wait_out.clone(),
            wait_out,
        ]);
        let sess = CombatSession::with_backend(Box::new(backend), cfg).unwrap();
        sess.load_stage_preset(json_1_7).unwrap();

        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let blank = vec![48u8; stride * (h as usize)];

        // 前 2 帧预热空地基线
        let _ = sess.on_frame_slice(&blank, w, h, 0, 1000, false).unwrap();
        let _ = sess.on_frame_slice(&blank, w, h, 0, 1250, false).unwrap();

        // t=1500: 发射第一次 Deploy(slot=0, (3,5), Left)
        sess.set_ocr_dp(25.0);
        let d_miss = sess.on_frame_slice(&blank, w, h, 0, 1500, false).unwrap();
        assert_eq!(d_miss.steps.len(), 3);

        // 连续 6 帧仍为空地（手势失败未落地）-> 必须回滚 miss=1, ok=0, dep=0
        for i in 1..=6u64 {
            let _ = sess
                .on_frame_slice(&blank, w, h, 0, 1500 + i * 250, false)
                .unwrap();
        }
        let diag1 = sess.diagnostics_summary();
        assert!(diag1.contains("em=1 ok=0 miss=1"), "expected miss rollback: {diag1}");

        // t=3500: 第二次部署，并在 (3,5) 绘制青蓝友方血条 -> 2-of-3 确认落地 + 扣费！
        let proj = {
            let slot = sess.backend_slot.lock().unwrap();
            slot.estimator.tile_projection().unwrap()
        };
        let mut occupied = blank.clone();
        let rect = proj.tile_box(3, 5).unwrap();
        let x0 = (rect.x0 * w as f32).floor() as usize;
        let y0 = (rect.y0 * h as f32).floor() as usize;
        let x1 = ((rect.x1 * w as f32).ceil() as usize).min(w as usize);
        let y1 = ((rect.y1 * h as f32).ceil() as usize).min(h as usize);
        for y in y0..y1 {
            let row = y * stride;
            for x in x0..x1 {
                let off = row + x * 4;
                occupied[off..off + 4].copy_from_slice(&[30, 210, 240, 255]);
            }
        }

        sess.set_ocr_dp(25.0);
        let d_ok = sess.on_frame_slice(&blank, w, h, 0, 3500, false).unwrap();
        assert_eq!(d_ok.steps.len(), 3);
        let _ = sess.on_frame_slice(&occupied, w, h, 0, 3950, false).unwrap();
        let _ = sess.on_frame_slice(&occupied, w, h, 0, 4200, false).unwrap();
        let diag2 = sess.diagnostics_summary();
        assert!(
            diag2.contains("dep=1 em=2 ok=1 miss=1"),
            "expected 2-of-3 deploy confirm: {diag2}"
        );

        // 超过宽限期 2500ms 后连续 6 帧空地 -> 阵亡摘除 + 写入 EV_OP_DIED -> reset_trial 保留为 prev=1！
        for i in 0..7u64 {
            let _ = sess
                .on_frame_slice(&blank, w, h, 0, 7000 + i * 250, false)
                .unwrap();
        }
        let diag3 = sess.diagnostics_summary();
        assert!(
            diag3.contains("dep=0") && diag3.contains("died=1") && diag3.contains("ev=1(prev=0)"),
            "expected death eviction & EV_OP_DIED: {diag3}"
        );

        sess.reset_trial();
        let diag4 = sess.diagnostics_summary();
        assert!(
            diag4.contains("ev=1(prev=1)"),
            "reset_trial with multi_trial_memory=true must keep Try-1 events: {diag4}"
        );
    }

    /// 端到端真实 ORT V7 冒烟测试（通过环境变量传入本机 ORT/模型/帧路径，仓库内零硬编码个人路径）。
    ///
    /// 运行方式：
    /// `MOWER_TEST_ORT_LIB=... MOWER_TEST_V7_MODEL=... MOWER_TEST_STAGE=1-7 \
    ///  MOWER_TEST_FRAME_RGBA=... MOWER_TEST_FRAME_W=2400 MOWER_TEST_FRAME_H=1080 \
    ///  nix develop -c cargo test --manifest-path core/Cargo.toml ort_v7_live_smoke -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn ort_v7_live_smoke() {
        let ort_lib = std::env::var("MOWER_TEST_ORT_LIB").expect("set MOWER_TEST_ORT_LIB");
        let model = std::env::var("MOWER_TEST_V7_MODEL").expect("set MOWER_TEST_V7_MODEL");
        let stage = std::env::var("MOWER_TEST_STAGE").unwrap_or_else(|_| "1-7".to_string());
        let w: u32 = std::env::var("MOWER_TEST_FRAME_W")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2400);
        let h: u32 = std::env::var("MOWER_TEST_FRAME_H")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1080);
        let rgba = if let Ok(path) = std::env::var("MOWER_TEST_FRAME_RGBA") {
            std::fs::read(&path).expect("read raw rgba frame")
        } else {
            vec![120u8; (w as usize) * (h as usize) * 4]
        };

        let stages_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/combat/stages");
        let preset_json =
            std::fs::read_to_string(stages_dir.join(format!("{stage}.json"))).unwrap();

        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::DryRunPreview;
        cfg.min_confidence = 0.0;

        let sess = CombatSession::new_ort(ort_lib, model, cfg).unwrap();
        let summary = sess.load_stage_preset(preset_json).unwrap();
        println!("Loaded stage preset: {summary}");

        for step in 0..4u64 {
            let dec = sess
                .on_frame_slice(&rgba, w, h, 0, 1000 + step * 250, false)
                .unwrap();
            println!(
                "step={step} intent={:?} conf={:.3} latency={:.1}ms ghost={:?}",
                dec.intent,
                dec.telemetry.confidence,
                dec.telemetry.latency_ms,
                dec.ghost.as_ref().map(|g| &g.badge_text)
            );
            assert!(
                !matches!(dec.intent, CombatIntent::FailSafe { .. }),
                "real ORT V7 smoke must not FailSafe: {:?}",
                dec.intent
            );
            assert!(dec.steps.is_empty(), "DryRunPreview must emit 0 steps");
            assert!(dec.telemetry.model_ready);
        }
    }

    #[test]
    fn v11_policy_gate_enforces_1hz_jitter_anti_burst_4fps_tracking_1frame_danger_and_resync_reset() {
        use crate::combat::backend::{CombatModelVersion, V11_POLICY_STEP_MS};

        struct MockV11Backend {
            infer_calls: Arc<AtomicUsize>,
            outputs: Vec<RawCombatOutput>,
        }

        impl CombatBackend for MockV11Backend {
            fn name(&self) -> &str {
                "mock-v11"
            }
            fn model_ready(&self) -> bool {
                true
            }
            fn model_version(&self) -> CombatModelVersion {
                CombatModelVersion::V11
            }
            fn policy_step_interval_ms(&self) -> u64 {
                V11_POLICY_STEP_MS
            }
            fn infer(&mut self, obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
                let idx = self.infer_calls.fetch_add(1, Ordering::SeqCst);
                if let Some(b) = obs.v11_batch {
                    b.validate_for_stage(obs.grid.rows, obs.grid.cols)?;
                }
                Ok(self.outputs[idx % self.outputs.len()].clone())
            }
            fn reset_memory(&mut self) {}
        }

        let stages_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/combat/stages");
        let json_1_7 = std::fs::read_to_string(stages_dir.join("1-7.json")).unwrap();

        let calls = Arc::new(AtomicUsize::new(0));
        let dep_out = RawCombatOutput {
            intent: CombatIntent::Deploy {
                slot: 0,
                row: 3,
                col: 5,
                dir: CombatDirection::Right,
            },
            confidence: 0.91,
            target_tile: Some((3, 5)),
            latency_ms: 14.0,
            note: None,
            v_obs: Some((0.83, 0.12)),
        };
        let wait_out = RawCombatOutput {
            intent: CombatIntent::Wait,
            confidence: 0.77,
            target_tile: None,
            latency_ms: 11.0,
            note: None,
            v_obs: Some((0.80, 0.11)),
        };

        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::ActiveControl;
        cfg.cooldown_ms = 500;

        let sess = CombatSession::with_backend(
            Box::new(MockV11Backend {
                infer_calls: calls.clone(),
                outputs: vec![dep_out, wait_out.clone(), wait_out],
            }),
            cfg,
        )
        .unwrap();
        sess.load_stage_preset(json_1_7).unwrap();

        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let blank = vec![48u8; stride * (h as usize)];

        // t=1000ms: 第 1 步策略触发（Deploy slot 0 @ (3,5)），next_policy_step_ms = 2000
        let d0 = sess.on_frame_slice(&blank, w, h, 0, 1000, false).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(d0.steps.len(), 3);
        let lat0 = d0.telemetry.latency_ms;
        let ghost0 = d0.ghost.clone().expect("policy step must produce ghost");
        assert!(sess.diagnostics_summary().contains("psteps=1 vobs=0.83±0.12"));

        // 构造含青蓝友方血条的帧，用于验证 1 Hz 中间帧仍执行 4 FPS 2-of-3 部署闭环确认！
        let proj = {
            let slot = sess.backend_slot.lock().unwrap();
            slot.estimator.tile_projection().unwrap()
        };
        let mut occupied = blank.clone();
        let rect = proj.tile_box(3, 5).unwrap();
        let x0 = (rect.x0 * w as f32).floor() as usize;
        let y0 = (rect.y0 * h as f32).floor() as usize;
        let x1 = ((rect.x1 * w as f32).ceil() as usize).min(w as usize);
        let y1 = ((rect.y1 * h as f32).ceil() as usize).min(h as usize);
        for y in y0..y1 {
            let row = y * stride;
            for x in x0..x1 {
                let off = row + x * 4;
                occupied[off..off + 4].copy_from_slice(&[30, 210, 240, 255]);
            }
        }

        // t=1250ms, 1500ms: 部署尚在途，中间帧跳过推理并保留 ghost/latency/confidence
        // t=1750ms: 命中第 2 帧视觉确认 -> 确认落地并立即清空过期 last_policy_ghost！
        for ts in [1250u64, 1500, 1750] {
            let di = sess.on_frame_slice(&occupied, w, h, 0, ts, false).unwrap();
            assert_eq!(calls.load(Ordering::SeqCst), 1, "inter-step at {ts} must skip infer");
            assert_eq!(di.intent, CombatIntent::Wait);
            assert!(di.steps.is_empty());
            if ts < 1750 {
                assert_eq!(
                    di.ghost.as_ref(),
                    Some(&ghost0),
                    "inter-step at {ts} must preserve ghost while pending"
                );
            } else {
                assert_eq!(
                    di.ghost, None,
                    "inter-step at {ts} must clear stale ghost immediately once deploy confirms"
                );
            }
            assert_eq!(
                di.telemetry.latency_ms, lat0,
                "inter-step must not clobber latency_ms"
            );
            assert_eq!(
                di.telemetry.confidence, 0.91,
                "inter-step must not clobber confidence"
            );
        }
        // 在 1500ms(+500ms) 与 1750ms(+750ms) 两帧中间帧内，2-of-3 部署闭环必须已确认！
        assert!(
            sess.diagnostics_summary().contains("dep=1 em=1 ok=1"),
            "4fps visual confirm must work on V11 inter-step frames: {}",
            sess.diagnostics_summary()
        );

        // t=1850ms 外部高危信号：即使在 1 Hz 中间帧也必须 1 帧零延迟熔断！
        let d_danger = sess.on_frame_slice(&occupied, w, h, 0, 1850, true).unwrap();
        assert!(matches!(d_danger.intent, CombatIntent::FailSafe { .. }));
        assert!(d_danger.cancel_pending);
        assert!(d_danger.steps.is_empty());
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // t=1970ms（提前 30ms <= 40ms 抖动容差）：触发第 2 步策略，漂移补偿下 next 锁定在 3000ms
        let _ = sess.on_frame_slice(&occupied, w, h, 0, 1970, false).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        // t=2950ms（距 3000ms 差 50ms > 40ms）：仍跳过
        let _ = sess.on_frame_slice(&occupied, w, h, 0, 2950, false).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // 5 秒卡顿（跳到 t=8000ms）：仅触发 1 次策略，且下一帧 t=8250ms 必须跳过（防 burst 补发风暴）
        let _ = sess.on_frame_slice(&occupied, w, h, 0, 8000, false).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        let _ = sess.on_frame_slice(&occupied, w, h, 0, 8250, false).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 3, "5s stall must NOT burst catch-up");

        // resync() 必须清空 next_policy_step_ms / last_policy_ghost / last_v_obs，使下一帧立即触发策略步
        sess.resync(true);
        assert!(!sess.diagnostics_summary().contains("vobs="));
        let _ = sess.on_frame_slice(&occupied, w, h, 0, 8300, false).unwrap();
        assert_eq!(
            calls.load(Ordering::SeqCst),
            4,
            "first frame after resync must run immediately"
        );

        // waiting_v11_obs 徽章与遥测文案校验
        let waiting_backend = FixedBackend::new(vec![RawCombatOutput {
            intent: CombatIntent::Wait,
            confidence: 0.0,
            target_tile: None,
            latency_ms: 0.0,
            note: Some("waiting_v11_obs".to_string()),
            v_obs: None,
        }]);
        let waiting_sess =
            CombatSession::with_backend(Box::new(waiting_backend), default_combat_config()).unwrap();
        let d_wait = waiting_sess
            .on_frame_slice(&blank, w, h, 0, 1000, false)
            .unwrap();
        assert_eq!(d_wait.ghost.as_ref().unwrap().badge_text, "V11就绪·待视觉编码");
        assert_eq!(d_wait.telemetry.last_intent_label, "V11就绪·待视觉编码");
    }

    #[test]
    fn v11_recovers_from_backward_timestamp_and_avoids_spurious_failsafe_on_coincident_death() {
        use crate::combat::backend::{CombatModelVersion, V11_POLICY_STEP_MS};

        struct ScriptedV11Backend {
            calls: Arc<AtomicUsize>,
            outputs: Vec<Result<RawCombatOutput, CombatError>>,
        }

        impl CombatBackend for ScriptedV11Backend {
            fn name(&self) -> &str {
                "scripted-v11"
            }
            fn model_ready(&self) -> bool {
                true
            }
            fn model_version(&self) -> CombatModelVersion {
                CombatModelVersion::V11
            }
            fn policy_step_interval_ms(&self) -> u64 {
                V11_POLICY_STEP_MS
            }
            fn infer(&mut self, _obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
                let idx = self.calls.fetch_add(1, Ordering::SeqCst);
                self.outputs[idx.min(self.outputs.len() - 1)].clone()
            }
            fn reset_memory(&mut self) {}
        }

        let stages_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/combat/stages");
        let json_1_7 = std::fs::read_to_string(stages_dir.join("1-7.json")).unwrap();

        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let blank = vec![48u8; stride * (h as usize)];

        // 1) 验证 waiting_v11_obs 与 InferenceFailed 不推进 next_policy_step_ms / policy_step_count，
        //    以及时间戳回退（5000ms -> 200ms）后立即恢复 1 Hz 调度而非永久死锁！
        let calls1 = Arc::new(AtomicUsize::new(0));
        let wait_obs = RawCombatOutput {
            intent: CombatIntent::Wait,
            confidence: 0.0,
            target_tile: None,
            latency_ms: 0.0,
            note: Some("waiting_v11_obs".to_string()),
            v_obs: None,
        };
        let normal_wait = RawCombatOutput {
            intent: CombatIntent::Wait,
            confidence: 0.85,
            target_tile: None,
            latency_ms: 5.0,
            note: None,
            v_obs: None,
        };
        let sess1 = CombatSession::with_backend(
            Box::new(ScriptedV11Backend {
                calls: calls1.clone(),
                outputs: vec![
                    Ok(wait_obs),
                    Err(CombatError::InferenceFailed("transient NaN".into())),
                    Ok(normal_wait.clone()),
                    Ok(normal_wait),
                ],
            }),
            default_combat_config(),
        )
        .unwrap();
        // t=5000ms: waiting_v11_obs -> psteps 保持 0 且不锁死下一帧
        let _ = sess1.on_frame_slice(&blank, w, h, 0, 5000, false).unwrap();
        assert_eq!(calls1.load(Ordering::SeqCst), 1);
        assert!(sess1.diagnostics_summary().contains("psteps=0"));
        // t=5250ms: 立即再次尝试推理，遇 InferenceFailed -> FailSafe 且 psteps 仍为 0
        let d_err = sess1.on_frame_slice(&blank, w, h, 0, 5250, false).unwrap();
        assert!(matches!(d_err.intent, CombatIntent::FailSafe { .. }));
        assert_eq!(calls1.load(Ordering::SeqCst), 2);
        assert!(sess1.diagnostics_summary().contains("psteps=0"));
        // t=5500ms: 正常推理成功 -> psteps=1，next_policy_step_ms=6500
        let _ = sess1.on_frame_slice(&blank, w, h, 0, 5500, false).unwrap();
        assert_eq!(calls1.load(Ordering::SeqCst), 3);
        assert!(sess1.diagnostics_summary().contains("psteps=1"));
        // 时钟倒退回 t=200ms：必须立即重锚并触发推理，绝不卡死到 t=6500ms！
        let _ = sess1.on_frame_slice(&blank, w, h, 0, 200, false).unwrap();
        assert_eq!(
            calls1.load(Ordering::SeqCst),
            4,
            "backward timestamp must re-anchor policy gate instead of deadlocking"
        );
        assert!(sess1.diagnostics_summary().contains("psteps=2"));

        // 2) 验证阵亡摘除与 1 Hz 帧选中该槽位 SkillOn 同帧并发时，安全降级为 Wait + ghost=None（绝不误报 FailSafe）
        let calls2 = Arc::new(AtomicUsize::new(0));
        let mut cfg2 = default_combat_config();
        cfg2.mode = CombatMode::ActiveControl;
        cfg2.cooldown_ms = 500;
        let dep_out = RawCombatOutput {
            intent: CombatIntent::Deploy {
                slot: 0,
                row: 3,
                col: 5,
                dir: CombatDirection::Right,
            },
            confidence: 0.95,
            target_tile: Some((3, 5)),
            latency_ms: 5.0,
            note: None,
            v_obs: None,
        };
        let skill_out = RawCombatOutput {
            intent: CombatIntent::SkillOn { slot: 0 },
            confidence: 0.95,
            target_tile: None,
            latency_ms: 5.0,
            note: None,
            v_obs: None,
        };
        let wait_ok = RawCombatOutput {
            intent: CombatIntent::Wait,
            confidence: 0.9,
            target_tile: None,
            latency_ms: 5.0,
            note: None,
            v_obs: None,
        };
        let sess2 = CombatSession::with_backend(
            Box::new(ScriptedV11Backend {
                calls: calls2.clone(),
                outputs: vec![
                    Ok(wait_ok.clone()), // t=1000 预热
                    Ok(dep_out),         // t=2000 部署 slot 0
                    Ok(wait_ok.clone()), // t=3000
                    Ok(wait_ok.clone()), // t=4000
                    Ok(wait_ok.clone()), // t=5000
                    Ok(wait_ok.clone()), // t=6000
                    Ok(skill_out),       // t=7000 恰好在阵亡第 6 帧空地摘除同帧选中 SkillOn(0)
                ],
            }),
            cfg2,
        )
        .unwrap();
        sess2.load_stage_preset(json_1_7).unwrap();

        // t=1000, 1250 预热 2 帧空地基线
        let _ = sess2.on_frame_slice(&blank, w, h, 0, 1000, false).unwrap();
        let _ = sess2.on_frame_slice(&blank, w, h, 0, 1250, false).unwrap();

        let proj = {
            let slot = sess2.backend_slot.lock().unwrap();
            slot.estimator.tile_projection().unwrap()
        };
        let mut occupied = blank.clone();
        let rect = proj.tile_box(3, 5).unwrap();
        let x0 = (rect.x0 * w as f32).floor() as usize;
        let y0 = (rect.y0 * h as f32).floor() as usize;
        let x1 = ((rect.x1 * w as f32).ceil() as usize).min(w as usize);
        let y1 = ((rect.y1 * h as f32).ceil() as usize).min(h as usize);
        for y in y0..y1 {
            let row = y * stride;
            for x in x0..x1 {
                let off = row + x * 4;
                occupied[off..off + 4].copy_from_slice(&[30, 210, 240, 255]);
            }
        }

        // t=2000 部署 slot 0，并在 t=2500 / 2750 确认落地（deploy_ms = 2750）
        let d_dep = sess2.on_frame_slice(&blank, w, h, 0, 2000, false).unwrap();
        assert_eq!(d_dep.steps.len(), 3);
        let _ = sess2.on_frame_slice(&occupied, w, h, 0, 2500, false).unwrap();
        let _ = sess2.on_frame_slice(&occupied, w, h, 0, 2750, false).unwrap();
        assert!(sess2.diagnostics_summary().contains("dep=1"));

        // 推进到超过 2500ms 宽限期：t=3000, 4000, 5000 仍在场；
        // 从 t=5750 开始连续 5 帧空地（5750, 6000, 6250, 6500, 6750）-> absent_frames == 5
        let _ = sess2.on_frame_slice(&occupied, w, h, 0, 3000, false).unwrap();
        let _ = sess2.on_frame_slice(&occupied, w, h, 0, 4000, false).unwrap();
        let _ = sess2.on_frame_slice(&occupied, w, h, 0, 5000, false).unwrap();
        for ts in [5750u64, 6000, 6250, 6500, 6750] {
            let _ = sess2.on_frame_slice(&blank, w, h, 0, ts, false).unwrap();
        }
        assert!(sess2.diagnostics_summary().contains("dep=1"));

        // t=7000: 第 6 帧空地摘除 slot 0，同帧 1 Hz 策略恰好返回 SkillOn(0) -> 必须降级为 Wait + ghost=None 而非 FailSafe！
        let d_coinc = sess2.on_frame_slice(&blank, w, h, 0, 7000, false).unwrap();
        assert_eq!(
            d_coinc.intent,
            CombatIntent::Wait,
            "coincident death eviction + SkillOn must safely downgrade to Wait, got {:?}",
            d_coinc.intent
        );
        assert!(d_coinc.steps.is_empty());
        assert!(!d_coinc.cancel_pending);
        assert_eq!(d_coinc.ghost, None);
        assert!(sess2.diagnostics_summary().contains("dep=0") && sess2.diagnostics_summary().contains("died=1"));
    }

    /// 端到端真实 ORT V11-85M 冒烟测试（通过环境变量传入本机 ORT/V11 模型/帧路径，仓库内零硬编码路径）。
    ///
    /// 运行方式：
    /// `MOWER_TEST_ORT_LIB=... MOWER_TEST_V11_MODEL=... MOWER_TEST_STAGE=1-7 \
    ///  MOWER_TEST_FRAME_RGBA=... MOWER_TEST_FRAME_W=2400 MOWER_TEST_FRAME_H=1080 \
    ///  nix develop -c cargo test --manifest-path core/Cargo.toml ort_v11_live_smoke -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn ort_v11_live_smoke() {
        let ort_lib = std::env::var("MOWER_TEST_ORT_LIB").expect("set MOWER_TEST_ORT_LIB");
        let model = std::env::var("MOWER_TEST_V11_MODEL").expect("set MOWER_TEST_V11_MODEL");
        let stage = std::env::var("MOWER_TEST_STAGE").unwrap_or_else(|_| "1-7".to_string());
        let w: u32 = std::env::var("MOWER_TEST_FRAME_W")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2400);
        let h: u32 = std::env::var("MOWER_TEST_FRAME_H")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1080);
        let rgba = if let Ok(path) = std::env::var("MOWER_TEST_FRAME_RGBA") {
            std::fs::read(&path).expect("read raw rgba frame")
        } else {
            vec![120u8; (w as usize) * (h as usize) * 4]
        };

        let stages_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/combat/stages");
        let preset_json =
            std::fs::read_to_string(stages_dir.join(format!("{stage}.json"))).unwrap();

        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::DryRunPreview;
        cfg.min_confidence = 0.0;

        let sess = CombatSession::new_ort(ort_lib, model, cfg).unwrap();
        let summary = sess.load_stage_preset(preset_json).unwrap();
        println!("Loaded V11 stage preset: {summary}");

        // 连续喂入 8 帧 @ 4 fps (250ms 间隔) -> 1 Hz GRU 门控应精确触发 2 次策略推理步
        for step in 0..8u64 {
            let ts = 1000 + step * 250;
            let dec = sess.on_frame_slice(&rgba, w, h, 0, ts, false).unwrap();
            println!(
                "frame={step} ts={ts} intent={:?} conf={:.3} latency={:.1}ms diag={}",
                dec.intent,
                dec.telemetry.confidence,
                dec.telemetry.latency_ms,
                sess.diagnostics_summary()
            );
            assert!(
                !matches!(dec.intent, CombatIntent::FailSafe { .. }),
                "real ORT V11 smoke must not FailSafe: {:?}",
                dec.intent
            );
            assert!(dec.steps.is_empty(), "DryRunPreview must emit 0 steps");
            assert!(dec.telemetry.model_ready);
        }
        assert!(
            sess.diagnostics_summary().contains("psteps=2"),
            "8 frames at 4 fps must execute exactly 2 1-Hz V11 policy steps: {}",
            sess.diagnostics_summary()
        );
    }

    #[test]
    fn planner_supports_physical_dock_slot_10_for_11_card_squad() {
        let mut planner = IntentToGesturePlanner::new();
        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::ActiveControl;
        let layout = ScreenLayout::new(2400, 1080).unwrap();

        // 模拟 11 人编队：逻辑槽位 7（最低费）经费用排序映射至物理卡槽 10（>= 8）
        let mut phys_map = [None; V7_SQUAD_SLOTS];
        phys_map[7] = Some(10);
        let raw = RawCombatOutput {
            intent: CombatIntent::Deploy {
                slot: 7,
                row: 3,
                col: 5,
                dir: CombatDirection::Right,
            },
            confidence: 0.92,
            target_tile: Some((3, 5)),
            latency_ms: 4.0,
            note: None,
            v_obs: None,
        };
        let mut fb = EstimatorFeedback::default();
        let planned = planner.plan_with_context(
            &raw,
            &cfg,
            &layout,
            None,
            Some(&phys_map[..]),
            None,
            true,
            1000,
            true,
            false,
            &mut fb,
        );
        assert!(
            matches!(planned.intent, CombatIntent::Deploy { slot: 7, .. }),
            "phys slot 10 must produce valid Deploy instead of FailSafe: {:?}",
            planned.intent
        );
        assert_eq!(planned.steps.len(), 3);
        let expected_center = dock_slot_center_phys(&layout, &cfg.dock, 10).unwrap();
        let expected_box = dock_slot_box_phys(&layout, &cfg.dock, 10).unwrap();
        match planned.steps[0] {
            GestureStep::Drag { x1, y1, .. } => {
                assert!((x1 - expected_center.0).abs() < 1e-6);
                assert!((y1 - expected_center.1).abs() < 1e-6);
            }
            other => panic!("expected Drag step 0, got {other:?}"),
        }
        let ghost = planned.ghost.expect("ghost must be present");
        assert_eq!(ghost.dock_box, Some(expected_box));
        assert!(ghost.badge_text.contains("#7->P10"));
    }

    #[test]
    fn deploy_miss_backoff_escalates_and_clears_on_confirm_rollback_and_reset() {
        let mut planner = IntentToGesturePlanner::new();
        let empty = [false; V7_SQUAD_SLOTS];

        let trigger_miss = |planner: &mut IntentToGesturePlanner, slot: u8, emit_ms: u64| -> u64 {
            planner.pending_deploy = Some(PendingDeploy {
                slot,
                row: 3,
                col: 5,
                dir: CombatDirection::Right,
                emit_ms,
                deploy_lift_ms: emit_ms,
                confirm_hits: 0,
                probe_frames: 0,
            });
            let mut fb = EstimatorFeedback::default();
            let miss_ts = emit_ms + DEPLOY_CONFIRM_TIMEOUT_MS;
            planner.reconcile_visual_feedback(miss_ts, Some(false), &empty, &mut fb);
            assert!(fb.pending_deploy_missed);
            miss_ts
        };

        // 1~5 次连续失误：2.5s -> 5.0s -> 7.5s -> 10.0s -> 10.0s 封顶
        let mut ts = 1000u64;
        for (idx, expected_backoff) in [2500u64, 5000, 7500, 10000, 10000].iter().enumerate() {
            let miss_ts = trigger_miss(&mut planner, 2, ts);
            assert_eq!(planner.slot_consec_misses[2], (idx + 1) as u8);
            assert_eq!(planner.slot_miss_until_ms[2], miss_ts + expected_backoff);
            assert!(planner.deploy_cooldown_mask(miss_ts + expected_backoff - 1)[2]);
            assert!(!planner.deploy_cooldown_mask(miss_ts + expected_backoff)[2]);
            assert!(!planner.deploy_cooldown_mask(miss_ts)[0]);
            ts = miss_ts + expected_backoff + 500;
        }

        // 确认部署后立即清零连续失误计数与退避时间戳
        planner.pending_deploy = Some(PendingDeploy {
            slot: 2,
            row: 3,
            col: 5,
            dir: CombatDirection::Right,
            emit_ms: ts,
            deploy_lift_ms: ts + 400,
            confirm_hits: 0,
            probe_frames: 0,
        });
        let mut fb = EstimatorFeedback::default();
        planner.reconcile_visual_feedback(ts + 450, Some(true), &empty, &mut fb);
        planner.reconcile_visual_feedback(ts + 700, Some(true), &empty, &mut fb);
        assert_eq!(fb.confirmed_deploy, Some((2, ts + 400)));
        assert_eq!(planner.slot_consec_misses[2], 0);
        assert_eq!(planner.slot_miss_until_ms[2], 0);
        assert!(!planner.deploy_cooldown_mask(ts + 700)[2]);

        // 时钟回退必须清零退避时间戳，防回跳后永久阻塞
        let miss_ts = trigger_miss(&mut planner, 3, 50_000);
        assert!(planner.deploy_cooldown_mask(miss_ts + 100)[3]);
        planner.on_clock_rollback(500);
        assert_eq!(planner.slot_consec_misses[3], 0);
        assert_eq!(planner.slot_miss_until_ms[3], 0);
        assert!(!planner.deploy_cooldown_mask(500)[3]);

        // reset() 同样清空退避状态
        let miss_ts2 = trigger_miss(&mut planner, 4, 10_000);
        assert!(planner.deploy_cooldown_mask(miss_ts2 + 100)[4]);
        planner.reset();
        assert_eq!(planner.slot_consec_misses[4], 0);
        assert_eq!(planner.slot_miss_until_ms[4], 0);

        // 验证 diagnostics_summary 末尾追加 dock= 且不破坏既有字段
        let sess = CombatSession::new_demo(default_combat_config()).unwrap();
        let diag = sess.diagnostics_summary();
        assert!(diag.contains(" dock=0 bind="), "unexpected diagnostics_summary: {diag}");
        assert!(diag.contains("hud=0 spd=1x"), "expected hud & spd in diagnostics_summary: {diag}");
    }

    #[test]
    fn sprint1_session_coordinates_2x_v11_interval_gesture_busy_deferral_real_names_and_hud_telemetry() {
        use crate::combat::backend::{CombatModelVersion, V11_POLICY_STEP_MS};
        use crate::combat::estimator::{
            battle_dp_badge_rect, battle_pause_button_rect, battle_speed_button_rect,
        };

        struct InspectV11SpeedBackend {
            calls: Arc<AtomicUsize>,
            outputs: Vec<RawCombatOutput>,
        }

        impl CombatBackend for InspectV11SpeedBackend {
            fn name(&self) -> &str {
                "v11-speed-mock"
            }
            fn model_ready(&self) -> bool {
                true
            }
            fn model_version(&self) -> CombatModelVersion {
                CombatModelVersion::V11
            }
            fn policy_step_interval_ms(&self) -> u64 {
                V11_POLICY_STEP_MS
            }
            fn infer(&mut self, _obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
                let idx = self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(self.outputs[idx % self.outputs.len()].clone())
            }
            fn reset_memory(&mut self) {}
        }

        let w = 1280u32;
        let h = 720u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();

        let make_hud_frame = |speed_x: u8| -> Vec<u8> {
            let mut buf = vec![40u8; stride * (h as usize)];
            let paint = |buf: &mut [u8], r: NormRect, fx0: f32, fy0: f32, fx1: f32, fy1: f32| {
                let bw = r.x1 - r.x0;
                let bh = r.y1 - r.y0;
                let x0 = ((r.x0 + bw * fx0) * w as f32).floor() as usize;
                let y0 = ((r.y0 + bh * fy0) * h as f32).floor() as usize;
                let x1 = (((r.x0 + bw * fx1) * w as f32).ceil() as usize).min(w as usize);
                let y1 = (((r.y0 + bh * fy1) * h as f32).ceil() as usize).min(h as usize);
                for y in y0..y1 {
                    for x in x0..x1 {
                        let off = y * stride + x * 4;
                        buf[off..off + 4].copy_from_slice(&[248, 248, 248, 255]);
                    }
                }
            };
            let pause_r = battle_pause_button_rect(&layout).unwrap();
            paint(&mut buf, pause_r, 0.28, 0.25, 0.42, 0.75);
            paint(&mut buf, pause_r, 0.58, 0.25, 0.72, 0.75);
            let dp_r = battle_dp_badge_rect(&layout).unwrap();
            paint(&mut buf, dp_r, 0.20, 0.25, 0.72, 0.70);
            let spd_r = battle_speed_button_rect(&layout).unwrap();
            if speed_x >= 2 {
                paint(&mut buf, spd_r, 0.12, 0.22, 0.42, 0.78);
                paint(&mut buf, spd_r, 0.52, 0.22, 0.88, 0.78);
            } else {
                paint(&mut buf, spd_r, 0.36, 0.28, 0.56, 0.72);
            }
            buf
        };

        // 1) 真实中文干员名徽章 + 2× V11 500ms 步长 + HUD 遥测验证（DryRunPreview 模式）
        let calls = Arc::new(AtomicUsize::new(0));
        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::DryRunPreview;
        let sess = CombatSession::with_backend(
            Box::new(InspectV11SpeedBackend {
                calls: calls.clone(),
                outputs: vec![
                    RawCombatOutput {
                        intent: CombatIntent::Deploy {
                            slot: 0,
                            row: 2,
                            col: 4,
                            dir: CombatDirection::Right,
                        },
                        confidence: 0.94,
                        target_tile: Some((2, 4)),
                        latency_ms: 8.0,
                        note: None,
                        v_obs: None,
                    },
                    RawCombatOutput {
                        intent: CombatIntent::SkillOn { slot: 1 },
                        confidence: 0.91,
                        target_tile: Some((3, 5)),
                        latency_ms: 8.0,
                        note: None,
                        v_obs: None,
                    },
                    RawCombatOutput {
                        intent: CombatIntent::Retreat { slot: 2 },
                        confidence: 0.89,
                        target_tile: Some((4, 6)),
                        latency_ms: 8.0,
                        note: None,
                        v_obs: None,
                    },
                ],
            }),
            cfg,
        )
        .unwrap();

        let mut presets = SquadSlotPreset::standard_8op_defaults()
            .into_iter()
            .take(3)
            .collect::<Vec<_>>();
        presets[0].name_zh = "苇草".into();
        presets[1].name_zh = "阿米娅".into();
        presets[2].name_zh = "斑点".into();
        let loaded = sess
            .set_squad_presets(serde_json::to_string(&presets).unwrap())
            .unwrap();
        assert_eq!(loaded, 3);

        let f2x = make_hud_frame(2);
        // t=1000ms: 第 1 步策略（Deploy 苇草），1× -> next=2000，HUD=true, spd=1
        let d0 = sess.on_frame_slice(&f2x, w, h, 0, 1000, false).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(d0.telemetry.battle_hud_present);
        assert_eq!(d0.telemetry.detected_speed_x, 1);
        assert_eq!(d0.ghost.as_ref().unwrap().badge_text, "部署 苇草 (2,4) →");

        // t=1250ms, t=1400ms: 第 2、3 帧 2× 命中 -> 第 3 帧切至 2× 并收紧 next_policy_step_ms 至 1500ms！
        let _ = sess.on_frame_slice(&f2x, w, h, 0, 1250, false).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let d_spd2 = sess.on_frame_slice(&f2x, w, h, 0, 1400, false).unwrap();
        assert_eq!(d_spd2.telemetry.detected_speed_x, 2);
        assert!(sess.diagnostics_summary().contains("hud=1 spd=2x"));

        // t=1500ms（距 t=1000ms 仅 500ms！2× 模式下 V11 应立即触发第 2 步策略 -> "开技能 阿米娅"）
        let d1 = sess.on_frame_slice(&f2x, w, h, 0, 1500, false).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2, "2x mode must step V11 at 500ms interval");
        assert_eq!(d1.ghost.as_ref().unwrap().badge_text, "开技能 阿米娅");

        // 外部 set_gesture_busy(true) 必须延后 t=2000ms 策略步；
        // 正常抬指 set_gesture_busy(false, 2020) 保留 300ms 相机回正尾保护至 2320ms，2050ms 仍延后，2350ms 才执行 -> "撤退 斑点"
        sess.set_gesture_busy(true, 1900);
        let d_busy = sess.on_frame_slice(&f2x, w, h, 0, 2000, false).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2, "gesture_busy must defer policy step");
        assert_eq!(d_busy.intent, CombatIntent::Wait);
        assert!(d_busy.steps.is_empty());

        sess.set_gesture_busy(false, 2020);
        let d_settle = sess.on_frame_slice(&f2x, w, h, 0, 2050, false).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2, "300ms camera settling tail must remain armed");
        assert_eq!(d_settle.intent, CombatIntent::Wait);

        let d2 = sess.on_frame_slice(&f2x, w, h, 0, 2350, false).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(d2.ghost.as_ref().unwrap().badge_text, "撤退 斑点");

        // 2) ActiveControl 下发射 470ms Deploy 后，620ms 内延后策略步，670ms 内禁止再次发射手势
        let mut act_cfg = default_combat_config();
        act_cfg.mode = CombatMode::ActiveControl;
        act_cfg.cooldown_ms = 500;
        let act_calls = Arc::new(AtomicUsize::new(0));
        let act_sess = CombatSession::with_backend(
            Box::new(InspectV11SpeedBackend {
                calls: act_calls.clone(),
                outputs: vec![
                    RawCombatOutput {
                        intent: CombatIntent::Deploy {
                            slot: 0,
                            row: 2,
                            col: 4,
                            dir: CombatDirection::Right,
                        },
                        confidence: 0.95,
                        target_tile: Some((2, 4)),
                        latency_ms: 5.0,
                        note: None,
                        v_obs: None,
                    },
                    RawCombatOutput {
                        intent: CombatIntent::SkillOn { slot: 0 },
                        confidence: 0.95,
                        target_tile: None,
                        latency_ms: 5.0,
                        note: None,
                        v_obs: None,
                    },
                ],
            }),
            act_cfg,
        )
        .unwrap();
        let f1x = make_hud_frame(1);
        let em = act_sess.on_frame_slice(&f1x, w, h, 0, 1000, false).unwrap();
        assert_eq!(em.steps.len(), 3);
        assert!(em.telemetry.battle_hud_present);
        // t=1500ms (< 1000 + 560 + 150 = 1710ms): 仍在拖拽在途窗口，绝不提前推进 GRU
        let mid = act_sess.on_frame_slice(&f1x, w, h, 0, 1500, false).unwrap();
        assert_eq!(act_calls.load(Ordering::SeqCst), 1);
        assert!(mid.steps.is_empty());
    }

    #[test]
    fn deploy_gesture_targets_view_side_while_ghost_stays_on_normal_view() {
        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::ActiveControl;
        cfg.grid = GridSpec::with_dimensions(6, 9);
        let layout = ScreenLayout::new(2400, 1080).unwrap();
        let proj = TileProjectionTable {
            frame_w: 2400,
            frame_h: 1080,
            rows: 6,
            cols: 9,
            centers: vec![Some((0.291, 0.523)); 54],
            side_centers: vec![Some((0.378, 0.554)); 54],
            boxes: vec![
                Some(NormRect {
                    x0: 0.26,
                    y0: 0.48,
                    x1: 0.32,
                    y1: 0.56,
                });
                54
            ],
        };
        let raw = RawCombatOutput {
            intent: CombatIntent::Deploy {
                slot: 3,
                row: 2,
                col: 1,
                dir: CombatDirection::Right,
            },
            confidence: 0.92,
            target_tile: Some((2, 1)),
            latency_ms: 4.0,
            note: None,
            v_obs: None,
        };
        let mut planner = IntentToGesturePlanner::new();
        let planned =
            planner.plan_with_projection(&raw, &cfg, &layout, Some(&proj), 1000, true, false);
        assert_eq!(planned.steps.len(), 3);
        match (&planned.steps[0], &planned.steps[2]) {
            (
                GestureStep::Drag { x2: d1_x, y2: d1_y, .. },
                GestureStep::Drag { x1: d2_x, y1: d2_y, .. },
            ) => {
                assert!((*d1_x - 0.378).abs() < 1e-4, "drop x must target view_side");
                assert!((*d1_y - 0.554).abs() < 1e-4, "drop y must target view_side");
                assert!((*d2_x - 0.378).abs() < 1e-4, "dir swipe origin must start at view_side");
                assert!((*d2_y - 0.554).abs() < 1e-4, "dir swipe origin must start at view_side");
            }
            other => panic!("unexpected steps: {other:?}"),
        }
        let ghost = planned.ghost.unwrap();
        let arrow = ghost.drag_arrow.unwrap();
        assert!((arrow.x2 - 0.291).abs() < 1e-4, "ghost arrow keeps normal-view tile alignment");
    }

    #[test]
    fn gesture_busy_false_preserves_settling_tail_while_cancel_clears_immediately() {
        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::ActiveControl;
        let w = 640u32;
        let h = 360u32;
        let frame = vec![64u8; (w as usize) * (h as usize) * 4];
        let calls = Arc::new(AtomicUsize::new(0));
        struct CountingWaitBackend(Arc<AtomicUsize>);
        impl CombatBackend for CountingWaitBackend {
            fn name(&self) -> &str {
                "counting-v11"
            }
            fn model_ready(&self) -> bool {
                true
            }
            fn policy_step_interval_ms(&self) -> u64 {
                500
            }
            fn infer(&mut self, _obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(RawCombatOutput {
                    intent: CombatIntent::Wait,
                    confidence: 0.9,
                    target_tile: None,
                    latency_ms: 1.0,
                    note: None,
                    v_obs: None,
                })
            }
            fn reset_memory(&mut self) {}
        }

        let sess =
            CombatSession::with_backend(Box::new(CountingWaitBackend(calls.clone())), cfg).unwrap();
        let json_1_7 = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../android/app/src/main/assets/combat/stages/1-7.json"),
        )
        .unwrap();
        sess.load_stage_preset(json_1_7).unwrap();

        // t=1000ms: 第 1 步策略执行，next=1500
        let _ = sess.on_frame_slice(&frame, w, h, 0, 1000, false).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // 进入手势忙，t=1400ms 抬指 -> 武装 300ms 相机回正保护至 1700ms
        sess.set_gesture_busy(true, 1100);
        sess.set_gesture_busy(false, 1400);
        // 后续帧的稳态 set_gesture_busy(false, 1500) 绝不可抹掉 1700ms 尾保护！
        sess.set_gesture_busy(false, 1500);

        let dp_before_settle = {
            let slot = sess.backend_slot.lock().unwrap();
            slot.estimator.stats().dp_est
        };
        let _ = sess.on_frame_slice(&frame, w, h, 0, 1550, false).unwrap();
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "settling tail must stay armed across steady-state set_gesture_busy(false) polls"
        );
        // 相机回正期内时钟按正常 1x 推进（dt=0.55s -> +0.55 DP，而非 0.2x=+0.11 DP）
        let dp_during_settle = {
            let slot = sess.backend_slot.lock().unwrap();
            slot.estimator.stats().dp_est
        };
        assert!(
            ((dp_during_settle - dp_before_settle) - 0.55).abs() < 0.05,
            "camera settling must run at normal 1x clock, delta={}",
            dp_during_settle - dp_before_settle
        );

        // 显式取消回调立刻同时清零子弹时间与相机回正保护 -> t=1600ms (<1700ms) 即可立刻步进策略！
        sess.on_gesture_cancelled();
        let _ = sess.on_frame_slice(&frame, w, h, 0, 1600, false).unwrap();
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "on_gesture_cancelled must clear settling tail immediately"
        );
    }

    #[test]
    fn session_post_lift_ocr_prevents_double_deduct_and_pause_preserves_state() {
        let json_1_7 = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../android/app/src/main/assets/combat/stages/1-7.json"),
        )
        .unwrap();
        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::ActiveControl;
        cfg.cooldown_ms = 500;

        let wait_out = RawCombatOutput {
            intent: CombatIntent::Wait,
            confidence: 0.9,
            target_tile: None,
            latency_ms: 1.0,
            note: None,
            v_obs: None,
        };
        let dep_out = RawCombatOutput {
            intent: CombatIntent::Deploy {
                slot: 0,
                row: 3,
                col: 5,
                dir: CombatDirection::Left,
            },
            confidence: 0.95,
            target_tile: Some((3, 5)),
            latency_ms: 1.0,
            note: None,
            v_obs: None,
        };
        let backend = FixedBackend::new(vec![
            wait_out.clone(),
            wait_out.clone(),
            dep_out,
            wait_out.clone(),
            wait_out.clone(),
            wait_out.clone(),
            wait_out,
        ]);
        let sess = CombatSession::with_backend(Box::new(backend), cfg).unwrap();
        sess.load_stage_preset(json_1_7).unwrap();

        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let blank = vec![48u8; stride * (h as usize)];

        let _ = sess.on_frame_slice(&blank, w, h, 0, 1000, false).unwrap();
        let _ = sess.on_frame_slice(&blank, w, h, 0, 1250, false).unwrap();
        sess.set_ocr_hud_at(Some(25.0), Some(0), Some(45), Some(3), 1400);
        let d_emit = sess.on_frame_slice(&blank, w, h, 0, 1500, false).unwrap();
        assert_eq!(d_emit.steps.len(), 3);
        // 部署总时长 560ms -> deploy_lift_ms = 2060ms
        // 模拟真实手势抬指于 t=2050ms，且 post-lift OCR 于 t=2100ms 读到游戏已扣 10 费后的 15.0 DP
        sess.set_gesture_busy(true, 1550);
        sess.set_gesture_busy(false, 2050);

        let proj = {
            let slot = sess.backend_slot.lock().unwrap();
            slot.estimator.tile_projection().unwrap()
        };
        let mut occupied = blank.clone();
        let rect = proj.tile_box(3, 5).unwrap();
        let x0 = (rect.x0 * w as f32).floor() as usize;
        let y0 = (rect.y0 * h as f32).floor() as usize;
        let x1 = ((rect.x1 * w as f32).ceil() as usize).min(w as usize);
        let y1 = ((rect.y1 * h as f32).ceil() as usize).min(h as usize);
        for y in y0..y1 {
            let row = y * stride;
            for x in x0..x1 {
                occupied[row + x * 4..row + x * 4 + 4].copy_from_slice(&[30, 210, 240, 255]);
            }
        }

        sess.set_ocr_hud_at(Some(15.0), Some(5), Some(45), Some(3), 2100);
        let _ = sess.on_frame_slice(&occupied, w, h, 0, 2200, false).unwrap();
        let _ = sess.on_frame_slice(&occupied, w, h, 0, 2450, false).unwrap();
        // 确认落地后绝不可从 15.0 再次扣除 10 费跌至 5.0！
        let dp_after_confirm = {
            let slot = sess.backend_slot.lock().unwrap();
            slot.estimator.stats().dp_est
        };
        assert!(
            dp_after_confirm >= 14.5,
            "post-lift OCR already reflected cost; must NOT double-deduct, got dp={dp_after_confirm}"
        );
        assert!(sess.diagnostics_summary().contains("dep=1"));

        // 暂停 15 秒后恢复：on_battle_pause 必须保留 dep=1 且恢复首帧不跳变 2s 墙钟
        sess.on_battle_pause();
        let dp_before_resume = {
            let slot = sess.backend_slot.lock().unwrap();
            slot.estimator.stats().dp_est
        };
        let _ = sess
            .on_frame_slice(&occupied, w, h, 0, 17_450, false)
            .unwrap();
        let dp_after_resume = {
            let slot = sess.backend_slot.lock().unwrap();
            slot.estimator.stats().dp_est
        };
        assert!(
            sess.diagnostics_summary().contains("dep=1"),
            "pause must preserve deployed_slots"
        );
        assert!(
            (dp_after_resume - dp_before_resume) < 0.5,
            "resume after 15s pause must not leap 2.0s wall clock, delta={}",
            dp_after_resume - dp_before_resume
        );
    }

    #[test]
    fn v12_session_supports_12_slots_and_diagnostics_reports_cv2_off_when_unloaded() {
        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::ActiveControl;
        cfg.cooldown_ms = 500;
        // 20:9 宽屏（完整容纳 12 张底栏物理手牌，含 slot 10）
        let w = 800u32;
        let h = 360u32;
        let frame = vec![64u8; (w as usize) * (h as usize) * 4];

        struct MockV12Backend {
            step: usize,
        }
        impl CombatBackend for MockV12Backend {
            fn name(&self) -> &str {
                "ort-v12-vobs"
            }
            fn model_ready(&self) -> bool {
                true
            }
            fn model_version(&self) -> crate::combat::backend::CombatModelVersion {
                crate::combat::backend::CombatModelVersion::V12
            }
            fn policy_step_interval_ms(&self) -> u64 {
                crate::combat::backend::V12_POLICY_STEP_MS
            }
            fn reset_memory(&mut self) {
                self.step = 0;
            }
            fn infer(&mut self, obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
                assert!(obs.v12_batch.is_some(), "V12 backend must receive v12_batch");
                let b = obs.v12_batch.unwrap();
                assert_eq!(b.glob[19], 1.0);
                let out = match self.step {
                    0 => RawCombatOutput {
                        intent: CombatIntent::Deploy {
                            slot: 10,
                            row: 3,
                            col: 5,
                            dir: CombatDirection::Left,
                        },
                        confidence: 0.94,
                        target_tile: Some((3, 5)),
                        latency_ms: 8.5,
                        note: None,
                        v_obs: Some((0.82, 0.11)),
                    },
                    _ => RawCombatOutput {
                        intent: CombatIntent::Wait,
                        confidence: 0.9,
                        target_tile: None,
                        latency_ms: 8.0,
                        note: None,
                        v_obs: Some((0.85, 0.10)),
                    },
                };
                self.step += 1;
                Ok(out)
            }
        }

        let sess = CombatSession::with_backend_and_vision(
            Box::new(MockV12Backend { step: 0 }),
            None,
            Some("cv2 missing fallback".into()),
            cfg,
        )
        .unwrap();
        let json_1_7 = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../android/app/src/main/assets/combat/stages/1-7.json"),
        )
        .unwrap();
        sess.load_stage_preset(json_1_7).unwrap();

        let dec = sess.on_frame_slice(&frame, w, h, 0, 1000, false).unwrap();
        assert!(matches!(
            dec.intent,
            CombatIntent::Deploy { slot: 10, row: 3, col: 5, .. }
        ));
        assert_eq!(dec.steps.len(), 3);
        assert_eq!(sess.telemetry().backend_name, "ort-v12-vobs");
        assert_eq!(sess.cv2_load_warning().as_deref(), Some("cv2 missing fallback"));
        let diag = sess.diagnostics_summary();
        assert!(diag.contains("vobs=0.82±0.11"), "diag={diag}");
        assert!(diag.contains("cv2=off"), "diag={diag}");
    }

    #[test]
    fn slot_epoch_mismatch_skips_mutating_estimator_and_backend() {
        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::DryRunPreview;
        let w = 640u32;
        let h = 360u32;
        let frame = vec![80u8; (w as usize) * (h as usize) * 4];
        let infer_calls = Arc::new(AtomicUsize::new(0));

        struct CountingBackend(Arc<AtomicUsize>);
        impl CombatBackend for CountingBackend {
            fn name(&self) -> &str {
                "counting-slot-epoch"
            }
            fn model_ready(&self) -> bool {
                true
            }
            fn infer(&mut self, _obs: &CombatFrameObs<'_>) -> Result<RawCombatOutput, CombatError> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(RawCombatOutput {
                    intent: CombatIntent::Wait,
                    confidence: 0.9,
                    target_tile: None,
                    latency_ms: 1.0,
                    note: None,
                    v_obs: None,
                })
            }
            fn reset_memory(&mut self) {}
        }

        let sess = CombatSession::with_backend(Box::new(CountingBackend(infer_calls.clone())), cfg)
            .unwrap();
        let json_1_7 = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../android/app/src/main/assets/combat/stages/1-7.json"),
        )
        .unwrap();
        sess.load_stage_preset(json_1_7).unwrap();

        // 模拟 Phase 1 已读取旧 epoch_before，但 Phase 2 拿到 backend_slot 时 slot_epoch 已被并发 resync 推进
        let dp_before = {
            let mut slot = sess.backend_slot.lock().unwrap();
            let dp = slot.estimator.stats().dp_est;
            slot.slot_epoch = slot.slot_epoch.wrapping_add(1);
            dp
        };

        let dec = sess.on_frame_slice(&frame, w, h, 0, 1500, false).unwrap();
        assert_eq!(dec.intent, CombatIntent::Wait);
        assert!(dec.steps.is_empty());
        assert_eq!(
            infer_calls.load(Ordering::SeqCst),
            0,
            "stale slot_epoch must bail out before invoking backend.infer"
        );
        let dp_after = {
            let slot = sess.backend_slot.lock().unwrap();
            slot.estimator.stats().dp_est
        };
        assert_eq!(
            dp_after, dp_before,
            "stale slot_epoch must not mutate estimator state"
        );

        // 调用 resync() 重新对齐 SessionState.epoch 与 slot_epoch 后，新帧必须恢复正常推理
        sess.resync(true);
        let _ = sess.on_frame_slice(&frame, w, h, 0, 2000, false).unwrap();
        assert_eq!(infer_calls.load(Ordering::SeqCst), 1);
    }

    /// 端到端真实 ORT V12-88M + CombatVision V2.1/V2.2 冒烟测试（零硬编码路径，按环境变量注入）。
    ///
    /// 运行方式：
    /// `MOWER_TEST_ORT_LIB=... MOWER_TEST_V12_MODEL=... MOWER_TEST_CV2_MODEL=... MOWER_TEST_STAGE=0-1 \
    ///  MOWER_TEST_FRAME_RGBA=... MOWER_TEST_FRAME_W=2400 MOWER_TEST_FRAME_H=1080 \
    ///  nix develop -c cargo test --manifest-path core/Cargo.toml ort_v12_plus_cv2_live_smoke -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn ort_v12_plus_cv2_live_smoke() {
        let ort_lib = std::env::var("MOWER_TEST_ORT_LIB").expect("set MOWER_TEST_ORT_LIB");
        let v12_model = std::env::var("MOWER_TEST_V12_MODEL").expect("set MOWER_TEST_V12_MODEL");
        let cv2_model = std::env::var("MOWER_TEST_CV2_MODEL").ok();
        let stage = std::env::var("MOWER_TEST_STAGE").unwrap_or_else(|_| "0-1".to_string());
        let w: u32 = std::env::var("MOWER_TEST_FRAME_W")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2400);
        let h: u32 = std::env::var("MOWER_TEST_FRAME_H")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1080);
        let rgba = if let Ok(path) = std::env::var("MOWER_TEST_FRAME_RGBA") {
            std::fs::read(&path).expect("read raw rgba frame")
        } else {
            vec![120u8; (w as usize) * (h as usize) * 4]
        };

        let stages_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/combat/stages");
        let preset_json =
            std::fs::read_to_string(stages_dir.join(format!("{stage}.json"))).unwrap();

        let mut cfg = default_combat_config();
        cfg.mode = CombatMode::DryRunPreview;
        cfg.min_confidence = 0.0;

        let expect_cv2 = cv2_model.as_deref().is_some_and(|p| !p.trim().is_empty());
        let sess = CombatSession::new_ort_with_vision(ort_lib, v12_model, cv2_model, cfg).unwrap();
        let summary = sess.load_stage_preset(preset_json).unwrap();
        let backend_name = sess.telemetry().backend_name;
        println!(
            "Loaded V12+CV2 stage={summary} backend={backend_name} warn={:?}",
            sess.cv2_load_warning()
        );
        assert!(backend_name.starts_with("ort-v12"), "backend={backend_name}");
        if expect_cv2 {
            assert!(
                backend_name.ends_with("+cv2"),
                "expected +cv2 suffix, got {backend_name}, warn={:?}",
                sess.cv2_load_warning()
            );
        }

        for step in 0..8u64 {
            let ts = 1000 + step * 250;
            let dec = sess.on_frame_slice(&rgba, w, h, 0, ts, false).unwrap();
            let diag = sess.diagnostics_summary();
            println!(
                "frame={step} ts={ts} intent={:?} conf={:.3} latency={:.1}ms diag={diag}",
                dec.intent, dec.telemetry.confidence, dec.telemetry.latency_ms,
            );
            assert!(
                !matches!(dec.intent, CombatIntent::FailSafe { .. }),
                "V12+CV2 smoke must not FailSafe: {:?}",
                dec.intent
            );
            assert!(dec.steps.is_empty());
            assert!(dec.telemetry.model_ready);
            assert!(dec.telemetry.confidence.is_finite());
            assert!(dec.telemetry.latency_ms.is_finite());
            if expect_cv2 {
                assert!(diag.contains("cv2="), "missing cv2 diag: {diag}");
                assert!(!diag.contains("cv2=off"), "cv2 unexpectedly off: {diag}");
            }
        }
        assert!(
            sess.diagnostics_summary().contains("psteps=2"),
            "8 frames at 4 fps must execute exactly 2 1-Hz V12 policy steps: {}",
            sess.diagnostics_summary()
        );
    }
}
