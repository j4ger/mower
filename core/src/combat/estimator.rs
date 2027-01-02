//! 零堆分配视觉战场状态估计器（`BattleStateEstimator`，同时支持 V7 与 V11-85M 协议）。
//!
//! 为什么把原始 RGBA 像素到 V7（11 张量）/ V11（13 张量 + 5D `u8` `dir_bias` + 4 通道 `pair_bias`）
//! 观测批的转换集中在 Rust 单一模块：
//! - 严守帧铁律与 4 FPS 实时预算：直接按 `stride_bytes` 读取 `ImageReader` 原始 RGBA 切片，
//!   在 `load_stage_preset` 时一次性预分配 `V7TensorBatch` / `V11TensorBatch`（固定 `10×14` 画布）
//!   与全部暂存缓冲，热循环 `update_from_frame_versioned` 零 `Vec` 分配、零 `Bitmap` 拷贝；
//! - 严格逐通道对齐 `obs_encoder_v7.mjs` 与 `obs_encoder_v11.mjs` (`visionCoarse`) 训练契约，
//!   并确保 `mask_slot[1/2/3, s]` 仅对已确认部署站位的槽位开放，从源头杜绝模型向未知位置发射技能或撤退。

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::combat::backend::{
    quant_dir_bias_u8, CombatModelVersion, V11TensorBatch, V12TensorBatch, V7TensorBatch,
    MAX_SQUAD_SLOTS, V11_DIR_BIAS_FEAT, V11_ENTITY_FEAT, V11_GLOB_FEAT, V11_GRID_CHANNELS,
    V11_OP_STATIC_DIM, V11_PAIR_BIAS_CH, V11_SQUAD_FEAT, V12_ENTITIES, V12_GLOB_DIM,
    V12_OP_STATIC_DIM, V12_RANGE_SIZE, V12_SQUAD_DIM, V12_SQUAD_SLOTS, V13_GRID_CHANNELS, V7_DIRS,
    V7_DIR_BIAS_FEAT, V7_ENTITIES_MAX, V7_ENTITY_FEAT, V7_EVENTS_MAX, V7_EVENT_FEAT,
    V7_GRID_CHANNELS, V7_GRID_H_PAD, V7_GRID_W_PAD, V7_MASK_TYPES, V7_SQUAD_FEAT, V7_SQUAD_SLOTS,
    V7_TILES_PAD,
};
use crate::combat::config::{CombatPolicyConfig, TrialProgress};
use crate::combat::geometry::{
    dock_slot_box_phys, sanitize_norm, DockSpec, GridSpec, ScreenLayout, TileProjectionTable,
    MAX_PHYS_DOCK_SLOTS,
};
use crate::combat::stage::{
    build_coarse_bfs_route_intel_6ch, is_tile_in_bitmask, CameraProjection, SquadSlotPreset,
    StagePreset, StageStaticFields, StageSummary,
};
use crate::combat::types::{CombatDirection, CombatError, NormRect};
use crate::combat::vision::CombatVisionFrame;

/// 战场棋盘逻辑格点坐标 `(row_v7, col)`（V7 原生自下而上行序）。
pub type TileCoord = (u8, u8);

/// 已确认部署干员的完整站位、真实朝向与单调部署序号（供 V7 `ch8..11` 与 V11 嘲讽顺位/远程受击追踪）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackedDeploy {
    pub row: u8,
    pub col: u8,
    pub dir: CombatDirection,
    /// 同局内单调递增部署序号（用于 V11 `deploy_order_rank` 与 `grid[ch37]` 仇恨顺位编码）。
    pub deploy_seq: u64,
}

/// 估计器输出的版本化张量视图（零拷贝借用内部预分配缓冲）。
pub enum CombatObsView<'a> {
    None,
    V7(&'a V7TensorBatch),
    V11(&'a V11TensorBatch),
    V12(&'a V12TensorBatch),
    V13(&'a V12TensorBatch),
}

const OP_STATIC_DIM: usize = 26;
const URGENCY_ETA: f32 = 0.97;
const EV_WAVE_SPAWN: usize = 0;
const EV_AIR_WAVE: usize = 1;
const EV_LEAK: usize = 3;
const EV_OP_DIED: usize = 4;

/// 视觉远程受击启发式判定参数：无近战接敌时单帧 HP 跌幅 >= 5% 记为远程受击，维持 3.0s 衰减窗。
const RANGED_HIT_HP_DROP_MIN: f32 = 0.05;
const RANGED_HIT_WINDOW_S: f32 = 3.0;

/// 卡槽立绘 dHash 匹配最大汉明距离（64-bit，允许轻度亮度/费用灰化偏移而不误匹配其他干员）。
const DOCK_DHASH_MAX_HAMMING: u32 = 20;

/// 预计算的单个 `(slot, tile, dir)` 覆盖格表，用于零分配更新攻防覆盖场、`dir_bias_f32` 与 V11 `dir_bias_u8`。
#[derive(Clone, Debug, Default)]
struct ReachEntry {
    /// 基础射程覆盖格在 `10×14` 画布上的线性下标 `r_v7 * 14 + c`。
    pad_keys: Vec<u16>,
    /// 技能扩展/变更射程覆盖格（仅在预设提供 `skill_range_offsets` 时非空）。
    skill_pad_keys: Vec<u16>,
    /// 基础与技能射程的去重并集（供 V11 `fail_heatmap_cov`/`exact_air_path_cov`/`choke_cov`）。
    union_pad_keys: Vec<u16>,
    path_cov: f32,
    melee_tile_cov: f32,
    skill_path_cov: f32,
    skill_melee_cov: f32,
    exact_air_path_cov: f32,
    choke_cov: f32,
    skill_range_all: bool,
}

#[derive(Clone, Copy, Debug)]
struct EnemyCandidate {
    vis_threat: f32,
    r: u8,
    c: u8,
    pad_idx: usize,
    dist_norm: f32,
    hp_r: f32,
    is_fly: f32,
    is_blocked: f32,
    is_elite: f32,
    /// CombatVision `ch2` 精英/领袖命中标志：仅用于 Top-16 排序破平，绝不污染 `grid[22]` / `entities[10..11]`。
    boss_tiebreak: bool,
}

#[derive(Clone, Copy, Debug)]
struct VisualEvent {
    ev_type: usize,
    t_sec: f32,
    r: u8,
    c: u8,
    is_fly: f32,
    weight: f32,
    from_prev_trial: bool,
}

/// 估计器实时归因诊断快照（供 Waydroid 闭环压测统计视觉/手势/策略误差）。
#[derive(Clone, Copy, Debug, Default)]
pub struct EstimatorStats {
    pub dp_est: f32,
    pub dock_remap_hits: u32,
    pub detected_dock_count: u8,
    pub active_enemies: u32,
    pub skill_ready_tiles: u32,
    pub visual_event_count: u32,
    pub prev_trial_events: u32,
    pub active_roadblocks: u32,
    pub cv2_boss_tiles: u32,
}

/// 单试次 4 通道空间失败与结果快照（用于 Best-So-Far + Latest 通道分型有界合并，杜绝退化覆写与 OOD 饱和）。
#[derive(Clone, Debug, PartialEq)]
pub struct TrialSpatialSnapshot {
    pub leak_corridor: [f32; V7_TILES_PAD],
    pub ally_death_map: [f32; V7_TILES_PAD],
    pub high_pressure_map: [f32; V7_TILES_PAD],
    pub deploy_outcome_map: [f32; V7_TILES_PAD],
    pub leaks: u32,
    pub kills_ratio: f32,
    pub op_deaths: u32,
    pub first_leak_t_s: Option<f32>,
    pub won: bool,
}

impl TrialSpatialSnapshot {
    #[inline]
    pub fn progress(&self) -> TrialProgress {
        TrialProgress {
            won: self.won,
            leaks: self.leaks,
            kills_ratio: self.kills_ratio,
            first_leak_t_s: self.first_leak_t_s,
            op_deaths: self.op_deaths,
        }
    }

    /// 比较两个试次快照作为 Best-So-Far 空间锚点的优劣（漏怪更少 → 击杀比更高 → 阵亡更少 → 首漏更晚）。
    #[inline]
    pub fn is_better_anchor_than(&self, other: &Self) -> bool {
        self.progress().is_better_than(&other.progress())
    }
}

/// Try-3+ 反事实因果分支禁手类型（零改 ONNX，直接作用于模型输入掩码 `mask_tile`/`mask_slot`/`mask_type`）。
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CausalBanKind {
    /// 禁止逻辑槽位 `slot` 部署到 `tiles`（`10×14` 线性格点索引 `r * 14 + c`）。
    BanDeployTile { slot: u8, tiles: Vec<u16> },
    /// 禁止部署逻辑槽位 `slot`。
    BanDeploySlot { slot: u8 },
    /// 禁止指定动作类型 `act_type_idx`（`0=Deploy, 1=SkillOn, 2=SkillOff, 3=Retreat`）。
    BanActionType { act_type_idx: u8 },
}

/// 状态锚定反事实禁手计划（抗真机 `±3s` 时钟漂移，并严格配合 Guardrail #1 掩码向上传播防 NaN）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CausalBanPlan {
    pub kind: CausalBanKind,
    pub target_t_s: f32,
    pub target_kills_ratio: f32,
    pub t_tol_s: f32,
    pub kills_tol: f32,
    pub triggered: bool,
}

impl CausalBanPlan {
    /// 判定当前战斗状态 `(elapsed_s, kills_ratio)` 是否落入状态锚定反事实触发窗内。
    #[inline]
    pub fn matches_window(&self, elapsed_s: f32, kills_ratio: f32) -> bool {
        (elapsed_s - self.target_t_s).abs() <= self.t_tol_s
            && (kills_ratio - self.target_kills_ratio).abs() <= self.kills_tol
    }
}

/// 单槽位试次表现摘要（供后续 DraftSkill 换人/换技能归因诊断）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlotPerfSummary {
    pub slot: u8,
    pub op_id: String,
    pub role: String,
    pub deployed_s: f32,
    pub unused_affordable_s: f32,
    pub died: bool,
}

/// 结构化单试次结算摘要（融合局内物理裕度与外部结算页星级双确认）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrialSummary {
    pub trial_idx: u32,
    pub squad_fingerprint: u64,
    pub elapsed_s: f32,
    pub won: bool,
    pub settlement_stars: Option<u8>,
    pub confirmed_leaks: u32,
    pub op_deaths_count: u32,
    pub kills_ratio: f32,
    pub first_leak_t_s: Option<f32>,
    pub min_deployed_hp_seen: f32,
    pub min_unblocked_dist_tiles: f32,
    pub is_clean_three_star: bool,
    pub slot_perfs: Vec<SlotPerfSummary>,
}

/// 实时视觉到 V7 / V11 / V12 结构化张量的状态估计器（持有全部预分配缓冲，4 FPS 热循环零堆分配）。
pub struct BattleStateEstimator {
    model_version: CombatModelVersion,
    policy_config: CombatPolicyConfig,
    /// 当前激活编队的确定性 64-bit FNV-1a 指纹（换队/换技能时自动清空跨试次空间记忆与 `trial_idx`）。
    squad_fingerprint: u64,
    /// 跨试次空间记忆锚点（Best-So-Far）与最新试次快照（Latest）。
    anchor_snapshot: Option<TrialSpatialSnapshot>,
    latest_snapshot: Option<TrialSpatialSnapshot>,
    /// Try-3+ 掩码注入反事实禁手计划（状态锚定窗内触发 + Guardrail #1 向上传播防 NaN）。
    causal_ban: Option<CausalBanPlan>,
    preset: Option<StagePreset>,
    static_fields: Option<StageStaticFields>,
    /// 外部编队识别注入的真实干员先验（最多 12 人）；若为 `Some`，在重新加载关卡时保留覆盖并仅重算新地图射程表。
    override_squad_presets: Option<Vec<SquadSlotPreset>>,
    /// 标记最多 12 个模型槽位是否承载真实干员（空槽与超出模型槽位上限的尾部强制置 `false` 且零特征、零掩码）。
    slot_active: [bool; MAX_SQUAD_SLOTS],
    squad_presets: Vec<SquadSlotPreset>,
    static_squad_feats: [[f32; OP_STATIC_DIM]; MAX_SQUAD_SLOTS],
    static_v11_squad_feats: [[f32; V11_OP_STATIC_DIM]; MAX_SQUAD_SLOTS],
    static_v12_squad_feats: [[f32; V12_OP_STATIC_DIM]; MAX_SQUAD_SLOTS],
    static_v12_range_grids: [[u8; V12_RANGE_SIZE]; MAX_SQUAD_SLOTS],
    op_reach: Vec<Vec<[ReachEntry; V7_DIRS]>>,

    /// 静态地形通道缓存（与 `obs_encoder_v7/v11/v12` 的 `ch0..6`、`ch26..28`、咽喉掩码对齐）。
    static_ch0_6: [f32; 7 * V7_TILES_PAD],
    static_is_highland: [f32; V7_TILES_PAD],
    static_walkable_ground: [bool; V7_TILES_PAD],
    static_is_start_fly: [f32; V7_TILES_PAD],
    static_air_path: [f32; V7_TILES_PAD],
    static_ground_path: [f32; V7_TILES_PAD],
    static_choke_mask: [f32; V7_TILES_PAD],
    static_dist_raw: [f32; V7_TILES_PAD],
    /// 预计算的 `path * URGENCY_ETA^dist_to_goal` 衰减表（消除热循环内数万次 `powf()` 开销）。
    static_urg_decay_ground: [f32; V7_TILES_PAD],
    static_urg_decay_both: [f32; V7_TILES_PAD],
    total_air_mass: f32,
    total_choke_mass: f32,
    avg_def_norm: f32,
    avg_res_norm: f32,
    stage_preview: [f32; 8],
    stage_preview_v12: [f32; 16],
    /// V13 6 通道静态路线情报缓存（映射到 `grid[38..44]`，关卡加载时一次性预计算）。
    static_route_intel: [f32; 6 * V7_TILES_PAD],
    has_explicit_route_intel: bool,

    /// 按 `(width, height, active_rect)` 缓存的逐格精确 3D 投影表（`Arc` 克隆零堆分配）。
    cached_proj: Option<Arc<TileProjectionTable>>,
    cached_active_rect: (u32, u32, u32, u32),

    /// 时序视觉基线与费用/进度状态。
    empty_tile_baseline: [[f32; 3]; V7_TILES_PAD],
    baseline_valid: [bool; V7_TILES_PAD],
    baseline_frames: u32,
    prev_tile_rgb: [[f32; 3]; V7_TILES_PAD],
    last_tile_bg_diff: [f32; V7_TILES_PAD],
    last_tile_cyan_hits: [u8; V7_TILES_PAD],
    /// CombatVision V2 最近一帧友方密度与激活状态（供部署确认加成与阵亡保护）。
    last_cv2_active: bool,
    last_cv2_ally: [f32; V7_TILES_PAD],
    last_cv2_boss_tile: [bool; V7_TILES_PAD],
    last_cv2_boss_count: u32,
    /// CombatVision `ch5` 路障 2-of-3 激活 / 连续 3 帧 `<0.30` 清除防抖态与动态路障位图（140 格）。
    roadblock_hist: [u8; V7_TILES_PAD],
    roadblock_clear_streak: [u8; V7_TILES_PAD],
    roadblock_mask: [u64; 3],
    has_prev_frame: bool,
    dp_est: f32,
    /// 先锋技能触发后的平滑回费剩余池（例如桃金娘/常规先锋开技能回费，避免费用低估）。
    pending_vanguard_dp: f32,
    elapsed_s: f32,
    trial_idx: u32,
    deployed_slots_obs: [Option<TrackedDeploy>; MAX_SQUAD_SLOTS],
    /// `t=0` 锁定的逻辑槽位立绘 64-bit dHash（用于下人后底部卡槽右移补位时的物理↔逻辑 Re-ID）。
    dock_ref_hashes: [Option<u64>; MAX_SQUAD_SLOTS],
    /// `t=0` 锚定的「逻辑槽位 -> 初始物理卡槽下标」（支持立绘二分图匹配或费用降序锚定）。
    dock_initial_phys: [Option<u8>; MAX_SQUAD_SLOTS],
    /// 是否已完成 `t=0` 立绘二分图匹配初始化及其当时的可见卡数。
    dock_initialized: bool,
    dock_init_vis_count: u8,
    /// `t=0` 异步批 OCR 读到的底栏各物理槽位真实费用（`p=0..11`，高费居右）。
    dock_ocr_costs: [Option<u8>; MAX_PHYS_DOCK_SLOTS],
    /// 是否已拿到至少 1 份有效底栏 OCR 费用并等待精细二分图重校准。
    dock_ocr_costs_dirty: bool,
    /// 当前帧「逻辑槽位 -> 物理卡槽下标」映射；`None` 表示该干员当前不在底部手牌栏中。
    logical_to_physical_dock: [Option<u8>; MAX_SQUAD_SLOTS],
    /// 当前帧在底部右对齐手牌栏中探测到的可见干员卡片数（1..=12，用于日志观测 `dock=N`）。
    detected_dock_count: u8,
    dock_remap_hits: u32,
    /// 战斗顶栏 `[1X/2X]`/`[||]` 与右下角 DP 徽章像素探针命中状态。
    battle_hud_present: bool,
    /// 战斗倍速视觉探针防抖后的结果（`1` 或 `2`，默认 `1`）。
    detected_speed_x: u8,
    speed_candidate: u8,
    speed_streak: u8,
    /// 是否处于手指物理拖拽/选人子弹时间（仅在真正在途拖拽/选人时生效，游戏时钟按 `0.2×` 缓行）。
    in_bullet_time: bool,
    /// 是否处于抬指后的相机回正过渡期（游戏时钟恢复正常 `1×/2×`，但抑制 `bg_diff`/`motion_diff` 空间敌军误报，
    /// 并在回正结束后首帧重置 `prev_tile_rgb` 杜绝过期前置帧引发假运动爆发）。
    camera_settling: bool,
    /// 槽位本局已确认部署次数（用于明日方舟再部署加费规则：`0 -> 1.0×`、`1 -> 1.5×(floor)`、`>=2 -> 2.0×`）。
    slot_deploy_count: [u8; MAX_SQUAD_SLOTS],
    /// 最近一次被采纳的带有效采图时间戳的 DP OCR 时刻（用于防部署确认与 post-lift OCR 双重扣费）。
    last_dp_ocr_captured_ms: Option<u64>,
    /// 最近一次会改变 `dp_est` 的离散动作墙钟时间戳（部署/撤退/先锋回费/重置），用于丢弃旧帧 OCR 费用。
    last_dp_mutation_ms: u64,
    /// 最近一帧墙钟时间戳（供无显式时间戳的动作回调更新 `last_dp_mutation_ms`）。
    last_frame_ts_ms: u64,
    /// 未显式调用 `set_wall_time_ms` 时的单调合成墙钟毫秒计数（供离线单测短窗血量骤降计算）。
    synthetic_wall_ms: u64,
    /// 已部署槽位最近 4 帧 `(wall_ms, hp_ratio)` 短窗样本环（用于 `max_hp_drop_within_ms(600)` 零测速噪声骤降血检测）。
    hp_samples: [[Option<(u64, f32)>; 4]; MAX_SQUAD_SLOTS],
    /// 本试次全过程观测到真实青蓝血条的已部署干员最低血量比例（`None` 表示尚未观测，Clean-3★ Fail-Closed）。
    min_deployed_hp_seen: Option<f32>,
    /// 本试次全过程未阻挡敌人距蓝门观测到的最小格距（Clean-3★ 物理裕度判据）。
    min_unblocked_dist_tiles: f32,
    /// 本试次首次确认漏怪时刻（游戏秒），用于 Try-3+ 战略回溯窗口 `[max(0, t - 25s), t]`。
    first_leak_t_s: Option<f32>,
    /// 本试次已记录友方阵亡总次数。
    op_deaths_count: u32,
    /// 各槽位本试次在场时长、费用充足却未部署时长与阵亡标志（供 `TrialSummary` 统计）。
    op_perf_deployed_s: [f32; MAX_SQUAD_SLOTS],
    op_perf_unused_affordable_s: [f32; MAX_SQUAD_SLOTS],
    op_perf_died: [bool; MAX_SQUAD_SLOTS],
    /// 单帧 `>15` 费用跳变的二次确认暂存（需连续 2 帧误差 `<=3.0` 才接受，过滤单帧 OCR 误读）。
    pending_dp_jump: Option<f32>,
    /// 关卡最大目标生命点（源自 `StagePreset.life_points`，默认 3）与防抖确认后的当前剩余生命。
    max_life: u32,
    confirmed_life: u32,
    /// 本试次已确认漏怪总数（含 `on_battle_exit` 刷出的未及二次防抖致命漏怪）。
    confirmed_leaks: u32,
    /// 本试次离战是否已刷出合成漏怪（防止黑屏离战 + 延迟结算页二次 `on_battle_exit` 重复计漏）。
    exit_synthetic_leak_flushed: bool,
    /// 本试次离战结算胜负标记（由 `on_battle_exit` 写入，跨试次晋升至 `prev_win`）。
    last_trial_won: bool,
    /// 上一试次摘要特征（Try-1 -> Try-2 写入 V12/V13 `glob[13..15]`，对齐 `sim_worker_v13.mjs:1527-1538`）。
    prev_win: f32,
    prev_leaks_norm: f32,
    prev_kills_ratio: f32,
    /// 2 帧单调非增漏怪防抖暂存 `Some((observed_life, streak))`，防止单帧 OCR 误读错发 `EV_LEAK`。
    pending_life_drop: Option<(u32, u8)>,
    /// 顶部战况栏 OCR 读到的已击杀敌人数与总敌人数（`ocr_total_enemies > 0` 时驱动真实 `glob[3]` 与 `glob[8]`）。
    ocr_kills: u32,
    ocr_total_enemies: u32,
    /// 最近一帧距离蓝门最近的已检出敌人格点（用于 `EV_LEAK` 归因至最近 `tile_end`）。
    last_enemy_tile: Option<TileCoord>,
    /// 已部署干员头顶金色技能就绪皇冠连续命中帧数（用于未校验技能的安全兜底覆盖）。
    slot_crown_streak: [u8; MAX_SQUAD_SLOTS],
    /// 单槽位技能/撤退轮盘闭环探测失误退避截止墙钟时间戳（毫秒，默认 3.0s），防反复空点未就绪技能。
    slot_radial_backoff_until_ms: [u64; MAX_SQUAD_SLOTS],
    recent_air_wave_sec: Option<f32>,
    prev_spawn_enemy_active: [bool; V7_TILES_PAD],
    visual_events: Vec<VisualEvent>,
    last_active_enemies: u32,
    last_skill_ready_tiles: u32,

    /// 热循环复用的固定大小暂存缓冲（零堆分配）。
    atk_cov: [f32; V7_TILES_PAD],
    heal_cov: [f32; V7_TILES_PAD],
    ally_present: [f32; V7_TILES_PAD],
    ally_injured: [f32; V7_TILES_PAD],
    ally_hp: [f32; V7_TILES_PAD],
    ally_sp: [f32; V7_TILES_PAD],
    ally_skill_ready: [bool; V7_TILES_PAD],
    ground_enemy: [f32; V7_TILES_PAD],
    air_enemy: [f32; V7_TILES_PAD],
    enemy_hp: [f32; V7_TILES_PAD],
    enemy_blocked: [f32; V7_TILES_PAD],
    enemy_elite: [f32; V7_TILES_PAD],
    enemy_cands: Vec<EnemyCandidate>,

    /// V11/V12 专用预分配暂存与跨帧时序追踪缓冲（零堆分配）。
    phys_dps_cov: [f32; V7_TILES_PAD],
    arts_dps_cov: [f32; V7_TILES_PAD],
    heal_dps_cov: [f32; V7_TILES_PAD],
    anti_air_cov: [f32; V7_TILES_PAD],
    ranged_threat_tile: [f32; V7_TILES_PAD],
    ally_aggro_tile: [f32; V7_TILES_PAD],
    vis_threat_tile: [f32; V7_TILES_PAD],
    prev_fail_heatmap: [f32; V7_TILES_PAD],
    /// 已部署槽位 3 帧中值血量滤波环与绑定的格点坐标（抑制单帧技能特效毛刺，零堆分配）。
    slot_hp_ring: [HpMedianRing; MAX_SQUAD_SLOTS],
    slot_hp_ring_tile: [Option<TileCoord>; MAX_SQUAD_SLOTS],
    prev_slot_hp: [Option<f32>; MAX_SQUAD_SLOTS],
    slot_last_ranged_hit_s: [Option<f32>; MAX_SQUAD_SLOTS],
    /// 最近受远程攻击格点记录 `Some((last_hit_s, accum_weight))`（3.0s 窗口内衰减归零，输出 `weight / 3.0`）。
    recent_ranged_hit_tiles: [Option<(f32, f32)>; V7_TILES_PAD],
    slot_retreat_or_death_s: [Option<f32>; MAX_SQUAD_SLOTS],
    prev_trial_end_s: f32,

    /// V13 跨试次空间失败累积器（本试次实时累计）与上一试次快照（Try-1 -> Try-2 映射到 `grid[44..48]`）。
    cur_leak_corridor: [f32; V7_TILES_PAD],
    cur_ally_death_map: [f32; V7_TILES_PAD],
    cur_high_pressure_map: [f32; V7_TILES_PAD],
    cur_deploy_outcome_map: [f32; V7_TILES_PAD],
    prev_leak_corridor: [f32; V7_TILES_PAD],
    prev_ally_death_map: [f32; V7_TILES_PAD],
    prev_high_pressure_map: [f32; V7_TILES_PAD],
    prev_deploy_outcome_map: [f32; V7_TILES_PAD],

    /// 预分配的固定 `10×14` V7 / V11 / V12(V13) 观测张量批，每帧原地覆写。
    batch: V7TensorBatch,
    v11_batch: V11TensorBatch,
    v12_batch: V12TensorBatch,
}

impl Default for BattleStateEstimator {
    fn default() -> Self {
        Self::new()
    }
}

impl BattleStateEstimator {
    pub fn new() -> Self {
        let batch = V7TensorBatch::zeros(V7_GRID_H_PAD as u8, V7_GRID_W_PAD as u8)
            .expect("V7 10x14 静态画布尺寸恒合法");
        let v11_batch = V11TensorBatch::zeros(V7_GRID_H_PAD as u8, V7_GRID_W_PAD as u8)
            .expect("V11 10x14 静态画布尺寸恒合法");
        let v12_batch = V12TensorBatch::zeros(V7_GRID_H_PAD as u8, V7_GRID_W_PAD as u8)
            .expect("V12 10x14 静态画布尺寸恒合法");
        let mut slot_active = [false; MAX_SQUAD_SLOTS];
        slot_active[..V7_SQUAD_SLOTS].fill(true);
        Self {
            model_version: CombatModelVersion::V7,
            policy_config: CombatPolicyConfig::default(),
            squad_fingerprint: 0,
            anchor_snapshot: None,
            latest_snapshot: None,
            causal_ban: None,
            preset: None,
            static_fields: None,
            override_squad_presets: None,
            slot_active,
            squad_presets: Vec::new(),
            static_squad_feats: [[0.0; OP_STATIC_DIM]; MAX_SQUAD_SLOTS],
            static_v11_squad_feats: [[0.0; V11_OP_STATIC_DIM]; MAX_SQUAD_SLOTS],
            static_v12_squad_feats: [[0.0; V12_OP_STATIC_DIM]; MAX_SQUAD_SLOTS],
            static_v12_range_grids: [[0u8; V12_RANGE_SIZE]; MAX_SQUAD_SLOTS],
            op_reach: Vec::new(),
            static_ch0_6: [0.0; 7 * V7_TILES_PAD],
            static_is_highland: [0.0; V7_TILES_PAD],
            static_walkable_ground: [false; V7_TILES_PAD],
            static_is_start_fly: [0.0; V7_TILES_PAD],
            static_air_path: [0.0; V7_TILES_PAD],
            static_ground_path: [0.0; V7_TILES_PAD],
            static_choke_mask: [0.0; V7_TILES_PAD],
            static_dist_raw: [0.0; V7_TILES_PAD],
            static_urg_decay_ground: [0.0; V7_TILES_PAD],
            static_urg_decay_both: [0.0; V7_TILES_PAD],
            total_air_mass: 0.0,
            total_choke_mass: 0.0,
            avg_def_norm: 0.25,
            avg_res_norm: 0.10,
            stage_preview: [0.0; 8],
            stage_preview_v12: [0.0; 16],
            static_route_intel: [0.0; 6 * V7_TILES_PAD],
            has_explicit_route_intel: false,
            cached_proj: None,
            cached_active_rect: (0, 0, 0, 0),
            empty_tile_baseline: [[0.0; 3]; V7_TILES_PAD],
            baseline_valid: [false; V7_TILES_PAD],
            baseline_frames: 0,
            prev_tile_rgb: [[0.0; 3]; V7_TILES_PAD],
            last_tile_bg_diff: [0.0; V7_TILES_PAD],
            last_tile_cyan_hits: [0; V7_TILES_PAD],
            last_cv2_active: false,
            last_cv2_ally: [0.0; V7_TILES_PAD],
            last_cv2_boss_tile: [false; V7_TILES_PAD],
            last_cv2_boss_count: 0,
            roadblock_hist: [0; V7_TILES_PAD],
            roadblock_clear_streak: [0; V7_TILES_PAD],
            roadblock_mask: [0; 3],
            has_prev_frame: false,
            dp_est: 10.0,
            pending_vanguard_dp: 0.0,
            elapsed_s: 0.0,
            trial_idx: 0,
            deployed_slots_obs: [None; MAX_SQUAD_SLOTS],
            dock_ref_hashes: [None; MAX_SQUAD_SLOTS],
            dock_initial_phys: [None; MAX_SQUAD_SLOTS],
            dock_initialized: false,
            dock_init_vis_count: 0,
            dock_ocr_costs: [None; MAX_PHYS_DOCK_SLOTS],
            dock_ocr_costs_dirty: false,
            logical_to_physical_dock: [None; MAX_SQUAD_SLOTS],
            detected_dock_count: 0,
            dock_remap_hits: 0,
            battle_hud_present: false,
            detected_speed_x: 1,
            speed_candidate: 1,
            speed_streak: 0,
            in_bullet_time: false,
            camera_settling: false,
            slot_deploy_count: [0; MAX_SQUAD_SLOTS],
            last_dp_ocr_captured_ms: None,
            last_dp_mutation_ms: 0,
            last_frame_ts_ms: 0,
            synthetic_wall_ms: 0,
            hp_samples: [[None; 4]; MAX_SQUAD_SLOTS],
            min_deployed_hp_seen: None,
            min_unblocked_dist_tiles: f32::INFINITY,
            first_leak_t_s: None,
            op_deaths_count: 0,
            op_perf_deployed_s: [0.0; MAX_SQUAD_SLOTS],
            op_perf_unused_affordable_s: [0.0; MAX_SQUAD_SLOTS],
            op_perf_died: [false; MAX_SQUAD_SLOTS],
            pending_dp_jump: None,
            max_life: 3,
            confirmed_life: 3,
            confirmed_leaks: 0,
            exit_synthetic_leak_flushed: false,
            last_trial_won: false,
            prev_win: 0.0,
            prev_leaks_norm: 0.0,
            prev_kills_ratio: 0.0,
            pending_life_drop: None,
            ocr_kills: 0,
            ocr_total_enemies: 0,
            last_enemy_tile: None,
            slot_crown_streak: [0; MAX_SQUAD_SLOTS],
            slot_radial_backoff_until_ms: [0; MAX_SQUAD_SLOTS],
            recent_air_wave_sec: None,
            prev_spawn_enemy_active: [false; V7_TILES_PAD],
            visual_events: Vec::with_capacity(V7_EVENTS_MAX),
            last_active_enemies: 0,
            last_skill_ready_tiles: 0,
            atk_cov: [0.0; V7_TILES_PAD],
            heal_cov: [0.0; V7_TILES_PAD],
            ally_present: [0.0; V7_TILES_PAD],
            ally_injured: [0.0; V7_TILES_PAD],
            ally_hp: [0.0; V7_TILES_PAD],
            ally_sp: [0.0; V7_TILES_PAD],
            ally_skill_ready: [false; V7_TILES_PAD],
            ground_enemy: [0.0; V7_TILES_PAD],
            air_enemy: [0.0; V7_TILES_PAD],
            enemy_hp: [0.0; V7_TILES_PAD],
            enemy_blocked: [0.0; V7_TILES_PAD],
            enemy_elite: [0.0; V7_TILES_PAD],
            enemy_cands: Vec::with_capacity(V7_TILES_PAD),
            phys_dps_cov: [0.0; V7_TILES_PAD],
            arts_dps_cov: [0.0; V7_TILES_PAD],
            heal_dps_cov: [0.0; V7_TILES_PAD],
            anti_air_cov: [0.0; V7_TILES_PAD],
            ranged_threat_tile: [0.0; V7_TILES_PAD],
            ally_aggro_tile: [0.0; V7_TILES_PAD],
            vis_threat_tile: [0.0; V7_TILES_PAD],
            prev_fail_heatmap: [0.0; V7_TILES_PAD],
            slot_hp_ring: [HpMedianRing::default(); MAX_SQUAD_SLOTS],
            slot_hp_ring_tile: [None; MAX_SQUAD_SLOTS],
            prev_slot_hp: [None; MAX_SQUAD_SLOTS],
            slot_last_ranged_hit_s: [None; MAX_SQUAD_SLOTS],
            recent_ranged_hit_tiles: [None; V7_TILES_PAD],
            slot_retreat_or_death_s: [None; MAX_SQUAD_SLOTS],
            prev_trial_end_s: 0.0,
            cur_leak_corridor: [0.0; V7_TILES_PAD],
            cur_ally_death_map: [0.0; V7_TILES_PAD],
            cur_high_pressure_map: [0.0; V7_TILES_PAD],
            cur_deploy_outcome_map: [0.0; V7_TILES_PAD],
            prev_leak_corridor: [0.0; V7_TILES_PAD],
            prev_ally_death_map: [0.0; V7_TILES_PAD],
            prev_high_pressure_map: [0.0; V7_TILES_PAD],
            prev_deploy_outcome_map: [0.0; V7_TILES_PAD],
            batch,
            v11_batch,
            v12_batch,
        }
    }

    /// 设置当前输出观测协议版本（默认 V7；由 `CombatSession::with_backend` 按后端版本自动同步）。
    pub fn set_model_version(&mut self, v: CombatModelVersion) {
        let changed = self.model_version != v;
        self.model_version = v;
        let target_grid_len = if v == CombatModelVersion::V13 {
            V13_GRID_CHANNELS * V7_TILES_PAD
        } else {
            V11_GRID_CHANNELS * V7_TILES_PAD
        };
        if self.v12_batch.grid.len() != target_grid_len {
            self.v12_batch.grid.resize(target_grid_len, 0.0);
        }
        if changed {
            self.rebuild_squad_and_reach();
            if self.preset.is_some() {
                self.seed_static_tensors();
            }
        }
    }

    #[inline]
    pub fn model_version(&self) -> CombatModelVersion {
        self.model_version
    }

    /// 设置策略物理门控配置（由 `CombatSession` 透传或离线测试自定义）。
    #[inline]
    pub fn set_policy_config(&mut self, cfg: CombatPolicyConfig) {
        self.policy_config = cfg;
    }

    #[inline]
    pub fn policy_config(&self) -> &CombatPolicyConfig {
        &self.policy_config
    }

    /// 安装或清空 Try-3+ 掩码注入反事实禁手计划（`None` 清空）。
    #[inline]
    pub fn set_causal_ban(&mut self, plan: Option<CausalBanPlan>) {
        self.causal_ban = plan;
    }

    #[inline]
    pub fn causal_ban(&self) -> Option<&CausalBanPlan> {
        self.causal_ban.as_ref()
    }

    #[inline]
    pub fn anchor_snapshot(&self) -> Option<&TrialSpatialSnapshot> {
        self.anchor_snapshot.as_ref()
    }

    #[inline]
    pub fn latest_snapshot(&self) -> Option<&TrialSpatialSnapshot> {
        self.latest_snapshot.as_ref()
    }

    #[inline]
    pub fn squad_fingerprint(&self) -> u64 {
        self.squad_fingerprint
    }

    #[inline]
    pub fn trial_idx(&self) -> u32 {
        self.trial_idx
    }

    #[inline]
    pub fn elapsed_s(&self) -> f32 {
        self.elapsed_s
    }

    #[inline]
    pub fn first_leak_t_s(&self) -> Option<f32> {
        self.first_leak_t_s
    }

    #[inline]
    pub fn kills_ratio(&self) -> f32 {
        self.hud_glob_ratios().1
    }

    /// 构造本试次结构化结算摘要，结合结算页星级探针结果与全试次物理裕度判定 Clean-3★。
    /// 若本试次未观测到任何真实青蓝血条（`min_deployed_hp_seen == None`），按 `0.0` Fail-Closed，绝不盲放单局直通。
    pub fn build_trial_summary(
        &self,
        settlement_stars: Option<u8>,
        cfg: &CombatPolicyConfig,
    ) -> TrialSummary {
        let kills_ratio = self.hud_glob_ratios().1;
        let min_hp = self.min_deployed_hp_seen.unwrap_or(0.0);
        let min_unblocked_dist_finite = if self.min_unblocked_dist_tiles.is_finite() {
            self.min_unblocked_dist_tiles
        } else {
            99.0
        };
        let is_clean_three_star = settlement_stars == Some(3)
            && self.confirmed_leaks == 0
            && self.op_deaths_count == 0
            && min_hp >= cfg.clean_3s_min_hp
            && min_unblocked_dist_finite >= cfg.clean_3s_min_unblocked_dist;

        let model_slots = self.model_version.max_squad_slots();
        let mut slot_perfs = Vec::with_capacity(model_slots);
        for k in 0..model_slots {
            if !self.slot_active[k] {
                continue;
            }
            let (op_id, role) = self
                .squad_presets
                .get(k)
                .map(|op| (op.op_id.clone(), op.role.clone()))
                .unwrap_or_default();
            slot_perfs.push(SlotPerfSummary {
                slot: k as u8,
                op_id,
                role,
                deployed_s: self.op_perf_deployed_s[k],
                unused_affordable_s: self.op_perf_unused_affordable_s[k],
                died: self.op_perf_died[k],
            });
        }

        TrialSummary {
            trial_idx: self.trial_idx,
            squad_fingerprint: self.squad_fingerprint,
            elapsed_s: self.elapsed_s,
            won: self.last_trial_won,
            settlement_stars,
            confirmed_leaks: self.confirmed_leaks,
            op_deaths_count: self.op_deaths_count,
            kills_ratio,
            first_leak_t_s: self.first_leak_t_s,
            min_deployed_hp_seen: min_hp,
            min_unblocked_dist_tiles: min_unblocked_dist_finite,
            is_clean_three_star,
            slot_perfs,
        }
    }

    /// 清空全部跨试次空间记忆、锚点、历史事件、因果禁手与试次计数（换队或全量重置时调用）。
    fn clear_cross_trial_memory(&mut self) {
        self.anchor_snapshot = None;
        self.latest_snapshot = None;
        self.causal_ban = None;
        self.visual_events.clear();
        self.trial_idx = 0;
        self.prev_fail_heatmap.fill(0.0);
        self.prev_trial_end_s = 0.0;
        self.prev_win = 0.0;
        self.prev_leaks_norm = 0.0;
        self.prev_kills_ratio = 0.0;
        self.prev_leak_corridor.fill(0.0);
        self.prev_ally_death_map.fill(0.0);
        self.prev_high_pressure_map.fill(0.0);
        self.prev_deploy_outcome_map.fill(0.0);
    }

    /// 基于当前激活槽位的身份、费用、射程及全部技能/机制参数计算确定性 64-bit FNV-1a 编队指纹
    /// （单人同干员换技能 S1↔S2↔S3 亦必改变指纹并自动清空旧队伍空间记忆）。
    fn compute_squad_fingerprint(&self) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(FNV_PRIME);
            }
        };
        let quant_i32 = |v: f32, scale: f32| -> i32 {
            if v.is_finite() {
                (v * scale).round() as i32
            } else {
                0
            }
        };

        let model_slots = self.model_version.max_squad_slots();
        let mut h = FNV_OFFSET;
        let mut any_active = false;
        for k in 0..model_slots {
            if !self.slot_active[k] {
                continue;
            }
            let Some(op) = self.squad_presets.get(k) else {
                continue;
            };
            any_active = true;
            mix(&mut h, &[k as u8]);
            let id_bytes = if !op.op_id.trim().is_empty() {
                op.op_id.trim().as_bytes()
            } else {
                op.role.trim().as_bytes()
            };
            mix(&mut h, id_bytes);
            mix(&mut h, &[0xff]);
            // 费用四舍五入至整数后再哈希，避免 t=0 OCR 潜能微调误判为更换编队
            let cost_u16 = op.cost.max(0.0).round() as u16;
            mix(&mut h, &cost_u16.to_le_bytes());
            mix(&mut h, &quant_i32(op.init_sp, 10.0).to_le_bytes());
            mix(&mut h, &quant_i32(op.skill_cost, 10.0).to_le_bytes());
            mix(&mut h, &quant_i32(op.skill_duration, 10.0).to_le_bytes());
            mix(&mut h, &quant_i32(op.skill_dps_mult, 100.0).to_le_bytes());
            mix(
                &mut h,
                &[
                    op.target_count,
                    u8::from(op.is_manual),
                    u8::from(op.is_melee),
                    u8::from(op.is_ranged),
                    u8::from(op.skill_range_all),
                    u8::from(op.is_auto),
                    u8::from(op.is_forever),
                    u8::from(op.is_ammo),
                    u8::from(op.sp_type_time),
                    u8::from(op.sp_type_attack),
                    u8::from(op.sp_type_hurt),
                    u8::from(op.can_stop),
                    u8::from(op.can_hit_air),
                    u8::from(op.is_aoe),
                    u8::from(op.is_arts),
                    u8::from(op.drops_block_on_skill),
                    u8::from(op.has_heal_skill_or_trait),
                    u8::from(op.adds_def_or_block),
                    u8::from(op.has_self_shield_or_invuln),
                    u8::from(op.skill_expands_range),
                    u8::from(op.is_true_damage),
                    u8::from(op.is_elemental_damage),
                    u8::from(op.has_stun),
                    u8::from(op.has_slow_or_bind),
                    u8::from(op.has_shift_push_pull),
                    u8::from(op.has_def_res_shred),
                    u8::from(op.has_ally_buff),
                    u8::from(op.has_stealth_or_camo),
                    u8::from(op.is_multi_target),
                    u8::from(op.has_summon_or_token),
                    u8::from(op.has_dodge_or_dmg_reduct),
                    u8::from(op.has_res_revive_or_undying),
                ],
            );
            mix(&mut h, &(op.range_offsets.len() as u16).to_le_bytes());
            for &[dx, dy] in &op.range_offsets {
                mix(&mut h, &[dx as u8, dy as u8]);
            }
            if let Some(ref sr) = op.skill_range_offsets {
                mix(&mut h, &(sr.len() as u16).to_le_bytes());
                for &[dx, dy] in sr {
                    mix(&mut h, &[dx as u8, dy as u8]);
                }
            }
        }
        if !any_active {
            0
        } else if h == 0 {
            1
        } else {
            h
        }
    }

    #[inline]
    pub fn has_stage_preset(&self) -> bool {
        self.preset.is_some()
    }

    /// 返回当前已加载关卡预设与静态地形场只读引用（供 `CombatSession` 驱动 CombatVision V2）。
    #[inline]
    pub(crate) fn stage_preset_and_fields(&self) -> Option<(&StagePreset, &StageStaticFields)> {
        match (&self.preset, &self.static_fields) {
            (Some(p), Some(f)) => Some((p, f)),
            _ => None,
        }
    }

    /// 返回最近一次缓存的有效非黑边视口（用于检测视口漂移并重置 CombatVision ConvGRU 隐藏态）。
    #[inline]
    pub(crate) fn cached_active_rect(&self) -> (u32, u32, u32, u32) {
        self.cached_active_rect
    }

    /// 返回当前经 2-of-3 防抖确认的动态路障位图（按 `p_idx = r_v7 * 14 + c` 索引）。
    #[inline]
    pub fn roadblock_mask(&self) -> [u64; 3] {
        self.roadblock_mask
    }

    /// 返回当前激活路障格数。
    #[inline]
    pub fn active_roadblock_count(&self) -> u32 {
        self.roadblock_mask.iter().map(|w| w.count_ones()).sum()
    }

    /// 返回当前已缓存的精确 3D 投影表（仅增加 `Arc` 引用计数，零堆分配）。
    #[inline]
    pub fn tile_projection(&self) -> Option<Arc<TileProjectionTable>> {
        self.cached_proj.as_ref().map(Arc::clone)
    }

    /// 返回当前已加载关卡的兜底 `GridSpec`（供 `CombatSession::load_stage_preset` 同步配置）。
    pub fn fallback_grid_spec(&self) -> Option<GridSpec> {
        self.preset.as_ref().map(StagePreset::fallback_grid_spec)
    }

    /// 注入外部编队识别得到的真实干员先验（最多 12 人，V7/V11 自动取前 8 人），跨关卡加载持久保留。
    /// 若新编队的确定性 64-bit 指纹与旧编队不同，自动清空跨试次空间记忆、锚点、因果禁手与 `trial_idx`，
    /// 防止旧队伍的失败热力图误导新队伍。
    pub fn set_squad_presets(&mut self, presets: Vec<SquadSlotPreset>) {
        let old_fp = self.squad_fingerprint;
        let clamped: Vec<SquadSlotPreset> = presets.into_iter().take(MAX_SQUAD_SLOTS).collect();
        self.override_squad_presets = Some(clamped);
        self.dock_ref_hashes.fill(None);
        self.dock_initial_phys.fill(None);
        self.dock_initialized = false;
        self.dock_init_vis_count = 0;
        self.dock_ocr_costs = [None; MAX_PHYS_DOCK_SLOTS];
        self.dock_ocr_costs_dirty = false;
        self.logical_to_physical_dock.fill(None);
        self.slot_deploy_count.fill(0);
        self.slot_crown_streak.fill(0);
        self.slot_radial_backoff_until_ms.fill(0);
        self.rebuild_squad_and_reach();
        if old_fp != 0 && self.squad_fingerprint != old_fp {
            // 换队/换技能时全量复位（清空 cur_*、prev_*、锚点、漏怪/时长/基线与因果禁手），
            // 杜绝旧队伍残留的 cur_* 在后续 begin_next_trial() 晋升污染新队伍的 prev_*！
            self.reset();
        } else if self.preset.is_some() {
            self.seed_static_tensors();
        }
    }

    /// 注入开局 `t=0` 后台批 OCR 识别到的底部物理卡槽实时费用（`p=0..11`，最右为 0），
    /// 触发下一帧高精度二分图重匹配并自动修正潜能减费或精英阶估算偏差。
    pub fn set_dock_costs(&mut self, phys_costs: [Option<u8>; MAX_PHYS_DOCK_SLOTS]) {
        if phys_costs.iter().any(|c| c.is_some()) {
            self.dock_ocr_costs = phys_costs;
            self.dock_ocr_costs_dirty = true;
        }
    }

    /// 导出当前逻辑槽位到物理底栏下标的紧凑绑定摘要（如 `1,2,3,4,6,7,8,10`）。
    pub fn dock_binding_summary(&self) -> String {
        let model_slots = self.model_version.max_squad_slots();
        let mut parts = Vec::with_capacity(model_slots);
        for k in 0..model_slots {
            if !self.slot_active[k] {
                continue;
            }
            match self.logical_to_physical_dock[k].or(self.dock_initial_phys[k]) {
                Some(p) => parts.push(p.to_string()),
                None => parts.push("-".to_string()),
            }
        }
        if parts.is_empty() {
            "-".to_string()
        } else {
            parts.join(",")
        }
    }

    /// 当前激活的有效干员槽位数（V7/V11 为 `0..=8`，V12 为 `0..=12`）。
    #[inline]
    pub fn active_slot_count(&self) -> usize {
        let model_slots = self.model_version.max_squad_slots();
        self.slot_active[..model_slots]
            .iter()
            .filter(|&&a| a)
            .count()
    }

    /// 返回槽位展示名：若注入了中文干员名则优先返回 `name_zh`，否则回退 `#slot`。
    pub fn slot_display_name(&self, slot: u8) -> String {
        let idx = slot as usize;
        if idx < MAX_SQUAD_SLOTS && self.slot_active[idx] {
            if let Some(op) = self.squad_presets.get(idx) {
                let name = op.name_zh.trim();
                if !name.is_empty() {
                    return name.to_string();
                }
            }
        }
        format!("#{slot}")
    }

    /// 导出 12 槽位中文名表（未命名或空槽为空字符串，供 `CombatSession` 无双锁透传给幽灵覆层）。
    pub fn squad_names(&self) -> [String; MAX_SQUAD_SLOTS] {
        std::array::from_fn(|k| {
            if self.slot_active[k] {
                self.squad_presets
                    .get(k)
                    .map(|op| op.name_zh.trim().to_string())
                    .unwrap_or_default()
            } else {
                String::new()
            }
        })
    }

    /// 兼容旧入口：同时设置子弹时间开关并清除相机回正态。
    #[inline]
    pub fn set_gesture_busy(&mut self, busy: bool) {
        self.in_bullet_time = busy;
        self.camera_settling = false;
    }

    /// 显式拆分设置「手指拖拽子弹时间（`0.2×` 时钟）」与「抬指相机回正期（正常 `1×/2×` 时钟 + 抑制空间差分）」。
    #[inline]
    pub fn set_motion_guards(&mut self, in_bullet_time: bool, camera_settling: bool) {
        self.in_bullet_time = in_bullet_time;
        self.camera_settling = camera_settling;
    }

    /// 暂停恢复时丢弃过期帧间差分基线，避免暂停前后的画面跳变触发虚假运动差分。
    #[inline]
    pub fn on_battle_pause(&mut self) {
        self.has_prev_frame = false;
        self.in_bullet_time = false;
        self.camera_settling = false;
    }

    /// 按明日方舟标准再部署加费规则计算槽位当前有效部署费用：
    /// - 第 1 次（`count == 0`）：`base`
    /// - 第 2 次（`count == 1`）：`base + floor(base / 2)`（如 9→13、10→15、11→16、15→22）
    /// - 第 3 次及以上（`count >= 2`）：`base * 2`
    pub fn effective_deploy_cost(&self, logical_slot: usize) -> f32 {
        let Some(op) = self.squad_presets.get(logical_slot) else {
            return 0.0;
        };
        let count = self.slot_deploy_count.get(logical_slot).copied().unwrap_or(0);
        Self::scaled_cost_for_count(op.cost, count)
    }

    #[inline]
    fn scaled_cost_for_count(base_cost: f32, deploy_count: u8) -> f32 {
        if deploy_count == 0 {
            return base_cost;
        }
        let base = base_cost.max(0.0).round() as u32;
        match deploy_count {
            1 => (base + base / 2) as f32,
            _ => (base * 2) as f32,
        }
    }

    #[inline]
    pub fn detected_speed_x(&self) -> u8 {
        self.detected_speed_x
    }

    #[inline]
    pub fn battle_hud_present(&self) -> bool {
        self.battle_hud_present
    }

    /// 同步当前墙钟时间戳（毫秒），用于 `on_deploy_confirmed` 等费用变更动作记录 `last_dp_mutation_ms`。
    #[inline]
    pub fn set_wall_time_ms(&mut self, now_ms: u64) {
        if now_ms < self.last_frame_ts_ms {
            self.slot_radial_backoff_until_ms.fill(0);
            self.hp_samples = [[None; 4]; MAX_SQUAD_SLOTS];
        }
        self.last_frame_ts_ms = now_ms;
        self.synthetic_wall_ms = now_ms;
    }

    #[inline]
    fn effective_wall_ms(&self) -> u64 {
        if self.last_frame_ts_ms > 0 {
            self.last_frame_ts_ms
        } else {
            self.synthetic_wall_ms
        }
    }

    /// 记录单槽位在 `now_ms` 时刻的已平滑血量样本（零堆分配固定 4 槽滑动窗口，供短窗骤降血线危机门控查询）。
    pub fn record_slot_hp_sample(&mut self, slot: usize, now_ms: u64, hp: f32) {
        if slot >= MAX_SQUAD_SLOTS || !hp.is_finite() {
            return;
        }
        let clamped_hp = hp.clamp(0.0, 1.0);
        let row = &mut self.hp_samples[slot];
        for i in 0..4 {
            if row[i].is_none() {
                row[i] = Some((now_ms, clamped_hp));
                return;
            }
        }
        row[0] = row[1];
        row[1] = row[2];
        row[2] = row[3];
        row[3] = Some((now_ms, clamped_hp));
    }

    /// 计算槽位 `slot` 在最近 `window_ms`（如 600ms）内的最大相对血量跌幅（占最大生命比例 `[0.0, 1.0]`）。
    pub fn max_hp_drop_within_ms(&self, slot: usize, now_ms: u64, window_ms: u64) -> f32 {
        if slot >= MAX_SQUAD_SLOTS {
            return 0.0;
        }
        let row = &self.hp_samples[slot];
        let mut latest: Option<(u64, f32)> = None;
        for sample in row.iter().flatten() {
            if sample.0 <= now_ms && latest.map_or(true, |cur| sample.0 >= cur.0) {
                latest = Some(*sample);
            }
        }
        let Some((t_latest, hp_latest)) = latest else {
            return 0.0;
        };
        if now_ms.saturating_sub(t_latest) > window_ms {
            return 0.0;
        }
        let mut max_prior = hp_latest;
        for &(t, hp) in row.iter().flatten() {
            if t <= t_latest && t_latest.saturating_sub(t) <= window_ms && hp > max_prior {
                max_prior = hp;
            }
        }
        (max_prior - hp_latest).max(0.0)
    }

    /// 记录某槽位轮盘（技能/撤退）闭环视觉探测失误，施加 `backoff_ms`（如 3000ms）退避冷却。
    #[inline]
    pub fn set_radial_miss_backoff(&mut self, logical_slot: u8, now_ms: u64, backoff_ms: u64) {
        let s = logical_slot as usize;
        if s < MAX_SQUAD_SLOTS {
            self.slot_radial_backoff_until_ms[s] = now_ms.saturating_add(backoff_ms);
        }
    }

    /// 查询槽位当前是否处于技能/撤退轮盘失误退避冷却期。
    #[inline]
    pub fn is_radial_in_backoff(&self, logical_slot: usize, now_ms: u64) -> bool {
        logical_slot < MAX_SQUAD_SLOTS && now_ms < self.slot_radial_backoff_until_ms[logical_slot]
    }

    /// 带采图时间戳与跳变防抖的实时战斗 DP OCR 校准入口（修复异步 OCR 旧帧回写与单帧误读）：
    /// - 拒绝非有限值或超出 `[0.0, 99.0]` 的读数；
    /// - 若 `captured_at_ms > 0 && captured_at_ms < last_dp_mutation_ms`，直接丢弃部署/撤退前的陈旧读数；
    /// - 若跳变幅度 `|dp - dp_est| > 15.0`，要求连续 2 次读数误差 `<= 3.0` 才接纳，避免单帧误读污染 `dp_est`。
    pub fn set_ocr_dp_at(&mut self, dp: f32, captured_at_ms: u64) -> bool {
        if !dp.is_finite() || !(0.0..=99.0).contains(&dp) {
            return false;
        }
        if captured_at_ms > 0 && captured_at_ms < self.last_dp_mutation_ms {
            return false;
        }
        if (dp - self.dp_est).abs() > 15.0 {
            if let Some(prev_jump) = self.pending_dp_jump {
                if (dp - prev_jump).abs() <= 3.0 {
                    self.dp_est = dp.clamp(0.0, 99.0);
                    self.pending_vanguard_dp = 0.0;
                    self.pending_dp_jump = None;
                    if captured_at_ms < u64::MAX {
                        self.last_dp_ocr_captured_ms = Some(
                            self.last_dp_ocr_captured_ms
                                .map_or(captured_at_ms, |p| p.max(captured_at_ms)),
                        );
                    }
                    return true;
                }
            }
            self.pending_dp_jump = Some(dp);
            return false;
        }
        self.dp_est = dp.clamp(0.0, 99.0);
        self.pending_vanguard_dp = 0.0;
        self.pending_dp_jump = None;
        if captured_at_ms < u64::MAX {
            self.last_dp_ocr_captured_ms = Some(
                self.last_dp_ocr_captured_ms
                    .map_or(captured_at_ms, |p| p.max(captured_at_ms)),
            );
        }
        true
    }

    /// 注入同帧打包 OCR 读到的战斗顶栏击杀/总数与剩余目标生命点（含 2 帧单调非增漏怪防抖）。
    pub fn set_ocr_hud_at(
        &mut self,
        kills: Option<u32>,
        total_enemies: Option<u32>,
        life: Option<u32>,
        _captured_at_ms: u64,
    ) {
        // 1) 更新击杀数/总敌数：总敌数锁定合理上界，击杀数单调非减防单帧误识回退
        if let Some(tot) = total_enemies {
            if tot > 0 && tot <= 999 {
                let kills_valid = kills.map_or(true, |k| k <= tot);
                if kills_valid && (self.ocr_total_enemies == 0 || tot == self.ocr_total_enemies) {
                    self.ocr_total_enemies = tot;
                }
            }
        }
        if let Some(k) = kills {
            let cap = if self.ocr_total_enemies > 0 {
                self.ocr_total_enemies
            } else {
                999
            };
            if k <= cap && k >= self.ocr_kills {
                self.ocr_kills = k;
            }
        }

        // 2) 2 帧单调非增防抖检测漏怪：仅当连续 2 次读数均 < confirmed_life 且非递增才确认扣血并推送 EV_LEAK
        if let Some(ocr_life) = life {
            if ocr_life > self.max_life {
                return;
            }
            if ocr_life >= self.confirmed_life {
                self.pending_life_drop = None;
                return;
            }
            match self.pending_life_drop {
                Some((prev_life, streak)) if ocr_life <= prev_life => {
                    let next_streak = streak.saturating_add(1);
                    if next_streak >= 2 {
                        let drop_amt = self.confirmed_life.saturating_sub(ocr_life);
                        self.confirmed_life = ocr_life;
                        self.confirmed_leaks = self.confirmed_leaks.saturating_add(drop_amt);
                        self.pending_life_drop = None;
                        self.push_leak_event(drop_amt);
                    } else {
                        self.pending_life_drop = Some((ocr_life, next_streak));
                    }
                }
                _ => {
                    // 首次掉血或读数较上一次暂存回弹（非单调）：重新从 streak=1 开始计数
                    self.pending_life_drop = Some((ocr_life, 1));
                }
            }
        }
    }

    /// 战斗离战结算钩子：
    /// - 若战败且存在未防抖掉血/剩余生命>0/尚未记录任何漏怪，或存在未通过 2 帧防抖的临终扣血，
    ///   且本局尚未刷过合成漏怪，则向 `cur_leak_corridor` 与 `visual_events` 刷入 1 次合成漏怪；
    /// - 幂等保护 `exit_synthetic_leak_flushed` 杜绝黑屏退场 + 延迟结算页二次调用重复计漏；
    /// - 记录 `last_trial_won`，并返回是否可确认为无漏怪三星通关（`confirmed_three_star`）。
    pub fn on_battle_exit(&mut self, battle_won: bool, battle_failed: bool) -> bool {
        let had_pending_drop = self.pending_life_drop.is_some();
        let need_synthetic_leak = !self.exit_synthetic_leak_flushed
            && ((battle_failed
                && (had_pending_drop || self.confirmed_life > 0 || self.confirmed_leaks == 0))
                || (had_pending_drop && (!battle_won || self.confirmed_leaks == 0)));
        if need_synthetic_leak {
            self.exit_synthetic_leak_flushed = true;
            self.confirmed_leaks = self.confirmed_leaks.saturating_add(1);
            self.confirmed_life = self.confirmed_life.saturating_sub(1);
            self.push_leak_event(1);
        }
        self.pending_life_drop = None;
        self.last_trial_won = battle_won && !battle_failed;
        self.last_trial_won && self.confirmed_leaks == 0 && !had_pending_drop
    }

    /// 将确认漏怪归因到距离最近检出敌人最近的蓝门 `tile_end`（无最近敌人时回退首个蓝门）并写入事件银行与 V13 漏怪走廊快照。
    fn push_leak_event(&mut self, drop_amt: u32) {
        if self.first_leak_t_s.is_none() {
            self.first_leak_t_s = Some(self.elapsed_s);
        }
        let (leak_r, leak_c) = self.resolve_leak_tile();
        // 同步更新 V13 `cur_leak_corridor`（高斯 `exp(-d²/2)`，`d² <= 4`，上限 2.0，对齐 `sim_worker_v13.mjs:1214-1226`）
        if let Some(fields) = &self.static_fields {
            let h = fields.rows as isize;
            let w = fields.cols as isize;
            let lr = leak_r as isize;
            let lc = leak_c as isize;
            for dr in -2..=2isize {
                let nr = lr + dr;
                if nr < 0 || nr >= h {
                    continue;
                }
                for dc in -2..=2isize {
                    let nc = lc + dc;
                    if nc < 0 || nc >= w {
                        continue;
                    }
                    let d2 = dr * dr + dc * dc;
                    if d2 <= 4 {
                        let tid = (nr as usize) * V7_GRID_W_PAD + (nc as usize);
                        let g = (-(d2 as f32) * 0.5).exp();
                        self.cur_leak_corridor[tid] = (self.cur_leak_corridor[tid] + g).min(2.0);
                    }
                }
            }
        }
        if self.visual_events.len() >= V7_EVENTS_MAX {
            return;
        }
        let weight = (drop_amt.max(1) as f32 * 2.0).clamp(2.0, 3.0);
        self.visual_events.push(VisualEvent {
            ev_type: EV_LEAK,
            t_sec: self.elapsed_s,
            r: leak_r,
            c: leak_c,
            is_fly: 0.0,
            weight,
            from_prev_trial: false,
        });
    }

    /// 优先选择距离最近已知敌人曼哈顿距离最短的 `tile_end`；无敌人记录时回退首个 `tile_end`。
    fn resolve_leak_tile(&self) -> TileCoord {
        let Some(fields) = &self.static_fields else {
            return (0, 0);
        };
        let mut first_end: Option<TileCoord> = None;
        let mut best: Option<(u32, TileCoord)> = None;
        for t in &fields.tiles_v7 {
            if !t.is_end() {
                continue;
            }
            let coord = (t.row, t.col);
            if first_end.is_none() {
                first_end = Some(coord);
            }
            if let Some((er, ec)) = self.last_enemy_tile {
                let d = t.row.abs_diff(er) as u32 + t.col.abs_diff(ec) as u32;
                if best.map_or(true, |(bd, _)| d < bd) {
                    best = Some((d, coord));
                }
            }
        }
        best.map(|(_, c)| c).or(first_end).unwrap_or((0, 0))
    }

    /// 向后兼容的实时 DP OCR 校准入口（无采图时间戳过滤，保留 `>15` 单帧跳变防抖）。
    pub fn set_ocr_dp(&mut self, dp: f32) -> bool {
        self.set_ocr_dp_at(dp, u64::MAX)
    }

    /// 构造空槽位惰性占位先验（仅用于保持内部数组定长 8，静态特征与动作掩码全 0）。
    fn inactive_slot_placeholder() -> SquadSlotPreset {
        let mut p = SquadSlotPreset::standard_8op_defaults()[0].clone();
        p.role = "empty".into();
        p.cost = 99.0;
        p.is_melee = false;
        p.is_ranged = false;
        p.is_vanguard = false;
        p.is_dp_generator = false;
        p.is_manual = false;
        p.range_offsets.clear();
        p.skill_range_offsets = None;
        p.skill_range_all = false;
        p.op_id.clear();
        p.name_zh.clear();
        p.portrait_dhash = None;
        p.skill_verified = true;
        p
    }

    /// 根据当前 `override_squad_presets`（优先）或关卡 `squad_defaults` 重建静态特征、V12 `range_grid` 与 4 向射程表。
    fn rebuild_squad_and_reach(&mut self) {
        let model_slots = self.model_version.max_squad_slots();
        self.static_squad_feats = [[0.0; OP_STATIC_DIM]; MAX_SQUAD_SLOTS];
        self.static_v11_squad_feats = [[0.0; V11_OP_STATIC_DIM]; MAX_SQUAD_SLOTS];
        self.static_v12_squad_feats = [[0.0; V12_OP_STATIC_DIM]; MAX_SQUAD_SLOTS];
        self.static_v12_range_grids = [[0u8; V12_RANGE_SIZE]; MAX_SQUAD_SLOTS];
        self.slot_active = [false; MAX_SQUAD_SLOTS];

        let mut squad_presets = Vec::with_capacity(MAX_SQUAD_SLOTS);
        if let Some(ref ov) = self.override_squad_presets {
            let k_active = ov.len().min(model_slots);
            for k in 0..MAX_SQUAD_SLOTS {
                if k < k_active {
                    let op = ov[k].clone();
                    self.slot_active[k] = true;
                    self.static_squad_feats[k] = op.to_v7_static_feats();
                    self.static_v11_squad_feats[k] = op.to_v11_static_feats();
                    self.static_v12_squad_feats[k] = op.to_v12_static_feats();
                    self.static_v12_range_grids[k] = op.to_v12_range_grid();
                    squad_presets.push(op);
                } else {
                    // 空槽位显式全零特征与全零射程栅格，避免把幽灵先验喂给策略模型
                    squad_presets.push(Self::inactive_slot_placeholder());
                }
            }
        } else {
            let mut defaults = SquadSlotPreset::standard_8op_defaults();
            let stage_defaults = self.preset.as_ref().map(|p| p.squad_defaults.as_slice());
            let default_active = match stage_defaults {
                Some(sd) if !sd.is_empty() => {
                    if matches!(
                        self.model_version,
                        CombatModelVersion::V12 | CombatModelVersion::V13
                    ) {
                        sd.len().min(model_slots)
                    } else {
                        V7_SQUAD_SLOTS
                    }
                }
                _ => V7_SQUAD_SLOTS,
            };
            for k in 0..MAX_SQUAD_SLOTS {
                if k < default_active {
                    let op = stage_defaults
                        .and_then(|s| s.get(k))
                        .cloned()
                        .unwrap_or_else(|| {
                            if !defaults.is_empty() {
                                defaults.remove(0)
                            } else {
                                Self::inactive_slot_placeholder()
                            }
                        });
                    self.slot_active[k] = true;
                    self.static_squad_feats[k] = op.to_v7_static_feats();
                    self.static_v11_squad_feats[k] = op.to_v11_static_feats();
                    self.static_v12_squad_feats[k] = op.to_v12_static_feats();
                    self.static_v12_range_grids[k] = op.to_v12_range_grid();
                    squad_presets.push(op);
                } else {
                    squad_presets.push(Self::inactive_slot_placeholder());
                }
            }
        }

        self.squad_presets = squad_presets;
        self.squad_fingerprint = self.compute_squad_fingerprint();
        self.rebuild_reach_only();
    }

    /// 按当前地形路径/咽喉缓存重建全部 12 槽位的 4 向射程覆盖表（不改动 `squad_presets` 与 OCR 修正费用）。
    fn rebuild_reach_only(&mut self) {
        let mut op_reach = Vec::with_capacity(MAX_SQUAD_SLOTS);
        if let Some(fields) = &self.static_fields {
            let h = fields.rows as usize;
            let w = fields.cols as usize;
            let rotate_offsets = |r: usize, c: usize, d: usize, offsets: &[[i8; 2]]| -> Vec<u16> {
                let mut keys = Vec::with_capacity(offsets.len().max(1));
                for &[dx, dy] in offsets {
                    // 面向 RIGHT=[dx,dy] 逆时针旋转至 V7/V11/V12 四向：0=UP(+r), 1=RIGHT(+c), 2=DOWN(-r), 3=LEFT(-c)
                    let (dr, dc): (isize, isize) = match d {
                        0 => (dx as isize, -(dy as isize)),
                        1 => (dy as isize, dx as isize),
                        2 => (-(dx as isize), dy as isize),
                        _ => (-(dy as isize), -(dx as isize)),
                    };
                    let rr = r as isize + dr;
                    let cc = c as isize + dc;
                    if rr >= 0 && rr < h as isize && cc >= 0 && cc < w as isize {
                        keys.push(((rr as usize) * V7_GRID_W_PAD + (cc as usize)) as u16);
                    }
                }
                keys
            };

            for (k, op) in self.squad_presets.iter().enumerate() {
                let mut per_tile =
                    vec![std::array::from_fn(|_| ReachEntry::default()); V7_TILES_PAD];
                if !self.slot_active[k] {
                    op_reach.push(per_tile);
                    continue;
                }
                for r in 0..h {
                    for c in 0..w {
                        let p_idx = r * V7_GRID_W_PAD + c;
                        for d in 0..V7_DIRS {
                            let pad_keys = rotate_offsets(r, c, d, &op.range_offsets);
                            let mut path_cov = 0.0f32;
                            let mut melee_tile_cov = 0.0f32;

                            for &pk_u16 in &pad_keys {
                                let pk = pk_u16 as usize;
                                if !op.is_heal_pure {
                                    let p_val = if op.can_hit_air {
                                        self.static_ground_path[pk] + self.static_air_path[pk]
                                    } else {
                                        self.static_ground_path[pk]
                                    };
                                    path_cov += p_val;
                                }
                                if self.static_ch0_6[1 * V7_TILES_PAD + pk] > 0.5
                                    && self.static_ground_path[pk] > 0.0
                                {
                                    melee_tile_cov += 1.0;
                                }
                            }

                            // 执旗手降权，与 obs_encoder_v7/v11/v12 保持一致，避免先锋抢占前排输出格
                            let scaled_path = if op.is_heal_pure {
                                0.0
                            } else if op.drops_block_on_skill {
                                (path_cov / 8.0) * 0.15
                            } else {
                                path_cov / 8.0
                            }
                            .min(3.5);
                            let melee_cov = (melee_tile_cov / 4.0).min(1.0);

                            // V11/V12 技能射程与并集覆盖预计算
                            let (skill_pad_keys, skill_path_cov, skill_melee_cov) =
                                if let Some(sr) = &op.skill_range_offsets {
                                    let skeys = rotate_offsets(r, c, d, sr);
                                    let mut sp_cov = 0.0f32;
                                    let mut sm_cov = 0.0f32;
                                    for &pk_u16 in &skeys {
                                        let pk = pk_u16 as usize;
                                        if !op.is_heal_pure {
                                            let p_val = if op.can_hit_air {
                                                self.static_ground_path[pk]
                                                    + self.static_air_path[pk]
                                            } else {
                                                self.static_ground_path[pk]
                                            };
                                            sp_cov += p_val;
                                        }
                                        if self.static_ch0_6[1 * V7_TILES_PAD + pk] > 0.5
                                            && self.static_ground_path[pk] > 0.0
                                        {
                                            sm_cov += 1.0;
                                        }
                                    }
                                    let scaled_sp = if op.is_heal_pure {
                                        0.0
                                    } else if op.skill_range_all {
                                        1.0
                                    } else if op.drops_block_on_skill {
                                        ((sp_cov / 8.0) * 0.15).min(3.5)
                                    } else {
                                        (sp_cov / 8.0).min(3.5)
                                    };
                                    (skeys, scaled_sp, (sm_cov / 4.0).min(1.0))
                                } else {
                                    let sp = if !op.is_heal_pure && op.skill_range_all {
                                        1.0
                                    } else {
                                        scaled_path
                                    };
                                    (Vec::new(), sp, melee_cov)
                                };

                            let mut union_pad_keys =
                                Vec::with_capacity(pad_keys.len() + skill_pad_keys.len());
                            union_pad_keys.extend_from_slice(&pad_keys);
                            for &sk in &skill_pad_keys {
                                if !union_pad_keys.contains(&sk) {
                                    union_pad_keys.push(sk);
                                }
                            }

                            let exact_air_path_cov = if !op.is_heal_pure
                                && op.can_hit_air
                                && self.total_air_mass > 1e-6
                            {
                                if op.skill_range_all {
                                    1.0
                                } else {
                                    let mass: f32 = union_pad_keys
                                        .iter()
                                        .map(|&pk| self.static_air_path[pk as usize])
                                        .sum();
                                    (mass / self.total_air_mass).clamp(0.0, 1.0)
                                }
                            } else {
                                0.0
                            };

                            let choke_cov = if self.total_choke_mass > 1e-6 {
                                if op.skill_range_all {
                                    1.0
                                } else {
                                    let mass: f32 = union_pad_keys
                                        .iter()
                                        .map(|&pk| self.static_choke_mask[pk as usize])
                                        .sum();
                                    (mass / self.total_choke_mass.clamp(1.0, 4.0)).clamp(0.0, 1.0)
                                }
                            } else {
                                0.0
                            };

                            per_tile[p_idx][d] = ReachEntry {
                                pad_keys,
                                skill_pad_keys,
                                union_pad_keys,
                                path_cov: scaled_path,
                                melee_tile_cov: melee_cov,
                                skill_path_cov,
                                skill_melee_cov,
                                exact_air_path_cov,
                                choke_cov,
                                skill_range_all: op.skill_range_all,
                            };
                        }
                    }
                }
                op_reach.push(per_tile);
            }
        }

        self.op_reach = op_reach;
    }

    /// 当 CombatVision `ch5` 防抖路障位图变化时，懒重算动态 BFS 距离/路径/咽喉/成对偏置并屏蔽路障格部署与通行。
    fn apply_roadblock_mask(&mut self, new_mask: [u64; 3]) {
        self.roadblock_mask = new_mask;
        let Some(fields) = &self.static_fields else {
            return;
        };
        let dyn_bfs = fields.recompute_bfs_with_roadblocks(&new_mask);
        let h = fields.rows as usize;
        let w = fields.cols as usize;
        self.total_choke_mass = 0.0;

        for r in 0..h {
            for c in 0..w {
                let s_idx = r * w + c;
                let p_idx = r * V7_GRID_W_PAD + c;
                let t = &fields.tiles_v7[s_idx];
                let blocked = is_tile_in_bitmask(&new_mask, p_idx);

                self.static_ch0_6[1 * V7_TILES_PAD + p_idx] =
                    if !blocked && t.buildable.allows_melee() {
                        1.0
                    } else {
                        0.0
                    };
                self.static_ch0_6[2 * V7_TILES_PAD + p_idx] =
                    if !blocked && t.buildable.allows_ranged() {
                        1.0
                    } else {
                        0.0
                    };
                self.static_ch0_6[5 * V7_TILES_PAD + p_idx] = dyn_bfs.ground_path_mask[s_idx];
                self.static_ch0_6[6 * V7_TILES_PAD + p_idx] = dyn_bfs.dist_field[s_idx];

                self.static_walkable_ground[p_idx] = dyn_bfs.walkable[s_idx];
                self.static_ground_path[p_idx] = dyn_bfs.ground_path_mask[s_idx];
                self.static_choke_mask[p_idx] = dyn_bfs.choke_mask[s_idx];
                self.static_dist_raw[p_idx] = dyn_bfs.dist_to_goal[s_idx];
                let decay = URGENCY_ETA.powf(dyn_bfs.dist_to_goal[s_idx]);
                self.static_urg_decay_ground[p_idx] = dyn_bfs.ground_path_mask[s_idx] * decay;
                self.static_urg_decay_both[p_idx] =
                    (dyn_bfs.ground_path_mask[s_idx] + self.static_air_path[p_idx]) * decay;
                self.total_choke_mass += dyn_bfs.choke_mask[s_idx];
            }
        }

        if dyn_bfs.pair_bias_pad.len() == self.v11_batch.pair_bias.len() {
            self.v11_batch
                .pair_bias
                .copy_from_slice(&dyn_bfs.pair_bias_pad);
        }
        if dyn_bfs.pair_bias_pad.len() == self.v12_batch.pair_bias.len() {
            self.v12_batch
                .pair_bias
                .copy_from_slice(&dyn_bfs.pair_bias_pad);
        }
        // 无显式 `ri` 时同步用更新后的动态路障 BFS 走廊刷新 V13 `coarseBfsRouteIntel6Ch`
        if !self.has_explicit_route_intel {
            if let Some(fields) = &self.static_fields {
                self.static_route_intel = build_coarse_bfs_route_intel_6ch(
                    h,
                    w,
                    &dyn_bfs.ground_path_mask,
                    &fields.air_path_mask,
                    &self.stage_preview_v12,
                );
            }
        }
        self.rebuild_reach_only();
    }

    /// 刷新顶栏战斗 HUD 存在性与 `1×/2×` 倍速探针（子弹时间或相机回正期跳过倍速采样，3 帧防抖防闪烁）。
    pub(crate) fn update_hud_and_speed_probes(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        layout: &ScreenLayout,
    ) {
        self.battle_hud_present = probe_battle_hud(rgba, width, height, stride_bytes, layout);
        if !self.in_bullet_time && !self.camera_settling {
            if let Some(raw_spd) = probe_battle_speed(rgba, width, height, stride_bytes, layout) {
                if raw_spd == self.speed_candidate {
                    self.speed_streak = self.speed_streak.saturating_add(1);
                } else {
                    self.speed_candidate = raw_spd;
                    self.speed_streak = 1;
                }
                if self.speed_streak >= 3 {
                    self.detected_speed_x = self.speed_candidate;
                }
            }
        }
    }

    /// 解析并加载关卡预设：一次性预计算静态网格通道 (`0..6`, `26..28`)、8 槽位射程表与初始 `dir_bias_f32`。
    /// 若已通过 `set_squad_presets` 注入真实编队，则自动保留并仅按新地图重算 4 向射程表。
    pub fn load_stage_preset(&mut self, json: &str) -> Result<StageSummary, CombatError> {
        let preset = StagePreset::from_json(json)?;
        let summary = preset.summary();
        let fields = preset.precompute_static_fields();

        // 1) 填充静态网格通道 ch0..6 与 ch26..28（映射到固定 10×14 画布左上角 0..H × 0..W）
        self.static_ch0_6.fill(0.0);
        self.static_is_highland.fill(0.0);
        self.static_walkable_ground.fill(false);
        self.static_is_start_fly.fill(0.0);
        self.static_air_path.fill(0.0);
        self.static_ground_path.fill(0.0);
        self.static_choke_mask.fill(0.0);
        self.static_dist_raw.fill(0.0);
        self.static_urg_decay_ground.fill(0.0);
        self.static_urg_decay_both.fill(0.0);
        self.total_air_mass = 0.0;
        self.total_choke_mass = 0.0;
        self.avg_def_norm = preset.avg_def_norm_or_default();
        self.avg_res_norm = preset.avg_res_norm_or_default();
        self.stage_preview = fields.stage_preview;
        self.stage_preview_v12 = fields.stage_preview_v12;
        self.static_route_intel = fields.static_route_intel;
        self.has_explicit_route_intel = fields.has_explicit_route_intel;
        self.roadblock_hist.fill(0);
        self.roadblock_clear_streak.fill(0);
        self.roadblock_mask = [0; 3];

        let h = fields.rows as usize;
        let w = fields.cols as usize;
        for r in 0..h {
            for c in 0..w {
                let s_idx = r * w + c;
                let p_idx = r * V7_GRID_W_PAD + c;
                let t = &fields.tiles_v7[s_idx];

                self.static_ch0_6[0 * V7_TILES_PAD + p_idx] = 1.0;
                self.static_ch0_6[1 * V7_TILES_PAD + p_idx] =
                    if t.buildable.allows_melee() { 1.0 } else { 0.0 };
                self.static_ch0_6[2 * V7_TILES_PAD + p_idx] =
                    if t.buildable.allows_ranged() { 1.0 } else { 0.0 };
                self.static_ch0_6[3 * V7_TILES_PAD + p_idx] = if t.is_start() { 1.0 } else { 0.0 };
                self.static_ch0_6[4 * V7_TILES_PAD + p_idx] = if t.is_end() { 1.0 } else { 0.0 };
                self.static_ch0_6[5 * V7_TILES_PAD + p_idx] = fields.ground_path_mask[s_idx];
                self.static_ch0_6[6 * V7_TILES_PAD + p_idx] = fields.dist_field[s_idx];

                self.static_is_highland[p_idx] = if t.height > 0 { 1.0 } else { 0.0 };
                self.static_walkable_ground[p_idx] = t.is_walkable_ground();
                self.static_is_start_fly[p_idx] = if t.is_fly_start() { 1.0 } else { 0.0 };
                self.static_air_path[p_idx] = fields.air_path_mask[s_idx];
                self.static_ground_path[p_idx] = fields.ground_path_mask[s_idx];
                self.static_choke_mask[p_idx] = fields.choke_mask[s_idx];
                self.static_dist_raw[p_idx] = fields.dist_to_goal[s_idx];
                let decay = URGENCY_ETA.powf(fields.dist_to_goal[s_idx]);
                self.static_urg_decay_ground[p_idx] = fields.ground_path_mask[s_idx] * decay;
                self.static_urg_decay_both[p_idx] =
                    (fields.ground_path_mask[s_idx] + fields.air_path_mask[s_idx]) * decay;

                self.total_air_mass += fields.air_path_mask[s_idx];
                self.total_choke_mass += fields.choke_mask[s_idx];
            }
        }

        self.preset = Some(preset);
        self.static_fields = Some(fields);
        self.cached_proj = None;
        self.cached_active_rect = (0, 0, 0, 0);

        // 2) 构建 8 槽位静态特征与新地图 4 向射程表（保留 override_squad_presets）
        self.rebuild_squad_and_reach();

        // 3) 重置时序状态并写入静态 grid + 静态 dir_bias 初值
        self.reset();
        self.seed_static_tensors();

        Ok(summary)
    }

    /// 返回当前帧「逻辑槽位 -> 物理卡槽下标」映射，供规划器拖拽真实右移后的卡片。
    #[inline]
    pub fn logical_to_physical_dock(&self) -> [Option<u8>; MAX_SQUAD_SLOTS] {
        self.logical_to_physical_dock
    }

    /// 返回当前估计器诊断快照。
    #[inline]
    pub fn stats(&self) -> EstimatorStats {
        let prev_trial_events = self
            .visual_events
            .iter()
            .filter(|e| e.from_prev_trial)
            .count() as u32;
        EstimatorStats {
            dp_est: self.dp_est,
            dock_remap_hits: self.dock_remap_hits,
            detected_dock_count: self.detected_dock_count,
            active_enemies: self.last_active_enemies,
            skill_ready_tiles: self.last_skill_ready_tiles,
            visual_event_count: self.visual_events.len() as u32,
            prev_trial_events,
            active_roadblocks: self.active_roadblock_count(),
            cv2_boss_tiles: self.last_cv2_boss_count,
        }
    }

    /// 闭环部署确认探针：目标地块出现青蓝友方血条或 CombatVision `ch3 >= 0.55`，
    /// 或该逻辑槽位离栏且目标格相对空地基线发生明显前景变化。
    pub fn probe_deploy_confirmed(&self, logical_slot: u8, row: u8, col: u8) -> bool {
        let Some(fields) = &self.static_fields else {
            return false;
        };
        if row >= fields.rows || col >= fields.cols {
            return false;
        }
        let p_idx = (row as usize) * V7_GRID_W_PAD + (col as usize);
        let tile_has_ally = self.last_tile_cyan_hits[p_idx] >= 1
            || (self.last_cv2_active && self.last_cv2_ally[p_idx] >= 0.55);
        let slot_left_dock = (logical_slot as usize) < MAX_SQUAD_SLOTS
            && self.dock_ref_hashes[logical_slot as usize].is_some()
            && self.logical_to_physical_dock[logical_slot as usize].is_none();
        let tile_changed = self.baseline_valid[p_idx] && self.last_tile_bg_diff[p_idx] >= 0.14;
        tile_has_ally || (slot_left_dock && tile_changed)
    }

    /// 干员阵亡探针：CV2 激活时以 `cv2_ally < 0.25 && cyan_hits == 0` 保护防止误摘除；无 CV2 时回退空地基线差分。
    pub fn is_tile_visually_empty(&self, row: u8, col: u8) -> bool {
        let Some(fields) = &self.static_fields else {
            return false;
        };
        if row >= fields.rows || col >= fields.cols {
            return false;
        }
        let p_idx = (row as usize) * V7_GRID_W_PAD + (col as usize);
        if self.last_cv2_active {
            return self.last_cv2_ally[p_idx] < 0.25 && self.last_tile_cyan_hits[p_idx] == 0;
        }
        self.baseline_valid[p_idx]
            && self.last_tile_cyan_hits[p_idx] == 0
            && self.last_tile_bg_diff[p_idx] < 0.12
    }

    /// 确认部署后更新再部署次数，并仅在未收到抬指后（`>= deploy_lift_ms`）OCR 读数时才扣减有效部署费用，
    /// 彻底杜绝「post-lift OCR 已读到扣费后 DP + 视觉确认再扣一次」的双重扣费竞态。
    pub fn on_deploy_confirmed_at(&mut self, logical_slot: u8, deploy_lift_ms: u64) {
        let s = logical_slot as usize;
        if s < MAX_SQUAD_SLOTS && s < self.squad_presets.len() {
            let eff_cost = self.effective_deploy_cost(s);
            let ocr_already_post_lift = self
                .last_dp_ocr_captured_ms
                .is_some_and(|ocr_ms| ocr_ms >= deploy_lift_ms);
            if !ocr_already_post_lift {
                self.dp_est = (self.dp_est - eff_cost).max(0.0);
            }
            self.slot_deploy_count[s] = self.slot_deploy_count[s].saturating_add(1);
        }
        self.last_dp_mutation_ms = self.last_dp_mutation_ms.max(deploy_lift_ms);
        self.pending_dp_jump = None;
        if s < MAX_SQUAD_SLOTS {
            self.slot_retreat_or_death_s[s] = None;
            self.slot_hp_ring[s].reset();
            self.slot_hp_ring_tile[s] = None;
            self.prev_slot_hp[s] = None;
            self.hp_samples[s] = [None; 4];
            self.slot_last_ranged_hit_s[s] = None;
            self.slot_crown_streak[s] = 0;
            self.slot_radial_backoff_until_ms[s] = 0;
        }
    }

    /// 兼容旧入口：使用当前帧墙钟时间戳执行部署确认扣费与再部署计数递增。
    pub fn on_deploy_confirmed(&mut self, logical_slot: u8) {
        self.on_deploy_confirmed_at(logical_slot, self.last_frame_ts_ms);
    }

    /// 撤退干员后按方舟规则返还当次部署费用的 50%（向下取整），并记录撤退时间戳供 V11/V12 `redeploy_rem_norm` 追踪。
    pub fn on_retreat_confirmed(&mut self, logical_slot: u8) {
        let s = logical_slot as usize;
        if let Some(op) = self.squad_presets.get(s) {
            let prev_count = self
                .slot_deploy_count
                .get(s)
                .copied()
                .unwrap_or(0)
                .saturating_sub(1);
            let paid_cost = Self::scaled_cost_for_count(op.cost, prev_count);
            self.dp_est = (self.dp_est + (paid_cost * 0.5).floor()).min(99.0);
        }
        self.last_dp_mutation_ms = self.last_dp_mutation_ms.max(self.last_frame_ts_ms);
        self.pending_dp_jump = None;
        if s < MAX_SQUAD_SLOTS {
            self.slot_retreat_or_death_s[s] = Some(self.elapsed_s);
            self.slot_hp_ring[s].reset();
            self.slot_hp_ring_tile[s] = None;
            self.prev_slot_hp[s] = None;
            self.hp_samples[s] = [None; 4];
            self.slot_last_ranged_hit_s[s] = None;
            self.slot_crown_streak[s] = 0;
            self.slot_radial_backoff_until_ms[s] = 0;
        }
    }

    /// 手动开启技能时，若为回费先锋则注入平滑回费池（避免漏算先锋产费导致误判缺费）。
    pub fn on_skill_on(&mut self, logical_slot: u8) {
        let s = logical_slot as usize;
        if let Some(op) = self.squad_presets.get(s) {
            if op.is_dp_generator {
                self.pending_vanguard_dp = (self.pending_vanguard_dp + 10.0).min(24.0);
                self.last_dp_mutation_ms = self.last_dp_mutation_ms.max(self.last_frame_ts_ms);
                self.pending_dp_jump = None;
            }
        }
        if s < MAX_SQUAD_SLOTS {
            self.slot_crown_streak[s] = 0;
        }
    }

    /// 记录干员部署落点至 V13 本试次部署结果图（`cur_deploy_outcome_map[p_idx] = +1.0`，对齐 `sim_worker_v13.mjs:1094`）。
    pub fn record_deploy_tile(&mut self, row: u8, col: u8) {
        if let Some(fields) = &self.static_fields {
            if row < fields.rows && col < fields.cols {
                let p_idx = (row as usize) * V7_GRID_W_PAD + (col as usize);
                self.cur_deploy_outcome_map[p_idx] = 1.0;
            }
        }
    }

    /// 记录友方干员阵亡事件到事件银行与 V13 阵亡热力/部署结果图（供同局与跨试次 Try-2 记忆）。
    pub fn record_op_died(&mut self, row: u8, col: u8) {
        self.op_deaths_count = self.op_deaths_count.saturating_add(1);
        for s in 0..MAX_SQUAD_SLOTS {
            if let Some(u) = self.deployed_slots_obs[s] {
                if u.row == row && u.col == col {
                    self.slot_retreat_or_death_s[s] = Some(self.elapsed_s);
                    self.slot_hp_ring[s].reset();
                    self.slot_hp_ring_tile[s] = None;
                    self.prev_slot_hp[s] = None;
                    self.hp_samples[s] = [None; 4];
                    self.slot_last_ranged_hit_s[s] = None;
                    self.op_perf_died[s] = true;
                }
            }
        }
        // 同步更新 V13 `cur_deploy_outcome_map`（-1.0）与 `cur_ally_death_map`（中心 +1.0、8 邻域 +0.4，上限 2.0，对齐 `sim_worker_v13.mjs:1182-1196`）
        if let Some(fields) = &self.static_fields {
            let h = fields.rows as isize;
            let w = fields.cols as isize;
            let rr = row as isize;
            let cc = col as isize;
            if rr >= 0 && rr < h && cc >= 0 && cc < w {
                let d_idx = (rr as usize) * V7_GRID_W_PAD + (cc as usize);
                self.cur_deploy_outcome_map[d_idx] = -1.0;
                for dr in -1..=1isize {
                    let nr = rr + dr;
                    if nr < 0 || nr >= h {
                        continue;
                    }
                    for dc in -1..=1isize {
                        let nc = cc + dc;
                        if nc < 0 || nc >= w {
                            continue;
                        }
                        let k = if dr == 0 && dc == 0 { 1.0 } else { 0.4 };
                        let tid = (nr as usize) * V7_GRID_W_PAD + (nc as usize);
                        self.cur_ally_death_map[tid] = (self.cur_ally_death_map[tid] + k).min(2.0);
                    }
                }
            }
        }
        if self.visual_events.len() < V7_EVENTS_MAX {
            self.visual_events.push(VisualEvent {
                ev_type: EV_OP_DIED,
                t_sec: self.elapsed_s,
                r: row,
                c: col,
                is_fly: 0.0,
                weight: 2.5,
                from_prev_trial: false,
            });
        }
    }

    /// 带显式槽位号的阵亡记录入口（确保 V11/V12 再部署倒计时精确绑定到阵亡干员槽位）。
    pub fn record_op_died_slot(&mut self, logical_slot: u8, row: u8, col: u8) {
        let s = logical_slot as usize;
        if s < MAX_SQUAD_SLOTS {
            self.slot_retreat_or_death_s[s] = Some(self.elapsed_s);
            self.slot_hp_ring[s].reset();
            self.slot_hp_ring_tile[s] = None;
            self.prev_slot_hp[s] = None;
            self.hp_samples[s] = [None; 4];
            self.slot_last_ranged_hit_s[s] = None;
            self.slot_crown_streak[s] = 0;
            self.slot_radial_backoff_until_ms[s] = 0;
            self.op_perf_died[s] = true;
        }
        self.record_op_died(row, col);
    }

    /// 重置时序视觉基线与动态观测；`clear_events == false` 时默认按跨试次切换晋升 `cur_* -> prev_*` 并递增 `trial_idx`。
    pub fn reset_for_trial(&mut self, clear_events: bool) {
        self.reset_for_trial_mode(clear_events, !clear_events);
    }

    /// 区分「全量清空（`clear_events=true`）」「跨试次切换（`clear_events=false, promote_trial=true`）」
    /// 与「试次内重同步（`clear_events=false, promote_trial=false`）」的统一重置入口：
    /// - 试次内重同步（锁屏/切后台/面板展开恢复）仅清空视觉基线、在途差分与动态探测，
    ///   严禁覆盖上一试次的 `prev_*`/`glob[13..15]` 或重复递增 `trial_idx`！
    pub fn reset_for_trial_mode(&mut self, clear_events: bool, promote_trial: bool) {
        let ended_at = self.elapsed_s;
        let ended_leaks = self.confirmed_leaks;
        let ended_op_deaths = self.op_deaths_count;
        let ended_first_leak_t_s = self.first_leak_t_s;
        let ended_max_life = self.max_life.max(1);
        let ended_kills_ratio = if self.ocr_total_enemies > 0 {
            (self.ocr_kills as f32 / self.ocr_total_enemies as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let ended_won = self.last_trial_won;
        let ended_had_frames = self.baseline_frames > 0;
        self.empty_tile_baseline.fill([0.0; 3]);
        self.baseline_valid.fill(false);
        self.baseline_frames = 0;
        self.prev_tile_rgb.fill([0.0; 3]);
        self.last_tile_bg_diff.fill(0.0);
        self.last_tile_cyan_hits.fill(0);
        self.last_cv2_active = false;
        self.last_cv2_ally.fill(0.0);
        self.last_cv2_boss_tile.fill(false);
        self.last_cv2_boss_count = 0;
        self.roadblock_hist.fill(0);
        self.roadblock_clear_streak.fill(0);
        if self.roadblock_mask != [0; 3] {
            self.apply_roadblock_mask([0; 3]);
        }
        self.has_prev_frame = false;
        self.last_dp_ocr_captured_ms = None;
        self.last_dp_mutation_ms = self.last_frame_ts_ms;
        self.pending_dp_jump = None;
        self.pending_life_drop = None;
        self.last_enemy_tile = None;
        self.deployed_slots_obs.fill(None);
        self.dock_ref_hashes.fill(None);
        self.dock_initial_phys.fill(None);
        self.dock_initialized = false;
        self.dock_init_vis_count = 0;
        self.dock_ocr_costs = [None; MAX_PHYS_DOCK_SLOTS];
        self.dock_ocr_costs_dirty = false;
        self.logical_to_physical_dock.fill(None);
        self.detected_dock_count = 0;
        self.battle_hud_present = false;
        self.detected_speed_x = 1;
        self.speed_candidate = 1;
        self.speed_streak = 0;
        self.in_bullet_time = false;
        self.camera_settling = false;
        self.slot_crown_streak.fill(0);
        self.slot_radial_backoff_until_ms.fill(0);
        self.recent_air_wave_sec = None;
        self.prev_spawn_enemy_active.fill(false);
        self.last_active_enemies = 0;
        self.last_skill_ready_tiles = 0;
        self.slot_hp_ring.fill(HpMedianRing::default());
        self.slot_hp_ring_tile.fill(None);
        self.prev_slot_hp.fill(None);
        self.hp_samples = [[None; 4]; MAX_SQUAD_SLOTS];
        self.slot_last_ranged_hit_s.fill(None);
        self.recent_ranged_hit_tiles.fill(None);
        self.slot_retreat_or_death_s.fill(None);

        if clear_events || promote_trial {
            self.dp_est = self.preset.as_ref().map(|p| p.initial_dp).unwrap_or(10.0);
            self.pending_vanguard_dp = 0.0;
            self.slot_deploy_count.fill(0);
            let max_life = self
                .preset
                .as_ref()
                .map(|p| (p.life_points as u32).max(1))
                .unwrap_or(3);
            self.max_life = max_life;
            self.confirmed_life = max_life;
            self.confirmed_leaks = 0;
            self.exit_synthetic_leak_flushed = false;
            self.last_trial_won = false;
            self.ocr_kills = 0;
            self.ocr_total_enemies = 0;
            self.elapsed_s = 0.0;
            self.first_leak_t_s = None;
            self.op_deaths_count = 0;
            self.min_deployed_hp_seen = None;
            self.min_unblocked_dist_tiles = f32::INFINITY;
            self.op_perf_deployed_s.fill(0.0);
            self.op_perf_unused_affordable_s.fill(0.0);
            self.op_perf_died.fill(false);
        }

        if clear_events {
            self.clear_cross_trial_memory();
            self.cur_leak_corridor.fill(0.0);
            self.cur_ally_death_map.fill(0.0);
            self.cur_high_pressure_map.fill(0.0);
            self.cur_deploy_outcome_map.fill(0.0);
        } else if promote_trial {
            // 跨试次保留历史事件并按通道分型合并 `(Best-So-Far, Latest)` 至 V13 4 通道空间失败快照（grid[44..47]）
            self.trial_idx = self.trial_idx.saturating_add(1);
            // 已在上一试次触发消费过的因果禁手自动清零，避免旧禁手残留；刚武装未触发的新禁手保留至本试次生效
            if self.causal_ban.as_ref().is_some_and(|p| p.triggered) {
                self.causal_ban = None;
            }
            let has_cur_spatial = ended_at > 0.0
                || ended_leaks > 0
                || ended_op_deaths > 0
                || ended_had_frames
                || self.cur_leak_corridor.iter().any(|&v| v != 0.0)
                || self.cur_ally_death_map.iter().any(|&v| v != 0.0)
                || self.cur_high_pressure_map.iter().any(|&v| v != 0.0)
                || self.cur_deploy_outcome_map.iter().any(|&v| v != 0.0);
            if has_cur_spatial {
                self.prev_trial_end_s = ended_at;
                self.prev_win = if ended_won { 1.0 } else { 0.0 };
                self.prev_leaks_norm = (ended_leaks as f32 / ended_max_life as f32).clamp(0.0, 1.0);
                self.prev_kills_ratio = ended_kills_ratio;

                let cur_snap = TrialSpatialSnapshot {
                    leak_corridor: self.cur_leak_corridor,
                    ally_death_map: self.cur_ally_death_map,
                    high_pressure_map: self.cur_high_pressure_map,
                    deploy_outcome_map: self.cur_deploy_outcome_map,
                    leaks: ended_leaks,
                    kills_ratio: ended_kills_ratio,
                    op_deaths: ended_op_deaths,
                    first_leak_t_s: ended_first_leak_t_s,
                    won: ended_won,
                };
                // 更新 Best-So-Far 锚点（仅当尚无锚点或本试次严格更优时替换，防止后续退化冲毁最优先验）
                let update_anchor = match &self.anchor_snapshot {
                    None => true,
                    Some(anchor) => cur_snap.is_better_anchor_than(anchor),
                };
                if update_anchor {
                    self.anchor_snapshot = Some(cur_snap.clone());
                }
                self.latest_snapshot = Some(cur_snap);

                if let Some(latest) = &self.latest_snapshot {
                    let anchor = self.anchor_snapshot.as_ref().unwrap_or(latest);
                    for i in 0..V7_TILES_PAD {
                        // ch44/45: Best-So-Far ∪ Latest，严格保持原生 [0.0, 2.0] 幅值
                        self.prev_leak_corridor[i] = anchor.leak_corridor[i]
                            .max(latest.leak_corridor[i])
                            .clamp(0.0, 2.0);
                        self.prev_ally_death_map[i] = anchor.ally_death_map[i]
                            .max(latest.ally_death_map[i])
                            .clamp(0.0, 2.0);
                        // ch46: high_pressure_map 严格仅取 Latest 单试次（100% 对齐 V13 训练分布）
                        self.prev_high_pressure_map[i] =
                            latest.high_pressure_map[i].clamp(0.0, 2.0);
                        // ch47: deploy_outcome_map 阵亡优先有符号合并（绝不以 .max() 擦除 -1.0 阵亡格）
                        let a = anchor.deploy_outcome_map[i];
                        let b = latest.deploy_outcome_map[i];
                        self.prev_deploy_outcome_map[i] = if a < 0.0 || b < 0.0 {
                            -1.0
                        } else {
                            a.max(b).min(1.0)
                        };
                    }
                }
                self.cur_leak_corridor.fill(0.0);
                self.cur_ally_death_map.fill(0.0);
                self.cur_high_pressure_map.fill(0.0);
                self.cur_deploy_outcome_map.fill(0.0);
            }
            for ev in &mut self.visual_events {
                ev.from_prev_trial = true;
            }
            self.prev_fail_heatmap.fill(0.0);
            if let Some(fields) = &self.static_fields {
                let h = fields.rows as isize;
                let w = fields.cols as isize;
                for ev in &self.visual_events {
                    if ev.ev_type != EV_OP_DIED && ev.ev_type != EV_LEAK {
                        continue;
                    }
                    let er = ev.r as isize;
                    let ec = ev.c as isize;
                    for dr in -2..=2isize {
                        for dc in -2..=2isize {
                            let d2 = dr * dr + dc * dc;
                            if d2 > 6 {
                                continue;
                            }
                            let nr = er + dr;
                            let nc = ec + dc;
                            if nr >= 0 && nr < h && nc >= 0 && nc < w {
                                let pk = (nr as usize) * V7_GRID_W_PAD + (nc as usize);
                                // 对齐 obs_encoder_v11.mjs：漏怪幅值 1.0，友方阵亡幅值 0.65
                                let amp = if ev.ev_type == EV_LEAK { 1.0 } else { 0.65 };
                                let g = amp * (-(d2 as f32) * 0.5).exp();
                                self.prev_fail_heatmap[pk] =
                                    (self.prev_fail_heatmap[pk] + g).min(2.0);
                            }
                        }
                    }
                }
            }
        }
        self.enemy_cands.clear();

        self.batch.grid.fill(0.0);
        self.batch.squad.fill(0.0);
        self.batch.glob.fill(0.0);
        self.batch.entities.fill(0.0);
        self.batch.entity_tiles.fill(0);
        self.batch.events.fill(0.0);
        self.batch.event_tiles.fill(0);
        self.batch.mask_type.fill(0.0);
        self.batch.mask_slot.fill(0.0);
        self.batch.mask_tile.fill(0.0);
        self.batch.dir_bias_f32.fill(0.0);

        self.v11_batch.grid.fill(0.0);
        self.v11_batch.squad.fill(0.0);
        self.v11_batch.glob.fill(0.0);
        self.v11_batch.entities.fill(0.0);
        self.v11_batch.entity_tiles.fill(0);
        self.v11_batch.events.fill(0.0);
        self.v11_batch.event_tiles.fill(0);
        self.v11_batch.squad_tiles.fill(0);
        self.v11_batch.mask_type.fill(0.0);
        self.v11_batch.mask_slot.fill(0.0);
        self.v11_batch.mask_tile.fill(0.0);
        self.v11_batch.dir_bias_u8.fill(0);

        self.v12_batch.grid.fill(0.0);
        self.v12_batch.squad.fill(0.0);
        self.v12_batch.glob.fill(0.0);
        self.v12_batch.entities.fill(0.0);
        self.v12_batch.entity_tiles.fill(0);
        self.v12_batch.events.fill(0.0);
        self.v12_batch.event_tiles.fill(0);
        self.v12_batch.squad_tiles.fill(0);
        self.v12_batch.range_grid_u8.fill(0);
        self.v12_batch.mask_type.fill(0.0);
        self.v12_batch.mask_slot.fill(0.0);
        self.v12_batch.mask_tile.fill(0.0);
        self.v12_batch.dir_bias_u8.fill(0);

        if self.preset.is_some() {
            self.seed_static_tensors();
        }
    }

    /// 兼容旧签名：完整清空时序基线、费用与事件记忆。
    pub fn reset(&mut self) {
        self.reset_for_trial(true);
    }

    fn seed_static_tensors(&mut self) {
        self.batch.grid[..7 * V7_TILES_PAD].copy_from_slice(&self.static_ch0_6);
        self.batch.grid[26 * V7_TILES_PAD..27 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_highland);
        self.batch.grid[27 * V7_TILES_PAD..28 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_start_fly);
        self.batch.grid[28 * V7_TILES_PAD..29 * V7_TILES_PAD]
            .copy_from_slice(&self.static_air_path);

        for k in 0..V7_SQUAD_SLOTS {
            let base = k * V7_SQUAD_FEAT;
            self.batch.squad[base..base + OP_STATIC_DIM].copy_from_slice(&self.static_squad_feats[k]);
        }

        // 同步 V11 静态张量（pair_bias 仅在关卡加载/重置时拷贝一次，4 FPS 热循环零重复拷贝）
        self.v11_batch.grid[..7 * V7_TILES_PAD].copy_from_slice(&self.static_ch0_6);
        self.v11_batch.grid[26 * V7_TILES_PAD..27 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_highland);
        self.v11_batch.grid[27 * V7_TILES_PAD..28 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_start_fly);
        self.v11_batch.grid[28 * V7_TILES_PAD..29 * V7_TILES_PAD]
            .copy_from_slice(&self.static_air_path);
        self.v11_batch.grid[31 * V7_TILES_PAD..32 * V7_TILES_PAD]
            .copy_from_slice(&self.prev_fail_heatmap);
        for k in 0..V7_SQUAD_SLOTS {
            let base = k * V11_SQUAD_FEAT;
            self.v11_batch.squad[base..base + V11_OP_STATIC_DIM]
                .copy_from_slice(&self.static_v11_squad_feats[k]);
        }
        if let Some(fields) = &self.static_fields {
            if fields.pair_bias_pad.len() == self.v11_batch.pair_bias.len() {
                self.v11_batch
                    .pair_bias
                    .copy_from_slice(&fields.pair_bias_pad);
            }
            if fields.pair_bias_pad.len() == self.v12_batch.pair_bias.len() {
                self.v12_batch
                    .pair_bias
                    .copy_from_slice(&fields.pair_bias_pad);
            }
        }

        // 同步 V12/V13 静态张量（含 12 槽 60D 原语、`[12, 2, 9, 11]` range_grid 与 V13 ch38..47）
        self.v12_batch.grid[..7 * V7_TILES_PAD].copy_from_slice(&self.static_ch0_6);
        self.v12_batch.grid[26 * V7_TILES_PAD..27 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_highland);
        self.v12_batch.grid[27 * V7_TILES_PAD..28 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_start_fly);
        self.v12_batch.grid[28 * V7_TILES_PAD..29 * V7_TILES_PAD]
            .copy_from_slice(&self.static_air_path);
        self.v12_batch.grid[31 * V7_TILES_PAD..32 * V7_TILES_PAD]
            .copy_from_slice(&self.prev_fail_heatmap);
        if self.v12_batch.grid.len() >= V13_GRID_CHANNELS * V7_TILES_PAD {
            self.v12_batch.grid[38 * V7_TILES_PAD..44 * V7_TILES_PAD]
                .copy_from_slice(&self.static_route_intel);
            self.v12_batch.grid[44 * V7_TILES_PAD..45 * V7_TILES_PAD]
                .copy_from_slice(&self.prev_leak_corridor);
            self.v12_batch.grid[45 * V7_TILES_PAD..46 * V7_TILES_PAD]
                .copy_from_slice(&self.prev_ally_death_map);
            self.v12_batch.grid[46 * V7_TILES_PAD..47 * V7_TILES_PAD]
                .copy_from_slice(&self.prev_high_pressure_map);
            self.v12_batch.grid[47 * V7_TILES_PAD..48 * V7_TILES_PAD]
                .copy_from_slice(&self.prev_deploy_outcome_map);
        }
        for k in 0..V12_SQUAD_SLOTS {
            let base = k * V12_SQUAD_DIM;
            self.v12_batch.squad[base..base + V12_OP_STATIC_DIM]
                .copy_from_slice(&self.static_v12_squad_feats[k]);
            let rg_base = k * V12_RANGE_SIZE;
            self.v12_batch.range_grid_u8[rg_base..rg_base + V12_RANGE_SIZE]
                .copy_from_slice(&self.static_v12_range_grids[k]);
        }

        // 预写入静态 dir_bias_f32（ch0 path_cov、医疗 ch5 melee_tile_cov、ch7 ground_exp）
        self.batch.dir_bias_f32.fill(0.0);
        let Some(fields) = &self.static_fields else {
            return;
        };
        let h = fields.rows as usize;
        let w = fields.cols as usize;
        for k in 0..V7_SQUAD_SLOTS {
            if !self.slot_active[k] {
                continue;
            }
            let Some(op) = self.squad_presets.get(k) else {
                continue;
            };
            let slot_base = k * V7_TILES_PAD * V7_DIRS * V7_DIR_BIAS_FEAT;
            for r in 0..h {
                for c in 0..w {
                    let t = r * V7_GRID_W_PAD + c;
                    let ground_exp = if op.is_ranged && self.static_is_highland[t] < 0.5 {
                        if self.static_ground_path[t] > 0.0 {
                            1.0
                        } else {
                            0.5
                        }
                    } else {
                        0.0
                    };
                    let t_base = slot_base + t * V7_DIRS * V7_DIR_BIAS_FEAT;
                    for d in 0..V7_DIRS {
                        let r_info = &self.op_reach[k][t][d];
                        let db = t_base + d * V7_DIR_BIAS_FEAT;
                        if op.is_heal_pure {
                            self.batch.dir_bias_f32[db + 5] =
                                (r_info.melee_tile_cov * 0.18).min(3.5);
                        } else {
                            self.batch.dir_bias_f32[db + 0] = r_info.path_cov;
                        }
                        self.batch.dir_bias_f32[db + 7] = ground_exp;
                    }
                }
            }
        }
    }

    /// 兼容旧签名：按 V7 协议消费单帧原始 RGBA 并返回 `&V7TensorBatch`。
    #[allow(clippy::too_many_arguments)]
    pub fn update_from_frame(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        layout: &ScreenLayout,
        dock: &DockSpec,
        dt_s: f32,
        ocr_dp: Option<f32>,
        tracked_deployed: &[Option<TrackedDeploy>],
        pending_deploy_slot: Option<u8>,
    ) -> Option<&V7TensorBatch> {
        match self.update_from_frame_versioned(
            rgba,
            width,
            height,
            stride_bytes,
            layout,
            dock,
            dt_s,
            ocr_dp,
            tracked_deployed,
            pending_deploy_slot,
            &[false; V7_SQUAD_SLOTS],
            true,
        ) {
            CombatObsView::V7(b) => Some(b),
            _ => None,
        }
    }

    /// 版本化统一视觉估计入口（零堆分配，兼容既有调用，不含 CombatVision V2 融合）。
    #[allow(clippy::too_many_arguments)]
    pub fn update_from_frame_versioned(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        layout: &ScreenLayout,
        dock: &DockSpec,
        dt_s: f32,
        ocr_dp: Option<f32>,
        tracked_deployed: &[Option<TrackedDeploy>],
        pending_deploy_slot: Option<u8>,
        deploy_cooldown_mask: &[bool],
        build_tensors: bool,
    ) -> CombatObsView<'_> {
        self.update_from_frame_with_vision(
            rgba,
            width,
            height,
            stride_bytes,
            layout,
            dock,
            dt_s,
            ocr_dp,
            tracked_deployed,
            pending_deploy_slot,
            deploy_cooldown_mask,
            build_tensors,
            None,
        )
    }

    /// 版本化统一视觉估计入口（含可选 CombatVision V2 6 通道密度融合，零堆分配）：
    /// - 始终执行 4 FPS 视觉采样、费用推算、dHash 物理↔逻辑卡槽重映射、部署/阵亡探针、远程受击追踪与 CV2 融合；
    /// - 当 `build_tensors == false`（V11/V12 1 Hz 策略门控中间帧）时跳过张量组装，返回 `CombatObsView::None`；
    /// - 当 `build_tensors == true` 时按 `model_version` 原地覆写 `V7TensorBatch` / `V11TensorBatch` / `V12TensorBatch`。
    #[allow(clippy::too_many_arguments)]
    pub fn update_from_frame_with_vision(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        layout: &ScreenLayout,
        dock: &DockSpec,
        dt_s: f32,
        ocr_dp: Option<f32>,
        tracked_deployed: &[Option<TrackedDeploy>],
        pending_deploy_slot: Option<u8>,
        deploy_cooldown_mask: &[bool],
        build_tensors: bool,
        vision: Option<&CombatVisionFrame>,
    ) -> CombatObsView<'_> {
        self.update_from_frame_with_vision_and_crisis(
            rgba,
            width,
            height,
            stride_bytes,
            layout,
            dock,
            dt_s,
            ocr_dp,
            tracked_deployed,
            pending_deploy_slot,
            deploy_cooldown_mask,
            build_tensors,
            false,
            vision,
        )
    }

    /// 扩展视觉估计入口：支持 `build_if_crisis == true` 时在 4 FPS 视觉更新后立即评估因果安全危机门控，
    /// 仅当命中危机条件时原地组装张量批供半步冻结 `h_mem` 前瞻推理使用（零额外分配）。
    #[allow(clippy::too_many_arguments)]
    pub fn update_from_frame_with_vision_and_crisis(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        layout: &ScreenLayout,
        dock: &DockSpec,
        dt_s: f32,
        ocr_dp: Option<f32>,
        tracked_deployed: &[Option<TrackedDeploy>],
        pending_deploy_slot: Option<u8>,
        deploy_cooldown_mask: &[bool],
        build_tensors: bool,
        build_if_crisis: bool,
        vision: Option<&CombatVisionFrame>,
    ) -> CombatObsView<'_> {
        let cfg = self.policy_config.clone();
        self.update_from_frame_with_vision_and_crisis_alert(
            rgba,
            width,
            height,
            stride_bytes,
            layout,
            dock,
            dt_s,
            ocr_dp,
            tracked_deployed,
            pending_deploy_slot,
            deploy_cooldown_mask,
            build_tensors,
            build_if_crisis,
            &cfg,
            false,
            vision,
        )
    }

    /// 完整危机门控视觉估计入口：支持传入策略物理配置 `policy_cfg` 与一步后置价值锁存 `high_alert`。
    #[allow(clippy::too_many_arguments)]
    pub fn update_from_frame_with_vision_and_crisis_alert(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        stride_bytes: usize,
        layout: &ScreenLayout,
        dock: &DockSpec,
        dt_s: f32,
        ocr_dp: Option<f32>,
        tracked_deployed: &[Option<TrackedDeploy>],
        pending_deploy_slot: Option<u8>,
        deploy_cooldown_mask: &[bool],
        build_tensors: bool,
        build_if_crisis: bool,
        policy_cfg: &CombatPolicyConfig,
        high_alert: bool,
        vision: Option<&CombatVisionFrame>,
    ) -> CombatObsView<'_> {
        if width == 0 || height == 0 || stride_bytes < (width as usize) * 4 {
            return CombatObsView::None;
        }
        let min_len = (height as usize - 1)
            .saturating_mul(stride_bytes)
            .saturating_add((width as usize) * 4);
        if rgba.len() < min_len {
            return CombatObsView::None;
        }

        // 即使尚未加载关卡预设（如零模型 Demo 模式），每帧仍刷新战斗 HUD 与 1×/2× 倍速探针
        self.update_hud_and_speed_probes(rgba, width, height, stride_bytes, layout);

        let Some(preset) = self.preset.as_ref() else {
            return CombatObsView::None;
        };
        let Some(fields) = self.static_fields.as_ref() else {
            return CombatObsView::None;
        };

        let rows = fields.rows;
        let cols = fields.cols;
        let h = rows as usize;
        let w = cols as usize;
        let dp_rate_per_sec = preset.dp_rate_per_sec;
        let deploy_limit = preset.deploy_limit as usize;
        let view = preset.view;
        let view_side = preset.view_side;
        let dt_wall_s = if dt_s.is_finite() {
            dt_s.clamp(0.0, 2.0)
        } else {
            0.0
        };
        // 游戏时钟与墙钟分离：仅手指物理拖拽/选人子弹时间按明日方舟真实 0.2× 缓行；
        // 抬指后的相机回正期（camera_settling）游戏已恢复正常 1×/2× 倍速推进。
        let speed_mult = if self.in_bullet_time {
            0.2
        } else {
            self.detected_speed_x.max(1) as f32
        };
        let dt_game_s = dt_wall_s * speed_mult;

        // 0) 黑屏/切场过场帧门控：未出画面前不推进费用计时、不污染空地背景基线
        let (frame_luma, _) = sample_rect_luma_chroma(
            rgba,
            width,
            height,
            stride_bytes,
            NormRect {
                x0: 0.15,
                y0: 0.20,
                x1: 0.85,
                y1: 0.80,
            },
            4,
        );
        if frame_luma < 0.06 {
            return CombatObsView::None;
        }

        // 1) 按分辨率与有效非黑边视口懒刷新 3D 投影缓存（同视口下零分配）
        let active_rect = (layout.act_x0, layout.act_y0, layout.act_w, layout.act_h);
        let rect_drifted = active_rect.0.abs_diff(self.cached_active_rect.0) > 4
            || active_rect.1.abs_diff(self.cached_active_rect.1) > 4
            || active_rect.2.abs_diff(self.cached_active_rect.2) > 4
            || active_rect.3.abs_diff(self.cached_active_rect.3) > 4;
        let need_rebuild_proj = match &self.cached_proj {
            Some(p) => !p.matches(width, height, rows, cols) || rect_drifted,
            None => true,
        };
        if need_rebuild_proj {
            let cam = CameraProjection::new(layout.act_w, layout.act_h, view, view_side);
            let table = cam.build_v7_projection_table_in_frame(
                fields,
                width,
                height,
                layout.act_x0,
                layout.act_y0,
                layout.act_w,
                layout.act_h,
            );
            self.cached_proj = Some(Arc::new(table));
            self.cached_active_rect = active_rect;
        }
        let Some(proj) = self.cached_proj.as_ref().map(Arc::clone) else {
            return CombatObsView::None;
        };

        // 2) 更新游戏时钟与实时费用（全部物理积分统一使用 dt_game_s；优先采用外部注入 OCR 费用）
        if self.last_frame_ts_ms == 0 {
            self.synthetic_wall_ms = self
                .synthetic_wall_ms
                .saturating_add((dt_wall_s * 1000.0).round() as u64);
        }
        let eff_wall_ms = self.effective_wall_ms();
        self.elapsed_s = (self.elapsed_s + dt_game_s).min(600.0);
        if let Some(dp) = ocr_dp.filter(|v| v.is_finite()) {
            self.dp_est = dp.clamp(0.0, 99.0);
            self.pending_vanguard_dp = 0.0;
        } else {
            let vanguard_gain = (2.5 * dt_game_s).min(self.pending_vanguard_dp);
            self.pending_vanguard_dp = (self.pending_vanguard_dp - vanguard_gain).max(0.0);
            self.dp_est =
                (self.dp_est + dp_rate_per_sec * dt_game_s + vanguard_gain).clamp(0.0, 99.0);
        }

        // 同步外部已确认部署槽位（含真实朝向，仅接受落在关卡合法边界内的坐标），并对新部署格写入 V13 `cur_deploy_outcome_map = +1.0`
        let model_slots = self.model_version.max_squad_slots();
        let prev_deployed_obs = self.deployed_slots_obs;
        self.deployed_slots_obs.fill(None);
        let mut deployed_count = 0usize;
        for k in 0..model_slots {
            if let Some(Some(unit)) = tracked_deployed.get(k) {
                if unit.row < rows && unit.col < cols {
                    let is_new_deploy = match prev_deployed_obs[k] {
                        Some(prev_u) => {
                            prev_u.row != unit.row
                                || prev_u.col != unit.col
                                || prev_u.deploy_seq != unit.deploy_seq
                        }
                        None => true,
                    };
                    if is_new_deploy {
                        let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
                        self.cur_deploy_outcome_map[p_idx] = 1.0;
                    }
                    self.deployed_slots_obs[k] = Some(*unit);
                    deployed_count += 1;
                }
            }
        }
        // 累计单槽位在场时长与“有费未下场”闲置时长（供 TrialSummary 与 DraftSkill 归因）
        for k in 0..model_slots {
            if !self.slot_active[k] {
                continue;
            }
            if self.deployed_slots_obs[k].is_some() {
                self.op_perf_deployed_s[k] += dt_game_s;
            } else if pending_deploy_slot != Some(k as u8)
                && self.slot_retreat_or_death_s[k].is_none()
                && self.dp_est >= self.effective_deploy_cost(k)
            {
                self.op_perf_unused_affordable_s[k] += dt_game_s;
            }
        }

        // 3) 底部待部署栏动态 12 卡扫描 + 开局按费用降序锚定（9~12 人编队）+ 2D dHash 物理↔逻辑动态重映射
        let max_phys = (dock.slot_count as usize)
            .max(MAX_PHYS_DOCK_SLOTS)
            .min(MAX_PHYS_DOCK_SLOTS);
        let dock_slots = if matches!(
            self.model_version,
            CombatModelVersion::V12 | CombatModelVersion::V13
        ) {
            MAX_SQUAD_SLOTS
        } else {
            (dock.slot_count as usize).min(V7_SQUAD_SLOTS)
        };
        let mut phys_deployable = [false; MAX_PHYS_DOCK_SLOTS];
        let mut phys_visible = [false; MAX_PHYS_DOCK_SLOTS];
        let mut phys_hashes = [0u64; MAX_PHYS_DOCK_SLOTS];
        let mut phys_rgbs = [[0u8; 3]; MAX_PHYS_DOCK_SLOTS];
        for p in 0..max_phys {
            if let Some(rect) = dock_slot_box_phys(layout, dock, p as u8) {
                let (mean_luma, mean_chroma) =
                    sample_rect_luma_chroma(rgba, width, height, stride_bytes, rect, 4);
                let badge_rect = NormRect {
                    x0: rect.x0 + (rect.x1 - rect.x0) * 0.52,
                    y0: rect.y0,
                    x1: rect.x1,
                    y1: rect.y0 + (rect.y1 - rect.y0) * 0.36,
                };
                let badge_max_luma =
                    sample_rect_max_luma(rgba, width, height, stride_bytes, badge_rect, 8);
                // 亮立绘 + 8×8 密集采样命中纯白费用数字徽章才判定为可部署：
                // 3×3 稀疏采样容易跳过细字体笔画导致漏检，而灰化缺费卡最高亮度 <=0.78、高亮可部署卡 >=0.98。
                phys_deployable[p] = mean_luma >= 0.20 && badge_max_luma >= 0.84;
                if mean_luma >= 0.07 || mean_chroma >= 0.04 {
                    let portrait_rect = dock_portrait_rect(rect);
                    phys_hashes[p] =
                        compute_dhash_rgba(rgba, width, height, stride_bytes, portrait_rect);
                    let rgb = sample_rect_mean_rgb(rgba, width, height, stride_bytes, portrait_rect, 5);
                    phys_rgbs[p] = [
                        (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    ];
                }
                // 真实干员卡片（哪怕缺费灰化）必含非零立绘 2D 梯度或显著色度/高亮徽章；
                // 排除纯色暗灰背景（如合成单测底色 chroma==0 && dHash==0），避免空栏被误计为 10~12 张手牌。
                phys_visible[p] = phys_deployable[p]
                    || mean_chroma >= 0.04
                    || (mean_luma >= 0.07 && phys_hashes[p] != 0);
            }
        }

        // 从最右侧 p=0 向左统计连续可见卡数；若 p=0 为暗/空（如局部测试帧）则回退统计全部可见卡槽数
        let mut n_vis = 0usize;
        while n_vis < max_phys && phys_visible[n_vis] {
            n_vis += 1;
        }
        if n_vis == 0 {
            n_vis = phys_visible[..max_phys].iter().filter(|&&v| v).count();
        }
        self.detected_dock_count = n_vis as u8;

        // 在尚无已部署且无在途部署的开局阶段确定逻辑槽位物理锚点并刷新 2D dHash（确保卡面从灰变亮后参考最新）
        if deployed_count == 0 && pending_deploy_slot.is_none() {
            let mut active_slots = [0usize; MAX_SQUAD_SLOTS];
            let mut active_n = 0usize;
            let mut has_any_preset_dhash = false;
            for k in 0..model_slots {
                if self.slot_active[k] {
                    active_slots[active_n] = k;
                    active_n += 1;
                    if self.squad_presets.get(k).and_then(|op| op.portrait_dhash).is_some() {
                        has_any_preset_dhash = true;
                    }
                }
            }

            let has_dock_ocr_costs = self.dock_ocr_costs.iter().any(|c| c.is_some());
            if (has_any_preset_dhash || has_dock_ocr_costs) && n_vis > 0 && active_n > 0 {
                // B1 + t=0 底栏实测费用精匹配：
                // 优先使用全 12 人先验位次 `expected_dock_rank` + `t=0` 实测底栏 DP 数字 + 立绘 dHash，
                // 彻底消除 12 选 8 时未入选高费卡占位、潜能减费乱序与同费干员位置互换。
                let mut vis_phys = [0usize; MAX_PHYS_DOCK_SLOTS];
                let mut vis_n = 0usize;
                for p in 0..max_phys {
                    if phys_visible[p] {
                        vis_phys[vis_n] = p;
                        vis_n += 1;
                    }
                }
                let need_assign = !self.dock_initialized
                    || (vis_n as u8) > self.dock_init_vis_count
                    || self.dock_ocr_costs_dirty;
                if need_assign && vis_n > 0 {
                    let mut cost_order = active_slots;
                    cost_order[..active_n].sort_by(|&a, &b| {
                        let ca = self.squad_presets.get(a).map_or(0.0, |op| op.cost);
                        let cb = self.squad_presets.get(b).map_or(0.0, |op| op.cost);
                        cb.total_cmp(&ca).then_with(|| a.cmp(&b))
                    });
                    let mut expected_rank_p = [0.0f32; MAX_SQUAD_SLOTS];
                    for (rank, &logical_k) in cost_order[..active_n].iter().enumerate() {
                        expected_rank_p[logical_k] = if let Some(r) = self
                            .squad_presets
                            .get(logical_k)
                            .and_then(|op| op.expected_dock_rank)
                        {
                            (r as f32).min((vis_n.saturating_sub(1)) as f32)
                        } else if active_n <= 1 || vis_n <= 1 {
                            0.0
                        } else {
                            (rank as f32) * ((vis_n - 1) as f32) / ((active_n - 1) as f32)
                        };
                    }

                    let dim = active_n.max(vis_n).min(MAX_PHYS_DOCK_SLOTS);
                    let mut cost_mat = [[0.0f32; MAX_PHYS_DOCK_SLOTS]; MAX_PHYS_DOCK_SLOTS];
                    for i in 0..active_n {
                        let k = active_slots[i];
                        let preset_h = self.squad_presets.get(k).and_then(|op| op.portrait_dhash);
                        let preset_rgb = self.squad_presets.get(k).and_then(|op| op.portrait_rgb);
                        let preset_cost = self.squad_presets.get(k).map_or(15.0, |op| op.cost);
                        for j in 0..vis_n {
                            let p = vis_phys[j];
                            let hamming = match preset_h {
                                Some(ref_h) => (ref_h ^ phys_hashes[p]).count_ones() as f32,
                                None => 32.0,
                            };
                            // 立绘主色 RGB L1 距离（同费干员如灰狼斑点 vs 粉毛安赛尔区分度极强，且对缺费变暗做比例归一化）
                            let rgb_pen = if let Some(prgb) = preset_rgb {
                                let lrgb = phys_rgbs[p];
                                let ps = (prgb[0] as f32 + prgb[1] as f32 + prgb[2] as f32).max(1.0);
                                let ls = (lrgb[0] as f32 + lrgb[1] as f32 + lrgb[2] as f32).max(1.0);
                                let dr = (prgb[0] as f32 / ps - lrgb[0] as f32 / ls).abs();
                                let dg = (prgb[1] as f32 / ps - lrgb[1] as f32 / ls).abs();
                                let db = (prgb[2] as f32 / ps - lrgb[2] as f32 / ls).abs();
                                let chroma_dist = (dr + dg + db) * 60.0;
                                let luma_dist = ((ps - ls).abs() / 765.0) * 18.0;
                                chroma_dist + luma_dist
                            } else {
                                0.0
                            };
                            let rank_pen = (expected_rank_p[k] - p as f32).abs();
                            if let Some(live_c) = self.dock_ocr_costs[p] {
                                // 有实测底栏费用时：费用匹配占绝对主导（15×/费），再用主色色度与秩先验精确消歧同费干员
                                let cost_diff = (preset_cost - live_c as f32).abs();
                                cost_mat[i][j] =
                                    15.0 * cost_diff + 2.5 * rank_pen + rgb_pen + 0.35 * hamming;
                            } else {
                                cost_mat[i][j] = hamming + rgb_pen + 2.5 * rank_pen;
                            }
                        }
                    }

                    let assign = solve_min_cost_assignment(&cost_mat, dim);
                    self.dock_initial_phys.fill(None);
                    self.dock_ref_hashes.fill(None);
                    let mut any_cost_updated = false;
                    for i in 0..active_n {
                        let j = assign[i];
                        if j < vis_n {
                            let k = active_slots[i];
                            let p = vis_phys[j];
                            self.dock_initial_phys[k] = Some(p as u8);
                            if phys_hashes[p] != 0 {
                                self.dock_ref_hashes[k] = Some(phys_hashes[p]);
                            }
                            if let Some(live_c) = self.dock_ocr_costs[p] {
                                if let Some(op) = self.squad_presets.get_mut(k) {
                                    let live_f = live_c as f32;
                                    if (op.cost - live_f).abs() <= 4.0 && (op.cost - live_f).abs() >= 0.5 {
                                        op.cost = live_f;
                                        let norm_c = (live_f / 35.0).clamp(0.0, 2.0);
                                        self.static_squad_feats[k][0] = norm_c;
                                        self.static_v11_squad_feats[k][0] = norm_c;
                                        self.static_v12_squad_feats[k][0] = norm_c;
                                        any_cost_updated = true;
                                    }
                                }
                            }
                        }
                    }
                    if any_cost_updated {
                        for k in 0..V7_SQUAD_SLOTS {
                            if self.slot_active[k] {
                                self.batch.squad[k * V7_SQUAD_FEAT] = self.static_squad_feats[k][0];
                                self.v11_batch.squad[k * V11_SQUAD_FEAT] =
                                    self.static_v11_squad_feats[k][0];
                            }
                        }
                        for k in 0..V12_SQUAD_SLOTS {
                            if self.slot_active[k] {
                                self.v12_batch.squad[k * V12_SQUAD_DIM] =
                                    self.static_v12_squad_feats[k][0];
                            }
                        }
                    }
                    self.dock_initialized = true;
                    self.dock_init_vis_count = vis_n as u8;
                    self.dock_ocr_costs_dirty = false;
                } else {
                    // 已锚定初始物理槽位：仅在卡面亮化时刷新 live dHash，绝不覆盖二分图匹配结果
                    for &k in &active_slots[..active_n] {
                        if let Some(p_u8) = self.dock_initial_phys[k] {
                            let p = p_u8 as usize;
                            if p < max_phys && phys_visible[p] && phys_hashes[p] != 0 {
                                self.dock_ref_hashes[k] = Some(phys_hashes[p]);
                            }
                        }
                    }
                }
            } else if n_vis <= model_slots {
                // <= model_slots 张手牌且未提供预采集立绘哈希：维持 1:1 恒等映射（空槽保持 None）
                for k in 0..model_slots {
                    if self.slot_active[k] && k < dock_slots {
                        let target = Some(k as u8);
                        if self.dock_initial_phys[k] != target {
                            self.dock_initial_phys[k] = target;
                            self.dock_ref_hashes[k] = None;
                        }
                        if phys_visible[k] && phys_hashes[k] != 0 {
                            self.dock_ref_hashes[k] = Some(phys_hashes[k]);
                        }
                    } else {
                        self.dock_initial_phys[k] = None;
                        self.dock_ref_hashes[k] = None;
                    }
                }
            } else {
                // 9..=12 张手牌（V7/V11 8 槽模型）：明日方舟底栏严格按费用降序右对齐（p=0 最高费，p=n_vis-1 最低费）；
                // 将激活的逻辑槽位按 cost 降序均匀映射到 [0..=n_vis-1]，确保最左端低费开局干员始终可见。
                let mut cost_order = active_slots;
                cost_order[..active_n].sort_by(|&a, &b| {
                    let ca = self.squad_presets.get(a).map_or(0.0, |op| op.cost);
                    let cb = self.squad_presets.get(b).map_or(0.0, |op| op.cost);
                    cb.total_cmp(&ca).then_with(|| a.cmp(&b))
                });
                let span = n_vis - 1;
                let denom = active_n.saturating_sub(1).max(1);
                for k in 0..model_slots {
                    if !self.slot_active[k] {
                        self.dock_initial_phys[k] = None;
                        self.dock_ref_hashes[k] = None;
                    }
                }
                for (rank, &logical_k) in cost_order[..active_n].iter().enumerate() {
                    let phys_p = if active_n <= 1 {
                        0
                    } else {
                        ((rank * span + denom / 2) / denom).min(span)
                    };
                    let target = Some(phys_p as u8);
                    if self.dock_initial_phys[logical_k] != target {
                        self.dock_initial_phys[logical_k] = target;
                        self.dock_ref_hashes[logical_k] = None;
                    }
                    if phys_visible[phys_p] && phys_hashes[phys_p] != 0 {
                        self.dock_ref_hashes[logical_k] = Some(phys_hashes[phys_p]);
                    }
                }
            }
        }

        // 1-to-1 最小汉明距离匹配：将未部署（含在途待确认）的激活逻辑槽位映射至当前物理卡槽位置（覆盖全 12 卡槽）
        self.logical_to_physical_dock.fill(None);
        let mut dock_deployable = [false; MAX_SQUAD_SLOTS];
        let mut phys_taken = [false; MAX_PHYS_DOCK_SLOTS];
        let has_any_ref = self.dock_ref_hashes[..model_slots].iter().any(Option::is_some);

        if has_any_ref && (deployed_count > 0 || pending_deploy_slot.is_some()) {
            // 贪心按最小汉明距离配对（同距离优先 p == init_p 或向右平移 p < init_p）
            for _ in 0..model_slots {
                let mut best: Option<(u32, usize, usize)> = None;
                for k in 0..model_slots {
                    if !self.slot_active[k]
                        || self.logical_to_physical_dock[k].is_some()
                        || self.deployed_slots_obs[k].is_some()
                    {
                        continue;
                    }
                    let Some(ref_h) = self.dock_ref_hashes[k] else {
                        continue;
                    };
                    let init_p = self.dock_initial_phys[k].unwrap_or(k as u8) as usize;
                    for p in 0..max_phys {
                        if phys_taken[p] || !phys_visible[p] || phys_hashes[p] == 0 {
                            continue;
                        }
                        let dist = (ref_h ^ phys_hashes[p]).count_ones();
                        if dist > DOCK_DHASH_MAX_HAMMING {
                            continue;
                        }
                        // 方舟卡槽只向右（下标减小）补位，相对初始锚点 init_p 给 p > init_p 轻微惩罚避免错配
                        let score = dist * 4
                            + if p == init_p {
                                0
                            } else if p < init_p {
                                1
                            } else {
                                3
                            };
                        if best.map_or(true, |(b_score, _, _)| score < b_score) {
                            best = Some((score, k, p));
                        }
                    }
                }
                let Some((_, bk, bp)) = best else {
                    break;
                };
                let init_p = self.dock_initial_phys[bk].unwrap_or(bk as u8) as usize;
                self.logical_to_physical_dock[bk] = Some(bp as u8);
                phys_taken[bp] = true;
                dock_deployable[bk] = phys_deployable[bp];
                if bp != init_p {
                    self.dock_remap_hits = self.dock_remap_hits.saturating_add(1);
                }
            }
        } else {
            // 开局尚未部署或无参考哈希（如合成单色帧）时使用初始物理锚点映射
            for k in 0..model_slots {
                if !self.slot_active[k] {
                    continue;
                }
                let Some(init_p) = self.dock_initial_phys[k]
                    .map(|p| p as usize)
                    .or_else(|| (k < dock_slots).then_some(k))
                else {
                    continue;
                };
                if init_p < max_phys
                    && self.deployed_slots_obs[k].is_none()
                    && pending_deploy_slot != Some(k as u8)
                    && phys_visible[init_p]
                {
                    self.logical_to_physical_dock[k] = Some(init_p as u8);
                    dock_deployable[k] = phys_deployable[init_p];
                }
            }
        }

        // 4) 重置动态暂存数组并采样棋盘每格（5×5 像素采样 + 可选 CombatVision V2 6 通道融合，零堆分配）
        self.atk_cov.fill(0.0);
        self.heal_cov.fill(0.0);
        self.ally_present.fill(0.0);
        self.ally_injured.fill(0.0);
        self.ally_hp.fill(0.0);
        self.ally_sp.fill(0.0);
        self.ally_skill_ready.fill(false);
        self.ground_enemy.fill(0.0);
        self.air_enemy.fill(0.0);
        self.enemy_hp.fill(0.0);
        self.enemy_blocked.fill(0.0);
        self.enemy_elite.fill(0.0);
        self.last_cv2_boss_tile.fill(false);
        self.last_cv2_boss_count = 0;
        self.enemy_cands.clear();

        // 先写入已确认追踪的友方干员站位，避免被特效遮挡血条时误判为空地；严格不可治疗干员（绝食流）不计入受伤治疗吸引
        let mut tile_unhealable = [false; V7_TILES_PAD];
        for k in 0..model_slots {
            if let Some(unit) = self.deployed_slots_obs[k] {
                let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
                let unhealable = self.squad_presets[k].strictly_unhealable;
                tile_unhealable[p_idx] = unhealable;
                self.ally_present[p_idx] = 1.0;
                self.ally_hp[p_idx] = 1.0;
                self.ally_injured[p_idx] = if unhealable { 0.0 } else { 0.35 };
            }
        }

        let mut active_enemies = 0usize;
        let mut skill_ready_tiles = 0u32;
        let is_warmup = self.baseline_frames < 2;
        let spatial_suppressed = self.in_bullet_time || self.camera_settling;

        if spatial_suppressed {
            self.last_cv2_active = false;
            // B2 子弹时间 & 相机回正期保护：拖拽/选人时棋盘压暗叠加绿光，抬指后 ~300ms 相机仍在从 10° 侧视角回正，
            // 严禁更新空地基线或通过 bg_diff/motion_diff 产生虚假敌军/刷怪事件；
            // 同时清除 `has_prev_frame`，确保回正结束后的第 1 帧重新锚定 `prev_tile_rgb` 不被拖拽前旧帧污染。
            self.has_prev_frame = false;
            for r in 0..h {
                for c in 0..w {
                    let p_idx = r * V7_GRID_W_PAD + c;
                    let Some(rect) = proj.tile_box(r as u8, c as u8) else {
                        continue;
                    };
                    let sample = sample_tile_dense(rgba, width, height, stride_bytes, rect);
                    self.last_tile_bg_diff[p_idx] = 0.0;
                    self.last_tile_cyan_hits[p_idx] = sample.cyan_hits;
                    if sample.cyan_hits >= 1 {
                        self.ally_present[p_idx] = 1.0;
                        let hp_est = sample
                            .cyan_hp_ratio
                            .unwrap_or_else(|| (0.30 + 0.09 * sample.cyan_hits as f32).clamp(0.20, 1.0));
                        self.ally_hp[p_idx] = hp_est;
                        self.ally_injured[p_idx] = if tile_unhealable[p_idx] {
                            0.0
                        } else {
                            0.35 + (1.0 - hp_est)
                        };
                    }
                }
            }
            // 子弹时间/相机回正期间不向 3 帧中值环推入压暗噪声帧，若槽位已有有效中值则直接沿用，防止拖拽闪屏拉低血量读数
            for k in 0..model_slots {
                let Some(unit) = self.deployed_slots_obs[k] else {
                    continue;
                };
                if self.slot_hp_ring_tile[k] == Some((unit.row, unit.col)) {
                    if let Some(smoothed) = self.slot_hp_ring[k].current_median() {
                        let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
                        self.ally_hp[p_idx] = smoothed;
                        self.ally_injured[p_idx] = if tile_unhealable[p_idx] {
                            0.0
                        } else {
                            0.35 + (1.0 - smoothed)
                        };
                    }
                }
            }
            self.last_active_enemies = 0;
            self.last_skill_ready_tiles = 0;
        } else {
            // 若 CombatVision V2 活跃：先处理 ch5 动态路障 2-of-3 激活 / 连续 3 帧 <0.30 清除防抖，
            // 仅允许在可通行普通地面（非红门/蓝门/空降口）且无已确认部署友方的格点置位；
            // 仅在路障位图实际变化时懒重算动态 BFS 与 op_reach，避免 4 FPS 热循环无谓开销。
            if let Some(cv) = vision {
                self.last_cv2_active = true;
                self.last_cv2_ally = cv.ally_present;
                let mut tracked_ally_tile = [false; V7_TILES_PAD];
                for k in 0..model_slots {
                    if let Some(unit) = self.deployed_slots_obs[k] {
                        let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
                        if p_idx < V7_TILES_PAD {
                            tracked_ally_tile[p_idx] = true;
                        }
                    }
                }
                let mut next_mask = self.roadblock_mask;
                if let Some(fields_ref) = self.static_fields.as_ref() {
                    for r in 0..h {
                        for c in 0..w {
                            let s_idx = r * w + c;
                            let p_idx = r * V7_GRID_W_PAD + c;
                            let tile = &fields_ref.tiles_v7[s_idx];
                            let word = p_idx / 64;
                            let bit = 1u64 << (p_idx % 64);
                            let can_be_roadblock = tile.is_walkable_ground()
                                && !tile.is_start()
                                && !tile.is_end()
                                && !tile.is_fly_start()
                                && !tracked_ally_tile[p_idx];
                            if !can_be_roadblock {
                                next_mask[word] &= !bit;
                                self.roadblock_hist[p_idx] = 0;
                                self.roadblock_clear_streak[p_idx] = 0;
                                continue;
                            }
                            let rb = cv.roadblock[p_idx];
                            if (self.roadblock_mask[word] & bit) != 0 {
                                if rb < 0.30 {
                                    self.roadblock_clear_streak[p_idx] =
                                        self.roadblock_clear_streak[p_idx].saturating_add(1);
                                    if self.roadblock_clear_streak[p_idx] >= 3 {
                                        next_mask[word] &= !bit;
                                        self.roadblock_hist[p_idx] = 0;
                                        self.roadblock_clear_streak[p_idx] = 0;
                                    }
                                } else {
                                    self.roadblock_clear_streak[p_idx] = 0;
                                }
                            } else {
                                let hit = u8::from(rb >= 0.50);
                                self.roadblock_hist[p_idx] =
                                    ((self.roadblock_hist[p_idx] << 1) | hit) & 0b111;
                                if self.roadblock_hist[p_idx].count_ones() >= 2 {
                                    next_mask[word] |= bit;
                                    self.roadblock_clear_streak[p_idx] = 0;
                                }
                            }
                        }
                    }
                }
                if next_mask != self.roadblock_mask {
                    self.apply_roadblock_mask(next_mask);
                }
            } else {
                self.last_cv2_active = false;
            }

            let mut nearest_enemy_to_goal: Option<(f32, TileCoord)> = None;
            let mut boss_tiles_cnt = 0u32;
            for r in 0..h {
                for c in 0..w {
                    let p_idx = r * V7_GRID_W_PAD + c;
                    let Some(rect) = proj.tile_box(r as u8, c as u8) else {
                        continue;
                    };
                    let sample = sample_tile_dense(rgba, width, height, stride_bytes, rect);

                    let bg_diff = if self.baseline_valid[p_idx] {
                        (sample.mean_rgb[0] - self.empty_tile_baseline[p_idx][0]).abs()
                            + (sample.mean_rgb[1] - self.empty_tile_baseline[p_idx][1]).abs()
                            + (sample.mean_rgb[2] - self.empty_tile_baseline[p_idx][2]).abs()
                    } else {
                        0.0
                    };
                    self.last_tile_bg_diff[p_idx] = bg_diff;
                    self.last_tile_cyan_hits[p_idx] = sample.cyan_hits;

                    let motion_diff = if self.has_prev_frame {
                        (sample.mean_rgb[0] - self.prev_tile_rgb[p_idx][0]).abs()
                            + (sample.mean_rgb[1] - self.prev_tile_rgb[p_idx][1]).abs()
                            + (sample.mean_rgb[2] - self.prev_tile_rgb[p_idx][2]).abs()
                    } else {
                        0.0
                    };

                    let cv2_occupied = vision.is_some_and(|cv| {
                        cv.ally_present[p_idx] >= 0.25
                            || cv.ground_enemy[p_idx] >= 0.25
                            || cv.roadblock[p_idx] >= 0.25
                    });

                    // 空地背景基线初始化与慢速 EMA 适应（有血条、已追踪干员或 CV2 占用的格绝不污染空地基线）
                    if sample.cyan_hits == 0
                        && sample.red_hits == 0
                        && self.ally_present[p_idx] < 0.5
                        && !cv2_occupied
                    {
                        if !self.baseline_valid[p_idx] || is_warmup {
                            self.empty_tile_baseline[p_idx] = sample.mean_rgb;
                            self.baseline_valid[p_idx] = true;
                        } else if bg_diff < 0.08 && motion_diff < 0.05 {
                            for ch in 0..3 {
                                self.empty_tile_baseline[p_idx][ch] =
                                    0.96 * self.empty_tile_baseline[p_idx][ch]
                                        + 0.04 * sample.mean_rgb[ch];
                            }
                        }
                    }
                    self.prev_tile_rgb[p_idx] = sample.mean_rgb;

                    // 友方青蓝血条 + CV2 ch3 联合占格确认
                    if sample.cyan_hits >= 1 {
                        self.ally_present[p_idx] = 1.0;
                        let hp_est = sample
                            .cyan_hp_ratio
                            .unwrap_or_else(|| (0.30 + 0.09 * sample.cyan_hits as f32).clamp(0.20, 1.0));
                        self.ally_hp[p_idx] = hp_est;
                        self.ally_injured[p_idx] = if tile_unhealable[p_idx] {
                            0.0
                        } else {
                            0.35 + (1.0 - hp_est)
                        };
                    }
                    if let Some(cv) = vision {
                        if cv.ally_present[p_idx] >= 0.55 {
                            self.ally_present[p_idx] = 1.0;
                            if self.ally_hp[p_idx] <= 0.0 {
                                self.ally_hp[p_idx] = 1.0;
                                self.ally_injured[p_idx] =
                                    if tile_unhealable[p_idx] { 0.0 } else { 0.35 };
                            }
                        }
                        if self.ally_present[p_idx] > 0.5 {
                            let cv_sk = cv.skill_ready[p_idx];
                            if cv_sk >= 0.50 || (cv_sk >= 0.35 && sample.crown_gold_hits >= 2) {
                                self.ally_skill_ready[p_idx] = true;
                                self.ally_sp[p_idx] = 1.0;
                                skill_ready_tiles = skill_ready_tiles.saturating_add(1);
                            } else if sample.yellow_hits >= 1 {
                                self.ally_sp[p_idx] =
                                    (0.18 * sample.yellow_hits as f32).clamp(0.0, 1.0);
                            }
                        }

                        // CombatVision V2 ch0/ch1/ch2 替代 RGB 启发式（仍从活动格采样红血条，无红血条回退 0.75）
                        let boss_hit = cv.elite_boss[p_idx] >= 0.50;
                        let mut g_cnt = if cv.ground_enemy[p_idx] >= 0.55 {
                            cv.ground_enemy[p_idx].max(1.0)
                        } else {
                            0.0
                        };
                        if boss_hit {
                            g_cnt = g_cnt.max(1.0);
                            self.last_cv2_boss_tile[p_idx] = true;
                            boss_tiles_cnt = boss_tiles_cnt.saturating_add(1);
                        }
                        let a_cnt = if cv.air_enemy[p_idx] >= 0.55 {
                            cv.air_enemy[p_idx].max(1.0)
                        } else {
                            0.0
                        };

                        if g_cnt > 0.0 || a_cnt > 0.0 {
                            self.ground_enemy[p_idx] = g_cnt;
                            self.air_enemy[p_idx] = a_cnt;
                            self.enemy_hp[p_idx] = if sample.red_hits >= 2 {
                                sample.red_hp_ratio.unwrap_or_else(|| {
                                    (0.20 + 0.10 * sample.red_hits as f32).clamp(0.15, 1.0)
                                })
                            } else {
                                0.75
                            };
                            let dist_goal = self.static_dist_raw[p_idx];
                            if nearest_enemy_to_goal.map_or(true, |(best_d, _)| dist_goal < best_d)
                            {
                                nearest_enemy_to_goal = Some((dist_goal, (r as u8, c as u8)));
                            }
                            let tile_foe_cnt = (g_cnt.round() as usize) + (a_cnt.round() as usize);
                            active_enemies += tile_foe_cnt.max(1);

                            let is_fly = a_cnt > 0.0;
                            let near_spawn = self.static_ch0_6[3 * V7_TILES_PAD + p_idx] > 0.5
                                || self.static_is_start_fly[p_idx] > 0.5;
                            if near_spawn && !self.prev_spawn_enemy_active[p_idx] {
                                if is_fly || self.static_is_start_fly[p_idx] > 0.5 {
                                    self.recent_air_wave_sec = Some(self.elapsed_s);
                                }
                                if self.visual_events.len() < V7_EVENTS_MAX {
                                    self.visual_events.push(VisualEvent {
                                        ev_type: if is_fly || self.static_is_start_fly[p_idx] > 0.5
                                        {
                                            EV_AIR_WAVE
                                        } else {
                                            EV_WAVE_SPAWN
                                        },
                                        t_sec: self.elapsed_s,
                                        r: r as u8,
                                        c: c as u8,
                                        is_fly: if is_fly || self.static_is_start_fly[p_idx] > 0.5 {
                                            1.0
                                        } else {
                                            0.0
                                        },
                                        weight: if boss_hit { 2.5 } else { 1.0 },
                                        from_prev_trial: false,
                                    });
                                }
                            }
                            self.prev_spawn_enemy_active[p_idx] = true;
                        } else {
                            self.prev_spawn_enemy_active[p_idx] = false;
                        }
                    } else {
                        if self.ally_present[p_idx] > 0.5
                            && (sample.yellow_hits >= 1 || sample.crown_gold_hits >= 2)
                        {
                            self.ally_sp[p_idx] =
                                (0.18 * sample.yellow_hits as f32).clamp(0.0, 1.0);
                            // 仅当头顶出现高饱和亮金色技能就绪菱形皇冠（crown_gold_hits >= 2）时才置 skill_ready=true：
                            // 实机半满橙黄技力条也会命中 yellow_hits，若据此误点会反复打开侧视角干员面板导致棋盘透视偏移。
                            if sample.crown_gold_hits >= 2 {
                                self.ally_skill_ready[p_idx] = true;
                                self.ally_sp[p_idx] = 1.0;
                                skill_ready_tiles = skill_ready_tiles.saturating_add(1);
                            }
                        }

                        // 敌方红血条或道路前景/运动差分检测
                        let is_corridor = self.static_ground_path[p_idx] > 0.0
                            || self.static_air_path[p_idx] > 0.0;
                        let visual_enemy = sample.red_hits >= 2
                            || (self.ally_present[p_idx] < 0.5
                                && is_corridor
                                && self.baseline_valid[p_idx]
                                && !is_warmup
                                && ((bg_diff >= 0.30 && motion_diff >= 0.08) || bg_diff >= 0.45));

                        if visual_enemy {
                            let air_wave_recent = self
                                .recent_air_wave_sec
                                .map_or(false, |t| self.elapsed_s - t <= 25.0);
                            let is_fly = self.static_air_path[p_idx] > 0.0
                                && (self.static_ground_path[p_idx] <= 0.0
                                    || (air_wave_recent
                                        && sample.upper_red_hits > sample.lower_red_hits));
                            if is_fly {
                                self.air_enemy[p_idx] = 1.0;
                            } else {
                                self.ground_enemy[p_idx] = 1.0;
                            }
                            // 未见红血条的满血新敌人默认 hp_r = 1.0；见血条时按峰值行 20 列水平填充率精确测量
                            self.enemy_hp[p_idx] = if sample.red_hits >= 2 {
                                sample.red_hp_ratio.unwrap_or_else(|| {
                                    (0.20 + 0.10 * sample.red_hits as f32).clamp(0.15, 1.0)
                                })
                            } else {
                                1.0
                            };
                            if sample.coarse_red_hits >= 8 {
                                self.enemy_elite[p_idx] = 1.0;
                            }
                            let dist_goal = self.static_dist_raw[p_idx];
                            if nearest_enemy_to_goal.map_or(true, |(best_d, _)| dist_goal < best_d)
                            {
                                nearest_enemy_to_goal = Some((dist_goal, (r as u8, c as u8)));
                            }
                            active_enemies += 1;

                            // 红门/空降口附近首次检测到敌人时记入时间对齐事件银行
                            let near_spawn = self.static_ch0_6[3 * V7_TILES_PAD + p_idx] > 0.5
                                || self.static_is_start_fly[p_idx] > 0.5;
                            if near_spawn && !self.prev_spawn_enemy_active[p_idx] {
                                if is_fly || self.static_is_start_fly[p_idx] > 0.5 {
                                    self.recent_air_wave_sec = Some(self.elapsed_s);
                                }
                                if self.visual_events.len() < V7_EVENTS_MAX {
                                    self.visual_events.push(VisualEvent {
                                        ev_type: if is_fly || self.static_is_start_fly[p_idx] > 0.5
                                        {
                                            EV_AIR_WAVE
                                        } else {
                                            EV_WAVE_SPAWN
                                        },
                                        t_sec: self.elapsed_s,
                                        r: r as u8,
                                        c: c as u8,
                                        is_fly: if is_fly || self.static_is_start_fly[p_idx] > 0.5 {
                                            1.0
                                        } else {
                                            0.0
                                        },
                                        weight: if self.enemy_elite[p_idx] > 0.5 {
                                            2.5
                                        } else {
                                            1.0
                                        },
                                        from_prev_trial: false,
                                    });
                                }
                            }
                            self.prev_spawn_enemy_active[p_idx] = true;
                        } else {
                            self.prev_spawn_enemy_active[p_idx] = false;
                        }
                    }
                }
            }
            self.last_cv2_boss_count = boss_tiles_cnt;
            // 同步刷新 V13 本试次高危承压图（`cur_high_pressure_map`：按格取 `(1 - dist_norm) * 0.5 + 0.25` 最大值，上限 2.0，对齐 `sim_worker_v13.mjs:1242-1251`）
            for r in 0..h {
                for c in 0..w {
                    let p_idx = r * V7_GRID_W_PAD + c;
                    if self.ground_enemy[p_idx] + self.air_enemy[p_idx] > 0.0 {
                        let dist_norm = self.static_ch0_6[6 * V7_TILES_PAD + p_idx].clamp(0.0, 1.0);
                        let p_val = ((1.0 - dist_norm) * 0.5 + 0.25).min(2.0);
                        if p_val > self.cur_high_pressure_map[p_idx] {
                            self.cur_high_pressure_map[p_idx] = p_val;
                        }
                    }
                }
            }
            if let Some((_, coord)) = nearest_enemy_to_goal {
                self.last_enemy_tile = Some(coord);
            }
            self.baseline_frames = self.baseline_frames.saturating_add(1);
            self.has_prev_frame = true;
            self.last_active_enemies = active_enemies as u32;
            self.last_skill_ready_tiles = skill_ready_tiles;

            // 4.4) 追踪已部署槽位的金色技能就绪皇冠连续命中帧数（供 B6.5 未校验技能安全兜底）
            for k in 0..model_slots {
                if let Some(unit) = self.deployed_slots_obs[k] {
                    let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
                    if self.ally_skill_ready[p_idx] {
                        self.slot_crown_streak[k] = self.slot_crown_streak[k].saturating_add(1);
                    } else {
                        self.slot_crown_streak[k] = 0;
                    }
                } else {
                    self.slot_crown_streak[k] = 0;
                }
            }

            // 4.5) 4 FPS 槽位 3 帧中值血量滤波 + 视觉远程受击启发式追踪（零堆分配）
            // 为什么在写回 grid[12] / squad[d_off+4] 与检测掉血前做 3 帧中值：
            // 技能特效闪光常在单帧内截断或遮挡血条导致虚假低血量尖刺，3 帧中值能零响应滤除单帧毛刺，
            // 同时对连续 2 帧真实掉血在 <=0.5s（4 FPS）内全量响应，不遗漏远程受击事件。
            for k in 0..model_slots {
                let Some(unit) = self.deployed_slots_obs[k] else {
                    self.slot_hp_ring[k].reset();
                    self.slot_hp_ring_tile[k] = None;
                    self.prev_slot_hp[k] = None;
                    self.hp_samples[k] = [None; 4];
                    continue;
                };
                let ur = unit.row as usize;
                let uc = unit.col as usize;
                let p_idx = ur * V7_GRID_W_PAD + uc;
                let coord = (unit.row, unit.col);
                if self.slot_hp_ring_tile[k] != Some(coord) {
                    self.slot_hp_ring[k].reset();
                    self.slot_hp_ring_tile[k] = Some(coord);
                    self.prev_slot_hp[k] = None;
                    self.hp_samples[k] = [None; 4];
                }
                let raw_hp = self.ally_hp[p_idx].clamp(0.0, 1.0);
                let cur_hp = self.slot_hp_ring[k].push_and_median(raw_hp);
                self.ally_hp[p_idx] = cur_hp;
                if cur_hp > 0.0 {
                    self.record_slot_hp_sample(k, eff_wall_ms, cur_hp);
                    if self.last_tile_cyan_hits[p_idx] >= 1 {
                        self.min_deployed_hp_seen = Some(
                            self.min_deployed_hp_seen
                                .map_or(cur_hp, |prev| prev.min(cur_hp)),
                        );
                    }
                }
                self.ally_injured[p_idx] = if tile_unhealable[p_idx] {
                    0.0
                } else {
                    0.35 + (1.0 - cur_hp)
                };

                let mut local_foes = self.ground_enemy[p_idx];
                if uc > 0 {
                    local_foes += self.ground_enemy[p_idx - 1];
                }
                if uc + 1 < w {
                    local_foes += self.ground_enemy[p_idx + 1];
                }
                if ur > 0 {
                    local_foes += self.ground_enemy[(ur - 1) * V7_GRID_W_PAD + uc];
                }
                if ur + 1 < h {
                    local_foes += self.ground_enemy[(ur + 1) * V7_GRID_W_PAD + uc];
                }

                if let Some(prev_hp) = self.prev_slot_hp[k] {
                    if (prev_hp - cur_hp) >= RANGED_HIT_HP_DROP_MIN && local_foes == 0.0 {
                        self.slot_last_ranged_hit_s[k] = Some(self.elapsed_s);
                        // 在受击友方周围 3×3 合法格累计远程火力威胁（维持 3.0s，写入 grid[36] 时再除以 3.0）
                        for dr in -1..=1isize {
                            for dc in -1..=1isize {
                                let nr = ur as isize + dr;
                                let nc = uc as isize + dc;
                                if nr >= 0 && nr < h as isize && nc >= 0 && nc < w as isize {
                                    let npk = (nr as usize) * V7_GRID_W_PAD + (nc as usize);
                                    let prev_w = match self.recent_ranged_hit_tiles[npk] {
                                        Some((t0, w0))
                                            if self.elapsed_s - t0 <= RANGED_HIT_WINDOW_S =>
                                        {
                                            w0
                                        }
                                        _ => 0.0,
                                    };
                                    self.recent_ranged_hit_tiles[npk] =
                                        Some((self.elapsed_s, (prev_w + 1.0).min(3.0)));
                                }
                            }
                        }
                    }
                }
                self.prev_slot_hp[k] = Some(cur_hp);
            }
            // 更新全试次未阻挡敌人距蓝门最小格距裕度（用于 Clean-3★ 物理裕度判据）
            let (cur_min_unblocked, _) = self.crisis_metrics();
            if cur_min_unblocked.is_finite() {
                self.min_unblocked_dist_tiles =
                    self.min_unblocked_dist_tiles.min(cur_min_unblocked);
            }
        }

        // V11/V12/V13 1 Hz 门控的中间帧：已完成全部 4 FPS 视觉采样与探针更新，非危机前瞻时直接跳过张量构建
        if !build_tensors
            && !(build_if_crisis
                && self.is_crisis_with_config(eff_wall_ms, policy_cfg, high_alert))
        {
            return CombatObsView::None;
        }

        if matches!(
            self.model_version,
            CombatModelVersion::V12 | CombatModelVersion::V13
        ) {
            let is_v13 = self.model_version == CombatModelVersion::V13;
            self.fill_v12_or_v13_batch(
                is_v13,
                h,
                w,
                cols,
                dp_rate_per_sec,
                deploy_limit,
                deployed_count,
                active_enemies,
                &dock_deployable,
                pending_deploy_slot,
                deploy_cooldown_mask,
            );
            return if is_v13 {
                CombatObsView::V13(&self.v12_batch)
            } else {
                CombatObsView::V12(&self.v12_batch)
            };
        }

        if self.model_version == CombatModelVersion::V11 {
            self.fill_v11_batch(
                h,
                w,
                cols,
                dp_rate_per_sec,
                deploy_limit,
                deployed_count,
                active_enemies,
                &dock_deployable,
                pending_deploy_slot,
                deploy_cooldown_mask,
            );
            return CombatObsView::V11(&self.v11_batch);
        }

        // 5) 填充 V7 grid[1, 32, 10, 14]（恢复静态通道并覆写动态通道 7..25、29..31）
        self.batch.grid.fill(0.0);
        self.batch.grid[..7 * V7_TILES_PAD].copy_from_slice(&self.static_ch0_6);
        self.batch.grid[26 * V7_TILES_PAD..27 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_highland);
        self.batch.grid[27 * V7_TILES_PAD..28 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_start_fly);
        self.batch.grid[28 * V7_TILES_PAD..29 * V7_TILES_PAD]
            .copy_from_slice(&self.static_air_path);

        // 先根据已确认部署干员（含真实朝向 dir）估算攻防覆盖场 atk_cov / heal_cov 与格点朝向表
        let mut slot_block_load = [0.0f32; V7_SQUAD_SLOTS];
        let mut tile_ally_dir = [1usize; V7_TILES_PAD];
        for k in 0..V7_SQUAD_SLOTS {
            let Some(unit) = self.deployed_slots_obs[k] else {
                continue;
            };
            let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
            let op = &self.squad_presets[k];
            let dir_idx = match unit.dir {
                CombatDirection::Up => 0usize,
                CombatDirection::Right => 1usize,
                CombatDirection::Down => 2usize,
                CombatDirection::Left => 3usize,
            };
            tile_ally_dir[p_idx] = dir_idx;
            for &tk in &self.op_reach[k][p_idx][dir_idx].pad_keys {
                let ti = tk as usize;
                if op.is_heal_pure {
                    self.heal_cov[ti] += 0.5;
                } else {
                    self.atk_cov[ti] += 0.33;
                }
            }
            // 同格或相邻地面存在敌人时估算阻挡负载
            let c = unit.col;
            let mut local_foes = self.ground_enemy[p_idx];
            if c + 1 < cols {
                local_foes += self.ground_enemy[p_idx + 1] * 0.5;
            }
            if c > 0 {
                local_foes += self.ground_enemy[p_idx - 1] * 0.5;
            }
            let cap = if op.is_melee { op.block_cnt.max(0.0) } else { 0.0 };
            if cap > 0.0 {
                slot_block_load[k] = (local_foes / cap).clamp(0.0, 1.5);
                let rem_blk = (cap - local_foes).max(0.0);
                self.batch.grid[14 * V7_TILES_PAD + p_idx] = slot_block_load[k];
                self.batch.grid[29 * V7_TILES_PAD + p_idx] = (rem_blk / 3.0).min(1.5);
            }
        }

        // 写入友方与敌方动态栅格通道 + 收集 Top-8 威胁实体候选
        let melee_blocker_tile = self.compute_melee_blocker_tiles();
        let hw_denom = (h + w).max(1) as f32;
        for r in 0..h {
            for c in 0..w {
                let p_idx = r * V7_GRID_W_PAD + c;
                if self.ally_present[p_idx] > 0.5 {
                    self.batch.grid[7 * V7_TILES_PAD + p_idx] = 1.0;
                    // ch8..11: 干员真实朝向 one-hot（0=UP, 1=RIGHT, 2=DOWN, 3=LEFT）
                    let d_ch = 8 + tile_ally_dir[p_idx].min(3);
                    self.batch.grid[d_ch * V7_TILES_PAD + p_idx] = 1.0;
                    self.batch.grid[12 * V7_TILES_PAD + p_idx] = self.ally_hp[p_idx];
                    self.batch.grid[13 * V7_TILES_PAD + p_idx] = if self.ally_skill_ready[p_idx] {
                        0.5
                    } else {
                        0.0
                    };
                }

                let g_cnt = self.ground_enemy[p_idx];
                let a_cnt = self.air_enemy[p_idx];
                let tot_e = g_cnt + a_cnt;
                if tot_e > 0.0 {
                    let is_blocked = if g_cnt > 0.0
                        && self.is_ground_tile_blocked(&melee_blocker_tile, r, c, h, w)
                    {
                        1.0
                    } else {
                        0.0
                    };
                    self.enemy_blocked[p_idx] = is_blocked;

                    let hp_r = self.enemy_hp[p_idx];
                    let is_elite = self.enemy_elite[p_idx];
                    let is_fly = if a_cnt > 0.0 { 1.0 } else { 0.0 };
                    let dist_norm = (self.static_dist_raw[p_idx] / hw_denom).clamp(0.0, 1.0);
                    let vis_threat = (1.0 - dist_norm).powi(2)
                        * (1.0 + is_elite + 0.5 * is_fly)
                        * (0.5 + 0.5 * hp_r);
                    let thr = vis_threat.min(3.0);

                    self.batch.grid[15 * V7_TILES_PAD + p_idx] = g_cnt.ln_1p() * 0.5;
                    self.batch.grid[16 * V7_TILES_PAD + p_idx] = a_cnt.ln_1p() * 0.5;
                    self.batch.grid[17 * V7_TILES_PAD + p_idx] = hp_r;
                    self.batch.grid[18 * V7_TILES_PAD + p_idx] = hp_r * tot_e;
                    self.batch.grid[19 * V7_TILES_PAD + p_idx] = is_blocked;
                    // visionCoarse 先验防抗值（与 obs_encoder_v7.mjs visionCoarse 域随机化分布一致）
                    self.batch.grid[20 * V7_TILES_PAD + p_idx] = 0.25;
                    self.batch.grid[21 * V7_TILES_PAD + p_idx] = 0.10;
                    self.batch.grid[22 * V7_TILES_PAD + p_idx] = is_elite;
                    self.batch.grid[25 * V7_TILES_PAD + p_idx] = thr;

                    self.enemy_cands.push(EnemyCandidate {
                        vis_threat: thr,
                        r: r as u8,
                        c: c as u8,
                        pad_idx: p_idx,
                        dist_norm,
                        hp_r,
                        is_fly,
                        is_blocked,
                        is_elite,
                        boss_tiebreak: self.last_cv2_boss_tile[p_idx],
                    });
                }

                let atk_c = self.atk_cov[p_idx].min(2.0);
                let heal_c = self.heal_cov[p_idx].min(2.0);
                let thr = self.batch.grid[25 * V7_TILES_PAD + p_idx];
                self.batch.grid[23 * V7_TILES_PAD + p_idx] = atk_c;
                self.batch.grid[24 * V7_TILES_PAD + p_idx] = heal_c;
                self.batch.grid[30 * V7_TILES_PAD + p_idx] = (thr - 0.5 * atk_c).max(0.0);
            }
        }

        // 6) 构造合法性掩码 mask_tile / mask_slot / mask_type 与 squad[8, 37] 动态通道
        self.batch.mask_type.fill(0.0);
        self.batch.mask_slot.fill(0.0);
        self.batch.mask_tile.fill(0.0);

        let mut ready_manual_count = 0usize;

        for k in 0..V7_SQUAD_SLOTS {
            let s_base = k * V7_SQUAD_FEAT;
            if !self.slot_active[k] {
                // `<8` 人编队的空槽位必须全零特征且禁止任何 Deploy/Skill/Retreat 动作掩码
                self.batch.squad[s_base..s_base + V7_SQUAD_FEAT].fill(0.0);
                continue;
            }
            let op = &self.squad_presets[k];
            let tracked_tile = self.deployed_slots_obs[k];
            let deployed = tracked_tile.is_some();
            let in_flight = pending_deploy_slot == Some(k as u8);
            // 部署失误退避冷却期直接清零 ready/mask_slot[0,k]，促使策略在下一决策步立即换选其他有效干员
            let on_cd = deploy_cooldown_mask.get(k).copied().unwrap_or(false);
            let ready = !deployed && !in_flight && !on_cd && dock_deployable[k];

            // 部署掩码：使用含再部署加费（1.0×/1.5×/2.0×）的有效部署费用，允许 ±2.0 潜能容差
            let eff_cost = self.effective_deploy_cost(k);
            let dp_ok = self.dp_est >= (eff_cost - 2.0).max(0.0);
            if ready && dp_ok && deployed_count < deploy_limit {
                let mut any_tile = false;
                let tile_base = k * V7_TILES_PAD;
                for r in 0..h {
                    for c in 0..w {
                        let p_idx = r * V7_GRID_W_PAD + c;
                        if self.ally_present[p_idx] > 0.5 {
                            continue;
                        }
                        let build_ok = (op.is_melee && self.static_ch0_6[1 * V7_TILES_PAD + p_idx] > 0.5)
                            || (op.is_ranged && self.static_ch0_6[2 * V7_TILES_PAD + p_idx] > 0.5);
                        if build_ok {
                            self.batch.mask_tile[tile_base + p_idx] = 1.0;
                            any_tile = true;
                        }
                    }
                }
                if any_tile {
                    self.batch.mask_slot[0 * V7_SQUAD_SLOTS + k] = 1.0;
                }
            }

            // 技能与撤退掩码铁律：mask_slot[1/2/3, k] 仅对已确认部署且坐标已知的槽位开放
            let mut hp_r = 0.0f32;
            let mut sp_r = 0.0f32;
            if let Some(unit) = tracked_tile {
                let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
                hp_r = self.ally_hp[p_idx].clamp(0.0, 1.0);
                sp_r = self.ally_sp[p_idx].clamp(0.0, 1.0);
                if !self.is_radial_in_backoff(k, self.last_frame_ts_ms) {
                    self.batch.mask_slot[3 * V7_SQUAD_SLOTS + k] = 1.0; // Retreat
                    // B6.5 安全兜底：未校验技能若连续 >=3 帧命中头顶金色就绪皇冠，放行手动开技能
                    let manual_ok =
                        op.is_manual || (!op.skill_verified && self.slot_crown_streak[k] >= 3);
                    if manual_ok && self.ally_skill_ready[p_idx] {
                        self.batch.mask_slot[1 * V7_SQUAD_SLOTS + k] = 1.0; // SkillOn
                        sp_r = 1.0;
                        ready_manual_count += 1;
                    }
                }
                // SkillOff 保守关闭（视觉难以单帧区分可关闭持续技，宁停不误关）
            }

            self.batch.squad[s_base..s_base + OP_STATIC_DIM]
                .copy_from_slice(&self.static_squad_feats[k]);
            let d_off = s_base + OP_STATIC_DIM;
            self.batch.squad[d_off + 0] = if ready { 1.0 } else { 0.0 };
            self.batch.squad[d_off + 1] = if deployed { 1.0 } else { 0.0 };
            self.batch.squad[d_off + 2] = if !deployed && !ready { 1.0 } else { 0.0 };
            self.batch.squad[d_off + 3] = ((self.dp_est - eff_cost) / 30.0).clamp(-1.0, 1.0);
            self.batch.squad[d_off + 4] = hp_r;
            self.batch.squad[d_off + 5] = sp_r;
            self.batch.squad[d_off + 6] = 0.0;
            self.batch.squad[d_off + 7] = 0.0;
            self.batch.squad[d_off + 8] = 0.0;
            self.batch.squad[d_off + 9] = 0.0;
            self.batch.squad[d_off + 10] = slot_block_load[k];
        }

        for t in 0..V7_MASK_TYPES {
            let any = (0..V7_SQUAD_SLOTS).any(|k| self.batch.mask_slot[t * V7_SQUAD_SLOTS + k] > 0.5);
            self.batch.mask_type[t] = if any { 1.0 } else { 0.0 };
        }

        // 7) 填充 glob[1, 19]
        let (life_ratio, kills_ratio, leaks_ratio, rem_wave_ratio) = self.hud_glob_ratios();
        self.batch.glob.fill(0.0);
        self.batch.glob[0] = (self.dp_est / 99.0).clamp(0.0, 1.0);
        self.batch.glob[1] = dp_rate_per_sec.clamp(0.0, 1.0);
        self.batch.glob[2] = life_ratio;
        self.batch.glob[3] = kills_ratio;
        self.batch.glob[4] = leaks_ratio;
        self.batch.glob[5] = (self.elapsed_s / 300.0).clamp(0.0, 1.0);
        self.batch.glob[6] =
            deploy_limit.saturating_sub(deployed_count) as f32 / deploy_limit.max(1) as f32;
        self.batch.glob[7] = (active_enemies as f32 / 15.0).min(1.0);
        self.batch.glob[8] = rem_wave_ratio;
        self.batch.glob[9] = deployed_count as f32 / V7_SQUAD_SLOTS as f32;
        self.batch.glob[10] = ready_manual_count as f32 / V7_SQUAD_SLOTS as f32;
        self.batch.glob[11] = (h * w) as f32 / V7_TILES_PAD as f32;
        // glob[12..18]: Try-2 跨试次记忆元数据（与 obs_encoder_v7.mjs 对齐）
        if self.trial_idx > 0 {
            let prev_cnt = self
                .visual_events
                .iter()
                .filter(|e| e.from_prev_trial)
                .count() as f32;
            self.batch.glob[12] = 1.0; // is_retry
            self.batch.glob[13] = (self.trial_idx as f32 / 3.0).min(1.0);
            self.batch.glob[14] = (prev_cnt / 20.0).min(1.0);
        }

        // 8) 填充 Top-8 高威胁实体 entities[1, 8, 16] + entity_tiles[1, 8]
        self.enemy_cands.sort_unstable_by(|a, b| {
            b.vis_threat
                .partial_cmp(&a.vis_threat)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.batch.entities.fill(0.0);
        self.batch.entity_tiles.fill(0);
        let top_n = self.enemy_cands.len().min(V7_ENTITIES_MAX);
        let h_norm = (h.saturating_sub(1)).max(1) as f32;
        let w_norm = (w.saturating_sub(1)).max(1) as f32;
        for i in 0..top_n {
            let e = self.enemy_cands[i];
            let eb = i * V7_ENTITY_FEAT;
            self.batch.entities[eb + 0] = e.r as f32 / h_norm;
            self.batch.entities[eb + 1] = e.c as f32 / w_norm;
            self.batch.entities[eb + 2] = e.dist_norm;
            self.batch.entities[eb + 3] = e.hp_r;
            self.batch.entities[eb + 4] = 0.0; // maxHpN (visionCoarse)
            self.batch.entities[eb + 5] = 0.0; // atkN (visionCoarse)
            self.batch.entities[eb + 6] = 0.25; // defN prior
            self.batch.entities[eb + 7] = 0.10; // resN prior
            self.batch.entities[eb + 8] = e.is_fly;
            self.batch.entities[eb + 9] = e.is_blocked;
            self.batch.entities[eb + 10] = e.is_elite;
            self.batch.entities[eb + 11] = 0.0; // isBoss
            self.batch.entities[eb + 12] = 0.0; // spdN (visionCoarse)
            self.batch.entities[eb + 13] = self.atk_cov[e.pad_idx].min(2.0);
            self.batch.entities[eb + 14] = self.heal_cov[e.pad_idx].min(2.0);
            self.batch.entities[eb + 15] = 1.0; // valid flag
            self.batch.entity_tiles[i] = e.pad_idx as i16;
        }

        // 9) 填充事件银行 events[1, 64, 15] + event_tiles[1, 64]
        self.batch.events.fill(0.0);
        self.batch.event_tiles.fill(0);
        let ev_n = self.visual_events.len().min(V7_EVENTS_MAX);
        for i in 0..ev_n {
            let ev = self.visual_events[i];
            let eb = i * V7_EVENT_FEAT;
            if ev.ev_type < 6 {
                self.batch.events[eb + ev.ev_type] = 1.0;
            }
            self.batch.events[eb + 6] = if ev.from_prev_trial { 1.0 } else { 0.0 };
            self.batch.events[eb + 7] = (ev.t_sec / 300.0).min(1.5);
            self.batch.events[eb + 8] = (ev.r as f32 / h_norm).clamp(0.0, 1.0);
            self.batch.events[eb + 9] = (ev.c as f32 / w_norm).clamp(0.0, 1.0);
            self.batch.events[eb + 10] = ev.is_fly;
            self.batch.events[eb + 11] = 0.25;
            self.batch.events[eb + 12] = 0.10;
            self.batch.events[eb + 13] = ev.weight.min(3.0);
            self.batch.events[eb + 14] = 1.0; // valid flag
            self.batch.event_tiles[i] = ((ev.r as usize) * V7_GRID_W_PAD + (ev.c as usize)) as i16;
        }

        // 10) 更新动态 dir_bias_f32[1, 8, 140, 4, 8]（仅更新当前可部署槽位的合法地块）
        self.batch.dir_bias_f32.fill(0.0);
        for k in 0..V7_SQUAD_SLOTS {
            if self.batch.mask_slot[0 * V7_SQUAD_SLOTS + k] < 0.5 {
                continue;
            }
            let op = &self.squad_presets[k];
            let slot_base = k * V7_TILES_PAD * V7_DIRS * V7_DIR_BIAS_FEAT;
            let mask_base = k * V7_TILES_PAD;

            for r in 0..h {
                for c in 0..w {
                    let t = r * V7_GRID_W_PAD + c;
                    if self.batch.mask_tile[mask_base + t] < 0.5 {
                        continue;
                    }
                    let ground_exp = if op.is_ranged && self.static_is_highland[t] < 0.5 {
                        if self.static_ground_path[t] > 0.0 {
                            1.0
                        } else {
                            0.5
                        }
                    } else {
                        0.0
                    };
                    let t_base = slot_base + t * V7_DIRS * V7_DIR_BIAS_FEAT;

                    for d in 0..V7_DIRS {
                        let r_info = &self.op_reach[k][t][d];
                        let db = t_base + d * V7_DIR_BIAS_FEAT;

                        if op.is_heal_pure {
                            // 纯医疗干员严禁被敌人/道路吸引，仅依据友方治疗覆盖与可站位近战格评分
                            let mut heal_val = 0.0f32;
                            for &tk in &r_info.pad_keys {
                                let ti = tk as usize;
                                if self.ally_present[ti] > 0.5 {
                                    let boost = if self.heal_cov[ti] < 0.1 { 2.0 } else { 0.7 };
                                    heal_val += self.ally_injured[ti] * boost;
                                }
                            }
                            heal_val = heal_val / 2.5 + r_info.melee_tile_cov * 0.18;
                            self.batch.dir_bias_f32[db + 5] = heal_val.min(3.5);
                            self.batch.dir_bias_f32[db + 7] = ground_exp;
                            continue;
                        }

                        let mut g_f = 0.0f32;
                        let mut a_f = 0.0f32;
                        let mut max_def = 0.0f32;
                        let mut max_res = 0.0f32;
                        let mut inj_a = 0.0f32;
                        let mut uncov_urg = 0.0f32;

                        for &tk in &r_info.pad_keys {
                            let ti = tk as usize;
                            g_f += self.ground_enemy[ti];
                            if op.can_hit_air {
                                a_f += self.air_enemy[ti];
                            }
                            if self.ground_enemy[ti] + self.air_enemy[ti] > 0.0 {
                                max_def = max_def.max(0.25);
                                max_res = max_res.max(0.10);
                            }
                            inj_a += self.ally_injured[ti];
                            let urg_w = if op.can_hit_air {
                                self.static_urg_decay_both[ti]
                            } else {
                                self.static_urg_decay_ground[ti]
                            };
                            if urg_w > 0.0 {
                                uncov_urg += urg_w / (1.0 + self.atk_cov[ti]);
                            }
                        }
                        if op.drops_block_on_skill {
                            uncov_urg *= 0.15;
                        }

                        self.batch.dir_bias_f32[db + 0] = r_info.path_cov;
                        self.batch.dir_bias_f32[db + 1] = (g_f / 3.0).min(2.5);
                        self.batch.dir_bias_f32[db + 2] = (a_f / 2.0).min(2.5);
                        self.batch.dir_bias_f32[db + 3] = max_def;
                        self.batch.dir_bias_f32[db + 4] = max_res;
                        self.batch.dir_bias_f32[db + 5] = (inj_a / 3.0).min(2.5);
                        self.batch.dir_bias_f32[db + 6] = (uncov_urg / 5.0).min(3.5);
                        self.batch.dir_bias_f32[db + 7] = ground_exp;
                    }
                }
            }
        }

        // 防御性检查：保证 grid 通道数与批次长度完全一致
        debug_assert_eq!(self.batch.grid.len(), V7_GRID_CHANNELS * V7_TILES_PAD);
        CombatObsView::V7(&self.batch)
    }

    /// 原地组装严格对齐 `obs_encoder_v11.mjs` (`visionCoarse`) 契约的 13 个单帧 V11 观测张量（零堆分配）。
    #[allow(clippy::too_many_arguments)]
    fn fill_v11_batch(
        &mut self,
        h: usize,
        w: usize,
        cols: u8,
        dp_rate_per_sec: f32,
        deploy_limit: usize,
        deployed_count: usize,
        active_enemies: usize,
        dock_deployable: &[bool; MAX_SQUAD_SLOTS],
        pending_deploy_slot: Option<u8>,
        deploy_cooldown_mask: &[bool],
    ) {
        // 1) 重置动态栅格并恢复静态地形通道（ch0..6, ch26..28, ch31 Try-2 fail heatmap）
        self.v11_batch.grid.fill(0.0);
        self.v11_batch.grid[..7 * V7_TILES_PAD].copy_from_slice(&self.static_ch0_6);
        self.v11_batch.grid[26 * V7_TILES_PAD..27 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_highland);
        self.v11_batch.grid[27 * V7_TILES_PAD..28 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_start_fly);
        self.v11_batch.grid[28 * V7_TILES_PAD..29 * V7_TILES_PAD]
            .copy_from_slice(&self.static_air_path);
        self.v11_batch.grid[31 * V7_TILES_PAD..32 * V7_TILES_PAD]
            .copy_from_slice(&self.prev_fail_heatmap);

        self.phys_dps_cov.fill(0.0);
        self.arts_dps_cov.fill(0.0);
        self.heal_dps_cov.fill(0.0);
        self.anti_air_cov.fill(0.0);
        self.ranged_threat_tile.fill(0.0);
        self.ally_aggro_tile.fill(0.0);
        self.vis_threat_tile.fill(0.0);

        // 2) 计算已部署干员的基础攻防覆盖、分类 DPS 覆盖（grid[32..35]）、阻挡负载与仇恨顺位（grid[37]）
        let mut slot_block_load = [0.0f32; V7_SQUAD_SLOTS];
        let mut tile_ally_dir = [1usize; V7_TILES_PAD];
        let mut deployed_order = [0usize; V7_SQUAD_SLOTS];
        let mut dep_n = 0usize;

        for k in 0..V7_SQUAD_SLOTS {
            let Some(unit) = self.deployed_slots_obs[k] else {
                continue;
            };
            deployed_order[dep_n] = k;
            dep_n += 1;

            let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
            let op = &self.squad_presets[k];
            let dir_idx = match unit.dir {
                CombatDirection::Up => 0usize,
                CombatDirection::Right => 1usize,
                CombatDirection::Down => 2usize,
                CombatDirection::Left => 3usize,
            };
            tile_ally_dir[p_idx] = dir_idx;
            let dps = op.base_dps_norm();

            // 基础射程（对应 visionCoarse 中 visInSkill=false）累计 atk/heal 与四类 DPS 覆盖
            for &tk in &self.op_reach[k][p_idx][dir_idx].pad_keys {
                let ti = tk as usize;
                if op.is_heal_pure {
                    self.heal_cov[ti] += 0.5;
                    self.heal_dps_cov[ti] += dps;
                } else {
                    self.atk_cov[ti] += 0.33;
                    if op.is_arts {
                        self.arts_dps_cov[ti] += dps;
                    } else {
                        self.phys_dps_cov[ti] += dps;
                    }
                    if op.can_hit_air {
                        self.anti_air_cov[ti] += dps;
                    }
                }
            }

            let c = unit.col;
            let mut local_foes = self.ground_enemy[p_idx];
            if c + 1 < cols {
                local_foes += self.ground_enemy[p_idx + 1] * 0.5;
            }
            if c > 0 {
                local_foes += self.ground_enemy[p_idx - 1] * 0.5;
            }
            let cap = if op.is_melee { op.block_cnt.max(0.0) } else { 0.0 };
            if cap > 0.0 {
                slot_block_load[k] = (local_foes / cap).clamp(0.0, 1.5);
                let rem_blk = (cap - local_foes).max(0.0);
                self.v11_batch.grid[14 * V7_TILES_PAD + p_idx] = slot_block_load[k];
                self.v11_batch.grid[29 * V7_TILES_PAD + p_idx] = (rem_blk / 3.0).min(1.5);
            }
        }

        // 按 deploy_seq 升序排列已部署槽位（最晚部署 rank 最高 = 1.0），合成 grid[37] 仇恨权重
        deployed_order[..dep_n].sort_unstable_by_key(|&k| {
            let seq = self.deployed_slots_obs[k].map_or(0, |u| u.deploy_seq);
            (seq, k)
        });
        let mut slot_deploy_order_rank = [0.0f32; V7_SQUAD_SLOTS];
        let mut slot_eff_taunt = [0.0f32; V7_SQUAD_SLOTS];
        for (rank, &k) in deployed_order[..dep_n].iter().enumerate() {
            let rank_norm = (rank + 1) as f32 / dep_n as f32;
            let taunt_norm = self.squad_presets[k].base_taunt_norm();
            slot_deploy_order_rank[k] = rank_norm;
            slot_eff_taunt[k] = taunt_norm;
            if let Some(unit) = self.deployed_slots_obs[k] {
                let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
                self.ally_aggro_tile[p_idx] = (0.5 * rank_norm + 0.5 * taunt_norm).clamp(0.05, 1.0);
            }
        }

        // 3) 写入 V11 动态栅格通道（严格 visionCoarse：ch22=0、ch25 按 is_elite=0 计算、ch32..37 覆盖与威胁）
        let melee_blocker_tile = self.compute_melee_blocker_tiles();
        let hw_denom = (h + w).max(1) as f32;
        for r in 0..h {
            for c in 0..w {
                let p_idx = r * V7_GRID_W_PAD + c;
                if self.ally_present[p_idx] > 0.5 {
                    self.v11_batch.grid[7 * V7_TILES_PAD + p_idx] = 1.0;
                    let d_ch = 8 + tile_ally_dir[p_idx].min(3);
                    self.v11_batch.grid[d_ch * V7_TILES_PAD + p_idx] = 1.0;
                    self.v11_batch.grid[12 * V7_TILES_PAD + p_idx] = self.ally_hp[p_idx];
                    self.v11_batch.grid[13 * V7_TILES_PAD + p_idx] =
                        if self.ally_skill_ready[p_idx] { 0.5 } else { 0.0 };
                }

                let g_cnt = self.ground_enemy[p_idx];
                let a_cnt = self.air_enemy[p_idx];
                let tot_e = g_cnt + a_cnt;
                if tot_e > 0.0 {
                    let is_blocked = if g_cnt > 0.0
                        && self.is_ground_tile_blocked(&melee_blocker_tile, r, c, h, w)
                    {
                        1.0
                    } else {
                        0.0
                    };
                    self.enemy_blocked[p_idx] = is_blocked;

                    let hp_r = self.enemy_hp[p_idx];
                    let is_fly = if a_cnt > 0.0 { 1.0 } else { 0.0 };
                    let dist_norm = (self.static_dist_raw[p_idx] / hw_denom).clamp(0.0, 1.0);
                    // V11 visionCoarse 严格屏蔽 is_elite，威胁度按 is_elite = 0.0 计算
                    let vis_threat =
                        ((1.0 - dist_norm).powi(2) * (1.0 + 0.5 * is_fly) * (0.5 + 0.5 * hp_r))
                            .min(3.0);
                    self.vis_threat_tile[p_idx] = vis_threat;

                    self.v11_batch.grid[15 * V7_TILES_PAD + p_idx] = g_cnt.ln_1p() * 0.5;
                    self.v11_batch.grid[16 * V7_TILES_PAD + p_idx] = a_cnt.ln_1p() * 0.5;
                    self.v11_batch.grid[17 * V7_TILES_PAD + p_idx] = hp_r;
                    self.v11_batch.grid[18 * V7_TILES_PAD + p_idx] = hp_r * tot_e;
                    self.v11_batch.grid[19 * V7_TILES_PAD + p_idx] = is_blocked;
                    self.v11_batch.grid[20 * V7_TILES_PAD + p_idx] = self.avg_def_norm;
                    self.v11_batch.grid[21 * V7_TILES_PAD + p_idx] = self.avg_res_norm;
                    self.v11_batch.grid[22 * V7_TILES_PAD + p_idx] = 0.0;
                    self.v11_batch.grid[25 * V7_TILES_PAD + p_idx] = vis_threat;

                    self.enemy_cands.push(EnemyCandidate {
                        vis_threat,
                        r: r as u8,
                        c: c as u8,
                        pad_idx: p_idx,
                        dist_norm,
                        hp_r,
                        is_fly,
                        is_blocked,
                        is_elite: 0.0,
                        boss_tiebreak: self.last_cv2_boss_tile[p_idx],
                    });
                }

                let atk_c = self.atk_cov[p_idx].min(2.0);
                let heal_c = self.heal_cov[p_idx].min(2.0);
                let thr = self.vis_threat_tile[p_idx];
                self.v11_batch.grid[23 * V7_TILES_PAD + p_idx] = atk_c;
                self.v11_batch.grid[24 * V7_TILES_PAD + p_idx] = heal_c;
                self.v11_batch.grid[30 * V7_TILES_PAD + p_idx] = (thr - 0.5 * atk_c).max(0.0);

                self.v11_batch.grid[32 * V7_TILES_PAD + p_idx] = self.phys_dps_cov[p_idx].min(4.0);
                self.v11_batch.grid[33 * V7_TILES_PAD + p_idx] = self.arts_dps_cov[p_idx].min(4.0);
                self.v11_batch.grid[34 * V7_TILES_PAD + p_idx] = self.heal_dps_cov[p_idx].min(4.0);
                self.v11_batch.grid[35 * V7_TILES_PAD + p_idx] = self.anti_air_cov[p_idx].min(4.0);

                let ranged_raw = match self.recent_ranged_hit_tiles[p_idx] {
                    Some((t0, w0)) if self.elapsed_s - t0 <= RANGED_HIT_WINDOW_S => w0,
                    _ => 0.0,
                };
                self.ranged_threat_tile[p_idx] = ranged_raw;
                // 对齐 obs_encoder_v11.mjs:1370：单格远程火力累计值除以 3.0 归一化至 [0.0, 1.0]
                self.v11_batch.grid[36 * V7_TILES_PAD + p_idx] = (ranged_raw / 3.0).clamp(0.0, 1.0);
                self.v11_batch.grid[37 * V7_TILES_PAD + p_idx] = self.ally_aggro_tile[p_idx];
            }
        }

        // 4) 构造合法性掩码、squad_tiles[8] 与 squad[8, 59]（45 静态 + 14 动态）
        self.v11_batch.mask_type.fill(0.0);
        self.v11_batch.mask_slot.fill(0.0);
        self.v11_batch.mask_tile.fill(0.0);
        self.v11_batch.squad_tiles.fill(0);

        let mut ready_manual_count = 0usize;
        for k in 0..V7_SQUAD_SLOTS {
            let s_base = k * V11_SQUAD_FEAT;
            if !self.slot_active[k] {
                // `<8` 人编队的空槽位全零特征与全零掩码，避免模型误触空槽
                self.v11_batch.squad[s_base..s_base + V11_SQUAD_FEAT].fill(0.0);
                continue;
            }
            let op = &self.squad_presets[k];
            let tracked_tile = self.deployed_slots_obs[k];
            let deployed = tracked_tile.is_some();
            let in_flight = pending_deploy_slot == Some(k as u8);
            // 部署失误退避冷却期直接清零 ready/mask_slot[0,k]，促使策略在下一决策步立即换选其他有效干员
            let on_cd = deploy_cooldown_mask.get(k).copied().unwrap_or(false);
            let ready = !deployed && !in_flight && !on_cd && dock_deployable[k];

            // 白字费用徽章视觉判定就绪时使用含再部署加费（1.0×/1.5×/2.0×）的有效费用，允许 ±2.0 潜能容差
            let eff_cost = self.effective_deploy_cost(k);
            let dp_ok = self.dp_est >= (eff_cost - 2.0).max(0.0);
            if ready && dp_ok && deployed_count < deploy_limit {
                let mut any_tile = false;
                let tile_base = k * V7_TILES_PAD;
                for r in 0..h {
                    for c in 0..w {
                        let p_idx = r * V7_GRID_W_PAD + c;
                        if self.ally_present[p_idx] > 0.5 {
                            continue;
                        }
                        let build_ok = (op.is_melee
                            && self.static_ch0_6[1 * V7_TILES_PAD + p_idx] > 0.5)
                            || (op.is_ranged
                                && self.static_ch0_6[2 * V7_TILES_PAD + p_idx] > 0.5);
                        if build_ok {
                            self.v11_batch.mask_tile[tile_base + p_idx] = 1.0;
                            any_tile = true;
                        }
                    }
                }
                if any_tile {
                    self.v11_batch.mask_slot[0 * V7_SQUAD_SLOTS + k] = 1.0;
                }
            }

            let mut hp_r = 0.0f32;
            let mut sp_r = 0.0f32;
            if let Some(unit) = tracked_tile {
                let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
                self.v11_batch.squad_tiles[k] = p_idx as i16;
                hp_r = self.ally_hp[p_idx].clamp(0.0, 1.0);
                sp_r = self.ally_sp[p_idx].clamp(0.0, 1.0);
                if !self.is_radial_in_backoff(k, self.last_frame_ts_ms) {
                    self.v11_batch.mask_slot[3 * V7_SQUAD_SLOTS + k] = 1.0;
                    // B6.5 安全兜底：未校验技能若连续 >=3 帧命中头顶金色就绪皇冠，放行手动开技能
                    let manual_ok =
                        op.is_manual || (!op.skill_verified && self.slot_crown_streak[k] >= 3);
                    if manual_ok && self.ally_skill_ready[p_idx] {
                        self.v11_batch.mask_slot[1 * V7_SQUAD_SLOTS + k] = 1.0;
                        sp_r = 1.0;
                        ready_manual_count += 1;
                    }
                }
            }

            let is_redeploying = !deployed && self.slot_retreat_or_death_s[k].is_some();
            let redeploy_rem_norm = if is_redeploying {
                let t0 = self.slot_retreat_or_death_s[k].unwrap();
                let respawn_s = if op.is_fast_redeploy { 18.0 } else { 70.0 };
                ((respawn_s - (self.elapsed_s - t0)).max(0.0) / 70.0).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let under_ranged_fire = if deployed
                && self.slot_last_ranged_hit_s[k]
                    .is_some_and(|t0| self.elapsed_s - t0 <= RANGED_HIT_WINDOW_S)
            {
                1.0
            } else {
                0.0
            };

            self.v11_batch.squad[s_base..s_base + V11_OP_STATIC_DIM]
                .copy_from_slice(&self.static_v11_squad_feats[k]);
            let d_off = s_base + V11_OP_STATIC_DIM;
            self.v11_batch.squad[d_off + 0] = if ready { 1.0 } else { 0.0 };
            self.v11_batch.squad[d_off + 1] = if deployed { 1.0 } else { 0.0 };
            // 仅在记录过撤退/阵亡进入再部署冷却时置 1.0，避免把开局缺费灰卡误标为再部署中
            self.v11_batch.squad[d_off + 2] = if is_redeploying { 1.0 } else { 0.0 };
            self.v11_batch.squad[d_off + 3] = ((self.dp_est - eff_cost) / 30.0).clamp(-1.0, 1.0);
            self.v11_batch.squad[d_off + 4] = hp_r;
            self.v11_batch.squad[d_off + 5] = sp_r;
            self.v11_batch.squad[d_off + 6] = 0.0; // in_skill_flag (visionCoarse masked)
            self.v11_batch.squad[d_off + 7] = 0.0; // ammo_r (visionCoarse masked)
            self.v11_batch.squad[d_off + 8] = redeploy_rem_norm;
            self.v11_batch.squad[d_off + 9] = 0.0; // can_stop_active (visionCoarse masked)
            self.v11_batch.squad[d_off + 10] = slot_block_load[k];
            self.v11_batch.squad[d_off + 11] = if deployed { slot_deploy_order_rank[k] } else { 0.0 };
            self.v11_batch.squad[d_off + 12] = if deployed { slot_eff_taunt[k] } else { 0.0 };
            self.v11_batch.squad[d_off + 13] = under_ranged_fire;
        }

        for t in 0..V7_MASK_TYPES {
            let any = (0..V7_SQUAD_SLOTS)
                .any(|k| self.v11_batch.mask_slot[t * V7_SQUAD_SLOTS + k] > 0.5);
            self.v11_batch.mask_type[t] = if any { 1.0 } else { 0.0 };
        }

        // 5) 填充 glob[1, 27]（严格对齐 visionCoarse 与 8 维 stage_preview）
        let (life_ratio, kills_ratio, leaks_ratio, rem_wave_ratio) = self.hud_glob_ratios();
        self.v11_batch.glob.fill(0.0);
        self.v11_batch.glob[0] = (self.dp_est / 99.0).clamp(0.0, 1.0);
        self.v11_batch.glob[1] = dp_rate_per_sec.clamp(0.0, 1.0);
        self.v11_batch.glob[2] = life_ratio;
        self.v11_batch.glob[3] = kills_ratio;
        self.v11_batch.glob[4] = leaks_ratio;
        self.v11_batch.glob[5] = (self.elapsed_s / 300.0).clamp(0.0, 1.0);
        self.v11_batch.glob[6] =
            (deploy_limit.saturating_sub(deployed_count) as f32 / deploy_limit.max(1) as f32)
                .clamp(0.0, 1.0);
        self.v11_batch.glob[7] = (active_enemies as f32 / 15.0).min(1.0);
        self.v11_batch.glob[8] = rem_wave_ratio;
        self.v11_batch.glob[9] = (deployed_count as f32 / V7_SQUAD_SLOTS as f32).clamp(0.0, 1.0);
        self.v11_batch.glob[10] =
            (ready_manual_count as f32 / V7_SQUAD_SLOTS as f32).clamp(0.0, 1.0);
        self.v11_batch.glob[11] = ((h * w) as f32 / V7_TILES_PAD as f32).clamp(0.0, 1.0);
        self.v11_batch.glob[12] = (self.trial_idx as f32 / 3.0).min(1.0);
        // glob[13..15], glob[17] 保持 0.0（visionCoarse 未观测）
        if self.trial_idx > 0 {
            let mut prev_spawns = 0u32;
            let mut prev_air = 0u32;
            for ev in &self.visual_events {
                if ev.from_prev_trial
                    && (ev.ev_type == EV_WAVE_SPAWN || ev.ev_type == EV_AIR_WAVE)
                {
                    prev_spawns += 1;
                    if ev.ev_type == EV_AIR_WAVE {
                        prev_air += 1;
                    }
                }
            }
            if prev_spawns > 0 {
                self.v11_batch.glob[16] = (prev_air as f32 / prev_spawns as f32).clamp(0.0, 1.0);
            }
            self.v11_batch.glob[18] = (self.prev_trial_end_s / 300.0).clamp(0.0, 1.0);
        }
        for i in 0..8 {
            self.v11_batch.glob[19 + i] = self.stage_preview[i].clamp(0.0, 2.0);
        }

        // 6) 填充 Top-8 高威胁实体 entities[1, 8, 18] + entity_tiles[1, 8]（valid 移至 index 17）
        self.enemy_cands.sort_unstable_by(|a, b| {
            b.vis_threat
                .partial_cmp(&a.vis_threat)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.v11_batch.entities.fill(0.0);
        self.v11_batch.entity_tiles.fill(0);
        let top_n = self.enemy_cands.len().min(V7_ENTITIES_MAX);
        let h_norm = (h.saturating_sub(1)).max(1) as f32;
        let w_norm = (w.saturating_sub(1)).max(1) as f32;
        for i in 0..top_n {
            let e = self.enemy_cands[i];
            let eb = i * V11_ENTITY_FEAT;
            self.v11_batch.entities[eb + 0] = e.r as f32 / h_norm;
            self.v11_batch.entities[eb + 1] = e.c as f32 / w_norm;
            self.v11_batch.entities[eb + 2] = e.dist_norm;
            self.v11_batch.entities[eb + 3] = e.hp_r;
            self.v11_batch.entities[eb + 4] = 0.0; // maxHpN masked
            self.v11_batch.entities[eb + 5] = 0.0; // atkN masked
            self.v11_batch.entities[eb + 6] = self.avg_def_norm;
            self.v11_batch.entities[eb + 7] = self.avg_res_norm;
            self.v11_batch.entities[eb + 8] = e.is_fly;
            self.v11_batch.entities[eb + 9] = e.is_blocked;
            self.v11_batch.entities[eb + 10] = 0.0; // is_elite masked
            self.v11_batch.entities[eb + 11] = 0.0; // is_boss masked
            self.v11_batch.entities[eb + 12] = 0.0; // spdN masked
            self.v11_batch.entities[eb + 13] = self.atk_cov[e.pad_idx].min(2.0);
            self.v11_batch.entities[eb + 14] = self.heal_cov[e.pad_idx].min(2.0);
            self.v11_batch.entities[eb + 15] = 0.0; // is_ranged_enemy
            self.v11_batch.entities[eb + 16] = 0.0; // enemy_range_norm
            self.v11_batch.entities[eb + 17] = 1.0; // valid flag
            self.v11_batch.entity_tiles[i] = e.pad_idx as i16;
        }

        // 7) 填充事件银行 events[1, 64, 15] + event_tiles[1, 64]
        self.v11_batch.events.fill(0.0);
        self.v11_batch.event_tiles.fill(0);
        let ev_n = self.visual_events.len().min(V7_EVENTS_MAX);
        for i in 0..ev_n {
            let ev = self.visual_events[i];
            let eb = i * V7_EVENT_FEAT;
            if ev.ev_type < 6 {
                self.v11_batch.events[eb + ev.ev_type] = 1.0;
            }
            self.v11_batch.events[eb + 6] = if ev.from_prev_trial { 1.0 } else { 0.0 };
            self.v11_batch.events[eb + 7] = (ev.t_sec / 300.0).min(1.5);
            self.v11_batch.events[eb + 8] = (ev.r as f32 / h_norm).clamp(0.0, 1.0);
            self.v11_batch.events[eb + 9] = (ev.c as f32 / w_norm).clamp(0.0, 1.0);
            self.v11_batch.events[eb + 10] = ev.is_fly;
            self.v11_batch.events[eb + 11] = self.avg_def_norm;
            self.v11_batch.events[eb + 12] = self.avg_res_norm;
            self.v11_batch.events[eb + 13] = ev.weight.min(3.0);
            self.v11_batch.events[eb + 14] = 1.0;
            self.v11_batch.event_tiles[i] =
                ((ev.r as usize) * V7_GRID_W_PAD + (ev.c as usize)) as i16;
        }

        // 8) 填充 5D u8 dir_bias[1, 8, 140, 4, 12]（严格清零全部非法槽位与非法地块）
        self.v11_batch.dir_bias_u8.fill(0);
        let mut total_fail_heatmap = 0.0f32;
        for r in 0..h {
            for c in 0..w {
                total_fail_heatmap += self.prev_fail_heatmap[r * V7_GRID_W_PAD + c];
            }
        }
        for k in 0..V7_SQUAD_SLOTS {
            if self.v11_batch.mask_slot[0 * V7_SQUAD_SLOTS + k] < 0.5 {
                continue;
            }
            let op = &self.squad_presets[k];
            let slot_base = k * V7_TILES_PAD * V7_DIRS * V11_DIR_BIAS_FEAT;
            let mask_base = k * V7_TILES_PAD;

            for r in 0..h {
                for c in 0..w {
                    let t = r * V7_GRID_W_PAD + c;
                    if self.v11_batch.mask_tile[mask_base + t] < 0.5 {
                        continue;
                    }
                    let ground_exp = if op.is_ranged && self.static_is_highland[t] < 0.5 {
                        if self.static_ground_path[t] > 0.0 {
                            1.0
                        } else {
                            0.5
                        }
                    } else {
                        0.0
                    };

                    // 纯医疗槽位仅需每格计算一次局部威胁暴露度（d² <= 4 核加权：d²==0 -> 1.0, d²<=2 -> 0.5, 2<d²<=4 -> 0.25）
                    let tile_threat_exp = if op.is_heal_pure {
                        let mut acc = 0.0f32;
                        for dr in -2..=2isize {
                            for dc in -2..=2isize {
                                let d2 = dr * dr + dc * dc;
                                if d2 > 4 {
                                    continue;
                                }
                                let nr = r as isize + dr;
                                let nc = c as isize + dc;
                                if nr >= 0 && nr < h as isize && nc >= 0 && nc < w as isize {
                                    let npk = (nr as usize) * V7_GRID_W_PAD + (nc as usize);
                                    let w_d = if d2 == 0 {
                                        1.0
                                    } else if d2 <= 2 {
                                        0.5
                                    } else {
                                        0.25
                                    };
                                    acc += self.vis_threat_tile[npk] * w_d;
                                }
                            }
                        }
                        acc.min(3.5)
                    } else {
                        0.0
                    };

                    let t_base = slot_base + t * V7_DIRS * V11_DIR_BIAS_FEAT;
                    for d in 0..V7_DIRS {
                        let r_info = &self.op_reach[k][t][d];
                        let db = t_base + d * V11_DIR_BIAS_FEAT;

                        let fail_heatmap_cov = if r_info.skill_range_all {
                            (total_fail_heatmap * 0.25).min(3.5)
                        } else {
                            (r_info
                                .union_pad_keys
                                .iter()
                                .map(|&pk| self.prev_fail_heatmap[pk as usize])
                                .sum::<f32>()
                                * 0.25)
                                .min(3.5)
                        };

                        if op.is_heal_pure {
                            let mut heal_sum = 0.0f32;
                            for &tk in &r_info.pad_keys {
                                let ti = tk as usize;
                                if self.ally_present[ti] > 0.5 {
                                    let boost = if self.heal_cov[ti] < 0.1 { 2.0 } else { 0.7 };
                                    heal_sum += self.ally_injured[ti] * boost;
                                }
                            }
                            let heal_val = (heal_sum * 0.4 + r_info.melee_tile_cov * 0.18).min(3.5);
                            let heal_skill_dim8 = if r_info.skill_range_all {
                                1.0
                            } else if !r_info.skill_pad_keys.is_empty() {
                                r_info.skill_melee_cov
                            } else {
                                0.0
                            };
                            self.v11_batch.dir_bias_u8[db + 4] = quant_dir_bias_u8(tile_threat_exp);
                            self.v11_batch.dir_bias_u8[db + 5] = quant_dir_bias_u8(heal_val);
                            self.v11_batch.dir_bias_u8[db + 7] = quant_dir_bias_u8(ground_exp);
                            self.v11_batch.dir_bias_u8[db + 8] = quant_dir_bias_u8(heal_skill_dim8);
                            self.v11_batch.dir_bias_u8[db + 9] = quant_dir_bias_u8(fail_heatmap_cov);
                            self.v11_batch.dir_bias_u8[db + 11] =
                                quant_dir_bias_u8(r_info.choke_cov);
                            continue;
                        }

                        let mut g_f = 0.0f32;
                        let mut a_f = 0.0f32;
                        let mut any_foes = false;
                        let mut inj_a = 0.0f32;
                        let mut uncov_urg = 0.0f32;

                        for &tk in &r_info.pad_keys {
                            let ti = tk as usize;
                            g_f += self.ground_enemy[ti];
                            if op.can_hit_air {
                                a_f += self.air_enemy[ti];
                            }
                            if self.ground_enemy[ti] + self.air_enemy[ti] > 0.0 {
                                any_foes = true;
                            }
                            inj_a += self.ally_injured[ti];
                            let urg_w = if op.can_hit_air {
                                self.static_urg_decay_both[ti]
                            } else {
                                self.static_urg_decay_ground[ti]
                            };
                            if urg_w > 0.0 {
                                uncov_urg += urg_w / (1.0 + self.atk_cov[ti]);
                            }
                        }
                        if op.drops_block_on_skill {
                            uncov_urg *= 0.15;
                        }

                        let skill_path_dim8 = if r_info.skill_range_all {
                            1.0
                        } else if !r_info.skill_pad_keys.is_empty() {
                            let mut skill_foes = 0.0f32;
                            for &tk in &r_info.skill_pad_keys {
                                let ti = tk as usize;
                                skill_foes += self.ground_enemy[ti];
                                if op.can_hit_air {
                                    skill_foes += self.air_enemy[ti];
                                }
                            }
                            (r_info.skill_path_cov + (skill_foes * (0.25 / 3.0)).min(0.5)).min(3.5)
                        } else {
                            r_info.path_cov
                        };

                        self.v11_batch.dir_bias_u8[db + 0] = quant_dir_bias_u8(r_info.path_cov);
                        self.v11_batch.dir_bias_u8[db + 1] =
                            quant_dir_bias_u8((g_f / 3.0).min(2.5));
                        self.v11_batch.dir_bias_u8[db + 2] = if op.can_hit_air {
                            quant_dir_bias_u8((a_f / 2.0).min(2.5))
                        } else {
                            0
                        };
                        self.v11_batch.dir_bias_u8[db + 3] =
                            quant_dir_bias_u8(if any_foes { self.avg_def_norm } else { 0.0 });
                        self.v11_batch.dir_bias_u8[db + 4] =
                            quant_dir_bias_u8(if any_foes { self.avg_res_norm } else { 0.0 });
                        self.v11_batch.dir_bias_u8[db + 5] =
                            quant_dir_bias_u8((inj_a / 3.0).min(2.5));
                        self.v11_batch.dir_bias_u8[db + 6] =
                            quant_dir_bias_u8((uncov_urg / 5.0).min(3.5));
                        self.v11_batch.dir_bias_u8[db + 7] = quant_dir_bias_u8(ground_exp);
                        self.v11_batch.dir_bias_u8[db + 8] = quant_dir_bias_u8(skill_path_dim8);
                        self.v11_batch.dir_bias_u8[db + 9] = quant_dir_bias_u8(fail_heatmap_cov);
                        self.v11_batch.dir_bias_u8[db + 10] =
                            quant_dir_bias_u8(r_info.exact_air_path_cov);
                        self.v11_batch.dir_bias_u8[db + 11] = quant_dir_bias_u8(r_info.choke_cov);
                    }
                }
            }
        }

        debug_assert_eq!(self.v11_batch.grid.len(), V11_GRID_CHANNELS * V7_TILES_PAD);
        debug_assert_eq!(self.v11_batch.glob.len(), V11_GLOB_FEAT);
        debug_assert_eq!(
            self.v11_batch.pair_bias.len(),
            V7_TILES_PAD * V7_TILES_PAD * V11_PAIR_BIAS_CH
        );
    }

    /// 原地组装严格对齐 V12（38 通道）与 V13（48 通道 + 精英/领袖合并契约 + `t=0` `dir_bias[3..4]` 路线先验）的 14 个单帧观测张量。
    #[allow(clippy::too_many_arguments)]
    fn fill_v12_or_v13_batch(
        &mut self,
        is_v13: bool,
        h: usize,
        w: usize,
        cols: u8,
        dp_rate_per_sec: f32,
        deploy_limit: usize,
        deployed_count: usize,
        active_enemies: usize,
        dock_deployable: &[bool; MAX_SQUAD_SLOTS],
        pending_deploy_slot: Option<u8>,
        deploy_cooldown_mask: &[bool],
    ) {
        // 1) 重置动态栅格并恢复静态地形通道（ch0..6, ch26..28, ch31 Try-2 fail heatmap；V13 另附 ch38..47）
        self.v12_batch.grid.fill(0.0);
        self.v12_batch.grid[..7 * V7_TILES_PAD].copy_from_slice(&self.static_ch0_6);
        self.v12_batch.grid[26 * V7_TILES_PAD..27 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_highland);
        self.v12_batch.grid[27 * V7_TILES_PAD..28 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_start_fly);
        self.v12_batch.grid[28 * V7_TILES_PAD..29 * V7_TILES_PAD]
            .copy_from_slice(&self.static_air_path);
        self.v12_batch.grid[31 * V7_TILES_PAD..32 * V7_TILES_PAD]
            .copy_from_slice(&self.prev_fail_heatmap);
        if is_v13 {
            self.v12_batch.grid[38 * V7_TILES_PAD..44 * V7_TILES_PAD]
                .copy_from_slice(&self.static_route_intel);
            self.v12_batch.grid[44 * V7_TILES_PAD..45 * V7_TILES_PAD]
                .copy_from_slice(&self.prev_leak_corridor);
            self.v12_batch.grid[45 * V7_TILES_PAD..46 * V7_TILES_PAD]
                .copy_from_slice(&self.prev_ally_death_map);
            self.v12_batch.grid[46 * V7_TILES_PAD..47 * V7_TILES_PAD]
                .copy_from_slice(&self.prev_high_pressure_map);
            self.v12_batch.grid[47 * V7_TILES_PAD..48 * V7_TILES_PAD]
                .copy_from_slice(&self.prev_deploy_outcome_map);
        }

        self.phys_dps_cov.fill(0.0);
        self.arts_dps_cov.fill(0.0);
        self.heal_dps_cov.fill(0.0);
        self.anti_air_cov.fill(0.0);
        self.ranged_threat_tile.fill(0.0);
        self.ally_aggro_tile.fill(0.0);
        self.vis_threat_tile.fill(0.0);

        // 2) 计算已部署干员（最多 12 槽）的攻防覆盖、分类 DPS 覆盖（grid[32..35]）、阻挡负载与仇恨顺位（grid[37]）
        let mut slot_block_load = [0.0f32; V12_SQUAD_SLOTS];
        let mut tile_ally_dir = [1usize; V7_TILES_PAD];
        let mut deployed_order = [0usize; V12_SQUAD_SLOTS];
        let mut dep_n = 0usize;

        for k in 0..V12_SQUAD_SLOTS {
            let Some(unit) = self.deployed_slots_obs[k] else {
                continue;
            };
            deployed_order[dep_n] = k;
            dep_n += 1;

            let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
            let op = &self.squad_presets[k];
            let dir_idx = match unit.dir {
                CombatDirection::Up => 0usize,
                CombatDirection::Right => 1usize,
                CombatDirection::Down => 2usize,
                CombatDirection::Left => 3usize,
            };
            tile_ally_dir[p_idx] = dir_idx;
            let dps = op.base_dps_norm();

            for &tk in &self.op_reach[k][p_idx][dir_idx].pad_keys {
                let ti = tk as usize;
                if op.is_heal_pure {
                    self.heal_cov[ti] += 0.5;
                    self.heal_dps_cov[ti] += dps;
                } else {
                    self.atk_cov[ti] += 0.33;
                    if op.is_arts {
                        self.arts_dps_cov[ti] += dps;
                    } else {
                        self.phys_dps_cov[ti] += dps;
                    }
                    if op.can_hit_air {
                        self.anti_air_cov[ti] += dps;
                    }
                }
            }

            let c = unit.col;
            let mut local_foes = self.ground_enemy[p_idx];
            if c + 1 < cols {
                local_foes += self.ground_enemy[p_idx + 1] * 0.5;
            }
            if c > 0 {
                local_foes += self.ground_enemy[p_idx - 1] * 0.5;
            }
            let cap = if op.is_melee { op.block_cnt.max(0.0) } else { 0.0 };
            if cap > 0.0 {
                slot_block_load[k] = (local_foes / cap).clamp(0.0, 1.5);
                let rem_blk = (cap - local_foes).max(0.0);
                self.v12_batch.grid[14 * V7_TILES_PAD + p_idx] = slot_block_load[k];
                self.v12_batch.grid[29 * V7_TILES_PAD + p_idx] = (rem_blk / 3.0).min(1.5);
            }
        }

        deployed_order[..dep_n].sort_unstable_by_key(|&k| {
            let seq = self.deployed_slots_obs[k].map_or(0, |u| u.deploy_seq);
            (seq, k)
        });
        let mut slot_deploy_order_rank = [0.0f32; V12_SQUAD_SLOTS];
        let mut slot_eff_taunt = [0.0f32; V12_SQUAD_SLOTS];
        for (rank, &k) in deployed_order[..dep_n].iter().enumerate() {
            let rank_norm = (rank + 1) as f32 / dep_n as f32;
            let taunt_norm = self.squad_presets[k].base_taunt_norm();
            slot_deploy_order_rank[k] = rank_norm;
            slot_eff_taunt[k] = taunt_norm;
            if let Some(unit) = self.deployed_slots_obs[k] {
                let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
                self.ally_aggro_tile[p_idx] = (0.5 * rank_norm + 0.5 * taunt_norm).clamp(0.05, 1.0);
            }
        }

        // 3) 写入 V12 动态栅格通道（保持 glob[19]=1.0 visionCoarse 流形：grid[22]=0.0，entities[10..11]=0.0）
        let melee_blocker_tile = self.compute_melee_blocker_tiles();
        let hw_denom = (h + w).max(1) as f32;
        for r in 0..h {
            for c in 0..w {
                let p_idx = r * V7_GRID_W_PAD + c;
                if self.ally_present[p_idx] > 0.5 {
                    self.v12_batch.grid[7 * V7_TILES_PAD + p_idx] = 1.0;
                    let d_ch = 8 + tile_ally_dir[p_idx].min(3);
                    self.v12_batch.grid[d_ch * V7_TILES_PAD + p_idx] = 1.0;
                    self.v12_batch.grid[12 * V7_TILES_PAD + p_idx] = self.ally_hp[p_idx];
                    self.v12_batch.grid[13 * V7_TILES_PAD + p_idx] =
                        if self.ally_skill_ready[p_idx] { 0.5 } else { 0.0 };
                }

                let g_cnt = self.ground_enemy[p_idx];
                let a_cnt = self.air_enemy[p_idx];
                let tot_e = g_cnt + a_cnt;
                if tot_e > 0.0 {
                    let is_blocked = if g_cnt > 0.0
                        && self.is_ground_tile_blocked(&melee_blocker_tile, r, c, h, w)
                    {
                        1.0
                    } else {
                        0.0
                    };
                    self.enemy_blocked[p_idx] = is_blocked;

                    let hp_r = self.enemy_hp[p_idx];
                    let is_fly_any = if a_cnt > 0.0 { 1.0 } else { 0.0 };
                    // V13 合并 CV2 ch2 精英/领袖二值契约（`obs_encoder_v13.mjs:1768-1781, 1853-1857`）：
                    // V13 下将精英/领袖信号写入 `grid[22]`、`entities[10]` 并叠加 `+1.0` 威胁系数（`entities[11]` 恒为 0.0）；
                    // V12 保持既有 `visionCoarse` 流形（`grid[22]=0.0, entities[10..11]=0.0`），确保向后零回归。
                    let elite_boss_bin = if is_v13
                        && (self.last_cv2_boss_tile[p_idx] || self.enemy_elite[p_idx] > 0.5)
                    {
                        1.0
                    } else {
                        0.0
                    };
                    let elite_threat_bonus = if elite_boss_bin > 0.5 { 1.0 } else { 0.0 };
                    let dist_norm = (self.static_dist_raw[p_idx] / hw_denom).clamp(0.0, 1.0);
                    let vis_threat = ((1.0 - dist_norm).powi(2)
                        * (1.0 + elite_threat_bonus + 0.5 * is_fly_any)
                        * (0.5 + 0.5 * hp_r))
                        .min(3.0);
                    self.vis_threat_tile[p_idx] = vis_threat;

                    self.v12_batch.grid[15 * V7_TILES_PAD + p_idx] = g_cnt.ln_1p() * 0.5;
                    self.v12_batch.grid[16 * V7_TILES_PAD + p_idx] = a_cnt.ln_1p() * 0.5;
                    self.v12_batch.grid[17 * V7_TILES_PAD + p_idx] = hp_r;
                    self.v12_batch.grid[18 * V7_TILES_PAD + p_idx] = hp_r * tot_e;
                    self.v12_batch.grid[19 * V7_TILES_PAD + p_idx] = is_blocked;
                    self.v12_batch.grid[20 * V7_TILES_PAD + p_idx] = self.avg_def_norm;
                    self.v12_batch.grid[21 * V7_TILES_PAD + p_idx] = self.avg_res_norm;
                    self.v12_batch.grid[22 * V7_TILES_PAD + p_idx] = elite_boss_bin;
                    self.v12_batch.grid[25 * V7_TILES_PAD + p_idx] = vis_threat;

                    // 收集候选实体（支持同格地空并存与多敌计数，供后续两阶段格点去重 Top-16 选取）
                    if g_cnt > 0.0 {
                        let g_copies = (g_cnt.round() as usize).clamp(1, 3);
                        for copy_idx in 0..g_copies {
                            let cand_elite = if copy_idx == 0 { elite_boss_bin } else { 0.0 };
                            let g_thr = ((1.0 - dist_norm).powi(2)
                                * (1.0 + if cand_elite > 0.5 { 1.0 } else { 0.0 })
                                * (0.5 + 0.5 * hp_r))
                                .min(3.0);
                            self.enemy_cands.push(EnemyCandidate {
                                vis_threat: g_thr,
                                r: r as u8,
                                c: c as u8,
                                pad_idx: p_idx,
                                dist_norm,
                                hp_r,
                                is_fly: 0.0,
                                is_blocked,
                                is_elite: cand_elite,
                                boss_tiebreak: copy_idx == 0 && self.last_cv2_boss_tile[p_idx],
                            });
                        }
                    }
                    if a_cnt > 0.0 {
                        let a_copies = (a_cnt.round() as usize).clamp(1, 2);
                        for copy_idx in 0..a_copies {
                            let cand_elite = if copy_idx == 0 && g_cnt == 0.0 {
                                elite_boss_bin
                            } else {
                                0.0
                            };
                            let a_thr = ((1.0 - dist_norm).powi(2)
                                * (1.0 + if cand_elite > 0.5 { 1.0 } else { 0.0 } + 0.5)
                                * (0.5 + 0.5 * hp_r))
                                .min(3.0);
                            self.enemy_cands.push(EnemyCandidate {
                                vis_threat: a_thr,
                                r: r as u8,
                                c: c as u8,
                                pad_idx: p_idx,
                                dist_norm,
                                hp_r,
                                is_fly: 1.0,
                                is_blocked: 0.0,
                                is_elite: cand_elite,
                                boss_tiebreak: false,
                            });
                        }
                    }
                }

                let atk_c = self.atk_cov[p_idx].min(2.0);
                let heal_c = self.heal_cov[p_idx].min(2.0);
                let thr = self.vis_threat_tile[p_idx];
                self.v12_batch.grid[23 * V7_TILES_PAD + p_idx] = atk_c;
                self.v12_batch.grid[24 * V7_TILES_PAD + p_idx] = heal_c;
                self.v12_batch.grid[30 * V7_TILES_PAD + p_idx] = (thr - 0.5 * atk_c).max(0.0);

                self.v12_batch.grid[32 * V7_TILES_PAD + p_idx] = self.phys_dps_cov[p_idx].min(4.0);
                self.v12_batch.grid[33 * V7_TILES_PAD + p_idx] = self.arts_dps_cov[p_idx].min(4.0);
                self.v12_batch.grid[34 * V7_TILES_PAD + p_idx] = self.heal_dps_cov[p_idx].min(4.0);
                self.v12_batch.grid[35 * V7_TILES_PAD + p_idx] = self.anti_air_cov[p_idx].min(4.0);

                let ranged_raw = match self.recent_ranged_hit_tiles[p_idx] {
                    Some((t0, w0)) if self.elapsed_s - t0 <= RANGED_HIT_WINDOW_S => w0,
                    _ => 0.0,
                };
                self.ranged_threat_tile[p_idx] = ranged_raw;
                self.v12_batch.grid[36 * V7_TILES_PAD + p_idx] = (ranged_raw / 3.0).clamp(0.0, 1.0);
                self.v12_batch.grid[37 * V7_TILES_PAD + p_idx] = self.ally_aggro_tile[p_idx];
            }
        }

        // 4) 构造合法性掩码、squad_tiles[12]、range_grid[12,2,9,11] 与 squad[12, 74]（60 静态 + 14 动态）
        self.v12_batch.mask_type.fill(0.0);
        self.v12_batch.mask_slot.fill(0.0);
        self.v12_batch.mask_tile.fill(0.0);
        self.v12_batch.squad_tiles.fill(0);

        let mut ready_manual_count = 0usize;
        for k in 0..V12_SQUAD_SLOTS {
            let s_base = k * V12_SQUAD_DIM;
            let rg_base = k * V12_RANGE_SIZE;
            if !self.slot_active[k] {
                self.v12_batch.squad[s_base..s_base + V12_SQUAD_DIM].fill(0.0);
                self.v12_batch.range_grid_u8[rg_base..rg_base + V12_RANGE_SIZE].fill(0);
                continue;
            }
            self.v12_batch.range_grid_u8[rg_base..rg_base + V12_RANGE_SIZE]
                .copy_from_slice(&self.static_v12_range_grids[k]);

            let op = &self.squad_presets[k];
            let tracked_tile = self.deployed_slots_obs[k];
            let deployed = tracked_tile.is_some();
            let in_flight = pending_deploy_slot == Some(k as u8);
            let on_cd = deploy_cooldown_mask.get(k).copied().unwrap_or(false);
            let ready = !deployed && !in_flight && !on_cd && dock_deployable[k];

            let eff_cost = self.effective_deploy_cost(k);
            let dp_ok = self.dp_est >= (eff_cost - 2.0).max(0.0);
            if ready && dp_ok && deployed_count < deploy_limit {
                let mut any_tile = false;
                let tile_base = k * V7_TILES_PAD;
                for r in 0..h {
                    for c in 0..w {
                        let p_idx = r * V7_GRID_W_PAD + c;
                        if self.ally_present[p_idx] > 0.5 {
                            continue;
                        }
                        let build_ok = (op.is_melee
                            && self.static_ch0_6[1 * V7_TILES_PAD + p_idx] > 0.5)
                            || (op.is_ranged
                                && self.static_ch0_6[2 * V7_TILES_PAD + p_idx] > 0.5);
                        if build_ok {
                            self.v12_batch.mask_tile[tile_base + p_idx] = 1.0;
                            any_tile = true;
                        }
                    }
                }
                if any_tile {
                    self.v12_batch.mask_slot[0 * V12_SQUAD_SLOTS + k] = 1.0;
                }
            }

            let mut hp_r = 0.0f32;
            let mut sp_r = 0.0f32;
            if let Some(unit) = tracked_tile {
                let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
                self.v12_batch.squad_tiles[k] = p_idx as i16;
                hp_r = self.ally_hp[p_idx].clamp(0.0, 1.0);
                sp_r = self.ally_sp[p_idx].clamp(0.0, 1.0);
                if !self.is_radial_in_backoff(k, self.last_frame_ts_ms) {
                    self.v12_batch.mask_slot[3 * V12_SQUAD_SLOTS + k] = 1.0;
                    let manual_ok =
                        op.is_manual || (!op.skill_verified && self.slot_crown_streak[k] >= 3);
                    if manual_ok && self.ally_skill_ready[p_idx] {
                        self.v12_batch.mask_slot[1 * V12_SQUAD_SLOTS + k] = 1.0;
                        sp_r = 1.0;
                        ready_manual_count += 1;
                    }
                }
            }

            let is_redeploying = !deployed && self.slot_retreat_or_death_s[k].is_some();
            let redeploy_rem_norm = if is_redeploying {
                let t0 = self.slot_retreat_or_death_s[k].unwrap();
                let respawn_s = if op.is_fast_redeploy { 18.0 } else { 70.0 };
                ((respawn_s - (self.elapsed_s - t0)).max(0.0) / 70.0).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let under_ranged_fire = if deployed
                && self.slot_last_ranged_hit_s[k]
                    .is_some_and(|t0| self.elapsed_s - t0 <= RANGED_HIT_WINDOW_S)
            {
                1.0
            } else {
                0.0
            };

            self.v12_batch.squad[s_base..s_base + V12_OP_STATIC_DIM]
                .copy_from_slice(&self.static_v12_squad_feats[k]);
            let d_off = s_base + V12_OP_STATIC_DIM;
            self.v12_batch.squad[d_off + 0] = if ready { 1.0 } else { 0.0 };
            self.v12_batch.squad[d_off + 1] = if deployed { 1.0 } else { 0.0 };
            self.v12_batch.squad[d_off + 2] = if is_redeploying { 1.0 } else { 0.0 };
            self.v12_batch.squad[d_off + 3] = ((self.dp_est - eff_cost) / 30.0).clamp(-1.0, 1.0);
            self.v12_batch.squad[d_off + 4] = hp_r;
            self.v12_batch.squad[d_off + 5] = sp_r;
            self.v12_batch.squad[d_off + 6] = 0.0; // in_skill_flag (visionCoarse masked)
            self.v12_batch.squad[d_off + 7] = 0.0; // ammo_r (visionCoarse masked)
            self.v12_batch.squad[d_off + 8] = redeploy_rem_norm;
            self.v12_batch.squad[d_off + 9] = 0.0; // can_stop_active (visionCoarse masked)
            self.v12_batch.squad[d_off + 10] = slot_block_load[k];
            self.v12_batch.squad[d_off + 11] = if deployed { slot_deploy_order_rank[k] } else { 0.0 };
            self.v12_batch.squad[d_off + 12] = if deployed { slot_eff_taunt[k] } else { 0.0 };
            self.v12_batch.squad[d_off + 13] = under_ranged_fire;
        }

        // 4.5) Try-3+ 掩码注入反事实因果分支 + Guardrail #1 向上传播（杜绝全 -inf softmax NaN）
        let (life_ratio, kills_ratio, leaks_ratio, rem_wave_ratio) = self.hud_glob_ratios();
        if let Some(plan) = self.causal_ban.as_mut() {
            if plan.matches_window(self.elapsed_s, kills_ratio) {
                plan.triggered = true;
                match &plan.kind {
                    CausalBanKind::BanDeployTile { slot, tiles } => {
                        let s = *slot as usize;
                        if s < V12_SQUAD_SLOTS {
                            let tile_base = s * V7_TILES_PAD;
                            for &tid in tiles {
                                let t_idx = tid as usize;
                                if t_idx < V7_TILES_PAD {
                                    self.v12_batch.mask_tile[tile_base + t_idx] = 0.0;
                                }
                            }
                        }
                    }
                    CausalBanKind::BanDeploySlot { slot } => {
                        let s = *slot as usize;
                        if s < V12_SQUAD_SLOTS {
                            self.v12_batch.mask_slot[0 * V12_SQUAD_SLOTS + s] = 0.0;
                            let tile_base = s * V7_TILES_PAD;
                            self.v12_batch.mask_tile[tile_base..tile_base + V7_TILES_PAD]
                                .fill(0.0);
                        }
                    }
                    CausalBanKind::BanActionType { act_type_idx } => {
                        let t = *act_type_idx as usize;
                        if t < V7_MASK_TYPES {
                            for k in 0..V12_SQUAD_SLOTS {
                                self.v12_batch.mask_slot[t * V12_SQUAD_SLOTS + k] = 0.0;
                            }
                            if t == 0 {
                                self.v12_batch.mask_tile.fill(0.0);
                            }
                        }
                    }
                }
            }
        }
        // Guardrail #1 强制向上传播：任一槽位 mask_tile 全 0 -> 清零 mask_slot[Deploy, slot]；
        // 任一动作类型 mask_slot 全 0 -> 清零 mask_type[act_type]（Wait 恒合法，ONNX 零 NaN 风险）。
        for k in 0..V12_SQUAD_SLOTS {
            let tile_base = k * V7_TILES_PAD;
            let any_tile = self.v12_batch.mask_tile[tile_base..tile_base + V7_TILES_PAD]
                .iter()
                .any(|&v| v > 0.5);
            if !any_tile {
                self.v12_batch.mask_slot[0 * V12_SQUAD_SLOTS + k] = 0.0;
            }
        }
        for t in 0..V7_MASK_TYPES {
            let any = (0..V12_SQUAD_SLOTS)
                .any(|k| self.v12_batch.mask_slot[t * V12_SQUAD_SLOTS + k] > 0.5);
            self.v12_batch.mask_type[t] = if any { 1.0 } else { 0.0 };
        }

        // 5) 填充 glob[1, 36]（glob[9..10] 按 /12.0，glob[19]=1.0 visionCoarse，glob[20..36]=16D stage_preview）
        self.v12_batch.glob.fill(0.0);
        self.v12_batch.glob[0] = (self.dp_est / 99.0).clamp(0.0, 1.0);
        self.v12_batch.glob[1] = dp_rate_per_sec.clamp(0.0, 1.0);
        self.v12_batch.glob[2] = life_ratio;
        self.v12_batch.glob[3] = kills_ratio;
        self.v12_batch.glob[4] = leaks_ratio;
        self.v12_batch.glob[5] = (self.elapsed_s / 300.0).clamp(0.0, 1.0);
        self.v12_batch.glob[6] =
            (deploy_limit.saturating_sub(deployed_count) as f32 / deploy_limit.max(1) as f32)
                .clamp(0.0, 1.0);
        self.v12_batch.glob[7] = (active_enemies as f32 / 15.0).min(1.0);
        self.v12_batch.glob[8] = rem_wave_ratio;
        self.v12_batch.glob[9] = (deployed_count as f32 / V12_SQUAD_SLOTS as f32).clamp(0.0, 1.0);
        self.v12_batch.glob[10] =
            (ready_manual_count as f32 / V12_SQUAD_SLOTS as f32).clamp(0.0, 1.0);
        self.v12_batch.glob[11] = ((h * w) as f32 / V7_TILES_PAD as f32).clamp(0.0, 1.0);
        self.v12_batch.glob[12] = (self.trial_idx as f32 / 3.0).min(1.0);
        if self.trial_idx > 0 {
            self.v12_batch.glob[13] = self.prev_win;
            self.v12_batch.glob[14] = self.prev_leaks_norm;
            self.v12_batch.glob[15] = self.prev_kills_ratio;
            let mut prev_spawns = 0u32;
            let mut prev_air = 0u32;
            for ev in &self.visual_events {
                if ev.from_prev_trial
                    && (ev.ev_type == EV_WAVE_SPAWN || ev.ev_type == EV_AIR_WAVE)
                {
                    prev_spawns += 1;
                    if ev.ev_type == EV_AIR_WAVE {
                        prev_air += 1;
                    }
                }
            }
            if prev_spawns > 0 {
                self.v12_batch.glob[16] = (prev_air as f32 / prev_spawns as f32).clamp(0.0, 1.0);
            }
            self.v12_batch.glob[18] = (self.prev_trial_end_s / 300.0).clamp(0.0, 1.0);
        }
        self.v12_batch.glob[19] = 1.0; // is_vision_coarse
        for i in 0..16 {
            self.v12_batch.glob[20 + i] = self.stage_preview_v12[i].clamp(0.0, 2.0);
        }

        // 6) 两阶段格点去重 Top-16 高威胁实体 entities[1, 16, 18] + entity_tiles[1, 16]
        //    Pass 1：每个不同格点优先选最高威胁（含 ch2 boss 排序加权破平）；Pass 2：用剩余候选补足至 16。
        self.enemy_cands.sort_unstable_by(|a, b| {
            let sa = a.vis_threat + if a.boss_tiebreak { 0.25 } else { 0.0 };
            let sb = b.vis_threat + if b.boss_tiebreak { 0.25 } else { 0.0 };
            sb.total_cmp(&sa).then_with(|| b.vis_threat.total_cmp(&a.vis_threat))
        });
        self.v12_batch.entities.fill(0.0);
        self.v12_batch.entity_tiles.fill(0);
        let h_norm = (h.saturating_sub(1)).max(1) as f32;
        let w_norm = (w.saturating_sub(1)).max(1) as f32;

        let mut seen_tile = [false; V7_TILES_PAD];
        let mut selected_indices = [0usize; V12_ENTITIES];
        let mut sel_n = 0usize;
        // 第一轮：每格至多取 1 个最高威胁实体
        for (idx, e) in self.enemy_cands.iter().enumerate() {
            if sel_n >= V12_ENTITIES {
                break;
            }
            if !seen_tile[e.pad_idx] {
                seen_tile[e.pad_idx] = true;
                selected_indices[sel_n] = idx;
                sel_n += 1;
            }
        }
        // 第二轮：若不足 16 个，按威胁降序补入同格其余实体
        if sel_n < V12_ENTITIES {
            let pass1_n = sel_n;
            for idx in 0..self.enemy_cands.len() {
                if sel_n >= V12_ENTITIES {
                    break;
                }
                if !selected_indices[..pass1_n].contains(&idx) {
                    selected_indices[sel_n] = idx;
                    sel_n += 1;
                }
            }
        }

        for i in 0..sel_n {
            let e = self.enemy_cands[selected_indices[i]];
            let eb = i * V11_ENTITY_FEAT;
            self.v12_batch.entities[eb + 0] = e.r as f32 / h_norm;
            self.v12_batch.entities[eb + 1] = e.c as f32 / w_norm;
            self.v12_batch.entities[eb + 2] = e.dist_norm;
            self.v12_batch.entities[eb + 3] = e.hp_r;
            self.v12_batch.entities[eb + 4] = 0.0; // maxHpN masked
            self.v12_batch.entities[eb + 5] = 0.0; // atkN masked
            self.v12_batch.entities[eb + 6] = self.avg_def_norm;
            self.v12_batch.entities[eb + 7] = self.avg_res_norm;
            self.v12_batch.entities[eb + 8] = e.is_fly;
            self.v12_batch.entities[eb + 9] = e.is_blocked;
            self.v12_batch.entities[eb + 10] = if is_v13 { e.is_elite } else { 0.0 };
            self.v12_batch.entities[eb + 11] = 0.0; // is_boss 恒为 0.0（V13 合并入 entities[10]）
            self.v12_batch.entities[eb + 12] = 0.0; // spdN masked
            self.v12_batch.entities[eb + 13] = self.atk_cov[e.pad_idx].min(2.0);
            self.v12_batch.entities[eb + 14] = self.heal_cov[e.pad_idx].min(2.0);
            self.v12_batch.entities[eb + 15] = 0.0; // is_ranged_enemy
            self.v12_batch.entities[eb + 16] = 0.0; // enemy_range_norm
            self.v12_batch.entities[eb + 17] = 1.0; // valid flag
            self.v12_batch.entity_tiles[i] = e.pad_idx as i16;
        }

        // 7) 填充事件银行 events[1, 64, 15] + event_tiles[1, 64]
        self.v12_batch.events.fill(0.0);
        self.v12_batch.event_tiles.fill(0);
        let ev_n = self.visual_events.len().min(V7_EVENTS_MAX);
        for i in 0..ev_n {
            let ev = self.visual_events[i];
            let eb = i * V7_EVENT_FEAT;
            if ev.ev_type < 6 {
                self.v12_batch.events[eb + ev.ev_type] = 1.0;
            }
            self.v12_batch.events[eb + 6] = if ev.from_prev_trial { 1.0 } else { 0.0 };
            self.v12_batch.events[eb + 7] = (ev.t_sec / 300.0).min(1.5);
            self.v12_batch.events[eb + 8] = (ev.r as f32 / h_norm).clamp(0.0, 1.0);
            self.v12_batch.events[eb + 9] = (ev.c as f32 / w_norm).clamp(0.0, 1.0);
            self.v12_batch.events[eb + 10] = ev.is_fly;
            self.v12_batch.events[eb + 11] = self.avg_def_norm;
            self.v12_batch.events[eb + 12] = self.avg_res_norm;
            self.v12_batch.events[eb + 13] = ev.weight.min(3.0);
            self.v12_batch.events[eb + 14] = 1.0;
            self.v12_batch.event_tiles[i] =
                ((ev.r as usize) * V7_GRID_W_PAD + (ev.c as usize)) as i16;
        }

        // 8) 填充 5D u8 dir_bias[1, 12, 140, 4, 12]（严格清零全部非法槽位与非法地块）
        self.v12_batch.dir_bias_u8.fill(0);
        let mut total_fail_heatmap = 0.0f32;
        for r in 0..h {
            for c in 0..w {
                total_fail_heatmap += self.prev_fail_heatmap[r * V7_GRID_W_PAD + c];
            }
        }
        for k in 0..V12_SQUAD_SLOTS {
            if self.v12_batch.mask_slot[0 * V12_SQUAD_SLOTS + k] < 0.5 {
                continue;
            }
            let op = &self.squad_presets[k];
            let slot_base = k * V7_TILES_PAD * V7_DIRS * V11_DIR_BIAS_FEAT;
            let mask_base = k * V7_TILES_PAD;

            for r in 0..h {
                for c in 0..w {
                    let t = r * V7_GRID_W_PAD + c;
                    if self.v12_batch.mask_tile[mask_base + t] < 0.5 {
                        continue;
                    }
                    let ground_exp = if op.is_ranged && self.static_is_highland[t] < 0.5 {
                        if self.static_ground_path[t] > 0.0 {
                            1.0
                        } else {
                            0.5
                        }
                    } else {
                        0.0
                    };

                    let tile_threat_exp = if op.is_heal_pure {
                        let mut acc = 0.0f32;
                        for dr in -2..=2isize {
                            for dc in -2..=2isize {
                                let d2 = dr * dr + dc * dc;
                                if d2 > 4 {
                                    continue;
                                }
                                let nr = r as isize + dr;
                                let nc = c as isize + dc;
                                if nr >= 0 && nr < h as isize && nc >= 0 && nc < w as isize {
                                    let npk = (nr as usize) * V7_GRID_W_PAD + (nc as usize);
                                    let w_d = if d2 == 0 {
                                        1.0
                                    } else if d2 <= 2 {
                                        0.5
                                    } else {
                                        0.25
                                    };
                                    acc += self.vis_threat_tile[npk] * w_d;
                                }
                            }
                        }
                        acc.min(3.5)
                    } else {
                        0.0
                    };

                    let t_base = slot_base + t * V7_DIRS * V11_DIR_BIAS_FEAT;
                    for d in 0..V7_DIRS {
                        let r_info = &self.op_reach[k][t][d];
                        let db = t_base + d * V11_DIR_BIAS_FEAT;

                        let fail_heatmap_cov = if r_info.skill_range_all {
                            (total_fail_heatmap * 0.25).min(3.5)
                        } else {
                            (r_info
                                .union_pad_keys
                                .iter()
                                .map(|&pk| self.prev_fail_heatmap[pk as usize])
                                .sum::<f32>()
                                * 0.25)
                                .min(3.5)
                        };

                        if op.is_heal_pure {
                            let mut heal_sum = 0.0f32;
                            for &tk in &r_info.pad_keys {
                                let ti = tk as usize;
                                if self.ally_present[ti] > 0.5 {
                                    let boost = if self.heal_cov[ti] < 0.1 { 2.0 } else { 0.7 };
                                    heal_sum += self.ally_injured[ti] * boost;
                                }
                            }
                            let heal_val = (heal_sum * 0.4 + r_info.melee_tile_cov * 0.18).min(3.5);
                            let heal_skill_dim8 = if r_info.skill_range_all {
                                1.0
                            } else if !r_info.skill_pad_keys.is_empty() {
                                r_info.skill_melee_cov
                            } else {
                                0.0
                            };
                            self.v12_batch.dir_bias_u8[db + 4] = quant_dir_bias_u8(tile_threat_exp);
                            self.v12_batch.dir_bias_u8[db + 5] = quant_dir_bias_u8(heal_val);
                            self.v12_batch.dir_bias_u8[db + 7] = quant_dir_bias_u8(ground_exp);
                            self.v12_batch.dir_bias_u8[db + 8] = quant_dir_bias_u8(heal_skill_dim8);
                            self.v12_batch.dir_bias_u8[db + 9] = quant_dir_bias_u8(fail_heatmap_cov);
                            self.v12_batch.dir_bias_u8[db + 11] =
                                quant_dir_bias_u8(r_info.choke_cov);
                            continue;
                        }

                        let mut g_f = 0.0f32;
                        let mut a_f = 0.0f32;
                        let mut any_foes = false;
                        let mut inj_a = 0.0f32;
                        let mut uncov_urg = 0.0f32;
                        let mut m_def_prior = 0.0f32;
                        let mut m_res_prior = 0.0f32;

                        for &tk in &r_info.pad_keys {
                            let ti = tk as usize;
                            g_f += self.ground_enemy[ti];
                            if op.can_hit_air {
                                a_f += self.air_enemy[ti];
                            }
                            if self.ground_enemy[ti] + self.air_enemy[ti] > 0.0 {
                                any_foes = true;
                            }
                            if is_v13 && active_enemies == 0 {
                                // V13 t=0 无活敌时由路线情报 `grid[39]`（高甲占比）与 `grid[40]`（高抗占比）回填方向偏置，
                                // 精确对齐 `obs_encoder_v13.mjs:2385-2431`，让开局法伤/物理干员面向正确装甲走廊。
                                let dv = self.v12_batch.grid[39 * V7_TILES_PAD + ti];
                                let rv = self.v12_batch.grid[40 * V7_TILES_PAD + ti];
                                if dv > m_def_prior {
                                    m_def_prior = dv;
                                }
                                if rv > m_res_prior {
                                    m_res_prior = rv;
                                }
                            }
                            inj_a += self.ally_injured[ti];
                            let urg_w = if op.can_hit_air {
                                self.static_urg_decay_both[ti]
                            } else {
                                self.static_urg_decay_ground[ti]
                            };
                            if urg_w > 0.0 {
                                uncov_urg += urg_w / (1.0 + self.atk_cov[ti]);
                            }
                        }
                        if op.drops_block_on_skill {
                            uncov_urg *= 0.15;
                        }

                        let skill_path_dim8 = if r_info.skill_range_all {
                            1.0
                        } else if !r_info.skill_pad_keys.is_empty() {
                            let mut skill_foes = 0.0f32;
                            for &tk in &r_info.skill_pad_keys {
                                let ti = tk as usize;
                                skill_foes += self.ground_enemy[ti];
                                if op.can_hit_air {
                                    skill_foes += self.air_enemy[ti];
                                }
                            }
                            (r_info.skill_path_cov + (skill_foes * (0.25 / 3.0)).min(0.5)).min(3.5)
                        } else {
                            r_info.path_cov
                        };

                        let dir_def = if active_enemies == 0 {
                            if is_v13 { m_def_prior } else { 0.0 }
                        } else if any_foes {
                            self.avg_def_norm
                        } else {
                            0.0
                        };
                        let dir_res = if active_enemies == 0 {
                            if is_v13 { m_res_prior } else { 0.0 }
                        } else if any_foes {
                            self.avg_res_norm
                        } else {
                            0.0
                        };

                        self.v12_batch.dir_bias_u8[db + 0] = quant_dir_bias_u8(r_info.path_cov);
                        self.v12_batch.dir_bias_u8[db + 1] =
                            quant_dir_bias_u8((g_f / 3.0).min(2.5));
                        self.v12_batch.dir_bias_u8[db + 2] = if op.can_hit_air {
                            quant_dir_bias_u8((a_f / 2.0).min(2.5))
                        } else {
                            0
                        };
                        self.v12_batch.dir_bias_u8[db + 3] = quant_dir_bias_u8(dir_def);
                        self.v12_batch.dir_bias_u8[db + 4] = quant_dir_bias_u8(dir_res);
                        self.v12_batch.dir_bias_u8[db + 5] =
                            quant_dir_bias_u8((inj_a / 3.0).min(2.5));
                        self.v12_batch.dir_bias_u8[db + 6] =
                            quant_dir_bias_u8((uncov_urg / 5.0).min(3.5));
                        self.v12_batch.dir_bias_u8[db + 7] = quant_dir_bias_u8(ground_exp);
                        self.v12_batch.dir_bias_u8[db + 8] = quant_dir_bias_u8(skill_path_dim8);
                        self.v12_batch.dir_bias_u8[db + 9] = quant_dir_bias_u8(fail_heatmap_cov);
                        self.v12_batch.dir_bias_u8[db + 10] =
                            quant_dir_bias_u8(r_info.exact_air_path_cov);
                        self.v12_batch.dir_bias_u8[db + 11] = quant_dir_bias_u8(r_info.choke_cov);
                    }
                }
            }
        }

        let expected_grid_ch = if is_v13 {
            V13_GRID_CHANNELS
        } else {
            V11_GRID_CHANNELS
        };
        debug_assert_eq!(self.v12_batch.grid.len(), expected_grid_ch * V7_TILES_PAD);
        debug_assert_eq!(self.v12_batch.glob.len(), V12_GLOB_DIM);
        debug_assert_eq!(
            self.v12_batch.pair_bias.len(),
            V7_TILES_PAD * V7_TILES_PAD * V11_PAIR_BIAS_CH
        );
    }

    /// 只读、零堆分配计算当前战局危机指标：`(min_unblocked_enemy_goal_dist, min_deployed_ally_hp_ratio)`。
    /// 无未阻挡敌人时距离为 `f32::INFINITY`；无已部署友方时最小血量比为 `0.0`。
    pub fn crisis_metrics(&self) -> (f32, f32) {
        let Some(fields) = &self.static_fields else {
            return (f32::INFINITY, 0.0);
        };
        let h = fields.rows as usize;
        let w = fields.cols as usize;
        let melee_blocker_tile = self.compute_melee_blocker_tiles();
        let mut min_unblocked_dist = f32::INFINITY;
        for r in 0..h {
            for c in 0..w {
                let p_idx = r * V7_GRID_W_PAD + c;
                let g_cnt = self.ground_enemy[p_idx];
                let a_cnt = self.air_enemy[p_idx];
                if g_cnt + a_cnt <= 0.0 {
                    continue;
                }
                let is_blocked = g_cnt > 0.0
                    && a_cnt <= 0.0
                    && self.is_ground_tile_blocked(&melee_blocker_tile, r, c, h, w);
                if !is_blocked {
                    let d = self.static_dist_raw[p_idx];
                    if d.is_finite() && d < min_unblocked_dist {
                        min_unblocked_dist = d;
                    }
                }
            }
        }
        let model_slots = self.model_version.max_squad_slots();
        let mut min_ally_hp = f32::INFINITY;
        for k in 0..model_slots {
            if let Some(unit) = self.deployed_slots_obs[k] {
                let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
                if p_idx < V7_TILES_PAD {
                    let hp = self.ally_hp[p_idx];
                    if hp > 0.0 && hp < min_ally_hp {
                        min_ally_hp = hp;
                    }
                }
            }
        }
        let min_ally_hp_ratio = if min_ally_hp.is_finite() {
            min_ally_hp
        } else {
            0.0
        };
        (min_unblocked_dist, min_ally_hp_ratio)
    }

    /// 因果安全零 ONNX 危机判定（只读、零堆分配）：
    /// 1. 一步后置价值骤降锁存 `high_alert == true`（由上个常规 1 Hz 步置位，无因果倒置）；
    /// 2. 未阻挡敌人距蓝门 `<= cfg.crisis_dist_threshold_tiles(detected_speed_x)`（保守高速敌物理 ETA）；
    /// 3. 任意已部署干员 0.5s 短窗血量骤降 `>= cfg.burst_hp_drop_threshold` 或跌破职业安全底线
    ///    （重装 `0.30` / 近战 `0.40` / 高台远程 `0.55`）。
    pub fn is_crisis_with_config(
        &self,
        now_ms: u64,
        cfg: &CombatPolicyConfig,
        high_alert: bool,
    ) -> bool {
        if high_alert {
            return true;
        }
        let (min_unblocked_dist, _) = self.crisis_metrics();
        let dist_thresh = cfg.crisis_dist_threshold_tiles(self.detected_speed_x.max(1) as f32);
        if min_unblocked_dist <= dist_thresh {
            return true;
        }
        let model_slots = self.model_version.max_squad_slots();
        for k in 0..model_slots {
            let Some(unit) = self.deployed_slots_obs[k] else {
                continue;
            };
            if self.max_hp_drop_within_ms(k, now_ms, cfg.burst_hp_window_ms)
                >= cfg.burst_hp_drop_threshold
            {
                return true;
            }
            let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
            if p_idx < V7_TILES_PAD {
                let hp = self.ally_hp[p_idx];
                if hp > 0.0 {
                    let (is_defender, is_ranged) =
                        self.squad_presets.get(k).map_or((false, false), |op| {
                            let is_def = !op.is_ranged
                                && (op.block_cnt >= 3.0
                                    || op.role.eq_ignore_ascii_case("defender"));
                            (is_def, op.is_ranged)
                        });
                    if hp < cfg.role_hp_floor(is_defender, is_ranged) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// 战局危机判定兼容入口（按当前 `policy_config` 与有效墙钟执行因果安全零 ONNX 门控）。
    #[inline]
    pub fn is_crisis(&self) -> bool {
        self.is_crisis_with_config(self.effective_wall_ms(), &self.policy_config, false)
    }

    /// 汇总供 V7/V11 `glob[2..=4]` 与 `glob[8]` 使用的实时目标生命、击杀进度、漏怪比例与剩余波次比例。
    #[inline]
    fn hud_glob_ratios(&self) -> (f32, f32, f32, f32) {
        let max_life_f = self.max_life.max(1) as f32;
        let life_ratio = (self.confirmed_life as f32 / max_life_f).clamp(0.0, 1.0);
        let leaks_ratio =
            (self.max_life.saturating_sub(self.confirmed_life) as f32 / max_life_f).clamp(0.0, 1.0);
        let kills_ratio = if self.ocr_total_enemies > 0 {
            (self.ocr_kills as f32 / self.ocr_total_enemies as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let rem_wave_ratio = if self.ocr_total_enemies > 0 {
            (1.0 - kills_ratio).clamp(0.0, 1.0)
        } else {
            (1.0 - self.elapsed_s / 180.0).clamp(0.0, 1.0)
        };
        (life_ratio, kills_ratio, leaks_ratio, rem_wave_ratio)
    }

    /// 零堆分配标记所有已确认部署在可通行地面（`height == 0`）且 `block_cnt > 0` 的近战阻挡干员格点。
    #[inline]
    fn compute_melee_blocker_tiles(&self) -> [bool; V7_TILES_PAD] {
        let mut blockers = [false; V7_TILES_PAD];
        let model_slots = self.model_version.max_squad_slots();
        for k in 0..model_slots {
            if !self.slot_active[k] {
                continue;
            }
            let Some(unit) = self.deployed_slots_obs[k] else {
                continue;
            };
            let Some(op) = self.squad_presets.get(k) else {
                continue;
            };
            let p_idx = (unit.row as usize) * V7_GRID_W_PAD + (unit.col as usize);
            if p_idx < V7_TILES_PAD
                && self.static_is_highland[p_idx] < 0.5
                && self.static_walkable_ground[p_idx]
                && op.is_melee
                && op.block_cnt > 0.0
            {
                blockers[p_idx] = true;
            }
        }
        blockers
    }

    /// 检查地面敌人格点 `(r, c)` 同格或 4-邻接可通行地面 1-hop 邻格内是否存在已追踪近战阻挡干员
    /// （严格排除高台远程干员、不可通行墙体与 0 阻挡干员）。
    #[inline]
    fn is_ground_tile_blocked(
        &self,
        melee_blockers: &[bool; V7_TILES_PAD],
        r: usize,
        c: usize,
        h: usize,
        w: usize,
    ) -> bool {
        let p_idx = r * V7_GRID_W_PAD + c;
        if melee_blockers[p_idx] {
            return true;
        }
        if c > 0 {
            let nb = p_idx - 1;
            if self.static_walkable_ground[nb] && melee_blockers[nb] {
                return true;
            }
        }
        if c + 1 < w {
            let nb = p_idx + 1;
            if self.static_walkable_ground[nb] && melee_blockers[nb] {
                return true;
            }
        }
        if r > 0 {
            let nb = (r - 1) * V7_GRID_W_PAD + c;
            if self.static_walkable_ground[nb] && melee_blockers[nb] {
                return true;
            }
        }
        if r + 1 < h {
            let nb = (r + 1) * V7_GRID_W_PAD + c;
            if self.static_walkable_ground[nb] && melee_blockers[nb] {
                return true;
            }
        }
        false
    }
}

/// 单槽位 3 帧滑动中值滤波器（固定 `[f32; 3]` 栈缓冲，零堆分配）。
///
/// 为什么用 3 帧中值而不是 EMA：
/// 单帧战斗特效遮挡或闪光会将血条读数瞬时拉低，EMA 会立即产生 `>= RANGED_HIT_HP_DROP_MIN` 的虚假掉血；
/// 3 帧中值对单帧尖刺完全免疫，而对真实持续掉血在 2 帧（4 FPS 下 <=0.5s）内完整跟进。
#[derive(Clone, Copy, Debug, Default)]
struct HpMedianRing {
    buf: [f32; 3],
    len: u8,
    next: u8,
}

impl HpMedianRing {
    #[inline]
    fn reset(&mut self) {
        self.buf = [0.0; 3];
        self.len = 0;
        self.next = 0;
    }

    #[inline]
    fn current_median(&self) -> Option<f32> {
        match self.len {
            0 => None,
            1 => Some(self.buf[0]),
            2 => Some(0.5 * (self.buf[0] + self.buf[1])),
            _ => Some(median3(self.buf[0], self.buf[1], self.buf[2])),
        }
    }

    #[inline]
    fn push_and_median(&mut self, hp: f32) -> f32 {
        let idx = self.next as usize;
        self.buf[idx] = hp;
        self.next = ((idx + 1) % 3) as u8;
        if self.len < 3 {
            self.len += 1;
        }
        match self.len {
            1 => self.buf[0],
            2 => 0.5 * (self.buf[0] + self.buf[1]),
            _ => median3(self.buf[0], self.buf[1], self.buf[2]),
        }
    }
}

#[inline]
fn median3(a: f32, b: f32, c: f32) -> f32 {
    a.max(b).min(c).max(a.min(b))
}

struct TileSample {
    mean_rgb: [f32; 3],
    cyan_hits: u8,
    yellow_hits: u8,
    crown_gold_hits: u8,
    red_hits: u8,
    coarse_red_hits: u8,
    upper_red_hits: u8,
    lower_red_hits: u8,
    /// 经过暗空槽/上下高对比边缘校验的友方有效血量比例（青蓝血条 + 右侧紧邻白银护盾段，`[0.05, 1.0]`）。
    cyan_hp_ratio: Option<f32>,
    /// 峰值红血条行上 20 列水平扫描测得的精确敌方血量比例 `[0.05, 1.0]`。
    red_hp_ratio: Option<f32>,
}

/// 明日方舟友方青蓝血条像素判定。
///
/// 为什么将红通道上限放宽至 `0.52` 并增加 `g - r >= 0.13 && b - g <= 0.28`：
/// 真机与 Waydroid 无损 1080p 渲染的友方血条实测为 RGB(110, 190, 228) = (0.431, 0.745, 0.894)，
/// 旧阈值 `r <= 0.42` 会误杀全部无损真机血条像素；同时 `b - g <= 0.28` 与 `g - r >= 0.13`
/// 可有效区分深蓝目标门边框、海水及偏灰蓝色地砖。
#[inline]
fn is_cyan_hp_px(r: f32, g: f32, b: f32) -> bool {
    b >= 0.60
        && g >= 0.46
        && r <= 0.52
        && (b - r) >= 0.23
        && (g - r) >= 0.13
        && (b - g) <= 0.28
}

/// 友方血条右侧紧邻的白色/银色护盾段判定，避免带护盾干员被误判为残血。
#[inline]
fn is_shield_hp_px(r: f32, g: f32, b: f32) -> bool {
    let mn = r.min(g).min(b);
    let mx = r.max(g).max(b);
    mn >= 0.78 && (mx - mn) <= 0.14
}

/// 残血血条右侧暗炭灰空槽（`#181818–#383838`）判定，用于排除蓝色地板/水面/底栏误检。
#[inline]
fn is_dark_track_px(r: f32, g: f32, b: f32) -> bool {
    let mn = r.min(g).min(b);
    let mx = r.max(g).max(b);
    mx <= 0.38 && (mx - mn) <= 0.14 && (b - r) <= 0.12
}

#[inline]
fn is_red_hp_px(r: f32, g: f32, b: f32) -> bool {
    r >= 0.70 && g <= 0.34 && b <= 0.34 && (r - g.max(b)) >= 0.34
}

/// 5×5 背景均值 + `y_step = 1` 逐行血条几何校验（暗空槽 + 上下高对比边缘 + 右侧白银护盾段）+ 金色技能皇冠扫描（零堆分配）。
///
/// 为什么不能直接凭单点青蓝像素计数判定友方血条：
/// 1) 冰雪/水域/海洋关卡（如 6-5/6-16/4-10/SV-7）的地砖与蓝门边框富含青蓝色，单点计数会产生 14%~77% 误报；
/// 2) 真实明日方舟血条必定是细水平条带（占格高 <=12%）、从左侧起始连续延伸、上下存在清晰色差/亮度边界
///    （上方暗描边、下方技力条或暗槽），且非满血时右侧紧邻暗炭灰空槽（或白色护盾段后再接暗槽）；
/// 3) 采样水平带中心行 `py = (up + dn) / 2` 可避开顶部 1px 抗锯齿混合带并消除 540p/1080p 纵向抖动。
#[inline]
fn sample_tile_dense(
    rgba: &[u8],
    w: u32,
    h: u32,
    stride: usize,
    rect: NormRect,
) -> TileSample {
    let sw = w as usize;
    let sh = h as usize;
    let x0 = ((rect.x0 * w as f32).floor() as usize).min(sw.saturating_sub(1));
    let y0 = ((rect.y0 * h as f32).floor() as usize).min(sh.saturating_sub(1));
    let x1 = ((rect.x1 * w as f32).ceil() as usize).clamp(x0 + 1, sw);
    let y1 = ((rect.y1 * h as f32).ceil() as usize).clamp(y0 + 1, sh);
    let span_x = x1 - x0;
    let span_y = y1 - y0;

    let mut sum = [0.0f32; 3];
    let mut yellow_hits = 0u8;
    let mut crown_gold_hits = 0u8;
    let mut red_hits = 0u8;
    let mut coarse_red_hits = 0u8;
    let mut upper_red_hits = 0u8;
    let mut lower_red_hits = 0u8;
    let mut coarse_best_red_row: Option<(usize, u8)> = None;
    const N: usize = 5;
    let y_mid = y0 + span_y / 2;

    for iy in 0..N {
        let py = (y0 + (iy * span_y + span_y / 2) / N).min(y1 - 1);
        let row_off = py * stride;
        let mut row_red_coarse = 0u8;
        for ix in 0..N {
            let px = (x0 + (ix * span_x + span_x / 2) / N).min(x1 - 1);
            let idx = row_off + px * 4;
            let r = rgba[idx] as f32 * (1.0 / 255.0);
            let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
            let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
            sum[0] += r;
            sum[1] += g;
            sum[2] += b;

            // 5×5 粗采样不累计 cyan_hits：干员蓝色披风、蓝门边框与冰面地砖会在此触发大量虚假友方血条误报
            if r >= 0.68 && g >= 0.60 && b <= 0.38 && (r - b) >= 0.30 {
                yellow_hits = yellow_hits.saturating_add(1);
            }
            if r >= 0.68 && g <= 0.36 && b <= 0.36 && (r - g.max(b)) >= 0.30 {
                red_hits = red_hits.saturating_add(1);
                coarse_red_hits = coarse_red_hits.saturating_add(1);
                row_red_coarse = row_red_coarse.saturating_add(1);
                if py < y_mid {
                    upper_red_hits = upper_red_hits.saturating_add(1);
                } else {
                    lower_red_hits = lower_red_hits.saturating_add(1);
                }
            }
        }
        if row_red_coarse > 0
            && coarse_best_red_row.map_or(true, |(_, best_c)| row_red_coarse > best_c)
        {
            coarse_best_red_row = Some((py, row_red_coarse));
        }
    }

    // 底部血条/技力条逐行扫描（严格 y_step = 1 × 8 探测列），收集青蓝条带与峰值红血条行
    let bar_y0 = (y0 + (span_y * 62) / 100).min(sh.saturating_sub(1));
    // 高台干员血条在透视下可贴近 y1 下缘 5%~8%，放宽至 y1 + span_y/10 确保无损 1080p 不漏检
    let bar_y1 = (y1 + (span_y / 10)).min(sh).max(bar_y0 + 1);
    let bar_x0 = (x0 + (span_x * 15) / 100).min(x1 - 1);
    let bar_x1 = (x0 + (span_x * 85) / 100).clamp(bar_x0 + 1, x1);
    let bar_span_x = bar_x1 - bar_x0;

    const PROBE_COLS: usize = 8;
    let mut probe_xs = [0usize; PROBE_COLS];
    for (i, slot) in probe_xs.iter_mut().enumerate() {
        *slot = (bar_x0 + (i * bar_span_x + bar_span_x / 2) / PROBE_COLS).min(bar_x1 - 1);
    }

    const MAX_BAR_ROWS: usize = 160;
    let mut row_cyan_counts = [0u8; MAX_BAR_ROWS];
    let n_bar_rows = (bar_y1 - bar_y0).min(MAX_BAR_ROWS);
    let mut any_bar_cyan = false;
    let mut best_red_row: Option<(usize, u8)> = None;
    for (rel_y, py) in (bar_y0..bar_y1).enumerate() {
        let row_off = py * stride;
        let mut row_cyan = 0u8;
        let mut row_red = 0u8;
        for &px in &probe_xs {
            let idx = row_off + px * 4;
            let r = rgba[idx] as f32 * (1.0 / 255.0);
            let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
            let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
            if is_cyan_hp_px(r, g, b) {
                row_cyan = row_cyan.saturating_add(1);
            }
            if r >= 0.72 && g >= 0.62 && b <= 0.32 && (r - b) >= 0.35 {
                yellow_hits = yellow_hits.saturating_add(1);
            }
            if is_red_hp_px(r, g, b) {
                red_hits = red_hits.saturating_add(1);
                lower_red_hits = lower_red_hits.saturating_add(1);
                row_red = row_red.saturating_add(1);
            }
        }
        if rel_y < n_bar_rows {
            row_cyan_counts[rel_y] = row_cyan;
            if row_cyan > 0 {
                any_bar_cyan = true;
            }
        }
        if row_red > 0 && best_red_row.map_or(true, |(_, best_r)| row_red > best_r) {
            best_red_row = Some((py, row_red));
        }
    }

    // 沿候选青蓝水平带中心行做 20 列扫描，叠加：
    // 1) 细条带厚度上限（拒绝均匀蓝色地板/水面）；
    // 2) 左锚定连续青蓝段 + 右侧紧邻白色护盾段；
    // 3) 非满血时右侧暗炭灰空槽校验；
    // 4) 条带上下高对比色差/亮度跳变校验。
    const HP_SCAN_COLS: usize = 20;
    let mut scan_xs = [0usize; HP_SCAN_COLS];
    for (i, slot) in scan_xs.iter_mut().enumerate() {
        *slot = (bar_x0 + (i * bar_span_x + bar_span_x / 2) / HP_SCAN_COLS).min(bar_x1 - 1);
    }

    let mut cyan_hp_ratio: Option<f32> = None;
    let mut cyan_hits: u8 = 0;
    if any_bar_cyan {
        // 真实血条占格高 2%~8%（360p 极低分辨率下含取整至多 5px），均匀蓝色地砖/水面则覆盖整个底部扫描带（~48%）
        let max_band_h = ((span_y * 14) / 100).max(5);
        let max_probe_above = (span_y / 25).clamp(2, 4);
        let max_probe_below = (span_y / 18).clamp(3, 6);
        let mut best_score = -1.0f32;

        let mut i = 0usize;
        while i < n_bar_rows {
            if row_cyan_counts[i] == 0 {
                i += 1;
                continue;
            }
            let b_start = i;
            let mut peak_y = i;
            let mut peak_c = row_cyan_counts[i];
            while i < n_bar_rows && row_cyan_counts[i] > 0 {
                if row_cyan_counts[i] > peak_c {
                    peak_c = row_cyan_counts[i];
                    peak_y = i;
                }
                i += 1;
            }
            let b_end = i - 1;

            // 围绕峰值行收紧连续高命中核心带，避免单点拖尾虚增厚度
            let thresh_c = (((peak_c as usize) * 3 + 4) / 5).max(1) as u8;
            let mut up = peak_y;
            while up > b_start && row_cyan_counts[up - 1] >= thresh_c {
                up -= 1;
            }
            let mut dn = peak_y;
            while dn < b_end && row_cyan_counts[dn + 1] >= thresh_c {
                dn += 1;
            }
            let band_h = dn - up + 1;
            if band_h > max_band_h {
                continue;
            }

            // 取条带中心行采样，避开上下 1px 抗锯齿混合边
            let py = bar_y0 + (up + dn) / 2;
            let row_off = py * stride;
            let mut c_m = [false; HP_SCAN_COLS];
            let mut w_m = [false; HP_SCAN_COLS];
            let mut d_m = [false; HP_SCAN_COLS];
            let mut bar_br = [0.0f32; HP_SCAN_COLS];
            let mut bar_gb = [0.0f32; HP_SCAN_COLS];

            for k in 0..HP_SCAN_COLS {
                let idx = row_off + scan_xs[k] * 4;
                let r = rgba[idx] as f32 * (1.0 / 255.0);
                let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
                let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
                c_m[k] = is_cyan_hp_px(r, g, b);
                w_m[k] = is_shield_hp_px(r, g, b);
                d_m[k] = is_dark_track_px(r, g, b);
                bar_br[k] = b - r;
                bar_gb[k] = 0.5 * (g + b);
            }

            // 要求左锚定连续青蓝段（兼容透视误差允许从 0..5 列起跳）
            let mut start_opt = None;
            for (k, &is_c) in c_m.iter().enumerate().take(5) {
                if is_c {
                    start_opt = Some(k);
                    break;
                }
            }
            let Some(start) = start_opt else {
                continue;
            };

            let mut k = start;
            let mut cyan_cols = 0usize;
            while k < HP_SCAN_COLS {
                if c_m[k] {
                    cyan_cols += 1;
                    k += 1;
                } else if k + 1 < HP_SCAN_COLS && c_m[k + 1] {
                    // 容忍 1 列抗锯齿/特效细纹中断
                    cyan_cols += 1;
                    k += 1;
                } else {
                    break;
                }
            }
            let cyan_end = k;
            if cyan_cols < 2 {
                continue;
            }

            // 右侧紧邻白色/银色护盾段：必须同时受上下非纯白边界约束，防止把亮白高台地板误计为护盾
            let y_top_sh = (bar_y0 + up).saturating_sub(max_probe_above.min(2));
            let y_bot_sh = (bar_y0 + dn + max_probe_below.min(2)).min(sh.saturating_sub(1));
            let mut shield_cols = 0usize;
            while k < HP_SCAN_COLS && w_m[k] {
                let px = scan_xs[k];
                let t_idx = y_top_sh * stride + px * 4;
                let b_idx = y_bot_sh * stride + px * 4;
                let top_white = is_shield_hp_px(
                    rgba[t_idx] as f32 * (1.0 / 255.0),
                    rgba[t_idx + 1] as f32 * (1.0 / 255.0),
                    rgba[t_idx + 2] as f32 * (1.0 / 255.0),
                );
                let bot_white = is_shield_hp_px(
                    rgba[b_idx] as f32 * (1.0 / 255.0),
                    rgba[b_idx + 1] as f32 * (1.0 / 255.0),
                    rgba[b_idx + 2] as f32 * (1.0 / 255.0),
                );
                if top_white && bot_white {
                    break;
                }
                shield_cols += 1;
                k += 1;
            }
            let fill_end = k;
            let fill_cols = cyan_cols + shield_cols;

            // 非满血短条（fill_cols <= 13）必须在右侧紧邻处存在暗炭灰空槽，否则拒判为杂色/蓝砖误报
            let rem_cols = HP_SCAN_COLS.saturating_sub(fill_end);
            let mut dark_right = 0usize;
            let mut adj_dark = 0usize;
            for (offset, &is_d) in d_m[fill_end..HP_SCAN_COLS].iter().enumerate() {
                if is_d {
                    dark_right += 1;
                    if offset < 4 {
                        adj_dark += 1;
                    }
                }
            }
            if fill_cols <= 13 {
                let min_dark_right = ((rem_cols * 35) / 100).max(2);
                if adj_dark < 2 && dark_right < min_dark_right {
                    continue;
                }
            }

            // 上下边界高对比校验：在条带上方 1..=max_probe_above 与下方 1..=max_probe_below 行上
            // 必须出现明显的青蓝衰减（色差 b-r 跳变或青蓝亮度 (g+b)/2 跳变，或暗描边），拒绝均匀蓝地砖与渐变水面
            let span_cols = (cyan_end - start) as f32;
            let mut best_top_frac = 0.0f32;
            let mut best_top_contrast = 0.0f32;
            for dy in 1..=max_probe_above {
                let Some(yt) = (bar_y0 + up).checked_sub(dy) else {
                    break;
                };
                let t_off = yt * stride;
                let mut ok_cnt = 0usize;
                let mut sum_step = 0.0f32;
                for col in start..cyan_end {
                    let idx = t_off + scan_xs[col] * 4;
                    let r = rgba[idx] as f32 * (1.0 / 255.0);
                    let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
                    let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
                    let step = (bar_br[col] - (b - r)).max(bar_gb[col] - 0.5 * (g + b));
                    sum_step += step;
                    if step >= 0.14 || r.max(g).max(b) <= 0.40 {
                        ok_cnt += 1;
                    }
                }
                let frac = ok_cnt as f32 / span_cols;
                let mean_c = sum_step / span_cols;
                if frac > best_top_frac || (frac == best_top_frac && mean_c > best_top_contrast) {
                    best_top_frac = frac;
                    best_top_contrast = mean_c;
                }
            }

            let mut best_bot_frac = 0.0f32;
            let mut best_bot_contrast = 0.0f32;
            for dy in 1..=max_probe_below {
                let yb = bar_y0 + dn + dy;
                if yb >= sh {
                    break;
                }
                let b_off = yb * stride;
                let mut ok_cnt = 0usize;
                let mut sum_step = 0.0f32;
                for col in start..cyan_end {
                    let idx = b_off + scan_xs[col] * 4;
                    let r = rgba[idx] as f32 * (1.0 / 255.0);
                    let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
                    let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
                    let step = (bar_br[col] - (b - r)).max(bar_gb[col] - 0.5 * (g + b));
                    sum_step += step;
                    if step >= 0.16 || r.max(g).max(b) <= 0.40 {
                        ok_cnt += 1;
                    }
                }
                let frac = ok_cnt as f32 / span_cols;
                let mean_c = sum_step / span_cols;
                if frac > best_bot_frac || (frac == best_bot_frac && mean_c > best_bot_contrast) {
                    best_bot_frac = frac;
                    best_bot_contrast = mean_c;
                }
            }

            if best_top_frac < 0.70 || best_bot_frac < 0.75 {
                continue;
            }
            if best_top_contrast < 0.15 || best_bot_contrast < 0.18 {
                continue;
            }

            let ratio = (fill_cols as f32 / HP_SCAN_COLS as f32).clamp(0.05, 1.0);
            let score = fill_cols as f32
                + if adj_dark >= 2 { 3.0 } else { 0.0 }
                + (best_top_contrast + best_bot_contrast) * 4.0;
            if score > best_score {
                best_score = score;
                cyan_hp_ratio = Some(ratio);
                cyan_hits = fill_cols.min(255) as u8;
            }
        }
    }

    let red_hp_ratio = best_red_row.or(coarse_best_red_row).map(|(py, _)| {
        let row_off = py * stride;
        let mut hits = 0usize;
        for &px in &scan_xs {
            let idx = row_off + px * 4;
            let r = rgba[idx] as f32 * (1.0 / 255.0);
            let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
            let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
            if is_red_hp_px(r, g, b) || (r >= 0.68 && g <= 0.36 && b <= 0.36 && (r - g.max(b)) >= 0.30)
            {
                hits += 1;
            }
        }
        (hits as f32 / HP_SCAN_COLS as f32).clamp(0.05, 1.0)
    });

    // 头顶金色 skill_ready 菱形图标扫描（位于干员头顶上方 y0 - 0.65h .. y0 + 0.28h，严格亮金阈值防误检橙黄技力条）
    let crown_y0 = y0.saturating_sub((span_y * 65) / 100);
    let crown_y1 = (y0 + (span_y * 28) / 100).min(sh).max(crown_y0 + 1);
    let crown_x0 = (x0 + (span_x * 24) / 100).min(x1 - 1);
    let crown_x1 = (x0 + (span_x * 76) / 100).clamp(crown_x0 + 1, sw);
    let c_step_y = ((crown_y1 - crown_y0) / 8).max(1);
    let c_step_x = ((crown_x1 - crown_x0) / 6).max(1);
    let mut cy = crown_y0;
    while cy < crown_y1 {
        let row_off = cy * stride;
        let mut cx = crown_x0;
        while cx < crown_x1 {
            let idx = row_off + cx * 4;
            let r = rgba[idx] as f32 * (1.0 / 255.0);
            let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
            let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
            if r >= 0.88 && g >= 0.78 && b <= 0.24 && (r - b) >= 0.60 {
                crown_gold_hits = crown_gold_hits.saturating_add(1);
            }
            cx += c_step_x;
        }
        cy += c_step_y;
    }

    let inv = 1.0 / (N * N) as f32;
    TileSample {
        mean_rgb: [sum[0] * inv, sum[1] * inv, sum[2] * inv],
        cyan_hits,
        yellow_hits,
        crown_gold_hits,
        red_hits,
        coarse_red_hits,
        upper_red_hits,
        lower_red_hits,
        cyan_hp_ratio,
        red_hp_ratio,
    }
}

/// 战斗底栏干员卡立绘裁剪区域（避开右上角费用白字徽章与顶栏职业图标，供 2D dHash 稳定提取）。
#[inline]
pub(crate) fn dock_portrait_rect(rect: NormRect) -> NormRect {
    NormRect {
        x0: rect.x0 + (rect.x1 - rect.x0) * 0.12,
        y0: rect.y0 + (rect.y1 - rect.y0) * 0.34,
        x1: rect.x0 + (rect.x1 - rect.x0) * 0.88,
        y1: rect.y0 + (rect.y1 - rect.y0) * 0.90,
    }
}

/// 零堆分配最小权二分图完美匹配（经典 1-indexed Kuhn-Munkres，维度 `n <= 12` 耗时 < 0.01ms）。
///
/// 为什么使用精确二分图而非贪心匹配：
/// 开局 8~12 张手牌若存在潜能减费导致的费用乱序或双同费干员互换，贪心匹配容易被局部最优锁定错误槽位；
/// 在 `N <= 12` 规模下栈上 Kuhn-Munkres 无堆分配且必得全局最小汉明+秩先验总代价。
fn solve_min_cost_assignment(
    cost: &[[f32; MAX_PHYS_DOCK_SLOTS]; MAX_PHYS_DOCK_SLOTS],
    n: usize,
) -> [usize; MAX_PHYS_DOCK_SLOTS] {
    let mut row_to_col = [0usize; MAX_PHYS_DOCK_SLOTS];
    if n == 0 || n > MAX_PHYS_DOCK_SLOTS {
        return row_to_col;
    }
    let mut u = [0.0f32; MAX_PHYS_DOCK_SLOTS + 1];
    let mut v = [0.0f32; MAX_PHYS_DOCK_SLOTS + 1];
    let mut p = [0usize; MAX_PHYS_DOCK_SLOTS + 1];
    let mut way = [0usize; MAX_PHYS_DOCK_SLOTS + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = [f32::INFINITY; MAX_PHYS_DOCK_SLOTS + 1];
        let mut used = [false; MAX_PHYS_DOCK_SLOTS + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f32::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta || j1 == 0 {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    for j in 1..=n {
        if p[j] >= 1 && p[j] <= n {
            row_to_col[p[j] - 1] = j - 1;
        }
    }
    row_to_col
}

/// 基于 `ScreenLayout`（`rt` 右上锚定）构建战斗顶栏 `[||]` 暂停按钮归一化框。
pub(crate) fn battle_pause_button_rect(layout: &ScreenLayout) -> Option<NormRect> {
    let s = layout.scale;
    if !s.is_finite() || s <= 0.0 {
        return None;
    }
    let act_right = (layout.act_x0 + layout.act_w) as f32;
    let act_top = layout.act_y0 as f32;
    let (x0, y0) = layout.px_to_norm(act_right - 0.140 * s, act_top + 0.018 * s);
    let (x1, y1) = layout.px_to_norm(act_right - 0.015 * s, act_top + 0.112 * s);
    let x0 = x0.clamp(0.0, 1.0);
    let y0 = y0.clamp(0.0, 1.0);
    let x1 = x1.clamp(0.0, 1.0);
    let y1 = y1.clamp(0.0, 1.0);
    (x0 < x1 && y0 < y1).then_some(NormRect { x0, y0, x1, y1 })
}

/// 基于 `ScreenLayout`（`rt` 右上锚定）构建战斗顶栏 `[1X/2X]` 倍速按钮归一化框。
pub(crate) fn battle_speed_button_rect(layout: &ScreenLayout) -> Option<NormRect> {
    let s = layout.scale;
    if !s.is_finite() || s <= 0.0 {
        return None;
    }
    let act_right = (layout.act_x0 + layout.act_w) as f32;
    let act_top = layout.act_y0 as f32;
    let (x0, y0) = layout.px_to_norm(act_right - 0.295 * s, act_top + 0.018 * s);
    let (x1, y1) = layout.px_to_norm(act_right - 0.145 * s, act_top + 0.112 * s);
    let x0 = x0.clamp(0.0, 1.0);
    let y0 = y0.clamp(0.0, 1.0);
    let x1 = x1.clamp(0.0, 1.0);
    let y1 = y1.clamp(0.0, 1.0);
    (x0 < x1 && y0 < y1).then_some(NormRect { x0, y0, x1, y1 })
}

/// 基于 `ScreenLayout`（`rb` 右下锚定）构建战斗右下角 DP 费用数字徽章归一化框。
pub(crate) fn battle_dp_badge_rect(layout: &ScreenLayout) -> Option<NormRect> {
    let s = layout.scale;
    if !s.is_finite() || s <= 0.0 {
        return None;
    }
    let act_right = (layout.act_x0 + layout.act_w) as f32;
    let act_bottom = (layout.act_y0 + layout.act_h) as f32;
    let (x0, y0) = layout.px_to_norm(act_right - 0.200 * s, act_bottom - 0.305 * s);
    let (x1, y1) = layout.px_to_norm(act_right - 0.012 * s, act_bottom - 0.178 * s);
    let x0 = x0.clamp(0.0, 1.0);
    let y0 = y0.clamp(0.0, 1.0);
    let x1 = x1.clamp(0.0, 1.0);
    let y1 = y1.clamp(0.0, 1.0);
    (x0 < x1 && y0 < y1).then_some(NormRect { x0, y0, x1, y1 })
}

/// 检查给定 HUD 区域内是否存在清晰的白色 UI 图标/数字笔画（同时排除全黑底与全白过场闪屏）。
#[inline]
fn has_white_hud_glyph(
    rgba: &[u8],
    w: u32,
    h: u32,
    stride: usize,
    rect: NormRect,
) -> bool {
    let sw = w as usize;
    let sh = h as usize;
    let x0 = ((rect.x0 * w as f32).floor() as usize).min(sw.saturating_sub(1));
    let y0 = ((rect.y0 * h as f32).floor() as usize).min(sh.saturating_sub(1));
    let x1 = ((rect.x1 * w as f32).ceil() as usize).clamp(x0 + 1, sw);
    let y1 = ((rect.y1 * h as f32).ceil() as usize).clamp(y0 + 1, sh);
    let span_x = x1 - x0;
    let span_y = y1 - y0;
    const N: usize = 8;
    let mut white_hits = 0usize;
    for iy in 0..N {
        let py = (y0 + (iy * span_y + span_y / 2) / N).min(y1 - 1);
        let row_off = py * stride;
        for ix in 0..N {
            let px = (x0 + (ix * span_x + span_x / 2) / N).min(x1 - 1);
            let idx = row_off + px * 4;
            let r = rgba[idx] as f32 * (1.0 / 255.0);
            let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
            let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            let chroma = r.max(g).max(b) - r.min(g).min(b);
            if luma >= 0.78 && chroma <= 0.22 {
                white_hits += 1;
            }
        }
    }
    (2..=52).contains(&white_hits)
}

/// 纯像素战斗 HUD 探针（<0.05ms）：同时检验右上角 `[1X/2X]` + `[||]` 白字控件与右下角 DP 费用徽章。
pub(crate) fn probe_battle_hud(
    rgba: &[u8],
    w: u32,
    h: u32,
    stride: usize,
    layout: &ScreenLayout,
) -> bool {
    let (Some(spd_r), Some(pause_r), Some(dp_r)) = (
        battle_speed_button_rect(layout),
        battle_pause_button_rect(layout),
        battle_dp_badge_rect(layout),
    ) else {
        return false;
    };
    has_white_hud_glyph(rgba, w, h, stride, spd_r)
        && has_white_hud_glyph(rgba, w, h, stride, pause_r)
        && has_white_hud_glyph(rgba, w, h, stride, dp_r)
}

/// 纯像素 `1×/2×` 倍速按钮探针（<0.02ms）：依据右上角倍速框内高亮像素水平跨度与填充密度区分 `2X` 双箭头与 `1X` 单箭头。
pub(crate) fn probe_battle_speed(
    rgba: &[u8],
    w: u32,
    h: u32,
    stride: usize,
    layout: &ScreenLayout,
) -> Option<u8> {
    let rect = battle_speed_button_rect(layout)?;
    let sw = w as usize;
    let sh = h as usize;
    let x0 = ((rect.x0 * w as f32).floor() as usize).min(sw.saturating_sub(1));
    let y0 = ((rect.y0 * h as f32).floor() as usize).min(sh.saturating_sub(1));
    let x1 = ((rect.x1 * w as f32).ceil() as usize).clamp(x0 + 1, sw);
    let y1 = ((rect.y1 * h as f32).ceil() as usize).clamp(y0 + 1, sh);
    let span_x = x1 - x0;
    let span_y = y1 - y0;

    const NX: usize = 16;
    const NY: usize = 10;
    let mut bright_count = 0usize;
    let mut col_has_bright = [false; NX];

    for iy in 0..NY {
        let py = (y0 + (iy * span_y + span_y / 2) / NY).min(y1 - 1);
        let row_off = py * stride;
        for ix in 0..NX {
            let px = (x0 + (ix * span_x + span_x / 2) / NX).min(x1 - 1);
            let idx = row_off + px * 4;
            let r = rgba[idx] as f32 * (1.0 / 255.0);
            let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
            let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            let chroma = r.max(g).max(b) - r.min(g).min(b);
            if luma >= 0.78 && chroma <= 0.25 {
                bright_count += 1;
                col_has_bright[ix] = true;
            }
        }
    }

    let fill_ratio = bright_count as f32 / (NX * NY) as f32;
    if bright_count < 4 || fill_ratio > 0.75 {
        return None;
    }
    let mut min_col = NX;
    let mut max_col = 0usize;
    let mut active_cols = 0usize;
    for (ix, &hit) in col_has_bright.iter().enumerate() {
        if hit {
            min_col = min_col.min(ix);
            max_col = max_col.max(ix);
            active_cols += 1;
        }
    }
    let h_span = if max_col >= min_col {
        (max_col - min_col + 1) as f32 / NX as f32
    } else {
        0.0
    };

    if h_span >= 0.50 && fill_ratio >= 0.16 && active_cols >= 8 {
        Some(2)
    } else {
        Some(1)
    }
}

/// 计算矩形区域二维梯度哈希（30-bit 水平差分 + 30-bit 垂直差分 + 4-bit 象限相对均值 = 64-bit dHash，零分配，<0.02ms）。
///
/// 为什么采用水平+垂直双向梯度而非纯水平差分：
/// 纯水平差分对横向条纹/上下色块立绘会产生全 0 哈希；叠加垂直梯度后对任意立绘方向均具强区分度，
/// 并由编队视觉探针 `probe_squad_cards` 与战斗底栏 Re-ID 共用确保 100% 算法一致。
#[inline]
pub(crate) fn compute_dhash_rgba(
    rgba: &[u8],
    w: u32,
    h: u32,
    stride: usize,
    rect: NormRect,
) -> u64 {
    let sw = w as usize;
    let sh = h as usize;
    let x0 = ((rect.x0 * w as f32).floor() as usize).min(sw.saturating_sub(1));
    let y0 = ((rect.y0 * h as f32).floor() as usize).min(sh.saturating_sub(1));
    let x1 = ((rect.x1 * w as f32).ceil() as usize).clamp(x0 + 1, sw);
    let y1 = ((rect.y1 * h as f32).ceil() as usize).clamp(y0 + 1, sh);
    let span_x = x1 - x0;
    let span_y = y1 - y0;

    // 采样 6×6 亮度网格（36 像素），提取 30 位水平差分 + 30 位垂直差分 + 4 位象限相对均值
    let mut grid = [[0.0f32; 6]; 6];
    let mut mean = 0.0f32;
    for ry in 0..6usize {
        let py = (y0 + (ry * span_y + span_y / 2) / 6).min(y1 - 1);
        let row_off = py * stride;
        for rx in 0..6usize {
            let px = (x0 + (rx * span_x + span_x / 2) / 6).min(x1 - 1);
            let idx = row_off + px * 4;
            let luma = 0.299 * rgba[idx] as f32
                + 0.587 * rgba[idx + 1] as f32
                + 0.114 * rgba[idx + 2] as f32;
            grid[ry][rx] = luma;
            mean += luma;
        }
    }
    mean *= 1.0 / 36.0;

    let mut hash = 0u64;
    let mut bit = 0u32;
    for ry in 0..6usize {
        for rx in 0..5usize {
            if grid[ry][rx + 1] > grid[ry][rx] + 1.0 {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    for ry in 0..5usize {
        for rx in 0..6usize {
            if grid[ry + 1][rx] > grid[ry][rx] + 1.0 {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    for q in 0..4usize {
        let r0 = (q / 2) * 3;
        let c0 = (q % 2) * 3;
        let mut q_sum = 0.0f32;
        for dr in 0..3 {
            for dc in 0..3 {
                q_sum += grid[r0 + dr][c0 + dc];
            }
        }
        if q_sum * (1.0 / 9.0) > mean {
            hash |= 1u64 << bit;
        }
        bit += 1;
    }
    hash
}

/// 干员轮盘（点选已部署干员后展开的左侧信息卡 + 菱形轮盘）纯视觉探针结果。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadialProbeResult {
    /// 左侧干员信息卡特征（蓝青色血条 / 生命值药丸条）是否命中。
    /// 严格 Fail-Closed：仅当 `has_left_op_card == true` 时 `target_xy` 才可能为 `Some`。
    pub has_left_op_card: bool,
    /// 命中目标按钮（技能 `READY` 或撤退图标）的归一化全屏点击坐标 `(x, y) in [0.0, 1.0]`。
    pub target_xy: Option<(f32, f32)>,
}

/// 纯 Rust 零堆分配干员轮盘视觉探针：
/// 1. 首先校验左侧干员信息卡（`y ∈ [0.43, 0.56] * act_h` 处的高饱和青蓝色血条/生命药丸条），
///    未命中立即 Fail-Closed 返回 `(false, None)`，杜绝在非轮盘画面误点地图红/绿噪点；
/// 2. `is_retreat == false`（技能开启）：在 `[0.28..0.90]×[0.20..0.85]` 搜索高亮草绿色 `READY` 徽章
///    的最密局部聚簇并向上微偏 `0.035 * act_h` 落于技能大图标中心；
/// 3. `is_retreat == true`（撤退）：在 `[0.25..0.85]×[0.12..0.72]` 搜索暗底紧凑赤红撤退小人聚簇，
///    结构性排除大块白框红底技能图标与零散红点。
pub fn probe_operator_radial(
    rgba: &[u8],
    width: u32,
    height: u32,
    stride_bytes: usize,
    layout: &ScreenLayout,
    is_retreat: bool,
) -> RadialProbeResult {
    let none = RadialProbeResult {
        has_left_op_card: false,
        target_xy: None,
    };
    if width == 0 || height == 0 || layout.act_w < 32 || layout.act_h < 32 {
        return none;
    }
    let min_stride = (width as usize).saturating_mul(4);
    if stride_bytes < min_stride || rgba.len() < stride_bytes.saturating_mul(height as usize) {
        return none;
    }

    let act_x0 = layout.act_x0 as usize;
    let act_y0 = layout.act_y0 as usize;
    let act_w = layout.act_w as usize;
    let act_h = layout.act_h as usize;
    let act_x1 = (act_x0 + act_w).min(width as usize);
    let act_y1 = (act_y0 + act_h).min(height as usize);
    let step = (act_h / 360).max(1);

    // 1) 左侧干员信息卡青蓝血条/生命值药丸条签名检测（即使 1% 血量，右侧实心青色数值框依然高对比度可见）
    let lx0 = act_x0;
    let lx_span = ((0.68 * act_h as f32).round() as usize).min((0.40 * act_w as f32).round() as usize);
    let lx1 = (act_x0 + lx_span.max(1)).min(act_x1);
    let ly0 = (act_y0 + (0.43 * act_h as f32).round() as usize).min(act_y1);
    let ly1 = (act_y0 + (0.56 * act_h as f32).round() as usize).min(act_y1);

    let mut cyan_count = 0usize;
    let mut total_samples = 0usize;
    let mut min_cx = usize::MAX;
    let mut max_cx = 0usize;
    let mut best_row_cyan = 0usize;

    let mut py = ly0;
    while py < ly1 {
        let row_off = py * stride_bytes;
        let mut row_cyan = 0usize;
        let mut px = lx0;
        while px < lx1 {
            total_samples += 1;
            let off = row_off + px * 4;
            let r = rgba[off] as i32;
            let g = rgba[off + 1] as i32;
            let b = rgba[off + 2] as i32;
            if b >= 170 && g >= 120 && r <= 120 && (b - r) >= 60 {
                cyan_count += 1;
                row_cyan += 1;
                if px < min_cx {
                    min_cx = px;
                }
                if px > max_cx {
                    max_cx = px;
                }
            }
            px += step;
        }
        if row_cyan > best_row_cyan {
            best_row_cyan = row_cyan;
        }
        py += step;
    }

    let span_x = if cyan_count > 0 {
        max_cx.saturating_sub(min_cx)
    } else {
        0
    };
    let cyan_ratio = cyan_count as f32 / total_samples.max(1) as f32;
    let best_row_px = (best_row_cyan * step) as f32;
    let has_left_op_card = cyan_count >= 12
        && cyan_ratio >= 0.015
        && (span_x as f32) >= 0.06 * act_h as f32
        && best_row_px >= 0.05 * act_h as f32;

    if !has_left_op_card {
        return none;
    }

    // 2) 目标按钮视觉聚簇定位
    if !is_retreat {
        // SkillOn：扫描中右侧战场亮草绿 READY 徽章
        const GRID_X: usize = 16;
        const GRID_Y: usize = 12;
        let rx0 = (act_x0 + (0.28 * act_w as f32).round() as usize).min(act_x1);
        let rx1 = (act_x0 + (0.90 * act_w as f32).round() as usize).min(act_x1);
        let ry0 = (act_y0 + (0.20 * act_h as f32).round() as usize).min(act_y1);
        let ry1 = (act_y0 + (0.85 * act_h as f32).round() as usize).min(act_y1);
        let rw = rx1.saturating_sub(rx0);
        let rh = ry1.saturating_sub(ry0);
        if rw < 8 || rh < 8 {
            return RadialProbeResult {
                has_left_op_card: true,
                target_xy: None,
            };
        }

        let mut grid = [0u32; GRID_X * GRID_Y];
        let mut total_green = 0u32;
        let mut y = ry0;
        while y < ry1 {
            let gy = (((y - ry0) * GRID_Y) / rh).min(GRID_Y - 1);
            let row_off = y * stride_bytes;
            let mut x = rx0;
            while x < rx1 {
                let off = row_off + x * 4;
                let r = rgba[off] as i32;
                let g = rgba[off + 1] as i32;
                let b = rgba[off + 2] as i32;
                if r >= 120 && g >= 180 && b <= 90 && g > r + 20 {
                    let gx = (((x - rx0) * GRID_X) / rw).min(GRID_X - 1);
                    grid[gy * GRID_X + gx] = grid[gy * GRID_X + gx].saturating_add(1);
                    total_green = total_green.saturating_add(1);
                }
                x += step;
            }
            y += step;
        }
        if total_green < 20 {
            return RadialProbeResult {
                has_left_op_card: true,
                target_xy: None,
            };
        }

        let mut best_sum = 0u32;
        let mut bx = 0usize;
        let mut by = 0usize;
        for cy in 0..GRID_Y {
            for cx in 0..GRID_X {
                let mut sum = 0u32;
                for dy in cy.saturating_sub(1)..=(cy + 1).min(GRID_Y - 1) {
                    for dx in cx.saturating_sub(1)..=(cx + 1).min(GRID_X - 1) {
                        sum = sum.saturating_add(grid[dy * GRID_X + dx]);
                    }
                }
                if sum > best_sum {
                    best_sum = sum;
                    bx = cx;
                    by = cy;
                }
            }
        }
        if best_sum < 20 {
            return RadialProbeResult {
                has_left_op_card: true,
                target_xy: None,
            };
        }

        let sub_x0 = rx0 + (bx.saturating_sub(1) * rw) / GRID_X;
        let sub_x1 = (rx0 + (((bx + 2).min(GRID_X)) * rw + GRID_X - 1) / GRID_X).min(rx1);
        let sub_y0 = ry0 + (by.saturating_sub(1) * rh) / GRID_Y;
        let sub_y1 = (ry0 + (((by + 2).min(GRID_Y)) * rh + GRID_Y - 1) / GRID_Y).min(ry1);

        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        let mut cnt = 0u32;
        let mut min_x = usize::MAX;
        let mut max_x = 0usize;
        let mut min_y = usize::MAX;
        let mut max_y = 0usize;

        let mut y = sub_y0;
        while y < sub_y1 {
            let row_off = y * stride_bytes;
            let mut x = sub_x0;
            while x < sub_x1 {
                let off = row_off + x * 4;
                let r = rgba[off] as i32;
                let g = rgba[off + 1] as i32;
                let b = rgba[off + 2] as i32;
                if r >= 120 && g >= 180 && b <= 90 && g > r + 20 {
                    sum_x += x as f64;
                    sum_y += y as f64;
                    cnt += 1;
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
                x += step;
            }
            y += step;
        }

        let bw = max_x.saturating_sub(min_x) as f32;
        let bh = max_y.saturating_sub(min_y) as f32;
        let max_box = 0.35 * act_h as f32;
        if cnt < 20 || bw > max_box || bh > max_box {
            return RadialProbeResult {
                has_left_op_card: true,
                target_xy: None,
            };
        }

        let ready_cx = (sum_x / cnt as f64) as f32;
        let ready_cy = (sum_y / cnt as f64) as f32;
        let click_y = (ready_cy - 0.035 * act_h as f32)
            .clamp(act_y0 as f32, (act_y1.saturating_sub(1)) as f32);
        let norm = sanitize_norm(ready_cx / width as f32, click_y / height as f32);
        RadialProbeResult {
            has_left_op_card: true,
            target_xy: norm,
        }
    } else {
        // Retreat：扫描暗底紧凑赤红撤退图标（迭代提取最多 6 个候选峰，排除大块白框红底技能图标）
        const GRID_X: usize = 20;
        const GRID_Y: usize = 14;
        let rx0 = (act_x0 + (0.25 * act_w as f32).round() as usize).min(act_x1);
        let rx1 = (act_x0 + (0.85 * act_w as f32).round() as usize).min(act_x1);
        let ry0 = (act_y0 + (0.12 * act_h as f32).round() as usize).min(act_y1);
        let ry1 = (act_y0 + (0.72 * act_h as f32).round() as usize).min(act_y1);
        let rw = rx1.saturating_sub(rx0);
        let rh = ry1.saturating_sub(ry0);
        if rw < 8 || rh < 8 {
            return RadialProbeResult {
                has_left_op_card: true,
                target_xy: None,
            };
        }

        let mut grid = [0u32; GRID_X * GRID_Y];
        let mut total_red = 0u32;
        let mut y = ry0;
        while y < ry1 {
            let gy = (((y - ry0) * GRID_Y) / rh).min(GRID_Y - 1);
            let row_off = y * stride_bytes;
            let mut x = rx0;
            while x < rx1 {
                let off = row_off + x * 4;
                let r = rgba[off] as i32;
                let g = rgba[off + 1] as i32;
                let b = rgba[off + 2] as i32;
                if r >= 145 && g <= 80 && b <= 75 && (r - g) >= 75 {
                    let gx = (((x - rx0) * GRID_X) / rw).min(GRID_X - 1);
                    grid[gy * GRID_X + gx] = grid[gy * GRID_X + gx].saturating_add(1);
                    total_red = total_red.saturating_add(1);
                }
                x += step;
            }
            y += step;
        }
        if total_red < 12 {
            return RadialProbeResult {
                has_left_op_card: true,
                target_xy: None,
            };
        }

        let rad = (0.065 * act_h as f32).round().max(6.0) as usize;
        let excl = 0.10 * act_h as f32;
        let max_compact_box = 0.13 * act_h as f32;
        let mut best_cand: Option<(f32, f32, f32)> = None;

        for _ in 0..6 {
            let mut best_sum = 0u32;
            let mut bx = 0usize;
            let mut by = 0usize;
            for cy in 0..GRID_Y {
                for cx in 0..GRID_X {
                    let mut sum = 0u32;
                    for dy in cy.saturating_sub(1)..=(cy + 1).min(GRID_Y - 1) {
                        for dx in cx.saturating_sub(1)..=(cx + 1).min(GRID_X - 1) {
                            sum = sum.saturating_add(grid[dy * GRID_X + dx]);
                        }
                    }
                    if sum > best_sum {
                        best_sum = sum;
                        bx = cx;
                        by = cy;
                    }
                }
            }
            if best_sum < 12 {
                break;
            }

            // 计算该 3×3 局部峰的精确质心，随后在 grid 中抑制其周围排斥半径以继续发现次峰（如撤退图标）
            let sub_x0 = rx0 + (bx.saturating_sub(1) * rw) / GRID_X;
            let sub_x1 = (rx0 + (((bx + 2).min(GRID_X)) * rw + GRID_X - 1) / GRID_X).min(rx1);
            let sub_y0 = ry0 + (by.saturating_sub(1) * rh) / GRID_Y;
            let sub_y1 = (ry0 + (((by + 2).min(GRID_Y)) * rh + GRID_Y - 1) / GRID_Y).min(ry1);

            let mut peak_sx = 0.0f64;
            let mut peak_sy = 0.0f64;
            let mut peak_cnt = 0u32;
            let mut y = sub_y0;
            while y < sub_y1 {
                let row_off = y * stride_bytes;
                let mut x = sub_x0;
                while x < sub_x1 {
                    let off = row_off + x * 4;
                    let r = rgba[off] as i32;
                    let g = rgba[off + 1] as i32;
                    let b = rgba[off + 2] as i32;
                    if r >= 145 && g <= 80 && b <= 75 && (r - g) >= 75 {
                        peak_sx += x as f64;
                        peak_sy += y as f64;
                        peak_cnt += 1;
                    }
                    x += step;
                }
                y += step;
            }
            if peak_cnt == 0 {
                grid[by * GRID_X + bx] = 0;
                continue;
            }
            let cx = (peak_sx / peak_cnt as f64) as f32;
            let cy = (peak_sy / peak_cnt as f64) as f32;

            for gy_i in 0..GRID_Y {
                let cell_y = ry0 as f32 + ((gy_i as f32 + 0.5) * rh as f32) / GRID_Y as f32;
                for gx_i in 0..GRID_X {
                    let cell_x = rx0 as f32 + ((gx_i as f32 + 0.5) * rw as f32) / GRID_X as f32;
                    if (cell_x - cx).abs() <= excl && (cell_y - cy).abs() <= excl {
                        grid[gy_i * GRID_X + gx_i] = 0;
                    }
                }
            }

            // 评估候选局部正方形 patch 的红密度、暗底占比与白框占比
            let px0 = (cx as usize).saturating_sub(rad).max(act_x0);
            let px1 = ((cx as usize) + rad).min(act_x1);
            let py0 = (cy as usize).saturating_sub(rad).max(act_y0);
            let py1 = ((cy as usize) + rad).min(act_y1);

            let mut patch_tot = 0u32;
            let mut rcnt = 0u32;
            let mut dark_cnt = 0u32;
            let mut white_cnt = 0u32;
            let mut rsx = 0.0f64;
            let mut rsy = 0.0f64;
            let mut rmin_x = usize::MAX;
            let mut rmax_x = 0usize;
            let mut rmin_y = usize::MAX;
            let mut rmax_y = 0usize;

            let mut py = py0;
            while py < py1 {
                let row_off = py * stride_bytes;
                let mut px = px0;
                while px < px1 {
                    patch_tot += 1;
                    let off = row_off + px * 4;
                    let r = rgba[off] as i32;
                    let g = rgba[off + 1] as i32;
                    let b = rgba[off + 2] as i32;
                    if r >= 145 && g <= 80 && b <= 75 && (r - g) >= 75 {
                        rcnt += 1;
                        rsx += px as f64;
                        rsy += py as f64;
                        rmin_x = rmin_x.min(px);
                        rmax_x = rmax_x.max(px);
                        rmin_y = rmin_y.min(py);
                        rmax_y = rmax_y.max(py);
                    } else if r <= 50 && g <= 50 && b <= 50 {
                        dark_cnt += 1;
                    } else if r >= 220 && g >= 220 && b >= 220 {
                        white_cnt += 1;
                    }
                    px += step;
                }
                py += step;
            }

            if rcnt < 12 || patch_tot == 0 {
                continue;
            }
            let bw = rmax_x.saturating_sub(rmin_x) as f32;
            let bh = rmax_y.saturating_sub(rmin_y) as f32;
            if bw > max_compact_box || bh > max_compact_box {
                continue;
            }
            let red_d = rcnt as f32 / patch_tot as f32;
            let dark_d = dark_cnt as f32 / patch_tot as f32;
            let white_d = white_cnt as f32 / patch_tot as f32;
            if red_d > 0.40 || dark_d < 0.25 || (white_d >= 0.06 && dark_d < 0.35) {
                continue;
            }

            let rcx = (rsx / rcnt as f64) as f32;
            let rcy = (rsy / rcnt as f64) as f32;
            let score = dark_d * 2.0 - (rcy / height as f32) * 0.5 - (rcx / width as f32) * 0.2;
            if best_cand.is_none_or(|(best_s, _, _)| score > best_s) {
                best_cand = Some((score, rcx / width as f32, rcy / height as f32));
            }
        }

        RadialProbeResult {
            has_left_op_card: true,
            target_xy: best_cand.and_then(|(_, nx, ny)| sanitize_norm(nx, ny)),
        }
    }
}

/// 计算画面中央区域平均亮度（用于 `BattleStateEstimator` 与 `CombatSession` 共用黑屏切场过渡帧判定 `< 0.06`）。
#[inline]
pub(crate) fn frame_center_luma(rgba: &[u8], w: u32, h: u32, stride: usize) -> f32 {
    sample_rect_luma_chroma(
        rgba,
        w,
        h,
        stride,
        NormRect {
            x0: 0.15,
            y0: 0.20,
            x1: 0.85,
            y1: 0.80,
        },
        4,
    )
    .0
}

#[inline]
fn sample_rect_luma_chroma(
    rgba: &[u8],
    w: u32,
    h: u32,
    stride: usize,
    rect: NormRect,
    n: usize,
) -> (f32, f32) {
    let sw = w as usize;
    let sh = h as usize;
    let x0 = ((rect.x0 * w as f32).floor() as usize).min(sw.saturating_sub(1));
    let y0 = ((rect.y0 * h as f32).floor() as usize).min(sh.saturating_sub(1));
    let x1 = ((rect.x1 * w as f32).ceil() as usize).clamp(x0 + 1, sw);
    let y1 = ((rect.y1 * h as f32).ceil() as usize).clamp(y0 + 1, sh);
    let span_x = x1 - x0;
    let span_y = y1 - y0;
    let n = n.max(1);

    let mut sum_luma = 0.0f32;
    let mut sum_chroma = 0.0f32;
    for iy in 0..n {
        let py = (y0 + (iy * span_y + span_y / 2) / n).min(y1 - 1);
        let row_off = py * stride;
        for ix in 0..n {
            let px = (x0 + (ix * span_x + span_x / 2) / n).min(x1 - 1);
            let idx = row_off + px * 4;
            let r = rgba[idx] as f32 * (1.0 / 255.0);
            let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
            let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
            sum_luma += 0.299 * r + 0.587 * g + 0.114 * b;
            sum_chroma += r.max(g).max(b) - r.min(g).min(b);
        }
    }
    let inv = 1.0 / (n * n) as f32;
    (sum_luma * inv, sum_chroma * inv)
}

#[inline]
fn sample_rect_mean_rgb(
    rgba: &[u8],
    w: u32,
    h: u32,
    stride: usize,
    rect: NormRect,
    n: usize,
) -> [f32; 3] {
    let sw = w as usize;
    let sh = h as usize;
    let x0 = ((rect.x0 * w as f32).floor() as usize).min(sw.saturating_sub(1));
    let y0 = ((rect.y0 * h as f32).floor() as usize).min(sh.saturating_sub(1));
    let x1 = ((rect.x1 * w as f32).ceil() as usize).clamp(x0 + 1, sw);
    let y1 = ((rect.y1 * h as f32).ceil() as usize).clamp(y0 + 1, sh);
    let span_x = x1 - x0;
    let span_y = y1 - y0;
    let n = n.max(1);
    let mut sr = 0.0f32;
    let mut sg = 0.0f32;
    let mut sb = 0.0f32;
    for iy in 0..n {
        let py = (y0 + (iy * span_y + span_y / 2) / n).min(y1 - 1);
        let row_off = py * stride;
        for ix in 0..n {
            let px = (x0 + (ix * span_x + span_x / 2) / n).min(x1 - 1);
            let idx = row_off + px * 4;
            sr += rgba[idx] as f32 * (1.0 / 255.0);
            sg += rgba[idx + 1] as f32 * (1.0 / 255.0);
            sb += rgba[idx + 2] as f32 * (1.0 / 255.0);
        }
    }
    let inv = 1.0 / (n * n) as f32;
    [sr * inv, sg * inv, sb * inv]
}

fn sample_rect_max_luma(
    rgba: &[u8],
    w: u32,
    h: u32,
    stride: usize,
    rect: NormRect,
    n: usize,
) -> f32 {
    let sw = w as usize;
    let sh = h as usize;
    let x0 = ((rect.x0 * w as f32).floor() as usize).min(sw.saturating_sub(1));
    let y0 = ((rect.y0 * h as f32).floor() as usize).min(sh.saturating_sub(1));
    let x1 = ((rect.x1 * w as f32).ceil() as usize).clamp(x0 + 1, sw);
    let y1 = ((rect.y1 * h as f32).ceil() as usize).clamp(y0 + 1, sh);
    let span_x = x1 - x0;
    let span_y = y1 - y0;
    let n = n.max(1);

    let mut max_luma = 0.0f32;
    for iy in 0..n {
        let py = (y0 + (iy * span_y + span_y / 2) / n).min(y1 - 1);
        let row_off = py * stride;
        for ix in 0..n {
            let px = (x0 + (ix * span_x + span_x / 2) / n).min(x1 - 1);
            let idx = row_off + px * 4;
            let r = rgba[idx] as f32 * (1.0 / 255.0);
            let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
            let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            if luma > max_luma {
                max_luma = luma;
            }
        }
    }
    max_luma
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::combat::geometry::dock_slot_box;
    use crate::combat::stage::{BuildableKind, RowOrigin, StageTilePreset};

    fn synthetic_1_7_json() -> String {
        let mut tiles = Vec::with_capacity(7 * 11);
        for r in 0..7u8 {
            for c in 0..11u8 {
                let (height, buildable, tile_key) = if r == 0 || r == 6 {
                    (0, BuildableKind::None, "tile_forbidden")
                } else if r == 3 && c == 0 {
                    (0, BuildableKind::None, "tile_end")
                } else if (r == 1 || r == 3 || r == 5) && c == 10 {
                    (0, BuildableKind::None, "tile_start")
                } else if (r == 2 || r == 4) && (5..=8).contains(&c) {
                    (1, BuildableKind::Ranged, "tile_wall")
                } else if c == 0 || c == 9 || c == 10 {
                    (0, BuildableKind::None, "tile_forbidden")
                } else {
                    (0, BuildableKind::Melee, "tile_road")
                };
                tiles.push(StageTilePreset {
                    row: r,
                    col: c,
                    height,
                    buildable,
                    tile_key: tile_key.to_string(),
                });
            }
        }
        let preset = StagePreset {
            schema_version: 1,
            stage_code: "1-7".into(),
            rows: 7,
            cols: 11,
            row_origin: RowOrigin::BottomUp,
            view: [0.0, -4.81, -7.76],
            view_side: [0.59750986, -5.31, -8.642108],
            initial_dp: 10.0,
            dp_rate_per_sec: 1.0,
            deploy_limit: 8,
            life_points: 3,
            tiles,
            squad_defaults: SquadSlotPreset::standard_8op_defaults(),
            stage_preview: None,
            avg_def_norm: None,
            avg_res_norm: None,
            ri: Vec::new(),
        };
        serde_json::to_string(&preset).unwrap()
    }

    fn paint_rect(
        buf: &mut [u8],
        w: u32,
        h: u32,
        stride: usize,
        rect: NormRect,
        rgba: [u8; 4],
    ) {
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
    }

    #[test]
    fn estimator_produces_finite_valid_v7_batch_and_enforces_mask_invariants_on_1_7() {
        let mut est = BattleStateEstimator::new();
        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4 + 64;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let mut frame = vec![32u8; stride * (h as usize)];

        // 未加载关卡时返回 None
        assert!(est
            .update_from_frame(&frame, w, h, stride, &layout, &dock, 0.25, None, &[], None)
            .is_none());

        // 加载 1-7 预设
        let summary = est.load_stage_preset(&synthetic_1_7_json()).unwrap();
        assert_eq!(summary.format_label(), "1-7 (7x11)");

        // 先跑 1 帧建立投影表，再在屏幕上绘制亮卡槽 + 红血条敌人 + 青蓝/黄血条已部署友方
        let _ = est
            .update_from_frame(&frame, w, h, stride, &layout, &dock, 0.25, Some(22.0), &[], None)
            .unwrap();
        let proj = est.tile_projection().unwrap();

        // 点亮槽位 0 (vanguard cost=10) 与槽位 1 (sniper cost=13)
        paint_rect(
            &mut frame,
            w,
            h,
            stride,
            dock_slot_box(&layout, &dock, 0).unwrap(),
            [235, 220, 190, 255],
        );
        paint_rect(
            &mut frame,
            w,
            h,
            stride,
            dock_slot_box(&layout, &dock, 1).unwrap(),
            [230, 215, 200, 255],
        );
        // 在地面格 (3, 7) 绘制红色敌方血条
        paint_rect(
            &mut frame,
            w,
            h,
            stride,
            proj.tile_box(3, 7).unwrap(),
            [235, 40, 40, 255],
        );
        // 在高台格 (4, 6) 绘制黄色技力满槽（追踪槽位 2 已部署于此且朝左）
        paint_rect(
            &mut frame,
            w,
            h,
            stride,
            proj.tile_box(4, 6).unwrap(),
            [245, 220, 40, 255],
        );

        let mut tracked = [None; V7_SQUAD_SLOTS];
        tracked[2] = Some(TrackedDeploy {
            row: 4,
            col: 6,
            dir: CombatDirection::Left,
            deploy_seq: 1,
        });

        let batch = est
            .update_from_frame(
                &frame,
                w,
                h,
                stride,
                &layout,
                &dock,
                0.25,
                Some(22.0),
                &tracked,
                None,
            )
            .expect("loaded preset must produce V7TensorBatch");

        // 1) 严格通过 V7 10×14 画布 + 7×11 关卡校验（零 NaN/Inf）
        batch.validate_for_stage(7, 11).unwrap();

        // 2) Padding 区 (r>=7 或 c>=11) 必须 ch0=0 且 mask_tile=0
        for r in 0..V7_GRID_H_PAD {
            for c in 0..V7_GRID_W_PAD {
                let p_idx = r * V7_GRID_W_PAD + c;
                if r >= 7 || c >= 11 {
                    assert_eq!(batch.grid[p_idx], 0.0, "padding ch0 must be 0");
                    for k in 0..V7_SQUAD_SLOTS {
                        assert_eq!(
                            batch.mask_tile[k * V7_TILES_PAD + p_idx],
                            0.0,
                            "padding mask_tile must be 0"
                        );
                    }
                } else {
                    assert_eq!(batch.grid[p_idx], 1.0, "valid tile ch0 must be 1");
                }
            }
        }

        // 3) 掩码安全不变量：仅槽位 2 已追踪，因此 SkillOn/Retreat 仅允许槽位 2；槽位 0/1 允许部署
        assert_eq!(batch.mask_type[0], 1.0); // Deploy
        assert_eq!(batch.mask_type[1], 1.0); // SkillOn (slot 2 yellow ready)
        assert_eq!(batch.mask_type[3], 1.0); // Retreat (slot 2 tracked)
        assert_eq!(batch.mask_slot[0 * V7_SQUAD_SLOTS + 0], 1.0);
        assert_eq!(batch.mask_slot[0 * V7_SQUAD_SLOTS + 1], 1.0);
        assert_eq!(batch.mask_slot[0 * V7_SQUAD_SLOTS + 2], 0.0); // deployed slot cannot deploy again
        for k in 0..V7_SQUAD_SLOTS {
            if k != 2 {
                assert_eq!(
                    batch.mask_slot[1 * V7_SQUAD_SLOTS + k],
                    0.0,
                    "untracked slot {k} must NEVER have SkillOn mask"
                );
                assert_eq!(
                    batch.mask_slot[2 * V7_SQUAD_SLOTS + k],
                    0.0,
                    "untracked slot {k} must NEVER have SkillOff mask"
                );
                assert_eq!(
                    batch.mask_slot[3 * V7_SQUAD_SLOTS + k],
                    0.0,
                    "untracked slot {k} must NEVER have Retreat mask"
                );
            }
        }
        assert_eq!(batch.mask_slot[1 * V7_SQUAD_SLOTS + 2], 1.0);
        assert_eq!(batch.mask_slot[3 * V7_SQUAD_SLOTS + 2], 1.0);

        // 4) 敌方红血条必须写入 (3, 7) 的 ground_enemy 通道与 Top-8 实体第 0 槽；朝向 Left 写入 ch11
        let foe_idx = 3 * V7_GRID_W_PAD + 7;
        assert!(batch.grid[15 * V7_TILES_PAD + foe_idx] > 0.0);
        assert_eq!(batch.entity_tiles[0], foe_idx as i16);
        assert_eq!(batch.entities[15], 1.0); // valid flag
        let ally_idx = 4 * V7_GRID_W_PAD + 6;
        assert_eq!(batch.grid[11 * V7_TILES_PAD + ally_idx], 1.0, "Left dir must write ch11");
        assert_eq!(batch.grid[9 * V7_TILES_PAD + ally_idx], 0.0, "ch9 must NOT be hardcoded");

        // 5) 费用扣减与撤退返还验证 + reset_for_trial(false) 保留 Try-2 事件验证
        est.on_deploy_confirmed(0); // vanguard cost = 10
        assert!((est.dp_est - 12.0).abs() < 1e-4);
        est.on_retreat_confirmed(0); // refund 5
        assert!((est.dp_est - 17.0).abs() < 1e-4);
        est.record_op_died(4, 6);
        assert_eq!(est.visual_events.len(), 1);
        est.reset_for_trial(false);
        assert_eq!(est.visual_events.len(), 1, "Try-2 reset must preserve Try-1 events");
        assert!(est.visual_events[0].from_prev_trial);

        // 6) reset() 清理费用、时间与事件后依然保持合法静态网格
        est.reset();
        assert!((est.dp_est - 10.0).abs() < 1e-4);
        assert_eq!(est.elapsed_s, 0.0);
        assert!(est.visual_events.is_empty());
        assert_eq!(est.batch.grid[0], 1.0);
    }

    #[test]
    fn dock_dhash_tracks_rightward_shift_after_deploy() {
        let mut est = BattleStateEstimator::new();
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();
        let w = 800u32;
        let h = 450u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();

        // 绘制 3 个纹理截然不同的干员立绘卡片（不同斜率/条纹图案，确保 dHash 汉明距离远大于 20）
        let draw_card = |buf: &mut [u8], phys_slot: u8, pattern: u8| {
            let rect = dock_slot_box(&layout, &dock, phys_slot).unwrap();
            let x0 = (rect.x0 * w as f32).floor() as usize;
            let y0 = (rect.y0 * h as f32).floor() as usize;
            let x1 = ((rect.x1 * w as f32).ceil() as usize).min(w as usize);
            let y1 = ((rect.y1 * h as f32).ceil() as usize).min(h as usize);
            for y in y0..y1 {
                let row = y * stride;
                let dy = y - y0;
                for x in x0..x1 {
                    let dx = x - x0;
                    let v = match pattern {
                        0 => if dx < (x1 - x0) / 2 { 220u8 } else { 40u8 },
                        1 => if dy < (y1 - y0) / 2 { 45u8 } else { 235u8 },
                        _ => if ((dx / 8) + (dy / 8)) % 2 == 0 { 240u8 } else { 30u8 },
                    };
                    let off = row + x * 4;
                    buf[off..off + 4].copy_from_slice(&[v, v.saturating_sub(15), 255 - v / 2, 255]);
                }
            }
        };

        // t=0: 物理槽 0=卡A, 1=卡B, 2=卡C -> 锁定参考 dHash
        let mut frame0 = vec![20u8; stride * (h as usize)];
        draw_card(&mut frame0, 0, 0);
        draw_card(&mut frame0, 1, 1);
        draw_card(&mut frame0, 2, 2);
        let _ = est
            .update_from_frame(&frame0, w, h, stride, &layout, &dock, 0.25, Some(20.0), &[], None)
            .unwrap();
        assert_eq!(est.logical_to_physical_dock()[0], Some(0));
        assert_eq!(est.logical_to_physical_dock()[1], Some(1));
        assert_eq!(est.logical_to_physical_dock()[2], Some(2));

        // t=1: 部署了逻辑槽 0 (卡A)，卡B 右移到物理槽 0，卡C 右移到物理槽 1！
        let mut frame1 = vec![20u8; stride * (h as usize)];
        draw_card(&mut frame1, 0, 1);
        draw_card(&mut frame1, 1, 2);
        let mut tracked = [None; V7_SQUAD_SLOTS];
        tracked[0] = Some(TrackedDeploy {
            row: 3,
            col: 5,
            dir: CombatDirection::Right,
            deploy_seq: 1,
        });
        let _ = est
            .update_from_frame(
                &frame1,
                w,
                h,
                stride,
                &layout,
                &dock,
                0.25,
                Some(10.0),
                &tracked,
                None,
            )
            .unwrap();
        assert_eq!(est.logical_to_physical_dock()[0], None);
        assert_eq!(
            est.logical_to_physical_dock()[1],
            Some(0),
            "logical slot 1 (Card B) must remap to physical slot 0 after shift"
        );
        assert_eq!(
            est.logical_to_physical_dock()[2],
            Some(1),
            "logical slot 2 (Card C) must remap to physical slot 1 after shift"
        );
        assert!(est.stats().dock_remap_hits >= 2);
    }

    #[test]
    fn v11_estimator_enforces_vision_coarse_alignment_dps_aggro_ranged_hit_and_try2_fail_heatmap() {
        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V11);
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();

        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4 + 32;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let mut frame = vec![32u8; stride * (h as usize)];

        // 1) build_tensors=false 仍执行 4 FPS 追踪但跳过张量返回
        assert!(matches!(
            est.update_from_frame_versioned(
                &frame,
                w,
                h,
                stride,
                &layout,
                &dock,
                0.25,
                Some(25.0),
                &[],
                None,
                &[false; V7_SQUAD_SLOTS],
                false,
            ),
            CombatObsView::None
        ));
        let proj = est.tile_projection().unwrap();

        // 2) 绘制高亮槽位 0(vanguard), 1(sniper) + 地面敌人(3, 7) + 两个已部署友方:
        //    slot 2 (caster arts, seq=1) @ (4, 6) Left, slot 4 (defender phys, seq=2) @ (3, 4) Right
        paint_rect(
            &mut frame,
            w,
            h,
            stride,
            dock_slot_box(&layout, &dock, 0).unwrap(),
            [240, 225, 200, 255],
        );
        paint_rect(
            &mut frame,
            w,
            h,
            stride,
            dock_slot_box(&layout, &dock, 1).unwrap(),
            [240, 225, 200, 255],
        );
        // 满血青蓝血条给 slot 2 @ (4, 6) 与 slot 4 @ (3, 4)（严格绘在格内血条带，避免整格纯蓝溢出污染邻格基线）
        for &(rr, cc) in &[(4u8, 6u8), (3u8, 4u8)] {
            let r_tile = proj.tile_box(rr, cc).unwrap();
            let full_bar = NormRect {
                x0: r_tile.x0 + (r_tile.x1 - r_tile.x0) * 0.15,
                y0: r_tile.y0 + (r_tile.y1 - r_tile.y0) * 0.72,
                x1: r_tile.x0 + (r_tile.x1 - r_tile.x0) * 0.85,
                y1: r_tile.y0 + (r_tile.y1 - r_tile.y0) * 0.80,
            };
            paint_rect(&mut frame, w, h, stride, full_bar, [110, 190, 228, 255]);
        }
        // 红色敌方血条给 (3, 7)（大面积红条会在 V7 触发 is_elite=1，但 V11 visionCoarse 必须屏蔽为 0！）
        paint_rect(
            &mut frame,
            w,
            h,
            stride,
            proj.tile_box(3, 7).unwrap(),
            [240, 30, 30, 255],
        );

        let mut tracked = [None; V7_SQUAD_SLOTS];
        tracked[2] = Some(TrackedDeploy {
            row: 4,
            col: 6,
            dir: CombatDirection::Left,
            deploy_seq: 1,
        });
        tracked[4] = Some(TrackedDeploy {
            row: 3,
            col: 4,
            dir: CombatDirection::Right,
            deploy_seq: 2,
        });

        let CombatObsView::V11(b1) = est.update_from_frame_versioned(
            &frame,
            w,
            h,
            stride,
            &layout,
            &dock,
            0.25,
            Some(25.0),
            &tracked,
            None,
            &[false; V7_SQUAD_SLOTS],
            true,
        ) else {
            panic!("expected CombatObsView::V11");
        };
        b1.validate_for_stage(7, 11).unwrap();

        // A) visionCoarse 严格屏蔽校验
        let foe_idx = 3 * V7_GRID_W_PAD + 7;
        assert_eq!(b1.grid[20 * V7_TILES_PAD + foe_idx], 0.25);
        assert_eq!(b1.grid[21 * V7_TILES_PAD + foe_idx], 0.10);
        assert_eq!(b1.grid[22 * V7_TILES_PAD + foe_idx], 0.0, "V11 grid[22] must be masked");
        assert!(b1.grid[25 * V7_TILES_PAD + foe_idx] > 0.0);

        // B) entities[8, 18]: valid 位于 index 17，[4..5]/[10..12]/[15..16] 均为 0
        assert_eq!(b1.entity_tiles[0], foe_idx as i16);
        assert_eq!(b1.entities[4], 0.0);
        assert_eq!(b1.entities[5], 0.0);
        assert_eq!(b1.entities[10], 0.0);
        assert_eq!(b1.entities[11], 0.0);
        assert_eq!(b1.entities[12], 0.0);
        assert_eq!(b1.entities[15], 0.0);
        assert_eq!(b1.entities[16], 0.0);
        assert_eq!(b1.entities[17], 1.0);

        // C) squad_tiles + deploy_order_rank + aggro (slot 4 seq=2 > slot 2 seq=1)
        let idx_s2 = 4 * V7_GRID_W_PAD + 6;
        let idx_s4 = 3 * V7_GRID_W_PAD + 4;
        assert_eq!(b1.squad_tiles[2], idx_s2 as i16);
        assert_eq!(b1.squad_tiles[4], idx_s4 as i16);
        assert_eq!(b1.squad_tiles[0], 0);
        assert!((b1.squad[2 * V11_SQUAD_FEAT + 56] - 0.5).abs() < 1e-6);
        assert!((b1.squad[4 * V11_SQUAD_FEAT + 56] - 1.0).abs() < 1e-6);
        assert!(
            b1.grid[37 * V7_TILES_PAD + idx_s4] > b1.grid[37 * V7_TILES_PAD + idx_s2],
            "later-deployed slot 4 must have higher aggro weight on grid[37]"
        );

        // D) 分类 DPS 覆盖：slot 2 (caster arts + anti-air) 覆盖 (4, 6)，slot 4 (defender phys) 覆盖 (3, 4)
        assert!(b1.grid[33 * V7_TILES_PAD + idx_s2] > 0.0, "caster must populate arts_dps_cov");
        assert!(b1.grid[35 * V7_TILES_PAD + idx_s2] > 0.0, "caster must populate anti_air_cov");
        assert!(b1.grid[32 * V7_TILES_PAD + idx_s4] > 0.0, "defender must populate phys_dps_cov");

        // E) glob[0..27] 校验：glob[2..=4]=[1,0,0], glob[19..27]=stage_preview
        assert_eq!(b1.glob[2], 1.0);
        assert_eq!(b1.glob[3], 0.0);
        assert_eq!(b1.glob[4], 0.0);
        assert_eq!(b1.glob[12], 0.0);
        assert_eq!(b1.glob[19], 0.5);

        // F) 5D u8 dir_bias：已部署的 slot 2 必须全 0；可部署的 slot 0 在合法地块非 0
        let s2_base = 2 * V7_TILES_PAD * V7_DIRS * V11_DIR_BIAS_FEAT;
        assert!(
            b1.dir_bias_u8[s2_base..s2_base + V7_TILES_PAD * V7_DIRS * V11_DIR_BIAS_FEAT]
                .iter()
                .all(|&v| v == 0),
            "deployed slot must have zeroed dir_bias_u8"
        );
        let s0_base = 0 * V7_TILES_PAD * V7_DIRS * V11_DIR_BIAS_FEAT;
        assert!(
            b1.dir_bias_u8[s0_base..s0_base + V7_TILES_PAD * V7_DIRS * V11_DIR_BIAS_FEAT]
                .iter()
                .any(|&v| v > 0),
            "deployable slot 0 must produce non-zero quantized dir_bias_u8"
        );

        // 未部署且未发生过撤退/阵亡的灰卡槽位 3 不应被误标为 redeploying (squad[47]==0)
        assert_eq!(b1.squad[3 * V11_SQUAD_FEAT + 47], 0.0);

        // G) 远程受击视觉启发式：slot 2 @ (4, 6) 无近战接敌但 HP 从满血跌落 -> grid[36]=1/3 & squad[2,58]=1
        let mut frame_hit = frame.clone();
        // 将 (4, 6) 清回背景并仅涂一条极细青蓝像素使 cyan_hits 显著下降（模拟掉血 >= 5%）
        let r_s2 = proj.tile_box(4, 6).unwrap();
        paint_rect(&mut frame_hit, w, h, stride, r_s2, [32, 32, 32, 255]);
        let thin_bar = NormRect {
            x0: r_s2.x0 + (r_s2.x1 - r_s2.x0) * 0.20,
            y0: r_s2.y0 + (r_s2.y1 - r_s2.y0) * 0.65,
            x1: r_s2.x0 + (r_s2.x1 - r_s2.x0) * 0.30,
            y1: r_s2.y0 + (r_s2.y1 - r_s2.y0) * 0.72,
        };
        paint_rect(&mut frame_hit, w, h, stride, thin_bar, [30, 210, 240, 255]);
        let CombatObsView::V11(b_hit) = est.update_from_frame_versioned(
            &frame_hit,
            w,
            h,
            stride,
            &layout,
            &dock,
            0.25,
            Some(25.0),
            &tracked,
            None,
            &[false; V7_SQUAD_SLOTS],
            true,
        ) else {
            panic!("expected V11");
        };
        assert!(
            (b_hit.grid[36 * V7_TILES_PAD + idx_s2] - (1.0 / 3.0)).abs() < 1e-5,
            "single ranged hit must scale grid[36] by 1/3, got {}",
            b_hit.grid[36 * V7_TILES_PAD + idx_s2]
        );
        assert_eq!(b_hit.squad[2 * V11_SQUAD_FEAT + 58], 1.0);

        // H) Try-2 失败热力图：记录 slot 2 阵亡后 reset_for_trial(false) -> EV_OP_DIED 幅值为 0.65 且邻格高斯衰减
        est.record_op_died_slot(2, 4, 6);
        est.reset_for_trial(false);
        let CombatObsView::V11(b_try2) = est.update_from_frame_versioned(
            &frame,
            w,
            h,
            stride,
            &layout,
            &dock,
            0.25,
            Some(25.0),
            &[],
            None,
            &[false; V7_SQUAD_SLOTS],
            true,
        ) else {
            panic!("expected V11");
        };
        assert!((b_try2.grid[31 * V7_TILES_PAD + idx_s2] - 0.65).abs() < 1e-5);
        assert!(
            (b_try2.grid[31 * V7_TILES_PAD + (4 * V7_GRID_W_PAD + 5)] - 0.65 * (-0.5f32).exp())
                .abs()
                < 1e-5
        );
        assert!((b_try2.glob[12] - (1.0 / 3.0)).abs() < 1e-5);
        assert!(b_try2.glob[18] > 0.0, "prev_trial_end_s must populate glob[18] on Try-2");
    }

    #[test]
    fn v11_dir_bias_parity_for_pure_heal_skill_range_all_and_strictly_unhealable() {
        let mut preset: StagePreset = serde_json::from_str(&synthetic_1_7_json()).unwrap();
        // slot 5 = medic (pure heal, 无 skill_range_offsets -> dim 8 必为 0)
        // slot 6 = 改为全图纯医疗（skill_range_all=true -> dim 8=1.0, dim 9 对全图 fail_heatmap 求和）
        // slot 4 = defender 改为 strictly_unhealable=true（不应计入 ally_injured）
        preset.squad_defaults[4].strictly_unhealable = true;
        preset.squad_defaults[5].skill_range_offsets = None;
        preset.squad_defaults[5].skill_range_all = false;
        preset.squad_defaults[6].is_heal_pure = true;
        preset.squad_defaults[6].is_ranged = true;
        preset.squad_defaults[6].is_melee = false;
        preset.squad_defaults[6].skill_range_all = true;
        preset.squad_defaults[6].cost = 10.0;
        preset.squad_defaults[5].cost = 10.0;

        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V11);
        est.load_stage_preset(&serde_json::to_string(&preset).unwrap()).unwrap();

        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let mut frame = vec![32u8; stride * (h as usize)];

        // 预热建立投影表并在 (3, 7) 记录阵亡事件切入 Try-2（生成 fail_heatmap）
        let _ = est.update_from_frame_versioned(
            &frame,
            w,
            h,
            stride,
            &layout,
            &dock,
            0.25,
            Some(30.0),
            &[],
            None,
            &[false; V7_SQUAD_SLOTS],
            false,
        );
        let proj = est.tile_projection().unwrap();
        est.record_op_died_slot(0, 3, 7);
        est.reset_for_trial(false);

        // 点亮槽位 5 与 6；在 (3, 4) 放置绝食重装 slot 4；在 (3, 5) 格中心涂红血条（防 3D 框体溢出到邻格，精确验证 d²=2 权重 0.5）
        paint_rect(&mut frame, w, h, stride, dock_slot_box(&layout, &dock, 5).unwrap(), [240, 225, 200, 255]);
        paint_rect(&mut frame, w, h, stride, dock_slot_box(&layout, &dock, 6).unwrap(), [240, 225, 200, 255]);
        paint_rect(&mut frame, w, h, stride, proj.tile_box(3, 4).unwrap(), [30, 210, 240, 255]);
        let r_foe = proj.tile_box(3, 5).unwrap();
        let inner_foe = NormRect {
            x0: r_foe.x0 + (r_foe.x1 - r_foe.x0) * 0.30,
            y0: r_foe.y0 + (r_foe.y1 - r_foe.y0) * 0.30,
            x1: r_foe.x0 + (r_foe.x1 - r_foe.x0) * 0.70,
            y1: r_foe.y0 + (r_foe.y1 - r_foe.y0) * 0.70,
        };
        paint_rect(&mut frame, w, h, stride, inner_foe, [240, 30, 30, 255]);

        let mut tracked = [None; V7_SQUAD_SLOTS];
        tracked[4] = Some(TrackedDeploy {
            row: 3,
            col: 4,
            dir: CombatDirection::Right,
            deploy_seq: 1,
        });

        let CombatObsView::V11(b) = est.update_from_frame_versioned(
            &frame,
            w,
            h,
            stride,
            &layout,
            &dock,
            0.25,
            Some(30.0),
            &tracked,
            None,
            &[false; V7_SQUAD_SLOTS],
            true,
        ) else {
            panic!("expected V11");
        };

        let tile_high = 2 * V7_GRID_W_PAD + 6;
        let db_s5 = (5 * V7_TILES_PAD + tile_high) * V7_DIRS * V11_DIR_BIAS_FEAT;
        let db_s6 = (6 * V7_TILES_PAD + tile_high) * V7_DIRS * V11_DIR_BIAS_FEAT;
        let s5_d4 = b.dir_bias_u8[db_s5 + 4];
        let s5_d8 = b.dir_bias_u8[db_s5 + 8];
        let s6_d8 = b.dir_bias_u8[db_s6 + 8];
        let s6_d9 = b.dir_bias_u8[db_s6 + 9];

        // 绝食干员 slot 4 @ (3, 4) 必须从 ally_injured 排除
        assert_eq!(est.ally_injured[3 * V7_GRID_W_PAD + 4], 0.0);
        // slot 5 (pure heal, skill_range_offsets=None) dim 8 == 0
        assert_eq!(s5_d8, 0);
        // slot 5 对角 d²=2 敌人 (3, 5) 必须以权重 0.5 计入 dim 4 (tile_threat_exp)
        let expected_d4 =
            quant_dir_bias_u8((est.vis_threat_tile[3 * V7_GRID_W_PAD + 5] * 0.5).min(3.5));
        assert_eq!(s5_d4, expected_d4);
        // slot 6 (skill_range_all=true) dim 8 == 1.0 (64)，且 dim 9 汇总全图 fail_heatmap (> 0)
        assert_eq!(s6_d8, quant_dir_bias_u8(1.0));
        assert!(s6_d9 > 0, "skill_range_all must sum global prev_fail_heatmap");
    }

    /// 构造高区分度合成干员卡片（12 种正交明暗图案，保证任意两张卡片 64-bit dHash 汉明距离远大于 20）。
    fn paint_distinct_card(
        buf: &mut [u8],
        w: u32,
        h: u32,
        stride: usize,
        layout: &ScreenLayout,
        dock: &DockSpec,
        phys_slot: u8,
        card_id: u8,
    ) {
        let rect = dock_slot_box_phys(layout, dock, phys_slot)
            .unwrap_or_else(|| panic!("phys_slot {phys_slot} out of bounds"));
        let x0 = (rect.x0 * w as f32).floor() as usize;
        let y0 = (rect.y0 * h as f32).floor() as usize;
        let x1 = ((rect.x1 * w as f32).ceil() as usize).min(w as usize);
        let y1 = ((rect.y1 * h as f32).ceil() as usize).min(h as usize);
        let cw = (x1 - x0).max(1);
        let ch = (y1 - y0).max(1);
        // 用黄金比例哈希伪随机 6×6 块矩阵，为 12 张卡生成互不正交的高对比立绘纹理
        let mut seed = (card_id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut cells = [[0u8; 6]; 6];
        for row in &mut cells {
            for cell in row {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *cell = if (seed >> 63) == 1 { 235 } else { 35 };
            }
        }
        for y in y0..y1 {
            let row = y * stride;
            let gy = (((y - y0) * 6) / ch).min(5);
            for x in x0..x1 {
                let gx = (((x - x0) * 6) / cw).min(5);
                let in_badge = (x - x0) * 2 >= cw && (y - y0) * 3 <= ch;
                let px = if in_badge {
                    [250, 250, 250, 255]
                } else {
                    let v = cells[gy][gx];
                    [v, v.saturating_sub(10), 255u8.saturating_sub(v / 2), 255]
                };
                let off = row + x * 4;
                buf[off..off + 4].copy_from_slice(&px);
            }
        }
    }

    #[test]
    fn dock_scanner_11_card_cost_rank_mapping_and_rightward_shift() {
        let mut est = BattleStateEstimator::new();
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();
        let w = 1200u32;
        let h = 540u32; // 严格 20:9（等价 2400×1080 缩放 0.5×），容纳全部 12 张物理卡槽
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();

        // t=0: 绘制 11 张右对齐手牌（p=0 最高费 -> p=10 最低费开局干员）
        let mut frame0 = vec![24u8; stride * (h as usize)];
        for p in 0..11u8 {
            paint_distinct_card(&mut frame0, w, h, stride, &layout, &dock, p, p);
        }
        let _ = est
            .update_from_frame(&frame0, w, h, stride, &layout, &dock, 0.25, Some(25.0), &[], None)
            .unwrap();
        assert_eq!(est.stats().detected_dock_count, 11);

        // standard_8op_defaults 按 cost 降序：
        // rank 0: slot 4 (defender, 21) -> p=0
        // rank 1: slot 2 (caster, 20)   -> p=1
        // rank 2: slot 3 (guard, 18)    -> p=3
        // rank 3: slot 5 (medic, 18)    -> p=4
        // rank 4: slot 6 (supporter, 15)-> p=6
        // rank 5: slot 1 (sniper, 13)   -> p=7
        // rank 6: slot 0 (vanguard, 10) -> p=9
        // rank 7: slot 7 (specialist, 8)-> p=10
        let map0 = est.logical_to_physical_dock();
        assert_eq!(map0[4], Some(0), "highest-cost defender must anchor at p=0");
        assert_eq!(map0[2], Some(1));
        assert_eq!(map0[3], Some(3));
        assert_eq!(map0[5], Some(4));
        assert_eq!(map0[6], Some(6));
        assert_eq!(map0[1], Some(7));
        assert_eq!(map0[0], Some(9), "vanguard must anchor near leftmost cheap openers");
        assert_eq!(map0[7], Some(10), "lowest-cost specialist must anchor at leftmost p=10");

        // t=1: 部署最右侧 slot 4 (原 p=0)，其余 10 张卡整体向右移动 1 格（原 p=10 移至 p=9，原 p=9 移至 p=8）
        let mut frame1 = vec![24u8; stride * (h as usize)];
        for new_p in 0..10u8 {
            let orig_card = new_p + 1;
            paint_distinct_card(&mut frame1, w, h, stride, &layout, &dock, new_p, orig_card);
        }
        let mut tracked = [None; V7_SQUAD_SLOTS];
        tracked[4] = Some(TrackedDeploy {
            row: 3,
            col: 5,
            dir: CombatDirection::Right,
            deploy_seq: 1,
        });
        let _ = est
            .update_from_frame(
                &frame1,
                w,
                h,
                stride,
                &layout,
                &dock,
                0.25,
                Some(10.0),
                &tracked,
                None,
            )
            .unwrap();
        let map1 = est.logical_to_physical_dock();
        assert_eq!(est.stats().detected_dock_count, 10);
        assert_eq!(map1[4], None, "deployed slot 4 must leave dock");
        assert_eq!(map1[7], Some(9), "specialist must track rightward shift p=10 -> p=9");
        assert_eq!(map1[0], Some(8), "vanguard must track rightward shift p=9 -> p=8");
        assert_eq!(map1[2], Some(0), "caster must track rightward shift p=1 -> p=0");
        assert!(est.stats().dock_remap_hits >= 7);
    }

    #[test]
    fn dock_scanner_8_card_preserves_identity_mapping() {
        let mut est = BattleStateEstimator::new();
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();
        let w = 1200u32;
        let h = 540u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();

        let mut frame = vec![24u8; stride * (h as usize)];
        for p in 0..8u8 {
            paint_distinct_card(&mut frame, w, h, stride, &layout, &dock, p, p);
        }
        let _ = est
            .update_from_frame(&frame, w, h, stride, &layout, &dock, 0.25, Some(25.0), &[], None)
            .unwrap();
        assert_eq!(est.stats().detected_dock_count, 8);
        let map = est.logical_to_physical_dock();
        for k in 0..V7_SQUAD_SLOTS {
            assert_eq!(map[k], Some(k as u8), "8-card dock must keep exact 1:1 k->k mapping");
        }
    }

    #[test]
    fn deploy_cooldown_mask_zeroes_v7_and_v11_deploy_masks() {
        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let mut frame = vec![32u8; stride * (h as usize)];
        paint_rect(&mut frame, w, h, stride, dock_slot_box(&layout, &dock, 0).unwrap(), [240, 225, 200, 255]);
        paint_rect(&mut frame, w, h, stride, dock_slot_box(&layout, &dock, 1).unwrap(), [240, 225, 200, 255]);

        let mut cooldown = [false; V7_SQUAD_SLOTS];
        cooldown[0] = true;

        // V7 验证：slot 0 处于失误退避冷却 -> mask_slot[0, 0] 与 mask_tile[0, :] 必须全 0，slot 1 保持 1.0
        let mut est_v7 = BattleStateEstimator::new();
        est_v7.load_stage_preset(&synthetic_1_7_json()).unwrap();
        let CombatObsView::V7(b7) = est_v7.update_from_frame_versioned(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &[], None, &cooldown, true,
        ) else {
            panic!("expected V7");
        };
        assert_eq!(b7.mask_slot[0], 0.0);
        assert!(b7.mask_tile[0..V7_TILES_PAD].iter().all(|&v| v == 0.0));
        assert_eq!(b7.mask_slot[1], 1.0);
        assert!(b7.mask_tile[V7_TILES_PAD..2 * V7_TILES_PAD].iter().any(|&v| v > 0.5));

        // V11 验证：同上
        let mut est_v11 = BattleStateEstimator::new();
        est_v11.set_model_version(CombatModelVersion::V11);
        est_v11.load_stage_preset(&synthetic_1_7_json()).unwrap();
        let CombatObsView::V11(b11) = est_v11.update_from_frame_versioned(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &[], None, &cooldown, true,
        ) else {
            panic!("expected V11");
        };
        assert_eq!(b11.mask_slot[0], 0.0);
        assert!(b11.mask_tile[0..V7_TILES_PAD].iter().all(|&v| v == 0.0));
        assert_eq!(b11.mask_slot[1], 1.0);
        assert!(b11.mask_tile[V7_TILES_PAD..2 * V7_TILES_PAD].iter().any(|&v| v > 0.5));
    }

    fn paint_battle_hud(
        buf: &mut [u8],
        w: u32,
        h: u32,
        stride: usize,
        layout: &ScreenLayout,
        speed_x: u8,
    ) {
        let paint_sub = |buf: &mut [u8], r: NormRect, fx0: f32, fy0: f32, fx1: f32, fy1: f32| {
            let bw = r.x1 - r.x0;
            let bh = r.y1 - r.y0;
            paint_rect(
                buf,
                w,
                h,
                stride,
                NormRect {
                    x0: r.x0 + bw * fx0,
                    y0: r.y0 + bh * fy0,
                    x1: r.x0 + bw * fx1,
                    y1: r.y0 + bh * fy1,
                },
                [248, 248, 248, 255],
            );
        };
        let pause_r = battle_pause_button_rect(layout).unwrap();
        paint_sub(buf, pause_r, 0.28, 0.25, 0.42, 0.75);
        paint_sub(buf, pause_r, 0.58, 0.25, 0.72, 0.75);

        let dp_r = battle_dp_badge_rect(layout).unwrap();
        paint_sub(buf, dp_r, 0.20, 0.25, 0.72, 0.70);

        let spd_r = battle_speed_button_rect(layout).unwrap();
        // 先清空倍速框背景再绘制 1X（窄单箭头）或 2X（宽双箭头）
        paint_rect(buf, w, h, stride, spd_r, [24, 24, 28, 255]);
        if speed_x >= 2 {
            paint_sub(buf, spd_r, 0.12, 0.22, 0.42, 0.78);
            paint_sub(buf, spd_r, 0.52, 0.22, 0.88, 0.78);
        } else {
            paint_sub(buf, spd_r, 0.36, 0.28, 0.56, 0.72);
        }
    }

    #[test]
    fn override_squad_presets_survives_load_stage_and_zeroes_inactive_slots() {
        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V11);
        let mut custom = SquadSlotPreset::standard_8op_defaults().into_iter().take(3).collect::<Vec<_>>();
        custom[0].name_zh = "苇草".into();
        custom[0].cost = 14.0;
        custom[1].name_zh = "阿米娅".into();
        custom[1].cost = 18.0;
        custom[2].name_zh = "斑点".into();
        custom[2].cost = 16.0;

        // 先注入 3 人编队再加载关卡，验证覆盖持久保留且重算新图射程
        est.set_squad_presets(custom);
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();
        assert_eq!(est.active_slot_count(), 3);
        assert_eq!(est.slot_display_name(0), "苇草");
        assert_eq!(est.slot_display_name(1), "阿米娅");
        assert_eq!(est.slot_display_name(2), "斑点");
        assert_eq!(est.slot_display_name(3), "#3");

        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let mut frame = vec![36u8; stride * (h as usize)];
        for p in 0..8u8 {
            paint_rect(
                &mut frame,
                w,
                h,
                stride,
                dock_slot_box(&layout, &dock, p).unwrap(),
                [240, 225, 200, 255],
            );
        }

        // 即使第 0 槽费用=14.0 而 dp_est=12.5（差 1.5 <= 2.0 潜能容差），高亮卡仍应放行部署！
        let CombatObsView::V11(b) = est.update_from_frame_versioned(
            &frame,
            w,
            h,
            stride,
            &layout,
            &dock,
            0.25,
            Some(12.5),
            &[],
            None,
            &[false; V7_SQUAD_SLOTS],
            true,
        ) else {
            panic!("expected V11");
        };
        assert_eq!(b.mask_slot[0], 1.0, "Pot -1/-2 tolerance must allow dp=12.5 for cost=14.0 lit card");
        for inactive in 3..V7_SQUAD_SLOTS {
            let base = inactive * V11_SQUAD_FEAT;
            assert!(
                b.squad[base..base + V11_SQUAD_FEAT].iter().all(|&v| v == 0.0),
                "inactive slot {inactive} must have all-zero V11 squad features"
            );
            for t in 0..V7_MASK_TYPES {
                assert_eq!(
                    b.mask_slot[t * V7_SQUAD_SLOTS + inactive],
                    0.0,
                    "inactive slot {inactive} must be masked out for type {t}"
                );
            }
            let t_base = inactive * V7_TILES_PAD;
            assert!(b.mask_tile[t_base..t_base + V7_TILES_PAD].iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn t0_bipartite_dock_matching_resolves_pot6_cost_inversion_and_equal_cost_ties() {
        let mut est = BattleStateEstimator::new();
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();
        let w = 1200u32;
        let h = 540u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();

        // 在底栏物理位置 0..4 绘制 4 张高区分度立绘卡，顺序故意与理论费用降序颠倒/同费互换：
        // - 物理槽 p=0: card_id=10（同费干员 B）
        // - 物理槽 p=1: card_id=11（潜能 -2 实际降费的干员 A，理论费用 18 但排在右边/中间）
        // - 物理槽 p=2: card_id=12（同费干员 C）
        // - 物理槽 p=3: card_id=13（高费干员 D 被故意错放到最左）
        let mut frame = vec![24u8; stride * (h as usize)];
        for (p, cid) in [(0u8, 10u8), (1, 11), (2, 12), (3, 13)] {
            paint_distinct_card(&mut frame, w, h, stride, &layout, &dock, p, cid);
        }
        let hash_at = |p: u8| -> u64 {
            let rect = dock_slot_box_phys(&layout, &dock, p).unwrap();
            compute_dhash_rgba(&frame, w, h, stride, dock_portrait_rect(rect))
        };

        let mut presets = SquadSlotPreset::standard_8op_defaults().into_iter().take(4).collect::<Vec<_>>();
        // 理论费用：slot0=22(实际在p=3), slot1=18(实际在p=2), slot2=18(实际在p=0), slot3=15(实际在p=1)
        presets[0].cost = 22.0;
        presets[0].portrait_dhash = Some(hash_at(3));
        presets[1].cost = 18.0;
        presets[1].portrait_dhash = Some(hash_at(2));
        presets[2].cost = 18.0;
        presets[2].portrait_dhash = Some(hash_at(0));
        presets[3].cost = 15.0;
        presets[3].portrait_dhash = Some(hash_at(1));

        est.set_squad_presets(presets);
        let _ = est
            .update_from_frame(&frame, w, h, stride, &layout, &dock, 0.25, Some(25.0), &[], None)
            .unwrap();

        let map = est.logical_to_physical_dock();
        assert_eq!(map[0], Some(3), "bipartite match must locate inverted cost slot 0 at p=3");
        assert_eq!(map[1], Some(2), "bipartite match must disambiguate equal-cost slot 1 -> p=2");
        assert_eq!(map[2], Some(0), "bipartite match must disambiguate equal-cost slot 2 -> p=0");
        assert_eq!(map[3], Some(1), "bipartite match must locate pot-6 slot 3 at p=1");
        for inactive in 4..V7_SQUAD_SLOTS {
            assert_eq!(map[inactive], None);
        }
    }

    #[test]
    fn speed_probe_hysteresis_game_clock_scaling_and_bullet_time_protection() {
        let mut est = BattleStateEstimator::new();
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();
        let w = 1280u32;
        let h = 720u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();

        // 1) 空白帧无 HUD，默认倍速 1×
        let mut frame = vec![36u8; stride * (h as usize)];
        let _ = est
            .update_from_frame(&frame, w, h, stride, &layout, &dock, 0.25, None, &[], None)
            .unwrap();
        assert!(!est.battle_hud_present());
        assert_eq!(est.detected_speed_x(), 1);
        let dp_after_1x = est.stats().dp_est; // 10.0 + 0.25 * 1.0 = 10.25
        assert!((dp_after_1x - 10.25).abs() < 1e-4);

        // 2) 绘制 2× HUD：前 2 帧受 3 帧防抖保护仍为 1×，第 3 帧切至 2× 且 DP 按 2× 游戏时钟推进
        paint_battle_hud(&mut frame, w, h, stride, &layout, 2);
        let _ = est
            .update_from_frame(&frame, w, h, stride, &layout, &dock, 0.25, None, &[], None)
            .unwrap();
        assert!(est.battle_hud_present());
        assert_eq!(est.detected_speed_x(), 1);
        let _ = est
            .update_from_frame(&frame, w, h, stride, &layout, &dock, 0.25, None, &[], None)
            .unwrap();
        assert_eq!(est.detected_speed_x(), 1);
        let dp_before_2x = est.stats().dp_est;
        let _ = est
            .update_from_frame(&frame, w, h, stride, &layout, &dock, 0.50, None, &[], None)
            .unwrap();
        assert_eq!(est.detected_speed_x(), 2, "3 consecutive 2X frames must switch detected_speed_x=2");
        assert!(
            ((est.stats().dp_est - dp_before_2x) - 1.0).abs() < 1e-4,
            "0.5s wall time at 2x must add 1.0 game DP, got delta={}",
            est.stats().dp_est - dp_before_2x
        );

        // 3) 子弹时间 gesture_busy=true：跳过倍速采样（即使切回 1X 图标连续 4 帧也不变），
        //    DP 按 0.1× 缓行，且绿色可部署高亮涂满道路绝不通过 bg_diff 误检敌军！
        let proj = est.tile_projection().unwrap();
        let mut bullet_frame = frame.clone();
        paint_battle_hud(&mut bullet_frame, w, h, stride, &layout, 1);
        paint_rect(
            &mut bullet_frame,
            w,
            h,
            stride,
            proj.tile_box(3, 5).unwrap(),
            [40, 235, 90, 255], // 模拟高饱和绿色可部署地块高亮
        );
        est.set_gesture_busy(true);
        let dp_before_bt = est.stats().dp_est;
        for _ in 0..4 {
            let _ = est
                .update_from_frame(&bullet_frame, w, h, stride, &layout, &dock, 0.50, None, &[], None)
                .unwrap();
        }
        assert_eq!(
            est.detected_speed_x(),
            2,
            "gesture_busy must skip 1x/2x probing"
        );
        assert_eq!(
            est.stats().active_enemies,
            0,
            "gesture_busy bullet-time green overlay must NEVER hallucinate enemies via bg_diff"
        );
        // 4 × 0.5s × 0.2 = 0.4 game seconds -> +0.4 DP
        assert!(
            ((est.stats().dp_est - dp_before_bt) - 0.4).abs() < 1e-3,
            "bullet-time must advance game clock at 0.2x, got delta={}",
            est.stats().dp_est - dp_before_bt
        );
    }

    #[test]
    fn set_ocr_dp_at_rejects_stale_timestamps_and_filters_single_frame_jumps() {
        let mut est = BattleStateEstimator::new();
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();
        est.set_wall_time_ms(5_000);
        assert!(est.set_ocr_dp_at(20.0, 4_900));
        assert!((est.stats().dp_est - 20.0).abs() < 1e-4);

        // 部署扣费发生于 t=5000ms（vanguard cost=10 -> dp_est=10）
        est.on_deploy_confirmed(0);
        assert!((est.stats().dp_est - 10.0).abs() < 1e-4);

        // 部署前采图的异步旧 OCR（captured_at_ms=4950 < 5000）必须被静默丢弃！
        assert!(!est.set_ocr_dp_at(20.0, 4_950));
        assert!((est.stats().dp_est - 10.0).abs() < 1e-4);

        // 单帧 >15 跳变误读（例如 10 -> 45）：第 1 帧暂存拒绝，防污染 dp_est
        assert!(!est.set_ocr_dp_at(45.0, 5_200));
        assert!((est.stats().dp_est - 10.0).abs() < 1e-4);

        // 连续第 2 帧一致读数（46.0 与 45.0 差 1.0 <= 3.0）：确认跳变并回填
        assert!(est.set_ocr_dp_at(46.0, 5_450));
        assert!((est.stats().dp_est - 46.0).abs() < 1e-4);

        // 非法值直接拒绝
        assert!(!est.set_ocr_dp_at(f32::NAN, 6_000));
        assert!(!est.set_ocr_dp_at(120.0, 6_000));
        assert!(!est.set_ocr_dp_at(-1.0, 6_000));
    }

    #[test]
    fn unverified_skill_golden_crown_overrides_after_three_consecutive_frames() {
        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V11);
        let mut presets = SquadSlotPreset::standard_8op_defaults();
        // slot 0: 未校验且误判为非手动（is_manual=false, skill_verified=false）
        presets[0].is_manual = false;
        presets[0].skill_verified = false;
        // slot 1: 已校验非手动（is_manual=false, skill_verified=true）-> 即使出现金色像素也不应误开
        presets[1].is_manual = false;
        presets[1].skill_verified = true;
        est.set_squad_presets(presets);
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();

        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let mut frame = vec![36u8; stride * (h as usize)];

        let mut tracked = [None; V7_SQUAD_SLOTS];
        tracked[0] = Some(TrackedDeploy {
            row: 3,
            col: 5,
            dir: CombatDirection::Right,
            deploy_seq: 1,
        });
        tracked[1] = Some(TrackedDeploy {
            row: 4,
            col: 6,
            dir: CombatDirection::Left,
            deploy_seq: 2,
        });

        // 预热建立投影表
        let _ = est.update_from_frame_versioned(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(20.0), &tracked, None,
            &[false; V7_SQUAD_SLOTS], false,
        );
        let proj = est.tile_projection().unwrap();
        // 在两个干员头顶涂上亮金色技能就绪皇冠
        paint_rect(&mut frame, w, h, stride, proj.tile_box(3, 5).unwrap(), [250, 225, 20, 255]);
        paint_rect(&mut frame, w, h, stride, proj.tile_box(4, 6).unwrap(), [250, 225, 20, 255]);

        for frame_idx in 1..=3u8 {
            let CombatObsView::V11(b) = est.update_from_frame_versioned(
                &frame, w, h, stride, &layout, &dock, 0.25, Some(20.0), &tracked, None,
                &[false; V7_SQUAD_SLOTS], true,
            ) else {
                panic!("expected V11");
            };
            let s0_mask = b.mask_slot[1 * V7_SQUAD_SLOTS + 0];
            let s1_mask = b.mask_slot[1 * V7_SQUAD_SLOTS + 1];
            if frame_idx < 3 {
                assert_eq!(s0_mask, 0.0, "frame {frame_idx} < 3 must not override yet");
            } else {
                assert_eq!(s0_mask, 1.0, "frame 3 consecutive golden crown must override unverified skill");
            }
            assert_eq!(s1_mask, 0.0, "verified non-manual skill must never be overridden");
        }
    }

    #[test]
    fn t0_dock_ocr_costs_and_full_rank_prevent_unselected_high_cost_mismatch() {
        let mut est = BattleStateEstimator::new();
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();
        let w = 1200u32;
        let h = 540u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();

        // 模拟 12 人手牌中最高费 p=0 (27费炎熔) 未入选 8 槽；入选 8 槽从 p=1 (18费阿米娅) 开始
        let mut presets = SquadSlotPreset::standard_8op_defaults();
        let selected_costs = [20.0, 17.0, 17.0, 16.0, 15.0, 14.0, 10.0, 9.0];
        let full_ranks = [1u8, 2, 3, 4, 5, 7, 8, 10];
        for (k, p) in presets.iter_mut().enumerate() {
            p.cost = selected_costs[k];
            p.expected_dock_rank = Some(full_ranks[k]);
            p.portrait_dhash = Some(0x1111_2222_3333_4444u64 ^ ((k as u64) << 12));
        }
        est.set_squad_presets(presets);

        // 构造 12 张可见底栏卡（含未入选 p=0 炎熔27、p=6、p=9、p=11）
        let mut frame = vec![60u8; (h as usize) * stride];
        for p in 0..12u8 {
            let rect = dock_slot_box_phys(&layout, &dock, p).unwrap();
            paint_rect(&mut frame, w, h, stride, rect, [120 + p * 8, 90 + p * 5, 140, 255]);
        }

        // 先跑 1 帧初始化，再注入 t=0 实测底栏 12 卡 DP 数字（p=0 为 27，p=1 为 18）
        let tracked = [None; V7_SQUAD_SLOTS];
        let _ = est.update_from_frame_versioned(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(10.0), &tracked, None,
            &[false; V7_SQUAD_SLOTS], false,
        );
        est.set_dock_costs([
            Some(27), Some(18), Some(17), Some(17), Some(16), Some(15),
            Some(15), Some(14), Some(10), Some(9), Some(9), Some(7),
        ]);
        let _ = est.update_from_frame_versioned(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(10.0), &tracked, None,
            &[false; V7_SQUAD_SLOTS], false,
        );

        let map = est.logical_to_physical_dock();
        assert_eq!(map[0], Some(1), "阿米娅(20->18) 必须精确绑定到 p=1 而绝不误绑到 p=0(27费炎熔)");
        assert_eq!(map[6], Some(8), "苇草(10) 必须精确绑定到 p=8");
        assert!((est.squad_presets[0].cost - 18.0).abs() < 1e-3, "阿米娅预设费用应被实测底栏自动校准为 18");
    }

    #[test]
    fn camera_settling_runs_normal_clock_suppresses_spatial_and_resets_prev_rgb() {
        let mut est = BattleStateEstimator::new();
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();
        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let base_frame = vec![50u8; stride * (h as usize)];

        // 预热 2 帧建立空地基线与 prev_tile_rgb
        for _ in 0..2 {
            let _ = est
                .update_from_frame(&base_frame, w, h, stride, &layout, &dock, 0.25, None, &[], None)
                .unwrap();
        }
        let proj = est.tile_projection().unwrap();

        // 1) 相机回正期 (in_bullet_time=false, camera_settling=true)：
        //    时钟必须按正常 1x（+0.5 DP）推进，同时彻底抑制亮色偏移帧的 bg_diff/敌军误检，并清除 has_prev_frame
        let mut tilted_frame = base_frame.clone();
        paint_rect(
            &mut tilted_frame,
            w,
            h,
            stride,
            proj.tile_box(3, 5).unwrap(),
            [220, 220, 220, 255],
        );
        est.set_motion_guards(false, true);
        let dp_before = est.stats().dp_est;
        let _ = est
            .update_from_frame(&tilted_frame, w, h, stride, &layout, &dock, 0.50, None, &[], None)
            .unwrap();
        assert!(
            ((est.stats().dp_est - dp_before) - 0.50).abs() < 1e-4,
            "camera_settling must advance clock at normal 1x, got {}",
            est.stats().dp_est - dp_before
        );
        assert_eq!(
            est.stats().active_enemies,
            0,
            "camera_settling must suppress spatial bg_diff enemy hallucinations"
        );
        assert!(!est.has_prev_frame, "camera_settling must invalidate prev_tile_rgb");

        // 2) 回正结束后首帧：即使存在中等亮度变化（bg_diff ∈ [0.30, 0.44]），因 has_prev_frame 已清零 -> motion_diff==0，
        //    绝不因拖拽前过期 prev_tile_rgb 触发假运动爆发！
        est.set_motion_guards(false, false);
        let mut slight_shift = base_frame.clone();
        // L1 RGB 差约 3 * 30 / 255 = 0.353（>= 0.30 且 < 0.45，仅在 motion_diff >= 0.08 时才会触发误报）
        paint_rect(
            &mut slight_shift,
            w,
            h,
            stride,
            proj.tile_box(3, 5).unwrap(),
            [80, 80, 80, 255],
        );
        let _ = est
            .update_from_frame(&slight_shift, w, h, stride, &layout, &dock, 0.25, None, &[], None)
            .unwrap();
        assert_eq!(
            est.stats().active_enemies,
            0,
            "first frame after settling must have motion_diff=0 and never burst false enemies"
        );
        assert!(est.has_prev_frame);
    }

    #[test]
    fn deploy_cost_escalation_and_no_double_deduction_on_post_lift_ocr() {
        let mut est = BattleStateEstimator::new();
        let mut presets = SquadSlotPreset::standard_8op_defaults();
        presets[0].cost = 9.0;  // 9 -> 13 -> 18
        presets[1].cost = 10.0; // 10 -> 15 -> 20
        presets[2].cost = 11.0; // 11 -> 16 -> 22
        presets[3].cost = 15.0; // 15 -> 22 -> 30
        est.set_squad_presets(presets);
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();

        // 验证 1.0x / 1.5x(floor) / 2.0x 标准明日方舟再部署加费曲线
        assert_eq!(est.effective_deploy_cost(0), 9.0);
        assert_eq!(est.effective_deploy_cost(1), 10.0);
        assert_eq!(est.effective_deploy_cost(2), 11.0);
        assert_eq!(est.effective_deploy_cost(3), 15.0);

        est.set_wall_time_ms(10_000);
        // >15 单帧跳变需连续 2 帧一致读数确认（从默认 10.0 校准至 40.0）
        assert!(!est.set_ocr_dp_at(40.0, 9_400));
        assert!(est.set_ocr_dp_at(40.0, 9_500));

        // 第 1 次部署 slot 0（lift=10000，最近 OCR=9500 < 10000）-> 正常扣 9 费 -> 31.0，计数升至 1（下次 13 费）
        est.on_deploy_confirmed_at(0, 10_000);
        assert!((est.stats().dp_est - 31.0).abs() < 1e-4);
        assert_eq!(est.effective_deploy_cost(0), 13.0);

        // 撤退 slot 0 -> 返还 floor(9 * 0.5) = 4 -> 35.0
        est.on_retreat_confirmed(0);
        assert!((est.stats().dp_est - 35.0).abs() < 1e-4);

        // 第 2 次部署 slot 0（lift=12000），但 post-lift OCR 于 t=12100 已读到扣过 13 费的 22.0 DP！
        assert!(est.set_ocr_dp_at(22.0, 12_100));
        est.on_deploy_confirmed_at(0, 12_000);
        assert!(
            (est.stats().dp_est - 22.0).abs() < 1e-4,
            "post-lift OCR must prevent double deduction, got {}",
            est.stats().dp_est
        );
        // 部署次数仍须递增至 2（第 3 次部署变为 2.0x = 18 费）
        assert_eq!(est.effective_deploy_cost(0), 18.0);

        // 第 3 次部署（lift=15000 > last_ocr=12100）-> 扣 18 费 -> 4.0，且之后封顶 2.0x = 18
        est.on_deploy_confirmed_at(0, 15_000);
        assert!((est.stats().dp_est - 4.0).abs() < 1e-4);
        assert_eq!(est.effective_deploy_cost(0), 18.0);

        // 同步验证 10->15->20, 11->16->22, 15->22->30
        for (slot, c1, c2) in [(1usize, 15.0, 20.0), (2, 16.0, 22.0), (3, 22.0, 30.0)] {
            est.on_deploy_confirmed_at(slot as u8, 20_000);
            assert_eq!(est.effective_deploy_cost(slot), c1);
            est.on_deploy_confirmed_at(slot as u8, 21_000);
            assert_eq!(est.effective_deploy_cost(slot), c2);
        }

        // 重置关卡后全部恢复 1.0x 基础费用
        est.reset_for_trial(true);
        assert_eq!(est.effective_deploy_cost(0), 9.0);
        assert_eq!(est.effective_deploy_cost(3), 15.0);
    }

    #[test]
    fn ocr_hud_populates_glob_ratios_and_debounces_ev_leak_monotonically() {
        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V11);
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();
        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let frame = vec![44u8; stride * (h as usize)];

        // 注入击杀 12/40，单帧生命噪声 3 -> 2（绝不立即触发 EV_LEAK）
        est.set_ocr_hud_at(Some(12), Some(40), Some(2), 1_000);
        assert_eq!(est.confirmed_life, 3);
        assert!(est.visual_events.is_empty());

        // 恢复为 3 -> 清除暂存掉血
        est.set_ocr_hud_at(Some(12), Some(40), Some(3), 1_500);
        assert_eq!(est.confirmed_life, 3);
        assert!(est.visual_events.is_empty());

        // 非单调抖动 3 -> 1 -> 2：第 2 帧回升大于前值，重新从 streak=1 计数，仍不触发
        est.set_ocr_hud_at(Some(15), Some(40), Some(1), 2_000);
        est.set_ocr_hud_at(Some(15), Some(40), Some(2), 2_500);
        assert_eq!(est.confirmed_life, 3);
        assert!(est.visual_events.is_empty());

        // 连续第 2 帧一致读数 2 -> 确认漏怪！confirmed_life=2 并推入 EV_LEAK 归因至蓝门 (3, 0)
        est.set_ocr_hud_at(Some(20), Some(40), Some(2), 3_000);
        assert_eq!(est.confirmed_life, 2);
        assert_eq!(est.visual_events.len(), 1);
        assert_eq!(est.visual_events[0].ev_type, EV_LEAK);
        assert_eq!((est.visual_events[0].r, est.visual_events[0].c), (3, 0));

        let CombatObsView::V11(b) = est.update_from_frame_versioned(
            &frame,
            w,
            h,
            stride,
            &layout,
            &dock,
            0.25,
            None,
            &[],
            None,
            &[false; V7_SQUAD_SLOTS],
            true,
        ) else {
            panic!("expected V11");
        };
        assert!((b.glob[2] - (2.0 / 3.0)).abs() < 1e-4, "glob[2] life_ratio");
        assert!((b.glob[3] - 0.5).abs() < 1e-4, "glob[3] kills_ratio=20/40");
        assert!((b.glob[4] - (1.0 / 3.0)).abs() < 1e-4, "glob[4] leaks_ratio=1/3");
        assert!((b.glob[8] - 0.5).abs() < 1e-4, "glob[8] rem_wave=1-kills_ratio");
    }

    #[test]
    fn native_540p_horizontal_hp_scan_eliminates_jitter_and_undamaged_enemy_defaults_to_full_hp() {
        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V11);
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();
        let w = 1200u32;
        let h = 540u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let base = vec![44u8; stride * (h as usize)];

        let mut tracked = [None; V7_SQUAD_SLOTS];
        tracked[0] = Some(TrackedDeploy {
            row: 3,
            col: 5,
            dir: CombatDirection::Right,
            deploy_seq: 1,
        });

        // 预热 2 帧空场建立空地基线与 540p 精确投影表（先不挂 tracked，避免默认满血 1.0 误算成首次 50% 血条的掉血）
        for _ in 0..2 {
            let _ = est.update_from_frame_versioned(
                &base, w, h, stride, &layout, &dock, 0.25, Some(20.0), &[], None,
                &[false; V7_SQUAD_SLOTS], false,
            );
        }
        let proj = est.tile_projection().unwrap();
        let ally_rect = proj.tile_box(3, 5).unwrap();
        let foe_bar_rect = proj.tile_box(3, 7).unwrap();
        let foe_unhurt_rect = proj.tile_box(3, 8).unwrap();

        let paint_thin_bar = |buf: &mut [u8], tile: NormRect, y_px_offset: isize, fill_frac: f32, rgba_px: [u8; 4]| {
            let tx0 = (tile.x0 * w as f32).floor() as usize;
            let tx1 = (tile.x1 * w as f32).ceil() as usize;
            let ty0 = (tile.y0 * h as f32).floor() as usize;
            let ty1 = (tile.y1 * h as f32).ceil() as usize;
            let sx = tx1 - tx0;
            let sy = ty1 - ty0;
            let bx0 = tx0 + (sx * 15) / 100;
            let bx1 = tx0 + (sx * 85) / 100;
            let fill_x1 = bx0 + (((bx1 - bx0) as f32) * fill_frac).round() as usize;
            let by0 = ((ty0 + (sy * 75) / 100) as isize + y_px_offset).clamp(0, (h - 3) as isize) as usize;
            for py in by0..(by0 + 3).min(h as usize) {
                let row = py * stride;
                for px in bx0..fill_x1.min(w as usize) {
                    buf[row + px * 4..row + px * 4 + 4].copy_from_slice(&rgba_px);
                }
            }
        };

        // 连续 3 帧让 3px 细青蓝血条（50% 宽度）垂直抖动 0px -> +1px -> -1px：
        // y_step=1 峰值行 20 列扫描必须保持恒定 ~0.50 且零远程受击误报！
        let mut hps = Vec::new();
        for dy in [0isize, 1, -1] {
            let mut f = base.clone();
            paint_thin_bar(&mut f, ally_rect, dy, 0.50, [30, 210, 240, 255]);
            // 在 (3,7) 绘制 40% 宽度 3px 红血条
            paint_thin_bar(&mut f, foe_bar_rect, dy, 0.40, [240, 30, 30, 255]);
            // 在 (3,8) 绘制无红血条的新出现满血敌军（纯高对比灰白前景，bg_diff >= 0.45 且 red_hits == 0）
            paint_rect(&mut f, w, h, stride, foe_unhurt_rect, [190, 190, 190, 255]);

            let CombatObsView::V11(b) = est.update_from_frame_versioned(
                &f, w, h, stride, &layout, &dock, 0.25, Some(20.0), &tracked, None,
                &[false; V7_SQUAD_SLOTS], true,
            ) else {
                panic!("expected V11");
            };
            let ally_idx = 3 * V7_GRID_W_PAD + 5;
            let foe_bar_idx = 3 * V7_GRID_W_PAD + 7;
            let foe_unhurt_idx = 3 * V7_GRID_W_PAD + 8;
            hps.push(b.grid[12 * V7_TILES_PAD + ally_idx]);
            assert_eq!(
                b.grid[36 * V7_TILES_PAD + ally_idx],
                0.0,
                "±1px vertical bar shift must NEVER spam ranged_threat_tile"
            );
            let red_hp = b.grid[17 * V7_TILES_PAD + foe_bar_idx];
            assert!(
                (red_hp - 0.40).abs() <= 0.08,
                "40% red bar must measure ~0.40, got {red_hp}"
            );
            let unhurt_hp = b.grid[17 * V7_TILES_PAD + foe_unhurt_idx];
            assert!(
                (unhurt_hp - 1.0).abs() < 1e-4,
                "undamaged enemy with red_hits<2 must default to hp_r=1.0, got {unhurt_hp}"
            );
        }
        for hp in &hps {
            assert!((*hp - 0.50).abs() <= 0.06, "50% cyan bar must measure ~0.50, got {hp}");
        }
        assert!(
            (hps[0] - hps[1]).abs() < 1e-4 && (hps[1] - hps[2]).abs() < 1e-4,
            "±1px shift must produce zero HP jitter: {hps:?}"
        );
    }

    #[test]
    fn is_blocked_checks_4_neighbors_walkable_melee_and_ignores_highground_and_zero_block() {
        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V11);
        let mut presets = SquadSlotPreset::standard_8op_defaults();
        // slot 0: 地面近战 block_cnt=2；slot 1: 地面近战 block_cnt=0；slot 2: 高台远程 block_cnt=1
        presets[0].is_melee = true;
        presets[0].block_cnt = 2.0;
        presets[1].is_melee = true;
        presets[1].is_ranged = false;
        presets[1].block_cnt = 0.0;
        presets[2].is_melee = false;
        presets[2].is_ranged = true;
        presets[2].block_cnt = 1.0;
        est.set_squad_presets(presets);
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();

        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let mut frame = vec![44u8; stride * (h as usize)];

        let _ = est.update_from_frame_versioned(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(20.0), &[], None,
            &[false; V7_SQUAD_SLOTS], false,
        );
        let proj = est.tile_projection().unwrap();
        // 敌人在地面路 (3, 6)
        paint_rect(&mut frame, w, h, stride, proj.tile_box(3, 6).unwrap(), [240, 30, 30, 255]);
        let foe_idx = 3 * V7_GRID_W_PAD + 6;

        // 1) 邻格 (4, 6) 为高台远程干员（height=1）+ 邻格 (3, 5) 为 0 阻挡干员 -> 必须 is_blocked = 0.0！
        let mut tracked_unblocked = [None; V7_SQUAD_SLOTS];
        tracked_unblocked[2] = Some(TrackedDeploy {
            row: 4,
            col: 6,
            dir: CombatDirection::Down,
            deploy_seq: 1,
        });
        tracked_unblocked[1] = Some(TrackedDeploy {
            row: 3,
            col: 5,
            dir: CombatDirection::Right,
            deploy_seq: 2,
        });
        let CombatObsView::V11(b0) = est.update_from_frame_versioned(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(20.0), &tracked_unblocked, None,
            &[false; V7_SQUAD_SLOTS], true,
        ) else {
            panic!("expected V11");
        };
        assert_eq!(
            b0.grid[19 * V7_TILES_PAD + foe_idx],
            0.0,
            "highground ranged ally and 0-block melee op must NEVER mark enemy as blocked"
        );

        // 2) 邻格 (3, 5) 换成地面近战 block_cnt=2 干员 -> 必须 is_blocked = 1.0！
        let mut tracked_blocked_h = [None; V7_SQUAD_SLOTS];
        tracked_blocked_h[0] = Some(TrackedDeploy {
            row: 3,
            col: 5,
            dir: CombatDirection::Right,
            deploy_seq: 1,
        });
        let CombatObsView::V11(b1) = est.update_from_frame_versioned(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(20.0), &tracked_blocked_h, None,
            &[false; V7_SQUAD_SLOTS], true,
        ) else {
            panic!("expected V11");
        };
        assert_eq!(
            b1.grid[19 * V7_TILES_PAD + foe_idx],
            1.0,
            "adjacent walkable melee blocker (left) must mark enemy as blocked"
        );

        // 3) 垂直 4-邻接测试：敌人移到 (3, 3)，地面近战放于下方可行走格 (2, 3)（或上方 (4, 3)）-> 同样必须 is_blocked = 1.0！
        // 在 synthetic_1_7_json 中，检查哪一列上下相邻均为地面：r=2,3 需看 synthetic_1_7_json 地图布局；
        // 直接把 (2, 6) 设为 walkable？改为同格 (3, 6) 与右邻 (3, 7) 以及动态构造含南北通道的关卡测试垂直 4-邻接！
        let vertical_stage = r#"{
            "schema_version": 1,
            "stage_code": "V-TEST",
            "rows": 5,
            "cols": 5,
            "row_origin": "bottom_up",
            "view": [0.0, -5.6, -8.9],
            "view_side": [0.8, -6.1, -9.8],
            "initial_dp": 20.0,
            "dp_rate_per_sec": 1.0,
            "deploy_limit": 8,
            "life_points": 3,
            "tiles": [
                {"row": 1, "col": 2, "height": 0, "buildable": "none", "tile_key": "tile_end"},
                {"row": 2, "col": 2, "height": 0, "buildable": "melee", "tile_key": "tile_road"},
                {"row": 3, "col": 2, "height": 0, "buildable": "melee", "tile_key": "tile_road"},
                {"row": 4, "col": 2, "height": 0, "buildable": "none", "tile_key": "tile_start"},
                {"row": 3, "col": 1, "height": 1, "buildable": "ranged", "tile_key": "tile_wall"}
            ]
        }"#;
        est.load_stage_preset(vertical_stage).unwrap();
        let mut vframe = vec![44u8; stride * (h as usize)];
        let _ = est.update_from_frame_versioned(
            &vframe, w, h, stride, &layout, &dock, 0.25, Some(20.0), &[], None,
            &[false; V7_SQUAD_SLOTS], false,
        );
        let vproj = est.tile_projection().unwrap();
        paint_rect(&mut vframe, w, h, stride, vproj.tile_box(3, 2).unwrap(), [240, 30, 30, 255]);
        let vfoe_idx = 3 * V7_GRID_W_PAD + 2;

        // 南向邻格 (2, 2) 放置地面近战 block_cnt=2 干员 -> 4-邻接垂直阻挡生效！
        let mut tracked_v = [None; V7_SQUAD_SLOTS];
        tracked_v[0] = Some(TrackedDeploy {
            row: 2,
            col: 2,
            dir: CombatDirection::Up,
            deploy_seq: 1,
        });
        let CombatObsView::V11(bv) = est.update_from_frame_versioned(
            &vframe, w, h, stride, &layout, &dock, 0.25, Some(20.0), &tracked_v, None,
            &[false; V7_SQUAD_SLOTS], true,
        ) else {
            panic!("expected V11");
        };
        assert_eq!(
            bv.grid[19 * V7_TILES_PAD + vfoe_idx],
            1.0,
            "4-connected vertical walkable melee neighbor must mark enemy as blocked"
        );
    }

    #[test]
    fn v12_cv2_fusion_handles_6_channels_roadblock_debounce_death_guard_and_top16_dedup() {
        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V12);
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();

        // 构造 12 人完整编队（槽位 11 含 V12 真伤/眩晕/多目标原语）
        let mut squad12 = SquadSlotPreset::standard_8op_defaults();
        for extra in 0..4 {
            let mut op = squad12[extra].clone();
            op.role = format!("extra_{extra}");
            op.is_true_damage = extra == 3;
            op.has_stun = extra == 3;
            op.target_count = if extra == 3 { 3 } else { 1 };
            squad12.push(op);
        }
        est.set_squad_presets(squad12);
        assert_eq!(est.active_slot_count(), 12);

        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let frame = vec![60u8; stride * (h as usize)];
        let cd = [false; MAX_SQUAD_SLOTS];

        // 槽位 0 部署在 (3, 4)，槽位 11 部署在 (2, 6)（验证 12 槽位全部可追踪）
        let mut tracked = [None; MAX_SQUAD_SLOTS];
        tracked[0] = Some(TrackedDeploy {
            row: 3,
            col: 4,
            dir: CombatDirection::Right,
            deploy_seq: 1,
        });
        tracked[11] = Some(TrackedDeploy {
            row: 2,
            col: 6,
            dir: CombatDirection::Up,
            deploy_seq: 2,
        });

        // 构造 CV2 6 通道帧：
        // - ch0 ground enemy @ (3, 7)
        // - ch1 air enemy @ (1, 7)
        // - ch2 elite/boss @ (5, 7)（即使 ch0=0 也必须提升 ground_enemy>=1.0，且 grid[22]/entities[10..11] 保持 0.0）
        // - ch3 ally @ (3, 4)=0.85, (2, 6)=0.40, (3, 2)=0.70（占格应清除 (3,2) mask_tile 并加成 deploy_confirm）
        // - ch4 skill_ready @ (3, 4)=0.60 (>=0.50 触发), (2, 6)=0.40 (无金皇冠不触发)
        // - ch5 roadblock @ (3, 6)=0.65（第 1 帧，尚未满足 2-of-3）
        let t_g = 3 * V7_GRID_W_PAD + 7;
        let t_a = 1 * V7_GRID_W_PAD + 7;
        let t_boss = 5 * V7_GRID_W_PAD + 7;
        let t_ally0 = 3 * V7_GRID_W_PAD + 4;
        let t_ally11 = 2 * V7_GRID_W_PAD + 6;
        let t_extra_ally = 3 * V7_GRID_W_PAD + 2;
        let t_rb = 3 * V7_GRID_W_PAD + 3;

        let mut cv = CombatVisionFrame {
            in_w: 384,
            in_h: 224,
            infer_ms: 4.1,
            ..CombatVisionFrame::default()
        };
        cv.ground_enemy[t_g] = 1.2;
        cv.air_enemy[t_a] = 0.9;
        cv.elite_boss[t_boss] = 0.72;
        cv.ally_present[t_ally0] = 0.85;
        cv.ally_present[t_ally11] = 0.40;
        cv.ally_present[t_extra_ally] = 0.70;
        cv.skill_ready[t_ally0] = 0.60;
        cv.skill_ready[t_ally11] = 0.40;
        cv.roadblock[t_rb] = 0.65;

        let dist_before_rb = est.static_dist_raw[3 * V7_GRID_W_PAD + 4];
        {
            let CombatObsView::V12(b) = est.update_from_frame_with_vision(
                &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &tracked, None, &cd, true,
                Some(&cv),
            ) else {
                panic!("expected CombatObsView::V12");
            };
            assert!(b.validate_for_stage(7, 11).is_ok());

            // 校验 glob[19]=1.0、glob[9]=2/12、glob[10]=1/12
            assert_eq!(b.glob[19], 1.0, "V12 glob[19] must be 1.0 (is_vision_coarse)");
            assert!((b.glob[9] - (2.0 / 12.0)).abs() < 1e-6);
            assert!((b.glob[10] - (1.0 / 12.0)).abs() < 1e-6);

            // 校验 slot 11 的 V12 原语与 dynamic deployed@61
            let s11 = 11 * V12_SQUAD_DIM;
            assert_eq!(b.squad[s11 + 45], 1.0); // is_true_damage
            assert_eq!(b.squad[s11 + 47], 1.0); // has_stun
            assert_eq!(b.squad[s11 + 61], 1.0); // deployed at index 61
            assert_eq!(b.squad_tiles[11], t_ally11 as i16);

            // 校验 ch0/ch1/ch2 融合与 on-manifold 零值约束
            assert!(b.grid[15 * V7_TILES_PAD + t_g] > 0.0);
            assert!((b.grid[17 * V7_TILES_PAD + t_g] - 0.75).abs() < 1e-6, "CV2 fallback enemy_hp=0.75");
            assert!(b.grid[16 * V7_TILES_PAD + t_a] > 0.0);
            assert!(b.grid[15 * V7_TILES_PAD + t_boss] > 0.0, "ch2 boss must boost ground_enemy>=1.0");
            assert_eq!(b.grid[22 * V7_TILES_PAD + t_boss], 0.0, "grid[22] must stay 0.0 on-manifold");
            for i in 0..V12_ENTITIES {
                assert_eq!(b.entities[i * V11_ENTITY_FEAT + 10], 0.0);
                assert_eq!(b.entities[i * V11_ENTITY_FEAT + 11], 0.0);
            }

            // 校验 ch3 占格清零 mask_tile 且 ch4 精准触发槽位 0 技能掩码（槽位 11 的 0.40 无金皇冠不触发）
            assert_eq!(b.grid[7 * V7_TILES_PAD + t_extra_ally], 1.0);
            for k in 0..V12_SQUAD_SLOTS {
                assert_eq!(b.mask_tile[k * V7_TILES_PAD + t_extra_ally], 0.0);
            }
            assert_eq!(b.mask_slot[1 * V12_SQUAD_SLOTS + 0], 1.0);
            assert_eq!(b.mask_slot[1 * V12_SQUAD_SLOTS + 11], 0.0);
        }

        // ch3 探针验证：probe_deploy_confirmed 对 ch3>=0.55 为 true；
        // is_tile_visually_empty 在 ch3=0.40 (>=0.25) 时必须受保护返回 false，ch3=0.0 时返回 true
        assert!(est.probe_deploy_confirmed(1, 3, 2));
        assert!(!est.is_tile_visually_empty(2, 6), "ch3=0.40 >= 0.25 must guard against death eviction");
        assert!(est.is_tile_visually_empty(3, 5), "ch3=0.0 && cyan_hits=0 is visually empty");
        assert_eq!(est.stats().cv2_boss_tiles, 1);
        assert_eq!(est.active_roadblock_count(), 0, "1 frame of ch5 must NOT activate roadblock yet");

        // ch5 2-of-3 路障防抖验证：第 2 帧 0.10（未触发），第 3 帧 0.55（近 3 帧命中 2 次 -> 激活并重算 BFS）
        cv.roadblock[t_rb] = 0.10;
        let _ = est.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &tracked, None, &cd, false,
            Some(&cv),
        );
        assert_eq!(est.active_roadblock_count(), 0);

        cv.roadblock[t_rb] = 0.55;
        let _ = est.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &tracked, None, &cd, false,
            Some(&cv),
        );
        assert_eq!(est.active_roadblock_count(), 1, "2-of-3 ch5>=0.50 must activate roadblock");
        assert_eq!(est.static_ch0_6[1 * V7_TILES_PAD + t_rb], 0.0, "roadblock tile must be non-buildable");
        assert!(!est.static_walkable_ground[t_rb], "roadblock tile must be non-walkable");
        assert!(
            est.static_dist_raw[3 * V7_GRID_W_PAD + 4] > dist_before_rb,
            "lazy BFS must reroute around debounced roadblock"
        );

        // 连续 2 帧 <0.30 + 1 帧 0.35 应保持路障；随后连续 3 帧 <0.30 才清除路障并还原 BFS
        for v in [0.20f32, 0.15, 0.35, 0.10, 0.20] {
            cv.roadblock[t_rb] = v;
            let _ = est.update_from_frame_with_vision(
                &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &tracked, None, &cd, false,
                Some(&cv),
            );
            assert_eq!(est.active_roadblock_count(), 1, "roadblock must remain active at v={v}");
        }
        cv.roadblock[t_rb] = 0.10; // 第 3 帧连续 <0.30 -> 清除！
        let _ = est.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &tracked, None, &cd, false,
            Some(&cv),
        );
        assert_eq!(est.active_roadblock_count(), 0, "3 consecutive <0.30 must clear roadblock");
        assert_eq!(est.static_dist_raw[3 * V7_GRID_W_PAD + 4], dist_before_rb);
        assert_eq!(est.static_ch0_6[1 * V7_TILES_PAD + t_rb], 1.0);

        // 格点去重 Top-16 验证：在 18 个不同道路格放置敌人（其中 (3,1) 有 3 地面+1 空中），
        // 第一轮去重必须覆盖 16 个互异格点而非被 (3,1) 重复占满槽位！
        let mut cv_crowd = CombatVisionFrame::default();
        let mut placed = 0usize;
        for r in 1..6usize {
            for c in 1..9usize {
                let p_idx = r * V7_GRID_W_PAD + c;
                if est.static_walkable_ground[p_idx] && placed < 18 {
                    cv_crowd.ground_enemy[p_idx] = if r == 3 && c == 1 { 3.0 } else { 1.0 };
                    if r == 3 && c == 1 {
                        cv_crowd.air_enemy[p_idx] = 1.0;
                    }
                    placed += 1;
                }
            }
        }
        assert!(placed >= 16);
        let CombatObsView::V12(b_crowd) = est.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &tracked, None, &cd, true,
            Some(&cv_crowd),
        ) else {
            panic!("expected V12");
        };
        let mut uniq = std::collections::HashSet::new();
        for i in 0..V12_ENTITIES {
            assert_eq!(b_crowd.entities[i * V11_ENTITY_FEAT + 17], 1.0);
            uniq.insert(b_crowd.entity_tiles[i]);
        }
        assert_eq!(
            uniq.len(),
            V12_ENTITIES,
            "tile-dedup pass 1 must fill all 16 entity slots with 16 distinct tiles"
        );

        // 安全守卫验证：ch5 对红门 (3,10)、蓝门 (3,0)、高台墙 (2,6) 与已部署友方格 (3,4) 绝不置位；
        // 且若友方新部署到已激活路障格 (3,3) 上，必须立即强制清除该格路障位与计数
        let t_end = 3 * V7_GRID_W_PAD + 0;
        let t_start = 3 * V7_GRID_W_PAD + 10;
        let mut cv_guard = CombatVisionFrame::default();
        cv_guard.roadblock[t_end] = 0.95;
        cv_guard.roadblock[t_start] = 0.95;
        cv_guard.roadblock[t_ally0] = 0.95; // slot 0 已部署在 (3, 4)
        cv_guard.roadblock[t_ally11] = 0.95; // 高台墙 + slot 11 已部署在 (2, 6)
        cv_guard.roadblock[t_rb] = 0.95; // 合法道路空地 (3, 3)
        for _ in 0..3 {
            let _ = est.update_from_frame_with_vision(
                &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &tracked, None, &cd, false,
                Some(&cv_guard),
            );
        }
        let mask = est.roadblock_mask();
        assert!(!is_tile_in_bitmask(&mask, t_end), "tile_end must ignore ch5 roadblock");
        assert!(!is_tile_in_bitmask(&mask, t_start), "tile_start must ignore ch5 roadblock");
        assert!(!is_tile_in_bitmask(&mask, t_ally0), "deployed ally tile must ignore ch5 roadblock");
        assert!(!is_tile_in_bitmask(&mask, t_ally11), "wall/deployed tile must ignore ch5 roadblock");
        assert!(is_tile_in_bitmask(&mask, t_rb), "empty walkable road tile (3,3) should be blocked");

        // 友方新部署到 (3,3) 上后，必须立即强制清除 (3,3) 的路障位与计数
        tracked[1] = Some(TrackedDeploy {
            row: 3,
            col: 3,
            dir: CombatDirection::Right,
            deploy_seq: 3,
        });
        let _ = est.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &tracked, None, &cd, false,
            Some(&cv_guard),
        );
        assert!(
            !is_tile_in_bitmask(&est.roadblock_mask(), t_rb),
            "deploying an ally onto a roadblock tile must force-clear its roadblock bit"
        );
        assert_eq!(est.active_roadblock_count(), 0);
    }

    #[test]
    fn radial_miss_backoff_zeroes_v7_v11_v12_skill_and_retreat_masks() {
        let preset_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/combat/stages/1-7.json");
        let preset_json = std::fs::read_to_string(preset_path).unwrap();

        let w = 320u32;
        let h = 180u32;
        let stride = (w as usize) * 4;
        let frame = vec![100u8; stride * (h as usize)];
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let mut tracked = [None; MAX_SQUAD_SLOTS];
        tracked[0] = Some(TrackedDeploy {
            row: 3,
            col: 4,
            dir: CombatDirection::Right,
            deploy_seq: 1,
        });
        tracked[1] = Some(TrackedDeploy {
            row: 3,
            col: 5,
            dir: CombatDirection::Right,
            deploy_seq: 2,
        });
        let cd = [false; MAX_SQUAD_SLOTS];

        for ver in [
            CombatModelVersion::V7,
            CombatModelVersion::V11,
            CombatModelVersion::V12,
            CombatModelVersion::V13,
        ] {
            let mut est = BattleStateEstimator::new();
            est.set_model_version(ver);
            est.load_stage_preset(&preset_json).unwrap();
            let slots = ver.max_squad_slots();

            // 1) 对 slot 0 施加 t=2000 + 3000ms = 5000ms 的轮盘失误退避
            est.set_wall_time_ms(2000);
            est.set_radial_miss_backoff(0, 2000, 3000);
            est.set_wall_time_ms(4500);
            let mut cv = CombatVisionFrame::default();
            cv.skill_ready[3 * V7_GRID_W_PAD + 4] = 0.95;
            cv.skill_ready[3 * V7_GRID_W_PAD + 5] = 0.95;
            let obs = est.update_from_frame_with_vision(
                &frame,
                w,
                h,
                stride,
                &layout,
                &dock,
                0.25,
                Some(30.0),
                &tracked,
                None,
                &cd,
                true,
                Some(&cv),
            );
            let mask_slot = match obs {
                CombatObsView::V7(b) => &b.mask_slot[..],
                CombatObsView::V11(b) => &b.mask_slot[..],
                CombatObsView::V12(b) | CombatObsView::V13(b) => &b.mask_slot[..],
                CombatObsView::None => panic!("expected batch for {ver:?}"),
            };
            assert_eq!(mask_slot[1 * slots + 0], 0.0, "{ver:?}: slot 0 SkillOn must be masked during 3s backoff");
            assert_eq!(mask_slot[3 * slots + 0], 0.0, "{ver:?}: slot 0 Retreat must be masked during 3s backoff");
            assert_eq!(mask_slot[3 * slots + 1], 1.0, "{ver:?}: slot 1 Retreat must stay open");

            // 2) t=5000ms 退避期满后立即恢复
            est.set_wall_time_ms(5000);
            let obs2 = est.update_from_frame_with_vision(
                &frame,
                w,
                h,
                stride,
                &layout,
                &dock,
                0.25,
                Some(30.0),
                &tracked,
                None,
                &cd,
                true,
                Some(&cv),
            );
            let mask_slot2 = match obs2 {
                CombatObsView::V7(b) => &b.mask_slot[..],
                CombatObsView::V11(b) => &b.mask_slot[..],
                CombatObsView::V12(b) | CombatObsView::V13(b) => &b.mask_slot[..],
                CombatObsView::None => panic!("expected batch for {ver:?}"),
            };
            assert_eq!(mask_slot2[3 * slots + 0], 1.0, "{ver:?}: slot 0 Retreat must reopen after 3s backoff");
        }
    }

    #[test]
    #[ignore = "需通过 MOWER_RADIAL_RGBA 传入实机 RGBA 原始帧与 MOWER_RADIAL_WH=WxH"]
    fn probe_operator_radial_real_rgba_smoke() {
        let path = std::env::var("MOWER_RADIAL_RGBA").expect("MOWER_RADIAL_RGBA not set");
        let wh = std::env::var("MOWER_RADIAL_WH").unwrap_or_else(|_| "2400x1080".into());
        let mut parts = wh.split('x');
        let w: u32 = parts.next().unwrap().parse().unwrap();
        let h: u32 = parts.next().unwrap().parse().unwrap();
        let expect_hit = std::env::var("MOWER_RADIAL_EXPECT_HIT").unwrap_or_else(|_| "1".into()) == "1";
        let rgba = std::fs::read(&path).unwrap();
        let layout = ScreenLayout::new(w, h).unwrap();
        let sk = probe_operator_radial(&rgba, w, h, (w as usize) * 4, &layout, false);
        let rt = probe_operator_radial(&rgba, w, h, (w as usize) * 4, &layout, true);
        println!("real_rgba={path} sk={sk:?} rt={rt:?}");
        if expect_hit {
            assert!(sk.has_left_op_card && sk.target_xy.is_some());
            assert!(rt.has_left_op_card && rt.target_xy.is_some());
            let (sx, sy) = sk.target_xy.unwrap();
            let (rx, ry) = rt.target_xy.unwrap();
            assert!((sx * w as f32 - 1578.0).abs() < 40.0 && (sy * h as f32 - 718.0).abs() < 40.0);
            assert!((rx * w as f32 - 1134.0).abs() < 40.0 && (ry * h as f32 - 320.0).abs() < 40.0);
        } else {
            assert!(!sk.has_left_op_card && sk.target_xy.is_none());
            assert!(!rt.has_left_op_card && rt.target_xy.is_none());
        }
    }

    #[test]
    fn v13_48ch_layout_elite_boss_contract_dir_bias_t0_and_try1_spatial_snapshot() {
        // 构造含显式稀疏 route_intel 的 1-7 预设：在道路 (3, 4) 写入高甲(127 -> 1.0)与高抗(64 -> 0.504)
        let mut json_val: serde_json::Value =
            serde_json::from_str(&synthetic_1_7_json()).unwrap();
        let p_road = 3 * V7_GRID_W_PAD + 4;
        json_val["ri"] = serde_json::json!([
            [p_road, 160, 127, 64, 0, 32, 16],
        ]);
        let stage_json = json_val.to_string();

        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let mut frame = vec![70u8; stride * (h as usize)];
        // 点亮卡槽 0（先锋，melee，基础射程 [0,0] 与 [1,0]）使 mask_slot[0, 0] 开放
        if let Some(rect) = dock_slot_box_phys(&layout, &dock, 0) {
            paint_rect(&mut frame, w, h, stride, rect, [255, 255, 255, 255]);
        }

        let mut est_v13 = BattleStateEstimator::new();
        est_v13.set_model_version(CombatModelVersion::V13);
        est_v13.load_stage_preset(&stage_json).unwrap();

        let mut est_v12 = BattleStateEstimator::new();
        est_v12.set_model_version(CombatModelVersion::V12);
        est_v12.load_stage_preset(&stage_json).unwrap();

        let none_dep = [None; MAX_SQUAD_SLOTS];
        let no_cd = [false; MAX_SQUAD_SLOTS];
        let empty_cv = CombatVisionFrame::default();

        // 1) t=0 无活敌：校验 V13 48-ch 布局 + ch38..43 路线情报 + ch44..47 Try-1 全 0 + Bug 4 dir_bias[3..4]
        let CombatObsView::V13(b13_t0) = est_v13.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &none_dep, None, &no_cd, true,
            Some(&empty_cv),
        ) else {
            panic!("expected CombatObsView::V13");
        };
        assert_eq!(b13_t0.grid.len(), V13_GRID_CHANNELS * V7_TILES_PAD);
        assert!((b13_t0.grid[38 * V7_TILES_PAD + p_road] - 160.0 / 127.0).abs() < 1e-5);
        assert!((b13_t0.grid[39 * V7_TILES_PAD + p_road] - 1.0).abs() < 1e-5);
        assert!((b13_t0.grid[40 * V7_TILES_PAD + p_road] - 64.0 / 127.0).abs() < 1e-5);
        for ch in 44..48 {
            assert!(
                b13_t0.grid[ch * V7_TILES_PAD..(ch + 1) * V7_TILES_PAD]
                    .iter()
                    .all(|&v| v == 0.0),
                "Try-1 grid[{ch}] must be all 0.0"
            );
        }
        // 槽位 0 放在 (3, 3) 朝向 RIGHT(1) 时射程覆盖 (3, 3) 与 (3, 4)，应从 grid[39]/grid[40] 读到 1.0 / (64/127)
        let t_33 = 3 * V7_GRID_W_PAD + 3;
        let db_33_right = (0 * V7_TILES_PAD + t_33) * V7_DIRS * V11_DIR_BIAS_FEAT
            + 1 * V11_DIR_BIAS_FEAT;
        assert_eq!(b13_t0.dir_bias_u8[db_33_right + 3], quant_dir_bias_u8(1.0));
        assert_eq!(
            b13_t0.dir_bias_u8[db_33_right + 4],
            quant_dir_bias_u8(64.0 / 127.0)
        );

        // 对比 V12：相同 t=0 帧下 V12 grid 保持 38ch 且 dir_bias[3..4] 保持 0
        let CombatObsView::V12(b12_t0) = est_v12.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &none_dep, None, &no_cd, true,
            Some(&empty_cv),
        ) else {
            panic!("expected CombatObsView::V12");
        };
        assert_eq!(b12_t0.grid.len(), V11_GRID_CHANNELS * V7_TILES_PAD);
        assert_eq!(b12_t0.dir_bias_u8[db_33_right + 3], 0);
        assert_eq!(b12_t0.dir_bias_u8[db_33_right + 4], 0);

        // 2) Bug 3 校验：CV2 检出精英/领袖于 (3, 4) 时，V13 写 grid[22]=1.0、entities[10]=1.0、entities[11]=0.0 且威胁加倍；V12 维持全 0
        let mut cv_boss = CombatVisionFrame::default();
        cv_boss.ground_enemy[p_road] = 1.0;
        cv_boss.elite_boss[p_road] = 0.85;

        let mut dep_try1 = [None; MAX_SQUAD_SLOTS];
        dep_try1[0] = Some(TrackedDeploy {
            row: 3,
            col: 2,
            dir: CombatDirection::Right,
            deploy_seq: 1,
        });

        let CombatObsView::V13(b13_boss) = est_v13.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &dep_try1, None, &no_cd, true,
            Some(&cv_boss),
        ) else {
            panic!("expected CombatObsView::V13");
        };
        let CombatObsView::V12(b12_boss) = est_v12.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &dep_try1, None, &no_cd, true,
            Some(&cv_boss),
        ) else {
            panic!("expected CombatObsView::V12");
        };
        assert_eq!(b13_boss.grid[22 * V7_TILES_PAD + p_road], 1.0);
        assert_eq!(b13_boss.entities[0 * V11_ENTITY_FEAT + 10], 1.0);
        assert_eq!(b13_boss.entities[0 * V11_ENTITY_FEAT + 11], 0.0);
        assert_eq!(b12_boss.grid[22 * V7_TILES_PAD + p_road], 0.0);
        assert_eq!(b12_boss.entities[0 * V11_ENTITY_FEAT + 10], 0.0);
        assert_eq!(b12_boss.entities[0 * V11_ENTITY_FEAT + 11], 0.0);
        let thr13 = b13_boss.grid[25 * V7_TILES_PAD + p_road];
        let thr12 = b12_boss.grid[25 * V7_TILES_PAD + p_road];
        assert!(
            (thr13 - (thr12 * 2.0).min(3.0)).abs() < 1e-5 && thr13 > thr12,
            "V13 elite_boss_bin must boost visThreat (+1.0 factor): v13={thr13}, v12={thr12}"
        );

        // 3) Try-1 发生部署(3,2)、阵亡(3,3)与漏怪(3,0) -> reset_for_trial(false) -> Try-2 验证 grid[44..47]
        est_v13.record_deploy_tile(3, 5); // 存活部署格 (3,5) -> +1.0
        est_v13.record_op_died_slot(0, 3, 2); // (3,2) 阵亡 -> deploy_outcome=-1.0, ally_death center=+1.0, 8-nbr=+0.4
        // 连续 2 次 HUD 生命下降触发确认漏怪（蓝门 (3, 0)）
        est_v13.set_ocr_hud_at(None, None, Some(2), 1000);
        est_v13.set_ocr_hud_at(None, None, Some(2), 1250);

        est_v13.reset_for_trial(false);
        let CombatObsView::V13(b13_try2) = est_v13.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &none_dep, None, &no_cd, true,
            Some(&empty_cv),
        ) else {
            panic!("expected CombatObsView::V13 on Try-2");
        };
        let p_goal = 3 * V7_GRID_W_PAD + 0;
        let p_goal_nbr = 3 * V7_GRID_W_PAD + 1;
        let p_died = 3 * V7_GRID_W_PAD + 2;
        let p_died_nbr = 2 * V7_GRID_W_PAD + 3;
        let p_alive_dep = 3 * V7_GRID_W_PAD + 5;
        // ch44: prev_leak_corridor (center=1.0, d^2=1 -> exp(-0.5))
        assert!((b13_try2.grid[44 * V7_TILES_PAD + p_goal] - 1.0).abs() < 1e-5);
        assert!(
            (b13_try2.grid[44 * V7_TILES_PAD + p_goal_nbr] - (-0.5f32).exp()).abs() < 1e-5
        );
        // ch45: prev_ally_death_map (center=1.0, 8-nbr=0.4)
        assert!((b13_try2.grid[45 * V7_TILES_PAD + p_died] - 1.0).abs() < 1e-5);
        assert!((b13_try2.grid[45 * V7_TILES_PAD + p_died_nbr] - 0.4).abs() < 1e-5);
        // ch46: prev_high_pressure_map at p_road (where boss stood in Try-1)
        let expected_hp = ((1.0 - b13_try2.grid[6 * V7_TILES_PAD + p_road]) * 0.5 + 0.25).min(2.0);
        assert!((b13_try2.grid[46 * V7_TILES_PAD + p_road] - expected_hp).abs() < 1e-5);
        // ch47: prev_deploy_outcome_map (+1.0 survived deploy, -1.0 died deploy)
        assert_eq!(b13_try2.grid[47 * V7_TILES_PAD + p_alive_dep], 1.0);
        assert_eq!(b13_try2.grid[47 * V7_TILES_PAD + p_died], -1.0);

        // 4) 全量 reset_for_trial(true) 后 ch44..47 必须全部归零
        est_v13.reset_for_trial(true);
        let CombatObsView::V13(b13_fresh) = est_v13.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &none_dep, None, &no_cd, true,
            Some(&empty_cv),
        ) else {
            panic!("expected CombatObsView::V13 after fresh reset");
        };
        for ch in 44..48 {
            assert!(
                b13_fresh.grid[ch * V7_TILES_PAD..(ch + 1) * V7_TILES_PAD]
                    .iter()
                    .all(|&v| v == 0.0),
                "fresh reset must zero grid[{ch}]"
            );
        }
    }

    #[test]
    fn hardened_cyan_hp_scanner_accuracy_shield_and_blue_floor_rejection() {
        // 模拟真机 2400×1080 全分辨率地块（宽 180px × 高 130px），使用真机实测原生血条色 RGB(110, 190, 228)
        let w = 2400u32;
        let h = 1080u32;
        let stride = (w as usize) * 4;
        let tile = NormRect {
            x0: 600.0 / w as f32,
            y0: 400.0 / h as f32,
            x1: 780.0 / w as f32,
            y1: 530.0 / h as f32,
        };
        let tx0 = 600usize;
        let ty0 = 400usize;
        let sx = 180usize;
        let sy = 130usize;
        let bx0 = tx0 + (sx * 15) / 100;
        let bx1 = tx0 + (sx * 85) / 100;
        let bw = bx1 - bx0;
        let bar_y = ty0 + (sy * 86) / 100; // 7px 高真实血条行
        let bar_h = 7usize;

        let native_cyan = [110u8, 190, 228, 255];
        let dark_track = [34u8, 34, 38, 255]; // #222226 暗炭灰空槽
        let sp_lime = [142u8, 160, 60, 255]; // 血条下方技力条
        let white_shield = [238u8, 240, 244, 255];

        let make_bar_frame = |bg: [u8; 4], cyan_frac: f32, shield_frac: f32| -> Vec<u8> {
            let mut buf = vec![0u8; stride * (h as usize)];
            for px in buf.chunks_exact_mut(4) {
                px.copy_from_slice(&bg);
            }
            // 先绘暗炭灰空槽外框（含上下 1px 暗边）与下方 5px 技力条，真实还原明日方舟血条结构
            for py in (bar_y - 1)..=(bar_y + bar_h) {
                let row = py * stride;
                for px in bx0..bx1 {
                    buf[row + px * 4..row + px * 4 + 4].copy_from_slice(&dark_track);
                }
            }
            for py in (bar_y + bar_h + 1)..(bar_y + bar_h + 6) {
                let row = py * stride;
                for px in bx0..bx1 {
                    buf[row + px * 4..row + px * 4 + 4].copy_from_slice(&sp_lime);
                }
            }
            let cyan_x1 = bx0 + ((bw as f32) * cyan_frac).round() as usize;
            let shield_x1 = (cyan_x1 + ((bw as f32) * shield_frac).round() as usize).min(bx1);
            for py in bar_y..(bar_y + bar_h) {
                let row = py * stride;
                for px in bx0..cyan_x1.min(bx1) {
                    buf[row + px * 4..row + px * 4 + 4].copy_from_slice(&native_cyan);
                }
                for px in cyan_x1..shield_x1 {
                    buf[row + px * 4..row + px * 4 + 4].copy_from_slice(&white_shield);
                }
            }
            buf
        };

        // 1) 100% / 60% / 25% 血条（含亮灰地板背景）精度必须稳定在 ±0.08 内
        for &(target_hp, tol) in &[(1.00f32, 0.08f32), (0.60, 0.08), (0.25, 0.08)] {
            let f = make_bar_frame([175, 172, 168, 255], target_hp, 0.0);
            let s = sample_tile_dense(&f, w, h, stride, tile);
            let got = s
                .cyan_hp_ratio
                .unwrap_or_else(|| panic!("expected valid cyan bar for hp={target_hp}"));
            assert!(
                (got - target_hp).abs() <= tol,
                "target={target_hp}, got={got}, diff={}",
                (got - target_hp).abs()
            );
            assert!(s.cyan_hits >= 2, "validated bar must report cyan_hits>=2");
        }

        // 2) 青蓝 55% + 右侧白银护盾 45% -> 有效血量 ~1.00，绝不误判为残血
        let f_shield = make_bar_frame([248, 245, 240, 255], 0.55, 0.45);
        let s_shield = sample_tile_dense(&f_shield, w, h, stride, tile);
        let hp_shield = s_shield.cyan_hp_ratio.expect("shielded bar must be detected");
        assert!(
            hp_shield >= 0.92,
            "55% cyan + 45% white shield must not read as injured, got {hp_shield}"
        );

        // 3) 均匀蓝色水面/冰面地砖（无暗空槽与上下高对比边）-> 必须完全拒判（零虚假青蓝锁定）
        for blue_bg in [[110u8, 190, 228, 255], [96, 160, 210, 255], [40, 150, 225, 255]] {
            let mut f_blue = vec![0u8; stride * (h as usize)];
            for px in f_blue.chunks_exact_mut(4) {
                px.copy_from_slice(&blue_bg);
            }
            let s_blue = sample_tile_dense(&f_blue, w, h, stride, tile);
            assert_eq!(
                s_blue.cyan_hp_ratio, None,
                "uniform blue floor {blue_bg:?} must NOT lock as cyan HP bar"
            );
            assert_eq!(
                s_blue.cyan_hits, 0,
                "uniform blue floor {blue_bg:?} must report cyan_hits=0"
            );
        }
    }

    #[test]
    fn three_frame_median_suppresses_vfx_spike_and_tracks_sustained_drop_within_half_sec() {
        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V12);
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();

        let w = 1200u32;
        let h = 540u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let base = vec![44u8; stride * (h as usize)];
        let no_cd = [false; V12_SQUAD_SLOTS];

        // 预热 2 帧建立投影表
        for _ in 0..2 {
            let _ = est.update_from_frame_with_vision(
                &base, w, h, stride, &layout, &dock, 0.25, Some(20.0), &[], None, &no_cd, false,
                None,
            );
        }
        let proj = est.tile_projection().unwrap();
        let ally_rect = proj.tile_box(3, 5).unwrap();
        let blue_floor_rect = proj.tile_box(2, 5).unwrap();
        let ally_idx = 3 * V7_GRID_W_PAD + 5;
        let blue_idx = 2 * V7_GRID_W_PAD + 5;

        let mut tracked = [None; V12_SQUAD_SLOTS];
        tracked[0] = Some(TrackedDeploy {
            row: 3,
            col: 5,
            dir: CombatDirection::Right,
            deploy_seq: 1,
        });

        let paint_ally_bar = |buf: &mut [u8], cyan_frac: f32, shield_frac: f32| {
            let tx0 = (ally_rect.x0 * w as f32).floor() as usize;
            let tx1 = (ally_rect.x1 * w as f32).ceil() as usize;
            let ty0 = (ally_rect.y0 * h as f32).floor() as usize;
            let ty1 = (ally_rect.y1 * h as f32).ceil() as usize;
            let sx = tx1 - tx0;
            let sy = ty1 - ty0;
            let bx0 = tx0 + (sx * 15) / 100;
            let bx1 = tx0 + (sx * 85) / 100;
            let bw = bx1 - bx0;
            let by0 = ty0 + (sy * 78) / 100;
            // 先清暗炭灰空槽，再涂原生青蓝血条 + 可选右侧白银护盾
            for py in by0.saturating_sub(1)..(by0 + 5).min(h as usize) {
                let row = py * stride;
                for px in bx0..bx1.min(w as usize) {
                    buf[row + px * 4..row + px * 4 + 4].copy_from_slice(&[30, 30, 34, 255]);
                }
            }
            let c_x1 = bx0 + ((bw as f32) * cyan_frac).round() as usize;
            let s_x1 = (c_x1 + ((bw as f32) * shield_frac).round() as usize).min(bx1);
            for py in by0..(by0 + 3).min(h as usize) {
                let row = py * stride;
                for px in bx0..c_x1.min(w as usize) {
                    buf[row + px * 4..row + px * 4 + 4].copy_from_slice(&[110, 190, 228, 255]);
                }
                for px in c_x1..s_x1.min(w as usize) {
                    buf[row + px * 4..row + px * 4 + 4].copy_from_slice(&[240, 242, 245, 255]);
                }
            }
        };

        let make_frame = |cyan_frac: f32, shield_frac: f32| -> Vec<u8> {
            let mut f = base.clone();
            // 在未部署空地 (2, 5) 铺满均匀蓝色水面：严禁被误认作友方或污染 grid[12]
            paint_rect(&mut f, w, h, stride, blue_floor_rect, [105, 185, 224, 255]);
            paint_ally_bar(&mut f, cyan_frac, shield_frac);
            f
        };

        // 1) 连续 3 帧满血（60% 青蓝 + 40% 白盾 = 100%）建立稳态中值窗口
        let f_full_shield = make_frame(0.60, 0.40);
        for _ in 0..3 {
            let CombatObsView::V12(b) = est.update_from_frame_with_vision(
                &f_full_shield, w, h, stride, &layout, &dock, 0.25, Some(20.0), &tracked, None,
                &no_cd, true, None,
            ) else {
                panic!("expected V12");
            };
            assert!(
                b.grid[12 * V7_TILES_PAD + ally_idx] >= 0.92,
                "shielded ally grid[12] must stay >=0.92, got {}",
                b.grid[12 * V7_TILES_PAD + ally_idx]
            );
            assert!(
                b.squad[V12_OP_STATIC_DIM + 4] >= 0.92,
                "shielded ally squad[d_off+4] must stay >=0.92, got {}",
                b.squad[V12_OP_STATIC_DIM + 4]
            );
            assert_eq!(
                b.grid[7 * V7_TILES_PAD + blue_idx], 0.0,
                "uniform blue water tile must NOT set ally_present"
            );
            assert_eq!(
                b.grid[12 * V7_TILES_PAD + blue_idx], 0.0,
                "uniform blue water tile must NOT leak into grid[12]"
            );
        }

        // 2) 单帧技能特效闪光尖刺（瞬时跌至 0.20）随后恢复 1.00：3 帧中值必须完全抑平且零远程受击误报！
        let f_spike = make_frame(0.20, 0.0);
        {
            let CombatObsView::V12(b_spk) = est.update_from_frame_with_vision(
                &f_spike, w, h, stride, &layout, &dock, 0.25, Some(20.0), &tracked, None, &no_cd,
                true, None,
            ) else {
                panic!("expected V12");
            };
            assert!(
                b_spk.grid[12 * V7_TILES_PAD + ally_idx] >= 0.92,
                "single-frame VFX spike must be suppressed by 3-frame median, got {}",
                b_spk.grid[12 * V7_TILES_PAD + ally_idx]
            );
            assert_eq!(
                b_spk.grid[36 * V7_TILES_PAD + ally_idx], 0.0,
                "suppressed single-frame VFX spike must NOT trigger ranged_threat_tile"
            );
        }
        // 恢复满血 1 帧，窗口回到 [1.0, 0.2, 1.0] -> 中值仍为 1.0
        {
            let CombatObsView::V12(b_rec) = est.update_from_frame_with_vision(
                &f_full_shield, w, h, stride, &layout, &dock, 0.25, Some(20.0), &tracked, None,
                &no_cd, true, None,
            ) else {
                panic!("expected V12");
            };
            assert!(b_rec.grid[12 * V7_TILES_PAD + ally_idx] >= 0.92);
            assert_eq!(b_rec.grid[36 * V7_TILES_PAD + ally_idx], 0.0);
        }

        // 3) 真实持续掉血至 0.45（连续 2 帧 = 0.5s @ 4fps）：必须在第 2 帧内立即跟进并触发远程受击标记！
        let f_drop = make_frame(0.45, 0.0);
        // 先再推 1 帧满血确保窗口满 [1.0, 1.0, 1.0]
        let _ = est.update_from_frame_with_vision(
            &f_full_shield, w, h, stride, &layout, &dock, 0.25, Some(20.0), &tracked, None, &no_cd,
            false, None,
        );
        // 掉血第 1 帧 (dt=0.25s)：中值仍持平，第 2 帧 (总耗时 0.50s) 必须落至 ~0.45 并触发 ranged_threat_tile
        let _ = est.update_from_frame_with_vision(
            &f_drop, w, h, stride, &layout, &dock, 0.25, Some(20.0), &tracked, None, &no_cd, false,
            None,
        );
        let CombatObsView::V12(b_drop2) = est.update_from_frame_with_vision(
            &f_drop, w, h, stride, &layout, &dock, 0.25, Some(20.0), &tracked, None, &no_cd, true,
            None,
        ) else {
            panic!("expected V12");
        };
        let hp_after = b_drop2.grid[12 * V7_TILES_PAD + ally_idx];
        assert!(
            (hp_after - 0.45).abs() <= 0.08,
            "sustained HP drop to 0.45 must pass median within 2 frames (0.5s), got {hp_after}"
        );
        assert!(
            (b_drop2.squad[V12_OP_STATIC_DIM + 4] - hp_after).abs() < 1e-5,
            "squad[d_off+4] must stay synchronized with grid[12]"
        );
        assert!(
            b_drop2.grid[36 * V7_TILES_PAD + ally_idx] > 0.0,
            "sustained drop >= RANGED_HIT_HP_DROP_MIN must populate grid[36] ranged_threat_tile"
        );
    }

    #[test]
    fn on_battle_exit_flushes_lethal_leak_and_promotes_glob13_15_idempotently() {
        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V13);
        est.load_stage_preset(&synthetic_1_7_json()).unwrap();

        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let frame = vec![96u8; stride * (h as usize)];
        let none_dep = [None; V12_SQUAD_SLOTS];
        let no_cd = [false; V12_SQUAD_SLOTS];

        // Try-1：推进一帧并注入顶栏 OCR 击杀进度 20/40 与 1 帧未防抖掉血（模拟结算前 <2s 致命漏怪）
        let _ = est.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(20.0), &none_dep, None, &no_cd, true,
            None,
        );
        est.last_enemy_tile = Some((3, 1));
        est.set_ocr_hud_at(Some(20), Some(40), Some(2), 1_000);
        assert_eq!(est.confirmed_life, 3);
        assert_eq!(est.confirmed_leaks, 0);
        assert!(est.pending_life_drop.is_some());

        // 战败离战：必须刷入 1 次合成漏怪，返回 confirmed_three_star = false
        let confirmed_3s = est.on_battle_exit(false, true);
        assert!(!confirmed_3s);
        assert_eq!(est.confirmed_leaks, 1);
        let p_goal = 3 * V7_GRID_W_PAD + 0;
        assert!(
            (est.cur_leak_corridor[p_goal] - 1.0).abs() < 1e-5,
            "lethal leak must be flushed into cur_leak_corridor at nearest tile_end"
        );

        // 晋升至 Try-2：验证 prev_leak_corridor 与 glob[13..15]
        est.reset_for_trial(false);
        // 重复空 resync(false)（如解锁/回前台）必须幂等，绝不覆盖刚晋升的 prev_*
        est.reset_for_trial(false);
        let CombatObsView::V13(b_try2) = est.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(20.0), &none_dep, None, &no_cd, true,
            None,
        ) else {
            panic!("expected CombatObsView::V13");
        };
        assert!((b_try2.grid[44 * V7_TILES_PAD + p_goal] - 1.0).abs() < 1e-5);
        assert_eq!(b_try2.glob[13], 0.0, "prev_win must be 0.0 after failure");
        assert!(
            (b_try2.glob[14] - (1.0 / 3.0)).abs() < 1e-5,
            "prev_leaks_norm must be 1/3, got {}",
            b_try2.glob[14]
        );
        assert!(
            (b_try2.glob[15] - 0.5).abs() < 1e-5,
            "prev_kills_ratio must be 0.5, got {}",
            b_try2.glob[15]
        );

        // 2★ 险胜（有 1 帧未防抖漏怪 + battle_won=true）：仍须刷出合成漏怪且返回 confirmed_three_star=false
        est.set_ocr_hud_at(Some(38), Some(40), Some(2), 2_000);
        let two_star = est.on_battle_exit(true, false);
        assert!(!two_star);
        assert_eq!(est.confirmed_leaks, 1);

        // 全量清空后干净 3★ 通关：返回 confirmed_three_star=true，reset_for_trial(true) 彻底归零
        est.reset_for_trial(true);
        assert!(est.on_battle_exit(true, false));
        est.reset_for_trial(true);
        let CombatObsView::V13(b_fresh) = est.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(20.0), &none_dep, None, &no_cd, true,
            None,
        ) else {
            panic!("expected CombatObsView::V13");
        };
        assert_eq!(b_fresh.grid[44 * V7_TILES_PAD + p_goal], 0.0);
        assert_eq!(b_fresh.glob[13], 0.0);
        assert_eq!(b_fresh.glob[14], 0.0);
        assert_eq!(b_fresh.glob[15], 0.0);

        // 额外回归：黑屏离战 finish_trial(false, false)（含 pending_life_drop）随后延迟收到 battle_result_fail
        // finish_trial(false, true) 必须严格只刷 1 次漏怪（confirmed_leaks == 1）；
        // 且已通过 2 帧防抖扣完全部生命点（confirmed_life == 0）的战败绝不额外多记幽灵漏怪！
        est.reset_for_trial(true);
        est.set_ocr_hud_at(Some(10), Some(30), Some(2), 5_000);
        assert!(!est.on_battle_exit(false, false));
        assert_eq!(est.confirmed_leaks, 1);
        assert!(!est.on_battle_exit(false, true));
        assert_eq!(
            est.confirmed_leaks, 1,
            "deferred battle_result_fail after black-screen exit must NOT double-count leak"
        );

        est.reset_for_trial(true);
        est.set_ocr_hud_at(Some(10), Some(30), Some(0), 6_000);
        est.set_ocr_hud_at(Some(10), Some(30), Some(0), 6_250);
        assert_eq!(est.confirmed_life, 0);
        assert_eq!(est.confirmed_leaks, 3);
        assert!(!est.on_battle_exit(false, true));
        assert_eq!(
            est.confirmed_leaks, 3,
            "clean 2-frame debounced defeat (confirmed_life == 0) must NOT add a phantom 4th leak"
        );
    }

    #[test]
    fn phase_a_channel_typed_spatial_memory_preserves_negative_deaths_scale_and_best_anchor() {
        let preset_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/combat/stages/1-7.json");
        let preset_json = std::fs::read_to_string(preset_path).unwrap();

        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V13);
        est.load_stage_preset(&preset_json).unwrap();

        let p_death_then_zero = 3 * V7_GRID_W_PAD + 2;
        let p_death_then_alive = 3 * V7_GRID_W_PAD + 4;
        let p_alive_only = 3 * V7_GRID_W_PAD + 5;
        let p_leak = 3 * V7_GRID_W_PAD + 0;
        let p_hp_t1 = 2 * V7_GRID_W_PAD + 3;
        let p_hp_t2 = 4 * V7_GRID_W_PAD + 6;

        // Trial 1（最优失败锚点：仅 1 漏、kills_ratio=0.80）：
        // - p_death_then_zero 与 p_death_then_alive 阵亡 (-1.0)
        // - p_leak 漏怪累计 1.8（验证原生 [0, 2] 幅值不被截断至 1.0）
        // - p_death_then_zero 阵亡热力 1.6（验证原生 [0, 2] 幅值不被截断至 1.0）
        // - p_hp_t1 高压承压 1.3
        est.elapsed_s = 60.0;
        est.ocr_total_enemies = 50;
        est.ocr_kills = 40;
        est.confirmed_leaks = 1;
        est.first_leak_t_s = Some(55.0);
        est.cur_deploy_outcome_map[p_death_then_zero] = -1.0;
        est.cur_deploy_outcome_map[p_death_then_alive] = -1.0;
        est.cur_deploy_outcome_map[p_alive_only] = 1.0;
        est.cur_leak_corridor[p_leak] = 1.8;
        est.cur_ally_death_map[p_death_then_zero] = 1.6;
        est.cur_high_pressure_map[p_hp_t1] = 1.3;
        est.reset_for_trial(false); // -> Try-2

        assert_eq!(est.trial_idx(), 1);
        assert_eq!(est.anchor_snapshot().unwrap().leaks, 1);
        assert!((est.prev_leak_corridor[p_leak] - 1.8).abs() < 1e-5);
        assert!((est.prev_ally_death_map[p_death_then_zero] - 1.6).abs() < 1e-5);
        assert_eq!(est.prev_deploy_outcome_map[p_death_then_zero], -1.0);
        assert_eq!(est.prev_deploy_outcome_map[p_death_then_alive], -1.0);
        assert_eq!(est.prev_deploy_outcome_map[p_alive_only], 1.0);

        // Trial 2（退化试次：3 漏、kills_ratio=0.30）：
        // - p_death_then_zero 本局为 0.0 -> 与锚点 -1.0 合并必须保 -1.0！
        // - p_death_then_alive 本局为 +1.0 -> 与锚点 -1.0 合并必须保 -1.0（绝不被 .max() 擦除）！
        // - p_hp_t1 本局无承压 (0.0)，p_hp_t2 有承压 0.9 -> prev_high_pressure_map 必须严格仅取 Latest！
        est.elapsed_s = 35.0;
        est.ocr_total_enemies = 50;
        est.ocr_kills = 15;
        est.confirmed_leaks = 3;
        est.first_leak_t_s = Some(20.0);
        est.cur_deploy_outcome_map[p_death_then_zero] = 0.0;
        est.cur_deploy_outcome_map[p_death_then_alive] = 1.0;
        est.cur_high_pressure_map[p_hp_t2] = 0.9;
        est.reset_for_trial(false); // -> Try-3

        assert_eq!(est.trial_idx(), 2);
        // Best-So-Far 锚点必须仍锁定在 Trial 1（1 漏、0.80 击杀），不被退化的 Trial 2（3 漏、0.30）覆写
        let anchor = est.anchor_snapshot().unwrap();
        assert_eq!(anchor.leaks, 1);
        assert!((anchor.kills_ratio - 0.80).abs() < 1e-5);
        assert_eq!(est.latest_snapshot().unwrap().leaks, 3);

        // 验证 4 通道各自合并语义
        assert_eq!(
            est.prev_deploy_outcome_map[p_death_then_zero], -1.0,
            "0.0 merged with -1.0 MUST preserve -1.0"
        );
        assert_eq!(
            est.prev_deploy_outcome_map[p_death_then_alive], -1.0,
            "-1.0 merged with +1.0 MUST preserve -1.0 (death-dominant)"
        );
        assert_eq!(est.prev_deploy_outcome_map[p_alive_only], 1.0);
        assert!(
            (est.prev_leak_corridor[p_leak] - 1.8).abs() < 1e-5,
            "prev_leak_corridor MUST preserve native [0.0, 2.0] scale"
        );
        assert!(
            (est.prev_ally_death_map[p_death_then_zero] - 1.6).abs() < 1e-5,
            "prev_ally_death_map MUST preserve native [0.0, 2.0] scale"
        );
        assert_eq!(
            est.prev_high_pressure_map[p_hp_t1], 0.0,
            "prev_high_pressure_map MUST be Latest-only (not unioned with Trial 1)"
        );
        assert!((est.prev_high_pressure_map[p_hp_t2] - 0.9).abs() < 1e-5);

        // 验证 glob[12] 饱和边界：trial_idx = 0,1,2,3,4 -> 0, 1/3, 2/3, 1.0, 1.0
        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let frame = vec![60u8; stride * (h as usize)];
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        let none_dep = [None; MAX_SQUAD_SLOTS];
        let no_cd = [false; MAX_SQUAD_SLOTS];

        let CombatObsView::V13(b_t2) = est.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(20.0), &none_dep, None, &no_cd, true,
            None,
        ) else {
            panic!("expected V13 batch");
        };
        assert!((b_t2.glob[12] - (2.0 / 3.0)).abs() < 1e-5);

        est.reset_for_trial(false); // trial_idx = 3
        let CombatObsView::V13(b_t3) = est.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(20.0), &none_dep, None, &no_cd, true,
            None,
        ) else {
            panic!("expected V13 batch");
        };
        assert_eq!(b_t3.glob[12], 1.0);

        est.reset_for_trial(false); // trial_idx = 4 (saturated at 1.0)
        assert_eq!(est.trial_idx(), 4);
        let CombatObsView::V13(b_t4) = est.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(20.0), &none_dep, None, &no_cd, true,
            None,
        ) else {
            panic!("expected V13 batch");
        };
        assert_eq!(b_t4.glob[12], 1.0);
    }

    #[test]
    fn phase_a_squad_fingerprint_change_wipes_spatial_memory_while_identical_squad_keeps_it() {
        let preset_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/combat/stages/1-7.json");
        let preset_json = std::fs::read_to_string(preset_path).unwrap();

        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V13);
        est.load_stage_preset(&preset_json).unwrap();

        let mut squad_a = SquadSlotPreset::standard_8op_defaults();
        squad_a[0].op_id = "char_151_myrtle".into();
        est.set_squad_presets(squad_a.clone());
        let fp_a = est.squad_fingerprint();
        assert_ne!(fp_a, 0);

        // 制造 Try-1 失败空间记忆与 CausalBanPlan
        let p_tile = 3 * V7_GRID_W_PAD + 2;
        est.cur_leak_corridor[p_tile] = 1.5;
        est.cur_deploy_outcome_map[p_tile] = -1.0;
        est.record_op_died_slot(0, 3, 2);
        est.reset_for_trial(false);
        est.set_causal_ban(Some(CausalBanPlan {
            kind: CausalBanKind::BanDeploySlot { slot: 0 },
            target_t_s: 10.0,
            target_kills_ratio: 0.2,
            t_tol_s: 4.0,
            kills_tol: 0.1,
            triggered: false,
        }));
        assert_eq!(est.trial_idx(), 1);
        assert!(est.anchor_snapshot().is_some());
        assert_eq!(est.prev_deploy_outcome_map[p_tile], -1.0);

        // 再次注入完全相同的编队：指纹不变，跨试次记忆与因果禁手必须完整保留
        est.set_squad_presets(squad_a.clone());
        assert_eq!(est.squad_fingerprint(), fp_a);
        assert_eq!(est.trial_idx(), 1);
        assert!(est.anchor_snapshot().is_some());
        assert!(est.causal_ban().is_some());
        assert_eq!(est.prev_deploy_outcome_map[p_tile], -1.0);

        // 更换 0 号位干员 -> 指纹变化 -> 必须全清跨试次空间记忆、锚点、事件、禁手与 trial_idx
        let mut squad_b = squad_a;
        squad_b[0].op_id = "char_102_texas".into();
        squad_b[0].cost = 13.0;
        est.set_squad_presets(squad_b);
        assert_ne!(est.squad_fingerprint(), fp_a);
        assert_eq!(est.trial_idx(), 0);
        assert!(est.anchor_snapshot().is_none());
        assert!(est.latest_snapshot().is_none());
        assert!(est.causal_ban().is_none());
        assert!(est.prev_leak_corridor.iter().all(|&v| v == 0.0));
        assert!(est.prev_ally_death_map.iter().all(|&v| v == 0.0));
        assert!(est.prev_high_pressure_map.iter().all(|&v| v == 0.0));
        assert!(est.prev_deploy_outcome_map.iter().all(|&v| v == 0.0));
        assert!(est.visual_events.is_empty());
    }

    #[test]
    fn phase_a_causal_ban_state_anchored_window_and_guardrail1_nan_safe_upward_propagation() {
        let preset_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/combat/stages/1-7.json");
        let preset_json = std::fs::read_to_string(preset_path).unwrap();

        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V13);
        est.load_stage_preset(&preset_json).unwrap();
        // 仅激活 1 个槽位，使禁止其所有可部署格后必然触发完整三级向上传播：
        // all-zero mask_tile[0, :] -> mask_slot[Deploy, 0] = 0 -> mask_type[Deploy] = 0！
        let mut single_op = SquadSlotPreset::standard_8op_defaults().remove(0);
        single_op.cost = 10.0;
        est.set_squad_presets(vec![single_op]);

        let w = 640u32;
        let h = 360u32;
        let stride = (w as usize) * 4;
        let mut frame = vec![60u8; stride * (h as usize)];
        let layout = ScreenLayout::new(w, h).unwrap();
        let dock = DockSpec::default();
        // 点亮 p=0 物理卡槽（使 slot 0 判定为可部署）
        let rect0 = dock_slot_box_phys(&layout, &dock, 0).unwrap();
        let x0 = (rect0.x0 * w as f32).floor() as usize;
        let y0 = (rect0.y0 * h as f32).floor() as usize;
        let x1 = (rect0.x1 * w as f32).ceil() as usize;
        let y1 = (rect0.y1 * h as f32).ceil() as usize;
        for py in y0..y1.min(h as usize) {
            let row = py * stride;
            for px in x0..x1.min(w as usize) {
                frame[row + px * 4..row + px * 4 + 4].copy_from_slice(&[250, 250, 250, 255]);
            }
        }
        let none_dep = [None; MAX_SQUAD_SLOTS];
        let no_cd = [false; MAX_SQUAD_SLOTS];

        // 收集该关卡全部合法近战部署格索引
        let all_melee_tiles: Vec<u16> = (0..V7_TILES_PAD)
            .filter(|&p| est.static_ch0_6[1 * V7_TILES_PAD + p] > 0.5)
            .map(|p| p as u16)
            .collect();
        assert!(!all_melee_tiles.is_empty());

        // 安装状态锚定禁手：目标 t=20.0s ± 4.0s, kills_ratio=0.50 ± 0.10
        est.set_causal_ban(Some(CausalBanPlan {
            kind: CausalBanKind::BanDeployTile {
                slot: 0,
                tiles: all_melee_tiles,
            },
            target_t_s: 20.0,
            target_kills_ratio: 0.50,
            t_tol_s: 4.0,
            kills_tol: 0.10,
            triggered: false,
        }));

        // 1) 窗外（t=10.0s）：不应触发禁手，slot 0 可部署且 mask_type[Deploy] == 1.0
        est.elapsed_s = 10.0;
        est.ocr_total_enemies = 40;
        est.ocr_kills = 20; // kills_ratio = 0.50
        let CombatObsView::V13(b_out) = est.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &none_dep, None, &no_cd, true,
            None,
        ) else {
            panic!("expected V13 batch");
        };
        assert_eq!(b_out.mask_type[0], 1.0, "outside window Deploy must remain legal");
        assert_eq!(b_out.mask_slot[0], 1.0);
        assert!(!est.causal_ban().unwrap().triggered);

        // 2) 窗内（模拟真机 +3.0s 时钟漂移：t=23.0s 仍在 20±4s 内，kills_ratio=0.45 仍在 0.50±0.10 内）：
        //    禁止全部可部署格 -> Guardrail #1 必须向上清零 mask_slot[Deploy, 0] 与 mask_type[Deploy]！
        est.elapsed_s = 23.0;
        est.ocr_kills = 18; // 18 / 40 = 0.45
        let CombatObsView::V13(b_in) = est.update_from_frame_with_vision(
            &frame, w, h, stride, &layout, &dock, 0.25, Some(30.0), &none_dep, None, &no_cd, true,
            None,
        ) else {
            panic!("expected V13 batch");
        };
        assert!(
            b_in.mask_tile[0..V7_TILES_PAD].iter().all(|&v| v == 0.0),
            "all banned tiles must be 0.0"
        );
        assert_eq!(
            b_in.mask_slot[0], 0.0,
            "Guardrail #1: all-zero mask_tile[0] MUST zero mask_slot[Deploy, 0]"
        );
        assert_eq!(
            b_in.mask_type[0], 0.0,
            "Guardrail #1: all-zero mask_slot[Deploy, :] MUST zero mask_type[Deploy] (zero NaN risk)"
        );
        assert!(est.causal_ban().unwrap().triggered);
    }

    #[test]
    fn phase_a_causally_sound_crisis_gate_and_clean_three_star_summary() {
        let preset_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/combat/stages/1-7.json");
        let preset_json = std::fs::read_to_string(preset_path).unwrap();

        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V13);
        est.load_stage_preset(&preset_json).unwrap();
        let cfg = CombatPolicyConfig::default();

        // 1) 物理 ETA 危机阈值随 1×/2× 缩放：在 dist ≈ 3.3 格处放置未阻挡敌人
        //    1× (~3.06 格) 不触发；2× (~3.54 格) 必须触发！
        let p_mid = 3 * V7_GRID_W_PAD + 3;
        est.static_dist_raw[p_mid] = 3.3;
        est.ground_enemy[p_mid] = 1.0;
        est.detected_speed_x = 1;
        assert!(
            !est.is_crisis_with_config(1000, &cfg, false),
            "dist=3.3 > 3.06@1x must NOT trigger crisis"
        );
        est.detected_speed_x = 2;
        assert!(
            est.is_crisis_with_config(1000, &cfg, false),
            "dist=3.3 <= 3.54@2x MUST trigger crisis"
        );
        est.ground_enemy[p_mid] = 0.0;
        est.detected_speed_x = 1;

        // 2) 职业安全血线底线区分：重装 (slot 4, floor=0.30) vs 近战 (slot 0, floor=0.40) vs 高台远程 (slot 1, floor=0.55)
        //    standard_8op_defaults: 0=vanguard(melee), 1=sniper(ranged), 4=defender(block=3)
        let p_def = 3 * V7_GRID_W_PAD + 4;
        est.deployed_slots_obs[4] = Some(TrackedDeploy {
            row: 3,
            col: 4,
            dir: CombatDirection::Right,
            deploy_seq: 1,
        });
        est.ally_hp[p_def] = 0.35;
        assert!(
            !est.is_crisis_with_config(1000, &cfg, false),
            "defender at 0.35 (>=0.30 floor) must NOT trigger crisis"
        );
        est.ally_hp[p_def] = 0.28;
        assert!(
            est.is_crisis_with_config(1000, &cfg, false),
            "defender at 0.28 (<0.30 floor) MUST trigger crisis"
        );
        est.deployed_slots_obs[4] = None;

        // 高台远程在 0.50 (< 0.55) 触发危机，而常规近战在 0.50 (>= 0.40) 不触发
        let p_rng = 2 * V7_GRID_W_PAD + 4;
        est.deployed_slots_obs[1] = Some(TrackedDeploy {
            row: 2,
            col: 4,
            dir: CombatDirection::Right,
            deploy_seq: 2,
        });
        est.ally_hp[p_rng] = 0.50;
        assert!(
            est.is_crisis_with_config(1000, &cfg, false),
            "ranged at 0.50 (<0.55 floor) MUST trigger crisis"
        );
        est.deployed_slots_obs[1] = None;

        let p_mel = 3 * V7_GRID_W_PAD + 5;
        est.deployed_slots_obs[0] = Some(TrackedDeploy {
            row: 3,
            col: 5,
            dir: CombatDirection::Right,
            deploy_seq: 3,
        });
        est.ally_hp[p_mel] = 0.50;
        assert!(!est.is_crisis_with_config(1000, &cfg, false));

        // 3) 0.5s 短窗骤降血线 >= 0.25 触发危机（即使当前血量仍在 0.65 > 0.40 之上）
        est.ally_hp[p_mel] = 0.65;
        est.record_slot_hp_sample(0, 1000, 0.95);
        est.record_slot_hp_sample(0, 1500, 0.65); // 500ms 内掉血 0.30 >= 0.25
        assert!(
            est.is_crisis_with_config(1500, &cfg, false),
            "0.30 HP drop within 500ms MUST trigger crisis even above floor"
        );
        // 超过 600ms 窗口后（now=2200ms），旧的骤降样本过期不再触发
        assert!(
            !est.is_crisis_with_config(2200, &cfg, false),
            "stale burst HP drop outside 600ms window must NOT trigger crisis"
        );

        // 4) high_alert 标志直接触发
        assert!(est.is_crisis_with_config(2200, &cfg, true));

        // 5) TrialSummary::is_clean_three_star 必须 Fail-Closed：未观测到青蓝血条（None -> 0.0）时即使 3★ 也拒绝放行
        est.last_trial_won = true;
        est.confirmed_leaks = 0;
        est.op_deaths_count = 0;
        est.min_deployed_hp_seen = None;
        est.min_unblocked_dist_tiles = 3.2;
        let unobserved_sum = est.build_trial_summary(Some(3), &cfg);
        assert_eq!(unobserved_sum.min_deployed_hp_seen, 0.0);
        assert!(
            !unobserved_sum.is_clean_three_star,
            "unobserved cyan HP bar (None) MUST fail closed for Clean-3★"
        );

        // 观测到有效血量 >= 0.35 后，必须同时满足 settlement_stars==Some(3) 与全部物理裕度
        est.min_deployed_hp_seen = Some(0.60);
        assert!(est.build_trial_summary(Some(3), &cfg).is_clean_three_star);
        assert!(
            !est.build_trial_summary(Some(2), &cfg).is_clean_three_star,
            "2 stars must NOT be clean 3-star"
        );
        assert!(
            !est.build_trial_summary(None, &cfg).is_clean_three_star,
            "missing settlement stars must NOT be clean 3-star"
        );
        est.min_deployed_hp_seen = Some(0.20);
        assert!(
            !est.build_trial_summary(Some(3), &cfg).is_clean_three_star,
            "low HP margin (<0.35) must fail clean 3-star"
        );
        est.min_deployed_hp_seen = Some(0.60);
        est.min_unblocked_dist_tiles = 1.8;
        assert!(
            !est.build_trial_summary(Some(3), &cfg).is_clean_three_star,
            "close unblocked enemy (<2.5 tiles) must fail clean 3-star"
        );
        est.min_unblocked_dist_tiles = 3.2;
        est.op_deaths_count = 1;
        assert!(
            !est.build_trial_summary(Some(3), &cfg).is_clean_three_star,
            "any operator death must fail clean 3-star"
        );
    }

    #[test]
    fn phase_a_audit_single_skill_swap_same_op_changes_fingerprint_and_clears_cur_and_prev() {
        let preset_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/combat/stages/1-7.json");
        let preset_json = std::fs::read_to_string(preset_path).unwrap();

        let mut est = BattleStateEstimator::new();
        est.set_model_version(CombatModelVersion::V13);
        est.load_stage_preset(&preset_json).unwrap();

        let mut squad_s1 = SquadSlotPreset::standard_8op_defaults();
        squad_s1[4].op_id = "char_202_demkni".into(); // 塞雷娅 S1 vs S2（同 op_id/cost/is_manual/range）
        squad_s1[4].skill_cost = 7.0;
        squad_s1[4].has_heal_skill_or_trait = true;
        est.set_squad_presets(squad_s1.clone());
        let fp_s1 = est.squad_fingerprint();

        // 在 S1 下制造 Try-1 prev_* 与 Try-2 cur_* 残留
        let p_tile = 3 * V7_GRID_W_PAD + 2;
        est.cur_leak_corridor[p_tile] = 1.4;
        est.cur_deploy_outcome_map[p_tile] = -1.0;
        est.reset_for_trial(false);
        est.cur_leak_corridor[p_tile] = 1.7;
        est.confirmed_leaks = 2;
        est.elapsed_s = 42.0;

        // 仅切换同一干员技能参数（skill_cost 7 -> 18，op_id/cost/is_manual/range 完全不变）
        let mut squad_s2 = squad_s1.clone();
        squad_s2[4].skill_cost = 18.0;
        est.set_squad_presets(squad_s2.clone());
        let fp_s2 = est.squad_fingerprint();
        assert_ne!(
            fp_s2, fp_s1,
            "swapping skill_cost on same operator MUST change squad_fingerprint"
        );
        assert_eq!(est.trial_idx(), 0);
        assert!(est.anchor_snapshot().is_none());
        assert!(est.prev_leak_corridor.iter().all(|&v| v == 0.0));
        assert!(
            est.cur_leak_corridor.iter().all(|&v| v == 0.0),
            "HIGH #1: squad/skill swap MUST also clear cur_* accumulators"
        );
        assert_eq!(est.confirmed_leaks, 0);
        assert_eq!(est.elapsed_s(), 0.0);

        // 仅切换布尔技能机制标记（has_heal_skill_or_trait true -> false）同样必须改变指纹
        let mut squad_s3 = squad_s2;
        squad_s3[4].has_heal_skill_or_trait = false;
        est.set_squad_presets(squad_s3);
        assert_ne!(
            est.squad_fingerprint(),
            fp_s2,
            "toggling has_heal_skill_or_trait on same operator MUST change squad_fingerprint"
        );
    }
}
