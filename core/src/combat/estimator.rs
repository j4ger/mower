//! 零堆分配视觉战场状态估计器（`BattleStateEstimator`）。
//!
//! 为什么把原始 RGBA 像素到 V7 11 张量观测批的转换集中在 Rust 单一模块：
//! - 严守帧铁律与 4 FPS 实时预算：直接按 `stride_bytes` 读取 `ImageReader` 原始 RGBA 切片，
//!   在 `load_stage_preset` 时一次性预分配 `V7TensorBatch`（固定 `10×14` 画布）与全部暂存缓冲，
//!   热循环 `update_from_frame` 零 `Vec` 分配、零 `Bitmap` 拷贝；
//! - 严格逐通道对齐 `obs_encoder_v7.mjs` 训练契约（`grid[32,10,14]`、`squad[8,37]`、`glob[19]`、
//!   `entities[8,16]`、`events[64,15]`、`dir_bias_f32[8,140,4,8]` 与动作掩码），并确保
//!   `mask_slot[1/2/3, s]` 仅对已确认部署站位的槽位开放，从源头杜绝模型向未知位置发射技能或撤退。

use std::sync::Arc;

use crate::combat::backend::{
    V7TensorBatch, V7_DIRS, V7_DIR_BIAS_FEAT, V7_ENTITIES_MAX, V7_ENTITY_FEAT, V7_EVENTS_MAX,
    V7_EVENT_FEAT, V7_GRID_CHANNELS, V7_GRID_H_PAD, V7_GRID_W_PAD, V7_MASK_TYPES, V7_SQUAD_FEAT,
    V7_SQUAD_SLOTS, V7_TILES_PAD,
};
use crate::combat::geometry::{dock_slot_box, DockSpec, GridSpec, ScreenLayout, TileProjectionTable};
use crate::combat::stage::{
    CameraProjection, SquadSlotPreset, StagePreset, StageStaticFields, StageSummary,
};
use crate::combat::types::{CombatError, NormRect};

/// 战场棋盘逻辑格点坐标 `(row_v7, col)`（V7 原生自下而上行序）。
pub type TileCoord = (u8, u8);

const OP_STATIC_DIM: usize = 26;
const URGENCY_ETA: f32 = 0.97;
const EV_WAVE_SPAWN: usize = 0;
const EV_AIR_WAVE: usize = 1;

/// 预计算的单个 `(slot, tile, dir)` 覆盖格表，用于零分配更新 `atk_cov`、`heal_cov` 与 `dir_bias_f32`。
#[derive(Clone, Debug, Default)]
struct ReachEntry {
    /// 覆盖格在 `10×14` 画布上的线性下标 `r_v7 * 14 + c`。
    pad_keys: Vec<u16>,
    path_cov: f32,
    melee_tile_cov: f32,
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
}

#[derive(Clone, Copy, Debug)]
struct VisualEvent {
    ev_type: usize,
    t_sec: f32,
    r: u8,
    c: u8,
    is_fly: f32,
    weight: f32,
}

/// 实时视觉到 V7 结构化张量的状态估计器（持有全部预分配缓冲）。
pub struct BattleStateEstimator {
    preset: Option<StagePreset>,
    static_fields: Option<StageStaticFields>,
    squad_presets: Vec<SquadSlotPreset>,
    static_squad_feats: [[f32; OP_STATIC_DIM]; V7_SQUAD_SLOTS],
    op_reach: Vec<Vec<[ReachEntry; V7_DIRS]>>,

    /// 静态地形通道缓存（与 `obs_encoder_v7.mjs` 的 `ch0..6`、`ch26..28` 对齐）。
    static_ch0_6: [f32; 7 * V7_TILES_PAD],
    static_is_highland: [f32; V7_TILES_PAD],
    static_is_start_fly: [f32; V7_TILES_PAD],
    static_air_path: [f32; V7_TILES_PAD],
    static_ground_path: [f32; V7_TILES_PAD],
    static_dist_raw: [f32; V7_TILES_PAD],

    /// 按 `(width, height)` 缓存的逐格精确 3D 投影表（`Arc` 克隆零堆分配）。
    cached_proj: Option<Arc<TileProjectionTable>>,

    /// 时序视觉基线与费用/进度状态。
    empty_tile_baseline: [[f32; 3]; V7_TILES_PAD],
    baseline_valid: [bool; V7_TILES_PAD],
    baseline_frames: u32,
    prev_tile_rgb: [[f32; 3]; V7_TILES_PAD],
    has_prev_frame: bool,
    dp_est: f32,
    elapsed_s: f32,
    deployed_slots_obs: [Option<TileCoord>; V7_SQUAD_SLOTS],
    prev_spawn_enemy_active: [bool; V7_TILES_PAD],
    visual_events: Vec<VisualEvent>,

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

    /// 预分配的固定 `10×14` V7 观测张量批，每帧原地覆写。
    batch: V7TensorBatch,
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
        Self {
            preset: None,
            static_fields: None,
            squad_presets: Vec::new(),
            static_squad_feats: [[0.0; OP_STATIC_DIM]; V7_SQUAD_SLOTS],
            op_reach: Vec::new(),
            static_ch0_6: [0.0; 7 * V7_TILES_PAD],
            static_is_highland: [0.0; V7_TILES_PAD],
            static_is_start_fly: [0.0; V7_TILES_PAD],
            static_air_path: [0.0; V7_TILES_PAD],
            static_ground_path: [0.0; V7_TILES_PAD],
            static_dist_raw: [0.0; V7_TILES_PAD],
            cached_proj: None,
            empty_tile_baseline: [[0.0; 3]; V7_TILES_PAD],
            baseline_valid: [false; V7_TILES_PAD],
            baseline_frames: 0,
            prev_tile_rgb: [[0.0; 3]; V7_TILES_PAD],
            has_prev_frame: false,
            dp_est: 10.0,
            elapsed_s: 0.0,
            deployed_slots_obs: [None; V7_SQUAD_SLOTS],
            prev_spawn_enemy_active: [false; V7_TILES_PAD],
            visual_events: Vec::with_capacity(V7_EVENTS_MAX),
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
            batch,
        }
    }

    #[inline]
    pub fn has_stage_preset(&self) -> bool {
        self.preset.is_some()
    }

    /// 返回当前已缓存的精确 3D 投影表（仅增加 `Arc` 引用计数，零堆分配）。
    #[inline]
    pub fn tile_projection(&self) -> Option<Arc<TileProjectionTable>> {
        self.cached_proj.as_ref().map(Arc::clone)
    }

    /// 返回已加载关卡的兜底 `GridSpec`（供 `CombatSession::load_stage_preset` 同步配置）。
    pub fn fallback_grid_spec(&self) -> Option<GridSpec> {
        self.preset.as_ref().map(StagePreset::fallback_grid_spec)
    }

    /// 解析并加载关卡预设：一次性预计算静态网格通道 (`0..6`, `26..28`)、8 槽位射程表与初始 `dir_bias_f32`。
    pub fn load_stage_preset(&mut self, json: &str) -> Result<StageSummary, CombatError> {
        let preset = StagePreset::from_json(json)?;
        let summary = preset.summary();
        let fields = preset.precompute_static_fields();

        // 1) 填充静态网格通道 ch0..6 与 ch26..28（映射到固定 10×14 画布左上角 0..H × 0..W）
        self.static_ch0_6.fill(0.0);
        self.static_is_highland.fill(0.0);
        self.static_is_start_fly.fill(0.0);
        self.static_air_path.fill(0.0);
        self.static_ground_path.fill(0.0);
        self.static_dist_raw.fill(0.0);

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
                self.static_is_start_fly[p_idx] = if t.is_fly_start() { 1.0 } else { 0.0 };
                self.static_air_path[p_idx] = fields.air_path_mask[s_idx];
                self.static_ground_path[p_idx] = fields.ground_path_mask[s_idx];
                self.static_dist_raw[p_idx] = fields.dist_to_goal[s_idx];
            }
        }

        // 2) 构建 8 槽位编队静态特征（若预设不足 8 位，以标准 8 职业先验补齐）
        let mut defaults = SquadSlotPreset::standard_8op_defaults();
        let mut squad_presets = Vec::with_capacity(V7_SQUAD_SLOTS);
        for k in 0..V7_SQUAD_SLOTS {
            let op = preset
                .squad_defaults
                .get(k)
                .cloned()
                .unwrap_or_else(|| defaults.remove(0));
            self.static_squad_feats[k] = op.to_v7_static_feats();
            squad_presets.push(op);
        }

        // 3) 预计算每个槽位在全部 (tile, dir) 上的 4 向覆盖表（V7 y-up 方向：0=UP, 1=RIGHT, 2=DOWN, 3=LEFT）
        let mut op_reach = Vec::with_capacity(V7_SQUAD_SLOTS);
        for op in &squad_presets {
            let mut per_tile = vec![std::array::from_fn(|_| ReachEntry::default()); V7_TILES_PAD];
            for r in 0..h {
                for c in 0..w {
                    let p_idx = r * V7_GRID_W_PAD + c;
                    for d in 0..V7_DIRS {
                        let mut pad_keys = Vec::with_capacity(op.range_offsets.len().max(1));
                        let mut path_cov = 0.0f32;
                        let mut melee_tile_cov = 0.0f32;

                        for &[dx, dy] in &op.range_offsets {
                            // 面向 RIGHT=[dx,dy] 逆时针旋转至 V7 四向：0=UP(+r), 1=RIGHT(+c), 2=DOWN(-r), 3=LEFT(-c)
                            let (dr, dc): (isize, isize) = match d {
                                0 => (dx as isize, -(dy as isize)),
                                1 => (dy as isize, dx as isize),
                                2 => (-(dx as isize), dy as isize),
                                _ => (-(dy as isize), -(dx as isize)),
                            };
                            let rr = r as isize + dr;
                            let cc = c as isize + dc;
                            if rr >= 0 && rr < h as isize && cc >= 0 && cc < w as isize {
                                let pk = (rr as usize) * V7_GRID_W_PAD + (cc as usize);
                                pad_keys.push(pk as u16);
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
                        }

                        // 执旗手降权，与 obs_encoder_v7.mjs 保持一致，避免先锋抢占前排输出格
                        let scaled_path = if op.is_heal_pure {
                            0.0
                        } else if op.drops_block_on_skill {
                            (path_cov / 8.0) * 0.15
                        } else {
                            path_cov / 8.0
                        };

                        per_tile[p_idx][d] = ReachEntry {
                            pad_keys,
                            path_cov: scaled_path.min(3.5),
                            melee_tile_cov: (melee_tile_cov / 4.0).min(1.0),
                        };
                    }
                }
            }
            op_reach.push(per_tile);
        }

        self.preset = Some(preset);
        self.static_fields = Some(fields);
        self.squad_presets = squad_presets;
        self.op_reach = op_reach;
        self.cached_proj = None;

        // 重置时序状态并写入静态 grid + 静态 dir_bias 初值
        self.reset();
        self.seed_static_tensors();

        Ok(summary)
    }

    /// 重置时序视觉基线、费用估计、事件记忆与动态观测（在 `resync()` 与 `reset_trial()` 时调用）。
    pub fn reset(&mut self) {
        self.empty_tile_baseline.fill([0.0; 3]);
        self.baseline_valid.fill(false);
        self.baseline_frames = 0;
        self.prev_tile_rgb.fill([0.0; 3]);
        self.has_prev_frame = false;
        self.dp_est = self.preset.as_ref().map(|p| p.initial_dp).unwrap_or(10.0);
        self.elapsed_s = 0.0;
        self.deployed_slots_obs.fill(None);
        self.prev_spawn_enemy_active.fill(false);
        self.visual_events.clear();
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

        if self.preset.is_some() {
            self.seed_static_tensors();
        }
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

        // 预写入静态 dir_bias_f32（ch0 path_cov、医疗 ch5 melee_tile_cov、ch7 ground_exp）
        self.batch.dir_bias_f32.fill(0.0);
        let Some(fields) = &self.static_fields else {
            return;
        };
        let h = fields.rows as usize;
        let w = fields.cols as usize;
        for k in 0..V7_SQUAD_SLOTS {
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

    /// 消费单帧原始 RGBA（原生支持 `stride_bytes`，零堆分配）并原地更新全部 11 个 V7 张量。
    ///
    /// 未加载关卡预设时返回 `None`（此时 `OrtV7Backend` 安全降级为 `waiting_v7_obs`）。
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
        tracked_deployed: &[Option<TileCoord>],
    ) -> Option<&V7TensorBatch> {
        let preset = self.preset.as_ref()?;
        let fields = self.static_fields.as_ref()?;
        if width == 0 || height == 0 || stride_bytes < (width as usize) * 4 {
            return None;
        }
        let min_len = (height as usize - 1)
            .saturating_mul(stride_bytes)
            .saturating_add((width as usize) * 4);
        if rgba.len() < min_len {
            return None;
        }

        let rows = fields.rows;
        let cols = fields.cols;
        let h = rows as usize;
        let w = cols as usize;
        let dt_clamped = if dt_s.is_finite() {
            dt_s.clamp(0.0, 2.0)
        } else {
            0.0
        };

        // 1) 按分辨率懒刷新 3D 投影缓存（同分辨率下零分配）
        let need_rebuild_proj = match &self.cached_proj {
            Some(p) => !p.matches(width, height, rows, cols),
            None => true,
        };
        if need_rebuild_proj {
            let cam = CameraProjection::new(width, height, preset.view, preset.view_side);
            let table = cam.build_v7_projection_table(fields);
            self.cached_proj = Some(Arc::new(table));
        }
        let proj = Arc::clone(self.cached_proj.as_ref()?);

        // 2) 更新时间与实时费用（优先采用 OCR 费用，缺省时按关卡回费率航位推算）
        self.elapsed_s = (self.elapsed_s + dt_clamped).min(600.0);
        if let Some(dp) = ocr_dp.filter(|v| v.is_finite()) {
            self.dp_est = dp.clamp(0.0, 99.0);
        } else {
            self.dp_est = (self.dp_est + preset.dp_rate_per_sec * dt_clamped).clamp(0.0, 99.0);
        }

        // 同步外部已确认部署槽位（仅接受落在关卡合法边界内的坐标）
        self.deployed_slots_obs.fill(None);
        let mut deployed_count = 0usize;
        for k in 0..V7_SQUAD_SLOTS {
            if let Some(Some((r, c))) = tracked_deployed.get(k) {
                if *r < rows && *c < cols {
                    self.deployed_slots_obs[k] = Some((*r, *c));
                    deployed_count += 1;
                }
            }
        }

        // 3) 底部待部署栏采样（检测亮立绘 + 右上白色费用徽章）
        let mut dock_deployable = [false; V7_SQUAD_SLOTS];
        let dock_slots = (dock.slot_count as usize).min(V7_SQUAD_SLOTS);
        for k in 0..dock_slots {
            if let Some(rect) = dock_slot_box(layout, dock, k as u8) {
                let (mean_luma, mean_chroma) =
                    sample_rect_luma_chroma(rgba, width, height, stride_bytes, rect, 4);
                let badge_rect = NormRect {
                    x0: rect.x0 + (rect.x1 - rect.x0) * 0.52,
                    y0: rect.y0,
                    x1: rect.x1,
                    y1: rect.y0 + (rect.y1 - rect.y0) * 0.36,
                };
                let badge_max_luma =
                    sample_rect_max_luma(rgba, width, height, stride_bytes, badge_rect, 3);
                // 亮立绘且含清晰费用徽章或高色度即判定为卡片可用（暗灰卡片/黑屏均过滤）
                dock_deployable[k] =
                    mean_luma >= 0.14 && (badge_max_luma >= 0.58 || mean_chroma >= 0.08);
            }
        }

        // 4) 重置动态暂存数组并采样棋盘每格（5×5 像素采样，零堆分配）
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
        self.enemy_cands.clear();

        // 先写入已确认追踪的友方干员站位，避免被特效遮挡血条时误判为空地
        for k in 0..V7_SQUAD_SLOTS {
            if let Some((r, c)) = self.deployed_slots_obs[k] {
                let p_idx = (r as usize) * V7_GRID_W_PAD + (c as usize);
                self.ally_present[p_idx] = 1.0;
                self.ally_hp[p_idx] = 1.0;
                self.ally_injured[p_idx] = 0.35;
            }
        }

        let mut active_enemies = 0usize;
        let is_warmup = self.baseline_frames < 2;

        for r in 0..h {
            for c in 0..w {
                let p_idx = r * V7_GRID_W_PAD + c;
                let Some(rect) = proj.tile_box(r as u8, c as u8) else {
                    continue;
                };
                let sample = sample_tile_5x5(rgba, width, height, stride_bytes, rect);

                let bg_diff = if self.baseline_valid[p_idx] {
                    (sample.mean_rgb[0] - self.empty_tile_baseline[p_idx][0]).abs()
                        + (sample.mean_rgb[1] - self.empty_tile_baseline[p_idx][1]).abs()
                        + (sample.mean_rgb[2] - self.empty_tile_baseline[p_idx][2]).abs()
                } else {
                    0.0
                };
                let motion_diff = if self.has_prev_frame {
                    (sample.mean_rgb[0] - self.prev_tile_rgb[p_idx][0]).abs()
                        + (sample.mean_rgb[1] - self.prev_tile_rgb[p_idx][1]).abs()
                        + (sample.mean_rgb[2] - self.prev_tile_rgb[p_idx][2]).abs()
                } else {
                    0.0
                };

                // 空地背景基线初始化与慢速 EMA 适应（有血条的格绝不污染空地基线）
                if sample.cyan_hits == 0 && sample.red_hits == 0 && self.ally_present[p_idx] < 0.5 {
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

                // 友方青蓝血条 / 黄色技力条识别
                if sample.cyan_hits >= 1 {
                    self.ally_present[p_idx] = 1.0;
                    let hp_est = (0.35 + 0.16 * sample.cyan_hits as f32).clamp(0.20, 1.0);
                    self.ally_hp[p_idx] = hp_est;
                    self.ally_injured[p_idx] = 0.35 + (1.0 - hp_est);
                }
                if self.ally_present[p_idx] > 0.5 && sample.yellow_hits >= 1 {
                    self.ally_sp[p_idx] = (0.28 * sample.yellow_hits as f32).clamp(0.0, 1.0);
                    if sample.yellow_hits >= 2 {
                        self.ally_skill_ready[p_idx] = true;
                        self.ally_sp[p_idx] = 1.0;
                    }
                }

                // 敌方红血条或道路前景/运动差分检测
                let is_corridor =
                    self.static_ground_path[p_idx] > 0.0 || self.static_air_path[p_idx] > 0.0;
                let visual_enemy = sample.red_hits >= 1
                    || (self.ally_present[p_idx] < 0.5
                        && is_corridor
                        && self.baseline_valid[p_idx]
                        && !is_warmup
                        && ((bg_diff >= 0.30 && motion_diff >= 0.08) || bg_diff >= 0.45));

                if visual_enemy {
                    let is_fly = self.static_air_path[p_idx] > 0.0
                        && self.static_ground_path[p_idx] <= 0.0;
                    if is_fly {
                        self.air_enemy[p_idx] = 1.0;
                    } else {
                        self.ground_enemy[p_idx] = 1.0;
                    }
                    self.enemy_hp[p_idx] = if sample.red_hits >= 1 {
                        (0.25 + 0.18 * sample.red_hits as f32).clamp(0.15, 1.0)
                    } else {
                        0.85
                    };
                    if sample.red_hits >= 4 {
                        self.enemy_elite[p_idx] = 1.0;
                    }
                    active_enemies += 1;

                    // 红门/空降口附近首次检测到敌人时记入时间对齐事件银行
                    let near_spawn = self.static_ch0_6[3 * V7_TILES_PAD + p_idx] > 0.5
                        || self.static_is_start_fly[p_idx] > 0.5;
                    if near_spawn && !self.prev_spawn_enemy_active[p_idx] {
                        if self.visual_events.len() < V7_EVENTS_MAX {
                            self.visual_events.push(VisualEvent {
                                ev_type: if is_fly { EV_AIR_WAVE } else { EV_WAVE_SPAWN },
                                t_sec: self.elapsed_s,
                                r: r as u8,
                                c: c as u8,
                                is_fly: if is_fly { 1.0 } else { 0.0 },
                                weight: if self.enemy_elite[p_idx] > 0.5 { 2.5 } else { 1.0 },
                            });
                        }
                    }
                    self.prev_spawn_enemy_active[p_idx] = true;
                } else {
                    self.prev_spawn_enemy_active[p_idx] = false;
                }
            }
        }
        self.baseline_frames = self.baseline_frames.saturating_add(1);
        self.has_prev_frame = true;

        // 5) 填充 V7 grid[1, 32, 10, 14]（恢复静态通道并覆写动态通道 7..25、29..31）
        self.batch.grid.fill(0.0);
        self.batch.grid[..7 * V7_TILES_PAD].copy_from_slice(&self.static_ch0_6);
        self.batch.grid[26 * V7_TILES_PAD..27 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_highland);
        self.batch.grid[27 * V7_TILES_PAD..28 * V7_TILES_PAD]
            .copy_from_slice(&self.static_is_start_fly);
        self.batch.grid[28 * V7_TILES_PAD..29 * V7_TILES_PAD]
            .copy_from_slice(&self.static_air_path);

        // 先根据已确认部署干员估算攻防覆盖场 atk_cov / heal_cov
        let mut slot_block_load = [0.0f32; V7_SQUAD_SLOTS];
        for k in 0..V7_SQUAD_SLOTS {
            let Some((r, c)) = self.deployed_slots_obs[k] else {
                continue;
            };
            let p_idx = (r as usize) * V7_GRID_W_PAD + (c as usize);
            let op = &self.squad_presets[k];
            // 默认朝右 (dir=1)，后续可由追踪朝向细化
            let dir_idx = 1usize;
            for &tk in &self.op_reach[k][p_idx][dir_idx].pad_keys {
                let ti = tk as usize;
                if op.is_heal_pure {
                    self.heal_cov[ti] += 0.5;
                } else {
                    self.atk_cov[ti] += 0.33;
                }
            }
            // 同格或相邻地面存在敌人时估算阻挡负载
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
        let hw_denom = (h + w).max(1) as f32;
        for r in 0..h {
            for c in 0..w {
                let p_idx = r * V7_GRID_W_PAD + c;
                if self.ally_present[p_idx] > 0.5 {
                    self.batch.grid[7 * V7_TILES_PAD + p_idx] = 1.0;
                    // ch8..11: 干员朝向 one-hot（默认 RIGHT=ch9）
                    self.batch.grid[9 * V7_TILES_PAD + p_idx] = 1.0;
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
                        && (self.ally_present[p_idx] > 0.5
                            || (c > 0 && self.ally_present[p_idx - 1] > 0.5)
                            || (c + 1 < w && self.ally_present[p_idx + 1] > 0.5))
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

        let deploy_limit = preset.deploy_limit as usize;
        let mut ready_manual_count = 0usize;

        for k in 0..V7_SQUAD_SLOTS {
            let op = &self.squad_presets[k];
            let tracked_tile = self.deployed_slots_obs[k];
            let deployed = tracked_tile.is_some();
            let ready = !deployed && dock_deployable[k];

            // 部署掩码：仅当卡槽亮起、费用足够且未达部署上限时放行合法空地格
            if ready && self.dp_est >= op.cost && deployed_count < deploy_limit {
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
            if let Some((tr, tc)) = tracked_tile {
                let p_idx = (tr as usize) * V7_GRID_W_PAD + (tc as usize);
                hp_r = self.ally_hp[p_idx].clamp(0.0, 1.0);
                sp_r = self.ally_sp[p_idx].clamp(0.0, 1.0);
                self.batch.mask_slot[3 * V7_SQUAD_SLOTS + k] = 1.0; // Retreat
                if op.is_manual && self.ally_skill_ready[p_idx] {
                    self.batch.mask_slot[1 * V7_SQUAD_SLOTS + k] = 1.0; // SkillOn
                    sp_r = 1.0;
                    ready_manual_count += 1;
                }
                // SkillOff 保守关闭（视觉难以单帧区分可关闭持续技，宁停不误关）
            }

            let s_base = k * V7_SQUAD_FEAT;
            self.batch.squad[s_base..s_base + OP_STATIC_DIM]
                .copy_from_slice(&self.static_squad_feats[k]);
            let d_off = s_base + OP_STATIC_DIM;
            self.batch.squad[d_off + 0] = if ready { 1.0 } else { 0.0 };
            self.batch.squad[d_off + 1] = if deployed { 1.0 } else { 0.0 };
            self.batch.squad[d_off + 2] = if !deployed && !ready { 1.0 } else { 0.0 };
            self.batch.squad[d_off + 3] = ((self.dp_est - op.cost) / 30.0).clamp(-1.0, 1.0);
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
        self.batch.glob.fill(0.0);
        self.batch.glob[0] = (self.dp_est / 99.0).clamp(0.0, 1.0);
        self.batch.glob[1] = preset.dp_rate_per_sec.clamp(0.0, 1.0);
        self.batch.glob[2] = 1.0; // life_ratio
        self.batch.glob[3] = 0.0; // kills_ratio
        self.batch.glob[4] = 0.0; // leaks_ratio
        self.batch.glob[5] = (self.elapsed_s / 300.0).clamp(0.0, 1.0);
        self.batch.glob[6] =
            deploy_limit.saturating_sub(deployed_count) as f32 / deploy_limit.max(1) as f32;
        self.batch.glob[7] = (active_enemies as f32 / 15.0).min(1.0);
        self.batch.glob[8] = (1.0 - self.elapsed_s / 180.0).clamp(0.0, 1.0);
        self.batch.glob[9] = deployed_count as f32 / V7_SQUAD_SLOTS as f32;
        self.batch.glob[10] = ready_manual_count as f32 / V7_SQUAD_SLOTS as f32;
        self.batch.glob[11] = (h * w) as f32 / V7_TILES_PAD as f32;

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
            self.batch.events[eb + 6] = 0.0;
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
                            let p_val = if op.can_hit_air {
                                self.static_ground_path[ti] + self.static_air_path[ti]
                            } else {
                                self.static_ground_path[ti]
                            };
                            if p_val > 0.0 {
                                uncov_urg += p_val
                                    * URGENCY_ETA.powf(self.static_dist_raw[ti])
                                    / (1.0 + self.atk_cov[ti]);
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
        Some(&self.batch)
    }
}

struct TileSample {
    mean_rgb: [f32; 3],
    cyan_hits: u8,
    yellow_hits: u8,
    red_hits: u8,
}

/// 5×5 像素采样单个地块，直接统计青蓝友方血条、黄/金技力条、红敌方血条与均值 RGB（零分配）。
#[inline]
fn sample_tile_5x5(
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
    let mut cyan_hits = 0u8;
    let mut yellow_hits = 0u8;
    let mut red_hits = 0u8;
    const N: usize = 5;

    for iy in 0..N {
        let py = (y0 + (iy * span_y + span_y / 2) / N).min(y1 - 1);
        let row_off = py * stride;
        for ix in 0..N {
            let px = (x0 + (ix * span_x + span_x / 2) / N).min(x1 - 1);
            let idx = row_off + px * 4;
            let r = rgba[idx] as f32 * (1.0 / 255.0);
            let g = rgba[idx + 1] as f32 * (1.0 / 255.0);
            let b = rgba[idx + 2] as f32 * (1.0 / 255.0);
            sum[0] += r;
            sum[1] += g;
            sum[2] += b;

            // 青蓝友方血条
            if b >= 0.62 && g >= 0.45 && r <= 0.42 && (b - r) >= 0.25 {
                cyan_hits = cyan_hits.saturating_add(1);
            }
            // 黄/金技力条与技能就绪图标
            if r >= 0.68 && g >= 0.60 && b <= 0.38 && (r - b) >= 0.30 {
                yellow_hits = yellow_hits.saturating_add(1);
            }
            // 红色敌方血条
            if r >= 0.68 && g <= 0.36 && b <= 0.36 && (r - g.max(b)) >= 0.30 {
                red_hits = red_hits.saturating_add(1);
            }
        }
    }

    let inv = 1.0 / (N * N) as f32;
    TileSample {
        mean_rgb: [sum[0] * inv, sum[1] * inv, sum[2] * inv],
        cyan_hits,
        yellow_hits,
        red_hits,
    }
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
            .update_from_frame(&frame, w, h, stride, &layout, &dock, 0.25, None, &[])
            .is_none());

        // 加载 1-7 预设
        let summary = est.load_stage_preset(&synthetic_1_7_json()).unwrap();
        assert_eq!(summary.format_label(), "1-7 (7x11)");

        // 先跑 1 帧建立投影表，再在屏幕上绘制亮卡槽 + 红血条敌人 + 青蓝/黄血条已部署友方
        let _ = est
            .update_from_frame(&frame, w, h, stride, &layout, &dock, 0.25, Some(22.0), &[])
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
        // 在高台格 (4, 6) 绘制黄色技力满槽（追踪槽位 2 已部署于此）
        paint_rect(
            &mut frame,
            w,
            h,
            stride,
            proj.tile_box(4, 6).unwrap(),
            [245, 220, 40, 255],
        );

        let mut tracked = [None; V7_SQUAD_SLOTS];
        tracked[2] = Some((4, 6));

        let batch = est
            .update_from_frame(&frame, w, h, stride, &layout, &dock, 0.25, Some(22.0), &tracked)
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

        // 4) 敌方红血条必须写入 (3, 7) 的 ground_enemy 通道与 Top-8 实体第 0 槽
        let foe_idx = 3 * V7_GRID_W_PAD + 7;
        assert!(batch.grid[15 * V7_TILES_PAD + foe_idx] > 0.0);
        assert_eq!(batch.entity_tiles[0], foe_idx as i16);
        assert_eq!(batch.entities[15], 1.0); // valid flag

        // 5) reset() 清理费用、时间与事件后依然保持合法静态网格
        est.reset();
        assert!((est.dp_est - 10.0).abs() < 1e-4);
        assert_eq!(est.elapsed_s, 0.0);
        assert_eq!(est.batch.grid[0], 1.0);
    }
}
