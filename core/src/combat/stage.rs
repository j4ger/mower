//! 关卡地形预设（`StagePreset`）、MIT 3D 透视相机投影（`CameraProjection`）与静态 BFS 距离场。
//!
//! 为什么把关卡拓扑与 3D 投影独立成纯 MIT 模块：
//! - 3D 透视矩阵（`matrix_p * matrix_x * T(-view)` + 宽窄屏 `adapter`）源自 MIT 协议的 `Arknights-Tile-Pos`，
//!   可按实际地块高度 `z = height * -0.4` 将 `(row, col)` 像素级投影至任意宽高比屏幕；
//! - V7 策略模型使用自下而上（`bottom_up`：`r=0` 为底行、`r=rows-1` 为顶行）行序，而屏幕像素与
//!   `Arknights-Tile-Pos` JSON 使用自上而下（`top_down`）行序，本模块提供显式互逆换算 `to_screen_row` /
//!   `from_screen_row`，确保规划器与幽灵覆层永不上下颠倒；
//! - 仅在关卡加载时预计算一次静态 BFS 距离场（`dist_to_goal` / `dist_to_spawn`）与通道掩码，
//!   4 FPS 推理热循环零重算、零堆分配。

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::combat::backend::{V11_PAIR_BIAS_CH, V7_GRID_H_PAD, V7_GRID_W_PAD, V7_TILES_PAD};
use crate::combat::geometry::{sanitize_norm, GridSpec, TileProjectionTable};
use crate::combat::types::{CombatError, NormRect};

/// 关卡行坐标原点约定。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowOrigin {
    /// `r = 0` 为棋盘视觉底行，`r = rows - 1` 为视觉顶行（V7 模型原生坐标系）。
    #[default]
    BottomUp,
    /// `r = 0` 为棋盘视觉顶行，`r = rows - 1` 为视觉底行（屏幕/TilePos JSON 坐标系）。
    TopDown,
}

/// 地块可部署类型。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuildableKind {
    #[default]
    None,
    Melee,
    Ranged,
    All,
}

impl BuildableKind {
    #[inline]
    pub fn allows_melee(self) -> bool {
        matches!(self, BuildableKind::Melee | BuildableKind::All)
    }

    #[inline]
    pub fn allows_ranged(self) -> bool {
        matches!(self, BuildableKind::Ranged | BuildableKind::All)
    }
}

/// 单个棋盘地块静态描述。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageTilePreset {
    pub row: u8,
    pub col: u8,
    /// `0` = 地面（`z = 0.0`），`1` = 高台（`z = -0.4`）。
    pub height: u8,
    pub buildable: BuildableKind,
    /// 标准地块键：`"tile_road"` / `"tile_wall"` / `"tile_floor"` / `"tile_forbidden"` /
    /// `"tile_start"` / `"tile_end"` / `"tile_flystart"`（亦兼容去掉 `tile_` 前缀的简写）。
    pub tile_key: String,
}

impl StageTilePreset {
    #[inline]
    pub fn is_start(&self) -> bool {
        self.tile_key == "tile_start" || self.tile_key == "start"
    }

    #[inline]
    pub fn is_end(&self) -> bool {
        self.tile_key == "tile_end" || self.tile_key == "end"
    }

    #[inline]
    pub fn is_fly_start(&self) -> bool {
        self.tile_key == "tile_flystart" || self.tile_key == "flystart"
    }

    #[inline]
    pub fn is_walkable_ground(&self) -> bool {
        if self.height > 0 {
            return false;
        }
        matches!(
            self.tile_key.as_str(),
            "tile_road" | "road" | "tile_start" | "start" | "tile_end" | "end" | "tile_floor" | "floor"
        ) || self.buildable.allows_melee()
    }
}

fn default_block_cnt() -> f32 {
    1.0
}
fn default_atk() -> f32 {
    500.0
}
fn default_def() -> f32 {
    200.0
}
fn default_max_hp() -> f32 {
    1800.0
}
fn default_bat() -> f32 {
    1.05
}
fn default_true() -> bool {
    true
}
fn default_skill_dps_mult() -> f32 {
    1.8
}
fn default_skill_uptime() -> f32 {
    0.35
}
fn default_skill_cost() -> f32 {
    25.0
}
fn default_skill_duration() -> f32 {
    20.0
}
fn default_melee_range() -> Vec<[i8; 2]> {
    vec![[0, 0], [1, 0]]
}

/// 编队槽位静态先验（严格映射至 V7 `squad[8, 37]` 前 26 维与 V11 `squad[8, 59]` 前 45 维静态特征及 4 向射程表）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SquadSlotPreset {
    pub role: String,
    pub cost: f32,
    pub is_melee: bool,
    pub is_ranged: bool,
    #[serde(default)]
    pub is_arts: bool,
    #[serde(default)]
    pub is_heal_pure: bool,
    #[serde(default)]
    pub is_vanguard: bool,
    #[serde(default)]
    pub is_fast_redeploy: bool,
    #[serde(default = "default_block_cnt")]
    pub block_cnt: f32,
    #[serde(default = "default_atk")]
    pub atk: f32,
    #[serde(default = "default_def")]
    pub def: f32,
    #[serde(default)]
    pub res: f32,
    #[serde(default = "default_max_hp")]
    pub max_hp: f32,
    #[serde(default = "default_bat")]
    pub base_attack_time: f32,
    #[serde(default = "default_true")]
    pub is_manual: bool,
    #[serde(default)]
    pub can_stop: bool,
    #[serde(default)]
    pub can_hit_air: bool,
    #[serde(default)]
    pub is_aoe: bool,
    #[serde(default)]
    pub drops_block_on_skill: bool,
    #[serde(default)]
    pub has_heal_skill_or_trait: bool,
    #[serde(default)]
    pub is_unhealable_or_self_sustain: bool,
    #[serde(default)]
    pub is_dp_generator: bool,
    #[serde(default = "default_skill_dps_mult")]
    pub skill_dps_mult: f32,
    #[serde(default = "default_skill_uptime")]
    pub skill_cycle_uptime: f32,
    #[serde(default)]
    pub skill_expands_range: bool,
    #[serde(default = "default_skill_cost")]
    pub skill_cost: f32,
    /// 面向 RIGHT (`dir = 1`) 时的攻击/治疗相对格点 `[dx, dy]`（`+dx` 向前、`+dy` 向上）。
    #[serde(default = "default_melee_range")]
    pub range_offsets: Vec<[i8; 2]>,
    // --- 以下为 V11-85M 扩展可选先验字段（全部 `#[serde(default)]`，100% 兼容既有关卡 JSON） ---
    #[serde(default)]
    pub init_sp: f32,
    #[serde(default = "default_skill_duration")]
    pub skill_duration: f32,
    #[serde(default)]
    pub is_forever: bool,
    #[serde(default)]
    pub is_auto: bool,
    #[serde(default = "default_true")]
    pub sp_type_time: bool,
    #[serde(default)]
    pub sp_type_attack: bool,
    #[serde(default)]
    pub sp_type_hurt: bool,
    #[serde(default)]
    pub is_ammo: bool,
    #[serde(default)]
    pub adds_def_or_block: bool,
    #[serde(default)]
    pub strictly_unhealable: bool,
    #[serde(default)]
    pub base_taunt: f32,
    #[serde(default)]
    pub has_self_shield_or_invuln: bool,
    /// 开启技能时的相对射程格点（面向 RIGHT）；缺省时按基础 `range_offsets` 回退。
    #[serde(default)]
    pub skill_range_offsets: Option<Vec<[i8; 2]>>,
    /// 技能是否覆盖全图（如全图支援/医疗/狙击）。
    #[serde(default)]
    pub skill_range_all: bool,
    // --- 以下为实机编队识别扩展可选字段（全部 `#[serde(default)]`，100% 兼容既有关卡 JSON） ---
    /// 干员唯一 ID（如 `"char_1020_reed2"`，用于编队识别与日志归因）。
    #[serde(default)]
    pub op_id: String,
    /// 干员中文名（如 `"苇草"`，用于幽灵覆层徽章展示）。
    #[serde(default)]
    pub name_zh: String,
    /// 编队界面预采集的立绘 64-bit dHash（供开局 `t=0` 二分图卡槽匹配）。
    #[serde(default)]
    pub portrait_dhash: Option<u64>,
    /// 编队界面预采集的立绘主色 RGB（用于同费干员如灰狼斑点 vs 粉毛安赛尔的零开销消歧）。
    #[serde(default)]
    pub portrait_rgb: Option<[u8; 3]>,
    /// 技能机制是否已由编队识别校验（未校验时连续 3 帧命中金色皇冠将允许安全兜底开启手动技能）。
    #[serde(default)]
    pub skill_verified: bool,
    /// 在编队页全部扫描到的干员（最多 12 人）中按费用降序排的真实先验位次 `0..11`（解决 12 选 8 时未入选高费卡占位偏移）。
    #[serde(default)]
    pub expected_dock_rank: Option<u8>,
    // --- 以下为 V12-88M 扩展 15 维原语特征字段（全部 `#[serde(default)]`，100% 兼容 V7/V11 既有关卡 JSON） ---
    #[serde(default)]
    pub is_true_damage: bool,
    #[serde(default)]
    pub is_elemental_damage: bool,
    #[serde(default)]
    pub has_stun: bool,
    #[serde(default)]
    pub has_slow_or_bind: bool,
    #[serde(default)]
    pub has_shift_push_pull: bool,
    #[serde(default)]
    pub has_def_res_shred: bool,
    #[serde(default)]
    pub has_ally_buff: bool,
    #[serde(default)]
    pub has_stealth_or_camo: bool,
    #[serde(default)]
    pub is_multi_target: bool,
    #[serde(default)]
    pub target_count: u8,
    #[serde(default)]
    pub has_summon_or_token: bool,
    #[serde(default)]
    pub has_dodge_or_dmg_reduct: bool,
    #[serde(default)]
    pub has_res_revive_or_undying: bool,
}

impl SquadSlotPreset {
    /// 归一化基础每秒输出/治疗量（与 `obs_encoder_v7/v11.mjs` 一致：`bat.max(0.4)` 且夹紧 `[0.0, 2.5]`）。
    #[inline]
    pub fn base_dps_norm(&self) -> f32 {
        let bat = self.base_attack_time.max(0.4);
        ((self.atk / bat) / 1000.0).clamp(0.0, 2.5)
    }

    /// 归一化基础嘲讽等级（`[-1, +2]` 线性映射至 `[0.0, 1.0]`，默认 `0.0 -> 0.33333334`）。
    #[inline]
    pub fn base_taunt_norm(&self) -> f32 {
        ((self.base_taunt + 1.0) / 3.0).clamp(0.0, 1.0)
    }

    /// 按 V7 训练契约编码 26 维静态干员特征（`obs_encoder_v7.mjs` `OP_STATIC_DIM = 26`）。
    pub fn to_v7_static_feats(&self) -> [f32; 26] {
        let dps_norm = self.base_dps_norm();
        let max_dx = self
            .range_offsets
            .iter()
            .map(|o| o[0].max(0) as f32)
            .fold(0.0f32, f32::max);
        let range_len = self.range_offsets.len().max(1) as f32;

        [
            (self.cost / 35.0).clamp(0.0, 2.0),                     // 0: cost
            if self.is_melee { 1.0 } else { 0.0 },                  // 1: is_melee
            if self.is_ranged { 1.0 } else { 0.0 },                 // 2: is_ranged
            if self.is_arts { 1.0 } else { 0.0 },                   // 3: is_arts
            if self.is_heal_pure { 1.0 } else { 0.0 },              // 4: is_heal_pure
            if self.is_vanguard { 1.0 } else { 0.0 },               // 5: is_vanguard
            if self.is_fast_redeploy { 1.0 } else { 0.0 },          // 6: is_fast_redeploy
            (self.block_cnt / 3.0).clamp(0.0, 2.0),                 // 7: block_cnt / 3
            (self.atk / 1000.0).clamp(0.0, 3.0),                    // 8: atk / 1000
            (self.def / 1000.0).clamp(0.0, 3.0),                    // 9: def / 1000
            (self.res / 50.0).clamp(0.0, 2.0),                      // 10: res / 50
            (range_len / 12.0).min(1.5),                            // 11: range_len / 12
            if self.is_manual { 1.0 } else { 0.0 },                 // 12: is_manual
            if self.can_stop { 1.0 } else { 0.0 },                  // 13: can_stop
            (self.max_hp / 4000.0).clamp(0.0, 2.5),                 // 14: max_hp / 4000
            dps_norm,                                               // 15: dps_norm
            if self.can_hit_air { 1.0 } else { 0.0 },               // 16: can_hit_air
            if self.is_aoe { 1.0 } else { 0.0 },                    // 17: is_aoe
            if self.drops_block_on_skill { 1.0 } else { 0.0 },      // 18: drops_block_on_skill
            if self.has_heal_skill_or_trait { 1.0 } else { 0.0 },   // 19: has_heal_skill_or_trait
            if self.is_unhealable_or_self_sustain { 1.0 } else { 0.0 }, // 20: self_sustain
            if self.is_dp_generator { 1.0 } else { 0.0 },           // 21: is_dp_generator
            (self.skill_dps_mult.clamp(1.0, 5.0) / 5.0),            // 22: skill_dps_mult_est
            self.skill_cycle_uptime.clamp(0.0, 1.0),                // 23: skill_cycle_uptime
            (max_dx / 5.0).min(1.5),                                // 24: range_depth_norm
            if self.skill_expands_range { 1.0 } else { 0.0 },       // 25: skill_expands_range
        ]
    }

    /// 按 V11-85M 契约编码 45 维静态干员特征（前 26 维与 V7 逐位一致，`[26..45]` 编码技力/射程几何/嘲讽/自保）。
    pub fn to_v11_static_feats(&self) -> [f32; 45] {
        let mut out = [0.0f32; 45];
        out[..26].copy_from_slice(&self.to_v7_static_feats());

        let (min_dx, max_dx, min_dy, max_dy) = if self.range_offsets.is_empty() {
            (0i8, 0i8, 0i8, 0i8)
        } else {
            let mut min_x = i8::MAX;
            let mut max_x = i8::MIN;
            let mut min_y = i8::MAX;
            let mut max_y = i8::MIN;
            for &[dx, dy] in &self.range_offsets {
                min_x = min_x.min(dx);
                max_x = max_x.max(dx);
                min_y = min_y.min(dy);
                max_y = max_y.max(dy);
            }
            (min_x, max_x, min_y, max_y)
        };

        let non_empty_skill_range = self
            .skill_range_offsets
            .as_deref()
            .filter(|sr| !sr.is_empty());

        let range_delta_norm = if self.skill_range_all {
            2.0
        } else if let Some(sr) = non_empty_skill_range {
            ((sr.len() as f32 - self.range_offsets.len() as f32) / 12.0).clamp(-1.0, 2.0)
        } else if self.skill_expands_range {
            // 与 V11 训练契约对齐：缺省未展开技能格表时按 +1 格 / 12.0 估算，避免旧硬编码 0.5 虚高 6 倍
            1.0 / 12.0
        } else {
            0.0
        };

        let range_shrink = if !self.skill_range_all
            && non_empty_skill_range.is_some_and(|sr| sr.len() < self.range_offsets.len())
        {
            1.0
        } else {
            0.0
        };

        out[26] = (self.skill_cost / 50.0).clamp(0.0, 2.0);
        out[27] = (self.init_sp / self.skill_cost.max(1.0)).clamp(0.0, 1.0);
        out[28] = if self.is_forever {
            1.5
        } else {
            (self.skill_duration.max(0.0) / 40.0).clamp(0.0, 2.0)
        };
        out[29] = if self.is_forever { 1.0 } else { 0.0 };
        out[30] = if self.is_auto { 1.0 } else { 0.0 };
        out[31] = if !self.is_manual && !self.is_auto { 1.0 } else { 0.0 };
        out[32] = if self.sp_type_time { 1.0 } else { 0.0 };
        out[33] = if self.sp_type_attack { 1.0 } else { 0.0 };
        out[34] = if self.sp_type_hurt { 1.0 } else { 0.0 };
        out[35] = if self.is_ammo { 1.0 } else { 0.0 };
        out[36] = range_delta_norm;
        out[37] = if self.adds_def_or_block { 1.0 } else { 0.0 };
        out[38] = (((max_dy as i32 - min_dy as i32).max(0)) as f32 / 5.0).clamp(0.0, 1.5);
        out[39] = (((-(min_dx as i32)).max(0)) as f32 / 3.0).clamp(0.0, 1.5);
        out[40] = if max_dx >= 3 && (max_dy as i32 - min_dy as i32) <= 0 {
            1.0
        } else {
            0.0
        };
        out[41] = range_shrink;
        out[42] = if self.strictly_unhealable { 1.0 } else { 0.0 };
        out[43] = self.base_taunt_norm();
        out[44] = if self.has_self_shield_or_invuln { 1.0 } else { 0.0 };

        out
    }

    /// 按 V12-88M 契约编码 60 维静态干员特征（前 45 维与 V11 逐位一致，`[45..60]` 编码真伤/元素/控制/多目标/召唤/免死原语）。
    pub fn to_v12_static_feats(&self) -> [f32; 60] {
        let mut out = [0.0f32; 60];
        out[..45].copy_from_slice(&self.to_v11_static_feats());
        out[45] = if self.is_true_damage { 1.0 } else { 0.0 };
        out[46] = if self.is_elemental_damage { 1.0 } else { 0.0 };
        out[47] = if self.has_stun { 1.0 } else { 0.0 };
        out[48] = if self.has_slow_or_bind { 1.0 } else { 0.0 };
        out[49] = if self.has_shift_push_pull { 1.0 } else { 0.0 };
        out[50] = if self.has_def_res_shred { 1.0 } else { 0.0 };
        out[51] = if self.has_ally_buff { 1.0 } else { 0.0 };
        out[52] = if self.has_stealth_or_camo { 1.0 } else { 0.0 };
        out[53] = if self.is_multi_target || self.is_aoe || self.target_count >= 2 {
            1.0
        } else {
            0.0
        };
        out[54] = ((self.target_count.max(1) - 1) as f32 / 5.0).clamp(0.0, 1.0);
        out[55] = if self.skill_range_all { 1.0 } else { 0.0 };
        out[56] = if self.has_summon_or_token { 1.0 } else { 0.0 };
        out[57] = if self.has_dodge_or_dmg_reduct { 1.0 } else { 0.0 };
        out[58] = if self.has_res_revive_or_undying { 1.0 } else { 0.0 };
        out[59] = (self.range_offsets.len().max(1) as f32 / 24.0).clamp(0.0, 1.0);
        out
    }

    /// 按 V12-88M 契约编码 `[2, 9, 11]`（198 字节 `u8`）干员相对射程栅格（原点 `x=3, y=4`，`dx ∈ -3..=7, dy ∈ -4..=4`）。
    ///
    /// - `ch=0`：基础 `range_offsets`（空时回退 `[[0, 0]]`）；
    /// - `ch=1`：`skill_range_all` 时全填 `1`；否则若提供非空 `skill_range_offsets` 则按其填充；否则复制 `ch=0`。
    pub fn to_v12_range_grid(&self) -> [u8; 198] {
        const H: usize = 9;
        const W: usize = 11;
        const PLANE: usize = H * W;
        const ORIGIN_X: i32 = 3;
        const ORIGIN_Y: i32 = 4;

        let mut grid = [0u8; 2 * PLANE];
        let mut paint = |ch: usize, offsets: &[[i8; 2]]| {
            let base = ch * PLANE;
            for &[dx, dy] in offsets {
                let gx = dx as i32 + ORIGIN_X;
                let gy = dy as i32 + ORIGIN_Y;
                if (0..W as i32).contains(&gx) && (0..H as i32).contains(&gy) {
                    grid[base + (gy as usize) * W + (gx as usize)] = 1;
                }
            }
        };

        if self.range_offsets.is_empty() {
            paint(0, &[[0, 0]]);
        } else {
            paint(0, &self.range_offsets);
        }

        if self.skill_range_all {
            grid[PLANE..2 * PLANE].fill(1);
        } else if let Some(sr) = self.skill_range_offsets.as_deref().filter(|s| !s.is_empty()) {
            paint(1, sr);
        } else {
            let (ch0, ch1) = grid.split_at_mut(PLANE);
            ch1.copy_from_slice(ch0);
        }

        grid
    }

    /// 8 槽位通用标准编队先验（先锋/狙击/术师/近卫/重装/医疗/辅助/特种），当预设未显式提供时兜底。
    pub fn standard_8op_defaults() -> Vec<Self> {
        vec![
            Self {
                role: "vanguard".into(),
                cost: 10.0,
                is_melee: true,
                is_ranged: false,
                is_arts: false,
                is_heal_pure: false,
                is_vanguard: true,
                is_fast_redeploy: false,
                block_cnt: 2.0,
                atk: 520.0,
                def: 340.0,
                res: 0.0,
                max_hp: 1900.0,
                base_attack_time: 1.05,
                is_manual: true,
                can_stop: false,
                can_hit_air: false,
                is_aoe: false,
                drops_block_on_skill: false,
                has_heal_skill_or_trait: false,
                is_unhealable_or_self_sustain: false,
                is_dp_generator: true,
                skill_dps_mult: 1.5,
                skill_cycle_uptime: 0.25,
                skill_expands_range: false,
                skill_cost: 22.0,
                range_offsets: vec![[0, 0], [1, 0]],
                init_sp: 0.0,
                skill_duration: 20.0,
                is_forever: false,
                is_auto: false,
                sp_type_time: true,
                sp_type_attack: false,
                sp_type_hurt: false,
                is_ammo: false,
                adds_def_or_block: false,
                strictly_unhealable: false,
                base_taunt: 0.0,
                has_self_shield_or_invuln: false,
                skill_range_offsets: None,
                skill_range_all: false,
                op_id: String::new(),
                name_zh: String::new(),
                portrait_dhash: None,
                portrait_rgb: None,
                skill_verified: false,
                expected_dock_rank: None,
                is_true_damage: false,
                is_elemental_damage: false,
                has_stun: false,
                has_slow_or_bind: false,
                has_shift_push_pull: false,
                has_def_res_shred: false,
                has_ally_buff: false,
                has_stealth_or_camo: false,
                is_multi_target: false,
                target_count: 0,
                has_summon_or_token: false,
                has_dodge_or_dmg_reduct: false,
                has_res_revive_or_undying: false,
            },
            Self {
                role: "sniper".into(),
                cost: 13.0,
                is_melee: false,
                is_ranged: true,
                is_arts: false,
                is_heal_pure: false,
                is_vanguard: false,
                is_fast_redeploy: false,
                block_cnt: 1.0,
                atk: 620.0,
                def: 150.0,
                res: 0.0,
                max_hp: 1550.0,
                base_attack_time: 1.0,
                is_manual: true,
                can_stop: false,
                can_hit_air: true,
                is_aoe: false,
                drops_block_on_skill: false,
                has_heal_skill_or_trait: false,
                is_unhealable_or_self_sustain: false,
                is_dp_generator: false,
                skill_dps_mult: 2.4,
                skill_cycle_uptime: 0.38,
                skill_expands_range: false,
                skill_cost: 30.0,
                range_offsets: vec![
                    [0, -1], [0, 0], [0, 1],
                    [1, -1], [1, 0], [1, 1],
                    [2, -1], [2, 0], [2, 1],
                    [3, -1], [3, 0], [3, 1],
                ],
                init_sp: 0.0,
                skill_duration: 20.0,
                is_forever: false,
                is_auto: false,
                sp_type_time: true,
                sp_type_attack: false,
                sp_type_hurt: false,
                is_ammo: false,
                adds_def_or_block: false,
                strictly_unhealable: false,
                base_taunt: 0.0,
                has_self_shield_or_invuln: false,
                skill_range_offsets: None,
                skill_range_all: false,
                op_id: String::new(),
                name_zh: String::new(),
                portrait_dhash: None,
                portrait_rgb: None,
                skill_verified: false,
                expected_dock_rank: None,
                is_true_damage: false,
                is_elemental_damage: false,
                has_stun: false,
                has_slow_or_bind: false,
                has_shift_push_pull: false,
                has_def_res_shred: false,
                has_ally_buff: false,
                has_stealth_or_camo: false,
                is_multi_target: false,
                target_count: 0,
                has_summon_or_token: false,
                has_dodge_or_dmg_reduct: false,
                has_res_revive_or_undying: false,
            },
            Self {
                role: "caster".into(),
                cost: 20.0,
                is_melee: false,
                is_ranged: true,
                is_arts: true,
                is_heal_pure: false,
                is_vanguard: false,
                is_fast_redeploy: false,
                block_cnt: 1.0,
                atk: 710.0,
                def: 130.0,
                res: 20.0,
                max_hp: 1650.0,
                base_attack_time: 1.6,
                is_manual: true,
                can_stop: false,
                can_hit_air: true,
                is_aoe: true,
                drops_block_on_skill: false,
                has_heal_skill_or_trait: false,
                is_unhealable_or_self_sustain: false,
                is_dp_generator: false,
                skill_dps_mult: 2.8,
                skill_cycle_uptime: 0.32,
                skill_expands_range: false,
                skill_cost: 35.0,
                range_offsets: vec![
                    [0, -1], [0, 0], [0, 1],
                    [1, -1], [1, 0], [1, 1],
                    [2, -1], [2, 0], [2, 1],
                    [3, 0],
                ],
                init_sp: 0.0,
                skill_duration: 20.0,
                is_forever: false,
                is_auto: false,
                sp_type_time: true,
                sp_type_attack: false,
                sp_type_hurt: false,
                is_ammo: false,
                adds_def_or_block: false,
                strictly_unhealable: false,
                base_taunt: 0.0,
                has_self_shield_or_invuln: false,
                skill_range_offsets: None,
                skill_range_all: false,
                op_id: String::new(),
                name_zh: String::new(),
                portrait_dhash: None,
                portrait_rgb: None,
                skill_verified: false,
                expected_dock_rank: None,
                is_true_damage: false,
                is_elemental_damage: false,
                has_stun: false,
                has_slow_or_bind: false,
                has_shift_push_pull: false,
                has_def_res_shred: false,
                has_ally_buff: false,
                has_stealth_or_camo: false,
                is_multi_target: false,
                target_count: 0,
                has_summon_or_token: false,
                has_dodge_or_dmg_reduct: false,
                has_res_revive_or_undying: false,
            },
            Self {
                role: "guard".into(),
                cost: 18.0,
                is_melee: true,
                is_ranged: false,
                is_arts: false,
                is_heal_pure: false,
                is_vanguard: false,
                is_fast_redeploy: false,
                block_cnt: 2.0,
                atk: 780.0,
                def: 390.0,
                res: 10.0,
                max_hp: 2650.0,
                base_attack_time: 1.3,
                is_manual: true,
                can_stop: false,
                can_hit_air: true,
                is_aoe: true,
                drops_block_on_skill: false,
                has_heal_skill_or_trait: false,
                is_unhealable_or_self_sustain: false,
                is_dp_generator: false,
                skill_dps_mult: 3.0,
                skill_cycle_uptime: 0.35,
                skill_expands_range: true,
                skill_cost: 35.0,
                range_offsets: vec![[0, 0], [1, 0], [2, 0], [1, -1], [1, 1]],
                init_sp: 0.0,
                skill_duration: 20.0,
                is_forever: false,
                is_auto: false,
                sp_type_time: true,
                sp_type_attack: false,
                sp_type_hurt: false,
                is_ammo: false,
                adds_def_or_block: false,
                strictly_unhealable: false,
                base_taunt: 0.0,
                has_self_shield_or_invuln: false,
                skill_range_offsets: None,
                skill_range_all: false,
                op_id: String::new(),
                name_zh: String::new(),
                portrait_dhash: None,
                portrait_rgb: None,
                skill_verified: false,
                expected_dock_rank: None,
                is_true_damage: false,
                is_elemental_damage: false,
                has_stun: false,
                has_slow_or_bind: false,
                has_shift_push_pull: false,
                has_def_res_shred: false,
                has_ally_buff: false,
                has_stealth_or_camo: false,
                is_multi_target: false,
                target_count: 0,
                has_summon_or_token: false,
                has_dodge_or_dmg_reduct: false,
                has_res_revive_or_undying: false,
            },
            Self {
                role: "defender".into(),
                cost: 21.0,
                is_melee: true,
                is_ranged: false,
                is_arts: false,
                is_heal_pure: false,
                is_vanguard: false,
                is_fast_redeploy: false,
                block_cnt: 3.0,
                atk: 460.0,
                def: 680.0,
                res: 10.0,
                max_hp: 3300.0,
                base_attack_time: 1.2,
                is_manual: true,
                can_stop: false,
                can_hit_air: false,
                is_aoe: false,
                drops_block_on_skill: false,
                has_heal_skill_or_trait: true,
                is_unhealable_or_self_sustain: false,
                is_dp_generator: false,
                skill_dps_mult: 1.4,
                skill_cycle_uptime: 0.40,
                skill_expands_range: false,
                skill_cost: 30.0,
                range_offsets: vec![[0, 0]],
                init_sp: 0.0,
                skill_duration: 20.0,
                is_forever: false,
                is_auto: false,
                sp_type_time: true,
                sp_type_attack: false,
                sp_type_hurt: false,
                is_ammo: false,
                adds_def_or_block: true,
                strictly_unhealable: false,
                base_taunt: 0.0,
                has_self_shield_or_invuln: false,
                skill_range_offsets: None,
                skill_range_all: false,
                op_id: String::new(),
                name_zh: String::new(),
                portrait_dhash: None,
                portrait_rgb: None,
                skill_verified: false,
                expected_dock_rank: None,
                is_true_damage: false,
                is_elemental_damage: false,
                has_stun: false,
                has_slow_or_bind: false,
                has_shift_push_pull: false,
                has_def_res_shred: false,
                has_ally_buff: false,
                has_stealth_or_camo: false,
                is_multi_target: false,
                target_count: 0,
                has_summon_or_token: false,
                has_dodge_or_dmg_reduct: false,
                has_res_revive_or_undying: false,
            },
            Self {
                role: "medic".into(),
                cost: 18.0,
                is_melee: false,
                is_ranged: true,
                is_arts: false,
                is_heal_pure: true,
                is_vanguard: false,
                is_fast_redeploy: false,
                block_cnt: 1.0,
                atk: 540.0,
                def: 150.0,
                res: 0.0,
                max_hp: 1550.0,
                base_attack_time: 2.85,
                is_manual: true,
                can_stop: false,
                can_hit_air: false,
                is_aoe: false,
                drops_block_on_skill: false,
                has_heal_skill_or_trait: true,
                is_unhealable_or_self_sustain: false,
                is_dp_generator: false,
                skill_dps_mult: 1.8,
                skill_cycle_uptime: 0.35,
                skill_expands_range: false,
                skill_cost: 35.0,
                range_offsets: vec![
                    [0, -1], [0, 0], [0, 1],
                    [1, -1], [1, 0], [1, 1],
                    [2, -1], [2, 0], [2, 1],
                    [3, -1], [3, 0], [3, 1],
                ],
                init_sp: 0.0,
                skill_duration: 20.0,
                is_forever: false,
                is_auto: false,
                sp_type_time: true,
                sp_type_attack: false,
                sp_type_hurt: false,
                is_ammo: false,
                adds_def_or_block: false,
                strictly_unhealable: false,
                base_taunt: 0.0,
                has_self_shield_or_invuln: false,
                skill_range_offsets: None,
                skill_range_all: false,
                op_id: String::new(),
                name_zh: String::new(),
                portrait_dhash: None,
                portrait_rgb: None,
                skill_verified: false,
                expected_dock_rank: None,
                is_true_damage: false,
                is_elemental_damage: false,
                has_stun: false,
                has_slow_or_bind: false,
                has_shift_push_pull: false,
                has_def_res_shred: false,
                has_ally_buff: false,
                has_stealth_or_camo: false,
                is_multi_target: false,
                target_count: 0,
                has_summon_or_token: false,
                has_dodge_or_dmg_reduct: false,
                has_res_revive_or_undying: false,
            },
            Self {
                role: "supporter".into(),
                cost: 15.0,
                is_melee: false,
                is_ranged: true,
                is_arts: true,
                is_heal_pure: false,
                is_vanguard: false,
                is_fast_redeploy: false,
                block_cnt: 1.0,
                atk: 560.0,
                def: 130.0,
                res: 25.0,
                max_hp: 1480.0,
                base_attack_time: 1.9,
                is_manual: true,
                can_stop: false,
                can_hit_air: true,
                is_aoe: false,
                drops_block_on_skill: false,
                has_heal_skill_or_trait: false,
                is_unhealable_or_self_sustain: false,
                is_dp_generator: false,
                skill_dps_mult: 2.0,
                skill_cycle_uptime: 0.30,
                skill_expands_range: false,
                skill_cost: 30.0,
                range_offsets: vec![
                    [0, -1], [0, 0], [0, 1],
                    [1, -1], [1, 0], [1, 1],
                    [2, -1], [2, 0], [2, 1],
                    [3, 0],
                ],
                init_sp: 0.0,
                skill_duration: 20.0,
                is_forever: false,
                is_auto: false,
                sp_type_time: true,
                sp_type_attack: false,
                sp_type_hurt: false,
                is_ammo: false,
                adds_def_or_block: false,
                strictly_unhealable: false,
                base_taunt: 0.0,
                has_self_shield_or_invuln: false,
                skill_range_offsets: None,
                skill_range_all: false,
                op_id: String::new(),
                name_zh: String::new(),
                portrait_dhash: None,
                portrait_rgb: None,
                skill_verified: false,
                expected_dock_rank: None,
                is_true_damage: false,
                is_elemental_damage: false,
                has_stun: false,
                has_slow_or_bind: false,
                has_shift_push_pull: false,
                has_def_res_shred: false,
                has_ally_buff: false,
                has_stealth_or_camo: false,
                is_multi_target: false,
                target_count: 0,
                has_summon_or_token: false,
                has_dodge_or_dmg_reduct: false,
                has_res_revive_or_undying: false,
            },
            Self {
                role: "specialist".into(),
                cost: 8.0,
                is_melee: true,
                is_ranged: false,
                is_arts: false,
                is_heal_pure: false,
                is_vanguard: false,
                is_fast_redeploy: true,
                block_cnt: 1.0,
                atk: 610.0,
                def: 360.0,
                res: 10.0,
                max_hp: 1750.0,
                base_attack_time: 0.93,
                is_manual: true,
                can_stop: false,
                can_hit_air: false,
                is_aoe: false,
                drops_block_on_skill: false,
                has_heal_skill_or_trait: false,
                is_unhealable_or_self_sustain: false,
                is_dp_generator: false,
                skill_dps_mult: 2.2,
                skill_cycle_uptime: 0.45,
                skill_expands_range: false,
                skill_cost: 15.0,
                range_offsets: vec![[0, 0], [1, 0]],
                init_sp: 0.0,
                skill_duration: 20.0,
                is_forever: false,
                is_auto: false,
                sp_type_time: true,
                sp_type_attack: false,
                sp_type_hurt: false,
                is_ammo: false,
                adds_def_or_block: false,
                strictly_unhealable: false,
                base_taunt: 0.0,
                has_self_shield_or_invuln: false,
                skill_range_offsets: None,
                skill_range_all: false,
                op_id: String::new(),
                name_zh: String::new(),
                portrait_dhash: None,
                portrait_rgb: None,
                skill_verified: false,
                expected_dock_rank: None,
                is_true_damage: false,
                is_elemental_damage: false,
                has_stun: false,
                has_slow_or_bind: false,
                has_shift_push_pull: false,
                has_def_res_shred: false,
                has_ally_buff: false,
                has_stealth_or_camo: false,
                is_multi_target: false,
                target_count: 0,
                has_summon_or_token: false,
                has_dodge_or_dmg_reduct: false,
                has_res_revive_or_undying: false,
            },
        ]
    }
}

/// MIT 关卡配置预设（由 `android/app/src/main/assets/combat/stages/*.json` 加载）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StagePreset {
    pub schema_version: u32,
    pub stage_code: String,
    pub rows: u8,
    pub cols: u8,
    #[serde(default)]
    pub row_origin: RowOrigin,
    pub view: [f32; 3],
    pub view_side: [f32; 3],
    pub initial_dp: f32,
    pub dp_rate_per_sec: f32,
    pub deploy_limit: u8,
    pub life_points: u8,
    pub tiles: Vec<StageTilePreset>,
    #[serde(default)]
    pub squad_defaults: Vec<SquadSlotPreset>,
    /// 可选 V11(8D) / V12(16D) 关卡情报预览（映射到 V11 `glob[19..27]` 或 V12 `glob[20..36]`）；
    /// 缺省或不足 16 维时由关卡拓扑自动派生补全。
    #[serde(default)]
    pub stage_preview: Option<Vec<f32>>,
    /// 可选 V11 关卡平均敌人物防先验（归一化至 `def/1000`，缺省 `0.25`）。
    #[serde(default)]
    pub avg_def_norm: Option<f32>,
    /// 可选 V11 关卡平均敌人法抗先验（归一化至 `res/100`，缺省 `0.10`）。
    #[serde(default)]
    pub avg_res_norm: Option<f32>,
    /// 可选 V13 稀疏 6 通道路线情报 `[p_idx, c0..c5]`（量化比例 `1/127`，`p_idx = r_v7 * 14 + c`）；
    /// 缺省或为空时自动由静态 BFS 路径与关卡统计派生 `coarseBfsRouteIntel6Ch` 兜底，100% 兼容旧版关卡 JSON。
    #[serde(default, alias = "route_intel", skip_serializing_if = "Vec::is_empty")]
    pub ri: Vec<[u16; 7]>,
}

/// 关卡加载成功后的精简摘要（用于遥测与 UniFFI 返回值）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageSummary {
    pub stage_code: String,
    pub rows: u8,
    pub cols: u8,
}

impl StageSummary {
    pub fn format_label(&self) -> String {
        format!("{} ({}x{})", self.stage_code, self.rows, self.cols)
    }
}

impl StagePreset {
    /// 从 JSON 解析并执行严格完整性校验。
    pub fn from_json(json: &str) -> Result<Self, CombatError> {
        let preset: Self = serde_json::from_str(json)
            .map_err(|e| CombatError::InvalidConfig(format!("解析 StagePreset JSON 失败: {e}")))?;
        preset.validate()?;
        Ok(preset)
    }

    pub fn summary(&self) -> StageSummary {
        StageSummary {
            stage_code: self.stage_code.clone(),
            rows: self.rows,
            cols: self.cols,
        }
    }

    /// 返回归一化敌人平均物防先验（缺省 `0.25`，用于 V11 `visionCoarse` 对齐）。
    #[inline]
    pub fn avg_def_norm_or_default(&self) -> f32 {
        self.avg_def_norm
            .filter(|v| v.is_finite())
            .unwrap_or(0.25)
            .clamp(0.0, 2.0)
    }

    /// 返回归一化敌人平均法抗先验（缺省 `0.10`，夹紧 `[0.0, 1.0]`，用于 V11 `visionCoarse` 对齐）。
    #[inline]
    pub fn avg_res_norm_or_default(&self) -> f32 {
        self.avg_res_norm
            .filter(|v| v.is_finite())
            .unwrap_or(0.10)
            .clamp(0.0, 1.0)
    }

    /// 校验维度、相机参数、费用参数与地块表完整性，防止异常预设污染投影或张量索引。
    pub fn validate(&self) -> Result<(), CombatError> {
        if self.schema_version == 0 {
            return Err(CombatError::InvalidConfig(
                "StagePreset.schema_version 必须 >= 1".into(),
            ));
        }
        if self.stage_code.trim().is_empty() {
            return Err(CombatError::InvalidConfig(
                "StagePreset.stage_code 不能为空".into(),
            ));
        }
        if self.rows == 0
            || self.cols == 0
            || self.rows as usize > V7_GRID_H_PAD
            || self.cols as usize > V7_GRID_W_PAD
        {
            return Err(CombatError::InvalidConfig(format!(
                "StagePreset 网格尺寸({}x{}) 超出 V7 上限 ({}x{})",
                self.rows, self.cols, V7_GRID_H_PAD, V7_GRID_W_PAD
            )));
        }
        if self.view.iter().any(|v| !v.is_finite()) || self.view_side.iter().any(|v| !v.is_finite())
        {
            return Err(CombatError::InvalidConfig(
                "StagePreset.view / view_side 包含非有限浮点".into(),
            ));
        }
        if !self.initial_dp.is_finite()
            || !(0.0..=99.0).contains(&self.initial_dp)
            || !self.dp_rate_per_sec.is_finite()
            || !(0.0..=10.0).contains(&self.dp_rate_per_sec)
        {
            return Err(CombatError::InvalidConfig(
                "StagePreset.initial_dp 或 dp_rate_per_sec 超出合理范围".into(),
            ));
        }
        if self.deploy_limit == 0 || self.life_points == 0 {
            return Err(CombatError::InvalidConfig(
                "StagePreset.deploy_limit 与 life_points 必须 >= 1".into(),
            ));
        }
        if self.tiles.is_empty() {
            return Err(CombatError::InvalidConfig(
                "StagePreset.tiles 不能为空".into(),
            ));
        }
        for t in &self.tiles {
            if t.row >= self.rows || t.col >= self.cols {
                return Err(CombatError::InvalidConfig(format!(
                    "StagePreset 地块坐标 ({}, {}) 超出 {}x{}",
                    t.row, t.col, self.rows, self.cols
                )));
            }
        }
        for op in &self.squad_defaults {
            let nums = [
                op.cost,
                op.block_cnt,
                op.atk,
                op.def,
                op.res,
                op.max_hp,
                op.base_attack_time,
                op.skill_dps_mult,
                op.skill_cycle_uptime,
                op.skill_cost,
                op.init_sp,
                op.skill_duration,
                op.base_taunt,
            ];
            if nums.iter().any(|v| !v.is_finite()) {
                return Err(CombatError::InvalidConfig(format!(
                    "StagePreset 槽位 '{}' 包含非有限浮点参数",
                    op.role
                )));
            }
        }
        if let Some(ref prev) = self.stage_preview {
            if prev.iter().any(|v| !v.is_finite()) {
                return Err(CombatError::InvalidConfig(
                    "StagePreset.stage_preview 包含非有限浮点".into(),
                ));
            }
        }
        if let Some(v) = self.avg_def_norm {
            if !v.is_finite() {
                return Err(CombatError::InvalidConfig(
                    "StagePreset.avg_def_norm 包含非有限浮点".into(),
                ));
            }
        }
        if let Some(v) = self.avg_res_norm {
            if !v.is_finite() {
                return Err(CombatError::InvalidConfig(
                    "StagePreset.avg_res_norm 包含非有限浮点".into(),
                ));
            }
        }
        Ok(())
    }

    /// 将关卡逻辑行号 `r` 转换为视觉自上而下行号（`0` = 屏幕顶行，`rows - 1` = 屏幕底行）。
    #[inline]
    pub fn to_screen_row(&self, r: u8) -> Option<u8> {
        if r >= self.rows {
            return None;
        }
        Some(match self.row_origin {
            RowOrigin::BottomUp => (self.rows - 1) - r,
            RowOrigin::TopDown => r,
        })
    }

    /// 将视觉自上而下行号转换回关卡逻辑行号（与 `to_screen_row` 互逆）。
    #[inline]
    pub fn from_screen_row(&self, screen_row: u8) -> Option<u8> {
        self.to_screen_row(screen_row)
    }

    /// 将关卡逻辑行号转换为 V7 原生自下而上行号（`0` = 视觉底行，`rows - 1` = 视觉顶行）。
    #[inline]
    pub fn to_v7_row(&self, r: u8) -> Option<u8> {
        if r >= self.rows {
            return None;
        }
        Some(match self.row_origin {
            RowOrigin::BottomUp => r,
            RowOrigin::TopDown => (self.rows - 1) - r,
        })
    }

    /// 将 V7 原生自下而上行号转换回关卡逻辑行号。
    #[inline]
    pub fn from_v7_row(&self, v7_row: u8) -> Option<u8> {
        self.to_v7_row(v7_row)
    }

    /// 预计算静态地形网格（统一整理至 V7 自下而上行序）、BFS `dist_to_goal`/`dist_to_spawn` 与路径掩码。
    pub fn precompute_static_fields(&self) -> StageStaticFields {
        let rows = self.rows as usize;
        let cols = self.cols as usize;
        let n = rows * cols;

        let mut tiles_v7: Vec<StageTilePreset> = (0..n)
            .map(|idx| StageTilePreset {
                row: (idx / cols) as u8,
                col: (idx % cols) as u8,
                height: 0,
                buildable: BuildableKind::None,
                tile_key: "tile_forbidden".to_string(),
            })
            .collect();

        let mut start_cells: Vec<(usize, usize)> = Vec::new();
        let mut end_cells: Vec<(usize, usize)> = Vec::new();
        let mut fly_starts: Vec<(usize, usize)> = Vec::new();

        for t in &self.tiles {
            if let Some(vr) = self.to_v7_row(t.row) {
                let r = vr as usize;
                let c = t.col as usize;
                let mut norm_t = t.clone();
                norm_t.row = vr;
                if norm_t.is_start() {
                    start_cells.push((r, c));
                }
                if norm_t.is_end() {
                    end_cells.push((r, c));
                }
                if norm_t.is_fly_start() {
                    fly_starts.push((r, c));
                }
                tiles_v7[r * cols + c] = norm_t;
            }
        }

        let walkable: Vec<bool> = tiles_v7.iter().map(StageTilePreset::is_walkable_ground).collect();

        // 1) 多源 BFS 计算全图到蓝门（goal）与红门（spawn）的地面最短步行距离
        let bfs_goal = multi_source_bfs(rows, cols, &end_cells, &walkable);
        let bfs_spawn = multi_source_bfs(rows, cols, &start_cells, &walkable);

        let mut dist_to_goal = vec![0.0f32; n];
        let mut dist_to_spawn = vec![0.0f32; n];
        let mut max_goal_dist = 1.0f32;

        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let dg = bfs_goal[idx].map(|d| d as f32).unwrap_or_else(|| {
                    if end_cells.is_empty() {
                        0.0
                    } else {
                        end_cells
                            .iter()
                            .map(|&(gr, gc)| (r.abs_diff(gr) + c.abs_diff(gc)) as f32)
                            .fold(f32::INFINITY, f32::min)
                    }
                });
                let ds = bfs_spawn[idx].map(|d| d as f32).unwrap_or_else(|| {
                    if start_cells.is_empty() {
                        0.0
                    } else {
                        start_cells
                            .iter()
                            .map(|&(sr, sc)| (r.abs_diff(sr) + c.abs_diff(sc)) as f32)
                            .fold(f32::INFINITY, f32::min)
                    }
                });
                dist_to_goal[idx] = dg;
                dist_to_spawn[idx] = ds;
                if dg > max_goal_dist {
                    max_goal_dist = dg;
                }
            }
        }

        let dist_field: Vec<f32> = dist_to_goal.iter().map(|&d| d / max_goal_dist).collect();

        // 2) 由 BFS 最短路径走廊推导地面路径热力图 ground_path_mask ∈ [0.0, 1.5]
        let min_start_to_end = start_cells
            .iter()
            .filter_map(|&(sr, sc)| bfs_goal[sr * cols + sc])
            .min()
            .unwrap_or(rows + cols);

        let mut ground_path_mask = vec![0.0f32; n];
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                if !walkable[idx] {
                    continue;
                }
                let weight = match (bfs_spawn[idx], bfs_goal[idx]) {
                    (Some(ds), Some(dg)) => {
                        let slack = (ds + dg).saturating_sub(min_start_to_end);
                        if slack <= 1 {
                            1.30
                        } else if slack <= 3 {
                            1.05
                        } else {
                            0.80
                        }
                    }
                    (Some(_), None) | (None, Some(_)) => 0.65,
                    (None, None) => 0.35,
                };
                ground_path_mask[idx] = weight;
            }
        }

        // 3) 空中走廊掩码（从每个 tile_flystart 直线光栅至最近 tile_end）
        let mut air_path_mask = vec![0.0f32; n];
        if !fly_starts.is_empty() && !end_cells.is_empty() {
            for &(fr, fc) in &fly_starts {
                let &(er, ec) = end_cells
                    .iter()
                    .min_by_key(|&&(gr, gc)| fr.abs_diff(gr) + fc.abs_diff(gc))
                    .unwrap();
                let dr = er as f32 - fr as f32;
                let dc = ec as f32 - fc as f32;
                let steps = (dr.hypot(dc) * 3.0).ceil().max(1.0) as usize;
                for s in 0..=steps {
                    let t = s as f32 / steps as f32;
                    let rr = (fr as f32 + dr * t).round().clamp(0.0, (rows - 1) as f32) as usize;
                    let cc = (fc as f32 + dc * t).round().clamp(0.0, (cols - 1) as f32) as usize;
                    let idx = rr * cols + cc;
                    air_path_mask[idx] = (air_path_mask[idx] + 0.9).min(1.5);
                }
            }
        }

        // 4) V11 咽喉要道掩码：地面路径格中 4 邻域可行走邻居 <= 2 的狭窄关口保留其路径权重
        let mut choke_mask = vec![0.0f32; n];
        const FOUR_DIRS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                if ground_path_mask[idx] <= 0.0 {
                    continue;
                }
                let mut walk_nbrs = 0usize;
                for (dr, dc) in FOUR_DIRS {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr >= 0
                        && nr < rows as isize
                        && nc >= 0
                        && nc < cols as isize
                        && walkable[(nr as usize) * cols + (nc as usize)]
                    {
                        walk_nbrs += 1;
                    }
                }
                if walk_nbrs <= 2 {
                    choke_mask[idx] = ground_path_mask[idx];
                }
            }
        }

        // 5) V11 Clean-room BFS 路线 DAG 4 通道成对几何偏置 pair_bias_pad [140, 140, 4]
        //    （padding 格严格保持 0.0，避免跨图注意力泄漏至无效边界）
        let pair_bias_pad = build_pair_bias_pad(
            rows,
            cols,
            &tiles_v7,
            &walkable,
            &start_cells,
            &bfs_goal,
            &dist_to_goal,
            &ground_path_mask,
        );

        // 6) V11 8 维 / V12 16 维关卡情报预览（映射到 V11 glob[19..27] 与 V12 glob[20..36]）
        let stage_preview_v12 = self.to_v12_stage_preview();
        let stage_preview: [f32; 8] = std::array::from_fn(|i| stage_preview_v12[i]);

        // 7) V13 6 通道静态路线情报（`grid[38..44]`）：有显式 `ri` 时按 `1/127` 解码，否则回退 `coarseBfsRouteIntel6Ch`
        let (decoded_ri, has_explicit_route_intel) =
            decode_sparse_route_intel_6ch(&self.ri, rows, cols);
        let static_route_intel = if has_explicit_route_intel {
            decoded_ri
        } else {
            build_coarse_bfs_route_intel_6ch(
                rows,
                cols,
                &ground_path_mask,
                &air_path_mask,
                &stage_preview_v12,
            )
        };

        StageStaticFields {
            rows: self.rows,
            cols: self.cols,
            tiles_v7,
            dist_to_goal,
            dist_to_spawn,
            dist_field,
            ground_path_mask,
            air_path_mask,
            choke_mask,
            pair_bias_pad,
            stage_preview,
            stage_preview_v12,
            static_route_intel,
            has_explicit_route_intel,
        }
    }

    /// 构造 V12 16 维关卡情报预览（兼容缺省、8D JSON 与 16D JSON；不足 16 维时自动按地形与费用先验派生 `[8..16]`）。
    pub fn to_v12_stage_preview(&self) -> [f32; 16] {
        let rows = self.rows as usize;
        let cols = self.cols as usize;
        let has_fly = self.tiles.iter().any(StageTilePreset::is_fly_start);

        let default_8 = [
            0.5,
            if has_fly { 0.25 } else { 0.0 },
            0.15,
            0.10,
            0.10,
            (self.life_points as f32 / 20.0).clamp(0.0, 2.0),
            self.dp_rate_per_sec.clamp(0.0, 2.0),
            ((rows * cols) as f32 / 140.0).clamp(0.0, 2.0),
        ];

        let mut out = [0.0f32; 16];
        if let Some(ref prev) = self.stage_preview {
            for i in 0..8 {
                out[i] = prev
                    .get(i)
                    .copied()
                    .filter(|v| v.is_finite())
                    .map(|v| v.clamp(0.0, 2.0))
                    .unwrap_or(default_8[i]);
            }
            if prev.len() >= 16 {
                for i in 8..16 {
                    out[i] = prev[i].clamp(0.0, 2.0);
                }
                return out;
            }
        } else {
            out[..8].copy_from_slice(&default_8);
        }

        let mut n_melee = 0usize;
        let mut n_ranged = 0usize;
        let mut has_hazard_tile = false;
        for t in &self.tiles {
            if t.buildable.allows_melee() {
                n_melee += 1;
            }
            if t.buildable.allows_ranged() {
                n_ranged += 1;
            }
            let k = t.tile_key.as_str();
            if k.contains("hole")
                || k.contains("volcano")
                || k.contains("lava")
                || k.contains("poison")
                || k.contains("ice")
                || k.contains("smog")
                || k.contains("corrosion")
                || k.contains("hazard")
            {
                has_hazard_tile = true;
            }
        }

        out[8] = (n_melee as f32 / 40.0).clamp(0.0, 1.0);
        out[9] = (n_ranged as f32 / 30.0).clamp(0.0, 1.0);
        out[10] = n_ranged as f32 / (n_melee + n_ranged).max(1) as f32;
        out[11] = 0.15;
        out[12] = (self.initial_dp / 30.0).clamp(0.0, 1.0);
        out[13] = (self.dp_rate_per_sec / 2.0).clamp(0.0, 1.0);
        out[14] = if has_hazard_tile { 1.0 } else { 0.0 };
        out[15] = (self.deploy_limit as f32 / 12.0).clamp(0.0, 1.0);
        out
    }

    /// 根据本关卡的 16:9 相机投影外接四角生成兜底 `GridSpec`（保留精确行列数与近似梯形）。
    pub fn fallback_grid_spec(&self) -> GridSpec {
        let proj = CameraProjection::new(1920, 1080, self.view, self.view_side);
        let half_w = (self.cols as f64 - 1.0) * 0.5;
        let half_h = (self.rows as f64 - 1.0) * 0.5;
        let project_corner = |wx: f64, wy: f64| -> Option<(f32, f32)> {
            let (nx, ny) = proj.project_world_unclamped(wx, wy, 0.0, false, [0.0; 3])?;
            Some((nx.clamp(0.02, 0.98), ny.clamp(0.02, 0.98)))
        };

        if let (Some((tlx, tly)), Some((trx, try_)), Some((blx, bly)), Some((brx, bry))) = (
            project_corner(-half_w - 0.5, half_h + 0.5),
            project_corner(half_w + 0.5, half_h + 0.5),
            project_corner(-half_w - 0.5, -half_h - 0.5),
            project_corner(half_w + 0.5, -half_h - 0.5),
        ) {
            let candidate = GridSpec {
                rows: self.rows,
                cols: self.cols,
                top_left_x: tlx,
                top_left_y: tly,
                top_right_x: trx,
                top_right_y: try_,
                bottom_left_x: blx,
                bottom_left_y: bly,
                bottom_right_x: brx,
                bottom_right_y: bry,
            };
            if candidate.validate().is_ok() {
                return candidate;
            }
        }
        GridSpec::with_dimensions(self.rows, self.cols)
    }
}

/// 关卡预计算的静态 V7/V11 地形与 BFS 场（统一按 V7 `bottom_up` `r_v7 * cols + c` 索引）。
#[derive(Clone, Debug)]
pub struct StageStaticFields {
    pub rows: u8,
    pub cols: u8,
    pub tiles_v7: Vec<StageTilePreset>,
    pub dist_to_goal: Vec<f32>,
    pub dist_to_spawn: Vec<f32>,
    pub dist_field: Vec<f32>,
    pub ground_path_mask: Vec<f32>,
    pub air_path_mask: Vec<f32>,
    /// V11 咽喉关口掩码（`rows * cols`）。
    pub choke_mask: Vec<f32>,
    /// V11 静态 4 通道成对地形注意偏置（固定 `140 * 140 * 4`，加载关卡时一次性预计算）。
    pub pair_bias_pad: Vec<f32>,
    /// V11 8 维关卡情报预览（映射到 `glob[19..27]`）。
    pub stage_preview: [f32; 8],
    /// V12 16 维关卡情报预览（映射到 `glob[20..36]`）。
    pub stage_preview_v12: [f32; 16],
    /// V13 6 通道静态路线情报（`[6, 10, 14]`，映射到 `grid[38..44]`，加载关卡时一次性预计算）。
    pub static_route_intel: [f32; 6 * V7_TILES_PAD],
    /// 是否来自显式稀疏 `ri`（`false` 表示由静态 BFS 路径与关卡预览派生 `coarseBfsRouteIntel6Ch`）。
    pub has_explicit_route_intel: bool,
}

/// 将 V13 紧凑稀疏路线情报 `[[p_idx, c0..c5], ...]` 解码为 `[6, 10, 14]` 浮点平面（乘以 `1.0 / 127.0`）。
///
/// 严格对齐 `obs_encoder_v13.mjs:942-959`：`p_idx = r_v7 * 14 + c`（自下而上行序），自动过滤越界或落在关卡外围 padding 区的条目。
pub fn decode_sparse_route_intel_6ch(
    ri: &[[u16; 7]],
    rows: usize,
    cols: usize,
) -> ([f32; 6 * V7_TILES_PAD], bool) {
    let mut out = [0.0f32; 6 * V7_TILES_PAD];
    let mut has_any = false;
    const INV_127: f32 = 1.0 / 127.0;
    for rec in ri {
        let p_idx = rec[0] as usize;
        if p_idx >= V7_TILES_PAD {
            continue;
        }
        let r = p_idx / V7_GRID_W_PAD;
        let c = p_idx % V7_GRID_W_PAD;
        if r >= rows || c >= cols {
            continue;
        }
        for ch in 0..6 {
            let v = (rec[ch + 1] as f32) * INV_127;
            if v > 0.0 {
                has_any = true;
            }
            out[ch * V7_TILES_PAD + p_idx] = v;
        }
    }
    (out, has_any)
}

/// 无显式 `route_intel` 时按 V13 净室契约（`obs_encoder_v13.mjs:1273-1290`）由静态 BFS 路径与 16D 关卡预览派生 6 通道路线情报。
pub fn build_coarse_bfs_route_intel_6ch(
    rows: usize,
    cols: usize,
    ground_path_mask: &[f32],
    air_path_mask: &[f32],
    stage_preview_v12: &[f32; 16],
) -> [f32; 6 * V7_TILES_PAD] {
    let mut out = [0.0f32; 6 * V7_TILES_PAD];
    let high_def_ratio = stage_preview_v12[2].clamp(0.0, 1.0);
    let high_res_ratio = stage_preview_v12[3].clamp(0.0, 1.0);
    let elite_boss_ratio = stage_preview_v12[4].clamp(0.0, 1.0);
    let ranged_enemy_ratio = stage_preview_v12[11].clamp(0.0, 1.0);

    for r in 0..rows.min(V7_GRID_H_PAD) {
        for c in 0..cols.min(V7_GRID_W_PAD) {
            let s_idx = r * cols + c;
            let p_idx = r * V7_GRID_W_PAD + c;
            let g_m = ground_path_mask.get(s_idx).copied().unwrap_or(0.0);
            let a_m = air_path_mask.get(s_idx).copied().unwrap_or(0.0);
            let any_path = if g_m > 0.0 || a_m > 0.0 { 1.0 } else { 0.0 };
            out[0 * V7_TILES_PAD + p_idx] = (g_m + a_m).min(2.0);
            out[1 * V7_TILES_PAD + p_idx] = any_path * high_def_ratio;
            out[2 * V7_TILES_PAD + p_idx] = any_path * high_res_ratio;
            out[3 * V7_TILES_PAD + p_idx] = a_m.min(2.0);
            out[4 * V7_TILES_PAD + p_idx] = any_path * ranged_enemy_ratio;
            out[5 * V7_TILES_PAD + p_idx] = any_path * elite_boss_ratio;
        }
    }
    out
}

/// 障碍物（路障）位图变化时懒重算的动态 BFS 与路径/咽喉/成对注意力偏置场。
#[derive(Clone, Debug)]
pub struct DynamicBfsFields {
    pub walkable: Vec<bool>,
    pub dist_to_goal: Vec<f32>,
    pub dist_field: Vec<f32>,
    pub ground_path_mask: Vec<f32>,
    pub choke_mask: Vec<f32>,
    pub pair_bias_pad: Vec<f32>,
}

/// 检查 `10×14` 填充格点 `p_idx = r * 14 + c` 在 192-bit 路障位图 `[u64; 3]` 中是否置位。
#[inline]
pub fn is_tile_in_bitmask(mask: &[u64; 3], p_idx: usize) -> bool {
    if p_idx >= V7_TILES_PAD {
        return false;
    }
    (mask[p_idx / 64] & (1u64 << (p_idx % 64))) != 0
}

impl StageStaticFields {
    /// 基于动态路障位图（按 `p_idx = r_v7 * 14 + c` 索引，支持最多 140 格）重算 BFS 距离、路径热力、咽喉掩码与 `pair_bias`。
    ///
    /// 为什么采用位图变更时才调用的懒重算：
    /// 障碍物放置/摧毁在一局战斗中仅发生极少数次；平时 4 FPS 热循环直接零开销复用既有缓存，
    /// 一旦 CombatVision `ch5` 经 2-of-3 防抖确认路障变化，即刻引导策略模型沿新改道路线布防。
    pub fn recompute_bfs_with_roadblocks(&self, blocked_mask: &[u64; 3]) -> DynamicBfsFields {
        let rows = self.rows as usize;
        let cols = self.cols as usize;
        let n = rows * cols;

        let mut start_cells = Vec::new();
        let mut end_cells = Vec::new();
        let mut walkable = vec![false; n];
        for r in 0..rows {
            for c in 0..cols {
                let s_idx = r * cols + c;
                let p_idx = r * V7_GRID_W_PAD + c;
                let t = &self.tiles_v7[s_idx];
                if t.is_start() {
                    start_cells.push((r, c));
                }
                if t.is_end() {
                    end_cells.push((r, c));
                }
                // 纵深防御：红门/蓝门永不可被路障位图切断，防止 BFS 与路线 DAG pair_bias 全图失联
                walkable[s_idx] = t.is_walkable_ground()
                    && (t.is_start() || t.is_end() || !is_tile_in_bitmask(blocked_mask, p_idx));
            }
        }

        let bfs_goal = multi_source_bfs(rows, cols, &end_cells, &walkable);
        let bfs_spawn = multi_source_bfs(rows, cols, &start_cells, &walkable);

        let mut dist_to_goal = vec![0.0f32; n];
        let mut max_goal_dist = 1.0f32;
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let dg = bfs_goal[idx].map(|d| d as f32).unwrap_or_else(|| {
                    if end_cells.is_empty() {
                        0.0
                    } else {
                        end_cells
                            .iter()
                            .map(|&(gr, gc)| (r.abs_diff(gr) + c.abs_diff(gc)) as f32)
                            .fold(f32::INFINITY, f32::min)
                    }
                });
                dist_to_goal[idx] = dg;
                if dg > max_goal_dist {
                    max_goal_dist = dg;
                }
            }
        }
        let dist_field: Vec<f32> = dist_to_goal.iter().map(|&d| d / max_goal_dist).collect();

        let min_start_to_end = start_cells
            .iter()
            .filter_map(|&(sr, sc)| bfs_goal[sr * cols + sc])
            .min()
            .unwrap_or(rows + cols);

        let mut ground_path_mask = vec![0.0f32; n];
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                if !walkable[idx] {
                    continue;
                }
                let weight = match (bfs_spawn[idx], bfs_goal[idx]) {
                    (Some(ds), Some(dg)) => {
                        let slack = (ds + dg).saturating_sub(min_start_to_end);
                        if slack <= 1 {
                            1.30
                        } else if slack <= 3 {
                            1.05
                        } else {
                            0.80
                        }
                    }
                    (Some(_), None) | (None, Some(_)) => 0.65,
                    (None, None) => 0.35,
                };
                ground_path_mask[idx] = weight;
            }
        }

        let mut choke_mask = vec![0.0f32; n];
        const FOUR_DIRS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                if ground_path_mask[idx] <= 0.0 {
                    continue;
                }
                let mut walk_nbrs = 0usize;
                for (dr, dc) in FOUR_DIRS {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr >= 0
                        && nr < rows as isize
                        && nc >= 0
                        && nc < cols as isize
                        && walkable[(nr as usize) * cols + (nc as usize)]
                    {
                        walk_nbrs += 1;
                    }
                }
                if walk_nbrs <= 2 {
                    choke_mask[idx] = ground_path_mask[idx];
                }
            }
        }

        let pair_bias_pad = build_pair_bias_pad(
            rows,
            cols,
            &self.tiles_v7,
            &walkable,
            &start_cells,
            &bfs_goal,
            &dist_to_goal,
            &ground_path_mask,
        );

        DynamicBfsFields {
            walkable,
            dist_to_goal,
            dist_field,
            ground_path_mask,
            choke_mask,
            pair_bias_pad,
        }
    }
}

/// 基于静态地形 BFS 构建 V11 4 通道成对注意力偏置 `[140, 140, 4]`：
/// - `ch0`: 同路线上下游有向进度 `tanh((pos[j] - pos[i]) / 6.0)`（上游近红门 -> 下游近蓝门为正，严格反对称）
/// - `ch1`: 同路线连通指示 `{0.0, 1.0}`（共享至少一条红门->蓝门最短走廊）
/// - `ch2`: 地面可行走 1 跳 (`1.0`) / 2 跳 (`0.5`) 局部邻接
/// - `ch3`: 高台远程格覆盖地面路径格 `+1.0` / 反向 `-1.0` / 其余 `0.0`
/// 所有越出 `0..rows × 0..cols` 的 padding 格对严格保持 `0.0`。
#[allow(clippy::too_many_arguments)]
fn build_pair_bias_pad(
    rows: usize,
    cols: usize,
    tiles_v7: &[StageTilePreset],
    walkable: &[bool],
    start_cells: &[(usize, usize)],
    bfs_goal: &[Option<usize>],
    dist_to_goal: &[f32],
    ground_path_mask: &[f32],
) -> Vec<f32> {
    let n = rows * cols;
    let mut out = vec![0.0f32; V7_TILES_PAD * V7_TILES_PAD * V11_PAIR_BIAS_CH];

    // 1) 为每个红门计算归属路线位掩码（按最多 63 条红门位图记录哪些格点共享最短走廊；
    //    若某些可达蓝门的地面走廊与红门隔断，则归入第 63 位蓝门连通回退路线，保证 ch0/ch1 仍具拓扑意义）
    let mut route_mask = vec![0u64; n];
    for (s_idx, &(sr, sc)) in start_cells.iter().take(63).enumerate() {
        let bit = 1u64 << s_idx;
        let bfs_s = multi_source_bfs(rows, cols, &[(sr, sc)], walkable);
        let min_len = bfs_goal[sr * cols + sc];
        for idx in 0..n {
            if !walkable[idx] {
                continue;
            }
            if let (Some(ds), Some(dg)) = (bfs_s[idx], bfs_goal[idx]) {
                let on_corridor = match min_len {
                    Some(ml) => (ds + dg).saturating_sub(ml) <= 3,
                    None => true,
                };
                if on_corridor {
                    route_mask[idx] |= bit;
                }
            }
        }
    }
    const FALLBACK_GOAL_ROUTE_BIT: u64 = 1u64 << 63;
    for idx in 0..n {
        if walkable[idx] && route_mask[idx] == 0 && bfs_goal[idx].is_some() {
            route_mask[idx] = FALLBACK_GOAL_ROUTE_BIT;
        }
    }

    // 2) 预计算每个可行走格的 1 跳 / 2 跳步行距离（局部 2 层 BFS，全图仅数百次操作）
    const FOUR_DIRS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    let mut hop_adj = vec![0.0f32; n * n];
    for r in 0..rows {
        for c in 0..cols {
            let src = r * cols + c;
            if !walkable[src] {
                continue;
            }
            let mut ring1 = Vec::with_capacity(4);
            for (dr, dc) in FOUR_DIRS {
                let nr = r as isize + dr;
                let nc = c as isize + dc;
                if nr >= 0 && nr < rows as isize && nc >= 0 && nc < cols as isize {
                    let dst = (nr as usize) * cols + (nc as usize);
                    if walkable[dst] {
                        hop_adj[src * n + dst] = 1.0;
                        ring1.push((nr as usize, nc as usize));
                    }
                }
            }
            for (r1, c1) in ring1 {
                for (dr, dc) in FOUR_DIRS {
                    let nr = r1 as isize + dr;
                    let nc = c1 as isize + dc;
                    if nr >= 0 && nr < rows as isize && nc >= 0 && nc < cols as isize {
                        let dst = (nr as usize) * cols + (nc as usize);
                        if dst != src && walkable[dst] && hop_adj[src * n + dst] == 0.0 {
                            hop_adj[src * n + dst] = 0.5;
                        }
                    }
                }
            }
        }
    }

    // 对齐 route_dag_v9.py:221-229：所有允许远程部署的格（含 BuildableKind::All 地面兼远程格）
    // 均可覆盖 3×1 / 1×3 轴向与 2×2 对角范围内的地面路径格；双方互覆时按反对称抵消为 0.0。
    let is_ranged_tile = |idx: usize| tiles_v7[idx].buildable.allows_ranged();
    let is_road = |idx: usize| ground_path_mask[idx] > 0.0;
    let in_ranged_footprint = |r1: usize, c1: usize, r2: usize, c2: usize| -> bool {
        let dr = r1.abs_diff(r2);
        let dc = c1.abs_diff(c2);
        (dr <= 3 && dc <= 1) || (dc <= 3 && dr <= 1) || (dr <= 2 && dc <= 2)
    };

    // 3) 写入 10×14 画布内有效格对 (ti, tj) 的 4 通道偏置
    for ri in 0..rows {
        for ci in 0..cols {
            let i = ri * cols + ci;
            let ti = ri * V7_GRID_W_PAD + ci;
            let i_ranged = is_ranged_tile(i);
            let i_road = is_road(i);
            let i_route = route_mask[i];

            for rj in 0..rows {
                for cj in 0..cols {
                    let j = rj * cols + cj;
                    let tj = rj * V7_GRID_W_PAD + cj;
                    let base = (ti * V7_TILES_PAD + tj) * V11_PAIR_BIAS_CH;

                    let same_route = (i_route & route_mask[j]) != 0;
                    if same_route {
                        // 上游格 dist_to_goal 更大、下游格更小，因此 pos[j] - pos[i] = dist[i] - dist[j] > 0
                        out[base + 0] = ((dist_to_goal[i] - dist_to_goal[j]) / 6.0).tanh();
                        out[base + 1] = 1.0;
                    }
                    out[base + 2] = hop_adj[i * n + j];
                    if i != j {
                        let i_covers_j = i_ranged && is_road(j) && in_ranged_footprint(ri, ci, rj, cj);
                        let j_covers_i = is_ranged_tile(j) && i_road && in_ranged_footprint(rj, cj, ri, ci);
                        if i_covers_j && !j_covers_i {
                            out[base + 3] = 1.0;
                        } else if j_covers_i && !i_covers_j {
                            out[base + 3] = -1.0;
                        }
                    }
                }
            }
        }
    }

    out
}

fn multi_source_bfs(
    rows: usize,
    cols: usize,
    sources: &[(usize, usize)],
    walkable: &[bool],
) -> Vec<Option<usize>> {
    let mut dist = vec![None; rows * cols];
    let mut queue = VecDeque::new();
    for &(sr, sc) in sources {
        if sr < rows && sc < cols {
            let idx = sr * cols + sc;
            if dist[idx].is_none() {
                dist[idx] = Some(0);
                queue.push_back((sr, sc));
            }
        }
    }
    const DIRS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    while let Some((r, c)) = queue.pop_front() {
        let d = dist[r * cols + c].unwrap();
        for (dr, dc) in DIRS {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr < 0 || nr >= rows as isize || nc < 0 || nc >= cols as isize {
                continue;
            }
            let (nr, nc) = (nr as usize, nc as usize);
            let nidx = nr * cols + nc;
            if walkable[nidx] && dist[nidx].is_none() {
                dist[nidx] = Some(d + 1);
                queue.push_back((nr, nc));
            }
        }
    }
    dist
}

/// MIT `Arknights-Tile-Pos` 4×4 透视相机投影器。
///
/// 数学公式与 `Arknights-Tile-Pos`（MIT License）逐项一致：
/// `MVP = matrix_p * matrix_x * [matrix_y if side] * T(-(view + offset + adapter))`
/// 其中宽窄屏自适应 `adapter` 仅在 `ratio = H/W >= 9/16` 时线性插值至 `3/4`（`dy=-1.4t, dz=-2.8t`）。
#[derive(Clone, Copy, Debug)]
pub struct CameraProjection {
    pub screen_width: u32,
    pub screen_height: u32,
    pub view: [f32; 3],
    pub view_side: [f32; 3],
    matrix_p: [[f64; 4]; 4],
    matrix_x: [[f64; 4]; 4],
    matrix_y: [[f64; 4]; 4],
    adapter_y: f64,
    adapter_z: f64,
}

impl CameraProjection {
    pub fn new(screen_width: u32, screen_height: u32, view: [f32; 3], view_side: [f32; 3]) -> Self {
        let ratio = if screen_width > 0 {
            screen_height as f64 / screen_width as f64
        } else {
            9.0 / 16.0
        };
        let tan20 = (20.0_f64.to_radians()).tan();
        let matrix_p = [
            [ratio / tan20, 0.0, 0.0, 0.0],
            [0.0, 1.0 / tan20, 0.0, 0.0],
            [
                0.0,
                0.0,
                -(1000.0 + 0.3) / (1000.0 - 0.3),
                -(1000.0 * 0.3 * 2.0) / (1000.0 - 0.3),
            ],
            [0.0, 0.0, -1.0, 0.0],
        ];
        let cos30 = (30.0_f64.to_radians()).cos();
        let sin30 = (30.0_f64.to_radians()).sin();
        let matrix_x = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, cos30, -sin30, 0.0],
            [0.0, -sin30, -cos30, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let cos10 = (10.0_f64.to_radians()).cos();
        let sin10 = (10.0_f64.to_radians()).sin();
        let matrix_y = [
            [cos10, 0.0, sin10, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-sin10, 0.0, cos10, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];

        const FROM_RATIO: f64 = 9.0 / 16.0;
        const TO_RATIO: f64 = 3.0 / 4.0;
        let (adapter_y, adapter_z) = if ratio < FROM_RATIO - 1e-5 {
            (0.0, 0.0)
        } else {
            let t = (ratio - FROM_RATIO) / (TO_RATIO - FROM_RATIO);
            (-1.4 * t, -2.8 * t)
        };

        Self {
            screen_width,
            screen_height,
            view,
            view_side,
            matrix_p,
            matrix_x,
            matrix_y,
            adapter_y,
            adapter_z,
        }
    }

    /// 构造 4×4 世界到裁剪空间矩阵。
    pub fn world_to_clip_matrix(&self, side: bool, offset: [f64; 3]) -> [[f64; 4]; 4] {
        let base = if side { self.view_side } else { self.view };
        let x = base[0] as f64 + offset[0];
        let y = base[1] as f64 + offset[1] + self.adapter_y;
        let z = base[2] as f64 + offset[2] + self.adapter_z;
        let raw = [
            [1.0, 0.0, 0.0, -x],
            [0.0, 1.0, 0.0, -y],
            [0.0, 0.0, 1.0, -z],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let mv = if side {
            mat4_mul(self.matrix_x, mat4_mul(self.matrix_y, raw))
        } else {
            mat4_mul(self.matrix_x, raw)
        };
        mat4_mul(self.matrix_p, mv)
    }

    /// 将世界坐标 `(wx, wy, wz)` 投影为未截断的归一化屏幕坐标 `(nx, ny)`（`ny=0` 在顶部）。
    pub fn project_world_unclamped(
        &self,
        wx: f64,
        wy: f64,
        wz: f64,
        side: bool,
        offset: [f64; 3],
    ) -> Option<(f32, f32)> {
        let mvp = self.world_to_clip_matrix(side, offset);
        let [cx, cy, _, cw] = mat4_mul_vec4(mvp, [wx, wy, wz, 1.0]);
        if !cx.is_finite() || !cy.is_finite() || !cw.is_finite() || cw.abs() < 1e-9 {
            return None;
        }
        let nx = ((1.0 + cx / cw) * 0.5) as f32;
        let ny = ((1.0 - cy / cw) * 0.5) as f32;
        if nx.is_finite() && ny.is_finite() {
            Some((nx, ny))
        } else {
            None
        }
    }

    /// 投影世界坐标并严格校验落在 `[0.0, 1.0]` 内。
    pub fn project_world(
        &self,
        wx: f64,
        wy: f64,
        wz: f64,
        side: bool,
        offset: [f64; 3],
    ) -> Option<(f32, f32)> {
        let (nx, ny) = self.project_world_unclamped(wx, wy, wz, side, offset)?;
        sanitize_norm(nx, ny)
    }

    /// 将给定视觉自上而下行号 `screen_row` 与列号 `col`（高度 `height`）投影为归一化中心与外接矩形。
    pub fn project_screen_tile(
        &self,
        rows: u8,
        cols: u8,
        screen_row: u8,
        col: u8,
        height: u8,
    ) -> (Option<(f32, f32)>, Option<NormRect>) {
        if screen_row >= rows || col >= cols {
            return (None, None);
        }
        let wx = col as f64 - (cols as f64 - 1.0) * 0.5;
        let wy = (rows as f64 - 1.0) * 0.5 - screen_row as f64;
        let wz = (height as f64) * -0.4;

        let center = self.project_world(wx, wy, wz, false, [0.0; 3]);
        // 仅当中心点位于屏幕内时才生成外接采样框，并将可能微幅贴边的角点收束至 [0.0, 1.0]
        let rect = if center.is_some() {
            let corners = [
                (wx - 0.48, wy - 0.48),
                (wx + 0.48, wy - 0.48),
                (wx + 0.48, wy + 0.48),
                (wx - 0.48, wy + 0.48),
            ];
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut ok = true;
            for (cx, cy) in corners {
                if let Some((nx, ny)) = self.project_world_unclamped(cx, cy, wz, false, [0.0; 3]) {
                    let sx = nx.clamp(0.0, 1.0);
                    let sy = ny.clamp(0.0, 1.0);
                    min_x = min_x.min(sx);
                    min_y = min_y.min(sy);
                    max_x = max_x.max(sx);
                    max_y = max_y.max(sy);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && min_x < max_x && min_y < max_y {
                Some(NormRect {
                    x0: min_x,
                    y0: min_y,
                    x1: max_x,
                    y1: max_y,
                })
            } else {
                None
            }
        } else {
            None
        };
        (center, rect)
    }

    /// 投影选中干员侧视角（`view_side` + 10° `matrix_y` 偏转相机）下的格点中心。
    pub fn project_screen_tile_side(
        &self,
        rows: u8,
        cols: u8,
        screen_row: u8,
        col: u8,
        height: u8,
    ) -> Option<(f32, f32)> {
        if screen_row >= rows || col >= cols {
            return None;
        }
        let wx = col as f64 - (cols as f64 - 1.0) * 0.5;
        let wy = (rows as f64 - 1.0) * 0.5 - screen_row as f64;
        let wz = (height as f64) * -0.4;
        self.project_world(wx, wy, wz, true, [0.0; 3])
    }

    /// 为指定关卡预计算全部地块的精确 3D 投影表（按 V7 原生 `bottom_up` 行序 `r_v7 * cols + col` 索引）。
    ///
    /// 为什么强制按 V7 `bottom_up` 索引：
    /// V7 模型输出的 `(row, col)` 永远满足 `row = 0` 为视觉底行、`row = rows - 1` 为视觉顶行；
    /// 将此表直接传入 `IntentToGesturePlanner` 可确保手势与幽灵覆层与模型坐标严格一一对应。
    pub fn build_v7_projection_table(
        &self,
        static_fields: &StageStaticFields,
    ) -> TileProjectionTable {
        self.build_v7_projection_table_in_frame(
            static_fields,
            self.screen_width,
            self.screen_height,
            0,
            0,
            self.screen_width,
            self.screen_height,
        )
    }

    /// 在整帧 `(frame_w, frame_h)` 内的有效非黑边视口 `(act_x0, act_y0, act_w, act_h)` 上预计算 3D 投影表，
    /// 并自动映射回整帧归一化坐标 `[0.0, 1.0]`，使带黑边/挖孔的画面依然像素级命中地块中心。
    #[allow(clippy::too_many_arguments)]
    pub fn build_v7_projection_table_in_frame(
        &self,
        static_fields: &StageStaticFields,
        frame_w: u32,
        frame_h: u32,
        act_x0: u32,
        act_y0: u32,
        act_w: u32,
        act_h: u32,
    ) -> TileProjectionTable {
        let rows = static_fields.rows;
        let cols = static_fields.cols;
        let n = (rows as usize) * (cols as usize);
        let mut centers = Vec::with_capacity(n);
        let mut side_centers = Vec::with_capacity(n);
        let mut boxes = Vec::with_capacity(n);

        let fw = frame_w.max(1) as f32;
        let fh = frame_h.max(1) as f32;
        let ox = act_x0 as f32;
        let oy = act_y0 as f32;
        let aw = act_w.max(1) as f32;
        let ah = act_h.max(1) as f32;
        let map_pt = |nx: f32, ny: f32| -> Option<(f32, f32)> {
            sanitize_norm((ox + nx * aw) / fw, (oy + ny * ah) / fh)
        };

        for r_v7 in 0..rows {
            let screen_row = (rows - 1) - r_v7;
            for c in 0..cols {
                let idx = (r_v7 as usize) * (cols as usize) + (c as usize);
                let height = static_fields.tiles_v7[idx].height;
                let (ctr, rect) = self.project_screen_tile(rows, cols, screen_row, c, height);
                let side_ctr = self.project_screen_tile_side(rows, cols, screen_row, c, height);
                let mapped_ctr = ctr.and_then(|(nx, ny)| map_pt(nx, ny));
                let mapped_side_ctr = side_ctr.and_then(|(nx, ny)| map_pt(nx, ny));
                let mapped_rect = rect.and_then(|r| {
                    let (x0, y0) = map_pt(r.x0, r.y0)?;
                    let (x1, y1) = map_pt(r.x1, r.y1)?;
                    if x0 < x1 && y0 < y1 {
                        Some(NormRect { x0, y0, x1, y1 })
                    } else {
                        None
                    }
                });
                centers.push(mapped_ctr);
                side_centers.push(mapped_side_ctr);
                boxes.push(mapped_rect);
            }
        }

        TileProjectionTable {
            frame_w,
            frame_h,
            rows,
            cols,
            centers,
            side_centers,
            boxes,
        }
    }
}

#[inline]
fn mat4_mul(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] =
                a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j];
        }
    }
    out
}

#[inline]
fn mat4_mul_vec4(m: [[f64; 4]; 4], v: [f64; 4]) -> [f64; 4] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2] + m[0][3] * v[3],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2] + m[1][3] * v[3],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2] + m[2][3] * v[3],
        m[3][0] * v[0] + m[3][1] * v[1] + m[3][2] * v[2] + m[3][3] * v[3],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_1_7_preset() -> StagePreset {
        // 1-7 (7x11, bottom_up) 最小合法棋盘：左蓝门 (3, 0)，右三红门 (1,10)/(3,10)/(5,10)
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
        StagePreset {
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
        }
    }

    #[test]
    fn row_origin_helpers_are_exact_involutions_and_prevent_vertical_flip() {
        let mut p = sample_1_7_preset();
        p.row_origin = RowOrigin::BottomUp;
        assert_eq!(p.to_screen_row(0), Some(6)); // bottom row -> visual bottom
        assert_eq!(p.to_screen_row(6), Some(0)); // top row -> visual top
        for r in 0..p.rows {
            let sr = p.to_screen_row(r).unwrap();
            assert_eq!(p.from_screen_row(sr), Some(r));
            assert_eq!(p.to_v7_row(r), Some(r));
        }
        assert_eq!(p.to_screen_row(7), None);

        p.row_origin = RowOrigin::TopDown;
        assert_eq!(p.to_screen_row(0), Some(0));
        assert_eq!(p.to_v7_row(0), Some(6));
        for r in 0..p.rows {
            assert_eq!(p.from_screen_row(p.to_screen_row(r).unwrap()), Some(r));
            assert_eq!(p.from_v7_row(p.to_v7_row(r).unwrap()), Some(r));
        }
    }

    #[test]
    fn camera_projection_respects_y_up_monotonicity_perspective_and_highland_elevation() {
        let preset = sample_1_7_preset();
        let fields = preset.precompute_static_fields();

        for (w, h) in [(1920u32, 1080u32), (2400, 1080), (2656, 1220), (1600, 1200)] {
            let cam = CameraProjection::new(w, h, preset.view, preset.view_side);
            let table = cam.build_v7_projection_table(&fields);
            assert!(table.matches(w, h, preset.rows, preset.cols));

            // V7 r=0（底行）在屏幕上必须位于 r=6（顶行）的下方（ny 更大）
            let (_, y_bottom) = table.tile_center(0, 5).unwrap();
            let (_, y_top) = table.tile_center(6, 5).unwrap();
            assert!(
                y_bottom > y_top + 0.35,
                "{w}x{h}: V7 r=0 (y={y_bottom}) must project visually below r=6 (y={y_top})"
            );

            // 同一行从左到右 nx 单调递增
            let mut prev_x = -1.0f32;
            for c in 0..preset.cols {
                let (cx, cy) = table.tile_center(3, c).unwrap();
                let bx = table.tile_box(3, c).unwrap();
                assert!(cx > prev_x, "{w}x{h}: col {c} x must increase");
                assert!(bx.x0 <= cx && cx <= bx.x1);
                assert!(bx.y0 <= cy && cy <= bx.y1);
                prev_x = cx;
            }

            // 透视效果：底行同列地块在屏幕上比顶行更宽
            let top_box = table.tile_box(5, 5).unwrap();
            let bot_box = table.tile_box(1, 5).unwrap();
            assert!(
                (bot_box.x1 - bot_box.x0) > (top_box.x1 - top_box.x0),
                "{w}x{h}: bottom tiles must be wider than top tiles in 3D perspective"
            );

            // 高台 (z = -0.4) 相比同坐标地面 (z = 0.0) 在屏幕上略微上移（ny 更小）
            let (_, y_ground) = cam.project_screen_tile(7, 11, 4, 6, 0).0.unwrap();
            let (_, y_high) = cam.project_screen_tile(7, 11, 4, 6, 1).0.unwrap();
            assert!(
                y_high < y_ground,
                "{w}x{h}: highland z=-0.4 (y={y_high}) must project higher on screen than ground (y={y_ground})"
            );
        }
    }

    #[test]
    fn static_bfs_computes_goal_spawn_distances_and_corridor_mask() {
        let preset = sample_1_7_preset();
        let fields = preset.precompute_static_fields();
        let cols = preset.cols as usize;

        // 蓝门 (3, 0) 到自身距离为 0；相邻地面 (3, 1) 距离为 1
        assert_eq!(fields.dist_to_goal[3 * cols + 0], 0.0);
        assert_eq!(fields.dist_to_goal[3 * cols + 1], 1.0);
        // 红门 (3, 10) 到 spawn 距离为 0
        assert_eq!(fields.dist_to_spawn[3 * cols + 10], 0.0);
        // 可行走路径掩码在地面通道为正，禁区为 0
        assert!(fields.ground_path_mask[3 * cols + 4] > 0.5);
        assert_eq!(fields.ground_path_mask[0 * cols + 0], 0.0);

        // 兜底 GridSpec 保留真实 7x11 维度且通过校验
        let fallback = preset.fallback_grid_spec();
        assert_eq!(fallback.rows, 7);
        assert_eq!(fallback.cols, 11);
        assert!(fallback.validate().is_ok());
    }

    #[test]
    fn v11_static_feats_preserve_v7_prefix_and_encode_exact_45d_layout() {
        let mut op = SquadSlotPreset::standard_8op_defaults()[1].clone(); // sniper
        op.skill_cost = 40.0;
        op.init_sp = 10.0;
        op.skill_duration = 30.0;
        op.is_forever = false;
        op.is_auto = false;
        op.is_manual = true;
        op.sp_type_time = true;
        op.sp_type_attack = false;
        op.sp_type_hurt = false;
        op.is_ammo = true;
        op.adds_def_or_block = true;
        op.strictly_unhealable = true;
        op.base_taunt = 0.0;
        op.has_self_shield_or_invuln = true;
        op.range_offsets = vec![[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]]; // corridor beam (5 tiles)
        op.skill_range_offsets = Some(vec![[0, 0], [1, 0], [2, 0]]); // shrinks to 3 tiles
        op.skill_range_all = false;

        let v7 = op.to_v7_static_feats();
        let v11 = op.to_v11_static_feats();
        assert_eq!(&v11[..26], &v7[..]);
        assert!((v11[26] - 0.8).abs() < 1e-6); // 40 / 50
        assert!((v11[27] - 0.25).abs() < 1e-6); // 10 / 40
        assert!((v11[28] - 0.75).abs() < 1e-6); // 30 / 40
        assert_eq!(v11[29], 0.0); // is_forever
        assert_eq!(v11[30], 0.0); // is_auto
        assert_eq!(v11[31], 0.0); // is_passive
        assert_eq!(v11[32], 1.0); // sp_type_time
        assert_eq!(v11[35], 1.0); // is_ammo
        assert!((v11[36] - (-2.0 / 12.0)).abs() < 1e-6); // range_delta_norm
        assert_eq!(v11[37], 1.0); // adds_def_or_block
        assert_eq!(v11[38], 0.0); // range_width_norm (dy all 0)
        assert_eq!(v11[39], 0.0); // range_back_norm (min_dx = 0)
        assert_eq!(v11[40], 1.0); // is_corridor_beam (max_dx=4>=3, width=0)
        assert_eq!(v11[41], 1.0); // range_shrink
        assert_eq!(v11[42], 1.0); // strictly_unhealable
        assert!((v11[43] - (1.0 / 3.0)).abs() < 1e-6); // base_taunt_norm (0 -> 1/3)
        assert_eq!(v11[44], 1.0); // has_self_shield_or_invuln

        // 全局技能与永续技能分支
        op.is_forever = true;
        op.skill_range_all = true;
        op.base_taunt = 2.0;
        let v11_b = op.to_v11_static_feats();
        assert_eq!(v11_b[28], 1.5);
        assert_eq!(v11_b[29], 1.0);
        assert_eq!(v11_b[36], 2.0);
        assert_eq!(v11_b[41], 0.0);
        // 空 skill_range_offsets = Some(vec![]) 不应误触发 range_shrink
        op.skill_range_all = false;
        op.skill_range_offsets = Some(Vec::new());
        op.skill_expands_range = false;
        let v11_empty = op.to_v11_static_feats();
        assert_eq!(v11_empty[41], 0.0, "empty skill_range_offsets must not set range_shrink");
        assert_eq!(v11_empty[36], 0.0);

        // range_delta_norm 6x 修正：skill_expands_range=true 且无 skill_range_offsets 时必须回退 +1/12 而非 0.5
        op.skill_range_offsets = None;
        op.skill_expands_range = true;
        let v11_fallback = op.to_v11_static_feats();
        assert!(
            (v11_fallback[36] - (1.0 / 12.0)).abs() < 1e-6,
            "fallback range_delta_norm must be 1/12, got {}",
            v11_fallback[36]
        );
        // 显式提供扩展技能格表（+4 格）仍精确按 (skill - base) / 12 计算
        op.skill_range_offsets = Some(vec![
            [0, 0], [1, 0], [2, 0], [3, 0], [4, 0],
            [1, 1], [1, -1], [2, 1], [2, -1],
        ]);
        let v11_mat = op.to_v11_static_feats();
        assert!(
            (v11_mat[36] - (4.0 / 12.0)).abs() < 1e-6,
            "materialized range_delta_norm must be 4/12, got {}",
            v11_mat[36]
        );

        // 新增可选编队识别字段向后兼容：旧 JSON 缺省可正常反序列化
        let minimal_json = r#"{"role":"vanguard","cost":10.0,"is_melee":true,"is_ranged":false}"#;
        let parsed: SquadSlotPreset = serde_json::from_str(minimal_json).unwrap();
        assert!(parsed.op_id.is_empty());
        assert!(parsed.name_zh.is_empty());
        assert_eq!(parsed.portrait_dhash, None);
        assert!(!parsed.skill_verified);
    }

    #[test]
    fn v11_static_fields_compute_choke_pair_bias_and_zero_padding() {
        let preset = sample_1_7_preset();
        let fields = preset.precompute_static_fields();
        let cols = preset.cols as usize;

        assert_eq!(fields.choke_mask.len(), 7 * 11);
        assert_eq!(fields.pair_bias_pad.len(), V7_TILES_PAD * V7_TILES_PAD * V11_PAIR_BIAS_CH);
        assert!(fields.pair_bias_pad.iter().all(|v| v.is_finite()));

        // (3, 6) 夹在上下高台 (2,6)/(4,6) 之间，4 邻域仅 (3,5)/(3,7) 可行走（<=2）-> 咽喉掩码为正；
        // 开阔区 (3, 2) 四周均可行走（4 邻居 > 2）-> 咽喉掩码为 0
        assert!(fields.choke_mask[3 * cols + 6] > 0.5);
        assert_eq!(fields.choke_mask[3 * cols + 2], 0.0);
        assert_eq!(fields.choke_mask[0 * cols + 0], 0.0);

        let pair_at = |ri: usize, ci: usize, rj: usize, cj: usize, ch: usize| -> f32 {
            let ti = ri * V7_GRID_W_PAD + ci;
            let tj = rj * V7_GRID_W_PAD + cj;
            fields.pair_bias_pad[(ti * V7_TILES_PAD + tj) * V11_PAIR_BIAS_CH + ch]
        };

        // ch0: 上游 (3, 8) -> 下游 (3, 1) 为正且严格反对称；ch1: 同路线为 1.0
        let up_to_down = pair_at(3, 8, 3, 1, 0);
        let down_to_up = pair_at(3, 1, 3, 8, 0);
        assert!(up_to_down > 0.5, "upstream->downstream ch0 must be positive: {up_to_down}");
        assert!((up_to_down + down_to_up).abs() < 1e-6, "ch0 must be antisymmetric");
        assert_eq!(pair_at(3, 8, 3, 1, 1), 1.0);

        // ch2: 1 跳邻接 = 1.0，2 跳邻接 = 0.5，自身 = 0.0
        assert_eq!(pair_at(3, 5, 3, 6, 2), 1.0);
        assert_eq!(pair_at(3, 5, 3, 7, 2), 0.5);
        assert_eq!(pair_at(3, 5, 3, 5, 2), 0.0);

        // ch3: 高台 (2, 6) 覆盖道路 (3, 6) 以及对角 (dr=2, dc=2) 道路 (4, 4) 均为 +1.0，反向为 -1.0
        assert_eq!(pair_at(2, 6, 3, 6, 3), 1.0);
        assert_eq!(pair_at(3, 6, 2, 6, 3), -1.0);
        assert_eq!(pair_at(2, 6, 4, 4, 3), 1.0, "diagonal (dr=2, dc=2) must be in ranged footprint");
        assert_eq!(pair_at(4, 4, 2, 6, 3), -1.0);

        // BuildableKind::All 地面兼远程格也应能覆盖相邻普通道路格
        let mut preset_all = sample_1_7_preset();
        for t in &mut preset_all.tiles {
            if t.row == 3 && t.col == 4 {
                t.buildable = BuildableKind::All;
            }
        }
        let fields_all = preset_all.precompute_static_fields();
        let ti_all = 3 * V7_GRID_W_PAD + 4;
        let tj_road = 3 * V7_GRID_W_PAD + 6;
        assert_eq!(
            fields_all.pair_bias_pad[(ti_all * V7_TILES_PAD + tj_road) * V11_PAIR_BIAS_CH + 3],
            1.0,
            "BuildableKind::All tile must cover nearby road tile on ch3"
        );
        assert_eq!(
            fields_all.pair_bias_pad[(tj_road * V7_TILES_PAD + ti_all) * V11_PAIR_BIAS_CH + 3],
            -1.0
        );

        // Padding 区域 (r >= 7 或 c >= 11) 的全部 4 通道必须严格为 0.0
        for r in 0..V7_GRID_H_PAD {
            for c in 0..V7_GRID_W_PAD {
                if r >= 7 || c >= 11 {
                    let t_pad = r * V7_GRID_W_PAD + c;
                    for t_other in 0..V7_TILES_PAD {
                        for ch in 0..V11_PAIR_BIAS_CH {
                            assert_eq!(
                                fields.pair_bias_pad[(t_pad * V7_TILES_PAD + t_other) * V11_PAIR_BIAS_CH + ch],
                                0.0
                            );
                            assert_eq!(
                                fields.pair_bias_pad[(t_other * V7_TILES_PAD + t_pad) * V11_PAIR_BIAS_CH + ch],
                                0.0
                            );
                        }
                    }
                }
            }
        }

        // stage_preview 默认派生校验
        assert_eq!(fields.stage_preview[0], 0.5);
        assert_eq!(fields.stage_preview[1], 0.0); // 1-7 无空降口
        assert!((fields.stage_preview[5] - (3.0 / 20.0)).abs() < 1e-6);
        assert!((fields.stage_preview[6] - 1.0).abs() < 1e-6);
        assert!((fields.stage_preview[7] - (77.0 / 140.0)).abs() < 1e-6);
    }

    #[test]
    fn v12_static_feats_and_range_grid_match_exact_contract() {
        let mut op = SquadSlotPreset::standard_8op_defaults()[2].clone(); // caster
        op.is_true_damage = true;
        op.is_elemental_damage = true;
        op.has_stun = true;
        op.has_slow_or_bind = true;
        op.has_shift_push_pull = true;
        op.has_def_res_shred = true;
        op.has_ally_buff = true;
        op.has_stealth_or_camo = true;
        op.is_multi_target = false;
        op.is_aoe = false;
        op.target_count = 4; // >= 2 -> dim53 = 1.0, dim54 = (4-1)/5 = 0.6
        op.skill_range_all = false;
        op.has_summon_or_token = true;
        op.has_dodge_or_dmg_reduct = true;
        op.has_res_revive_or_undying = true;
        op.range_offsets = vec![[0, 0], [1, 0], [-3, -4], [7, 4], [9, 0]]; // [9,0] out of bounds clipped
        op.skill_range_offsets = Some(vec![[0, 0], [2, 1]]);

        let v11 = op.to_v11_static_feats();
        let v12 = op.to_v12_static_feats();
        assert_eq!(&v12[..45], &v11[..]);
        for idx in 45..=53 {
            assert_eq!(v12[idx], 1.0, "v12[{idx}] should be 1.0");
        }
        assert!((v12[54] - 0.6).abs() < 1e-6);
        assert_eq!(v12[55], 0.0);
        assert_eq!(v12[56], 1.0);
        assert_eq!(v12[57], 1.0);
        assert_eq!(v12[58], 1.0);
        assert!((v12[59] - (5.0 / 24.0)).abs() < 1e-6);

        // range_grid [2, 9, 11], origin x=3, y=4
        let rg = op.to_v12_range_grid();
        assert_eq!(rg.len(), 198);
        let at = |ch: usize, dx: i32, dy: i32| -> u8 {
            rg[ch * 99 + ((dy + 4) as usize) * 11 + ((dx + 3) as usize)]
        };
        // ch0: base range_offsets (4 valid, [9,0] clipped)
        assert_eq!(at(0, 0, 0), 1);
        assert_eq!(at(0, 1, 0), 1);
        assert_eq!(at(0, -3, -4), 1);
        assert_eq!(at(0, 7, 4), 1);
        assert_eq!(rg[..99].iter().map(|&v| v as usize).sum::<usize>(), 4);
        // ch1: custom skill_range_offsets
        assert_eq!(at(1, 0, 0), 1);
        assert_eq!(at(1, 2, 1), 1);
        assert_eq!(rg[99..198].iter().map(|&v| v as usize).sum::<usize>(), 2);

        // skill_range_all fills all 99 cells of ch1
        op.skill_range_all = true;
        let rg_all = op.to_v12_range_grid();
        assert_eq!(rg_all[99..198].iter().map(|&v| v as usize).sum::<usize>(), 99);
        assert_eq!(op.to_v12_static_feats()[55], 1.0);

        // fallback when skill_range_offsets is None -> ch1 copies ch0; empty range_offsets -> [[0,0]]
        op.skill_range_all = false;
        op.skill_range_offsets = None;
        op.range_offsets.clear();
        let rg_fb = op.to_v12_range_grid();
        assert_eq!(&rg_fb[..99], &rg_fb[99..198]);
        assert_eq!(rg_fb[4 * 11 + 3], 1);
        assert_eq!(rg_fb[..99].iter().map(|&v| v as usize).sum::<usize>(), 1);
    }

    #[test]
    fn v12_stage_preview_supports_8d_auto_derivation_and_16d_passthrough() {
        let mut preset = sample_1_7_preset();
        preset.stage_preview = Some(vec![0.8, 0.2, 0.3, 0.4, 0.5, 0.15, 1.0, 0.55]);
        // 加一个地穴/危险格测试 has_hazard_tile
        preset.tiles[0].tile_key = "tile_hole".to_string();
        let p16 = preset.to_v12_stage_preview();
        assert!((p16[0] - 0.8).abs() < 1e-6);
        assert!((p16[7] - 0.55).abs() < 1e-6);
        assert!(p16[8] > 0.0 && p16[8] <= 1.0); // n_melee / 40
        assert!(p16[9] > 0.0 && p16[9] <= 1.0); // n_ranged / 30
        assert!(p16[10] > 0.0 && p16[10] < 1.0);
        assert!((p16[11] - 0.15).abs() < 1e-6);
        assert!((p16[12] - (10.0 / 30.0)).abs() < 1e-6);
        assert!((p16[13] - 0.5).abs() < 1e-6);
        assert_eq!(p16[14], 1.0); // hazard tile detected
        assert!((p16[15] - (8.0 / 12.0)).abs() < 1e-6);

        // 16D JSON 完整透传
        let custom16: Vec<f32> = (0..16).map(|i| 0.05 * (i as f32 + 1.0)).collect();
        preset.stage_preview = Some(custom16.clone());
        let p16_pass = preset.to_v12_stage_preview();
        for i in 0..16 {
            assert!((p16_pass[i] - custom16[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn dynamic_roadblock_bfs_reroutes_and_restores_on_clear() {
        let preset = sample_1_7_preset();
        let fields = preset.precompute_static_fields();
        let cols = preset.cols as usize;

        // 1-7 中间道路 (3, 2) 被路障封死后，(3, 3)..(3, 8) 必须经 row=2 或 row=4 绕行，BFS 距离严格 +2
        let base_d = fields.dist_to_goal[3 * cols + 3];
        assert_eq!(base_d, 3.0);
        let mut mask = [0u64; 3];
        let p_block = 3 * V7_GRID_W_PAD + 2;
        mask[p_block / 64] |= 1u64 << (p_block % 64);

        let rerouted = fields.recompute_bfs_with_roadblocks(&mask);
        assert!(!rerouted.walkable[3 * cols + 2]);
        assert_eq!(rerouted.ground_path_mask[3 * cols + 2], 0.0);
        assert!(
            rerouted.dist_to_goal[3 * cols + 3] > base_d,
            "blocking (3,2) corridor must increase (3,3)->goal BFS distance: base={base_d}, new={}",
            rerouted.dist_to_goal[3 * cols + 3]
        );

        // 清除路障位图后应精确还原静态距离
        let restored = fields.recompute_bfs_with_roadblocks(&[0; 3]);
        assert_eq!(restored.dist_to_goal[3 * cols + 3], base_d);
        assert!(restored.walkable[3 * cols + 2]);

        // 红门 (3, 10) 与蓝门 (3, 0) 即使在路障位图中误置位，也必须维持可行走且 BFS 距离不被切断
        let mut start_end_mask = [0u64; 3];
        for p in [3 * V7_GRID_W_PAD + 0, 3 * V7_GRID_W_PAD + 10] {
            start_end_mask[p / 64] |= 1u64 << (p % 64);
        }
        let guarded = fields.recompute_bfs_with_roadblocks(&start_end_mask);
        assert!(guarded.walkable[3 * cols + 0], "tile_end must never be blocked");
        assert!(guarded.walkable[3 * cols + 10], "tile_start must never be blocked");
        assert_eq!(guarded.dist_to_goal[3 * cols + 3], base_d);
    }

    #[test]
    fn v13_route_intel_decodes_inv127_and_falls_back_to_coarse_bfs() {
        // 1) 无显式 ri 时回退 coarseBfsRouteIntel6Ch，严格对齐 obs_encoder_v13.mjs:1273-1290
        let mut preset = sample_1_7_preset();
        preset.stage_preview = Some(vec![
            0.5, 0.2, 0.4, 0.3, 0.15, 0.15, 1.0, 0.55, // [0..7]
            0.5, 0.3, 0.35, 0.25, 0.33, 0.5, 0.0, 0.67, // [8..15]: rangedEnemyRatio=0.25
        ]);
        let fields_fallback = preset.precompute_static_fields();
        assert!(!fields_fallback.has_explicit_route_intel);
        let p_road = 3 * V7_GRID_W_PAD + 3; // walkable road
        let gm = fields_fallback.ground_path_mask[3 * 11 + 3];
        assert!(gm > 0.0);
        assert!((fields_fallback.static_route_intel[0 * V7_TILES_PAD + p_road] - gm.min(2.0)).abs() < 1e-6);
        assert!((fields_fallback.static_route_intel[1 * V7_TILES_PAD + p_road] - 0.4).abs() < 1e-6);
        assert!((fields_fallback.static_route_intel[2 * V7_TILES_PAD + p_road] - 0.3).abs() < 1e-6);
        assert_eq!(fields_fallback.static_route_intel[3 * V7_TILES_PAD + p_road], 0.0);
        assert!((fields_fallback.static_route_intel[4 * V7_TILES_PAD + p_road] - 0.25).abs() < 1e-6);
        assert!((fields_fallback.static_route_intel[5 * V7_TILES_PAD + p_road] - 0.15).abs() < 1e-6);
        // Padding 区域必须全 0
        let p_pad = 8 * V7_GRID_W_PAD + 12;
        for ch in 0..6 {
            assert_eq!(fields_fallback.static_route_intel[ch * V7_TILES_PAD + p_pad], 0.0);
        }

        // 2) 含显式 ri 时按 1/127 精确解码（允许 >127 量化值，如 172 -> 172/127），并支持 route_intel 别名反序列化
        let mut json_val = serde_json::to_value(&preset).unwrap();
        json_val["route_intel"] = serde_json::json!([
            [p_road, 172, 64, 32, 0, 127, 16],
            [p_pad, 255, 255, 255, 255, 255, 255], // 越界 padding 格应被过滤忽略
        ]);
        let parsed = StagePreset::from_json(&json_val.to_string()).unwrap();
        assert_eq!(parsed.ri.len(), 2);
        let fields_ri = parsed.precompute_static_fields();
        assert!(fields_ri.has_explicit_route_intel);
        assert!((fields_ri.static_route_intel[0 * V7_TILES_PAD + p_road] - 172.0 / 127.0).abs() < 1e-6);
        assert!((fields_ri.static_route_intel[1 * V7_TILES_PAD + p_road] - 64.0 / 127.0).abs() < 1e-6);
        assert!((fields_ri.static_route_intel[2 * V7_TILES_PAD + p_road] - 32.0 / 127.0).abs() < 1e-6);
        assert_eq!(fields_ri.static_route_intel[3 * V7_TILES_PAD + p_road], 0.0);
        assert!((fields_ri.static_route_intel[4 * V7_TILES_PAD + p_road] - 1.0).abs() < 1e-6);
        assert!((fields_ri.static_route_intel[5 * V7_TILES_PAD + p_road] - 16.0 / 127.0).abs() < 1e-6);
        for ch in 0..6 {
            assert_eq!(fields_ri.static_route_intel[ch * V7_TILES_PAD + p_pad], 0.0);
        }
    }
}
