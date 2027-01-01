//! 实时作战控制子系统（`combat`）跨 FFI 类型契约。
//!
//! 为什么单独收敛在 `combat::types`：
//! - UniFFI 0.29 严禁在导出结构体/枚举中出现定长数组与 `usize`，统一用 `u8`/`u32`/`u64`/`f32`/`Vec`；
//! - 所有屏幕坐标与箭头均归一化至 `[0.0, 1.0]`，分辨率换算留给 Kotlin 覆盖层绘制与无障碍注入边界；
//! - 将 `CombatDecision` 作为单一每帧输出包，确保 `cancel_pending`、`steps` 与 `ghost` 原子同步，杜绝半更新状态。

use serde::{Deserialize, Serialize};

use crate::combat::geometry::{DockSpec, GridSpec, RadialSpec};

/// 实时作战子系统错误类型。
#[derive(uniffi::Error, Debug, Clone, PartialEq, Eq)]
pub enum CombatError {
    InitFailed(String),
    ModelLoadFailed(String),
    InvalidConfig(String),
    InvalidFrame(String),
    InferenceFailed(String),
}

impl std::fmt::Display for CombatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CombatError::InitFailed(m) => write!(f, "作战运行时初始化失败: {m}"),
            CombatError::ModelLoadFailed(m) => write!(f, "作战模型加载失败: {m}"),
            CombatError::InvalidConfig(m) => write!(f, "作战配置无效: {m}"),
            CombatError::InvalidFrame(m) => write!(f, "无效作战帧缓冲: {m}"),
            CombatError::InferenceFailed(m) => write!(f, "作战推理失败: {m}"),
        }
    }
}

impl std::error::Error for CombatError {}

/// 作战会话运行模式。
#[derive(uniffi::Enum, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CombatMode {
    /// 完全关闭：不执行推理、不生成覆层、不输出手势
    Off,
    /// 仅预览（结构性零手势保证）：生成幽灵覆层提示，但 `steps` 永远为空
    DryRunPreview,
    /// 主动控制：经安全门控与冷却节流后输出可执行手势序列
    ActiveControl,
}

/// 干员部署朝向（四向枚举）。
#[derive(uniffi::Enum, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CombatDirection {
    Up,
    Right,
    Down,
    Left,
}

impl CombatDirection {
    /// 面向 UI 徽章与遥测日志的紧凑方向符号。
    pub fn glyph(self) -> &'static str {
        match self {
            CombatDirection::Up => "↑",
            CombatDirection::Right => "→",
            CombatDirection::Down => "↓",
            CombatDirection::Left => "←",
        }
    }

    /// 紧凑英文短标，用于 `last_intent_label`。
    pub fn short_code(self) -> &'static str {
        match self {
            CombatDirection::Up => "U",
            CombatDirection::Right => "R",
            CombatDirection::Down => "D",
            CombatDirection::Left => "L",
        }
    }
}

/// 策略后端输出的高层战术意图。
#[derive(uniffi::Enum, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CombatIntent {
    /// 观察待命，无手势输出
    Wait,
    /// 将底部待部署槽位 `slot` 拖至 `(row, col)` 并划向 `dir`
    Deploy {
        slot: u8,
        row: u8,
        col: u8,
        dir: CombatDirection,
    },
    /// 开启已部署槽位 `slot` 的技能
    SkillOn { slot: u8 },
    /// 关闭已部署槽位 `slot` 的持续技能
    SkillOff { slot: u8 },
    /// 撤退已部署槽位 `slot`
    Retreat { slot: u8 },
    /// 安全熔断（外部高危、后台隐藏或数值异常）
    FailSafe { reason: String },
}

impl CombatIntent {
    /// 面向遥测面板的一行简短标签。
    pub fn label(&self) -> String {
        match self {
            CombatIntent::Wait => "WAIT".to_string(),
            CombatIntent::Deploy {
                slot,
                row,
                col,
                dir,
            } => format!("DEPLOY#{slot}(r{row},c{col},{})", dir.short_code()),
            CombatIntent::SkillOn { slot } => format!("SKILL_ON#{slot}"),
            CombatIntent::SkillOff { slot } => format!("SKILL_OFF#{slot}"),
            CombatIntent::Retreat { slot } => format!("RETREAT#{slot}"),
            CombatIntent::FailSafe { .. } => "FAILSAFE".to_string(),
        }
    }
}

/// 原子触控手势步骤（全部坐标归一化至 `[0.0, 1.0]`）。
#[derive(uniffi::Enum, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum GestureStep {
    Tap {
        x: f32,
        y: f32,
        hold_ms: u32,
    },
    Drag {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        duration_ms: u32,
    },
    Pause {
        ms: u32,
    },
}

/// 归一化矩形 `[x0, y0, x1, y1]`（满足 `0.0 <= x0 < x1 <= 1.0` 且 `0.0 <= y0 < y1 <= 1.0`）。
#[derive(uniffi::Record, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NormRect {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

/// 归一化有向箭头 `(x1, y1) -> (x2, y2)`。
#[derive(uniffi::Record, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NormArrow {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

/// 悬浮幽灵覆层渲染提示（Kotlin 端只读投影，不含业务逻辑）。
#[derive(uniffi::Record, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GhostOverlayHint {
    pub tile_box: Option<NormRect>,
    pub dock_box: Option<NormRect>,
    pub drag_arrow: Option<NormArrow>,
    pub dir_vector: Option<NormArrow>,
    pub radial_target: Option<NormRect>,
    pub badge_text: String,
    pub confidence: f32,
    pub dry_run: bool,
}

/// 作战会话实时遥测快照。
#[derive(uniffi::Record, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CombatTelemetry {
    pub mode: CombatMode,
    pub backend_name: String,
    pub fps: f32,
    pub latency_ms: f32,
    pub last_intent_label: String,
    pub confidence: f32,
    pub step_count: u64,
    pub fail_safe_reason: Option<String>,
    pub trial_idx: u32,
    pub model_ready: bool,
    /// 战斗顶栏 `[1X/2X]`/`[||]` 与右下角费用徽章像素探针是否命中。
    pub battle_hud_present: bool,
    /// 战斗倍速视觉探针识别结果（`1` 或 `2`，经 3 帧防抖，默认 `1`）。
    pub detected_speed_x: u8,
    /// 是否正处于干员轮盘（技能/撤退）二阶段闭环视觉探测等待窗口。
    pub awaiting_radial_probe: bool,
}

/// 单帧作战决策输出包（跨 FFI 单一真相源）。
#[derive(uniffi::Record, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CombatDecision {
    pub intent: CombatIntent,
    pub steps: Vec<GestureStep>,
    pub ghost: Option<GhostOverlayHint>,
    /// 安全硬信号：为 `true` 时 Kotlin 必须立即取消无障碍队列中全部在途手势。
    pub cancel_pending: bool,
    pub telemetry: CombatTelemetry,
}

/// 作战会话配置（网格/待部署栏/轮盘几何 + 节流与多试次记忆开关）。
#[derive(uniffi::Record, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CombatConfig {
    pub mode: CombatMode,
    pub grid: GridSpec,
    pub dock: DockSpec,
    pub radial: RadialSpec,
    /// 手势最小发射间隔（毫秒）；规划器内部强制下限 `>= 500ms`，防止高频误触
    pub cooldown_ms: u64,
    /// 非 `Wait` 意图的最低置信度门槛（低于此值安全降级为 `Wait`）
    pub min_confidence: f32,
    /// 是否在非显式清零的 `resync(false)` 中跨试次保留递归记忆 `h_mem`
    pub multi_trial_memory: bool,
}

impl CombatConfig {
    /// 校验配置全部数值有限且几何边界合法，防止畸形配置在运行期引发越界手势。
    pub fn validate(&self) -> Result<(), CombatError> {
        self.grid.validate()?;
        self.dock.validate()?;
        self.radial.validate()?;
        if !self.min_confidence.is_finite()
            || self.min_confidence < 0.0
            || self.min_confidence > 1.0
        {
            return Err(CombatError::InvalidConfig(format!(
                "min_confidence 必须在 [0.0, 1.0] 内的有限值，实际: {}",
                self.min_confidence
            )));
        }
        Ok(())
    }
}
