//! 纯数据外置策略配置（`StrategyBundle`）与加载期安全门禁。
//!
//! 为什么采用严格受限的声明式纯数据 JSON 而非引入脚本引擎：
//! - 运营活动关卡、基建房间优先级、材料库存目标变化频繁，但核心安全红线不可动摇；
//! - 外置策略只承载纯配置参数，零图灵完备指令，在加载边界强制校验 `schema_version`、
//!   禁止任何 `danger_*` 屏名、并把循环/消耗预算夹紧在安全区间内；
//! - 加载失败或校验不通过时由 `load_or_default` 确定性回落至内置安全默认值，绝不破坏运行期稳定性。

use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// 当前支持的策略 JSON Schema 版本号。
pub const STRATEGY_SCHEMA_VERSION: u32 = 1;
/// 基建待办抽屉单次运行允许的最大收菜点击次数上限。
pub const MAX_BASE_COLLECT_TAPS: u8 = 12;
/// 基建疲劳换班单次运行允许处理的最大房间数上限。
pub const MAX_BASE_ROOMS_PER_RUN: u8 = 16;
/// 活动关卡单次理智消耗允许下限。
pub const MIN_EVENT_STAGE_COST: u32 = 1;
/// 活动关卡单次理智消耗允许上限。
pub const MAX_EVENT_STAGE_COST: u32 = 60;

/// 策略解析与加载期安全校验错误。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StrategyError {
    /// 输入 JSON 为空或仅含空白字符。
    EmptyInput,
    /// JSON 语法或字段类型非法。
    InvalidJson(String),
    /// `schema_version` 不匹配当前受支持版本。
    UnsupportedSchemaVersion { found: u32, expected: u32 },
    /// 配置中出现禁止的 `danger_*` 高危屏名。
    ForbiddenDangerScreen { context: String, screen: String },
    /// 预算或消耗数值超出安全上下界。
    BudgetOutOfRange {
        field: &'static str,
        value: u64,
        min: u64,
        max: u64,
    },
    /// 必填标识字段为空字符串。
    EmptyField { field: String },
}

impl fmt::Display for StrategyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StrategyError::EmptyInput => write!(f, "策略 JSON 为空"),
            StrategyError::InvalidJson(msg) => write!(f, "策略 JSON 解析失败: {msg}"),
            StrategyError::UnsupportedSchemaVersion { found, expected } => {
                write!(f, "不支持的策略 schema_version={found}（期望 {expected}）")
            }
            StrategyError::ForbiddenDangerScreen { context, screen } => {
                write!(f, "安全门禁拦截高危屏名 {context}='{screen}'（严禁 danger_*）")
            }
            StrategyError::BudgetOutOfRange {
                field,
                value,
                min,
                max,
            } => write!(f, "策略参数 {field}={value} 超出安全范围 [{min}, {max}]"),
            StrategyError::EmptyField { field } => write!(f, "策略必填字段 {field} 不能为空"),
        }
    }
}

impl std::error::Error for StrategyError {}

/// 基建日常策略纯数据配置。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BaseStrategy {
    /// 是否通过右上角待办抽屉一键收菜（产物/订单/信赖）。
    pub collect_notifications: bool,
    /// 是否巡检左上角「进驻总览」并处理疲劳干员。
    pub shift_tired_operators: bool,
    /// 是否进入会客室检查并收取好友线索。
    pub visit_clues: bool,
    /// 是否启用无人机加速（预留开关，需显式开启）。
    pub use_drones: bool,
    /// 待办抽屉一键收菜最大点击上限（硬上限 `12`）。
    pub max_collect_taps: u8,
    /// 单次运行疲劳换班最多处理的房间数（硬上限 `16`）。
    pub max_rooms_per_run: u8,
    /// 房间巡检/处理优先级列表（如 `["trading", "factory", "control", "dorm"]`）。
    pub room_priorities: Vec<String>,
}

impl Default for BaseStrategy {
    fn default() -> Self {
        Self {
            collect_notifications: true,
            shift_tired_operators: true,
            visit_clues: true,
            use_drones: false,
            max_collect_taps: 6,
            max_rooms_per_run: 6,
            room_priorities: vec![
                "trading".into(),
                "factory".into(),
                "control".into(),
                "dorm".into(),
            ],
        }
    }
}

/// 活动刷图关卡声明条目。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventStageEntry {
    pub event_id: String,
    pub entry_screen: String,
    pub stage_code: String,
    pub cost: u32,
    pub priority: u32,
}

/// 仓库材料目标声明条目（供材料补货策略参考）。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DepotMaterialTarget {
    pub material: String,
    pub min_stock: u32,
    pub recommended_stage: String,
}

/// 完整的纯数据外置策略包。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrategyBundle {
    pub schema_version: u32,
    #[serde(default)]
    pub base: BaseStrategy,
    #[serde(default)]
    pub events: Vec<EventStageEntry>,
    #[serde(default)]
    pub depot_targets: Vec<DepotMaterialTarget>,
}

impl Default for StrategyBundle {
    fn default() -> Self {
        Self {
            schema_version: STRATEGY_SCHEMA_VERSION,
            base: BaseStrategy::default(),
            events: Vec::new(),
            depot_targets: Vec::new(),
        }
    }
}

impl StrategyBundle {
    /// 执行加载期安全门禁校验：
    /// 1. 强校验 `schema_version == STRATEGY_SCHEMA_VERSION`；
    /// 2. 严禁任何入口屏名/标识以 `danger_` 开头（大小写不敏感）；
    /// 3. 校验全部循环次数与理智消耗预算位于安全边界内。
    pub fn validate(&self) -> Result<(), StrategyError> {
        if self.schema_version != STRATEGY_SCHEMA_VERSION {
            return Err(StrategyError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: STRATEGY_SCHEMA_VERSION,
            });
        }

        if self.base.max_collect_taps > MAX_BASE_COLLECT_TAPS {
            return Err(StrategyError::BudgetOutOfRange {
                field: "base.max_collect_taps",
                value: self.base.max_collect_taps as u64,
                min: 0,
                max: MAX_BASE_COLLECT_TAPS as u64,
            });
        }

        if self.base.max_rooms_per_run > MAX_BASE_ROOMS_PER_RUN {
            return Err(StrategyError::BudgetOutOfRange {
                field: "base.max_rooms_per_run",
                value: self.base.max_rooms_per_run as u64,
                min: 0,
                max: MAX_BASE_ROOMS_PER_RUN as u64,
            });
        }

        for (i, room) in self.base.room_priorities.iter().enumerate() {
            let trimmed = room.trim();
            if trimmed.is_empty() {
                return Err(StrategyError::EmptyField {
                    field: format!("base.room_priorities[{i}]"),
                });
            }
            if is_danger_identifier(trimmed) {
                return Err(StrategyError::ForbiddenDangerScreen {
                    context: format!("base.room_priorities[{i}]"),
                    screen: trimmed.to_string(),
                });
            }
        }

        for (i, ev) in self.events.iter().enumerate() {
            if ev.event_id.trim().is_empty() {
                return Err(StrategyError::EmptyField {
                    field: format!("events[{i}].event_id"),
                });
            }
            let entry = ev.entry_screen.trim();
            if entry.is_empty() {
                return Err(StrategyError::EmptyField {
                    field: format!("events[{i}].entry_screen"),
                });
            }
            if is_danger_identifier(entry) {
                return Err(StrategyError::ForbiddenDangerScreen {
                    context: format!("events[{i}].entry_screen"),
                    screen: entry.to_string(),
                });
            }
            let stage = ev.stage_code.trim();
            if stage.is_empty() {
                return Err(StrategyError::EmptyField {
                    field: format!("events[{i}].stage_code"),
                });
            }
            if is_danger_identifier(stage) {
                return Err(StrategyError::ForbiddenDangerScreen {
                    context: format!("events[{i}].stage_code"),
                    screen: stage.to_string(),
                });
            }
            if !(MIN_EVENT_STAGE_COST..=MAX_EVENT_STAGE_COST).contains(&ev.cost) {
                return Err(StrategyError::BudgetOutOfRange {
                    field: "events[].cost",
                    value: ev.cost as u64,
                    min: MIN_EVENT_STAGE_COST as u64,
                    max: MAX_EVENT_STAGE_COST as u64,
                });
            }
        }

        for (i, target) in self.depot_targets.iter().enumerate() {
            if target.material.trim().is_empty() {
                return Err(StrategyError::EmptyField {
                    field: format!("depot_targets[{i}].material"),
                });
            }
            let stage = target.recommended_stage.trim();
            if stage.is_empty() {
                return Err(StrategyError::EmptyField {
                    field: format!("depot_targets[{i}].recommended_stage"),
                });
            }
            if is_danger_identifier(stage) {
                return Err(StrategyError::ForbiddenDangerScreen {
                    context: format!("depot_targets[{i}].recommended_stage"),
                    screen: stage.to_string(),
                });
            }
        }

        Ok(())
    }

    /// 反序列化 JSON 并立即通过安全门禁校验。
    pub fn parse_and_validate(json: &str) -> Result<Self, StrategyError> {
        if json.trim().is_empty() {
            return Err(StrategyError::EmptyInput);
        }
        let bundle: Self =
            serde_json::from_str(json).map_err(|e| StrategyError::InvalidJson(e.to_string()))?;
        bundle.validate()?;
        Ok(bundle)
    }

    /// 从磁盘加载外置策略 JSON；文件缺失、IO 失败、语法错误或未过安全门禁时一律安全回退默认值。
    pub fn load_or_default(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|raw| Self::parse_and_validate(&raw).ok())
            .unwrap_or_default()
    }

    /// 按优先级选取最高优先级的活动关卡条目（优先级数值越大越优先）。
    pub fn preferred_event(&self) -> Option<&EventStageEntry> {
        self.events.iter().max_by_key(|ev| ev.priority)
    }
}

#[inline]
fn is_danger_identifier(value: &str) -> bool {
    value
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("danger_"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_path(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "mower_strategy_{tag}_{}_{nanos}.json",
            std::process::id()
        ))
    }

    #[test]
    fn valid_strategy_json_roundtrips_cleanly() {
        let bundle = StrategyBundle {
            schema_version: STRATEGY_SCHEMA_VERSION,
            base: BaseStrategy {
                collect_notifications: true,
                shift_tired_operators: true,
                visit_clues: false,
                use_drones: true,
                max_collect_taps: 8,
                max_rooms_per_run: 10,
                room_priorities: vec!["trading".into(), "factory".into()],
            },
            events: vec![EventStageEntry {
                event_id: "ss_2026_winter".into(),
                entry_screen: "event_hub".into(),
                stage_code: "EX-8".into(),
                cost: 18,
                priority: 100,
            }],
            depot_targets: vec![DepotMaterialTarget {
                material: "固源岩组".into(),
                min_stock: 50,
                recommended_stage: "1-7".into(),
            }],
        };

        let json = serde_json::to_string_pretty(&bundle).expect("序列化应成功");
        let parsed = StrategyBundle::parse_and_validate(&json).expect("合法策略应通过门禁");
        assert_eq!(parsed, bundle);
        assert_eq!(parsed.preferred_event().unwrap().stage_code, "EX-8");
    }

    #[test]
    fn rejects_wrong_schema_version_and_malformed_json() {
        assert_eq!(
            StrategyBundle::parse_and_validate("   "),
            Err(StrategyError::EmptyInput)
        );
        assert!(matches!(
            StrategyBundle::parse_and_validate("{broken"),
            Err(StrategyError::InvalidJson(_))
        ));

        let bad_ver = r#"{"schema_version": 2}"#;
        assert_eq!(
            StrategyBundle::parse_and_validate(bad_ver),
            Err(StrategyError::UnsupportedSchemaVersion {
                found: 2,
                expected: STRATEGY_SCHEMA_VERSION,
            })
        );
    }

    #[test]
    fn hard_blocks_any_danger_screen_prefix() {
        let poisoned = r#"{
            "schema_version": 1,
            "events": [
                {
                    "event_id": "bad",
                    "entry_screen": "danger_mall_recommend",
                    "stage_code": "1-7",
                    "cost": 6,
                    "priority": 10
                }
            ]
        }"#;
        assert!(matches!(
            StrategyBundle::parse_and_validate(poisoned),
            Err(StrategyError::ForbiddenDangerScreen { .. })
        ));

        // 大小写变体同样拦截
        let poisoned_upper = r#"{
            "schema_version": 1,
            "events": [
                {
                    "event_id": "bad_upper",
                    "entry_screen": "DANGER_PAY",
                    "stage_code": "1-7",
                    "cost": 6,
                    "priority": 10
                }
            ]
        }"#;
        assert!(matches!(
            StrategyBundle::parse_and_validate(poisoned_upper),
            Err(StrategyError::ForbiddenDangerScreen { .. })
        ));
    }

    #[test]
    fn rejects_out_of_range_budgets_and_stage_costs() {
        let too_many_taps = r#"{
            "schema_version": 1,
            "base": { "max_collect_taps": 13 }
        }"#;
        assert!(matches!(
            StrategyBundle::parse_and_validate(too_many_taps),
            Err(StrategyError::BudgetOutOfRange {
                field: "base.max_collect_taps",
                ..
            })
        ));

        let too_many_rooms = r#"{
            "schema_version": 1,
            "base": { "max_rooms_per_run": 17 }
        }"#;
        assert!(matches!(
            StrategyBundle::parse_and_validate(too_many_rooms),
            Err(StrategyError::BudgetOutOfRange {
                field: "base.max_rooms_per_run",
                ..
            })
        ));

        for invalid_cost in [0u32, 61u32] {
            let json = format!(
                r#"{{
                    "schema_version": 1,
                    "events": [{{
                        "event_id": "ev",
                        "entry_screen": "event_hub",
                        "stage_code": "OF-6",
                        "cost": {invalid_cost},
                        "priority": 1
                    }}]
                }}"#
            );
            assert!(matches!(
                StrategyBundle::parse_and_validate(&json),
                Err(StrategyError::BudgetOutOfRange {
                    field: "events[].cost",
                    ..
                })
            ));
        }
    }

    #[test]
    fn load_or_default_falls_back_safely_on_missing_or_invalid_files() {
        // 1) 不存在的文件 → 回落默认值
        let missing = unique_temp_path("missing");
        assert_eq!(
            StrategyBundle::load_or_default(&missing),
            StrategyBundle::default()
        );

        // 2) 非法内容文件 → 回落默认值
        let invalid_file = unique_temp_path("invalid");
        std::fs::write(&invalid_file, r#"{"schema_version": 99}"#).unwrap();
        assert_eq!(
            StrategyBundle::load_or_default(&invalid_file),
            StrategyBundle::default()
        );
        let _ = std::fs::remove_file(&invalid_file);

        // 3) 合法文件 → 正常载入
        let valid_file = unique_temp_path("valid");
        let custom = StrategyBundle {
            schema_version: STRATEGY_SCHEMA_VERSION,
            base: BaseStrategy {
                max_collect_taps: 4,
                visit_clues: false,
                ..Default::default()
            },
            ..Default::default()
        };
        std::fs::write(&valid_file, serde_json::to_string(&custom).unwrap()).unwrap();
        assert_eq!(StrategyBundle::load_or_default(&valid_file), custom);
        let _ = std::fs::remove_file(&valid_file);
    }
}
