//! 世界状态快照、账号账本与跨任务关注事项定义。
//!
//! 为什么把感知输出、OCR 结果与账本统一收拢为纯值 `WorldState`：
//! - 强类型日常任务（DailyTask）只读 `&WorldState` 做确定性决策，彻底隔离线程、模型与 Android 细节；
//! - 单测无需真机或 ONNX 模型，直接构造 `WorldState` 即可离线仿真整条任务状态机；
//! - `AttentionItem` / `AttentionLevel` 直接标注 UniFFI，便于运行结束或暂停时透出给 Kotlin 汇总通知。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::perception::motion::MotionState;
use crate::perception::ocr::{OcrBox, OcrLine};
use crate::perception::ui_encoder::UiPrediction;

/// Head B 四维正交界面状态标志（值域 `[0.0, 1.0]`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UiFlags {
    /// 全屏/半屏模态弹窗覆盖概率。
    pub modal_overlay: f32,
    /// 过渡/加载/跳过动画页概率。
    pub loading_trans: f32,
    /// 高危/付费/账户红线概率。
    pub danger_or_pay: f32,
    /// 顶部返回栏可见概率。
    pub has_back_bar: f32,
}

impl From<&UiPrediction> for UiFlags {
    fn from(pred: &UiPrediction) -> Self {
        Self {
            modal_overlay: pred.is_modal_overlay,
            loading_trans: pred.is_loading_trans,
            danger_or_pay: pred.is_danger_or_pay,
            has_back_bar: pred.has_back_bar,
        }
    }
}

/// 需要汇报给用户的关注事项级别（可跨 FFI 直接透出给 Kotlin）。
#[derive(
    uniffi::Enum, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize,
)]
pub enum AttentionLevel {
    /// 普通进度/摘要信息。
    Info,
    /// 高价值发现（例如公招 5★/6★ 稀有词条、完成关键目标）。
    Highlight,
    /// 异常/需人工介入（例如理智耗尽、代理未开启、识别失败停机）。
    Warning,
}

/// 单条可跨 FFI 透出给 Kotlin 通知栏/摘要卡片的关注事项。
#[derive(uniffi::Record, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionItem {
    pub task_id: String,
    pub level: AttentionLevel,
    pub title: String,
    pub detail: String,
    pub created_at_ms: u64,
}

/// 跨日常任务共享的账号运行期账本。
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccountLedger {
    /// 最近一次可信读取的 `(当前理智, 理智上限)`。
    pub sanity: Option<(u32, u32)>,
    /// 当前目标关卡单次理智消耗。
    pub stage_cost: Option<u32>,
    /// 当前关卡“代理指挥”勾选状态。
    pub proxy_auto_enabled: Option<bool>,
    /// 最近一次读取的信用点数。
    pub credit_points: Option<u32>,
    /// 待汇总给用户的关注事项列表（保持发现顺序）。
    pub attentions: Vec<AttentionItem>,
}

impl AccountLedger {
    /// 追加一条关注事项；若已存在同 `(task_id, title, detail)` 条目则去重，
    /// 仅在级别更高时提升 `level`，避免多帧重复检测把通知栏刷屏。
    ///
    /// 返回 `true` 表示新增条目，`false` 表示命中去重。
    pub fn push_attention(&mut self, item: AttentionItem) -> bool {
        if let Some(existing) = self
            .attentions
            .iter_mut()
            .find(|a| a.task_id == item.task_id && a.title == item.title && a.detail == item.detail)
        {
            if item.level > existing.level {
                existing.level = item.level;
            }
            return false;
        }
        self.attentions.push(item);
        true
    }
}

/// 异步 OCR 返回载荷类型：区分快速单行 ROI 识别、全屏检字与单帧多 ROI 批量识别。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum OcrResultKind {
    Line(OcrLine),
    Boxes(Vec<OcrBox>),
    /// 单帧共享同一份 RGBA 批量识别多个带标签 ROI 的结果列表。
    BatchLines(Vec<(String, OcrLine)>),
}

/// 绑定了 `screen_epoch` 的单次 OCR 结果快照。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrSnapshot {
    pub request_id: u64,
    pub screen_epoch: u64,
    pub key: String,
    pub result: OcrResultKind,
    pub collected_at_ms: u64,
    /// 该帧被采图时的墙钟时间戳（毫秒，供实时战斗 DP OCR 防旧帧回写）。
    #[serde(default)]
    pub captured_at_ms: u64,
}

impl OcrSnapshot {
    /// 若载荷为 `OcrResultKind::Line`，返回其引用。
    pub fn as_line(&self) -> Option<&OcrLine> {
        match &self.result {
            OcrResultKind::Line(line) => Some(line),
            OcrResultKind::Boxes(_) | OcrResultKind::BatchLines(_) => None,
        }
    }

    /// 若载荷为 `OcrResultKind::Boxes`，返回其切片引用。
    pub fn as_boxes(&self) -> Option<&[OcrBox]> {
        match &self.result {
            OcrResultKind::Boxes(boxes) => Some(boxes.as_slice()),
            OcrResultKind::Line(_) | OcrResultKind::BatchLines(_) => None,
        }
    }

    /// 若载荷为 `OcrResultKind::BatchLines`，返回带标签行结果切片引用。
    pub fn as_batch_lines(&self) -> Option<&[(String, OcrLine)]> {
        match &self.result {
            OcrResultKind::BatchLines(lines) => Some(lines.as_slice()),
            OcrResultKind::Line(_) | OcrResultKind::Boxes(_) => None,
        }
    }
}

/// 轻量化局部小控件探针快照（从当帧 RGBA 直接提取的纯值观测，绝不向 `WorldState` 泄漏像素）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LocalProbes {
    /// `stage_detail` 右下角「代理指挥」勾选框状态：`Some(true)` 已勾选、`Some(false)` 未勾选、`None` 当前屏不适用或未解锁。
    pub proxy_auto_checked: Option<bool>,
    /// `base_overview` 右上角铃铛是否处于待办高亮态（蓝底通知）。
    pub base_bell_active: Option<bool>,
    /// `base_overview` 左上角「进驻总览」是否存在橙色疲劳提示角标。
    pub base_assign_alert: Option<bool>,
    /// `base_assign_overview` / `base_room_assign` 中扫描到的低心情（红/橙色心情条）干员计数。
    pub low_mood_count: u8,
}

/// 供强类型 `DailyTask` 消费的纯值世界状态快照。
#[derive(Clone, Debug, Default)]
pub struct WorldState {
    /// 当前帧单调时间戳（毫秒）。
    pub now_ms: u64,
    /// 当前帧宽度（像素）。
    pub frame_w: u32,
    /// 当前帧高度（像素）。
    pub frame_h: u32,
    /// 经时序防抖后的稳定屏名；未知时为 `None`。
    pub stable_screen: Option<String>,
    /// 当前屏时代编号（与 `TemporalSmoother` 严格同步）。
    pub screen_epoch: u64,
    /// 进入当前稳定屏的时间戳（毫秒）。
    pub screen_entered_ms: u64,
    /// 单帧未经防抖的原始屏名（供诊断与局部提示）。
    pub raw_screen: Option<String>,
    /// 单帧 Top-1 原型余弦相似度。
    pub raw_similarity: f32,
    /// 本帧是否触发高危零延迟信号。
    pub danger_now: bool,
    /// Head B 四维正交标志。
    pub flags: UiFlags,
    /// 帧间运动与静止落定状态。
    pub motion: MotionState,
    /// 当前帧局部小控件视觉探针（代理勾选框 / 基建铃铛 / 疲劳红点 / 心情条）。
    pub probes: LocalProbes,
    /// 当前 `screen_epoch` 内已回填的 OCR 快照（按逻辑 `key` 索引，使用有序表保证遍历确定性）。
    pub ocr: BTreeMap<String, OcrSnapshot>,
}

impl WorldState {
    /// 在当前稳定屏已停留的时长（毫秒）。
    pub fn screen_dwell_ms(&self) -> u64 {
        self.now_ms.saturating_sub(self.screen_entered_ms)
    }

    /// 写入一条 OCR 快照；仅接收与当前 `screen_epoch` 一致的结果，防止过期结果污染决策。
    pub fn insert_ocr(&mut self, snapshot: OcrSnapshot) -> bool {
        if snapshot.screen_epoch != self.screen_epoch {
            return false;
        }
        self.ocr.insert(snapshot.key.clone(), snapshot);
        true
    }

    /// 清理所有不属于当前 `screen_epoch` 的历史 OCR 快照。
    pub fn prune_stale_ocr(&mut self) {
        let epoch = self.screen_epoch;
        self.ocr.retain(|_, snap| snap.screen_epoch == epoch);
    }

    /// 按逻辑 `key` 读取当前 `screen_epoch` 内的有效 OCR 快照。
    pub fn ocr_for(&self, key: &str) -> Option<&OcrSnapshot> {
        self.ocr
            .get(key)
            .filter(|snap| snap.screen_epoch == self.screen_epoch)
    }

    /// 便捷读取指定 `key` 的单行 ROI OCR 结果。
    pub fn ocr_line(&self, key: &str) -> Option<&OcrLine> {
        self.ocr_for(key).and_then(OcrSnapshot::as_line)
    }

    /// 便捷读取指定 `key` 的全屏 OCR 文本框切片。
    pub fn ocr_boxes(&self, key: &str) -> Option<&[OcrBox]> {
        self.ocr_for(key).and_then(OcrSnapshot::as_boxes)
    }

    /// 便捷读取指定 `key` 的批量带标签 ROI OCR 结果切片。
    pub fn ocr_batch_lines(&self, key: &str) -> Option<&[(String, OcrLine)]> {
        self.ocr_for(key).and_then(OcrSnapshot::as_batch_lines)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_push_attention_deduplicates_and_upgrades_level() {
        let mut ledger = AccountLedger::default();

        let added = ledger.push_attention(AttentionItem {
            task_id: "recruit".into(),
            level: AttentionLevel::Info,
            title: "高资词条".into(),
            detail: "高级资深干员".into(),
            created_at_ms: 100,
        });
        assert!(added);
        assert_eq!(ledger.attentions.len(), 1);

        // 同 (task_id, title, detail) 更高严重度：不重复追加，但升级 level
        let dup = ledger.push_attention(AttentionItem {
            task_id: "recruit".into(),
            level: AttentionLevel::Highlight,
            title: "高资词条".into(),
            detail: "高级资深干员".into(),
            created_at_ms: 200,
        });
        assert!(!dup);
        assert_eq!(ledger.attentions.len(), 1);
        assert_eq!(ledger.attentions[0].level, AttentionLevel::Highlight);
        assert_eq!(ledger.attentions[0].created_at_ms, 100);

        // 不同 detail 正常追加
        let added2 = ledger.push_attention(AttentionItem {
            task_id: "recruit".into(),
            level: AttentionLevel::Warning,
            title: "高资词条".into(),
            detail: "资深干员".into(),
            created_at_ms: 300,
        });
        assert!(added2);
        assert_eq!(ledger.attentions.len(), 2);
    }

    #[test]
    fn world_state_guards_ocr_by_screen_epoch() {
        let mut world = WorldState {
            now_ms: 1_500,
            screen_epoch: 3,
            screen_entered_ms: 1_000,
            ..Default::default()
        };
        assert_eq!(world.screen_dwell_ms(), 500);

        let stale = OcrSnapshot {
            request_id: 1,
            screen_epoch: 2,
            key: "sanity".into(),
            result: OcrResultKind::Line(OcrLine {
                text: "100/135".into(),
                score: 0.98,
                infer_ms: 12.0,
            }),
            collected_at_ms: 900,
            captured_at_ms: 850,
        };
        assert!(!world.insert_ocr(stale));
        assert!(world.ocr_line("sanity").is_none());

        let fresh = OcrSnapshot {
            request_id: 2,
            screen_epoch: 3,
            key: "sanity".into(),
            result: OcrResultKind::Line(OcrLine {
                text: "98/135".into(),
                score: 0.99,
                infer_ms: 11.0,
            }),
            collected_at_ms: 1_200,
            captured_at_ms: 1_150,
        };
        assert!(world.insert_ocr(fresh));
        assert_eq!(world.ocr_line("sanity").unwrap().text, "98/135");

        // 切屏后自动拒绝读取旧 epoch 快照，prune 后彻底清空
        world.screen_epoch = 4;
        assert!(world.ocr_line("sanity").is_none());
        world.prune_stale_ocr();
        assert!(world.ocr.is_empty());
    }
}
