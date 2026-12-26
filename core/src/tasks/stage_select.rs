//! 寻字选关子状态机（`StageSelectTask`）。
//!
//! 为什么用「入口分类路由 + 关卡地图局部 OCR 寻字 + 有界横向滑动」替代固定节点坐标：
//! - 明日方舟关卡地图支持自由平移，实测同一节点横坐标可漂移超 200px，写死坐标极易点空或误点邻关；
//! - 主线/资源收集/别传活动分属不同终端页签，先按关卡代号前缀路由到对应分类可大幅缩减搜索范围；
//! - 横向滑动严格限制次数（先左滑至多 3 次、再右滑至多 5 次），找遍仍未命中则写一条 `Warning` 关注项并干净跳过，
//!   遵守“宁停不乱点”且绝不陷入无限翻页死循环。

use crate::engine::task::{DailyTask, Expect, OcrRequest, TaskOutcome, TaskStep};
use crate::engine::world::{AccountLedger, AttentionItem, AttentionLevel, WorldState};
use crate::types::{FrameRateMode, Pos, NAV_BASE_H, NAV_BASE_W};
use crate::perception::ocr::select_best_text_match;
use crate::Action;

/// 关卡地图寻字 OCR 的逻辑键名。
pub const STAGE_MAP_OCR_KEY: &str = "stage_map_search";
/// 关卡地图寻字局部 ROI（避开顶部返回栏与底部状态条，降低 DBNet 推理延迟与误召回）。
pub const STAGE_MAP_SEARCH_ROI: [f32; 4] = [0.04, 0.12, 0.96, 0.88];
/// 关卡地图寻字 `det` 长边上限（960 可清晰召回 `1-7`/`CE-6` 等小型节点标号）。
pub const STAGE_MAP_OCR_MAX_SIDE: u32 = 960;

/// 导航到对应终端分类或关卡地图的总超时（毫秒）。
const NAV_TIMEOUT_MS: u64 = 25_000;
/// 单次 OCR 等待超时（毫秒），超时后视为本屏未能读出文本并允许进入有界滑动。
const OCR_WAIT_TIMEOUT_MS: u64 = 5_000;
/// 先向左视野方向（把右侧地图内容拉入屏幕）最多滑动次数。
const MAX_LEFT_SWIPES: u8 = 3;
/// 再向右视野方向（把左侧地图内容拉入屏幕）最多滑动次数。
const MAX_RIGHT_SWIPES: u8 = 5;
/// 在终端分类页尝试进入关卡地图的最大点击次数，防止分类未开放时无限重试。
const MAX_ENTRY_TAPS: u8 = 4;
/// 命中关卡节点后点击打开 `stage_detail` 的最大重试次数。
const MAX_STAGE_TAP_RETRIES: u8 = 2;

/// 按关卡代号前缀划分的终端入口分类。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageCategory {
    /// 资源收集本（龙门币/经验/红票/碳素/芯片等）。
    Resources,
    /// 主线主题曲关卡（含突袭/高难/教学等主线章节）。
    MainTheme,
    /// 别传、插曲与活动关卡。
    SideStory,
}

impl StageCategory {
    /// 对应 `MowerUIEncoder` 终端分类屏名。
    pub fn terminal_screen(self) -> &'static str {
        match self {
            StageCategory::Resources => "terminal_resources",
            StageCategory::MainTheme => "terminal_main_theme",
            StageCategory::SideStory => "terminal_side_story",
        }
    }

    /// 导航目标集合：已处于地图、对应分类或其直属子封面时均无需绕回终端。
    fn nav_goals(self) -> &'static [&'static str] {
        match self {
            StageCategory::Resources => &["stage_map", "terminal_resources"],
            StageCategory::MainTheme => &["stage_map", "chapter_cover", "terminal_main_theme"],
            StageCategory::SideStory => &["stage_map", "event_hub", "terminal_side_story"],
        }
    }
}

/// 根据关卡代号前缀推断其所属终端入口分类。
///
/// 规则优先级：
/// 1. `CE-`/`LS-`/`AP-`/`SK-`/`CA-`/`PR-` → 资源收集（`terminal_resources`）；
/// 2. 纯数字主线（如 `1-7`/`0-1`/`12-17`）及 `R8-`/`M8-`/`JT8-`/`S2-`/`H5-` 等主线编号 → 主题曲（`terminal_main_theme`）；
/// 3. 其余前缀（如 `UR-`/`EX-`/`OF-` 等活动关）→ 别传/插曲（`terminal_side_story`）。
pub fn classify_stage_category(stage_code: &str) -> StageCategory {
    let upper = stage_code.trim().to_ascii_uppercase();
    const RESOURCE_PREFIXES: &[&str] = &["CE-", "LS-", "AP-", "SK-", "CA-", "PR-"];
    if RESOURCE_PREFIXES.iter().any(|p| upper.starts_with(p)) {
        return StageCategory::Resources;
    }

    if let Some((prefix, _)) = upper.split_once('-') {
        if !prefix.is_empty() && prefix.chars().all(|c| c.is_ascii_digit()) {
            return StageCategory::MainTheme;
        }
        if matches!(prefix, "R8" | "M8" | "JT8") {
            return StageCategory::MainTheme;
        }
        if let Some(rest) = prefix
            .strip_prefix('S')
            .or_else(|| prefix.strip_prefix('H'))
        {
            if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                return StageCategory::MainTheme;
            }
        }
    }

    StageCategory::SideStory
}

/// 寻字选关状态机：负责将游戏界面稳定推进至指定关卡的 `stage_detail` 抽屉。
#[derive(Clone, Debug)]
pub struct StageSelectTask {
    stage_code: String,
    category: StageCategory,
    left_swipes: u8,
    right_swipes: u8,
    entry_taps: u8,
    stage_taps: u8,
    tapped_stage: bool,
    /// 记录最近一次已消费的 `(screen_epoch, request_id)`，防止同屏滑动后误用滑动前的旧 OCR 框。
    consumed_ocr: Option<(u64, u64)>,
    /// 本轮寻字请求开始等待 OCR 的时间戳（毫秒）。
    ocr_wait_since_ms: Option<u64>,
}

impl StageSelectTask {
    /// 构造指定关卡代号的寻字选关任务（自动清洗首尾空白）。
    pub fn new(stage_code: impl Into<String>) -> Self {
        let code = stage_code.into().trim().to_string();
        let category = classify_stage_category(&code);
        Self {
            stage_code: code,
            category,
            left_swipes: 0,
            right_swipes: 0,
            entry_taps: 0,
            stage_taps: 0,
            tapped_stage: false,
            consumed_ocr: None,
            ocr_wait_since_ms: None,
        }
    }

    /// 返回目标关卡代号。
    pub fn stage_code(&self) -> &str {
        &self.stage_code
    }

    /// 返回推断出的终端入口分类。
    pub fn category(&self) -> StageCategory {
        self.category
    }

    fn safe_frame(world: &WorldState) -> (u32, u32) {
        if world.frame_w == 0 || world.frame_h == 0 {
            (NAV_BASE_W, NAV_BASE_H)
        } else {
            (world.frame_w, world.frame_h)
        }
    }

    fn skip_with_warning(
        &self,
        world: &WorldState,
        ledger: &mut AccountLedger,
        title: String,
        detail: String,
    ) -> TaskStep {
        ledger.push_attention(AttentionItem {
            task_id: self.id().to_string(),
            level: AttentionLevel::Warning,
            title,
            detail: detail.clone(),
            created_at_ms: world.now_ms,
        });
        TaskStep::Finish(TaskOutcome::Skipped { reason: detail })
    }

    fn handle_stage_map(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
        // 地图刚进场或滑动惯性未停时直接 OCR 会读出残缺文本或点偏坐标，必须等待静止落定。
        if !world.motion.is_settled {
            return TaskStep::Wait {
                reason: format!("等待关卡地图稳定后搜寻 {}", self.stage_code),
                rate: FrameRateMode::Low,
            };
        }

        // 若此前已点过目标节点但仍停在地图，允许有限重试；耗尽后告警跳过，绝不死循环。
        if self.tapped_stage && self.stage_taps >= MAX_STAGE_TAP_RETRIES {
            return self.skip_with_warning(
                world,
                ledger,
                format!("无法打开目标关卡 {}", self.stage_code),
                format!(
                    "已点击 {} 共 {} 次但未进入关卡详情，已跳过",
                    self.stage_code, self.stage_taps
                ),
            );
        }

        // 读取本屏尚未消费的新 OCR 快照（滑动后屏名不变，依靠 `(screen_epoch, request_id)` 区分新旧结果）。
        let fresh_snap = world.ocr_for(STAGE_MAP_OCR_KEY).filter(|snap| {
            self.consumed_ocr != Some((snap.screen_epoch, snap.request_id))
                && snap.as_boxes().is_some()
        });

        let Some(snap) = fresh_snap else {
            let since = *self.ocr_wait_since_ms.get_or_insert(world.now_ms);
            if world.now_ms.saturating_sub(since) < OCR_WAIT_TIMEOUT_MS {
                return TaskStep::NeedOcr(OcrRequest::det_rec_roi(
                    STAGE_MAP_OCR_KEY,
                    STAGE_MAP_SEARCH_ROI,
                    STAGE_MAP_OCR_MAX_SIDE,
                ));
            }
            // OCR 等待超时时不再原地卡死，按本屏未命中处理并继续有界滑动。
            self.ocr_wait_since_ms = None;
            return self.next_bounded_swipe(world, ledger);
        };

        self.ocr_wait_since_ms = None;
        self.consumed_ocr = Some((snap.screen_epoch, snap.request_id));

        if let Some(boxes) = snap.as_boxes() {
            if let Some(matched) = select_best_text_match(boxes, &self.stage_code) {
                self.tapped_stage = true;
                self.stage_taps += 1;
                return TaskStep::Act {
                    action: Action::Tap {
                        x: matched.cx as f64,
                        y: matched.cy as f64,
                    },
                    expect: Expect::ScreenIn(&["stage_detail"]),
                    timeout_ms: 4_000,
                    label: format!("命中关卡 {}，点击打开详情", self.stage_code),
                };
            }
        }

        self.next_bounded_swipe(world, ledger)
    }

    fn next_bounded_swipe(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
        if self.left_swipes < MAX_LEFT_SWIPES {
            self.left_swipes += 1;
            return TaskStep::Act {
                action: Action::Swipe {
                    x0: 0.75,
                    y0: 0.50,
                    x1: 0.25,
                    y1: 0.50,
                    ms: 450,
                },
                expect: Expect::UiSettled { min_wait_ms: 700 },
                timeout_ms: 3_000,
                label: format!(
                    "地图未见 {}，向左搜索 ({}/{})",
                    self.stage_code, self.left_swipes, MAX_LEFT_SWIPES
                ),
            };
        }

        if self.right_swipes < MAX_RIGHT_SWIPES {
            self.right_swipes += 1;
            return TaskStep::Act {
                action: Action::Swipe {
                    x0: 0.25,
                    y0: 0.50,
                    x1: 0.75,
                    y1: 0.50,
                    ms: 450,
                },
                expect: Expect::UiSettled { min_wait_ms: 700 },
                timeout_ms: 3_000,
                label: format!(
                    "地图未见 {}，向右搜索 ({}/{})",
                    self.stage_code, self.right_swipes, MAX_RIGHT_SWIPES
                ),
            };
        }

        let total = self.left_swipes + self.right_swipes;
        self.skip_with_warning(
            world,
            ledger,
            format!("未找到目标关卡 {}", self.stage_code),
            format!(
                "在关卡地图横向搜索 {} 次后仍未找到 {}，已跳过",
                total, self.stage_code
            ),
        )
    }

    fn handle_category_entry(
        &mut self,
        world: &WorldState,
        ledger: &mut AccountLedger,
    ) -> TaskStep {
        if self.entry_taps >= MAX_ENTRY_TAPS {
            return self.skip_with_warning(
                world,
                ledger,
                format!("无法进入关卡 {} 所在地图", self.stage_code),
                format!(
                    "在分类页 {} 尝试进入地图 {} 次未果，已跳过",
                    self.category.terminal_screen(),
                    self.entry_taps
                ),
            );
        }

        let (fw, fh) = Self::safe_frame(world);
        self.entry_taps += 1;
        let (pos, label) = match world.stable_screen.as_deref() {
            Some("chapter_cover") => (
                Pos::Rel {
                    anchor: "rb",
                    dx: -226,
                    dy: -148,
                },
                format!("点击前往章节进入 {} 地图", self.stage_code),
            ),
            _ => (
                Pos::Rel {
                    anchor: "cc",
                    dx: 0,
                    dy: 40,
                },
                format!("点击分类入口进入 {} 地图", self.stage_code),
            ),
        };
        let (x, y) = pos.resolve(fw, fh);
        TaskStep::Act {
            action: Action::Tap { x, y },
            expect: Expect::ScreenIn(&["stage_map", "chapter_cover", "event_hub"]),
            timeout_ms: 4_000,
            label,
        }
    }
}

impl DailyTask for StageSelectTask {
    fn id(&self) -> &'static str {
        "stage_select"
    }

    fn label(&self) -> &'static str {
        "寻字选关"
    }

    fn reset(&mut self, _now_ms: u64) {
        self.left_swipes = 0;
        self.right_swipes = 0;
        self.entry_taps = 0;
        self.stage_taps = 0;
        self.tapped_stage = false;
        self.consumed_ocr = None;
        self.ocr_wait_since_ms = None;
    }

    fn on_resync(&mut self, _now_ms: u64) {
        // 遵守“恢复一律重同步”铁律：丢弃暂停前的 OCR 等待计时与旧扫描假设。
        self.ocr_wait_since_ms = None;
        self.consumed_ocr = None;
    }

    fn tick(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
        if self.stage_code.is_empty() {
            return TaskStep::Finish(TaskOutcome::Skipped {
                reason: "目标关卡代号为空，已跳过选关".into(),
            });
        }

        match world.stable_screen.as_deref() {
            // 仅在主动命中并点击目标节点后落入 `stage_detail` 才算成功，避免误把上一关抽屉当作目标关。
            Some("stage_detail") if self.tapped_stage => TaskStep::Finish(TaskOutcome::Done {
                summary: format!("已打开目标关卡 {}", self.stage_code),
            }),
            Some("stage_map") => self.handle_stage_map(world, ledger),
            Some("chapter_cover" | "event_hub") => self.handle_category_entry(world, ledger),
            Some(screen) if screen == self.category.terminal_screen() => {
                self.handle_category_entry(world, ledger)
            }
            _ => TaskStep::NavigateTo {
                goals: self.category.nav_goals(),
                timeout_ms: NAV_TIMEOUT_MS,
            },
        }
    }

    fn progress_summary(&self) -> String {
        if self.tapped_stage {
            format!("已点选 {}", self.stage_code)
        } else {
            format!(
                "搜寻 {} (滑 {}/{})",
                self.stage_code,
                self.left_swipes + self.right_swipes,
                MAX_LEFT_SWIPES + MAX_RIGHT_SWIPES
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perception::motion::MotionState;
    use crate::engine::world::{OcrResultKind, OcrSnapshot};
    use crate::perception::ocr::OcrBox;

    fn settled_world(now_ms: u64, screen: &str, epoch: u64) -> WorldState {
        WorldState {
            now_ms,
            frame_w: NAV_BASE_W,
            frame_h: NAV_BASE_H,
            stable_screen: Some(screen.to_string()),
            screen_epoch: epoch,
            motion: MotionState {
                changed_ratio: 0.0,
                still_for_ms: 400,
                is_settled: true,
            },
            ..Default::default()
        }
    }

    fn make_box(text: &str, cx: f32, cy: f32) -> OcrBox {
        OcrBox {
            text: text.to_string(),
            score: 0.98,
            x0: cx - 0.03,
            y0: cy - 0.02,
            x1: cx + 0.03,
            y1: cy + 0.02,
            cx,
            cy,
        }
    }

    #[test]
    fn prefix_routing_maps_resources_main_theme_and_side_story() {
        for code in ["CE-6", "LS-6", "AP-5", "SK-5", "CA-5", "PR-B-2", "ce-5"] {
            assert_eq!(
                classify_stage_category(code),
                StageCategory::Resources,
                "{code} 应路由至资源收集"
            );
            assert_eq!(
                classify_stage_category(code).terminal_screen(),
                "terminal_resources"
            );
        }

        for code in ["1-7", "0-1", "12-17", "R8-11", "S4-1", "H7-1", "JT8-3"] {
            assert_eq!(
                classify_stage_category(code),
                StageCategory::MainTheme,
                "{code} 应路由至主题曲"
            );
            assert_eq!(
                classify_stage_category(code).terminal_screen(),
                "terminal_main_theme"
            );
        }

        for code in ["UR-6", "EX-8", "OF-6", "SL-7"] {
            assert_eq!(
                classify_stage_category(code),
                StageCategory::SideStory,
                "{code} 应路由至别传/活动"
            );
            assert_eq!(
                classify_stage_category(code).terminal_screen(),
                "terminal_side_story"
            );
        }
    }

    #[test]
    fn ocr_box_precisely_taps_1_7_and_ce_6_into_stage_detail() {
        for (code, expected_goal, cx, cy) in [
            ("1-7", "terminal_main_theme", 0.54f32, 0.31f32),
            ("CE-6", "terminal_resources", 0.72f32, 0.62f32),
        ] {
            let mut task = StageSelectTask::new(code);
            let mut ledger = AccountLedger::default();
            task.reset(0);

            // 在主页时先导航至对应终端分类或地图
            let home = settled_world(1_000, "home", 1);
            match task.tick(&home, &mut ledger) {
                TaskStep::NavigateTo { goals, .. } => {
                    assert!(
                        goals.contains(&expected_goal),
                        "{code} 导航目标应包含 {expected_goal}: {goals:?}"
                    );
                }
                other => panic!("{code} 在主页应先导航，实得 {other:?}"),
            }

            // 到达 stage_map 后先请求局部 DetRec OCR
            let mut map = settled_world(2_000, "stage_map", 2);
            match task.tick(&map, &mut ledger) {
                TaskStep::NeedOcr(req) => {
                    assert_eq!(req.key, STAGE_MAP_OCR_KEY);
                    assert_eq!(req.roi, Some(STAGE_MAP_SEARCH_ROI));
                }
                other => panic!("{code} 在 stage_map 应先请求 OCR，实得 {other:?}"),
            }

            // 回填 OCR 文本框后精准点击目标节点中心
            map.insert_ocr(OcrSnapshot {
                request_id: 10,
                screen_epoch: 2,
                key: STAGE_MAP_OCR_KEY.into(),
                result: OcrResultKind::Boxes(vec![
                    make_box("1-6", 0.25, 0.40),
                    make_box(code, cx, cy),
                    make_box("1-8", 0.80, 0.45),
                ]),
                collected_at_ms: 2_200,
            });
            match task.tick(&map, &mut ledger) {
                TaskStep::Act {
                    action: Action::Tap { x, y },
                    expect: Expect::ScreenIn(screens),
                    ..
                } => {
                    assert!((x - cx as f64).abs() < 1e-6);
                    assert!((y - cy as f64).abs() < 1e-6);
                    assert!(screens.contains(&"stage_detail"));
                }
                other => panic!("{code} 命中后应精准点击节点，实得 {other:?}"),
            }

            // 切到 stage_detail 后干净完成
            let detail = settled_world(3_000, "stage_detail", 3);
            assert!(matches!(
                task.tick(&detail, &mut ledger),
                TaskStep::Finish(TaskOutcome::Done { .. })
            ));
        }
    }

    #[test]
    fn missing_stage_exits_boundedly_with_warning_attention() {
        let mut task = StageSelectTask::new("UR-9");
        let mut ledger = AccountLedger::default();
        task.reset(0);

        let mut now = 1_000u64;
        let mut swipe_count = 0usize;
        let mut req_id = 1u64;

        // 至多 3 次左滑 + 5 次右滑 = 8 次滑动，第 9 次扫描未命中必须干净 Skipped
        loop {
            let mut world = settled_world(now, "stage_map", 5);
            // 每次先发出 NeedOcr
            let step1 = task.tick(&world, &mut ledger);
            assert!(matches!(step1, TaskStep::NeedOcr(_)));

            // 回填不含 UR-9 的 OCR 结果
            now += 300;
            world.now_ms = now;
            world.insert_ocr(OcrSnapshot {
                request_id: req_id,
                screen_epoch: 5,
                key: STAGE_MAP_OCR_KEY.into(),
                result: OcrResultKind::Boxes(vec![make_box("UR-1", 0.30, 0.50)]),
                collected_at_ms: now,
            });
            req_id += 1;

            match task.tick(&world, &mut ledger) {
                TaskStep::Act {
                    action: Action::Swipe { .. },
                    ..
                } => {
                    swipe_count += 1;
                    assert!(
                        swipe_count <= (MAX_LEFT_SWIPES + MAX_RIGHT_SWIPES) as usize,
                        "滑动次数不得超过有界上限"
                    );
                    now += 1_000;
                }
                TaskStep::Finish(TaskOutcome::Skipped { reason }) => {
                    assert!(reason.contains("UR-9"));
                    break;
                }
                other => panic!("意外步骤: {other:?}"),
            }
        }

        assert_eq!(swipe_count, (MAX_LEFT_SWIPES + MAX_RIGHT_SWIPES) as usize);
        assert_eq!(ledger.attentions.len(), 1);
        assert_eq!(ledger.attentions[0].level, AttentionLevel::Warning);
        assert!(ledger.attentions[0].title.contains("UR-9"));
    }
}
