//! 寻字选关可组合协程与任务包装（`select_stage` / `StageSelectTask`）。
//!
//! 为什么把核心寻字逻辑拆为可组合 `async fn select_stage(&TaskCtx, &str)` 而非 `CoroTask` 套娃：
//! - `FarmSanityTask` 在同一个 `TaskCtx` 下直接 `.await?` 调用，共享账本、OCR 去重表与 `Resync` 退栈通道，
//!   彻底消除双层状态机嵌套与重复重同步维护成本；
//! - `StageSelectTask` 作为薄包装挂载 `CoroTask`，保留全部原有公开构造签名与独立调度能力；
//! - 横向滑动严格限制次数（先左滑至多 3 次、再右滑至多 5 次），叠加相邻页 OCR 文本集合指纹判底提前收敛，
//!   找遍仍未命中则写一条 `Warning` 关注项并干净 `Skipped`，遵守“宁停不乱点”。

use crate::engine::coro::{CoroResult, CoroTask, ResyncCause, StepErr, TaskCtx};
use crate::engine::task::{DailyTask, Expect, LastStepFeedback, OcrRequest, TaskOutcome, TaskStep};
use crate::engine::world::{AccountLedger, AttentionItem, AttentionLevel, WorldState};
use crate::perception::ocr::{select_best_text_match, OcrBox};
use crate::types::{FrameRateMode, Pos, StopReason};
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
/// 独立运行 `StageSelectTask` 时允许的最大非预期漂移重同步次数。
const MAX_DRIFT_RESYNCS: u32 = 5;

const SWIPE_LEFT: Action = Action::Swipe {
    x0: 0.75,
    y0: 0.50,
    x1: 0.25,
    y1: 0.50,
    ms: 450,
};

const SWIPE_RIGHT: Action = Action::Swipe {
    x0: 0.25,
    y0: 0.50,
    x1: 0.75,
    y1: 0.50,
    ms: 450,
};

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

/// 可组合寻字选关协程的结束语义（供 `StageSelectTask` 与 `FarmSanityTask` 共享）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageSelectOutcome {
    /// 已在地图中命中目标节点并成功打开 `stage_detail`。
    Selected,
    /// 目标代号为空、入口不可达、地图搜遍/滑到底未命中或点击未打开详情。
    NotFound { reason: String },
}

/// 在调用方共享的 `TaskCtx` 下执行寻字选关，将界面推进至指定关卡的 `stage_detail`。
///
/// 遇外部重同步或画面非预期漂移时直接返回 `Err(StepErr::Resync(..))`，由外层任务的 `checkpoint` 统一退栈收敛。
pub async fn select_stage(ctx: &TaskCtx, stage_code: &str) -> CoroResult<StageSelectOutcome> {
    let code = stage_code.trim();
    if code.is_empty() {
        return Ok(StageSelectOutcome::NotFound {
            reason: "目标关卡代号为空，已跳过选关".into(),
        });
    }

    let category = classify_stage_category(code);
    let terminal_screen = category.terminal_screen();
    let mut entry_taps = 0u8;

    // 1. 路由到对应终端分类并推进至关卡地图 `stage_map`
    while !ctx.is_screen("stage_map") {
        let on_entry = ctx.with_world(|w| {
            matches!(
                w.stable_screen.as_deref(),
                Some("chapter_cover" | "event_hub")
            ) || w.stable_screen.as_deref() == Some(terminal_screen)
        });
        if !on_entry {
            ctx.goto(category.nav_goals(), NAV_TIMEOUT_MS).await?;
            continue;
        }

        if entry_taps >= MAX_ENTRY_TAPS {
            return Ok(warn_not_found(
                ctx,
                format!("无法进入关卡 {code} 所在地图"),
                format!("在分类页 {terminal_screen} 尝试进入地图 {entry_taps} 次未果，已跳过"),
            ));
        }

        entry_taps += 1;
        let (pos, label) = if ctx.is_screen("chapter_cover") {
            (
                Pos::Rel {
                    anchor: "rb",
                    dx: -226,
                    dy: -148,
                },
                format!("点击前往章节进入 {code} 地图"),
            )
        } else {
            (
                Pos::Rel {
                    anchor: "cc",
                    dx: 0,
                    dy: 40,
                },
                format!("点击分类入口进入 {code} 地图"),
            )
        };
        ctx.set_phase(label.clone());
        ctx.tap(
            pos,
            Expect::ScreenIn(&["stage_map", "chapter_cover", "event_hub"]),
            4_000,
            label,
        )
        .await?;
    }

    // 2. 在 `stage_map` 上边落定边局部 OCR 寻字，未命中时按「先左滑 ≤3 次，再右滑 ≤5 次」+ 相邻页指纹判底收敛
    let mut left_swipes = 0u8;
    let mut right_swipes = 0u8;
    let mut sweeping_left = true;
    let mut stage_taps = 0u8;
    let mut prev_fingerprint: Option<Vec<String>> = None;
    let total_budget = MAX_LEFT_SWIPES + MAX_RIGHT_SWIPES;

    loop {
        if !ctx.is_screen("stage_map") {
            return Err(StepErr::Resync(ResyncCause::Drift));
        }
        ctx.set_phase(format!(
            "搜寻 {code} (滑 {}/{})",
            left_swipes + right_swipes,
            total_budget
        ));

        let snap = ctx
            .ocr(
                OcrRequest::det_rec_roi(
                    STAGE_MAP_OCR_KEY,
                    STAGE_MAP_SEARCH_ROI,
                    STAGE_MAP_OCR_MAX_SIDE,
                ),
                OCR_WAIT_TIMEOUT_MS,
            )
            .await?;

        if let Some(ref s) = snap {
            if let Some(boxes) = s.as_boxes() {
                // 若当前画面被视觉编码器误判为 stage_map，但 OCR 明确检出「前往章节」按钮，
                // 直接点击该按钮进入真实关卡地图并重置指纹（兼容未见过的新章节封面）。
                if entry_taps < MAX_ENTRY_TAPS {
                    if let Some(enter_btn) = boxes
                        .iter()
                        .find(|b| b.score >= 0.85 && b.text.contains("前往章节"))
                    {
                        entry_taps += 1;
                        prev_fingerprint = None;
                        ctx.set_phase(format!("点击前往章节进入 {code} 地图"));
                        ctx.act(
                            Action::Tap {
                                x: enter_btn.cx as f64,
                                y: enter_btn.cy as f64,
                            },
                            Expect::UiSettled { min_wait_ms: 1_500 },
                            4_000,
                            format!("OCR 检出前往章节，点击进入 {code} 地图"),
                        )
                        .await?;
                        continue;
                    }
                }
                if let Some(matched) = select_best_text_match(boxes, code) {
                    stage_taps += 1;
                    ctx.set_phase(format!("已点选 {code}"));
                    ctx.act(
                        Action::Tap {
                            x: matched.cx as f64,
                            y: matched.cy as f64,
                        },
                        Expect::ScreenIn(&["stage_detail"]),
                        4_000,
                        format!("命中关卡 {code}，点击打开详情"),
                    )
                    .await?;
                    if ctx.is_screen("stage_detail") {
                        return Ok(StageSelectOutcome::Selected);
                    }
                    if !ctx.is_screen("stage_map") {
                        return Err(StepErr::Resync(ResyncCause::Drift));
                    }
                    if stage_taps >= MAX_STAGE_TAP_RETRIES {
                        return Ok(warn_not_found(
                            ctx,
                            format!("无法打开目标关卡 {code}"),
                            format!(
                                "已点击 {code} 共 {stage_taps} 次但未进入关卡详情，已跳过"
                            ),
                        ));
                    }
                    // 点击未打开详情但仍在地图上：清空指纹基线并重扫重试一次
                    prev_fingerprint = None;
                    continue;
                }

                // 未命中：按相邻页 OCR 文本集合指纹判断是否已经滑到地图边缘
                let fp = boxes_fingerprint(boxes);
                if !fp.is_empty() && prev_fingerprint.as_ref() == Some(&fp) {
                    if sweeping_left && left_swipes > 0 {
                        // 左滑已触底，提前切向右滑，保留当前页指纹以检测右向是否同样未动
                        sweeping_left = false;
                    } else if !sweeping_left && right_swipes > 0 {
                        let total = left_swipes + right_swipes;
                        return Ok(warn_not_found(
                            ctx,
                            format!("未找到目标关卡 {code}"),
                            format!(
                                "在关卡地图横向搜索 {total} 次后已滑到底仍未找到 {code}，已跳过"
                            ),
                        ));
                    }
                }
                if !fp.is_empty() {
                    prev_fingerprint = Some(fp);
                }
            }
        }

        // 执行下一跳有界横向滑动
        if sweeping_left && left_swipes < MAX_LEFT_SWIPES {
            left_swipes += 1;
            ctx.set_phase(format!(
                "搜寻 {code} (滑 {}/{})",
                left_swipes + right_swipes,
                total_budget
            ));
            ctx.act(
                SWIPE_LEFT,
                Expect::UiSettled { min_wait_ms: 700 },
                3_000,
                format!("地图未见 {code}，向左搜索 ({left_swipes}/{MAX_LEFT_SWIPES})"),
            )
            .await?;
        } else if right_swipes < MAX_RIGHT_SWIPES {
            sweeping_left = false;
            right_swipes += 1;
            ctx.set_phase(format!(
                "搜寻 {code} (滑 {}/{})",
                left_swipes + right_swipes,
                total_budget
            ));
            ctx.act(
                SWIPE_RIGHT,
                Expect::UiSettled { min_wait_ms: 700 },
                3_000,
                format!("地图未见 {code}，向右搜索 ({right_swipes}/{MAX_RIGHT_SWIPES})"),
            )
            .await?;
        } else {
            let total = left_swipes + right_swipes;
            return Ok(warn_not_found(
                ctx,
                format!("未找到目标关卡 {code}"),
                format!("在关卡地图横向搜索 {total} 次后仍未找到 {code}，已跳过"),
            ));
        }
    }
}

fn boxes_fingerprint(boxes: &[OcrBox]) -> Vec<String> {
    let mut fp: Vec<String> = boxes
        .iter()
        .map(|b| b.text.trim().to_string())
        .filter(|t| !t.is_empty())
        .collect();
    fp.sort();
    fp
}

fn warn_not_found(ctx: &TaskCtx, title: String, detail: String) -> StageSelectOutcome {
    ctx.push_attention(AttentionItem {
        task_id: "stage_select".into(),
        level: AttentionLevel::Warning,
        title,
        detail: detail.clone(),
        created_at_ms: ctx.now_ms(),
    });
    StageSelectOutcome::NotFound { reason: detail }
}

/// 寻字选关日常任务（薄包装 `CoroTask`，内部直接驱动 `select_stage`）。
pub struct StageSelectTask {
    stage_code: String,
    category: StageCategory,
    inner: CoroTask,
}

impl StageSelectTask {
    /// 构造指定关卡代号的寻字选关任务（自动清洗首尾空白）。
    pub fn new(stage_code: impl Into<String>) -> Self {
        let code = stage_code.into().trim().to_string();
        let category = classify_stage_category(&code);
        let code_for_coro = code.clone();
        let inner = CoroTask::new("stage_select", "寻字选关", "战", move |ctx, _now_ms| {
            let stage = code_for_coro.clone();
            async move { run_stage_select_task(ctx, stage).await }
        });
        Self {
            stage_code: code,
            category,
            inner,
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
}

async fn run_stage_select_task(ctx: TaskCtx, stage_code: String) -> TaskOutcome {
    let mut drift_budget = MAX_DRIFT_RESYNCS;
    loop {
        match select_stage(&ctx, &stage_code).await {
            Ok(StageSelectOutcome::Selected) => {
                ctx.set_phase(format!("已打开目标关卡 {stage_code}"));
                return TaskOutcome::Done {
                    summary: format!("已打开目标关卡 {stage_code}"),
                };
            }
            Ok(StageSelectOutcome::NotFound { reason }) => {
                return TaskOutcome::Skipped { reason };
            }
            Err(StepErr::Resync(ResyncCause::External)) => {
                // 外部切后台/亮屏恢复：不扣漂移预算，回到 checkpoint 重新对账寻字
            }
            Err(StepErr::Resync(ResyncCause::Drift)) => {
                if drift_budget == 0 {
                    return TaskOutcome::Failed {
                        stop: StopReason::StepStuck,
                        detail: format!("寻字选关 {stage_code} 连续非预期跳屏重同步超过上限"),
                    };
                }
                drift_budget -= 1;
            }
            Err(StepErr::Fatal { stop, detail }) => {
                return TaskOutcome::Failed { stop, detail };
            }
        }
    }
}

impl DailyTask for StageSelectTask {
    fn id(&self) -> &'static str {
        self.inner.id()
    }

    fn label(&self) -> &'static str {
        self.inner.label()
    }

    fn status_glyph(&self) -> &'static str {
        self.inner.status_glyph()
    }

    fn allowed_modals(&self) -> &'static [&'static str] {
        self.inner.allowed_modals()
    }

    fn reset(&mut self, now_ms: u64) {
        self.inner.reset(now_ms);
    }

    fn on_resync(&mut self, now_ms: u64) {
        self.inner.on_resync(now_ms);
    }

    fn on_drift_resync(&mut self, now_ms: u64) {
        self.inner.on_drift_resync(now_ms);
    }

    fn on_step_feedback(&mut self, feedback: LastStepFeedback) {
        self.inner.on_step_feedback(feedback);
    }

    fn tick(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
        self.inner.tick(world, ledger)
    }

    fn progress_summary(&self) -> String {
        self.inner.progress_summary()
    }

    fn frame_rate_hint(&self) -> FrameRateMode {
        self.inner.frame_rate_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::world::{OcrResultKind, OcrSnapshot};
    use crate::perception::motion::MotionState;
    use crate::types::{NAV_BASE_H, NAV_BASE_W};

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
                captured_at_ms: 0,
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

        // 每页返回不同关卡列表，验证至多 3 次左滑 + 5 次右滑 = 8 次滑动后干净 Skipped
        loop {
            let mut world = settled_world(now, "stage_map", 5);
            let step1 = task.tick(&world, &mut ledger);
            assert!(matches!(step1, TaskStep::NeedOcr(_)));

            now += 300;
            world.now_ms = now;
            world.insert_ocr(OcrSnapshot {
                request_id: req_id,
                screen_epoch: 5,
                key: STAGE_MAP_OCR_KEY.into(),
                result: OcrResultKind::Boxes(vec![make_box(&format!("UR-X{req_id}"), 0.30, 0.50)]),
                collected_at_ms: now,
                captured_at_ms: 0,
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

    #[test]
    fn identical_adjacent_page_fingerprints_converge_early_before_max_swipes() {
        let mut task = StageSelectTask::new("UR-9");
        let mut ledger = AccountLedger::default();
        task.reset(0);

        let mut now = 1_000u64;
        let mut swipe_count = 0usize;
        let mut req_id = 1u64;

        // 连续返回完全相同的文本集合，验证左右各试滑 1 次即判定触底提前收敛（2 次 < 8 次）
        loop {
            let mut world = settled_world(now, "stage_map", 5);
            assert!(matches!(task.tick(&world, &mut ledger), TaskStep::NeedOcr(_)));

            now += 300;
            world.now_ms = now;
            world.insert_ocr(OcrSnapshot {
                request_id: req_id,
                screen_epoch: 5,
                key: STAGE_MAP_OCR_KEY.into(),
                result: OcrResultKind::Boxes(vec![make_box("UR-1", 0.30, 0.50)]),
                collected_at_ms: now,
                captured_at_ms: 0,
            });
            req_id += 1;

            match task.tick(&world, &mut ledger) {
                TaskStep::Act {
                    action: Action::Swipe { .. },
                    ..
                } => {
                    swipe_count += 1;
                    now += 1_000;
                }
                TaskStep::Finish(TaskOutcome::Skipped { reason }) => {
                    assert!(reason.contains("UR-9"));
                    break;
                }
                other => panic!("意外步骤: {other:?}"),
            }
        }

        assert_eq!(swipe_count, 2, "相邻页指纹一致应在左右各试滑 1 次后提前收敛");
        assert_eq!(ledger.attentions.len(), 1);
        assert_eq!(ledger.attentions[0].level, AttentionLevel::Warning);
    }

    #[test]
    fn external_resync_recovers_and_completes_stage_selection() {
        let mut task = StageSelectTask::new("1-7");
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 在 stage_map 发出初次 OCR 请求后触发外部切后台重同步
        let map1 = settled_world(1_000, "stage_map", 2);
        assert!(matches!(task.tick(&map1, &mut ledger), TaskStep::NeedOcr(_)));

        task.on_resync(2_000);
        // 恢复首帧若仍在平滑收敛（None），应等待而不空转退栈
        let mut recovering = settled_world(2_200, "home", 3);
        recovering.stable_screen = None;
        assert!(matches!(
            task.tick(&recovering, &mut ledger),
            TaskStep::Wait { .. }
        ));

        // 收敛回 home 后，应自动重新导航回主线分类/地图
        let home = settled_world(2_600, "home", 3);
        assert!(matches!(
            task.tick(&home, &mut ledger),
            TaskStep::NavigateTo { goals, .. } if goals.contains(&"terminal_main_theme")
        ));

        // 重新进入 stage_map 后正常识别并精准点击 1-7 → 完成
        let mut map2 = settled_world(3_500, "stage_map", 4);
        assert!(matches!(task.tick(&map2, &mut ledger), TaskStep::NeedOcr(_)));
        map2.insert_ocr(OcrSnapshot {
            request_id: 20,
            screen_epoch: 4,
            key: STAGE_MAP_OCR_KEY.into(),
            result: OcrResultKind::Boxes(vec![make_box("1-7", 0.54, 0.31)]),
            collected_at_ms: 3_700,
            captured_at_ms: 0,
        });
        assert!(matches!(
            task.tick(&map2, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { x, y },
                ..
            } if (x - 0.54).abs() < 1e-6 && (y - 0.31).abs() < 1e-6
        ));

        let detail = settled_world(4_500, "stage_detail", 5);
        assert!(matches!(
            task.tick(&detail, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done { .. })
        ));
    }

    #[test]
    fn ocr_enter_chapter_button_self_heals_misclassified_chapter_cover() {
        let mut task = StageSelectTask::new("0-1");
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 视觉编码器把未见过的章节封面误判为 stage_map，但 OCR 检出「前往章节」按钮
        let mut world = settled_world(1_000, "stage_map", 2);
        assert!(matches!(task.tick(&world, &mut ledger), TaskStep::NeedOcr(_)));
        world.insert_ocr(OcrSnapshot {
            request_id: 1,
            screen_epoch: 2,
            key: STAGE_MAP_OCR_KEY.into(),
            result: OcrResultKind::Boxes(vec![make_box("前往章节", 0.909, 0.858)]),
            collected_at_ms: 1_200,
            captured_at_ms: 0,
        });
        assert!(matches!(
            task.tick(&world, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { x, y },
                ..
            } if (x - 0.909).abs() < 1e-6 && (y - 0.858).abs() < 1e-6
        ));

        // 点入真实关卡地图后正常 OCR 找到 0-1 并打开详情
        let mut map = settled_world(3_000, "stage_map", 2);
        assert!(matches!(task.tick(&map, &mut ledger), TaskStep::NeedOcr(_)));
        map.insert_ocr(OcrSnapshot {
            request_id: 2,
            screen_epoch: 2,
            key: STAGE_MAP_OCR_KEY.into(),
            result: OcrResultKind::Boxes(vec![make_box("0-1", 0.500, 0.477)]),
            collected_at_ms: 3_200,
            captured_at_ms: 0,
        });
        assert!(matches!(
            task.tick(&map, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { x, y },
                ..
            } if (x - 0.500).abs() < 1e-6 && (y - 0.477).abs() < 1e-6
        ));
        let detail = settled_world(4_000, "stage_detail", 3);
        assert!(matches!(
            task.tick(&detail, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done { .. })
        ));
    }
}
