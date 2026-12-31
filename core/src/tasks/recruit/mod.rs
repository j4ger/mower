//! 公开招募自动化日常任务（`RecruitTask`，基于 `CoroTask` 零运行时协程）。
//!
//! 为什么迁至 `CoroTask` 并保持非阻塞 `AttentionItem` 保留策略：
//! - 公开招募包含 4 个独立槽位，顺序执行「大厅扫菜 → 收菜/跳动画 → 进空槽读 5 词条 → 组合决策 → 调时长确认」；
//!   通过外层 `checkpoint` + `DurableProgress` 隔离已处理/已刷新槽位与瞬时点击序列，切后台重同步绝不重复提交；
//! - 遇到「高级资深干员」「资深干员」或 5★+ 稀有保底时，绝不点选词条、绝不刷新、绝不提交，
//!   立即写入 `AttentionLevel::Highlight` 关注项并 `Action::Back` 保留该槽位，继续处理其余槽位；
//! - 选词条面板为居中模态框，蓝底「✓」确认按钮与「刷新标签」按钮已对照 21:9/20:9/16:9 实机帧像素标定。

pub mod data;
pub mod solver;

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use crate::engine::coro::{CoroResult, CoroTask, ResyncCause, StepErr, TaskCtx};
use crate::engine::task::{DailyTask, Expect, LastStepFeedback, OcrRequest, TaskOutcome, TaskStep};
use crate::engine::world::{AccountLedger, AttentionItem, AttentionLevel, WorldState};
use crate::perception::ocr::OcrBox;
use crate::tasks::recruit::solver::{
    decide_recruit, normalize_tag, RecruitDecision, RecruitDuration,
};
use crate::types::{FrameRateMode, Pos, StopReason};
use crate::Action;

/// 公招大厅 4 槽位扫描 OCR 键。
pub const OCR_KEY_RECRUIT_LOBBY: &str = "recruit_lobby";
/// 公招大厅 4 槽位全区 ROI（覆盖 2×2 网格所有槽位按钮）。
pub const RECRUIT_LOBBY_ROI: [f32; 4] = [0.04, 0.16, 0.96, 0.92];
/// 选词条界面 5 个标签按钮区域 OCR 键。
pub const OCR_KEY_RECRUIT_TAGS: &str = "recruit_tags";
/// 选词条界面 5 标签按钮区 ROI（按 Unity CanvasScaler 居中面板标定）。
pub const RECRUIT_TAGS_ROI: [f32; 4] = [0.22, 0.44, 0.78, 0.76];
/// 公招局部 `DetRec` 长边上限。
pub const RECRUIT_OCR_MAX_SIDE: u32 = 768;

const NAV_TIMEOUT_MS: u64 = 25_000;
const OCR_WAIT_TIMEOUT_MS: u64 = 5_000;
const MAX_SLOT_COUNT: usize = 4;
/// 单个槽位最多尝试点入次数，防止招聘许可不足时反复点空槽死循环。
const MAX_ENTER_RETRIES: u8 = 2;
/// 最大允许非预期漂移重同步次数。
const MAX_DRIFT_RESYNCS: u32 = 5;

/// 选词条居中面板右下蓝底「✓」确认提交按钮（经 2352×1008 实机帧标定，全宽高比正中蓝底 ✓）。
const RECRUIT_CONFIRM_BTN: Pos = Pos::Rel {
    anchor: "c",
    dx: 470,
    dy: 305,
};
/// 选词条居中面板右侧「点击刷新标签」按钮（实机居中面板标定）。
const RECRUIT_REFRESH_BTN: Pos = Pos::Rel {
    anchor: "c",
    dx: 455,
    dy: 70,
};
/// 刷新标签二次确认弹窗右侧「✓」按钮。
const RECRUIT_REFRESH_CONFIRM_BTN: Pos = Pos::Rel {
    anchor: "cc",
    dx: 240,
    dy: 170,
};

#[derive(Clone)]
struct RecruitMetrics {
    recruited: Arc<AtomicU32>,
    preserved: Arc<AtomicU32>,
}

/// 跨 `Resync` 持久保留的槽位事实（丢弃半途点击序列，但绝不遗忘已保留/已提交/已刷新槽位）。
#[derive(Default)]
struct DurableProgress {
    handled_slots: [bool; MAX_SLOT_COUNT],
    refreshed_slots: [bool; MAX_SLOT_COUNT],
    claimed_count: u32,
    recruited_count: u32,
    preserved_count: u32,
}

impl DurableProgress {
    fn epoch(&self) -> (u8, u8, u32, u32, u32) {
        let handled_mask = self
            .handled_slots
            .iter()
            .enumerate()
            .fold(0u8, |acc, (i, &v)| acc | (u8::from(v) << i));
        let refreshed_mask = self
            .refreshed_slots
            .iter()
            .enumerate()
            .fold(0u8, |acc, (i, &v)| acc | (u8::from(v) << i));
        (
            handled_mask,
            refreshed_mask,
            self.claimed_count,
            self.recruited_count,
            self.preserved_count,
        )
    }

    fn finish_summary(&self) -> String {
        format!(
            "公招完成：收菜 {} / 招募 {} / 保留稀有 {}",
            self.claimed_count, self.recruited_count, self.preserved_count
        )
    }
}

/// 公开招募自动化任务（内部由 `CoroTask` 零运行时协程驱动）。
pub struct RecruitTask {
    inner: CoroTask,
    metrics: RecruitMetrics,
}

impl RecruitTask {
    /// 构造公开招募任务。`max_slots` 自动夹紧到 `1..=4`。
    pub fn new(max_slots: u8, allow_refresh: bool) -> Self {
        let clamped = (max_slots as usize).clamp(1, MAX_SLOT_COUNT);
        let metrics = RecruitMetrics {
            recruited: Arc::new(AtomicU32::new(0)),
            preserved: Arc::new(AtomicU32::new(0)),
        };
        let metrics_for_coro = metrics.clone();
        let inner = CoroTask::new("recruit", "公开招募", "招", move |ctx, _now_ms| {
            let metrics = metrics_for_coro.clone();
            async move { run_recruit(ctx, clamped, allow_refresh, metrics).await }
        });
        Self { inner, metrics }
    }

    /// 已被保留（含高资/资深/5★+ 保底）的槽位数量。
    pub fn preserved_count(&self) -> u32 {
        self.metrics.preserved.load(Ordering::Relaxed)
    }

    /// 已成功发起招募的槽位数量。
    pub fn recruited_count(&self) -> u32 {
        self.metrics.recruited.load(Ordering::Relaxed)
    }
}

/// 按 2×2 网格象限将大厅中 OCR 框坐标映射到 `0..4` 槽位索引。
fn slot_index_from_xy(cx: f32, cy: f32) -> usize {
    let col = usize::from(cx >= 0.50);
    let row = usize::from(cy >= 0.54);
    row * 2 + col
}

/// 按 Unity `CanvasScaler` 标定的 4 个空槽位备用锚点（用于点击大厅未生效时有限重试）。
fn slot_fallback_anchor(slot_idx: usize) -> Pos {
    match slot_idx {
        0 => Pos::Rel {
            anchor: "lc",
            dx: 420,
            dy: -160,
        },
        1 => Pos::Rel {
            anchor: "rc",
            dx: -420,
            dy: -160,
        },
        2 => Pos::Rel {
            anchor: "lc",
            dx: 420,
            dy: 200,
        },
        _ => Pos::Rel {
            anchor: "rc",
            dx: -420,
            dy: 200,
        },
    }
}

/// 生成从默认 `01:00` 调整到目标招募时长的点击序列。
fn duration_taps_for(duration: &RecruitDuration) -> Vec<(Pos, &'static str)> {
    // 选词条页默认 01:00：
    // - 9:00 只需点 1 次「时-」即可环绕到 09:00；
    // - 3:50 需要点 2 次「时+」（01→03）+ 5 次「分+」（00→50）。
    let hour_minus = Pos::Rel {
        anchor: "cc",
        dx: -175,
        dy: -115,
    };
    let hour_plus = Pos::Rel {
        anchor: "cc",
        dx: -175,
        dy: -265,
    };
    let min_plus = Pos::Rel {
        anchor: "cc",
        dx: 45,
        dy: -265,
    };
    match duration {
        RecruitDuration::H9_00 => vec![(hour_minus, "调时长：时-（01:00 → 09:00）")],
        RecruitDuration::H3_50 => vec![
            (hour_plus, "调时长：时+（1/2）"),
            (hour_plus, "调时长：时+（2/2）"),
            (min_plus, "调时长：分+（1/5）"),
            (min_plus, "调时长：分+（2/5）"),
            (min_plus, "调时长：分+（3/5）"),
            (min_plus, "调时长：分+（4/5）"),
            (min_plus, "调时长：分+（5/5）"),
        ],
    }
}

async fn run_recruit(
    ctx: TaskCtx,
    max_slots: usize,
    allow_refresh: bool,
    metrics: RecruitMetrics,
) -> TaskOutcome {
    metrics.recruited.store(0, Ordering::Relaxed);
    metrics.preserved.store(0, Ordering::Relaxed);

    let mut durable = DurableProgress::default();
    let mut drift_budget = MAX_DRIFT_RESYNCS;

    loop {
        let prev_epoch = durable.epoch();
        match run_from_checkpoint(&ctx, max_slots, allow_refresh, &mut durable, &metrics).await {
            Ok(outcome) => return outcome,
            Err(StepErr::Resync(ResyncCause::External)) => {
                // 外部切后台/开关面板：丢弃半途点击序列，但保留已处理/已刷新槽位事实，不扣漂移预算
            }
            Err(StepErr::Resync(ResyncCause::Drift)) => {
                if durable.epoch() != prev_epoch {
                    drift_budget = MAX_DRIFT_RESYNCS;
                } else if drift_budget == 0 {
                    return TaskOutcome::Failed {
                        stop: StopReason::StepStuck,
                        detail: "公开招募连续非预期跳屏重同步超过上限".into(),
                    };
                } else {
                    drift_budget -= 1;
                }
            }
            Err(StepErr::Fatal { stop, detail }) => {
                return TaskOutcome::Failed { stop, detail };
            }
        }
    }
}

async fn run_from_checkpoint(
    ctx: &TaskCtx,
    max_slots: usize,
    allow_refresh: bool,
    durable: &mut DurableProgress,
    metrics: &RecruitMetrics,
) -> CoroResult<TaskOutcome> {
    loop {
        update_phase(ctx, durable);

        // 1. 若停留在收菜跳过动画或干员结果页，先清回公招大厅
        if maybe_handle_claim_overlay(ctx).await? {
            continue;
        }

        // 2. 导航至 `recruit` 大厅
        if !ctx.is_screen("recruit") {
            ctx.goto(&["recruit"], NAV_TIMEOUT_MS).await?;
            continue;
        }

        // 3. 大厅稳定后 OCR 扫描 4 槽位
        let Some(snap) = ctx
            .ocr(
                OcrRequest::det_rec_roi(
                    OCR_KEY_RECRUIT_LOBBY,
                    RECRUIT_LOBBY_ROI,
                    RECRUIT_OCR_MAX_SIDE,
                ),
                OCR_WAIT_TIMEOUT_MS,
            )
            .await?
        else {
            return Ok(TaskOutcome::Done {
                summary: format!("{}（大厅 OCR 超时收尾）", durable.finish_summary()),
            });
        };
        let boxes = snap.as_boxes().unwrap_or(&[]);

        // 3a. 优先收菜：寻找「聘用候选人」按钮
        if let Some(claim_box) =
            find_lobby_box(boxes, &["聘用候选人", "聘用"], |slot| slot < max_slots)
        {
            durable.claimed_count += 1;
            update_phase(ctx, durable);
            ctx.act(
                Action::Tap {
                    x: claim_box.cx as f64,
                    y: claim_box.cy as f64,
                },
                Expect::ScreenIn(&["recruit_skip", "recruit_result", "recruit"]),
                4_000,
                "点击「聘用候选人」收取招募结果",
            )
            .await?;
            while maybe_handle_claim_overlay(ctx).await? {}
            continue;
        }

        // 3b. 再依次进入未处理的空槽位：寻找「开始招募干员」按钮
        if let Some(empty_box) =
            find_lobby_box(boxes, &["开始招募干员", "开始招募"], |slot| {
                slot < max_slots && !durable.handled_slots[slot]
            })
        {
            let slot_idx = slot_index_from_xy(empty_box.cx, empty_box.cy);
            process_empty_slot(
                ctx,
                slot_idx,
                (empty_box.cx as f64, empty_box.cy as f64),
                allow_refresh,
                durable,
                metrics,
            )
            .await?;
            continue;
        }

        // 3c. 全部目标槽位均已处理或在招募倒计时中，干净完成
        let summary = durable.finish_summary();
        ctx.set_phase(summary.clone());
        return Ok(TaskOutcome::Done { summary });
    }
}

/// 若当前位于收菜跳动画或干员结果页，执行一步收口并返回 `Ok(true)`。
async fn maybe_handle_claim_overlay(ctx: &TaskCtx) -> CoroResult<bool> {
    match ctx.screen().as_deref() {
        Some("recruit_skip") => {
            ctx.tap(
                Pos::Rel {
                    anchor: "rt",
                    dx: -110,
                    dy: 65,
                },
                Expect::ScreenIn(&["recruit_result", "recruit"]),
                3_500,
                "点击跳过公开招募寻访动画",
            )
            .await?;
            Ok(true)
        }
        Some("recruit_result" | "reward_popup") => {
            ctx.tap(
                Pos::Rel {
                    anchor: "ct",
                    dx: 0,
                    dy: 180,
                },
                Expect::ScreenIn(&["recruit", "recruit_skip"]),
                3_000,
                "确认公开招募干员结果",
            )
            .await?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// 进入指定空槽位，读取词条并完成保留、刷新或提交招募。
async fn process_empty_slot(
    ctx: &TaskCtx,
    slot_idx: usize,
    entry_xy: (f64, f64),
    allow_refresh: bool,
    durable: &mut DurableProgress,
    metrics: &RecruitMetrics,
) -> CoroResult<()> {
    // 1. 尝试进入该槽位选词条页（首次点 OCR 坐标，若仍留在大厅按备用锚点重试至多 MAX_ENTER_RETRIES 次）
    for attempt in 1..=MAX_ENTER_RETRIES {
        if attempt == 1 {
            ctx.act(
                Action::Tap {
                    x: entry_xy.0,
                    y: entry_xy.1,
                },
                Expect::ScreenIn(&["recruit_tag_select"]),
                4_000,
                format!("进入第 {} 招募槽选择词条", slot_idx + 1),
            )
            .await?;
        } else {
            ctx.tap(
                slot_fallback_anchor(slot_idx),
                Expect::ScreenIn(&["recruit_tag_select"]),
                3_500,
                format!("重试进入第 {} 招募槽", slot_idx + 1),
            )
            .await?;
        }

        if ctx.is_screen("recruit_tag_select") {
            break;
        }
        if !ctx.is_screen("recruit") {
            return Err(StepErr::Resync(ResyncCause::Drift));
        }
        if attempt == MAX_ENTER_RETRIES {
            durable.handled_slots[slot_idx] = true;
            return Ok(());
        }
    }

    // 2. 在选词条页循环读字决策（每槽至多刷新 1 次，确保严格有界）
    loop {
        if !ctx.is_screen("recruit_tag_select") {
            return Err(StepErr::Resync(ResyncCause::Drift));
        }

        let Some(snap) = ctx
            .ocr(
                OcrRequest::det_rec_roi(
                    OCR_KEY_RECRUIT_TAGS,
                    RECRUIT_TAGS_ROI,
                    RECRUIT_OCR_MAX_SIDE,
                ),
                OCR_WAIT_TIMEOUT_MS,
            )
            .await?
        else {
            durable.handled_slots[slot_idx] = true;
            ctx.push_attention(AttentionItem {
                task_id: "recruit".into(),
                level: AttentionLevel::Warning,
                title: "公招词条识别超时".into(),
                detail: format!("第 {} 槽未读出词条，已保留槽位并退回大厅", slot_idx + 1),
                created_at_ms: ctx.now_ms(),
            });
            ctx.act(
                Action::Back,
                Expect::ScreenIn(&["recruit"]),
                3_500,
                format!("第 {} 槽读字超时，安全退回大厅", slot_idx + 1),
            )
            .await?;
            return Ok(());
        };

        let boxes = snap.as_boxes().unwrap_or(&[]);
        // 提取规范词条及其归一化中心坐标（同词条保留最高置信度者）
        let mut parsed_tags: Vec<(&'static str, f32, f64, f64)> = Vec::new();
        for b in boxes {
            if let Some(canonical) = normalize_tag(&b.text) {
                if let Some(existing) = parsed_tags.iter_mut().find(|(t, _, _, _)| *t == canonical)
                {
                    if b.score > existing.1 {
                        *existing = (canonical, b.score, b.cx as f64, b.cy as f64);
                    }
                } else {
                    parsed_tags.push((canonical, b.score, b.cx as f64, b.cy as f64));
                }
            }
        }

        if parsed_tags.is_empty() {
            // 宁停不乱点：未识别出任何合法词条时绝不乱点刷新或提交，安全退回大厅并继续下一槽
            durable.handled_slots[slot_idx] = true;
            ctx.push_attention(AttentionItem {
                task_id: "recruit".into(),
                level: AttentionLevel::Warning,
                title: "未识别到合法公招词条".into(),
                detail: format!("第 {} 槽未能解析词条，已保留并退回大厅", slot_idx + 1),
                created_at_ms: ctx.now_ms(),
            });
            ctx.act(
                Action::Back,
                Expect::ScreenIn(&["recruit"]),
                3_500,
                format!("第 {} 槽无合法词条，安全退回大厅", slot_idx + 1),
            )
            .await?;
            return Ok(());
        }

        let available: Vec<&str> = parsed_tags.iter().map(|(t, _, _, _)| *t).collect();
        let can_refresh = allow_refresh && !durable.refreshed_slots[slot_idx];
        let decision = decide_recruit(&available, can_refresh);

        match decision {
            RecruitDecision::PreserveAttention {
                title,
                detail,
                highlight_tags: _,
                min_rarity: _,
            } => {
                // 核心高价值非阻塞保护红线：零点击词条、零刷新、零提交！
                // 写入 Highlight 关注项，发 Action::Back 保留该槽位，继续处理其余槽位。
                ctx.push_attention(AttentionItem {
                    task_id: "recruit".into(),
                    level: AttentionLevel::Highlight,
                    title,
                    detail: format!("第 {} 槽保留：{}", slot_idx + 1, detail),
                    created_at_ms: ctx.now_ms(),
                });
                durable.handled_slots[slot_idx] = true;
                durable.preserved_count += 1;
                metrics
                    .preserved
                    .store(durable.preserved_count, Ordering::Relaxed);
                update_phase(ctx, durable);
                ctx.act(
                    Action::Back,
                    Expect::ScreenIn(&["recruit"]),
                    3_500,
                    format!("第 {} 槽发现稀有词条，保留并退回大厅", slot_idx + 1),
                )
                .await?;
                return Ok(());
            }
            RecruitDecision::Refresh => {
                durable.refreshed_slots[slot_idx] = true;
                ctx.tap(
                    RECRUIT_REFRESH_BTN,
                    Expect::UiSettled { min_wait_ms: 700 },
                    3_500,
                    format!("刷新第 {} 槽公开招募词条", slot_idx + 1),
                )
                .await?;
                if ctx.is_screen("dialog_confirm") {
                    ctx.tap(
                        RECRUIT_REFRESH_CONFIRM_BTN,
                        Expect::ScreenIn(&["recruit_tag_select"]),
                        3_500,
                        format!("确认刷新第 {} 槽公开招募词条", slot_idx + 1),
                    )
                    .await?;
                }
                // 刷新完成后回到循环头部重读新词条（ctx.ocr 按 (screen_epoch, request_id) 自动去重）
                continue;
            }
            RecruitDecision::SelectCombo {
                tags,
                duration,
                guarantee: _,
                pool_size: _,
            } => {
                let mut tag_taps = Vec::with_capacity(tags.len());
                for tag in &tags {
                    let Some(&(_, _, cx, cy)) =
                        parsed_tags.iter().find(|(t, _, _, _)| *t == tag.as_str())
                    else {
                        durable.handled_slots[slot_idx] = true;
                        ctx.act(
                            Action::Back,
                            Expect::ScreenIn(&["recruit"]),
                            3_500,
                            format!("第 {} 槽缺失词条坐标，安全退回大厅", slot_idx + 1),
                        )
                        .await?;
                        return Ok(());
                    };
                    tag_taps.push((tag.clone(), cx, cy));
                }
                submit_slot_combo(ctx, slot_idx, tag_taps, &duration, durable, metrics).await?;
                return Ok(());
            }
            RecruitDecision::PlainRecruit { duration } => {
                submit_slot_combo(ctx, slot_idx, Vec::new(), &duration, durable, metrics).await?;
                return Ok(());
            }
        }
    }
}

/// 按顺序点选词条、调整招募时长并点击实机校准的蓝底「✓」按钮提交招募。
async fn submit_slot_combo(
    ctx: &TaskCtx,
    slot_idx: usize,
    tag_taps: Vec<(String, f64, f64)>,
    duration: &RecruitDuration,
    durable: &mut DurableProgress,
    metrics: &RecruitMetrics,
) -> CoroResult<()> {
    for (tag_name, x, y) in tag_taps {
        ctx.act(
            Action::Tap { x, y },
            Expect::ElapsedMs(350),
            1_500,
            format!("第 {} 槽点选词条「{tag_name}」", slot_idx + 1),
        )
        .await?;
        if !ctx.is_screen("recruit_tag_select") {
            return Err(StepErr::Resync(ResyncCause::Drift));
        }
    }

    for (pos, desc) in duration_taps_for(duration) {
        ctx.tap(
            pos,
            Expect::ElapsedMs(300),
            1_500,
            format!("第 {} 槽{desc}", slot_idx + 1),
        )
        .await?;
        if !ctx.is_screen("recruit_tag_select") {
            return Err(StepErr::Resync(ResyncCause::Drift));
        }
    }

    ctx.tap(
        RECRUIT_CONFIRM_BTN,
        Expect::ScreenIn(&["recruit"]),
        4_000,
        format!("确认提交第 {} 槽公开招募", slot_idx + 1),
    )
    .await?;

    if ctx.is_screen("recruit") {
        durable.handled_slots[slot_idx] = true;
        durable.recruited_count += 1;
        metrics
            .recruited
            .store(durable.recruited_count, Ordering::Relaxed);
        update_phase(ctx, durable);
        return Ok(());
    }

    if ctx.is_screen("recruit_tag_select") {
        // 提交未生效（如龙门币或招聘许可不足）：安全退回大厅并标记跳过
        durable.handled_slots[slot_idx] = true;
        ctx.act(
            Action::Back,
            Expect::ScreenIn(&["recruit"]),
            3_500,
            format!("第 {} 槽提交未生效，安全退回大厅", slot_idx + 1),
        )
        .await?;
        return Ok(());
    }

    Err(StepErr::Resync(ResyncCause::Drift))
}

fn update_phase(ctx: &TaskCtx, durable: &DurableProgress) {
    ctx.set_phase(format!(
        "收菜 {} / 招募 {} / 保留 {}",
        durable.claimed_count, durable.recruited_count, durable.preserved_count
    ));
}

/// 在大厅 OCR 框中按关键词与槽位过滤条件挑选最靠前（按槽位号升序）的目标按钮。
fn find_lobby_box<F>(boxes: &[OcrBox], keywords: &[&str], pred: F) -> Option<OcrBox>
where
    F: Fn(usize) -> bool,
{
    let mut best: Option<(usize, &OcrBox)> = None;
    for b in boxes {
        if !keywords.iter().any(|kw| b.text.contains(kw)) {
            continue;
        }
        let slot = slot_index_from_xy(b.cx, b.cy);
        if !pred(slot) {
            continue;
        }
        let better = match best {
            None => true,
            Some((best_slot, best_box)) => {
                slot < best_slot || (slot == best_slot && b.score > best_box.score)
            }
        };
        if better {
            best = Some((slot, b));
        }
    }
    best.map(|(_, b)| b.clone())
}

impl DailyTask for RecruitTask {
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
        self.metrics.recruited.store(0, Ordering::Relaxed);
        self.metrics.preserved.store(0, Ordering::Relaxed);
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
            x0: cx - 0.05,
            y0: cy - 0.03,
            x1: cx + 0.05,
            y1: cy + 0.03,
            cx,
            cy,
        }
    }

    fn insert_boxes(world: &mut WorldState, req_id: u64, key: &str, boxes: Vec<OcrBox>) {
        world.insert_ocr(OcrSnapshot {
            request_id: req_id,
            screen_epoch: world.screen_epoch,
            key: key.to_string(),
            result: OcrResultKind::Boxes(boxes),
            collected_at_ms: world.now_ms,
            captured_at_ms: 0,
        });
    }

    #[test]
    fn calibrated_confirm_and_refresh_buttons_hit_center_panel_across_aspects() {
        // 21:9 (2352x1008) 实机帧标定验证：蓝底 ✓ 落点 (0.701, 0.805)
        let (x21, y21) = RECRUIT_CONFIRM_BTN.resolve(2352, 1008);
        assert!((x21 - 0.7014).abs() < 0.002, "21:9 confirm x={x21}");
        assert!((y21 - 0.805).abs() < 0.001, "21:9 confirm y={y21}");

        // 20:9 (2400x1080)：(0.711, 0.805)
        let (x20, y20) = RECRUIT_CONFIRM_BTN.resolve(2400, 1080);
        assert!((x20 - 0.7115).abs() < 0.002, "20:9 confirm x={x20}");
        assert!((y20 - 0.805).abs() < 0.001, "20:9 confirm y={y20}");

        // 16:9 (1920x1080)：(0.764, 0.805)
        let (x16, y16) = RECRUIT_CONFIRM_BTN.resolve(1920, 1080);
        assert!((x16 - 0.7644).abs() < 0.002, "16:9 confirm x={x16}");
        assert!((y16 - 0.805).abs() < 0.001, "16:9 confirm y={y16}");

        // 刷新按钮同样严格锚定在居中面板内
        let (rx21, ry21) = RECRUIT_REFRESH_BTN.resolve(2352, 1008);
        assert!((rx21 - 0.695).abs() < 0.005, "21:9 refresh x={rx21}");
        assert!((ry21 - 0.570).abs() < 0.001, "21:9 refresh y={ry21}");
    }

    #[test]
    fn top_operator_tag_preserves_slot_with_zero_refresh_or_confirm_and_emits_highlight() {
        let mut task = RecruitTask::new(4, true);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 1) 在大厅发现第 1 槽可开始招募
        let mut lobby1 = settled_world(1_000, "recruit", 1);
        assert!(matches!(
            task.tick(&lobby1, &mut ledger),
            TaskStep::NeedOcr(ref req) if req.key == OCR_KEY_RECRUIT_LOBBY
        ));
        insert_boxes(
            &mut lobby1,
            1,
            OCR_KEY_RECRUIT_LOBBY,
            vec![make_box("开始招募干员", 0.25, 0.35)],
        );
        assert!(matches!(
            task.tick(&lobby1, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));

        // 2) 进入选词条页，识别出「高级资深干员」
        let mut tag_screen = settled_world(2_000, "recruit_tag_select", 2);
        assert!(matches!(
            task.tick(&tag_screen, &mut ledger),
            TaskStep::NeedOcr(ref req) if req.key == OCR_KEY_RECRUIT_TAGS
        ));
        insert_boxes(
            &mut tag_screen,
            2,
            OCR_KEY_RECRUIT_TAGS,
            vec![
                make_box("高级资深干员", 0.32, 0.52),
                make_box("狙击干员", 0.48, 0.52),
                make_box("输出", 0.64, 0.52),
                make_box("生存", 0.32, 0.65),
                make_box("近战位", 0.48, 0.65),
            ],
        );

        // 核心断言：零刷新/零确认点击，直接发 Action::Back，并往 ledger 写入 Highlight 关注项
        match task.tick(&tag_screen, &mut ledger) {
            TaskStep::Act {
                action: Action::Back,
                expect: Expect::ScreenIn(screens),
                ..
            } => {
                assert!(screens.contains(&"recruit"));
            }
            other => panic!("遇高级资深干员必须直接 Back 保留，实得 {other:?}"),
        }
        assert_eq!(task.preserved_count(), 1);
        assert_eq!(task.recruited_count(), 0);
        assert_eq!(ledger.attentions.len(), 1);
        assert_eq!(ledger.attentions[0].task_id, "recruit");
        assert_eq!(ledger.attentions[0].level, AttentionLevel::Highlight);
        assert!(ledger.attentions[0].detail.contains("第 1 槽保留"));

        // 3) 退回大厅后不再重复进入已保留的第 1 槽，无其他空槽则正常 Done
        let mut lobby2 = settled_world(3_500, "recruit", 3);
        let _ = task.tick(&lobby2, &mut ledger);
        insert_boxes(
            &mut lobby2,
            3,
            OCR_KEY_RECRUIT_LOBBY,
            vec![make_box("开始招募干员", 0.25, 0.35)],
        );
        assert!(matches!(
            task.tick(&lobby2, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done { .. })
        ));
    }

    #[test]
    fn four_star_tag_selects_tag_adjusts_duration_and_confirms() {
        let mut task = RecruitTask::new(1, true);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 1) 大厅进入第 1 槽
        let mut lobby1 = settled_world(1_000, "recruit", 1);
        let _ = task.tick(&lobby1, &mut ledger);
        insert_boxes(
            &mut lobby1,
            1,
            OCR_KEY_RECRUIT_LOBBY,
            vec![make_box("开始招募干员", 0.25, 0.35)],
        );
        assert!(matches!(
            task.tick(&lobby1, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));

        // 2) 选词条页包含保底 4★ 词条「快速复活」
        let mut tag_screen = settled_world(2_000, "recruit_tag_select", 2);
        assert!(matches!(
            task.tick(&tag_screen, &mut ledger),
            TaskStep::NeedOcr(_)
        ));
        insert_boxes(
            &mut tag_screen,
            2,
            OCR_KEY_RECRUIT_TAGS,
            vec![
                make_box("快速复活", 0.34, 0.54),
                make_box("狙击干员", 0.50, 0.54),
                make_box("医疗干员", 0.66, 0.54),
                make_box("术师干员", 0.34, 0.66),
                make_box("费用回复", 0.50, 0.66),
            ],
        );

        // 第一下点击应精准命中「快速复活」坐标 (0.34, 0.54)
        match task.tick(&tag_screen, &mut ledger) {
            TaskStep::Act {
                action: Action::Tap { x, y },
                label,
                ..
            } => {
                assert!((x - 0.34).abs() < 1e-6);
                assert!((y - 0.54).abs() < 1e-6);
                assert!(label.contains("快速复活"));
            }
            other => panic!("应点击 4★ 词条「快速复活」，实得 {other:?}"),
        }

        // 后续依次调整时长（9:00 按 1 次时-）并点击校准后的蓝底确认「✓」
        let step_dur = task.tick(&tag_screen, &mut ledger);
        assert!(matches!(
            step_dur,
            TaskStep::Act {
                action: Action::Tap { .. },
                ref label,
                ..
            } if label.contains("调时长")
        ));

        let (expected_cx, expected_cy) = RECRUIT_CONFIRM_BTN.resolve(NAV_BASE_W, NAV_BASE_H);
        let step_confirm = task.tick(&tag_screen, &mut ledger);
        match step_confirm {
            TaskStep::Act {
                action: Action::Tap { x, y },
                expect: Expect::ScreenIn(screens),
                ..
            } => {
                assert!(screens.contains(&"recruit"));
                assert!((x - expected_cx).abs() < 1e-6);
                assert!((y - expected_cy).abs() < 1e-6);
            }
            other => panic!("应点击校准后的确认按钮，实得 {other:?}"),
        }

        // 回到大厅后记 1 次成功招募并完成
        let mut lobby2 = settled_world(5_000, "recruit", 3);
        let _ = task.tick(&lobby2, &mut ledger);
        insert_boxes(&mut lobby2, 3, OCR_KEY_RECRUIT_LOBBY, vec![]);
        assert!(matches!(
            task.tick(&lobby2, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done { .. })
        ));
        assert_eq!(task.recruited_count(), 1);
        assert!(ledger.attentions.is_empty());
    }

    #[test]
    fn external_resync_mid_slot_preserves_already_preserved_slots() {
        let mut task = RecruitTask::new(2, false);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 第 1 槽保留高资
        let mut lobby1 = settled_world(1_000, "recruit", 1);
        let _ = task.tick(&lobby1, &mut ledger);
        insert_boxes(
            &mut lobby1,
            1,
            OCR_KEY_RECRUIT_LOBBY,
            vec![
                make_box("开始招募干员", 0.25, 0.35),
                make_box("开始招募干员", 0.75, 0.35),
            ],
        );
        assert!(matches!(
            task.tick(&lobby1, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));

        let mut tags1 = settled_world(2_000, "recruit_tag_select", 2);
        let _ = task.tick(&tags1, &mut ledger);
        insert_boxes(
            &mut tags1,
            2,
            OCR_KEY_RECRUIT_TAGS,
            vec![make_box("高级资深干员", 0.32, 0.52)],
        );
        assert!(matches!(
            task.tick(&tags1, &mut ledger),
            TaskStep::Act {
                action: Action::Back,
                ..
            }
        ));
        assert_eq!(task.preserved_count(), 1);

        // 触发外部切后台重同步并落回 home → 恢复后导航回 recruit，且跳过已保留的第 1 槽
        task.on_resync(3_000);
        let home = settled_world(3_500, "home", 3);
        assert!(matches!(
            task.tick(&home, &mut ledger),
            TaskStep::NavigateTo {
                goals: &["recruit"],
                ..
            }
        ));

        let mut lobby2 = settled_world(4_500, "recruit", 4);
        assert!(matches!(
            task.tick(&lobby2, &mut ledger),
            TaskStep::NeedOcr(ref req) if req.key == OCR_KEY_RECRUIT_LOBBY
        ));
        insert_boxes(
            &mut lobby2,
            3,
            OCR_KEY_RECRUIT_LOBBY,
            vec![
                make_box("开始招募干员", 0.25, 0.35),
                make_box("开始招募干员", 0.75, 0.35),
            ],
        );
        // 必须直接进入第 2 槽 (0.75, 0.35)，绝不重复进入已保留的第 1 槽
        match task.tick(&lobby2, &mut ledger) {
            TaskStep::Act {
                action: Action::Tap { x, y },
                label,
                ..
            } => {
                assert!((x - 0.75).abs() < 1e-6);
                assert!((y - 0.35).abs() < 1e-6);
                assert!(label.contains("第 2 招募槽"));
            }
            other => panic!("重同步后应跳过已保留的第 1 槽直接进入第 2 槽，实得 {other:?}"),
        }
    }
}
