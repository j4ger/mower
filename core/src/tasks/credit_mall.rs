//! 信用商店与好友访问日常任务（`CreditMallTask`，基于 `CoroTask` 零运行时协程）。
//!
//! 为什么迁至 `CoroTask` 并保持严格高危安全红线：
//! - 明日方舟主页点击「采购中心」默认落入 `danger_mall_recommend`（含付费礼包推荐位），
//!   该屏在 ADR-0005 中属于零延迟熔断红线；
//! - 本任务绝不从 `home` 盲点采购中心，也绝不触碰任何 `danger_mall_*` 界面：
//!   1. 当已处于 `mall_credit`（或其购买确认/奖励弹窗）时，自动领取当日信用、异步 OCR 读取信用点数与货架商品，
//!      优先购买折扣/未售罄商品并收起奖励弹窗；
//!   2. 当位于 `friends`（或 `base_visit_friend`）且开启 `visit_friends` 时，执行访问好友基建领取线索信用；
//!   3. 当从 `home` 启动且尚无进度时，干净返回 `TaskOutcome::Skipped` 并写明原因，不触发高危熔断也不阻断后续日常任务；
//! - 通过外层 `checkpoint` + `DurableProgress` 隔离持久业务进度（已收信用、已购件数、已尝试货架、已访问好友次数）与瞬时
//!   OCR/点击态：`ResyncCause::External` 切后台恢复不扣漂移预算，`ResyncCause::Drift` 局部预算 5 次防活锁。

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use crate::engine::coro::{CoroResult, CoroTask, ResyncCause, StepErr, TaskCtx};
use crate::engine::task::{DailyTask, Expect, LastStepFeedback, OcrRequest, TaskOutcome, TaskStep};
use crate::engine::world::{AccountLedger, WorldState};
use crate::perception::ocr::OcrBox;
use crate::types::{FrameRateMode, Pos, StopReason};
use crate::Action;

/// 信用商店界面 OCR 逻辑键。
pub const OCR_KEY_CREDIT_MALL: &str = "credit_mall_scan";
/// 信用商店全盘扫描 ROI（覆盖右上「收取信用」与下方两排商品卡片）。
pub const CREDIT_MALL_ROI: [f32; 4] = [0.04, 0.08, 0.96, 0.92];
/// 信用商店 `DetRec` 长边上限。
pub const CREDIT_MALL_OCR_MAX_SIDE: u32 = 960;

/// 好友界面 OCR 逻辑键（用于识别「访问基建」按钮）。
pub const OCR_KEY_FRIENDS_VISIT: &str = "friends_visit_scan";
/// 好友界面扫描 ROI。
const FRIENDS_VISIT_ROI: [f32; 4] = [0.04, 0.12, 0.96, 0.92];
/// 好友界面 `DetRec` 长边上限。
const FRIENDS_VISIT_OCR_MAX_SIDE: u32 = 768;

/// 安全白名单导航目标集合（严禁包含任何 `danger_mall_*` 节点）。
const SAFE_NAV_GOALS: &[&str] = &["mall_credit", "friends", "home"];
/// 允许 L1 放行给本任务自行处理的业务模态屏集合。
const CREDIT_MALL_ALLOWED_MODALS: &[&str] = &["mall_credit_buy_popup", "reward_popup"];

const NAV_TIMEOUT_MS: u64 = 20_000;
const OCR_WAIT_TIMEOUT_MS: u64 = 5_000;
/// 信用商店单轮最多购买件数上限（防止识别重复导致死循环）。
const MAX_MALL_PURCHASES: u8 = 10;
/// 好友基建访问最多跳转次数上限（明日方舟好友线索访问每日最多 10 次）。
const MAX_FRIEND_VISITS: u8 = 10;
/// 单轮奖励弹窗最多连续点击收起次数。
const MAX_REWARD_DISMISSES: u32 = 5;
/// 最大允许非预期漂移重同步次数（仅针对 `ResyncCause::Drift`，外部切后台不扣减）。
const MAX_DRIFT_RESYNCS: u32 = 5;

/// `mall_credit_buy_popup` 确认购买按钮。
const MALL_BUY_CONFIRM_BTN: Pos = Pos::Rel {
    anchor: "cc",
    dx: 260,
    dy: 210,
};
/// `base_visit_friend` 右下角「访问下位」按钮。
const BASE_VISIT_NEXT_BTN: Pos = Pos::Rel {
    anchor: "rb",
    dx: -150,
    dy: -90,
};

#[derive(Clone)]
struct CreditMallMetrics {
    purchases_done: Arc<AtomicU8>,
}

/// 跨 `Resync` 持久保留的业务进度（与瞬时 OCR 等待/点击序列彻底隔离）。
#[derive(Default)]
struct DurableProgress {
    claimed_credit: bool,
    purchases_done: u8,
    friend_visits_done: u8,
    /// 记录本轮已尝试点击过的货架位置，避免同格反复点击。
    tried_slots: Vec<(f32, f32)>,
}

impl DurableProgress {
    fn epoch(&self) -> (bool, u8, u8, usize) {
        (
            self.claimed_credit,
            self.purchases_done,
            self.friend_visits_done,
            self.tried_slots.len(),
        )
    }

    fn has_any_progress(&self) -> bool {
        self.claimed_credit || self.purchases_done > 0 || self.friend_visits_done > 0
    }

    fn already_tried(&self, cx: f32, cy: f32) -> bool {
        self.tried_slots
            .iter()
            .any(|&(tx, ty)| (tx - cx).abs() < 0.08 && (ty - cy).abs() < 0.12)
    }

    fn mall_done_summary(&self) -> String {
        format!(
            "信用商店完成：收取信用={} / 购买 {} 件",
            if self.claimed_credit { "是" } else { "否" },
            self.purchases_done
        )
    }

    fn phase_summary(&self) -> String {
        format!(
            "购买 {} 件 / 访问好友 {} 次",
            self.purchases_done, self.friend_visits_done
        )
    }
}

/// 信用商店单次 OCR 解析后的紧凑决策（确保 `OcrSnapshot` 在下一次 `.await` 前立即释放，控制 Future 栈帧体积）。
enum MallScanDecision {
    Claim { x: f64, y: f64 },
    Buy { x: f64, y: f64, label: String },
    Done,
}

/// 信用商店与好友访问任务（内部由 `CoroTask` 零运行时协程驱动）。
pub struct CreditMallTask {
    inner: CoroTask,
    metrics: CreditMallMetrics,
}

impl CreditMallTask {
    /// 构造信用商店任务。
    pub fn new(visit_friends: bool) -> Self {
        let metrics = CreditMallMetrics {
            purchases_done: Arc::new(AtomicU8::new(0)),
        };
        let metrics_for_coro = metrics.clone();
        let inner = CoroTask::new("credit_mall", "信用商店", "商", move |ctx, _now_ms| {
            let metrics = metrics_for_coro.clone();
            async move { run_credit_mall(ctx, visit_friends, metrics).await }
        })
        .with_allowed_modals(CREDIT_MALL_ALLOWED_MODALS);

        Self { inner, metrics }
    }

    /// 本轮已完成的信用商品购买次数。
    pub fn purchases_done(&self) -> u8 {
        self.metrics.purchases_done.load(Ordering::Relaxed)
    }
}

impl DailyTask for CreditMallTask {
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
        self.metrics.purchases_done.store(0, Ordering::Relaxed);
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

async fn run_credit_mall(
    ctx: TaskCtx,
    visit_friends: bool,
    metrics: CreditMallMetrics,
) -> TaskOutcome {
    metrics.purchases_done.store(0, Ordering::Relaxed);
    let mut durable = DurableProgress::default();
    let mut drift_budget = MAX_DRIFT_RESYNCS;

    loop {
        let prev_epoch = durable.epoch();
        match run_from_checkpoint(&ctx, visit_friends, &mut durable, &metrics).await {
            Ok(outcome) => return outcome,
            Err(StepErr::Resync(ResyncCause::External)) => {
                // 切后台/开关面板属于合法外部中断：不扣减漂移预算，保留已收信用与已购进度原地对账续跑
                ctx.set_frame_rate(FrameRateMode::Low);
            }
            Err(StepErr::Resync(ResyncCause::Drift)) => {
                ctx.set_frame_rate(FrameRateMode::Low);
                if durable.epoch() != prev_epoch {
                    drift_budget = MAX_DRIFT_RESYNCS;
                } else if drift_budget == 0 {
                    return TaskOutcome::Failed {
                        stop: StopReason::StepStuck,
                        detail: "信用商店连续非预期跳屏重同步超过上限".into(),
                    };
                } else {
                    drift_budget -= 1;
                }
            }
            Err(StepErr::Fatal { stop, detail }) => {
                ctx.set_frame_rate(FrameRateMode::Low);
                return TaskOutcome::Failed { stop, detail };
            }
        }
    }
}

async fn run_from_checkpoint(
    ctx: &TaskCtx,
    visit_friends: bool,
    durable: &mut DurableProgress,
    metrics: &CreditMallMetrics,
) -> CoroResult<TaskOutcome> {
    loop {
        ctx.set_frame_rate(FrameRateMode::Low);
        ctx.set_phase(durable.phase_summary());

        let screen = ctx.screen();
        match screen.as_deref() {
            Some(s) if s.starts_with("danger_") => {
                // 纵深防御：即使上游安全门意外漏放任何高危/付费界面，也绝不发点并立即熔断
                return Err(StepErr::Fatal {
                    stop: StopReason::DangerScreen,
                    detail: format!("信用商店检测到高危界面 {s}，立即熔断停机"),
                });
            }
            Some("mall_credit") => {
                if let Some(outcome) = step_mall_credit(ctx, durable).await? {
                    return Ok(outcome);
                }
            }
            Some("mall_credit_buy_popup") => {
                step_buy_confirm(ctx, durable, metrics).await?;
            }
            Some("reward_popup") => {
                step_dismiss_reward(ctx).await?;
            }
            Some("friends") => {
                if let Some(outcome) = step_friends(ctx, visit_friends, durable).await? {
                    return Ok(outcome);
                }
            }
            Some("base_visit_friend") => {
                if let Some(outcome) = step_base_visit_friend(ctx, visit_friends, durable).await? {
                    return Ok(outcome);
                }
            }
            Some("home") => {
                // 安全策略声明：
                // 从主页进入信用商店必须途经 `danger_mall_recommend`（采购中心付费推荐页），
                // 直接点击会触发高危零延迟熔断，故主页启动时干净跳过，绝不触碰任何 `danger_mall_*`。
                if durable.has_any_progress() {
                    return Ok(TaskOutcome::Done {
                        summary: durable.mall_done_summary(),
                    });
                }
                return Ok(TaskOutcome::Skipped {
                    reason: "信用商店入口经由采购中心高危页，安全策略下仅支持从信用商店内执行"
                        .into(),
                });
            }
            _ => {
                ctx.yield_step(TaskStep::NavigateTo {
                    goals: SAFE_NAV_GOALS,
                    timeout_ms: NAV_TIMEOUT_MS,
                })
                .await?;
            }
        }
    }
}

async fn step_mall_credit(
    ctx: &TaskCtx,
    durable: &mut DurableProgress,
) -> CoroResult<Option<TaskOutcome>> {
    if durable.purchases_done >= MAX_MALL_PURCHASES {
        return Ok(Some(TaskOutcome::Done {
            summary: durable.mall_done_summary(),
        }));
    }

    let decision = {
        let Some(snap) = ctx
            .ocr(
                OcrRequest::det_rec_roi(
                    OCR_KEY_CREDIT_MALL,
                    CREDIT_MALL_ROI,
                    CREDIT_MALL_OCR_MAX_SIDE,
                ),
                OCR_WAIT_TIMEOUT_MS,
            )
            .await?
        else {
            return Ok(Some(TaskOutcome::Done {
                summary: format!("{}（OCR 超时收尾）", durable.mall_done_summary()),
            }));
        };

        let boxes = snap.as_boxes().unwrap_or(&[]);
        if let Some(points) = parse_credit_points(boxes) {
            ctx.with_ledger_mut(|l| l.credit_points = Some(points));
        }

        // 1. 优先领取右上角「收取信用」
        if !durable.claimed_credit {
            if let Some(claim_box) = boxes.iter().find(|b| b.text.contains("收取信用")) {
                durable.claimed_credit = true;
                MallScanDecision::Claim {
                    x: claim_box.cx as f64,
                    y: claim_box.cy as f64,
                }
            } else {
                pick_mall_buy_decision(boxes, durable)
            }
        } else {
            pick_mall_buy_decision(boxes, durable)
        }
    };

    match decision {
        MallScanDecision::Claim { x, y } => {
            ctx.act(
                Action::Tap { x, y },
                Expect::ScreenIn(&["reward_popup", "mall_credit"]),
                3_500,
                "点击信用商店「收取信用」",
            )
            .await?;
            Ok(None)
        }
        MallScanDecision::Buy { x, y, label } => {
            ctx.act(
                Action::Tap { x, y },
                Expect::ScreenIn(&["mall_credit_buy_popup"]),
                3_500,
                label,
            )
            .await?;
            Ok(None)
        }
        MallScanDecision::Done => Ok(Some(TaskOutcome::Done {
            summary: durable.mall_done_summary(),
        })),
    }
}

fn pick_mall_buy_decision(boxes: &[OcrBox], durable: &mut DurableProgress) -> MallScanDecision {
    if let Some(target) = select_credit_mall_item(boxes, |cx, cy| !durable.already_tried(cx, cy)) {
        durable.tried_slots.push((target.cx, target.cy));
        MallScanDecision::Buy {
            x: target.cx as f64,
            y: target.cy as f64,
            label: format!("点击信用商店商品「{}」", target.text),
        }
    } else {
        MallScanDecision::Done
    }
}

async fn step_buy_confirm(
    ctx: &TaskCtx,
    durable: &mut DurableProgress,
    metrics: &CreditMallMetrics,
) -> CoroResult<()> {
    durable.purchases_done = durable.purchases_done.saturating_add(1);
    metrics
        .purchases_done
        .store(durable.purchases_done, Ordering::Relaxed);
    ctx.set_phase(durable.phase_summary());
    ctx.tap(
        MALL_BUY_CONFIRM_BTN,
        Expect::ScreenIn(&["reward_popup", "mall_credit"]),
        3_500,
        "确认购买信用商店商品",
    )
    .await?;
    Ok(())
}

async fn step_dismiss_reward(ctx: &TaskCtx) -> CoroResult<()> {
    let _ = ctx
        .dismiss_rewards(
            &["mall_credit", "home"],
            MAX_REWARD_DISMISSES,
            "关闭信用商店奖励弹窗",
        )
        .await?;
    if ctx.is_screen("reward_popup") {
        return Err(StepErr::Resync(ResyncCause::Drift));
    }
    Ok(())
}

async fn step_friends(
    ctx: &TaskCtx,
    visit_friends: bool,
    durable: &mut DurableProgress,
) -> CoroResult<Option<TaskOutcome>> {
    if !visit_friends {
        if durable.has_any_progress() {
            return Ok(Some(TaskOutcome::Done {
                summary: durable.mall_done_summary(),
            }));
        }
        return Ok(Some(TaskOutcome::Skipped {
            reason: "未开启好友访问，且安全策略下不从外部绕行采购中心高危页".into(),
        }));
    }
    if durable.friend_visits_done >= MAX_FRIEND_VISITS {
        return Ok(Some(TaskOutcome::Done {
            summary: format!("已完成 {} 次好友基建访问", durable.friend_visits_done),
        }));
    }

    let target_xy = {
        let Some(snap) = ctx
            .ocr(
                OcrRequest::det_rec_roi(
                    OCR_KEY_FRIENDS_VISIT,
                    FRIENDS_VISIT_ROI,
                    FRIENDS_VISIT_OCR_MAX_SIDE,
                ),
                OCR_WAIT_TIMEOUT_MS,
            )
            .await?
        else {
            return Ok(Some(TaskOutcome::Skipped {
                reason: "好友界面未识别到「访问基建」按钮，已跳过".into(),
            }));
        };
        let boxes = snap.as_boxes().unwrap_or(&[]);
        boxes
            .iter()
            .find(|b| b.text.contains("访问基建"))
            .map(|b| (b.cx as f64, b.cy as f64))
    };

    if let Some((x, y)) = target_xy {
        durable.friend_visits_done = durable.friend_visits_done.saturating_add(1);
        ctx.set_phase(durable.phase_summary());
        ctx.act(
            Action::Tap { x, y },
            Expect::ScreenIn(&["base_visit_friend"]),
            4_000,
            "点击好友「访问基建」",
        )
        .await?;
        return Ok(None);
    }

    Ok(Some(TaskOutcome::Done {
        summary: format!(
            "好友界面无可访问基建（已访问 {} 次）",
            durable.friend_visits_done
        ),
    }))
}

async fn step_base_visit_friend(
    ctx: &TaskCtx,
    visit_friends: bool,
    durable: &mut DurableProgress,
) -> CoroResult<Option<TaskOutcome>> {
    if !visit_friends || durable.friend_visits_done >= MAX_FRIEND_VISITS {
        return Ok(Some(TaskOutcome::Done {
            summary: format!("已完成 {} 次好友基建访问", durable.friend_visits_done),
        }));
    }
    durable.friend_visits_done = durable.friend_visits_done.saturating_add(1);
    ctx.set_phase(durable.phase_summary());
    ctx.tap(
        BASE_VISIT_NEXT_BTN,
        Expect::UiSettled { min_wait_ms: 1_200 },
        4_000,
        format!(
            "访问下一位好友基建 ({}/{})",
            durable.friend_visits_done, MAX_FRIEND_VISITS
        ),
    )
    .await?;
    Ok(None)
}

/// 从信用商店顶部状态栏 OCR 框中解析当前信用点数（同步写入 `AccountLedger.credit_points`）。
///
/// 为什么只解析顶部栏（`cy < 0.22`）并排除百分比与日期文本：
/// - 货架区内存在商品价格与折扣角标（如 `-50%`），混入会导致账本读数污染；
/// - 明日方舟信用上限通常为 300，顶部状态栏计数形如 `240/300` 或独立数字 `240`。
fn parse_credit_points(boxes: &[OcrBox]) -> Option<u32> {
    for b in boxes {
        if b.cy >= 0.22 || b.score < 0.70 {
            continue;
        }
        let text = b.text.trim();
        if text.is_empty()
            || text.contains("收取信用")
            || text.contains("信用交易所")
            || text.contains("采购中心")
            || text.contains('%')
            || text.contains(':')
            || text.contains('-')
        {
            continue;
        }
        let normalized = text.replace('／', "/");
        if let Some((left, right)) = normalized.split_once('/') {
            if right.contains('/') {
                continue;
            }
            let cur_digits: String = left.chars().filter(|c| c.is_ascii_digit()).collect();
            let max_digits: String = right.chars().filter(|c| c.is_ascii_digit()).collect();
            if let (Ok(cur), Ok(max)) = (cur_digits.parse::<u32>(), max_digits.parse::<u32>()) {
                if cur <= 9_999 && (100..=1_000).contains(&max) {
                    return Some(cur);
                }
            }
            continue;
        }
        if b.cx >= 0.55 && b.cy < 0.18 {
            let stripped = text.trim_start_matches("信用").trim();
            if !stripped.is_empty() && stripped.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(cur) = stripped.parse::<u32>() {
                    if cur <= 9_999 {
                        return Some(cur);
                    }
                }
            }
        }
    }
    None
}

/// 从信用商店货架 OCR 框中挑选最值得购买的未售罄商品：
/// - 屏蔽明显含 `"售罄"` / `"收取信用"` / `"信用交易所"` 等非商品或已售罄框；
/// - 仅在货架区（`y >= 0.22`）内挑选，优先选择折扣标签（含 `"%"` / `"-"` / `"折"` / `"优惠"`）项。
fn select_credit_mall_item<F>(boxes: &[OcrBox], allowed: F) -> Option<OcrBox>
where
    F: Fn(f32, f32) -> bool,
{
    let sold_out_centers: Vec<(f32, f32)> = boxes
        .iter()
        .filter(|b| b.text.contains("售罄") || b.text.contains("已购"))
        .map(|b| (b.cx, b.cy))
        .collect();

    let is_near_sold_out = |cx: f32, cy: f32| {
        sold_out_centers
            .iter()
            .any(|&(sx, sy)| (sx - cx).abs() < 0.12 && (sy - cy).abs() < 0.18)
    };

    let mut best_discount: Option<&OcrBox> = None;
    let mut best_regular: Option<&OcrBox> = None;

    for b in boxes {
        if b.cy < 0.22 || !allowed(b.cx, b.cy) || is_near_sold_out(b.cx, b.cy) {
            continue;
        }
        let text = b.text.trim();
        if text.is_empty()
            || text.contains("售罄")
            || text.contains("已购")
            || text.contains("收取信用")
            || text.contains("信用交易所")
            || text.contains("采购中心")
            || text.contains("信用不足")
        {
            continue;
        }
        let is_discount = text.contains('%')
            || text.contains("折")
            || text.contains("优惠")
            || text.starts_with('-');
        if is_discount {
            if best_discount.is_none_or(|cur| b.score > cur.score) {
                best_discount = Some(b);
            }
        } else if best_regular.is_none_or(|cur| b.score > cur.score) {
            best_regular = Some(b);
        }
    }

    best_discount.or(best_regular).cloned()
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
            score: 0.96,
            x0: cx - 0.05,
            y0: cy - 0.04,
            x1: cx + 0.05,
            y1: cy + 0.04,
            cx,
            cy,
        }
    }

    #[test]
    fn from_home_skips_safely_without_touching_danger_mall() {
        let mut task = CreditMallTask::new(true);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        let home = settled_world(1_000, "home", 1);
        match task.tick(&home, &mut ledger) {
            TaskStep::Finish(TaskOutcome::Skipped { reason }) => {
                assert!(reason.contains("采购中心高危页"));
            }
            other => panic!("从 home 启动应安全 Skipped，实得 {other:?}"),
        }
    }

    #[test]
    fn inside_mall_credit_claims_credit_and_buys_discounted_item() {
        let mut task = CreditMallTask::new(true);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 1) 在 mall_credit 扫描到「收取信用」与折扣商品（以及一个已售罄项）
        let mut mall = settled_world(1_000, "mall_credit", 1);
        assert!(matches!(
            task.tick(&mall, &mut ledger),
            TaskStep::NeedOcr(ref req) if req.key == OCR_KEY_CREDIT_MALL
        ));
        mall.insert_ocr(OcrSnapshot {
            request_id: 1,
            screen_epoch: 1,
            key: OCR_KEY_CREDIT_MALL.into(),
            result: OcrResultKind::Boxes(vec![
                make_box("收取信用", 0.85, 0.14),
                make_box("已售罄", 0.22, 0.45),
                make_box("-50%", 0.48, 0.45),
            ]),
            collected_at_ms: 1_200,
            captured_at_ms: 0,
        });

        // 优先点击「收取信用」
        match task.tick(&mall, &mut ledger) {
            TaskStep::Act {
                action: Action::Tap { x, y },
                label,
                ..
            } => {
                assert!((x - 0.85).abs() < 1e-6);
                assert!((y - 0.14).abs() < 1e-6);
                assert!(label.contains("收取信用"));
            }
            other => panic!("应先点击收取信用，实得 {other:?}"),
        }

        // 2) 收完信用回到 mall_credit 后再扫，优先点折扣商品 -50%
        let mut mall2 = settled_world(2_500, "mall_credit", 2);
        let _ = task.tick(&mall2, &mut ledger);
        mall2.insert_ocr(OcrSnapshot {
            request_id: 2,
            screen_epoch: 2,
            key: OCR_KEY_CREDIT_MALL.into(),
            result: OcrResultKind::Boxes(vec![
                make_box("已售罄", 0.22, 0.45),
                make_box("-50%", 0.48, 0.45),
                make_box("龙门币", 0.72, 0.45),
            ]),
            collected_at_ms: 2_600,
            captured_at_ms: 0,
        });
        match task.tick(&mall2, &mut ledger) {
            TaskStep::Act {
                action: Action::Tap { x, y },
                ..
            } => {
                assert!((x - 0.48).abs() < 1e-6);
                assert!((y - 0.45).abs() < 1e-6);
            }
            other => panic!("应优先购买 -50% 折扣商品，实得 {other:?}"),
        }

        // 3) 购买确认弹窗 → 奖励弹窗 → 回到商店全部售罄后完成
        let popup = settled_world(3_500, "mall_credit_buy_popup", 3);
        assert!(matches!(
            task.tick(&popup, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));
        assert_eq!(task.purchases_done(), 1);

        let reward = settled_world(4_500, "reward_popup", 4);
        assert!(matches!(
            task.tick(&reward, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));

        let mut mall3 = settled_world(5_500, "mall_credit", 5);
        let _ = task.tick(&mall3, &mut ledger);
        mall3.insert_ocr(OcrSnapshot {
            request_id: 3,
            screen_epoch: 5,
            key: OCR_KEY_CREDIT_MALL.into(),
            result: OcrResultKind::Boxes(vec![make_box("已售罄", 0.48, 0.45)]),
            collected_at_ms: 5_600,
            captured_at_ms: 0,
        });
        assert!(matches!(
            task.tick(&mall3, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done { .. })
        ));
    }

    #[test]
    fn external_resync_preserves_progress_and_rejects_stale_ocr() {
        let mut task = CreditMallTask::new(true);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 1) 完成「收取信用」并买入第 1 件折扣商品
        let mut mall1 = settled_world(1_000, "mall_credit", 1);
        assert!(matches!(
            task.tick(&mall1, &mut ledger),
            TaskStep::NeedOcr(ref req) if req.key == OCR_KEY_CREDIT_MALL
        ));
        mall1.insert_ocr(OcrSnapshot {
            request_id: 1,
            screen_epoch: 1,
            key: OCR_KEY_CREDIT_MALL.into(),
            result: OcrResultKind::Boxes(vec![
                make_box("280/300", 0.72, 0.10),
                make_box("收取信用", 0.85, 0.14),
                make_box("-50%", 0.48, 0.45),
            ]),
            collected_at_ms: 1_100,
            captured_at_ms: 0,
        });
        assert!(matches!(
            task.tick(&mall1, &mut ledger),
            TaskStep::Act { ref label, .. } if label.contains("收取信用")
        ));
        assert_eq!(ledger.credit_points, Some(280));

        // 买第 1 件商品并确认
        let mut mall2 = settled_world(2_000, "mall_credit", 2);
        let _ = task.tick(&mall2, &mut ledger);
        mall2.insert_ocr(OcrSnapshot {
            request_id: 2,
            screen_epoch: 2,
            key: OCR_KEY_CREDIT_MALL.into(),
            result: OcrResultKind::Boxes(vec![
                make_box("-50%", 0.48, 0.45),
                make_box("龙门币", 0.75, 0.45),
            ]),
            collected_at_ms: 2_100,
            captured_at_ms: 0,
        });
        assert!(matches!(
            task.tick(&mall2, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { x, y },
                ..
            } if (x - 0.48).abs() < 1e-6 && (y - 0.45).abs() < 1e-6
        ));
        assert!(matches!(
            task.tick(&settled_world(3_000, "mall_credit_buy_popup", 3), &mut ledger),
            TaskStep::Act { .. }
        ));
        assert_eq!(task.purchases_done(), 1);

        // 2) 连续触发 7 次 External 重同步（> MAX_DRIFT_RESYNCS=5），验证绝不扣漂移预算
        for i in 0..7u64 {
            let t = 4_000 + i * 500;
            task.on_resync(t);
            // 恢复首帧 smoother 尚未出稳定屏时应温和 Wait
            let converging = WorldState {
                now_ms: t + 100,
                frame_w: NAV_BASE_W,
                frame_h: NAV_BASE_H,
                stable_screen: None,
                screen_epoch: 3 + i,
                ..Default::default()
            };
            assert!(matches!(
                task.tick(&converging, &mut ledger),
                TaskStep::Wait { .. }
            ));

            // 收敛回 mall_credit 且仍残留旧 epoch OCR 快照：必须忽略旧快照并重新发起 NeedOcr
            let mut resumed = settled_world(t + 250, "mall_credit", 10 + i);
            resumed.insert_ocr(OcrSnapshot {
                request_id: 2,
                screen_epoch: 2,
                key: OCR_KEY_CREDIT_MALL.into(),
                result: OcrResultKind::Boxes(vec![make_box("收取信用", 0.85, 0.14)]),
                collected_at_ms: 2_100,
                captured_at_ms: 0,
            });
            assert!(matches!(
                task.tick(&resumed, &mut ledger),
                TaskStep::NeedOcr(ref req) if req.key == OCR_KEY_CREDIT_MALL
            ));
        }

        // 3) 回填最新 OCR（仍含「收取信用」与旧货架 0.48,0.45）：
        //    应保留已收信用与已尝试货架进度，直接跳过两者，购买新商品 (0.75, 0.45)
        let mut resumed_final = settled_world(8_000, "mall_credit", 16);
        resumed_final.insert_ocr(OcrSnapshot {
            request_id: 99,
            screen_epoch: 16,
            key: OCR_KEY_CREDIT_MALL.into(),
            result: OcrResultKind::Boxes(vec![
                make_box("180/300", 0.72, 0.10),
                make_box("收取信用", 0.85, 0.14),
                make_box("-50%", 0.48, 0.45),
                make_box("龙门币", 0.75, 0.45),
            ]),
            collected_at_ms: 8_050,
            captured_at_ms: 0,
        });
        match task.tick(&resumed_final, &mut ledger) {
            TaskStep::Act {
                action: Action::Tap { x, y },
                label,
                ..
            } => {
                assert!((x - 0.75).abs() < 1e-6);
                assert!((y - 0.45).abs() < 1e-6);
                assert!(label.contains("龙门币"));
            }
            other => panic!("External 重同步后应保留进度并点击下一件未尝试商品，实得 {other:?}"),
        }
        assert_eq!(ledger.credit_points, Some(180));
        assert_eq!(task.purchases_done(), 1);
    }

    #[test]
    fn danger_mall_screen_aborts_immediately_without_tapping() {
        let mut task = CreditMallTask::new(true);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        let danger = settled_world(1_000, "danger_mall_recommend", 1);
        match task.tick(&danger, &mut ledger) {
            TaskStep::Finish(TaskOutcome::Failed { stop, .. }) => {
                assert_eq!(stop, StopReason::DangerScreen);
            }
            other => panic!("遇到 danger_mall_* 必须立即 DangerScreen 熔断，实得 {other:?}"),
        }
    }

    #[test]
    fn drift_budget_caps_at_five_and_friends_visit_works() {
        // 1) Drift 预算为 5 次：无进展下第 6 次 Drift 触发 StepStuck 停机
        let mut drift_task = CreditMallTask::new(true);
        let mut ledger = AccountLedger::default();
        drift_task.reset(0);

        let mall = settled_world(1_000, "mall_credit", 1);
        assert!(matches!(
            drift_task.tick(&mall, &mut ledger),
            TaskStep::NeedOcr(ref req) if req.key == OCR_KEY_CREDIT_MALL
        ));
        for i in 0..5u64 {
            drift_task.on_drift_resync(1_500 + i * 500);
            let w = settled_world(1_600 + i * 500, "mall_credit", 2 + i);
            assert!(matches!(
                drift_task.tick(&w, &mut ledger),
                TaskStep::NeedOcr(ref req) if req.key == OCR_KEY_CREDIT_MALL
            ));
        }
        drift_task.on_drift_resync(5_000);
        let w_final = settled_world(5_100, "mall_credit", 20);
        assert!(matches!(
            drift_task.tick(&w_final, &mut ledger),
            TaskStep::Finish(TaskOutcome::Failed {
                stop: StopReason::StepStuck,
                ..
            })
        ));

        // 2) friends -> base_visit_friend 完整访问流与 visit_friends=false 安全跳过
        let mut disabled = CreditMallTask::new(false);
        disabled.reset(0);
        assert!(matches!(
            disabled.tick(&settled_world(1_000, "friends", 1), &mut ledger),
            TaskStep::Finish(TaskOutcome::Skipped { .. })
        ));

        let mut friends_task = CreditMallTask::new(true);
        friends_task.reset(0);
        let mut friends = settled_world(1_000, "friends", 1);
        assert!(matches!(
            friends_task.tick(&friends, &mut ledger),
            TaskStep::NeedOcr(ref req) if req.key == OCR_KEY_FRIENDS_VISIT
        ));
        friends.insert_ocr(OcrSnapshot {
            request_id: 1,
            screen_epoch: 1,
            key: OCR_KEY_FRIENDS_VISIT.into(),
            result: OcrResultKind::Boxes(vec![make_box("访问基建", 0.80, 0.42)]),
            collected_at_ms: 1_100,
            captured_at_ms: 0,
        });
        assert!(matches!(
            friends_task.tick(&friends, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { x, y },
                ref label,
                ..
            } if (x - 0.80).abs() < 1e-6 && (y - 0.42).abs() < 1e-6 && label.contains("访问基建")
        ));
        assert!(matches!(
            friends_task.tick(&settled_world(2_000, "base_visit_friend", 2), &mut ledger),
            TaskStep::Act { ref label, .. } if label.contains("访问下一位好友基建")
        ));
    }

    #[test]
    fn credit_mall_future_stack_frame_stays_compact_and_declares_modals() {
        let task = CreditMallTask::new(true);
        assert_eq!(task.id(), "credit_mall");
        assert_eq!(task.label(), "信用商店");
        assert_eq!(task.status_glyph(), "商");
        assert!(task.allowed_modals().contains(&"mall_credit_buy_popup"));
        assert!(task.allowed_modals().contains(&"reward_popup"));

        let measured = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let measured_clone = std::sync::Arc::clone(&measured);
        let mut spy = CoroTask::new("credit_mall_size_spy", "栈帧检测", "商", move |ctx, _| {
            let metrics = CreditMallMetrics {
                purchases_done: Arc::new(AtomicU8::new(0)),
            };
            let fut = run_credit_mall(ctx, true, metrics);
            measured_clone.store(
                std::mem::size_of_val(&fut),
                std::sync::atomic::Ordering::SeqCst,
            );
            fut
        });
        spy.reset(0);
        let sz = measured.load(std::sync::atomic::Ordering::SeqCst);
        assert!(
            sz > 0 && sz < 4096,
            "CreditMallTask 协程 Future 栈帧过大 ({sz} bytes)，应控制在 4 KiB 以内"
        );
    }
}
