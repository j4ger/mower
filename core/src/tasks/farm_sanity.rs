//! 刷理智作战日常任务（`FarmSanityTask`，基于 `CoroTask` 零运行时协程）。
//!
//! 为什么迁至 `CoroTask` 并直接 `.await?` 组合 `select_stage`：
//! - 零 `CoroTask` 套娃：指定关卡时在同一个 `TaskCtx` 下直接 `select_stage(&ctx, code).await?`，
//!   与外层 `checkpoint` + `DurableProgress` 共享重同步退栈与账本；
//! - 在 `stage_detail` 稳定后按序异步 OCR 校准当前理智与真实消耗（`-6/-18/-21/-36`），
//!   并借助 `world.probes.proxy_auto_checked` 强校验右下角「代理指挥」勾选框，未勾选时自动尝试勾选并复核，
//!   2 次仍未生效立即 `BattleFailed` 停机，严守“宁停不手打”；
//! - 理智不足或出现 `sanity_refill_potion`（且 `!allow_refill`）时干净返回 `TaskOutcome::Done`，
//!   实现任务级理智隔离，绝不阻塞后续日常任务；
//! - 结算期间严守“绝不盲点非预期屏”铁律，遇到 `dialog_confirm` 等未知弹窗立即 `UnknownScreen` 停机。

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use crate::engine::coro::{CoroResult, CoroTask, ResyncCause, StepErr, TaskCtx};
use crate::engine::task::{DailyTask, Expect, LastStepFeedback, OcrRequest, TaskOutcome, TaskStep};
use crate::engine::world::{AccountLedger, AttentionItem, AttentionLevel, WorldState};
use crate::perception::ocr::{parse_sanity_text, parse_stage_cost_text};
use crate::tasks::stage_select::{select_stage, StageSelectOutcome};
use crate::types::{
    stage_detail_cost_roi, stage_detail_sanity_roi, FrameRateMode, Pos, StopReason,
};

/// 续刷上次作战时的多跳导航目标屏集合。
const RESUME_NAV_GOALS: &[&str] = &[
    "terminal",
    "stage_detail",
    "squad_prebattle",
    "battle_running",
    "battle_result_win",
];

/// `stage_detail` 理智读数 OCR 逻辑键。
pub const OCR_KEY_STAGE_SANITY: &str = "stage_sanity";
/// `stage_detail` 关卡消耗 OCR 逻辑键。
pub const OCR_KEY_STAGE_COST: &str = "stage_cost";

/// 理智读数最低置信度门槛（低于此值不覆盖账本）。
const SANITY_OCR_MIN_SCORE: f32 = 0.80;
/// 消耗读数最低置信度门槛。
const COST_OCR_MIN_SCORE: f32 = 0.75;
/// 单个 OCR 字段的最长等待时间（毫秒），超时后降级沿用配置/估算值，避免无 OCR 模型时死等。
const OCR_WAIT_TIMEOUT_MS: u64 = 5_000;
/// 战斗等待超时上限（5 分钟）。
const BATTLE_TIMEOUT_MS: u64 = 300_000;
/// 结算页连点节流间隔（毫秒），防止以帧率狂点多页掉落摘要。
const DISMISS_TAP_INTERVAL_MS: u64 = 1_500;
/// 结算阶段最长退出上限（90 秒）。
const DISMISS_TIMEOUT_MS: u64 = 90_000;
/// 导航总超时（毫秒）。
const NAV_TIMEOUT_MS: u64 = 30_000;
/// 勾选「代理指挥」最多尝试次数（每次等待 `>= 500ms` 复核）。
const MAX_PROXY_CHECK_TRIES: u32 = 2;
/// 勾选「代理指挥」点击后的最小复核等待窗（毫秒）。
const PROXY_CHECK_WAIT_MS: u64 = 500;
/// 最大允许非预期漂移重同步次数。
const MAX_DRIFT_RESYNCS: u32 = 5;

const PROXY_AUTO_CHECKBOX: Pos = Pos::Rel {
    anchor: "rb",
    dx: -220,
    dy: -175,
};
const STAGE_DETAIL_START_BTN: Pos = Pos::Rel {
    anchor: "rb",
    dx: -194,
    dy: -86,
};
const SQUAD_START_BTN: Pos = Pos::Rel {
    anchor: "cc",
    dx: 644,
    dy: 203,
};
const TERMINAL_LAST_STAGE_BTN: Pos = Pos::Rel {
    anchor: "cb",
    dx: 656,
    dy: -199,
};
const DISMISS_SAFE_TOP: Pos = Pos::Rel {
    anchor: "ct",
    dx: 0,
    dy: 180,
};

#[derive(Clone)]
struct FarmConfig {
    target_stage: Option<String>,
    max_rounds: u32,
    default_cost_per_round: u32,
    initial_sanity: Option<u32>,
    allow_refill: bool,
}

#[derive(Clone)]
struct FarmMetrics {
    rounds_done: Arc<AtomicU32>,
    cost_per_round: Arc<AtomicU32>,
}

/// 跨 `Resync` 持久保留的业务进度（与瞬时计时/等待态彻底隔离）。
struct DurableProgress {
    rounds_done: u32,
    estimated_sanity: Option<u32>,
    cost_per_round: u32,
    stage_selected: bool,
    spent_this_battle: bool,
    /// 已进入战斗或结算期，尚未回到 `stage_detail`/`stage_map`/`home` 计入完成轮数。
    active_battle: bool,
}

impl DurableProgress {
    fn new(cfg: &FarmConfig) -> Self {
        Self {
            rounds_done: 0,
            estimated_sanity: cfg.initial_sanity,
            cost_per_round: cfg.default_cost_per_round,
            stage_selected: false,
            spent_this_battle: false,
            active_battle: false,
        }
    }

    fn epoch(&self) -> (u32, bool, bool) {
        (self.rounds_done, self.stage_selected, self.active_battle)
    }
}

/// 刷理智作战任务（内部由 `CoroTask` 零运行时协程驱动）。
pub struct FarmSanityTask {
    inner: CoroTask,
    metrics: FarmMetrics,
    default_cost_per_round: u32,
}

impl FarmSanityTask {
    /// 构造刷理智任务。`target_stage` 为 `None` 时走「续刷上次作战」，为 `Some(code)` 时组合 `select_stage`。
    pub fn new(
        target_stage: Option<String>,
        max_rounds: u32,
        cost_per_round: u32,
        initial_sanity: Option<u32>,
        allow_refill: bool,
    ) -> Self {
        let normalized_stage = target_stage
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let safe_cost = cost_per_round.max(1);
        let cfg = FarmConfig {
            target_stage: normalized_stage,
            max_rounds,
            default_cost_per_round: safe_cost,
            initial_sanity,
            allow_refill,
        };
        let metrics = FarmMetrics {
            rounds_done: Arc::new(AtomicU32::new(0)),
            cost_per_round: Arc::new(AtomicU32::new(safe_cost)),
        };
        let metrics_for_coro = metrics.clone();
        let inner = CoroTask::new("farm_sanity", "刷理智作战", "战", move |ctx, _now_ms| {
            let cfg = cfg.clone();
            let metrics = metrics_for_coro.clone();
            async move { run_farm_sanity(ctx, cfg, metrics).await }
        });
        Self {
            inner,
            metrics,
            default_cost_per_round: safe_cost,
        }
    }

    /// 已完成的完整作战轮数。
    pub fn rounds_done(&self) -> u32 {
        self.metrics.rounds_done.load(Ordering::Relaxed)
    }

    /// 当前采用的本关单轮理智消耗。
    pub fn current_cost_per_round(&self) -> u32 {
        self.metrics.cost_per_round.load(Ordering::Relaxed)
    }
}

async fn run_farm_sanity(ctx: TaskCtx, cfg: FarmConfig, metrics: FarmMetrics) -> TaskOutcome {
    metrics.rounds_done.store(0, Ordering::Relaxed);
    metrics
        .cost_per_round
        .store(cfg.default_cost_per_round, Ordering::Relaxed);

    let mut durable = DurableProgress::new(&cfg);
    let mut drift_budget = MAX_DRIFT_RESYNCS;

    loop {
        let prev_epoch = durable.epoch();
        match run_from_checkpoint(&ctx, &cfg, &mut durable, &metrics).await {
            Ok(outcome) => return outcome,
            Err(StepErr::Resync(ResyncCause::External)) => {
                // 外部切后台/亮屏恢复：保留已刷轮数与理智估算，不扣漂移预算
                ctx.set_frame_rate(FrameRateMode::Low);
            }
            Err(StepErr::Resync(ResyncCause::Drift)) => {
                ctx.set_frame_rate(FrameRateMode::Low);
                if durable.epoch() != prev_epoch {
                    drift_budget = MAX_DRIFT_RESYNCS;
                } else if drift_budget == 0 {
                    return TaskOutcome::Failed {
                        stop: StopReason::StepStuck,
                        detail: "刷理智作战连续非预期跳屏重同步超过上限".into(),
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
    cfg: &FarmConfig,
    durable: &mut DurableProgress,
    metrics: &FarmMetrics,
) -> CoroResult<TaskOutcome> {
    loop {
        ctx.set_frame_rate(FrameRateMode::Low);
        update_phase(ctx, cfg, durable);

        // 同步配置初始理智到空账本，但不覆盖上游更精确的 OCR 读数
        if ctx.with_ledger(|l| l.sanity.is_none()) {
            if let Some(init) = cfg.initial_sanity {
                durable.estimated_sanity.get_or_insert(init);
            }
        }

        if let Some(done) = check_global_guards(ctx, cfg)? {
            return Ok(done);
        }

        if durable.rounds_done >= cfg.max_rounds {
            return Ok(TaskOutcome::Done {
                summary: format!("已完成 {} 轮作战", durable.rounds_done),
            });
        }

        // 若已在战斗/结算/战前编队，直接顺势接管，避免无意义退出重进
        match ctx.screen().as_deref() {
            Some("battle_running") => {
                if let Some(done) = run_battle_and_dismiss(ctx, cfg, durable, metrics).await? {
                    return Ok(done);
                }
                continue;
            }
            Some("battle_result_win") => {
                if let Some(done) = run_dismiss_loop(ctx, cfg, durable, metrics).await? {
                    return Ok(done);
                }
                continue;
            }
            Some("reward_popup") if durable.active_battle => {
                if let Some(done) = run_dismiss_loop(ctx, cfg, durable, metrics).await? {
                    return Ok(done);
                }
                continue;
            }
            Some("stage_detail" | "stage_map" | "home") if durable.active_battle => {
                let screen = ctx.screen().unwrap_or_else(|| "stage_detail".into());
                finish_one_round(cfg, durable, metrics, &screen);
                continue;
            }
            Some("squad_prebattle") => {
                if let Some(done) = run_squad_prebattle(ctx, cfg, durable).await? {
                    return Ok(done);
                }
                continue;
            }
            _ => {}
        }

        // 指定关卡模式：同一 TaskCtx 内直接组合 `select_stage`（零 CoroTask 套娃）
        if let Some(code) = cfg.target_stage.as_deref() {
            if !durable.stage_selected {
                ctx.set_phase(format!("寻字选关 {code}"));
                match select_stage(ctx, code).await? {
                    StageSelectOutcome::Selected => {
                        durable.stage_selected = true;
                    }
                    StageSelectOutcome::NotFound { reason } => {
                        return Ok(TaskOutcome::Skipped { reason });
                    }
                }
                continue;
            }
        }

        match ctx.screen().as_deref() {
            Some("stage_detail") => {
                if let Some(done) = run_stage_detail(ctx, cfg, durable, metrics).await? {
                    return Ok(done);
                }
            }
            Some("terminal") if cfg.target_stage.is_none() => {
                ctx.set_phase("前往上一次作战");
                ctx.tap(
                    TERMINAL_LAST_STAGE_BTN,
                    Expect::ScreenIn(&["stage_detail"]),
                    4_000,
                    "点击终端「前往上一次作战」",
                )
                .await?;
            }
            _ => {
                if cfg.target_stage.is_some() {
                    // 离开目标关详情后重走寻字选关，避免在未知屏停滞
                    durable.stage_selected = false;
                } else {
                    ctx.goto(RESUME_NAV_GOALS, NAV_TIMEOUT_MS).await?;
                }
            }
        }
    }
}

/// 最高优先级业务拦截：代理失误/战斗失败立即致命停机；理智药弹窗在未开代充时干净收工。
fn check_global_guards(ctx: &TaskCtx, cfg: &FarmConfig) -> CoroResult<Option<TaskOutcome>> {
    match ctx.screen().as_deref() {
        Some(screen @ ("battle_proxy_mistake_dialog" | "battle_result_fail")) => {
            let detail = format!("检测到 {screen}，代理指挥失误或作战失败，已立即停机保护");
            ctx.push_attention(AttentionItem {
                task_id: "farm_sanity".into(),
                level: AttentionLevel::Warning,
                title: "代理指挥失误或作战失败".into(),
                detail: detail.clone(),
                created_at_ms: ctx.now_ms(),
            });
            Err(StepErr::Fatal {
                stop: StopReason::BattleFailed,
                detail,
            })
        }
        Some("sanity_refill_potion") if !cfg.allow_refill => Ok(Some(sanity_exhausted_done())),
        _ => Ok(None),
    }
}

async fn run_stage_detail(
    ctx: &TaskCtx,
    cfg: &FarmConfig,
    durable: &mut DurableProgress,
    metrics: &FarmMetrics,
) -> CoroResult<Option<TaskOutcome>> {
    // 详情抽屉滑入动画期间不发起 OCR 与点击，确保读数完整且不点偏。
    let _ = ctx.wait_settled(Some("stage_detail"), 2_000).await?;

    let (fw, fh) = ctx.frame_size();

    // 1. 异步 OCR 校准当前理智（允许直接复用当帧同 epoch 已就绪读数）
    let sanity_line = match ctx.with_world(|w| w.ocr_line(OCR_KEY_STAGE_SANITY).cloned()) {
        Some(line) => Some(line),
        None => ctx
            .ocr(
                OcrRequest::rec_roi(OCR_KEY_STAGE_SANITY, stage_detail_sanity_roi(fw, fh)),
                OCR_WAIT_TIMEOUT_MS,
            )
            .await?
            .and_then(|s| s.as_line().cloned()),
    };
    if let Some(line) = sanity_line {
        if line.score >= SANITY_OCR_MIN_SCORE {
            if let Some((cur, max)) = parse_sanity_text(&line.text) {
                ctx.with_ledger_mut(|l| {
                    l.sanity = Some((cur, max));
                });
                durable.estimated_sanity = Some(cur);
            }
        }
    }

    // 2. 异步 OCR 校准本关真实理智消耗（覆盖默认值）
    let cost_line = match ctx.with_world(|w| w.ocr_line(OCR_KEY_STAGE_COST).cloned()) {
        Some(line) => Some(line),
        None => ctx
            .ocr(
                OcrRequest::rec_roi(OCR_KEY_STAGE_COST, stage_detail_cost_roi(fw, fh)),
                OCR_WAIT_TIMEOUT_MS,
            )
            .await?
            .and_then(|s| s.as_line().cloned()),
    };
    if let Some(line) = cost_line {
        if line.score >= COST_OCR_MIN_SCORE {
            if let Some(cost) = parse_stage_cost_text(&line.text) {
                ctx.with_ledger_mut(|l| {
                    l.stage_cost = Some(cost);
                });
                durable.cost_per_round = cost;
                metrics.cost_per_round.store(cost, Ordering::Relaxed);
            }
        }
    }

    // 3. 预算闸：理智不足且不允许代充时干净收工，绝不阻断后续日常任务
    let cost = effective_cost(ctx, durable);
    if !cfg.allow_refill && effective_sanity(ctx, durable).is_some_and(|cur| cur < cost) {
        return Ok(Some(sanity_exhausted_done()));
    }

    // 4. 代理指挥勾选框强校验：明确探测到未勾选时自动尝试勾选并复核，失败即停机拒手打
    match ctx.with_world(|w| w.probes.proxy_auto_checked) {
        Some(true) => {
            ctx.with_ledger_mut(|l| {
                l.proxy_auto_enabled = Some(true);
            });
        }
        Some(false) => {
            ctx.set_phase("勾选代理指挥");
            let checked = ctx
                .tap_inplace_verified(
                    PROXY_AUTO_CHECKBOX,
                    "stage_detail",
                    PROXY_CHECK_WAIT_MS,
                    |w| w.probes.proxy_auto_checked == Some(true),
                    MAX_PROXY_CHECK_TRIES,
                    "点击勾选右下角「代理指挥」",
                )
                .await?;
            if checked {
                ctx.with_ledger_mut(|l| {
                    l.proxy_auto_enabled = Some(true);
                });
            } else if ctx.with_world(|w| w.probes.proxy_auto_checked) == Some(false) {
                ctx.with_ledger_mut(|l| {
                    l.proxy_auto_enabled = Some(false);
                });
                let detail = format!(
                    "尝试勾选「代理指挥」{MAX_PROXY_CHECK_TRIES} 次后仍未生效，已停机防止无代理手打"
                );
                ctx.push_attention(AttentionItem {
                    task_id: "farm_sanity".into(),
                    level: AttentionLevel::Warning,
                    title: "代理指挥未开启".into(),
                    detail: detail.clone(),
                    created_at_ms: ctx.now_ms(),
                });
                return Err(StepErr::Fatal {
                    stop: StopReason::BattleFailed,
                    detail,
                });
            }
        }
        None => {
            // 未启用或当前帧无局部探针（含向后兼容单测）：保持放行
        }
    }

    // 5. 点击右下角蓝色「开始行动」进入编队确认页
    update_phase(ctx, cfg, durable);
    ctx.tap(
        STAGE_DETAIL_START_BTN,
        Expect::ScreenIn(&["squad_prebattle", "sanity_refill_potion"]),
        4_000,
        format!("点击关卡开始行动（消耗 {cost} 理智）"),
    )
    .await?;

    Ok(None)
}

async fn run_squad_prebattle(
    ctx: &TaskCtx,
    cfg: &FarmConfig,
    durable: &DurableProgress,
) -> CoroResult<Option<TaskOutcome>> {
    let cost = effective_cost(ctx, durable);
    if !cfg.allow_refill && effective_sanity(ctx, durable).is_some_and(|cur| cur < cost) {
        return Ok(Some(sanity_exhausted_done()));
    }
    ctx.tap(
        SQUAD_START_BTN,
        Expect::ScreenIn(&["battle_running"]),
        5_000,
        "点击编队界面开始行动",
    )
    .await?;
    Ok(None)
}

async fn run_battle_and_dismiss(
    ctx: &TaskCtx,
    cfg: &FarmConfig,
    durable: &mut DurableProgress,
    metrics: &FarmMetrics,
) -> CoroResult<Option<TaskOutcome>> {
    durable.active_battle = true;
    if !durable.spent_this_battle {
        let cost = effective_cost(ctx, durable);
        if let Some(est) = durable.estimated_sanity.as_mut() {
            *est = est.saturating_sub(cost);
        }
        ctx.with_ledger_mut(|l| {
            if let Some((cur, _)) = l.sanity.as_mut() {
                *cur = cur.saturating_sub(cost);
            }
        });
        durable.spent_this_battle = true;
    }

    let battle_since_ms = ctx.now_ms();
    ctx.set_frame_rate(FrameRateMode::Idle);

    loop {
        if let Some(done) = check_global_guards(ctx, cfg)? {
            ctx.set_frame_rate(FrameRateMode::Low);
            return Ok(Some(done));
        }

        match ctx.screen().as_deref() {
            Some("battle_running") => {
                if ctx.now_ms().saturating_sub(battle_since_ms) > BATTLE_TIMEOUT_MS {
                    return Err(StepErr::Fatal {
                        stop: StopReason::BattleTimeout,
                        detail: format!(
                            "作战持续超过 {} 秒仍未结算，已安全停机",
                            BATTLE_TIMEOUT_MS / 1_000
                        ),
                    });
                }
                ctx.set_frame_rate(FrameRateMode::Idle);
                ctx.wait_once("作战进行中", FrameRateMode::Idle).await?;
            }
            Some("battle_result_win" | "reward_popup") => {
                ctx.set_frame_rate(FrameRateMode::Low);
                return run_dismiss_loop(ctx, cfg, durable, metrics).await;
            }
            Some("stage_detail" | "stage_map" | "home") => {
                let screen = ctx.screen().unwrap_or_else(|| "stage_detail".into());
                ctx.set_frame_rate(FrameRateMode::Low);
                finish_one_round(cfg, durable, metrics, &screen);
                return Ok(None);
            }
            None => {
                // 战斗切结算期间常出现短暂黑屏/过渡，沿用战斗超时守望而不盲点。
                if ctx.now_ms().saturating_sub(battle_since_ms) > BATTLE_TIMEOUT_MS {
                    return Err(StepErr::Fatal {
                        stop: StopReason::BattleTimeout,
                        detail: "作战过渡画面持续超时，已安全停机".into(),
                    });
                }
                ctx.set_frame_rate(FrameRateMode::Idle);
                ctx.wait_once("等待作战画面恢复", FrameRateMode::Idle)
                    .await?;
            }
            Some(unexpected) => {
                return Err(StepErr::Fatal {
                    stop: StopReason::UnknownScreen,
                    detail: format!("作战期出现非预期界面({unexpected})，禁止盲点"),
                });
            }
        }
    }
}

async fn run_dismiss_loop(
    ctx: &TaskCtx,
    cfg: &FarmConfig,
    durable: &mut DurableProgress,
    metrics: &FarmMetrics,
) -> CoroResult<Option<TaskOutcome>> {
    ctx.set_frame_rate(FrameRateMode::Low);
    durable.active_battle = true;
    let dismiss_since_ms = ctx.now_ms();
    let mut last_tap_ms: Option<u64> = None;

    loop {
        if let Some(done) = check_global_guards(ctx, cfg)? {
            return Ok(Some(done));
        }

        match ctx.screen().as_deref() {
            Some("battle_result_win" | "reward_popup") => {
                if ctx.now_ms().saturating_sub(dismiss_since_ms) > DISMISS_TIMEOUT_MS {
                    return Err(StepErr::Fatal {
                        stop: StopReason::DismissTimeout,
                        detail: "结算页超时未能退出，已安全停机".into(),
                    });
                }
                if let Some(last) = last_tap_ms {
                    if ctx.now_ms().saturating_sub(last) < DISMISS_TAP_INTERVAL_MS {
                        ctx.wait_once("结算点击节流等待中", FrameRateMode::Low)
                            .await?;
                        continue;
                    }
                }
                last_tap_ms = Some(ctx.now_ms());
                ctx.tap(
                    DISMISS_SAFE_TOP,
                    Expect::ElapsedMs(DISMISS_TAP_INTERVAL_MS),
                    2_500,
                    "点击顶部安全区关闭结算/掉落弹窗",
                )
                .await?;
            }
            Some("stage_detail" | "stage_map" | "home") => {
                let screen = ctx.screen().unwrap_or_else(|| "stage_detail".into());
                finish_one_round(cfg, durable, metrics, &screen);
                return Ok(None);
            }
            None => {
                // 多页掉落之间偶发短暂无识别帧：绝不盲点，仅观察等待至超时停机。
                if ctx.now_ms().saturating_sub(dismiss_since_ms) > DISMISS_TIMEOUT_MS {
                    return Err(StepErr::Fatal {
                        stop: StopReason::DismissTimeout,
                        detail: "结算过渡未知屏超时，已安全停机".into(),
                    });
                }
                ctx.wait_once("结算过渡观察中", FrameRateMode::Low).await?;
            }
            Some(unexpected) => {
                // 严守安全红线：结算期若跳出 `dialog_confirm` 等非预期已知屏，禁止继续点结算位。
                return Err(StepErr::Fatal {
                    stop: StopReason::UnknownScreen,
                    detail: format!("结算期出现非预期界面({unexpected})，禁止盲点"),
                });
            }
        }
    }
}

fn finish_one_round(
    cfg: &FarmConfig,
    durable: &mut DurableProgress,
    metrics: &FarmMetrics,
    return_screen: &str,
) {
    durable.rounds_done += 1;
    durable.spent_this_battle = false;
    durable.active_battle = false;
    metrics
        .rounds_done
        .store(durable.rounds_done, Ordering::Relaxed);

    // 指定关卡模式下，若结算后退到了地图或主页，需要重新经由 `select_stage` 打开目标关；
    // 若直接回到 `stage_detail`，仍停留在同一目标关，可直接进入下一轮校准。
    if cfg.target_stage.is_some() && return_screen != "stage_detail" {
        durable.stage_selected = false;
    }
}

fn effective_sanity(ctx: &TaskCtx, durable: &DurableProgress) -> Option<u32> {
    ctx.with_ledger(|l| l.sanity.map(|(cur, _)| cur))
        .or(durable.estimated_sanity)
}

fn effective_cost(ctx: &TaskCtx, durable: &DurableProgress) -> u32 {
    ctx.with_ledger(|l| l.stage_cost)
        .unwrap_or(durable.cost_per_round)
        .max(1)
}

fn sanity_exhausted_done() -> TaskOutcome {
    TaskOutcome::Done {
        summary: "理智不足，已收工".into(),
    }
}

fn update_phase(ctx: &TaskCtx, cfg: &FarmConfig, durable: &DurableProgress) {
    let stage_tag = cfg.target_stage.as_deref().unwrap_or("上次作战");
    ctx.set_phase(format!(
        "{stage_tag} {}/{} 轮 (-{}理智)",
        durable.rounds_done, cfg.max_rounds, durable.cost_per_round
    ));
}

impl DailyTask for FarmSanityTask {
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
        self.metrics.rounds_done.store(0, Ordering::Relaxed);
        self.metrics
            .cost_per_round
            .store(self.default_cost_per_round, Ordering::Relaxed);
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
    use crate::perception::ocr::{OcrBox, OcrLine};
    use crate::tasks::stage_select::STAGE_MAP_OCR_KEY;
    use crate::types::{NAV_BASE_H, NAV_BASE_W};
    use crate::Action;

    fn world_at(now_ms: u64, screen: &str, epoch: u64) -> WorldState {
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

    fn insert_line(world: &mut WorldState, req_id: u64, key: &str, text: &str) {
        world.insert_ocr(OcrSnapshot {
            request_id: req_id,
            screen_epoch: world.screen_epoch,
            key: key.to_string(),
            result: OcrResultKind::Line(OcrLine {
                text: text.to_string(),
                score: 0.98,
                infer_ms: 8.0,
            }),
            collected_at_ms: world.now_ms,
            captured_at_ms: 0,
        });
    }

    #[test]
    fn two_round_loop_calibrates_18_sanity_cost_and_throttles_dismiss() {
        let mut task = FarmSanityTask::new(None, 2, 6, None, false);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        let mut now = 1_000u64;
        let mut epoch = 1u64;

        // 1) 主页 → NavigateTo；终端 → 点击「前往上一次作战」
        let home = world_at(now, "home", epoch);
        assert!(matches!(
            task.tick(&home, &mut ledger),
            TaskStep::NavigateTo { .. }
        ));

        now += 1_000;
        epoch += 1;
        let terminal = world_at(now, "terminal", epoch);
        assert!(matches!(
            task.tick(&terminal, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { .. },
                ..
            }
        ));

        for round in 0..2u32 {
            // 2) 进入 stage_detail，按序请求 stage_sanity 与 stage_cost OCR，把默认 6 校准为 18
            now += 2_000;
            epoch += 1;
            let mut detail = world_at(now, "stage_detail", epoch);
            match task.tick(&detail, &mut ledger) {
                TaskStep::NeedOcr(req) => assert_eq!(req.key, OCR_KEY_STAGE_SANITY),
                other => panic!("第 {round} 轮应请求理智 OCR，实得 {other:?}"),
            }

            let cur_sanity = 60 - round * 18;
            insert_line(
                &mut detail,
                100 + round as u64 * 2,
                OCR_KEY_STAGE_SANITY,
                &format!("{cur_sanity}/135"),
            );
            match task.tick(&detail, &mut ledger) {
                TaskStep::NeedOcr(req) => assert_eq!(req.key, OCR_KEY_STAGE_COST),
                other => panic!("第 {round} 轮应请求关卡消耗 OCR，实得 {other:?}"),
            }

            insert_line(
                &mut detail,
                101 + round as u64 * 2,
                OCR_KEY_STAGE_COST,
                "-18",
            );
            match task.tick(&detail, &mut ledger) {
                TaskStep::Act {
                    action: Action::Tap { .. },
                    ..
                } => {}
                other => panic!("第 {round} 轮校准后应点开始行动，实得 {other:?}"),
            }
            assert_eq!(ledger.sanity, Some((cur_sanity, 135)));
            assert_eq!(ledger.stage_cost, Some(18));
            assert_eq!(task.current_cost_per_round(), 18);

            // 3) 编队确认 → 开战（战斗期间帧率降为 Idle）
            now += 1_500;
            epoch += 1;
            let squad = world_at(now, "squad_prebattle", epoch);
            assert!(matches!(
                task.tick(&squad, &mut ledger),
                TaskStep::Act {
                    action: Action::Tap { .. },
                    ..
                }
            ));

            now += 2_000;
            epoch += 1;
            let battle = world_at(now, "battle_running", epoch);
            assert!(matches!(
                task.tick(&battle, &mut ledger),
                TaskStep::Wait {
                    rate: FrameRateMode::Idle,
                    ..
                }
            ));
            assert_eq!(task.frame_rate_hint(), FrameRateMode::Idle);

            // 4) 胜利结算 + 掉落弹窗：验证 1.5s 节流
            now += 60_000;
            epoch += 1;
            let win = world_at(now, "battle_result_win", epoch);
            assert!(matches!(
                task.tick(&win, &mut ledger),
                TaskStep::Act {
                    action: Action::Tap { .. },
                    ..
                }
            ));

            // 500ms 内处于节流窗口，不得连点
            let win_soon = world_at(now + 500, "battle_result_win", epoch);
            assert!(matches!(
                task.tick(&win_soon, &mut ledger),
                TaskStep::Wait { .. }
            ));

            // 1600ms 后弹出 reward_popup，允许再次点击
            now += 1_600;
            epoch += 1;
            let popup = world_at(now, "reward_popup", epoch);
            assert!(matches!(
                task.tick(&popup, &mut ledger),
                TaskStep::Act {
                    action: Action::Tap { .. },
                    ..
                }
            ));

            // 5) 回到 stage_detail，轮数 +1；第 2 轮完成直接 Done
            now += 2_000;
            epoch += 1;
            let back_detail = world_at(now, "stage_detail", epoch);
            let step = task.tick(&back_detail, &mut ledger);
            if round == 1 {
                assert!(matches!(step, TaskStep::Finish(TaskOutcome::Done { .. })));
            } else {
                // 第 1 轮结束后直接进入下一轮 OCR 校准
                assert!(matches!(step, TaskStep::NeedOcr(_)));
            }
        }

        assert_eq!(task.rounds_done(), 2);
    }

    #[test]
    fn sanity_refill_potion_and_low_ocr_sanity_finish_cleanly_as_done() {
        // 场景 A：遇到理智恢复弹窗且未开代充 → 干净 Done，不阻塞后续日常任务
        let mut task = FarmSanityTask::new(None, 5, 18, Some(100), false);
        let mut ledger = AccountLedger::default();
        task.reset(0);
        let potion = world_at(1_000, "sanity_refill_potion", 1);
        assert_eq!(
            task.tick(&potion, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done {
                summary: "理智不足，已收工".into(),
            })
        );

        // 场景 B：OCR 实读 12/135 且本关消耗 18 → 干净 Done
        let mut task2 = FarmSanityTask::new(None, 5, 6, None, false);
        let mut ledger2 = AccountLedger::default();
        task2.reset(0);
        let mut detail = world_at(2_000, "stage_detail", 2);
        insert_line(&mut detail, 1, OCR_KEY_STAGE_SANITY, "12/135");
        let _ = task2.tick(&detail, &mut ledger2);
        insert_line(&mut detail, 2, OCR_KEY_STAGE_COST, "-18");
        assert_eq!(
            task2.tick(&detail, &mut ledger2),
            TaskStep::Finish(TaskOutcome::Done {
                summary: "理智不足，已收工".into(),
            })
        );
    }

    #[test]
    fn proxy_mistake_dialog_and_unexpected_dismiss_screen_fail_safely() {
        let mut task = FarmSanityTask::new(None, 5, 6, Some(100), false);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 战斗期间遇代理指挥失误弹窗 → 写 Warning 并返回 BattleFailed
        let battle = world_at(1_000, "battle_running", 1);
        let _ = task.tick(&battle, &mut ledger);

        let mistake = world_at(5_000, "battle_proxy_mistake_dialog", 2);
        match task.tick(&mistake, &mut ledger) {
            TaskStep::Finish(TaskOutcome::Failed { stop, .. }) => {
                assert_eq!(stop, StopReason::BattleFailed);
            }
            other => panic!("代理失误弹窗应立即 BattleFailed，实得 {other:?}"),
        }
        assert_eq!(ledger.attentions.len(), 1);
        assert_eq!(ledger.attentions[0].level, AttentionLevel::Warning);

        // 结算期出现 dialog_confirm 绝不盲点，直接 UnknownScreen 停机
        let mut task2 = FarmSanityTask::new(None, 5, 6, Some(100), false);
        let mut ledger2 = AccountLedger::default();
        task2.reset(0);
        let win = world_at(1_000, "battle_result_win", 1);
        assert!(matches!(
            task2.tick(&win, &mut ledger2),
            TaskStep::Act { .. }
        ));
        let dialog = world_at(3_000, "dialog_confirm", 2);
        assert!(matches!(
            task2.tick(&dialog, &mut ledger2),
            TaskStep::Finish(TaskOutcome::Failed {
                stop: StopReason::UnknownScreen,
                ..
            })
        ));
    }

    #[test]
    fn proxy_auto_unchecked_auto_enables_and_records_ledger() {
        let mut task = FarmSanityTask::new(None, 1, 6, Some(100), false);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        let mut detail = world_at(1_000, "stage_detail", 1);
        detail.probes.proxy_auto_checked = Some(false);
        insert_line(&mut detail, 1, OCR_KEY_STAGE_SANITY, "100/135");
        insert_line(&mut detail, 2, OCR_KEY_STAGE_COST, "-6");

        let (expected_px, expected_py) = PROXY_AUTO_CHECKBOX.resolve(NAV_BASE_W, NAV_BASE_H);
        // 1) 探测到代理未勾选 → 先点击代理勾选框，等待 >= 500ms 复核
        match task.tick(&detail, &mut ledger) {
            TaskStep::Act {
                action: Action::Tap { x, y },
                expect: Expect::ElapsedMs(wait_ms),
                label,
                ..
            } => {
                assert!((x - expected_px).abs() < 1e-6);
                assert!((y - expected_py).abs() < 1e-6);
                assert!(wait_ms >= 500);
                assert!(label.contains("代理指挥"));
            }
            other => panic!("应先点击勾选代理指挥，实得 {other:?}"),
        }

        // 2) 复核帧显示代理已勾选 → 同步写入账本并点击开始行动
        detail.now_ms = 1_600;
        detail.probes.proxy_auto_checked = Some(true);
        match task.tick(&detail, &mut ledger) {
            TaskStep::Act {
                action: Action::Tap { .. },
                label,
                ..
            } => {
                assert!(label.contains("开始行动"));
            }
            other => panic!("代理勾选生效后应放行点击开始行动，实得 {other:?}"),
        }
        assert_eq!(ledger.proxy_auto_enabled, Some(true));
        assert!(ledger.attentions.is_empty());
    }

    #[test]
    fn proxy_auto_fails_safe_after_two_unsuccessful_toggle_attempts() {
        let mut task = FarmSanityTask::new(None, 1, 6, Some(100), false);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        let mut detail = world_at(1_000, "stage_detail", 1);
        detail.probes.proxy_auto_checked = Some(false);
        insert_line(&mut detail, 1, OCR_KEY_STAGE_SANITY, "100/135");
        insert_line(&mut detail, 2, OCR_KEY_STAGE_COST, "-6");

        // 第 1 次尝试勾选
        assert!(matches!(
            task.tick(&detail, &mut ledger),
            TaskStep::Act { ref label, .. } if label.contains("代理指挥")
        ));
        // 第 2 次尝试勾选（仍为 Some(false)）
        detail.now_ms = 1_600;
        assert!(matches!(
            task.tick(&detail, &mut ledger),
            TaskStep::Act { ref label, .. } if label.contains("代理指挥")
        ));
        // 2 次复核仍为 Some(false) → 写 Warning 并 BattleFailed 停机，绝不盲目开打
        detail.now_ms = 2_200;
        match task.tick(&detail, &mut ledger) {
            TaskStep::Finish(TaskOutcome::Failed { stop, .. }) => {
                assert_eq!(stop, StopReason::BattleFailed);
            }
            other => panic!("代理 2 次未能勾选必须 BattleFailed 停机，实得 {other:?}"),
        }
        assert_eq!(ledger.proxy_auto_enabled, Some(false));
        assert_eq!(ledger.attentions.len(), 1);
        assert_eq!(ledger.attentions[0].level, AttentionLevel::Warning);
    }

    #[test]
    fn target_stage_composes_select_stage_in_single_coro_ctx() {
        let mut task = FarmSanityTask::new(Some("1-7".into()), 1, 6, Some(100), false);
        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 1) 在 stage_map 经由可组合 select_stage 寻字命中 1-7
        let mut map = world_at(1_000, "stage_map", 1);
        assert!(matches!(
            task.tick(&map, &mut ledger),
            TaskStep::NeedOcr(ref req) if req.key == STAGE_MAP_OCR_KEY
        ));
        map.insert_ocr(OcrSnapshot {
            request_id: 1,
            screen_epoch: 1,
            key: STAGE_MAP_OCR_KEY.into(),
            result: OcrResultKind::Boxes(vec![OcrBox {
                text: "1-7".into(),
                score: 0.99,
                x0: 0.50,
                y0: 0.28,
                x1: 0.58,
                y1: 0.34,
                cx: 0.54,
                cy: 0.31,
            }]),
            collected_at_ms: 1_200,
            captured_at_ms: 0,
        });
        assert!(matches!(
            task.tick(&map, &mut ledger),
            TaskStep::Act {
                action: Action::Tap { x, y },
                ..
            } if (x - 0.54).abs() < 1e-6 && (y - 0.31).abs() < 1e-6
        ));

        // 2) 进入 stage_detail 后直接切入理智 OCR 校准
        let detail = world_at(2_000, "stage_detail", 2);
        assert!(matches!(
            task.tick(&detail, &mut ledger),
            TaskStep::NeedOcr(ref req) if req.key == OCR_KEY_STAGE_SANITY
        ));
    }
}
