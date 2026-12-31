//! 零运行时无栈协程执行器（`CoroTask` / `TaskCtx`）。
//!
//! 为什么用纯 `std::future` 实现 `DailyTask: Send` 适配器而非引入 `tokio` 或继续手写大枚举：
//! - 零异步运行时依赖、零 `unsafe`（使用 6 行标准 `std::task::Wake` + `OnceLock<Waker>`），
//!   每帧由 `PipelineEngine` 精确 `poll` 一次，每个 `.await` 让出唯一 `TaskStep`；
//! - 对外完全兼容 `DailyTask: Send` 与 UniFFI `EngineTick`，支持新任务直接协程化、旧任务逐个平滑迁移；
//! - 通过 `Err(StepErr::Resync(cause))` + `?` 实现结构化退栈至 `checkpoint`，把持久业务进度与瞬时交互态彻底隔离；
//! - 内置开工前审计出的全部 P0/P1 防线：
//!   1. `LedgerLoanGuard` RAII 借还唯一真相源 `AccountLedger`（绝不跨 `.await` 持锁，panic 安全）；
//!   2. `ResyncCause::External` 与 `Drift` 分离，外部切后台不扣防活锁预算，恢复首帧等平滑出稳定屏；
//!   3. `ctx.ocr()` 按 `(screen_epoch, request_id)` 基线过滤，彻底杜绝同屏翻页读回旧页快照；
//!   4. `ctx.scroll_find()` 按相邻页 OCR 文本集合指纹判底，绝不依赖不会递增的 `screen_epoch`；
//!   5. `ctx.tap_until()` / `ctx.tap_inplace_verified()` 消费 `LastStepFeedback`，冷却不扣重试、硬禁区立即致命、
//!      且彻底废除全屏 `!is_settled` 假判据（强制覆盖无障碍 140–360ms 手势延迟）。

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Wake, Waker};

use crate::engine::task::{
    DailyTask, Expect, LastStepFeedback, OcrRequest, TaskOutcome, TaskStep,
};
use crate::engine::world::{AccountLedger, AttentionItem, OcrResultKind, OcrSnapshot, WorldState};
use crate::perception::ocr::OcrBox;
use crate::types::{FrameRateMode, Pos, StopReason, NAV_BASE_H, NAV_BASE_W};
use crate::Action;

/// 外部重同步恢复后等待 `TemporalSmoother` 收敛出首个稳定屏的最长观察时长（毫秒）。
const EXTERNAL_RESYNC_CONVERGE_MS: u64 = 4_000;
/// `ctx.tap_until` 每次点击后的最小等待窗（毫秒），覆盖 Android 无障碍 80–300ms 随机延迟 + 60ms 按压。
const MIN_TAP_SETTLE_MS: u64 = 450;
/// `ctx.tap_inplace_verified` 每次页内点击后的最小等待窗（毫秒）。
const MIN_INPLACE_SETTLE_MS: u64 = 500;
/// `ctx.dismiss_rewards` 两次收起奖励弹窗的最小间隔（毫秒）。
const REWARD_DISMISS_WAIT_MS: u64 = 1_200;

struct NoopWake;

impl Wake for NoopWake {
    fn wake(self: Arc<Self>) {}
    fn wake_by_ref(self: &Arc<Self>) {}
}

/// 纯安全、无 MSRV 限制的静态空 `Waker`（兼容 Rust 1.51+，零 `unsafe`）。
fn noop_waker() -> &'static Waker {
    static WAKER: OnceLock<Waker> = OnceLock::new();
    WAKER.get_or_init(|| Waker::from(Arc::new(NoopWake)))
}

/// 协程退栈重同步的来源分类：区分合法外部中断与运行期非预期漂移。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResyncCause {
    /// 系统级重同步（切后台、收起面板、亮屏恢复、无障碍重连）：不扣减防活锁漂移预算。
    External,
    /// 运行期画面漂移（意外跳屏、L1 关闭弹窗后被踢回 `home`）：扣减局部 `drift_budget`。
    Drift,
}

/// 协程步骤执行错误：可恢复退栈（`Resync`）或不可恢复致命收口（`Fatal`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepErr {
    Resync(ResyncCause),
    Fatal { stop: StopReason, detail: String },
}

pub type CoroResult<T = ()> = Result<T, StepErr>;

/// 每次 `.await` 恢复时附带的上一步执行回执。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepResume {
    pub feedback: LastStepFeedback,
}

struct CoroBridge {
    world: Option<Arc<WorldState>>,
    ledger: Option<AccountLedger>,
    out_step: Option<TaskStep>,
    pending_resync: Option<ResyncCause>,
    last_feedback: LastStepFeedback,
    phase: String,
    frame_rate: FrameRateMode,
    /// 记录本协程各逻辑 OCR key 最近已消费的 `(screen_epoch, request_id)`，防同屏翻页读旧快照。
    consumed_ocr: BTreeMap<String, (u64, u64)>,
}

impl CoroBridge {
    fn new(initial_phase: impl Into<String>) -> Self {
        Self {
            world: None,
            ledger: None,
            out_step: None,
            pending_resync: None,
            last_feedback: LastStepFeedback::None,
            phase: initial_phase.into(),
            frame_rate: FrameRateMode::Low,
            consumed_ocr: BTreeMap::new(),
        }
    }
}

/// RAII 账本借还守卫：确保 `poll` 正常返回或意外 panic 时都无条件把 `AccountLedger` 归还给调用方。
struct LedgerLoanGuard<'a> {
    bridge: &'a Arc<Mutex<CoroBridge>>,
    target: &'a mut AccountLedger,
}

impl<'a> LedgerLoanGuard<'a> {
    fn loan(bridge: &'a Arc<Mutex<CoroBridge>>, target: &'a mut AccountLedger) -> Self {
        let taken = std::mem::take(target);
        bridge.lock().unwrap().ledger = Some(taken);
        Self { bridge, target }
    }
}

impl Drop for LedgerLoanGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut b) = self.bridge.lock() {
            if let Some(returned) = b.ledger.take() {
                *self.target = returned;
            }
            b.world = None;
        }
    }
}

/// 传给业务 `async fn` 的协程上下文（可 `Clone`，严格 `Send + Sync`）。
///
/// 所有内部访问均在极短临界区内完成并立即释放锁，绝不跨 `.await` 持锁。
#[derive(Clone)]
pub struct TaskCtx {
    bridge: Arc<Mutex<CoroBridge>>,
}

impl TaskCtx {
    /// 只读访问当前帧 `WorldState`（零深拷贝，闭包内禁止 `.await`）。
    pub fn with_world<R>(&self, f: impl FnOnce(&WorldState) -> R) -> R {
        let guard = self.bridge.lock().unwrap();
        let w = guard
            .world
            .as_deref()
            .expect("WorldState must be loaded during poll");
        f(w)
    }

    /// 获取当前帧单调时间戳（毫秒）。
    pub fn now_ms(&self) -> u64 {
        self.with_world(|w| w.now_ms)
    }

    /// 获取当前帧稳定屏名。
    pub fn screen(&self) -> Option<String> {
        self.with_world(|w| w.stable_screen.clone())
    }

    /// 判断当前稳定屏是否等于目标屏名（零分配）。
    pub fn is_screen(&self, target: &str) -> bool {
        self.with_world(|w| w.stable_screen.as_deref() == Some(target))
    }

    /// 判断当前稳定屏是否位于指定集合内（零分配）。
    pub fn is_screen_in(&self, targets: &[&str]) -> bool {
        self.with_world(|w| {
            w.stable_screen
                .as_deref()
                .is_some_and(|s| targets.contains(&s))
        })
    }

    /// 获取当前 `screen_epoch`。
    pub fn screen_epoch(&self) -> u64 {
        self.with_world(|w| w.screen_epoch)
    }

    /// 获取当前画面是否已静止落定（`FrameDiff::is_settled`）。
    pub fn is_settled(&self) -> bool {
        self.with_world(|w| w.motion.is_settled)
    }

    /// 获取安全的当前帧宽高（为 0 时回落基准分辨率）。
    pub fn frame_size(&self) -> (u32, u32) {
        self.with_world(|w| {
            if w.frame_w == 0 || w.frame_h == 0 {
                (NAV_BASE_W, NAV_BASE_H)
            } else {
                (w.frame_w, w.frame_h)
            }
        })
    }

    /// 将 `Pos` 按当前帧尺寸解算为归一化坐标 `(x, y)`。
    pub fn resolve_pos(&self, pos: Pos) -> (f64, f64) {
        let (fw, fh) = self.frame_size();
        pos.resolve(fw, fh)
    }

    /// 只读访问共享账号账本（唯一真相源）。
    pub fn with_ledger<R>(&self, f: impl FnOnce(&AccountLedger) -> R) -> R {
        let guard = self.bridge.lock().unwrap();
        let ledger = guard
            .ledger
            .as_ref()
            .expect("AccountLedger must be loaned during poll");
        f(ledger)
    }

    /// 可变访问共享账号账本（唯一真相源）。
    pub fn with_ledger_mut<R>(&self, f: impl FnOnce(&mut AccountLedger) -> R) -> R {
        let mut guard = self.bridge.lock().unwrap();
        let ledger = guard
            .ledger
            .as_mut()
            .expect("AccountLedger must be loaned during poll");
        f(ledger)
    }

    /// 向共享账本写入一条非阻塞待关注事项（自动按 `(task_id, title, detail)` 去重）。
    pub fn push_attention(&self, item: AttentionItem) -> bool {
        self.with_ledger_mut(|l| l.push_attention(item))
    }

    /// 更新当前诊断阶段文案（同步反映到 `TaskReport.summary` 与 `EventLog`）。
    pub fn set_phase(&self, phase: impl Into<String>) {
        self.bridge.lock().unwrap().phase = phase.into();
    }

    /// 设置当前建议采帧档位（例如战斗等待期切 `FrameRateMode::Idle` 省电）。
    pub fn set_frame_rate(&self, rate: FrameRateMode) {
        self.bridge.lock().unwrap().frame_rate = rate;
    }

    /// 让出当前帧唯一 `TaskStep` 并挂起；下帧恢复时若有 `Resync` 信号则沿 `?` 自动退栈。
    pub fn yield_step(&self, step: TaskStep) -> impl Future<Output = CoroResult<StepResume>> {
        YieldStep {
            bridge: Arc::clone(&self.bridge),
            step: Some(step),
        }
    }

    /// 让出当前帧等待一步。
    pub async fn wait_once(
        &self,
        reason: impl Into<String>,
        rate: FrameRateMode,
    ) -> CoroResult<StepResume> {
        self.yield_step(TaskStep::Wait {
            reason: reason.into(),
            rate,
        })
        .await
    }

    /// 委托 `PipelineEngine` + `ScreenGraph` 安全多跳导航至 `goals` 之一。
    pub async fn goto(&self, goals: &'static [&'static str], timeout_ms: u64) -> CoroResult<()> {
        self.set_phase(format!("导航至 {goals:?}"));
        loop {
            if self.is_screen_in(goals) {
                return Ok(());
            }
            self.yield_step(TaskStep::NavigateTo { goals, timeout_ms })
                .await?;
        }
    }

    /// 等待当前画面静止落定（`motion.is_settled == true`）；
    /// 若指定了 `expected_screen` 且画面漂移离开，立即返回 `Err(StepErr::Resync(Drift))`；
    /// 超出 `timeout_ms` 返回 `Ok(false)` 供业务层按需兜底（避免动态立绘/粒子导致无限死等）。
    pub async fn wait_settled(
        &self,
        expected_screen: Option<&str>,
        timeout_ms: u64,
    ) -> CoroResult<bool> {
        let started_ms = self.now_ms();
        loop {
            if let Some(exp) = expected_screen {
                if !self.is_screen(exp) {
                    return Err(StepErr::Resync(ResyncCause::Drift));
                }
            }
            if self.is_settled() {
                return Ok(true);
            }
            if timeout_ms > 0 && self.now_ms().saturating_sub(started_ms) >= timeout_ms {
                return Ok(false);
            }
            self.wait_once("等待画面落定", FrameRateMode::Low).await?;
        }
    }

    /// 执行一次受护栏保护的交互动作：
    /// - 命中 `ActionGuard` 冷却（如 `Back` 1.8s 冷却）时自动等待冷却后重试，不消耗调用方业务计数；
    /// - 命中 `ActionGuard` 硬禁区或非法坐标时立即返回 `Err(StepErr::Fatal(RouterError, ...))`，绝不静默重试。
    pub async fn act(
        &self,
        action: Action,
        expect: Expect,
        timeout_ms: u64,
        label: impl Into<String>,
    ) -> CoroResult<LastStepFeedback> {
        let label = label.into();
        loop {
            let resume = self
                .yield_step(TaskStep::Act {
                    action,
                    expect,
                    timeout_ms,
                    label: label.clone(),
                })
                .await?;
            match resume.feedback {
                LastStepFeedback::BlockedCooldown { .. } => continue,
                LastStepFeedback::BlockedForbidden(reason) => {
                    return Err(StepErr::Fatal {
                        stop: StopReason::RouterError,
                        detail: reason,
                    });
                }
                other => return Ok(other),
            }
        }
    }

    /// 点击 `pos`（自动按当前帧分辨率解算 `Pos::Rel`）。
    pub async fn tap(
        &self,
        pos: Pos,
        expect: Expect,
        timeout_ms: u64,
        label: impl Into<String>,
    ) -> CoroResult<LastStepFeedback> {
        let (x, y) = self.resolve_pos(pos);
        self.act(Action::Tap { x, y }, expect, timeout_ms, label)
            .await
    }

    /// 异步请求 OCR 并严格等待新鲜回包：
    /// 1. 强制先等待画面落定（最长 `min(timeout_ms / 2, 2_500)` ms，防动画未稳读残）；
    /// 2. 入口记录当前快照基线与已消费记录 `(screen_epoch, request_id)`，**彻底根治同屏翻页读回旧页快照**；
    /// 3. 画面漂移离开起始屏立即返回 `Err(StepErr::Resync(Drift))`；超时返回 `Ok(None)` 供业务降级处理。
    pub async fn ocr(
        &self,
        req: OcrRequest,
        timeout_ms: u64,
    ) -> CoroResult<Option<OcrSnapshot>> {
        let expected_screen = self.screen().ok_or(StepErr::Resync(ResyncCause::Drift))?;
        let settle_budget = if timeout_ms > 0 {
            (timeout_ms / 2).clamp(300, 2_500)
        } else {
            1_500
        };
        let _ = self
            .wait_settled(Some(expected_screen.as_str()), settle_budget)
            .await?;

        let started_ms = self.now_ms();
        let baseline: Option<(u64, u64)> = self.with_world(|w| {
            w.ocr_for(&req.key)
                .map(|s| (s.screen_epoch, s.request_id))
        });
        let last_consumed = self.bridge.lock().unwrap().consumed_ocr.get(&req.key).copied();
        let mut requested_epoch: Option<u64> = None;

        loop {
            if !self.is_screen(expected_screen.as_str()) {
                return Err(StepErr::Resync(ResyncCause::Drift));
            }
            let cur_epoch = self.screen_epoch();
            let fresh = self.with_world(|w| {
                w.ocr_for(&req.key).and_then(|snap| {
                    let sig = (snap.screen_epoch, snap.request_id);
                    if snap.screen_epoch == cur_epoch
                        && Some(sig) != baseline
                        && last_consumed != Some(sig)
                    {
                        Some(snap.clone())
                    } else {
                        None
                    }
                })
            });
            if let Some(snap) = fresh {
                self.bridge
                    .lock()
                    .unwrap()
                    .consumed_ocr
                    .insert(req.key.clone(), (snap.screen_epoch, snap.request_id));
                return Ok(Some(snap));
            }
            if timeout_ms > 0 && self.now_ms().saturating_sub(started_ms) >= timeout_ms {
                return Ok(None);
            }
            if requested_epoch != Some(cur_epoch) {
                requested_epoch = Some(cur_epoch);
                self.yield_step(TaskStep::NeedOcr(req.clone())).await?;
            } else {
                self.wait_once(format!("等待异步 OCR({}) 回填", req.key), FrameRateMode::Low)
                    .await?;
            }
        }
    }

    /// 持续点击 `pos` 直到谓词 `pred` 满足（抗吞点击，自动覆盖无障碍手势随机延迟）：
    /// - `ActionGuard` 冷却拦截不消耗 `max_tries`；
    /// - 命中硬禁区立即致命收口；
    /// - 若谓词未满足但屏幕意外漂移离开 `expected_screen`，立即 `Err(StepErr::Resync(Drift))`。
    pub async fn tap_until(
        &self,
        pos: Pos,
        expected_screen: &str,
        mut pred: impl FnMut(&WorldState) -> bool,
        max_tries: u32,
        wait_after_ms: u64,
        label: impl Into<String>,
    ) -> CoroResult<bool> {
        let label = label.into();
        let wait_ms = wait_after_ms.max(MIN_TAP_SETTLE_MS);
        for _ in 0..max_tries {
            if self.with_world(&mut pred) {
                return Ok(true);
            }
            if !self.is_screen(expected_screen) {
                return Err(StepErr::Resync(ResyncCause::Drift));
            }
            self.tap(pos, Expect::ElapsedMs(wait_ms), wait_ms + 1_500, label.clone())
                .await?;
            if self.with_world(&mut pred) {
                return Ok(true);
            }
        }
        Ok(self.with_world(&mut pred))
    }

    /// 页内不改屏点击验证原语（用于公招词条、选干员、代理勾选等）：
    /// - 彻底废除全屏 `!is_settled` 假判据（64×36 差分对小控件失明且帧周期短于手势随机延迟）；
    /// - 强制先等画面落定，点击后等待 `>= 500ms`，再通过真实 `verify` 观测器（局部探针或 OCR 计数）验证。
    pub async fn tap_inplace_verified(
        &self,
        pos: Pos,
        expected_screen: &str,
        min_wait_ms: u64,
        mut verify: impl FnMut(&WorldState) -> bool,
        max_tries: u32,
        label: impl Into<String>,
    ) -> CoroResult<bool> {
        let label = label.into();
        let wait_ms = min_wait_ms.max(MIN_INPLACE_SETTLE_MS);
        for _ in 0..max_tries {
            let _ = self.wait_settled(Some(expected_screen), 1_500).await?;
            if self.with_world(&mut verify) {
                return Ok(true);
            }
            self.tap(pos, Expect::ElapsedMs(wait_ms), wait_ms + 1_500, label.clone())
                .await?;
            if !self.is_screen(expected_screen) {
                return Err(StepErr::Resync(ResyncCause::Drift));
            }
            if self.with_world(&mut verify) {
                return Ok(true);
            }
        }
        Ok(self.with_world(&mut verify))
    }

    /// 边落定边 OCR 边翻页查找目标框（用于寻字选关、基建干员列表等）：
    /// - 严禁依赖同屏不变的 `screen_epoch` 判底；
    /// - 当连续 2 页 OCR 识别文本集合指纹完全一致时判定已滑到底，提前干净退出。
    pub async fn scroll_find(
        &self,
        req: OcrRequest,
        expected_screen: &str,
        swipe: Action,
        max_swipes: usize,
        ocr_timeout_ms: u64,
        matcher: impl Fn(&OcrBox) -> bool,
    ) -> CoroResult<Option<OcrBox>> {
        let mut prev_fingerprint: Option<Vec<String>> = None;
        for attempt in 0..=max_swipes {
            if !self.is_screen(expected_screen) {
                return Err(StepErr::Resync(ResyncCause::Drift));
            }
            let Some(snap) = self.ocr(req.clone(), ocr_timeout_ms).await? else {
                if attempt == max_swipes {
                    break;
                }
                self.act(
                    swipe,
                    Expect::UiSettled { min_wait_ms: 600 },
                    2_500,
                    format!("翻页查找({}/{})", attempt + 1, max_swipes),
                )
                .await?;
                continue;
            };
            let boxes: Vec<OcrBox> = match &snap.result {
                OcrResultKind::Boxes(bs) => bs.clone(),
                OcrResultKind::Line(_) | OcrResultKind::BatchLines(_) => Vec::new(),
            };
            if let Some(found) = boxes.iter().find(|b| matcher(b)) {
                return Ok(Some(found.clone()));
            }
            let fp = ocr_boxes_fingerprint(&boxes);
            if !fp.is_empty() && prev_fingerprint.as_ref() == Some(&fp) {
                // 相邻两页 OCR 文本指纹完全一致：判定已滑到底，提前收敛退出
                return Ok(None);
            }
            prev_fingerprint = Some(fp);
            if attempt == max_swipes {
                break;
            }
            self.act(
                swipe,
                Expect::UiSettled { min_wait_ms: 600 },
                2_500,
                format!("翻页查找({}/{})", attempt + 1, max_swipes),
            )
            .await?;
            if !self.is_screen(expected_screen) {
                return Err(StepErr::Resync(ResyncCause::Drift));
            }
        }
        Ok(None)
    }

    /// 统一收口业务动作触发的 `reward_popup` 多页奖励回执（不交给 L1 盲点）。
    pub async fn dismiss_rewards(
        &self,
        return_screens: &'static [&'static str],
        max_taps: u32,
        label: impl Into<String>,
    ) -> CoroResult<u32> {
        let label = label.into();
        let mut dismissed = 0u32;
        let top_safe = Pos::Rel {
            anchor: "ct",
            dx: 0,
            dy: 120,
        };
        while self.is_screen("reward_popup") && dismissed < max_taps {
            dismissed += 1;
            self.tap(
                top_safe,
                Expect::ScreenIn(return_screens),
                REWARD_DISMISS_WAIT_MS + 1_800,
                label.clone(),
            )
            .await?;
        }
        Ok(dismissed)
    }
}

/// 提取当前页 OCR 文本框集合的规范化指纹（供 `scroll_find` 判定是否滑到底）。
fn ocr_boxes_fingerprint(boxes: &[OcrBox]) -> Vec<String> {
    let mut fp: Vec<String> = boxes
        .iter()
        .map(|b| b.text.trim().to_string())
        .filter(|t| !t.is_empty())
        .collect();
    fp.sort();
    fp
}

struct YieldStep {
    bridge: Arc<Mutex<CoroBridge>>,
    step: Option<TaskStep>,
}

impl Future for YieldStep {
    type Output = CoroResult<StepResume>;

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        let step = self.step.take();
        let mut b = self.bridge.lock().unwrap();
        if let Some(step) = step {
            b.out_step = Some(step);
            return Poll::Pending;
        }
        if let Some(cause) = b.pending_resync.take() {
            return Poll::Ready(Err(StepErr::Resync(cause)));
        }
        let feedback = std::mem::take(&mut b.last_feedback);
        Poll::Ready(Ok(StepResume { feedback }))
    }
}

type CoroFuture = Pin<Box<dyn Future<Output = TaskOutcome> + Send>>;
type CoroFactory = Box<dyn Fn(TaskCtx, u64) -> CoroFuture + Send>;

/// 把 `async fn(TaskCtx, u64) -> TaskOutcome` 包装为标准 `DailyTask: Send` 的零运行时适配器。
pub struct CoroTask {
    id: &'static str,
    label: &'static str,
    glyph: &'static str,
    allowed_modals: &'static [&'static str],
    factory: CoroFactory,
    bridge: Arc<Mutex<CoroBridge>>,
    future: Option<CoroFuture>,
    started: bool,
    finished: Option<TaskOutcome>,
    /// 外部重同步后等待 `TemporalSmoother` 收敛出首个稳定屏的起始时间戳。
    awaiting_stable_since_ms: Option<u64>,
}

impl CoroTask {
    /// 构造一个可重入的协程日常任务（支持 `DailyTask::reset` 完整重建 Future）。
    pub fn new<F, Fut>(
        id: &'static str,
        label: &'static str,
        glyph: &'static str,
        factory: F,
    ) -> Self
    where
        F: Fn(TaskCtx, u64) -> Fut + Send + 'static,
        Fut: Future<Output = TaskOutcome> + Send + 'static,
    {
        let boxed_factory: CoroFactory =
            Box::new(move |ctx, now_ms| Box::pin(factory(ctx, now_ms)));
        Self {
            id,
            label,
            glyph,
            allowed_modals: &[
                "reward_popup",
                "dialog_confirm",
                "sanity_refill_potion",
                "battle_proxy_mistake_dialog",
                "mall_credit_buy_popup",
            ],
            factory: boxed_factory,
            bridge: Arc::new(Mutex::new(CoroBridge::new(label))),
            future: None,
            started: false,
            finished: None,
            awaiting_stable_since_ms: None,
        }
    }

    /// 覆写本任务允许 L1 放行的业务模态屏集合。
    pub fn with_allowed_modals(mut self, modals: &'static [&'static str]) -> Self {
        self.allowed_modals = modals;
        self
    }

    fn spawn_fresh(&mut self, now_ms: u64) {
        self.bridge = Arc::new(Mutex::new(CoroBridge::new(self.label)));
        let ctx = TaskCtx {
            bridge: Arc::clone(&self.bridge),
        };
        self.future = Some((self.factory)(ctx, now_ms));
        self.started = false;
        self.finished = None;
        self.awaiting_stable_since_ms = None;
    }
}

impl DailyTask for CoroTask {
    fn id(&self) -> &'static str {
        self.id
    }

    fn label(&self) -> &'static str {
        self.label
    }

    fn status_glyph(&self) -> &'static str {
        self.glyph
    }

    fn allowed_modals(&self) -> &'static [&'static str] {
        self.allowed_modals
    }

    fn reset(&mut self, now_ms: u64) {
        self.spawn_fresh(now_ms);
    }

    fn on_resync(&mut self, now_ms: u64) {
        if self.started && self.finished.is_none() {
            let mut b = self.bridge.lock().unwrap();
            b.pending_resync = Some(ResyncCause::External);
            b.last_feedback = LastStepFeedback::None;
            b.consumed_ocr.clear();
            self.awaiting_stable_since_ms = Some(now_ms);
        }
    }

    fn on_drift_resync(&mut self, _now_ms: u64) {
        if self.started && self.finished.is_none() {
            let mut b = self.bridge.lock().unwrap();
            // 若已有待处理的 External 重同步，保留更宽松的 External，避免外切叠加漂移误扣预算
            if b.pending_resync != Some(ResyncCause::External) {
                b.pending_resync = Some(ResyncCause::Drift);
            }
            b.last_feedback = LastStepFeedback::None;
        }
    }

    fn on_step_feedback(&mut self, feedback: LastStepFeedback) {
        self.bridge.lock().unwrap().last_feedback = feedback;
    }

    fn tick(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep {
        if let Some(outcome) = &self.finished {
            return TaskStep::Finish(outcome.clone());
        }
        if self.future.is_none() {
            self.spawn_fresh(world.now_ms);
        }

        // 外部重同步后首帧 `stable_screen` 往往为 `None`（smoother 刚重置）：
        // 先等待平滑收敛出首个稳定屏再唤醒协程 checkpoint，避免在 None 首帧空转退栈。
        if let Some(since) = self.awaiting_stable_since_ms {
            if world.stable_screen.is_some()
                || world.now_ms.saturating_sub(since) >= EXTERNAL_RESYNC_CONVERGE_MS
            {
                self.awaiting_stable_since_ms = None;
            } else {
                return TaskStep::Wait {
                    reason: "重同步后等待画面重新稳定识别".into(),
                    rate: FrameRateMode::Low,
                };
            }
        }

        // 装载当前帧只读快照并 RAII 借入账本（锁在 poll 前彻底释放，杜绝重入死锁）
        let world_arc = Arc::new(world.clone());
        {
            let mut b = self.bridge.lock().unwrap();
            b.world = Some(world_arc);
            b.out_step = None;
        }
        let _loan = LedgerLoanGuard::loan(&self.bridge, ledger);

        self.started = true;
        let mut cx = Context::from_waker(noop_waker());
        let poll_result = self
            .future
            .as_mut()
            .expect("coro future must exist")
            .as_mut()
            .poll(&mut cx);

        match poll_result {
            Poll::Ready(outcome) => {
                self.finished = Some(outcome.clone());
                self.future = None;
                TaskStep::Finish(outcome)
            }
            Poll::Pending => {
                let mut b = self.bridge.lock().unwrap();
                let rate = b.frame_rate;
                let phase = b.phase.clone();
                b.out_step.take().unwrap_or(TaskStep::Wait {
                    reason: phase,
                    rate,
                })
            }
        }
    }

    fn progress_summary(&self) -> String {
        self.bridge.lock().unwrap().phase.clone()
    }

    fn frame_rate_hint(&self) -> FrameRateMode {
        self.bridge.lock().unwrap().frame_rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nav::ScreenGraph;
    use crate::engine::pipeline::PipelineEngine;
    use crate::engine::safety::{ActionGuard, SafetyPreGate};
    use crate::engine::world::AttentionLevel;
    use crate::perception::motion::MotionState;
    use crate::perception::ocr::OcrLine;

    fn settled_world(now_ms: u64, screen: Option<&str>, epoch: u64) -> WorldState {
        WorldState {
            now_ms,
            frame_w: 2400,
            frame_h: 1080,
            stable_screen: screen.map(str::to_string),
            screen_epoch: epoch,
            motion: MotionState {
                changed_ratio: 0.0,
                still_for_ms: 400,
                is_settled: true,
            },
            ..Default::default()
        }
    }

    #[test]
    fn ocr_dedup_prevents_stale_same_epoch_reads_during_scroll_find() {
        let mut task = CoroTask::new("scroll_test", "翻页查找", "战", |ctx, _| async move {
            let found = ctx
                .scroll_find(
                    OcrRequest::det_rec("stages", 960),
                    "stage_map",
                    Action::Swipe {
                        x0: 0.7,
                        y0: 0.5,
                        x1: 0.3,
                        y1: 0.5,
                        ms: 350,
                    },
                    3,
                    5_000,
                    |b| b.text == "EX-3",
                )
                .await;
            match found {
                Ok(Some(b)) => TaskOutcome::Done {
                    summary: format!("found:{}", b.text),
                },
                Ok(None) => TaskOutcome::Done {
                    summary: "not_found".into(),
                },
                Err(e) => TaskOutcome::Failed {
                    stop: StopReason::StepStuck,
                    detail: format!("{e:?}"),
                },
            }
        });

        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 第 1 页：请求 OCR，回填 EX-1（epoch=5, request_id=1）
        let mut w = settled_world(1_000, Some("stage_map"), 5);
        assert!(matches!(task.tick(&w, &mut ledger), TaskStep::NeedOcr(_)));

        w.now_ms = 1_300;
        w.insert_ocr(OcrSnapshot {
            request_id: 1,
            screen_epoch: 5,
            key: "stages".into(),
            result: OcrResultKind::Boxes(vec![OcrBox {
                text: "EX-1".into(),
                score: 0.99,
                x0: 0.2,
                y0: 0.4,
                x1: 0.3,
                y1: 0.5,
                cx: 0.25,
                cy: 0.45,
            }]),
            collected_at_ms: 1_300,
            captured_at_ms: 0,
        });
        // 未命中 EX-3 → 发出翻页 Swipe（同屏 epoch 仍为 5！）
        assert!(matches!(
            task.tick(&w, &mut ledger),
            TaskStep::Act {
                action: Action::Swipe { .. },
                ..
            }
        ));

        // 翻页后仍是 stage_map 且 epoch 仍是 5，world.ocr["stages"] 依然驻留 request_id=1 的旧快照：
        // ctx.ocr 必须忽略旧的 request_id=1，重新发出 NeedOcr！
        w.now_ms = 2_200;
        let next_step = task.tick(&w, &mut ledger);
        assert!(
            matches!(next_step, TaskStep::NeedOcr(_)),
            "同屏翻页后必须重发 NeedOcr，绝不可复读上一页旧快照，实际={next_step:?}"
        );

        // 新一页回填 request_id=2（含 EX-3，同 epoch=5）→ 命中并 Done
        w.now_ms = 2_500;
        w.insert_ocr(OcrSnapshot {
            request_id: 2,
            screen_epoch: 5,
            key: "stages".into(),
            result: OcrResultKind::Boxes(vec![OcrBox {
                text: "EX-3".into(),
                score: 0.99,
                x0: 0.5,
                y0: 0.4,
                x1: 0.6,
                y1: 0.5,
                cx: 0.55,
                cy: 0.45,
            }]),
            collected_at_ms: 2_500,
            captured_at_ms: 0,
        });
        assert_eq!(
            task.tick(&w, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done {
                summary: "found:EX-3".into(),
            })
        );
    }

    #[test]
    fn scroll_find_converges_early_on_identical_adjacent_page_fingerprints() {
        let mut task = CoroTask::new("scroll_end", "滑到底检测", "战", |ctx, _| async move {
            let found = ctx
                .scroll_find(
                    OcrRequest::det_rec("stages", 960),
                    "stage_map",
                    Action::Swipe {
                        x0: 0.7,
                        y0: 0.5,
                        x1: 0.3,
                        y1: 0.5,
                        ms: 350,
                    },
                    10,
                    5_000,
                    |b| b.text == "MISSING",
                )
                .await
                .unwrap();
            TaskOutcome::Done {
                summary: if found.is_some() {
                    "found".into()
                } else {
                    "end_reached".into()
                },
            }
        });
        let mut ledger = AccountLedger::default();
        task.reset(0);

        let mut w = settled_world(1_000, Some("stage_map"), 1);
        assert!(matches!(task.tick(&w, &mut ledger), TaskStep::NeedOcr(_)));
        w.now_ms = 1_200;
        w.insert_ocr(OcrSnapshot {
            request_id: 1,
            screen_epoch: 1,
            key: "stages".into(),
            result: OcrResultKind::Boxes(vec![OcrBox {
                text: "EX-8".into(),
                score: 0.99,
                x0: 0.2,
                y0: 0.4,
                x1: 0.3,
                y1: 0.5,
                cx: 0.25,
                cy: 0.45,
            }]),
            collected_at_ms: 1_200,
            captured_at_ms: 0,
        });
        // 第 1 次翻页
        assert!(matches!(
            task.tick(&w, &mut ledger),
            TaskStep::Act {
                action: Action::Swipe { .. },
                ..
            }
        ));
        w.now_ms = 2_000;
        assert!(matches!(task.tick(&w, &mut ledger), TaskStep::NeedOcr(_)));
        // 第 2 页仍是相同文本 "EX-8"（request_id=2）→ 无需再滑 9 次，立即收敛退出
        w.now_ms = 2_200;
        w.insert_ocr(OcrSnapshot {
            request_id: 2,
            screen_epoch: 1,
            key: "stages".into(),
            result: OcrResultKind::Boxes(vec![OcrBox {
                text: "EX-8".into(),
                score: 0.99,
                x0: 0.2,
                y0: 0.4,
                x1: 0.3,
                y1: 0.5,
                cx: 0.25,
                cy: 0.45,
            }]),
            collected_at_ms: 2_200,
            captured_at_ms: 0,
        });
        assert_eq!(
            task.tick(&w, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done {
                summary: "end_reached".into(),
            })
        );
    }

    #[test]
    fn external_resync_waits_for_stable_screen_and_does_not_burn_drift_budget() {
        let mut task = CoroTask::new("resync_test", "重同步测试", "基", |ctx, _| async move {
            let mut external_hits = 0u32;
            let mut drift_budget = 1u32;
            loop {
                let res: CoroResult<()> = async {
                    ctx.wait_once("waiting", FrameRateMode::Low).await?;
                    // 外部恢复后首帧必须已经收敛出稳定屏，绝不是 None
                    assert!(ctx.screen().is_some());
                    Ok(())
                }
                .await;
                match res {
                    Ok(()) => {
                        return TaskOutcome::Done {
                            summary: format!("ext={external_hits},budget={drift_budget}"),
                        };
                    }
                    Err(StepErr::Resync(ResyncCause::External)) => {
                        external_hits += 1;
                    }
                    Err(StepErr::Resync(ResyncCause::Drift)) => {
                        drift_budget = drift_budget.saturating_sub(1);
                    }
                    Err(StepErr::Fatal { stop, detail }) => {
                        return TaskOutcome::Failed { stop, detail };
                    }
                }
            }
        });

        let mut ledger = AccountLedger::default();
        task.reset(0);

        // 首帧挂起在 wait_once
        let _ = task.tick(&settled_world(1_000, Some("base"), 1), &mut ledger);

        // 触发 2 次外部切后台重同步：都不应扣减 drift_budget，且 None 首帧应先等待收敛
        for i in 0..2u64 {
            task.on_resync(2_000 + i * 1_000);
            let w_none = settled_world(2_100 + i * 1_000, None, 2 + i);
            let step_none = task.tick(&w_none, &mut ledger);
            assert!(matches!(step_none, TaskStep::Wait { .. }));

            let w_ok = settled_world(2_400 + i * 1_000, Some("base"), 2 + i);
            let step_ok = task.tick(&w_ok, &mut ledger);
            assert!(matches!(step_ok, TaskStep::Wait { .. }));
        }

        // 正常推进完成：ext=2 且 drift_budget 保持满额 1
        let done = task.tick(&settled_world(5_000, Some("base"), 4), &mut ledger);
        assert_eq!(
            done,
            TaskStep::Finish(TaskOutcome::Done {
                summary: "ext=2,budget=1".into(),
            })
        );
    }

    #[test]
    fn action_guard_cooldown_does_not_burn_retry_and_forbidden_fails_immediately() {
        // 1) 冷却拦截：连续两次 Back，第 2 次在 1.8s 冷却内不应消耗业务重试计数
        let back_task = CoroTask::new("back_cd", "返回冷却", "导", |ctx, _| async move {
            ctx.act(Action::Back, Expect::ElapsedMs(0), 1_000, "第1次返回")
                .await
                .unwrap();
            ctx.act(Action::Back, Expect::ElapsedMs(0), 1_000, "第2次返回")
                .await
                .unwrap();
            TaskOutcome::Done {
                summary: "both_backs_sent".into(),
            }
        });
        let mut engine = PipelineEngine::new(
            vec![Box::new(back_task)],
            ScreenGraph::arknights_default(),
            SafetyPreGate::new(),
            ActionGuard::new(),
            AccountLedger::default(),
        );
        // t=1000: 第 1 次 Back 放行
        let t1 = engine.tick(&settled_world(1_000, Some("terminal"), 1));
        assert_eq!(t1.action, Action::Back);
        // t=1500: 第 2 次 Back 仍在 1.8s 冷却内 → 护栏返回 Wait，任务原地重试不失败
        let t2 = engine.tick(&settled_world(1_500, Some("terminal"), 1));
        assert!(matches!(t2.action, Action::Wait { .. }));
        assert_eq!(t2.stop, None);
        // t=2900: 满 1.8s 冷却，第 2 次 Back 放行
        let t3 = engine.tick(&settled_world(2_900, Some("terminal"), 1));
        assert_eq!(t3.action, Action::Back);
        // t=3100: 正常收工
        let t4 = engine.tick(&settled_world(3_100, Some("terminal"), 1));
        assert!(t4.done);

        // 2) 硬禁区拦截：点主页左上设置齿轮 → 立即 Fatal(RouterError)，绝不静默重试
        let bad_task = CoroTask::new("bad_tap", "误点禁区", "导", |ctx, _| async move {
            match ctx
                .act(
                    Action::Tap { x: 0.04, y: 0.05 },
                    Expect::ElapsedMs(0),
                    1_000,
                    "误点齿轮",
                )
                .await
            {
                Ok(_) => TaskOutcome::Done {
                    summary: "unexpected".into(),
                },
                Err(StepErr::Fatal { stop, detail }) => TaskOutcome::Failed { stop, detail },
                Err(StepErr::Resync(_)) => TaskOutcome::Skipped {
                    reason: "resync".into(),
                },
            }
        });
        let mut engine2 = PipelineEngine::new(
            vec![Box::new(bad_task)],
            ScreenGraph::arknights_default(),
            SafetyPreGate::new(),
            ActionGuard::new(),
            AccountLedger::default(),
        );
        let b1 = engine2.tick(&settled_world(1_000, Some("home"), 1));
        assert_eq!(b1.action, Action::DoNothing);
        let b2 = engine2.tick(&settled_world(1_300, Some("home"), 1));
        assert_eq!(b2.stop, Some(StopReason::RouterError));
    }

    #[test]
    fn ledger_loan_and_reset_factory_work_cleanly() {
        let mut task = CoroTask::new("ledger_coro", "账本测试", "招", |ctx, _| async move {
            ctx.with_ledger_mut(|l| {
                l.sanity = Some((120, 135));
            });
            ctx.push_attention(AttentionItem {
                task_id: "ledger_coro".into(),
                level: AttentionLevel::Highlight,
                title: "测试关注".into(),
                detail: "高级资深干员".into(),
                created_at_ms: ctx.now_ms(),
            });
            let _ = ctx.ocr(OcrRequest::rec_roi("dummy", [0.0, 0.0, 0.1, 0.1]), 200).await;
            let sanity = ctx.with_ledger(|l| l.sanity);
            TaskOutcome::Done {
                summary: format!("sanity={sanity:?}"),
            }
        });

        let mut ledger = AccountLedger::default();
        let mut w = settled_world(1_000, Some("recruit"), 1);
        assert!(matches!(task.tick(&w, &mut ledger), TaskStep::NeedOcr(_)));
        assert_eq!(ledger.sanity, Some((120, 135)));
        assert_eq!(ledger.attentions.len(), 1);

        w.now_ms = 1_100;
        w.insert_ocr(OcrSnapshot {
            request_id: 1,
            screen_epoch: 1,
            key: "dummy".into(),
            result: OcrResultKind::Line(OcrLine {
                text: "ok".into(),
                score: 0.99,
                infer_ms: 5.0,
            }),
            collected_at_ms: 1_100,
            captured_at_ms: 0,
        });
        assert!(matches!(
            task.tick(&w, &mut ledger),
            TaskStep::Finish(TaskOutcome::Done { .. })
        ));

        // reset 必须通过可重入工厂完整重建 Future，支持二次运行
        task.reset(2_000);
        let w2 = settled_world(2_100, Some("recruit"), 2);
        assert!(matches!(task.tick(&w2, &mut ledger), TaskStep::NeedOcr(_)));
    }

    #[test]
    fn future_stack_frame_stays_compact() {
        let ctx = TaskCtx {
            bridge: Arc::new(Mutex::new(CoroBridge::new("size_check"))),
        };
        let fut = async move {
            let _ = ctx.goto(&["mail"], 10_000).await;
            let _ = ctx.dismiss_rewards(&["mail"], 3, "dismiss").await;
            TaskOutcome::Done {
                summary: "ok".into(),
            }
        };
        let sz = std::mem::size_of_val(&fut);
        assert!(
            sz < 4096,
            "协程 Future 栈帧过大 ({sz} bytes)，应控制在 4 KiB 以内"
        );
    }
}
