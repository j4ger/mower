//! M3 刷理智子 FSM（plan §7.2/§7.4）。
//!
//! 模型：「已验证导航序列」作为脚本步（docs/battleflow-1-7.md 实测坐标），
//! FSM 的职责不是盲目重放，而是逐步守卫——
//! 每步发出动作后用 T1 屏幕身份核验预期屏幕；脱轨时先重发、再返回键、
//! 最后 FAIL_SAFE（宁停不乱点）。战斗期用 T0 静止 + 超时看门狗等结算。
//! 理智算术跟踪：入场取初值（OCR 校准），此后每次结算本地扣减（plan §7.2）。

use crate::Action;
use std::sync::Mutex;

/// 单个导航步：动作 + 预期屏幕 + 稳定等待。
#[derive(Clone, Copy, Debug)]
pub struct NavStep {
    pub action: Action,
    /// 动作生效后应出现的屏幕标识（T1 判定）
    pub expect: &'static str,
    pub settle_ms: u64,
}

/// 1-7 刷理智导航序列（真机实测，docs/battleflow-1-7.md）。
/// 代理指挥勾选步不在列：它是记忆开关，由真机准备阶段人工确认一次，
/// FSM 在关卡页以配置开关跳过该步（勾选状态 OCR 校验属 M4 增强）。
pub static NAV_1_7: &[NavStep] = &[
    NavStep { action: Action::Tap { x: 2019, y: 243 }, expect: "terminal", settle_ms: 3000 },
    NavStep { action: Action::Tap { x: 657, y: 1134 }, expect: "maintheme", settle_ms: 3000 },
    NavStep { action: Action::Tap { x: 430, y: 340 }, expect: "maintheme", settle_ms: 2500 },
    NavStep { action: Action::Swipe { x0: 500, y0: 620, x1: 2500, y1: 620, ms: 500 }, expect: "maintheme", settle_ms: 800 },
    NavStep { action: Action::Swipe { x0: 500, y0: 620, x1: 2500, y1: 620, ms: 500 }, expect: "maintheme", settle_ms: 800 },
    NavStep { action: Action::Swipe { x0: 500, y0: 620, x1: 2500, y1: 620, ms: 500 }, expect: "maintheme", settle_ms: 800 },
    NavStep { action: Action::Tap { x: 910, y: 723 }, expect: "ep_intro", settle_ms: 3500 },
    NavStep { action: Action::Tap { x: 2377, y: 1017 }, expect: "ep00_map", settle_ms: 3500 },
    NavStep { action: Action::Tap { x: 2483, y: 1068 }, expect: "ep01_map", settle_ms: 3500 },
    NavStep { action: Action::Swipe { x0: 2400, y0: 600, x1: 600, y1: 600, ms: 600 }, expect: "ep01_map", settle_ms: 800 },
    NavStep { action: Action::Swipe { x0: 2400, y0: 600, x1: 600, y1: 600, ms: 600 }, expect: "ep01_map", settle_ms: 800 },
    NavStep { action: Action::Swipe { x0: 600, y0: 600, x1: 1700, y1: 600, ms: 600 }, expect: "ep01_map", settle_ms: 1500 },
    NavStep { action: Action::Tap { x: 1215, y: 350 }, expect: "stage_detail", settle_ms: 3000 },
    NavStep { action: Action::Tap { x: 2463, y: 1088 }, expect: "squad", settle_ms: 4000 },
    NavStep { action: Action::Tap { x: 2086, y: 882 }, expect: "battle", settle_ms: 8000 },
];

#[derive(uniffi::Record, Clone, Debug)]
pub struct FarmConfig {
    /// 单次行动理智消耗（1-7 = 6）
    pub sanity_cost: u32,
    /// 最大轮数（M3 验收：10 轮无人值守）
    pub max_rounds: u32,
    /// 战斗超时（代理 1-7 实测 ~2min，留裕量）
    pub battle_timeout_ms: u64,
    /// 理智不足弹窗是否允许碎石/喝药（宁停不乱点：默认 false）
    pub allow_refill: bool,
    /// 初始理智（入场 OCR 校准值；None = 无预算限制，仅按轮数）
    pub initial_sanity: Option<u32>,
    /// 每步重发上限，超过改用返回键
    pub step_retry_limit: u32,
}

impl Default for FarmConfig {
    fn default() -> Self {
        FarmConfig {
            sanity_cost: 6,
            max_rounds: 10,
            battle_timeout_ms: 240_000,
            allow_refill: false,
            initial_sanity: None,
            step_retry_limit: 2,
        }
    }
}

/// 帧率模式（plan §3.5）：本 FSM 用两档——导航/交互 LOW，战斗等待/收工 IDLE。
#[derive(uniffi::Enum, Clone, Copy, Debug, PartialEq)]
pub enum FrameRateMode {
    Low,
    Idle,
}

impl FrameRateMode {
    /// 建议节流间隔（毫秒）。Kotlin 按此节流并可据此下发 setFrameRate hint。
    pub fn interval_ms(self) -> u64 {
        match self {
            FrameRateMode::Low => 250,
            FrameRateMode::Idle => 1000,
        }
    }
}

/// T1/T0 观测输入。
#[derive(Clone, Copy, Debug)]
pub struct Obs<'a> {
    /// T1 屏幕身份（None = 未知屏/UNKNOWN）
    pub screen: Option<&'a str>,
    /// 本帧是否相对上一帧有显著变化（T0）
    pub changed: bool,
    pub now_ms: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub action: Action,
    /// 状态说明（诊断/日志用）
    pub note: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    Nav,
    Battle,
    Settle,
    Done,
    FailSafe,
}

/// 刷理智 FSM。`on_obs` 每帧调用一次（LOW 节流下 ~4fps）。
pub struct FarmFSM {
    pub config: FarmConfig,
    phase: Phase,
    step: usize,
    round: u32,
    sanity: Option<i64>,
    step_since_ms: u64,
    battle_since_ms: u64,
    unknown_since_ms: Option<u64>,
    retries: u32,
    nav_issue_needed: bool,
    last_issued_ms: u64,
}

impl FarmFSM {
    pub fn new(config: FarmConfig, now_ms: u64) -> Self {
        let sanity = config.initial_sanity.map(|s| s as i64);
        FarmFSM {
            config,
            phase: Phase::Nav,
            step: 0,
            round: 0,
            sanity,
            step_since_ms: now_ms,
            battle_since_ms: 0,
            unknown_since_ms: None,
            retries: 0,
            nav_issue_needed: true,
            last_issued_ms: now_ms,
        }
    }

    pub fn phase_name(&self) -> &'static str {
        match self.phase {
            Phase::Nav => "nav",
            Phase::Battle => "battle",
            Phase::Settle => "settle",
            Phase::Done => "done",
            Phase::FailSafe => "failsafe",
        }
    }

    pub fn rounds_done(&self) -> u32 {
        self.round
    }

    /// 当前阶段的帧率档位（plan §3.5/§7.4：转移即下发帧率模式）。
    pub fn frame_rate_mode(&self) -> FrameRateMode {
        match self.phase {
            Phase::Nav | Phase::Settle => FrameRateMode::Low,
            Phase::Battle | Phase::Done | Phase::FailSafe => FrameRateMode::Idle,
        }
    }

    pub fn sanity_estimate(&self) -> Option<i64> {
        self.sanity
    }

    fn budget_ok(&self) -> bool {
        match self.sanity {
            Some(s) => s >= self.config.sanity_cost as i64,
            None => true,
        }
    }

    /// 每帧推进。FSM 只在有新观测时被调用；动作发出后进入等待核验窗口。
    pub fn on_obs(&mut self, obs: Obs, now_ms: u64) -> Decision {
        match self.phase {
            Phase::Done => Decision {
                action: Action::DoNothing,
                note: format!("done: {} rounds", self.round),
            },
            Phase::FailSafe => Decision {
                action: Action::PauseCapture,
                note: "failsafe: 需要人工介入（plan §7.4）".into(),
            },
            Phase::Battle => self.on_battle(obs, now_ms),
            Phase::Settle => self.on_settle(obs, now_ms),
            Phase::Nav => self.on_nav(obs, now_ms),
        }
    }

    fn on_nav(&mut self, obs: Obs, now_ms: u64) -> Decision {
        // 预算校验：进战斗前（squad 步）理智不足则收工
        let at_squad_step = self.step == NAV_1_7.len() - 1;
        if at_squad_step && !self.budget_ok() {
            self.phase = Phase::Done;
            return Decision {
                action: Action::DoNothing,
                note: format!("理智不足（剩 {:?} < {}），收工", self.sanity, self.config.sanity_cost),
            };
        }

        let step = NAV_1_7[self.step];

        // 屏幕核验
        match obs.screen {
            Some(s) if s == step.expect => {
                // 预期达成 → 下一步
                self.step += 1;
                self.retries = 0;
                self.unknown_since_ms = None;
                if self.step >= NAV_1_7.len() {
                    // 导航完成 → 进入战斗相位
                    self.phase = Phase::Battle;
                    self.battle_since_ms = now_ms;
                    self.spend_sanity();
                    return Decision { action: Action::Wait { ms: 2000 }, note: "战斗开始".into() };
                }
                self.step_since_ms = now_ms;
                self.nav_issue_needed = true;
                return Decision {
                    action: Action::DoNothing,
                    note: format!("step {} 核验通过", self.step - 1),
                };
            }
            Some(s) => {
                // 已知但非预期的屏幕（前面的 expect 守卫不满足）：脱轨，返回键拉回
                self.unknown_since_ms = None;
                if now_ms.saturating_sub(self.last_issued_ms) < step.settle_ms {
                    return Decision { action: Action::Wait { ms: 300 }, note: "等待页面稳定".into() };
                }
                return Decision {
                    action: Action::Back,
                    note: format!("预期 {} 实得 {}，返回键回退", step.expect, s),
                };
            }
            None => {
                // 未知屏：可能是转场动画，也可能是弹窗。持续未知才动作。
                let since = *self.unknown_since_ms.get_or_insert(now_ms);
                if now_ms - since < 8_000 {
                    return Decision { action: Action::Wait { ms: 500 }, note: "未知屏观察中".into() };
                }
                // 弹窗策略（plan §7.4）：理智回复弹窗默认不允许 → 关闭；
                // v0 无 T2 分类器，统一走「返回键」通用关闭，持续未知升级 FAIL_SAFE。
                if now_ms - since > 45_000 {
                    self.phase = Phase::FailSafe;
                    return Decision { action: Action::PauseCapture, note: "未知屏超 45s → FAIL_SAFE".into() };
                }
                return Decision { action: Action::Back, note: "未知屏 → 返回键关闭".into() };
            }
        }
    }

    /// 发出当前导航步的动作（由驱动层在 Wait 间隔后调用，见 `should_issue`）。
    pub fn issue_current(&mut self, now_ms: u64) -> Decision {
        if self.phase != Phase::Nav {
            return Decision { action: Action::DoNothing, note: self.phase_name().into() };
        }
        let step = NAV_1_7[self.step];
        self.retries += 1;
        self.last_issued_ms = now_ms;
        self.step_since_ms = now_ms;
        self.nav_issue_needed = false;
        let note = if self.retries > self.config.step_retry_limit {
            // 重发超限 → 返回键拉回（脱轨恢复）
            format!("step {} 重发 {} 次未达预期，返回键", self.step, self.retries)
        } else {
            format!("step {} 发出", self.step)
        };
        let action = if self.retries > self.config.step_retry_limit {
            Action::Back
        } else {
            step.action
        };
        Decision { action, note }
    }

    /// 导航相位下，驱动层按此判断是否该（重）发当前步动作。
    pub fn should_issue(&self, now_ms: u64) -> bool {
        if self.phase != Phase::Nav {
            return false;
        }
        let step = NAV_1_7[self.step];
        let due = now_ms.saturating_sub(self.step_since_ms) >= step.settle_ms;
        let stale = now_ms.saturating_sub(self.last_issued_ms) >= step.settle_ms.max(2_500);
        self.nav_issue_needed || (due && stale && self.retries <= self.config.step_retry_limit + 1)
    }

    fn on_battle(&mut self, obs: Obs, now_ms: u64) -> Decision {
        // 理智回复弹窗策略：允许且识别到 refill 屏 → 点确认由 T2 负责（M4）；
        // 不允许则按未知屏返回键处理（宁停不乱点）。
        match obs.screen {
            Some("settlement") => {
                self.phase = Phase::Settle;
                return Decision { action: Action::Tap { x: 1300, y: 610 }, note: "战斗胜利 → 关闭结算".into() };
            }
            Some("battle") | None => {}
            Some(other) => {
                // 战斗中出现的其他已知屏：弹窗或意外跳转
                if !self.config.allow_refill {
                    self.unknown_since_ms.get_or_insert(now_ms);
                    if now_ms - self.unknown_since_ms.unwrap() > 20_000 {
                        self.phase = Phase::FailSafe;
                        return Decision {
                            action: Action::PauseCapture,
                            note: format!("战斗中异常屏 {} 超 20s → FAIL_SAFE", other),
                        };
                    }
                    return Decision { action: Action::Back, note: "战斗中弹窗 → 返回键".into() };
                }
            }
        }
        if now_ms.saturating_sub(self.battle_since_ms) > self.config.battle_timeout_ms {
            self.phase = Phase::FailSafe;
            return Decision {
                action: Action::PauseCapture,
                note: "战斗超时 → FAIL_SAFE（宁停不乱点）".into(),
            };
        }
        // 战斗中 T0 静止是正常现象（部署间隔），不做打断
        Decision { action: Action::Wait { ms: 1000 }, note: "战斗进行中".into() }
    }

    fn on_settle(&mut self, obs: Obs, now_ms: u64) -> Decision {
        match obs.screen {
            Some("settlement") => {
                // 结算页仍在：继续点击关闭（掉落摘要可能多页）
                return Decision { action: Action::Tap { x: 1300, y: 610 }, note: "关闭结算/掉落摘要".into() };
            }
            Some(s) if s == "ep01_map" || s == "home" => {
                // 回到地图/主页：一轮完成
                self.round += 1;
                if self.round >= self.config.max_rounds {
                    self.phase = Phase::Done;
                    return Decision {
                        action: Action::DoNothing,
                        note: format!("完成 {} 轮（验收 {}）", self.round, self.config.max_rounds),
                    };
                }
                // v0 循环点：回主页从头导航（已验证序列）；地图循环点优化留 M4
                self.phase = Phase::Nav;
                self.step = 0;
                self.retries = 0;
                self.nav_issue_needed = true;
                self.step_since_ms = now_ms;
                return Decision {
                    action: Action::DoNothing,
                    note: format!("第 {} 轮完成，重新导航", self.round),
                };
            }
            Some(_) | None => {
                // 掉落摘要多页：继续点击；长时间不离开交由超时保护
                if now_ms.saturating_sub(self.battle_since_ms) > self.config.battle_timeout_ms + 30_000 {
                    self.phase = Phase::FailSafe;
                    return Decision { action: Action::PauseCapture, note: "结算退出超时 → FAIL_SAFE".into() };
                }
                Decision { action: Action::Tap { x: 1300, y: 610 }, note: "继续点击离开结算".into() }
            }
        }
    }

    fn spend_sanity(&mut self) {
        if let Some(s) = self.sanity.as_mut() {
            *s -= self.config.sanity_cost as i64;
        }
    }

    /// OCR 校准入口：外部识别到理智数值时调用（plan §7.2 本地算术跟踪 + 校准）。
    pub fn calibrate_sanity(&mut self, value: u32) {
        self.sanity = Some(value as i64);
    }
}

// ---------- UniFFI 门面（plan §2 层职责：决策逻辑在 Rust，Kotlin 只做 OS 调用） ----------

/// 导出给 Kotlin 的决策结果（Action 本身已导出，这里附带诊断字段）。
#[derive(uniffi::Record, Clone, Debug)]
pub struct FarmTick {
    pub action: Action,
    pub note: String,
    pub phase: String,
    pub rounds_done: u32,
    /// 理智估算值；未校准时为 -1
    pub sanity: i64,
    /// 本阶段建议帧率档位（plan §3.5）
    pub frame_rate: FrameRateMode,
}

/// FarmFSM 的 FFI 门面：内部 Mutex 承载可变状态（UniFFI 导出对象不可 &mut self）。
#[derive(uniffi::Object)]
pub struct FarmEngine {
    inner: Mutex<FarmFSM>,
}

#[uniffi::export]
impl FarmEngine {
    #[uniffi::constructor]
    pub fn new(config: FarmConfig, now_ms: u64) -> Self {
        FarmEngine { inner: Mutex::new(FarmFSM::new(config, now_ms)) }
    }

    /// 每帧喂观测。`screen` 为 None 表示 T1 未识别（未知屏）。
    pub fn on_obs(&self, screen: Option<String>, changed: bool, now_ms: u64) -> FarmTick {
        let mut fsm = self.inner.lock().unwrap();
        let d = fsm.on_obs(
            Obs { screen: screen.as_deref(), changed, now_ms },
            now_ms,
        );
        tick_of(&fsm, d)
    }

    /// 导航相位下是否需要（重）发当前步动作。
    pub fn should_issue(&self, now_ms: u64) -> bool {
        self.inner.lock().unwrap().should_issue(now_ms)
    }

    /// 发出当前导航步动作。
    pub fn issue_current(&self, now_ms: u64) -> FarmTick {
        let mut fsm = self.inner.lock().unwrap();
        let d = fsm.issue_current(now_ms);
        tick_of(&fsm, d)
    }

    pub fn phase(&self) -> String {
        self.inner.lock().unwrap().phase_name().to_string()
    }

    pub fn rounds_done(&self) -> u32 {
        self.inner.lock().unwrap().rounds_done()
    }

    pub fn sanity_estimate(&self) -> i64 {
        self.inner.lock().unwrap().sanity_estimate().unwrap_or(-1)
    }

    /// 当前建议帧率档位（plan §3.5）。
    pub fn frame_rate(&self) -> FrameRateMode {
        self.inner.lock().unwrap().frame_rate_mode()
    }

    /// OCR 校准入口（入场读一次理智即可）。
    pub fn calibrate_sanity(&self, value: u32) {
        self.inner.lock().unwrap().calibrate_sanity(value);
    }
}

fn tick_of(fsm: &FarmFSM, d: Decision) -> FarmTick {
    FarmTick {
        action: d.action,
        note: d.note,
        phase: fsm.phase_name().to_string(),
        rounds_done: fsm.rounds_done(),
        sanity: fsm.sanity_estimate().unwrap_or(-1),
        frame_rate: fsm.frame_rate_mode(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fsm() -> FarmFSM {
        FarmFSM::new(
            FarmConfig { sanity_cost: 6, max_rounds: 3, initial_sanity: Some(20), ..Default::default() },
            0,
        )
    }

    /// 按脚本喂观测直到 FSM 给出非 Wait/DoNothing 的关键决策。
    fn run_nav(f: &mut FarmFSM, now: &mut u64, skip_squad: bool) {
        // NAV 步（除最后 squad 步）逐个：发动作 → 喂预期屏幕
        let steps = NAV_1_7.len() - if skip_squad { 1 } else { 0 };
        for i in 0..steps {
            let expect = NAV_1_7[i].expect;
            *now += 5_000;
            f.on_obs(Obs { screen: None, changed: true, now_ms: *now }, *now);
            *now += 1_000;
            let d = f.issue_current(*now);
            if i == steps - 1 && !skip_squad {
                // squad 步（OPERATION START）发出后战斗屏尚未出现，由测试续喂
                let _ = d;
                return;
            }
            *now += NAV_1_7[i].settle_ms;
            f.on_obs(Obs { screen: Some(expect), changed: true, now_ms: *now }, *now);
        }
    }

    #[test]
    fn happy_path_reaches_battle_and_settlement() {
        let mut f = fsm();
        let mut now = 0u64;
        run_nav(&mut f, &mut now, false);
        // OPERATION START 已发出，战斗屏出现 → 进入战斗相位
        now += 5_000;
        let d = f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        assert_eq!(f.phase, Phase::Battle);
        // 转换帧返回战斗开始等待；后续帧为常规 1s 战斗等待
        assert_eq!(d.action, Action::Wait { ms: 2000 });
        assert_eq!(f.sanity_estimate(), Some(20 - 6));
        now += 120_000;
        let d = f.on_obs(Obs { screen: Some("settlement"), changed: true, now_ms: now }, now);
        assert_eq!(d.action, Action::Tap { x: 1300, y: 610 });
        assert_eq!(f.sanity_estimate(), Some(20 - 6));
    }

    #[test]
    fn settlement_to_map_completes_round() {
        let mut f = fsm();
        let mut now = 0u64;
        run_nav(&mut f, &mut now, false);
        now += 5_000;
        f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        now += 120_000;
        f.on_obs(Obs { screen: Some("settlement"), changed: true, now_ms: now }, now);
        now += 4_000;
        let d = f.on_obs(Obs { screen: Some("ep01_map"), changed: true, now_ms: now }, now);
        assert_eq!(f.rounds_done(), 1);
        assert_eq!(f.phase, Phase::Nav);
        assert!(d.note.contains("重新导航"));
        // 回合后回到第一个导航步
        assert_eq!(f.step, 0);
    }

    #[test]
    fn sanity_budget_stops_farming() {
        let mut f = fsm(); // 20 理智 / 6 每轮 → 3 轮后不足
        let mut now = 0u64;
        for _ in 0..3 {
            run_nav(&mut f, &mut now, false);
            now += 5_000;
            f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
            now += 120_000;
            f.on_obs(Obs { screen: Some("settlement"), changed: true, now_ms: now }, now);
            now += 4_000;
            f.on_obs(Obs { screen: Some("ep01_map"), changed: true, now_ms: now }, now);
        }
        assert_eq!(f.rounds_done(), 3);
        // 第 4 次导航走到 squad 步时应触发预算终止
        run_nav(&mut f, &mut now, true);
        // 直接推进到 squad 步核验
        now += 5_000;
        f.on_obs(Obs { screen: Some("squad"), changed: true, now_ms: now }, now);
        assert_eq!(f.phase, Phase::Done);
        assert_eq!(f.sanity_estimate(), Some(2));
    }

    #[test]
    fn unknown_screen_escalates_to_back_then_failsafe() {
        let mut f = fsm();
        let mut now = 0u64;
        // 第一步发出后进入持续未知屏
        now += 5_000;
        f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now);
        now += 1_000;
        f.issue_current(now);
        now += 3_000;
        f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now); // 未知 3s → 观察
        now += 9_000;
        let d = f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now); // 12s → Back
        assert_eq!(d.action, Action::Back);
        now += 40_000;
        let d = f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now); // >45s → FAIL_SAFE
        assert_eq!(d.action, Action::PauseCapture);
        assert_eq!(f.phase, Phase::FailSafe);
    }

    #[test]
    fn unexpected_known_screen_issues_back() {
        let mut f = fsm();
        let mut now = 0u64;
        now += 5_000;
        f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now);
        now += 1_000;
        f.issue_current(now);
        now += 3_000;
        // 预期 terminal，实得 home → 返回键
        let d = f.on_obs(Obs { screen: Some("home"), changed: true, now_ms: now }, now);
        assert_eq!(d.action, Action::Back);
    }

    #[test]
    fn battle_timeout_triggers_failsafe() {
        let mut f = FarmFSM::new(
            FarmConfig { battle_timeout_ms: 10_000, ..Default::default() },
            0,
        );
        let mut now = 0u64;
        run_nav(&mut f, &mut now, false);
        now += 5_000;
        f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        now += 11_000;
        let d = f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        assert_eq!(d.action, Action::PauseCapture);
        assert_eq!(f.phase, Phase::FailSafe);
    }

    #[test]
    fn ocr_calibration_updates_budget() {
        let mut f = fsm();
        f.calibrate_sanity(100);
        assert_eq!(f.sanity_estimate(), Some(100));
        f.spend_sanity();
        assert_eq!(f.sanity_estimate(), Some(94));
    }

    #[test]
    fn max_rounds_completes() {
        let mut f = FarmFSM::new(FarmConfig { max_rounds: 2, ..Default::default() }, 0);
        let mut now = 0u64;
        for _ in 0..2 {
            run_nav(&mut f, &mut now, false);
            now += 5_000;
            f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
            now += 120_000;
            f.on_obs(Obs { screen: Some("settlement"), changed: true, now_ms: now }, now);
            now += 4_000;
            f.on_obs(Obs { screen: Some("ep01_map"), changed: true, now_ms: now }, now);
        }
        assert_eq!(f.phase, Phase::Done);
        assert_eq!(f.rounds_done(), 2);
    }
}

#[cfg(test)]
mod ffi_tests {
    use super::*;

    /// FFI 门面：Kotlin 视角的完整一轮 tick 序列（不发 &mut self）。
    #[test]
    fn farm_engine_drives_full_round_through_ffi_surface() {
        let engine = FarmEngine::new(
            FarmConfig { max_rounds: 1, initial_sanity: Some(30), ..Default::default() },
            0,
        );
        engine.calibrate_sanity(30);
        assert_eq!(engine.sanity_estimate(), 30);
        assert_eq!(engine.phase(), "nav");

        let mut now = 0u64;
        for i in 0..NAV_1_7.len() {
            let expect = NAV_1_7[i].expect.to_string();
            now += 5_000;
            engine.on_obs(None, true, now);
            now += 1_000;
            assert!(engine.should_issue(now), "step {i} 应可发出");
            let t = engine.issue_current(now);
            assert_eq!(t.phase, "nav");
            now += NAV_1_7[i].settle_ms;
            engine.on_obs(Some(expect), true, now);
        }
        // 战斗 → 结算 → 回地图
        now += 5_000;
        let t = engine.on_obs(Some("battle".into()), true, now);
        assert_eq!(t.phase, "battle");
        assert_eq!(t.sanity, 24);
        now += 120_000;
        let t = engine.on_obs(Some("settlement".into()), true, now);
        assert_eq!(t.phase, "settle");
        assert!(matches!(t.action, Action::Tap { .. }));
        now += 4_000;
        let t = engine.on_obs(Some("ep01_map".into()), true, now);
        assert_eq!(t.rounds_done, 1);
        assert_eq!(t.phase, "done");
        assert_eq!(engine.rounds_done(), 1);
    }
}

#[cfg(test)]
mod frame_rate_tests {
    use super::*;

    #[test]
    fn interval_mapping_is_low_for_nav_idle_for_battle() {
        assert_eq!(FrameRateMode::Low.interval_ms(), 250);
        assert_eq!(FrameRateMode::Idle.interval_ms(), 1000);
    }

    /// plan §7.4：阶段转移即下发帧率模式。
    #[test]
    fn fsm_downsamples_during_battle_and_recovers_after() {
        let mut f = FarmFSM::new(FarmConfig::default(), 0);
        assert_eq!(f.frame_rate_mode(), FrameRateMode::Low, "导航期应 LOW");

        // 走到战斗
        let mut now = 0u64;
        for i in 0..NAV_1_7.len() {
            let expect = NAV_1_7[i].expect;
            now += 5_000;
            f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now);
            now += 1_000;
            f.issue_current(now);
            now += NAV_1_7[i].settle_ms;
            f.on_obs(Obs { screen: Some(expect), changed: true, now_ms: now }, now);
        }
        now += 5_000;
        f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        assert_eq!(f.frame_rate_mode(), FrameRateMode::Idle, "战斗期应降帧");

        // 结算 → 回地图（Nav）应恢复 LOW
        now += 120_000;
        f.on_obs(Obs { screen: Some("settlement"), changed: true, now_ms: now }, now);
        assert_eq!(f.frame_rate_mode(), FrameRateMode::Low, "结算期应恢复 LOW");
        now += 4_000;
        f.on_obs(Obs { screen: Some("ep01_map"), changed: true, now_ms: now }, now);
        assert_eq!(f.frame_rate_mode(), FrameRateMode::Low);
    }

    /// FAIL_SAFE 后应降到 IDLE（不再空转烧电）
    #[test]
    fn failsafe_downsamples() {
        let mut f = FarmFSM::new(
            FarmConfig { battle_timeout_ms: 5_000, ..Default::default() },
            0,
        );
        let mut now = 0u64;
        for i in 0..NAV_1_7.len() {
            let expect = NAV_1_7[i].expect;
            now += 5_000;
            f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now);
            now += 1_000;
            f.issue_current(now);
            now += NAV_1_7[i].settle_ms;
            f.on_obs(Obs { screen: Some(expect), changed: true, now_ms: now }, now);
        }
        now += 5_000;
        f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        now += 6_000;
        f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        assert_eq!(f.phase, Phase::FailSafe);
        assert_eq!(f.frame_rate_mode(), FrameRateMode::Idle);
    }

    /// FarmTick 携带档位，Kotlin 单次回调即可完成动作+降帧
    #[test]
    fn tick_carries_frame_rate() {
        let engine = FarmEngine::new(FarmConfig::default(), 0);
        let t = engine.on_obs(None, true, 1_000);
        assert_eq!(t.frame_rate, FrameRateMode::Low);
        assert_eq!(engine.frame_rate(), FrameRateMode::Low);
    }
}
