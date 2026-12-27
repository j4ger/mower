//! 前置安全熔断门禁（`SafetyPreGate`）与后置统一动作护栏（`ActionGuard`）。
//!
//! 为什么必须在业务任务前后各设一道不可绕过的安全闸：
//! - **前置 `SafetyPreGate`**：无论上层任务处于导航、等待还是 OCR 阶段，只要感知层出现 1 帧高危信号、
//!   目标游戏切离前台、或过渡加载持续超过 45s，都必须优先截断并置 `cancel_pending = true`，
//!   配合 Kotlin 侧 `cancelPendingGestures()` 根治在途手势 TOCTOU 竞态；
//! - **后置 `ActionGuard`**：任何动作（无论来自 `ScreenGraph` 还是具体 `DailyTask`）在送出前都经过统一消毒——
//!   拒绝 NaN/越界坐标、将边缘坐标夹紧到 `[0.01, 0.99]`、硬拦截主页高危热区（设置齿轮与顶部货币条）、
//!   并强制 `Action::Back` 全局冷却与受限屏禁发，把“宁停不乱点”做成结构性保证。

use crate::engine::world::WorldState;
use crate::types::StopReason;
use crate::Action;

/// 过渡加载态（Head B `loading_trans >= 0.5`）最长容忍时长（45s），超时触发独立 `LoadingTimeout`。
pub const DEFAULT_LOADING_TIMEOUT_MS: u64 = 45_000;
/// 判定为过渡加载态的 Head B 概率阈值。
pub const LOADING_FLAG_THRESHOLD: f32 = 0.5;
/// 判定为高危/付费红线的 Head B 概率阈值。
pub const DANGER_FLAG_THRESHOLD: f32 = 0.5;

/// 归一化输出坐标安全夹紧下界（避开系统全面屏边缘手势热区）。
pub const COORD_MIN: f64 = 0.01;
/// 归一化输出坐标安全夹紧上界。
pub const COORD_MAX: f64 = 0.99;
/// 全局 `Action::Back` 最小冷却间隔（毫秒），防止异常屏下以帧率连发返回键把游戏退回桌面。
pub const DEFAULT_BACK_COOLDOWN_MS: u64 = 1_800;

/// 前置安全门禁裁决结果。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SafetyVerdict {
    /// 安全通过，允许继续执行决策与任务状态机。
    Allow,
    /// 暂时挂起（如切离前台、过渡加载中），本帧不执行任务逻辑。
    Hold {
        reason: String,
        cancel_pending: bool,
    },
    /// 立即触发安全停机，并通知 Kotlin 取消一切在途手势。
    FailSafe {
        stop: StopReason,
        reason: String,
        cancel_pending: bool,
    },
}

/// 决策前最高优先级安全门禁。
#[derive(Clone, Debug)]
pub struct SafetyPreGate {
    loading_since_ms: Option<u64>,
    loading_timeout_ms: u64,
    /// 目标游戏当前是否位于前台（由 Kotlin 前后台看门狗驱动更新；默认 `true` 便于离线单测）。
    target_in_foreground: bool,
}

impl Default for SafetyPreGate {
    fn default() -> Self {
        Self::new()
    }
}

impl SafetyPreGate {
    /// 使用默认 45s 加载超时创建前置安全门禁。
    pub fn new() -> Self {
        Self::with_loading_timeout_ms(DEFAULT_LOADING_TIMEOUT_MS)
    }

    /// 使用自定义加载超时（毫秒）创建前置安全门禁。
    pub fn with_loading_timeout_ms(loading_timeout_ms: u64) -> Self {
        Self {
            loading_since_ms: None,
            loading_timeout_ms,
            target_in_foreground: true,
        }
    }

    /// 更新目标游戏前后台状态；切离前台时清零加载计时，避免恢复首帧误算后台停留时长。
    pub fn set_target_in_foreground(&mut self, in_foreground: bool) {
        self.target_in_foreground = in_foreground;
        if !in_foreground {
            self.loading_since_ms = None;
        }
    }

    /// 读取当前记录的目标游戏前后台状态。
    pub fn target_in_foreground(&self) -> bool {
        self.target_in_foreground
    }

    /// 恢复重同步：清空持续加载计时基线。
    pub fn reset(&mut self) {
        self.loading_since_ms = None;
    }

    /// 结合显式前后台标志执行前置安全检查（同步刷新内部前后台状态）。
    pub fn check_with_foreground(
        &mut self,
        world: &WorldState,
        target_in_foreground: bool,
    ) -> SafetyVerdict {
        self.set_target_in_foreground(target_in_foreground);
        self.check(world)
    }

    /// 按严格优先级评估当前帧安全性：
    /// 1. 高危零延迟熔断（`danger_now` / `danger_*` / Head B 高危标志）；
    /// 2. 目标游戏不在前台挂起（伴随 `cancel_pending = true`）；
    /// 3. 过渡加载态 45s 计时与超时熔断；
    /// 4. 非加载态清零计时并放行。
    pub fn check(&mut self, world: &WorldState) -> SafetyVerdict {
        // 1. 高危红线最高优先级：1 帧立即熔断并要求取消全部在途延迟手势
        let screen_is_danger = world
            .stable_screen
            .as_deref()
            .is_some_and(|s| s.starts_with("danger_"));
        if world.danger_now
            || screen_is_danger
            || world.flags.danger_or_pay >= DANGER_FLAG_THRESHOLD
        {
            self.loading_since_ms = None;
            let tag = world
                .stable_screen
                .as_deref()
                .or(world.raw_screen.as_deref())
                .unwrap_or("danger_flag");
            return SafetyVerdict::FailSafe {
                stop: StopReason::DangerScreen,
                reason: format!(
                    "高危红线拦截({tag}, dng={:.2}) → 立即停机保护账号",
                    world.flags.danger_or_pay
                ),
                cancel_pending: true,
            };
        }

        // 2. 前后台守卫：游戏切后台立即挂起并取消在途手势，防止向桌面或其他 App 误点/误发 Back
        if !self.target_in_foreground {
            self.loading_since_ms = None;
            return SafetyVerdict::Hold {
                reason: "目标游戏不在前台，挂起等待".into(),
                cancel_pending: true,
            };
        }

        // 3. 过渡加载态：45s 内等待，超过 45s 独立触发 LoadingTimeout 防止断线转圈无限死等。
        //    例外：`recruit_skip` 是公招拉链跳过交互页（虽带过渡动效标志 `loading_trans`），
        //    不会自动推进，必须放行给 L2 业务点击右上角 SKIP。
        let is_interactive_skip = world.stable_screen.as_deref() == Some("recruit_skip");
        if world.flags.loading_trans >= LOADING_FLAG_THRESHOLD && !is_interactive_skip {
            let since = match self.loading_since_ms {
                Some(t) if world.now_ms >= t => t,
                // 首次进入加载段，或时钟异常回退时重置起点
                _ => {
                    self.loading_since_ms = Some(world.now_ms);
                    world.now_ms
                }
            };
            let elapsed = world.now_ms.saturating_sub(since);
            if elapsed > self.loading_timeout_ms {
                return SafetyVerdict::FailSafe {
                    stop: StopReason::LoadingTimeout,
                    reason: format!(
                        "过渡加载持续超过 {}s → FAIL_SAFE（疑似断线或卡死）",
                        self.loading_timeout_ms / 1_000
                    ),
                    cancel_pending: true,
                };
            }
            return SafetyVerdict::Hold {
                reason: format!(
                    "过渡加载中 ({:.1}s / {}s, load={:.2})",
                    elapsed as f64 / 1_000.0,
                    self.loading_timeout_ms / 1_000,
                    world.flags.loading_trans
                ),
                cancel_pending: false,
            };
        }

        // 4. 非加载态清零计时器
        self.loading_since_ms = None;
        SafetyVerdict::Allow
    }
}

/// 后置动作护栏拦截分类：区分正常节流冷却与不可重试的硬禁区/非法坐标拦截。
///
/// 为什么显式拆分两类拦截：
/// - `Cooldown`（例如 `Back` 1.8s 冷却）属于预期节流，协程原语收到后只需原地等待下一帧，绝不消耗 `max_tries`；
/// - `HardForbidden`（越界坐标、主页设置齿轮/源石条、受限屏禁发 `Back`）说明动作本身违背红线，应立即暴露而非静默空转。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    Cooldown { remain_ms: u64 },
    HardForbidden,
}

/// 后置动作护栏的消毒输出。
#[derive(Clone, Debug, PartialEq)]
pub struct GuardedAction {
    /// 经安全护栏校验/夹紧后的最终可执行动作。
    pub action: Action,
    /// 被拦截或坐标修正时的告警说明；原样放行时为 `None`。
    pub warning: Option<String>,
    /// 为 `true` 表示原动作被硬拦截并降级为 `Action::DoNothing`。
    pub blocked: bool,
    /// 拦截分类；放行时为 `None`。
    pub block_kind: Option<BlockKind>,
}

impl GuardedAction {
    fn allow(action: Action) -> Self {
        Self {
            action,
            warning: None,
            blocked: false,
            block_kind: None,
        }
    }

    fn allow_clamped(action: Action, warning: String) -> Self {
        Self {
            action,
            warning: Some(warning),
            blocked: false,
            block_kind: None,
        }
    }

    fn block_forbidden(reason: impl Into<String>) -> Self {
        Self {
            action: Action::DoNothing,
            warning: Some(reason.into()),
            blocked: true,
            block_kind: Some(BlockKind::HardForbidden),
        }
    }

    fn block_cooldown(remain_ms: u64, reason: impl Into<String>) -> Self {
        Self {
            action: Action::DoNothing,
            warning: Some(reason.into()),
            blocked: true,
            block_kind: Some(BlockKind::Cooldown { remain_ms }),
        }
    }
}

/// 后置统一动作护栏：坐标夹紧与越界拒绝、主页高危热区黑名单、`Back` 全局冷却与受限屏禁发。
#[derive(Clone, Debug)]
pub struct ActionGuard {
    back_cooldown_ms: u64,
    last_back_ms: Option<u64>,
}

impl Default for ActionGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl ActionGuard {
    /// 使用默认 1.8s `Back` 冷却创建动作护栏。
    pub fn new() -> Self {
        Self::with_back_cooldown_ms(DEFAULT_BACK_COOLDOWN_MS)
    }

    /// 使用自定义 `Back` 冷却（毫秒）创建动作护栏。
    pub fn with_back_cooldown_ms(back_cooldown_ms: u64) -> Self {
        Self {
            back_cooldown_ms,
            last_back_ms: None,
        }
    }

    /// 恢复重同步：清空 `Back` 冷却基线。
    pub fn reset(&mut self) {
        self.last_back_ms = None;
    }

    /// 校验并消毒输出动作（默认不允许在 `home` / `dialog_confirm` 上发 `Back`）。
    pub fn guard(&mut self, action: Action, screen: Option<&str>, now_ms: u64) -> GuardedAction {
        self.guard_with_back_whitelist(action, screen, now_ms, false)
    }

    /// 校验并消毒输出动作；仅在显式白名单场景允许放行受限屏 `Back`。
    pub fn guard_with_back_whitelist(
        &mut self,
        action: Action,
        screen: Option<&str>,
        now_ms: u64,
        allow_back_on_restricted: bool,
    ) -> GuardedAction {
        match action {
            Action::Tap { x, y } => {
                let Some((cx, cy, clamped)) = sanitize_point(x, y) else {
                    return GuardedAction::block_forbidden(format!(
                        "ActionGuard 拒绝非法/越界点击坐标 ({x}, {y})"
                    ));
                };
                if screen == Some("home") {
                    if let Some(zone) = home_forbidden_zone(cx, cy) {
                        return GuardedAction::block_forbidden(format!(
                            "ActionGuard 硬拦截主页高危热区({zone}): ({cx:.3}, {cy:.3})"
                        ));
                    }
                }
                let next = Action::Tap { x: cx, y: cy };
                if clamped {
                    GuardedAction::allow_clamped(
                        next,
                        format!("ActionGuard 边缘坐标夹紧 ({x:.4},{y:.4}) → ({cx:.4},{cy:.4})"),
                    )
                } else {
                    GuardedAction::allow(next)
                }
            }
            Action::Swipe { x0, y0, x1, y1, ms } => {
                let Some((cx0, cy0, c0)) = sanitize_point(x0, y0) else {
                    return GuardedAction::block_forbidden(format!(
                        "ActionGuard 拒绝非法/越界滑动起点 ({x0}, {y0})"
                    ));
                };
                let Some((cx1, cy1, c1)) = sanitize_point(x1, y1) else {
                    return GuardedAction::block_forbidden(format!(
                        "ActionGuard 拒绝非法/越界滑动终点 ({x1}, {y1})"
                    ));
                };
                if screen == Some("home") {
                    if let Some(zone) = home_forbidden_zone(cx0, cy0) {
                        return GuardedAction::block_forbidden(format!(
                            "ActionGuard 硬拦截主页高危热区滑动({zone}): ({cx0:.3}, {cy0:.3})"
                        ));
                    }
                }
                let next = Action::Swipe {
                    x0: cx0,
                    y0: cy0,
                    x1: cx1,
                    y1: cy1,
                    ms,
                };
                if c0 || c1 {
                    GuardedAction::allow_clamped(
                        next,
                        format!(
                            "ActionGuard 滑动边缘坐标夹紧 ({x0:.3},{y0:.3})->({x1:.3},{y1:.3})"
                        ),
                    )
                } else {
                    GuardedAction::allow(next)
                }
            }
            Action::Back => {
                if !allow_back_on_restricted && matches!(screen, Some("home" | "dialog_confirm")) {
                    return GuardedAction::block_forbidden(format!(
                        "ActionGuard 禁止在受限屏({})发送 Back",
                        screen.unwrap_or("unknown")
                    ));
                }
                if let Some(last) = self.last_back_ms {
                    if now_ms >= last && now_ms - last < self.back_cooldown_ms {
                        let remain = self.back_cooldown_ms - (now_ms - last);
                        return GuardedAction::block_cooldown(
                            remain,
                            format!("ActionGuard Back 全局冷却中（剩余 {remain}ms）"),
                        );
                    }
                }
                self.last_back_ms = Some(now_ms);
                GuardedAction::allow(Action::Back)
            }
            other => GuardedAction::allow(other),
        }
    }
}

/// 校验单个归一化点位：拒绝 NaN / Inf / 超出 `[0.0, 1.0]`，并将安全边带内的点夹紧至 `[0.01, 0.99]`。
fn sanitize_point(x: f64, y: f64) -> Option<(f64, f64, bool)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
        return None;
    }
    let cx = x.clamp(COORD_MIN, COORD_MAX);
    let cy = y.clamp(COORD_MIN, COORD_MAX);
    let clamped = (cx - x).abs() > f64::EPSILON || (cy - y).abs() > f64::EPSILON;
    Some((cx, cy, clamped))
}

/// 判定主页（`home`）上的高危黑名单热区：
/// - 左上角设置齿轮（`x < 0.08 && y < 0.12`）：防止误入账号/系统设置页；
/// - 顶部源石/合成玉/理智 `+` 货币条（`x > 0.52 && y < 0.11`）：防止误触充值或碎石弹窗。
fn home_forbidden_zone(x: f64, y: f64) -> Option<&'static str> {
    if x < 0.08 && y < 0.12 {
        return Some("左上角设置齿轮");
    }
    if x > 0.52 && y < 0.11 {
        return Some("顶部货币/源石条");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::world::UiFlags;

    fn base_world(now_ms: u64, screen: Option<&str>) -> WorldState {
        WorldState {
            now_ms,
            frame_w: 2656,
            frame_h: 1220,
            stable_screen: screen.map(str::to_string),
            ..Default::default()
        }
    }

    #[test]
    fn danger_single_frame_immediately_failsafes_with_cancel_pending() {
        let mut gate = SafetyPreGate::new();

        // 1) danger_now = true 立即 1 帧熔断
        let mut w1 = base_world(1_000, Some("home"));
        w1.danger_now = true;
        assert!(matches!(
            gate.check(&w1),
            SafetyVerdict::FailSafe {
                stop: StopReason::DangerScreen,
                cancel_pending: true,
                ..
            }
        ));

        // 2) stable_screen 以 danger_ 开头同样立即熔断
        let w2 = base_world(1_200, Some("danger_mall_originium"));
        assert!(matches!(
            gate.check(&w2),
            SafetyVerdict::FailSafe {
                stop: StopReason::DangerScreen,
                cancel_pending: true,
                ..
            }
        ));
    }

    #[test]
    fn background_holds_with_cancel_pending_and_resumes_in_foreground() {
        let mut gate = SafetyPreGate::new();
        let w = base_world(1_000, Some("home"));

        let v_bg = gate.check_with_foreground(&w, false);
        assert!(matches!(
            v_bg,
            SafetyVerdict::Hold {
                cancel_pending: true,
                ..
            }
        ));

        let v_fg = gate.check_with_foreground(&w, true);
        assert_eq!(v_fg, SafetyVerdict::Allow);
    }

    #[test]
    fn loading_holds_within_45s_and_failsafes_after_45s() {
        let mut gate = SafetyPreGate::new();

        let mut w0 = base_world(10_000, Some("loading"));
        w0.flags = UiFlags {
            loading_trans: 0.9,
            ..Default::default()
        };
        assert!(matches!(
            gate.check(&w0),
            SafetyVerdict::Hold {
                cancel_pending: false,
                ..
            }
        ));

        // 恰好 45s 仍在容忍边界内
        let mut w_edge = w0.clone();
        w_edge.now_ms = 55_000;
        assert!(matches!(
            gate.check(&w_edge),
            SafetyVerdict::Hold {
                cancel_pending: false,
                ..
            }
        ));

        // 超过 45s 立即 LoadingTimeout 熔断
        let mut w_over = w0.clone();
        w_over.now_ms = 55_001;
        assert!(matches!(
            gate.check(&w_over),
            SafetyVerdict::FailSafe {
                stop: StopReason::LoadingTimeout,
                cancel_pending: true,
                ..
            }
        ));

        // 非加载帧到来后清零计时器
        let w_clear = base_world(56_000, Some("home"));
        assert_eq!(gate.check(&w_clear), SafetyVerdict::Allow);
        let mut w_reload = w0;
        w_reload.now_ms = 57_000;
        assert!(matches!(gate.check(&w_reload), SafetyVerdict::Hold { .. }));

        // `recruit_skip` 是公招拉链跳过交互页，即使带 loading_trans 也必须放行给 L2 点击 SKIP
        let mut w_skip = base_world(58_000, Some("recruit_skip"));
        w_skip.flags = UiFlags {
            loading_trans: 0.97,
            ..Default::default()
        };
        assert_eq!(gate.check(&w_skip), SafetyVerdict::Allow);
    }

    #[test]
    fn action_guard_blocks_home_hotzones_and_clamps_or_rejects_coords() {
        let mut guard = ActionGuard::new();

        // 主页左上角设置齿轮 → 硬拦截
        let gear = guard.guard(Action::Tap { x: 0.04, y: 0.06 }, Some("home"), 1_000);
        assert!(gear.blocked);
        assert_eq!(gear.action, Action::DoNothing);
        assert!(gear.warning.as_deref().unwrap().contains("设置齿轮"));

        // 主页顶部货币条 → 硬拦截
        let currency = guard.guard(Action::Tap { x: 0.72, y: 0.05 }, Some("home"), 1_000);
        assert!(currency.blocked);
        assert_eq!(currency.action, Action::DoNothing);
        assert!(currency.warning.as_deref().unwrap().contains("货币"));

        // 非主页同坐标正常放行
        let other = guard.guard(Action::Tap { x: 0.72, y: 0.05 }, Some("terminal"), 1_000);
        assert!(!other.blocked);
        assert_eq!(other.action, Action::Tap { x: 0.72, y: 0.05 });

        // 边缘坐标 [0.0, 0.01) 夹紧到 [0.01, 0.99]
        let edge = guard.guard(Action::Tap { x: 0.002, y: 0.998 }, Some("terminal"), 1_000);
        assert!(!edge.blocked);
        assert_eq!(edge.action, Action::Tap { x: 0.01, y: 0.99 });
        assert!(edge.warning.is_some());

        // NaN 与越界坐标直接拒绝
        let nan = guard.guard(
            Action::Tap {
                x: f64::NAN,
                y: 0.5,
            },
            Some("terminal"),
            1_000,
        );
        assert!(nan.blocked);
        assert_eq!(nan.action, Action::DoNothing);

        let oob = guard.guard(Action::Tap { x: 1.2, y: 0.5 }, Some("terminal"), 1_000);
        assert!(oob.blocked);
        assert_eq!(oob.action, Action::DoNothing);
    }

    #[test]
    fn action_guard_enforces_back_cooldown_and_restricted_screens() {
        let mut guard = ActionGuard::new();

        // home 与 dialog_confirm 禁止 Back
        let on_home = guard.guard(Action::Back, Some("home"), 1_000);
        assert!(on_home.blocked);
        assert_eq!(on_home.action, Action::DoNothing);

        let on_dialog = guard.guard(Action::Back, Some("dialog_confirm"), 1_000);
        assert!(on_dialog.blocked);
        assert_eq!(on_dialog.action, Action::DoNothing);

        // 正常子页首次 Back 放行
        let first = guard.guard(Action::Back, Some("terminal"), 1_000);
        assert!(!first.blocked);
        assert_eq!(first.action, Action::Back);

        // 1.8s 冷却内被拦截
        let too_soon = guard.guard(Action::Back, Some("terminal"), 2_500);
        assert!(too_soon.blocked);
        assert_eq!(too_soon.action, Action::DoNothing);

        // 满 1.8s 后重新放行
        let allowed_again = guard.guard(Action::Back, Some("terminal"), 2_800);
        assert!(!allowed_again.blocked);
        assert_eq!(allowed_again.action, Action::Back);
    }
}
