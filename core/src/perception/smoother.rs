//! 时序滞回防抖与屏时代（screen_epoch）管理模块。
//!
//! 为什么需要独立的时序平滑层：
//! - 单帧视觉分类在切页过渡或动画粒子干扰下可能出现 1 帧毛刺，若直接驱动状态机或 OCR
//!   会导致误操作与频繁作废；用普通屏 2-of-3 滞回既能过滤单帧毛刺，又能把切换延迟压在 2 帧；
//! - 但高危/付费红线遵守“零延迟铁律”：只要 `is_danger == true` 就必须 1 帧直通，绝不等待投票；
//! - `screen_epoch` 作为全系统一致性令牌：凡稳定屏切换或 `reset()` 恢复重同步时单调递增，
//!   使暂停前/切屏前的在途 OCR 与动作自动作废。

/// 时序平滑器每帧输出。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmoothOut {
    /// 经防抖后的当前稳定屏名；连续 3 帧未知或刚重置时为 `None`。
    pub stable_screen: Option<String>,
    /// 屏时代单调编号（初始 0，仅在 `stable_screen` 实际变化或 `reset()` 时 +1）。
    pub screen_epoch: u64,
    /// 进入当前稳定屏的时间戳（毫秒）。
    pub screen_entered_ms: u64,
    /// 本帧是否触发高危零延迟熔断信号。
    pub danger_now: bool,
    /// 本帧是否导致 `screen_epoch` 发生变化。
    pub epoch_changed: bool,
}

/// 3 帧环形缓冲时序防抖器。
#[derive(Clone, Debug)]
pub struct TemporalSmoother {
    ring: [Option<String>; 3],
    cursor: usize,
    len: usize,
    stable_screen: Option<String>,
    screen_epoch: u64,
    screen_entered_ms: u64,
}

impl Default for TemporalSmoother {
    fn default() -> Self {
        Self::new()
    }
}

impl TemporalSmoother {
    /// 创建初始状态平滑器（`stable_screen = None`, `screen_epoch = 0`）。
    pub fn new() -> Self {
        Self {
            ring: [None, None, None],
            cursor: 0,
            len: 0,
            stable_screen: None,
            screen_epoch: 0,
            screen_entered_ms: 0,
        }
    }

    /// 恢复重同步（`resync`）：清空 3 帧窗口与稳定屏，并强制递增 `screen_epoch`
    /// 以作废暂停前遗留的全部在途 OCR 与延迟动作。
    pub fn reset(&mut self) {
        self.clear_ring();
        self.stable_screen = None;
        self.screen_epoch += 1;
        self.screen_entered_ms = 0;
    }

    /// 当前稳定屏名。
    pub fn stable_screen(&self) -> Option<&str> {
        self.stable_screen.as_deref()
    }

    /// 当前屏时代编号。
    pub fn screen_epoch(&self) -> u64 {
        self.screen_epoch
    }

    /// 进入当前稳定屏的时间戳（毫秒）。
    pub fn screen_entered_ms(&self) -> u64 {
        self.screen_entered_ms
    }

    /// 输入一帧视觉分类结果与高危标志，返回平滑后的稳定屏与时代变化信息。
    pub fn update(&mut self, raw_screen: Option<&str>, is_danger: bool, now_ms: u64) -> SmoothOut {
        let incoming = raw_screen.map(str::to_string);

        // 高危零延迟铁律：1 帧立即切换并清空旧投票窗口，防止前序安全屏残留把高危投票拉回
        if is_danger {
            self.clear_ring();
            self.push_ring(incoming.clone());
            let epoch_changed = if self.stable_screen != incoming {
                self.stable_screen = incoming;
                self.screen_epoch += 1;
                self.screen_entered_ms = now_ms;
                true
            } else {
                false
            };
            return SmoothOut {
                stable_screen: self.stable_screen.clone(),
                screen_epoch: self.screen_epoch,
                screen_entered_ms: self.screen_entered_ms,
                danger_now: true,
                epoch_changed,
            };
        }

        self.push_ring(incoming);

        let mut epoch_changed = false;
        if let Some(majority) = self.majority_some() {
            if self.stable_screen.as_deref() != Some(majority) {
                self.stable_screen = Some(majority.to_string());
                self.screen_epoch += 1;
                self.screen_entered_ms = now_ms;
                epoch_changed = true;
            }
        } else if self.len == 3 && self.all_none() && self.stable_screen.is_some() {
            // 仅在连续 3 帧全部未知时才放弃稳定屏，避免单帧过渡模糊引起抖动
            self.stable_screen = None;
            self.screen_epoch += 1;
            self.screen_entered_ms = now_ms;
            epoch_changed = true;
        }

        SmoothOut {
            stable_screen: self.stable_screen.clone(),
            screen_epoch: self.screen_epoch,
            screen_entered_ms: self.screen_entered_ms,
            danger_now: false,
            epoch_changed,
        }
    }

    fn clear_ring(&mut self) {
        self.ring = [None, None, None];
        self.cursor = 0;
        self.len = 0;
    }

    fn push_ring(&mut self, item: Option<String>) {
        self.ring[self.cursor] = item;
        self.cursor = (self.cursor + 1) % 3;
        self.len = (self.len + 1).min(3);
    }

    /// 查找最近 `len` 帧中出现次数 `>= 2` 的非空候选屏名（最多只可能有一个）。
    fn majority_some(&self) -> Option<&str> {
        for i in 0..self.len {
            let Some(cand) = self.ring[i].as_deref() else {
                continue;
            };
            let mut count = 1usize;
            for j in (i + 1)..self.len {
                if self.ring[j].as_deref() == Some(cand) {
                    count += 1;
                }
            }
            if count >= 2 {
                return Some(cand);
            }
        }
        None
    }

    fn all_none(&self) -> bool {
        (0..self.len).all(|i| self.ring[i].is_none())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_frame_glitch_does_not_switch_or_bump_epoch() {
        let mut sm = TemporalSmoother::new();

        // 连续 2 帧进入 home
        let o1 = sm.update(Some("home"), false, 100);
        assert_eq!(o1.stable_screen, None);
        assert_eq!(o1.screen_epoch, 0);
        assert!(!o1.epoch_changed);

        let o2 = sm.update(Some("home"), false, 200);
        assert_eq!(o2.stable_screen.as_deref(), Some("home"));
        assert_eq!(o2.screen_epoch, 1);
        assert_eq!(o2.screen_entered_ms, 200);
        assert!(o2.epoch_changed);

        // 单帧误判为 terminal，不应切换也不递增 epoch
        let o3 = sm.update(Some("terminal"), false, 300);
        assert_eq!(o3.stable_screen.as_deref(), Some("home"));
        assert_eq!(o3.screen_epoch, 1);
        assert_eq!(o3.screen_entered_ms, 200);
        assert!(!o3.epoch_changed);

        // 下一帧恢复 home，依然稳定在 epoch 1
        let o4 = sm.update(Some("home"), false, 400);
        assert_eq!(o4.stable_screen.as_deref(), Some("home"));
        assert_eq!(o4.screen_epoch, 1);
        assert!(!o4.epoch_changed);
    }

    #[test]
    fn two_consecutive_new_frames_switch_immediately_and_bump_epoch() {
        let mut sm = TemporalSmoother::new();
        sm.update(Some("home"), false, 100);
        let entered = sm.update(Some("home"), false, 200);
        assert_eq!(entered.screen_epoch, 1);

        // 第 1 帧新屏：暂不切换
        let t1 = sm.update(Some("terminal"), false, 300);
        assert_eq!(t1.stable_screen.as_deref(), Some("home"));
        assert_eq!(t1.screen_epoch, 1);
        assert!(!t1.epoch_changed);

        // 第 2 帧新屏：2-of-3 达成，立即切换并 epoch + 1
        let t2 = sm.update(Some("terminal"), false, 400);
        assert_eq!(t2.stable_screen.as_deref(), Some("terminal"));
        assert_eq!(t2.screen_epoch, 2);
        assert_eq!(t2.screen_entered_ms, 400);
        assert!(t2.epoch_changed);
        assert!(!t2.danger_now);
    }

    #[test]
    fn danger_frame_bypasses_smoothing_with_zero_delay() {
        let mut sm = TemporalSmoother::new();
        sm.update(Some("home"), false, 100);
        sm.update(Some("home"), false, 200);
        assert_eq!(sm.screen_epoch(), 1);

        // 仅 1 帧高危屏：立即切换且递出 danger_now = true
        let d1 = sm.update(Some("danger_originite_buy"), true, 300);
        assert_eq!(d1.stable_screen.as_deref(), Some("danger_originite_buy"));
        assert_eq!(d1.screen_epoch, 2);
        assert_eq!(d1.screen_entered_ms, 300);
        assert!(d1.danger_now);
        assert!(d1.epoch_changed);

        // 连续同一高危屏不重复递增 epoch，但持续报告 danger_now
        let d2 = sm.update(Some("danger_originite_buy"), true, 400);
        assert_eq!(d2.screen_epoch, 2);
        assert!(d2.danger_now);
        assert!(!d2.epoch_changed);

        // 高危消退后的第 1 帧普通屏不会因旧窗口残留立即跳回 home（仍需 2-of-3）
        let after = sm.update(Some("home"), false, 500);
        assert_eq!(after.stable_screen.as_deref(), Some("danger_originite_buy"));
        assert!(!after.danger_now);
        assert!(!after.epoch_changed);
    }

    #[test]
    fn single_none_keeps_stable_while_three_nones_drop_to_unknown() {
        let mut sm = TemporalSmoother::new();
        sm.update(Some("battle"), false, 100);
        sm.update(Some("battle"), false, 200);
        assert_eq!(sm.screen_epoch(), 1);

        // 连续 1 帧、2 帧 None 均保持当前稳定屏
        let n1 = sm.update(None, false, 300);
        assert_eq!(n1.stable_screen.as_deref(), Some("battle"));
        assert_eq!(n1.screen_epoch, 1);
        assert!(!n1.epoch_changed);

        let n2 = sm.update(None, false, 400);
        assert_eq!(n2.stable_screen.as_deref(), Some("battle"));
        assert_eq!(n2.screen_epoch, 1);
        assert!(!n2.epoch_changed);

        // 第 3 帧仍为 None：连续 3 帧未知，转入 None 并递增 epoch
        let n3 = sm.update(None, false, 500);
        assert_eq!(n3.stable_screen, None);
        assert_eq!(n3.screen_epoch, 2);
        assert_eq!(n3.screen_entered_ms, 500);
        assert!(n3.epoch_changed);
    }

    #[test]
    fn reset_clears_state_and_bumps_epoch() {
        let mut sm = TemporalSmoother::new();
        sm.update(Some("home"), false, 100);
        sm.update(Some("home"), false, 200);
        assert_eq!(sm.screen_epoch(), 1);

        sm.reset();
        assert_eq!(sm.stable_screen(), None);
        assert_eq!(sm.screen_epoch(), 2);

        // reset 后单帧旧屏不应靠旧残留立即激活，必须重新 2-of-3
        let r1 = sm.update(Some("home"), false, 300);
        assert_eq!(r1.stable_screen, None);
        assert_eq!(r1.screen_epoch, 2);
        assert!(!r1.epoch_changed);

        let r2 = sm.update(Some("home"), false, 400);
        assert_eq!(r2.stable_screen.as_deref(), Some("home"));
        assert_eq!(r2.screen_epoch, 3);
        assert!(r2.epoch_changed);
    }
}
