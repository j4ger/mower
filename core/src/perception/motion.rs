//! 帧间运动与静止判定模块。
//!
//! 为什么在 Rust 侧维护极轻量 64×36 灰度差分：
//! - 明日方舟切页、弹窗淡入、作战结算翻牌期间画面持续变化，此时触发点击或 OCR 极易点空/读残；
//! - 把任意分辨率 RGBA 帧近邻采样到 64×36（仅 2304 字节）可在 <0.05ms 内完成，
//!   既不增加 GC 压力，又能准确给出 `is_settled` 静止门控；
//! - 遵守“恢复一律重同步”硬约束：分辨率变化或 `reset()` 立即清空基线，
//!   绝不对暂停期间的世界做任何静止假设。

use serde::{Deserialize, Serialize};

/// 灰度缩略图宽度（16:9 比例，总像素 2304，L1 缓存常驻）。
pub const THUMB_W: usize = 64;
/// 灰度缩略图高度。
pub const THUMB_H: usize = 36;
/// 灰度缩略图总像素数。
pub const THUMB_PIXELS: usize = THUMB_W * THUMB_H;

/// 单像素亮度差分阈值：过滤视频编码/抗锯齿微弱抖动，只统计真实视觉变动。
pub const PIXEL_DIFF_THRESH: u8 = 12;
/// 判定为“帧间静止”的变动像素占比上限（<0.8% 允许少量粒子/呼吸光效）。
pub const STILL_RATIO_THRESH: f32 = 0.008;
/// 判定画面稳定落定所需的连续静止时长（毫秒）。
pub const DEFAULT_SETTLE_MS: u64 = 300;

/// 单帧更新后输出的画面运动状态快照。
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MotionState {
    /// 亮度差超过 `PIXEL_DIFF_THRESH` 的缩略图像素占比，范围 `[0.0, 1.0]`。
    pub changed_ratio: f32,
    /// 当前已连续保持静止的毫秒数。
    pub still_for_ms: u64,
    /// 是否已连续静止达到落定门槛（默认 >= 300ms）。
    pub is_settled: bool,
}

/// 基于 64×36 灰度缩略图的轻量帧间差分器。
#[derive(Clone, Debug)]
pub struct FrameDiff {
    prev_thumb: Option<Vec<u8>>,
    last_dims: Option<(u32, u32)>,
    still_since_ms: Option<u64>,
    settle_ms: u64,
}

impl Default for FrameDiff {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameDiff {
    /// 使用默认 300ms 静止门槛创建帧差分器。
    pub fn new() -> Self {
        Self::with_settle_ms(DEFAULT_SETTLE_MS)
    }

    /// 使用自定义静止门槛（毫秒）创建帧差分器。
    pub fn with_settle_ms(settle_ms: u64) -> Self {
        Self {
            prev_thumb: None,
            last_dims: None,
            still_since_ms: None,
            settle_ms,
        }
    }

    /// 清空历史基线与静止计时（用于暂停恢复 / `resync` / 异常重置）。
    pub fn reset(&mut self) {
        self.prev_thumb = None;
        self.last_dims = None;
        self.still_since_ms = None;
    }

    /// 输入一帧原始 RGBA_8888 字节与单调时间戳（毫秒），返回最新运动状态。
    ///
    /// 首帧、尺寸切换或非法帧缓冲区都会清空基线并汇报非静止，防止误把首帧当作已落定画面。
    pub fn update(&mut self, rgba: &[u8], w: u32, h: u32, now_ms: u64) -> MotionState {
        let Some(expected_bytes) = (w as usize)
            .checked_mul(h as usize)
            .and_then(|px| px.checked_mul(4))
        else {
            self.reset();
            return MotionState {
                changed_ratio: 1.0,
                still_for_ms: 0,
                is_settled: false,
            };
        };
        if w == 0 || h == 0 || rgba.len() < expected_bytes {
            self.reset();
            return MotionState {
                changed_ratio: 1.0,
                still_for_ms: 0,
                is_settled: false,
            };
        }

        let cur_thumb = downsample_rgba_luma(rgba, w as usize, h as usize);

        // 首帧或分辨率变化（如横竖屏/分屏切换）：无有效历史基线可比，直接重建基线
        let Some(prev) = self.prev_thumb.as_ref() else {
            self.prev_thumb = Some(cur_thumb);
            self.last_dims = Some((w, h));
            self.still_since_ms = None;
            return MotionState {
                changed_ratio: 1.0,
                still_for_ms: 0,
                is_settled: false,
            };
        };
        if self.last_dims != Some((w, h)) {
            self.prev_thumb = Some(cur_thumb);
            self.last_dims = Some((w, h));
            self.still_since_ms = None;
            return MotionState {
                changed_ratio: 1.0,
                still_for_ms: 0,
                is_settled: false,
            };
        }

        let changed = cur_thumb
            .iter()
            .zip(prev.iter())
            .filter(|&(&a, &b)| a.abs_diff(b) > PIXEL_DIFF_THRESH)
            .count();
        let changed_ratio = changed as f32 / THUMB_PIXELS as f32;

        self.prev_thumb = Some(cur_thumb);

        if changed_ratio < STILL_RATIO_THRESH {
            let since = match self.still_since_ms {
                Some(t) if now_ms >= t => t,
                // 首次进入静止段，或单调时钟异常回退时以当前帧重新起算
                _ => {
                    self.still_since_ms = Some(now_ms);
                    now_ms
                }
            };
            let still_for_ms = now_ms.saturating_sub(since);
            MotionState {
                changed_ratio,
                still_for_ms,
                is_settled: still_for_ms >= self.settle_ms,
            }
        } else {
            self.still_since_ms = None;
            MotionState {
                changed_ratio,
                still_for_ms: 0,
                is_settled: false,
            }
        }
    }
}

/// 将任意尺寸 RGBA 帧通过网格中心近邻采样压缩为 `64×36` Rec.601 灰度缩略图。
fn downsample_rgba_luma(rgba: &[u8], sw: usize, sh: usize) -> Vec<u8> {
    let mut thumb = Vec::with_capacity(THUMB_PIXELS);
    for dy in 0..THUMB_H {
        let sy = (((dy * 2 + 1) * sh) / (2 * THUMB_H)).min(sh - 1);
        let row_off = sy * sw;
        for dx in 0..THUMB_W {
            let sx = (((dx * 2 + 1) * sw) / (2 * THUMB_W)).min(sw - 1);
            let p = (row_off + sx) * 4;
            let r = rgba[p] as u32;
            let g = rgba[p + 1] as u32;
            let b = rgba[p + 2] as u32;
            // 定点 Rec.601：0.299 R + 0.587 G + 0.114 B ≈ (77R + 150G + 29B) >> 8
            let luma = ((77 * r + 150 * g + 29 * b) >> 8) as u8;
            thumb.push(luma);
        }
    }
    thumb
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_rgba(w: u32, h: u32, r: u8, g: u8, b: u8) -> Vec<u8> {
        let mut buf = vec![0u8; (w as usize) * (h as usize) * 4];
        for px in buf.chunks_exact_mut(4) {
            px[0] = r;
            px[1] = g;
            px[2] = b;
            px[3] = 255;
        }
        buf
    }

    #[test]
    fn first_frame_is_never_settled() {
        let mut diff = FrameDiff::new();
        let frame = solid_rgba(320, 180, 100, 100, 100);
        let st = diff.update(&frame, 320, 180, 1_000);
        assert!(!st.is_settled);
        assert_eq!(st.still_for_ms, 0);
        assert_eq!(st.changed_ratio, 1.0);
    }

    #[test]
    fn settles_after_300ms_of_still_frames() {
        let mut diff = FrameDiff::new();
        let frame = solid_rgba(320, 180, 80, 120, 160);

        // 首帧建立基线
        let s0 = diff.update(&frame, 320, 180, 1_000);
        assert!(!s0.is_settled);

        // 第 2 帧起进入静止计时
        let s1 = diff.update(&frame, 320, 180, 1_100);
        assert_eq!(s1.changed_ratio, 0.0);
        assert_eq!(s1.still_for_ms, 0);
        assert!(!s1.is_settled);

        // 持续 299ms 尚未落定
        let s2 = diff.update(&frame, 320, 180, 1_399);
        assert_eq!(s2.still_for_ms, 299);
        assert!(!s2.is_settled);

        // 达到 300ms 后正式落定
        let s3 = diff.update(&frame, 320, 180, 1_400);
        assert_eq!(s3.still_for_ms, 300);
        assert!(s3.is_settled);
    }

    #[test]
    fn small_noise_within_threshold_keeps_settled() {
        let mut diff = FrameDiff::new();
        let f1 = solid_rgba(128, 72, 100, 100, 100);
        // 亮度差 <= 12 不应计为变动像素
        let f2 = solid_rgba(128, 72, 110, 110, 110);

        diff.update(&f1, 128, 72, 0);
        let s1 = diff.update(&f2, 128, 72, 100);
        assert_eq!(s1.changed_ratio, 0.0);
        let s2 = diff.update(&f1, 128, 72, 450);
        assert!(s2.is_settled);
        assert_eq!(s2.still_for_ms, 350);
    }

    #[test]
    fn sudden_scene_jump_resets_still_timer_immediately() {
        let mut diff = FrameDiff::new();
        let dark = solid_rgba(160, 90, 20, 20, 20);
        let bright = solid_rgba(160, 90, 220, 220, 220);

        diff.update(&dark, 160, 90, 0);
        diff.update(&dark, 160, 90, 100);
        assert!(diff.update(&dark, 160, 90, 450).is_settled);

        // 画面跳变：立即打破静止状态
        let jumped = diff.update(&bright, 160, 90, 500);
        assert!(!jumped.is_settled);
        assert_eq!(jumped.still_for_ms, 0);
        assert!(jumped.changed_ratio > 0.99);

        // 需要重新连续静止 300ms 才能再次落定
        assert!(!diff.update(&bright, 160, 90, 600).is_settled);
        assert!(!diff.update(&bright, 160, 90, 899).is_settled);
        assert!(diff.update(&bright, 160, 90, 900).is_settled);
    }

    #[test]
    fn dimension_change_and_manual_reset_clear_baseline() {
        let mut diff = FrameDiff::new();
        let f_small = solid_rgba(160, 90, 90, 90, 90);
        let f_large = solid_rgba(320, 180, 90, 90, 90);

        diff.update(&f_small, 160, 90, 0);
        diff.update(&f_small, 160, 90, 100);
        assert!(diff.update(&f_small, 160, 90, 450).is_settled);

        // 尺寸变化即使画面颜色相同也必须视为失去基线
        let resized = diff.update(&f_large, 320, 180, 500);
        assert!(!resized.is_settled);
        assert_eq!(resized.still_for_ms, 0);
        assert_eq!(resized.changed_ratio, 1.0);

        // 重新落定后手动 reset，同样清空基线
        diff.update(&f_large, 320, 180, 600);
        assert!(diff.update(&f_large, 320, 180, 950).is_settled);

        diff.reset();
        let after_reset = diff.update(&f_large, 320, 180, 1_000);
        assert!(!after_reset.is_settled);
        assert_eq!(after_reset.still_for_ms, 0);
        assert_eq!(after_reset.changed_ratio, 1.0);
    }
}
