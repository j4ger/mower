//! 结算页星级确定性像素探针（`SettlementStarProbe`，MIT-clean）。
//!
//! 为什么不单靠 1 Hz 延迟 HUD OCR 判定 3★：
//! - 尾波在最后一秒漏怪时，顶栏生命 OCR 可能在跳进结算动画前尚未完成 2 帧防抖，易把 2★ 误判为 3★；
//! - 本模块直接在 `battle_result_win` / `practice_result_win` 结算页的 3 星徽标区域做亮金/亮白像素占比
//!   与暗色底带双校验，并与 `estimator.confirmed_leaks == 0` 联合构成双确认门控；
//! - 全部 ROI 严格锚定在 Unity `CanvasScaler(Expand, 16:9)` 居中参考视口内，自动兼容 16:9 / 20:9 / 21.8:9
//!   与带黑边/挖孔帧，采样过程零堆分配、严格越界免疫。

use serde::{Deserialize, Serialize};

use crate::combat::geometry::{detect_active_viewport, ScreenLayout};
use crate::combat::types::NormRect;

/// 结算页 3 颗评价星在居中 16:9 参考视口内的标准采样框（从左至右依次对应第 1/2/3 星）。
pub const SETTLEMENT_STAR_BOXES_VP: [NormRect; 3] = [
    NormRect {
        x0: 0.175,
        y0: 0.375,
        x1: 0.235,
        y1: 0.465,
    },
    NormRect {
        x0: 0.245,
        y0: 0.375,
        x1: 0.305,
        y1: 0.465,
    },
    NormRect {
        x0: 0.315,
        y0: 0.375,
        x1: 0.375,
        y1: 0.465,
    },
];

/// 单颗星点亮判定得分阈值（归一化亮金/亮白像素覆盖度 `>= 0.50`）。
const STAR_LIT_SCORE_THRESHOLD: f32 = 0.50;
/// 结算页暗色丝带外环背景判定阈值（防止全白闪屏误判为 3★）。
const DARK_BACKING_MIN_RATIO: f32 = 0.25;
/// 亮星像素占星框面积的饱和基准（满星五角星约占外接矩形 22%~55%）。
const STAR_BRIGHT_SATURATION_RATIO: f32 = 0.22;

/// 结算页星级探针结果。
#[derive(uniffi::Record, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SettlementStarResult {
    /// 识别到的连续点亮星数（`0..=3`；异常帧或非单调误检 Fail-Closed 返回 `0`）。
    pub stars: u8,
    /// 综合置信度 `[0.0, 1.0]`。
    pub confidence: f32,
    /// 左/中/右三颗星各自的归一化亮星得分（长度固定为 3）。
    pub star_scores: Vec<f32>,
}

/// 在紧密排列 RGBA 帧上执行确定性结算页星级探测（安全免疫空缓冲、短缓冲与零宽高）。
pub fn probe_settlement_stars(rgba: &[u8], width: u32, height: u32) -> SettlementStarResult {
    let stride = (width as usize).saturating_mul(4);
    probe_settlement_stars_with_stride(rgba, width, height, stride)
}

/// 支持自定义 `stride_bytes`（直接对齐 Android `Image.Plane.rowStride`）的确定性结算页星级探测。
pub fn probe_settlement_stars_with_stride(
    rgba: &[u8],
    width: u32,
    height: u32,
    stride_bytes: usize,
) -> SettlementStarResult {
    let empty = || SettlementStarResult {
        stars: 0,
        confidence: 0.0,
        star_scores: vec![0.0, 0.0, 0.0],
    };

    if width == 0 || height == 0 {
        return empty();
    }
    let Some(row_bytes) = (width as usize).checked_mul(4) else {
        return empty();
    };
    let stride = if stride_bytes == 0 {
        row_bytes
    } else {
        stride_bytes
    };
    if stride < row_bytes {
        return empty();
    }
    let Some(min_required) = (height as usize - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return empty();
    };
    if rgba.len() < min_required {
        return empty();
    }

    let (ax, ay, aw, ah) = detect_active_viewport(rgba, width, height, stride);
    let Ok(layout) = ScreenLayout::with_active_rect(width, height, ax, ay, aw, ah) else {
        return empty();
    };

    let mut scores = [0.0f32; 3];
    let mut backing_ok = [false; 3];
    let mut lit = [false; 3];

    for (i, vp_box) in SETTLEMENT_STAR_BOXES_VP.iter().enumerate() {
        let (bright_ratio, ring_dark_ratio) =
            sample_star_and_backing(rgba, width, height, stride, &layout, *vp_box);
        let has_dark_backing = ring_dark_ratio >= DARK_BACKING_MIN_RATIO;
        backing_ok[i] = has_dark_backing;
        if has_dark_backing {
            let s = (bright_ratio / STAR_BRIGHT_SATURATION_RATIO).clamp(0.0, 1.0);
            scores[i] = s;
            lit[i] = s >= STAR_LIT_SCORE_THRESHOLD;
        } else {
            scores[i] = 0.0;
            lit[i] = false;
        }
    }

    // 所有 3 颗星必须具有合法暗色结算丝带背板，否则（如全白闪屏或非结算亮场景）Fail-Closed 归零
    if !backing_ok.iter().all(|&ok| ok) {
        return SettlementStarResult {
            stars: 0,
            confidence: 0.0,
            star_scores: scores.to_vec(),
        };
    }

    // 明日方舟结算星数严格按左→右单调点亮（1★=左、2★=左中、3★=全亮）；
    // 若出现右侧单独反光亮起而左侧未亮，宁可 Fail-Closed 返回 0★ 也不误报高星。
    let stars = match lit {
        [false, false, false] => 0u8,
        [true, false, false] => 1u8,
        [true, true, false] => 2u8,
        [true, true, true] => 3u8,
        _ => {
            return SettlementStarResult {
                stars: 0,
                confidence: 0.0,
                star_scores: scores.to_vec(),
            };
        }
    };

    // 置信度由三颗星相对点亮阈值 `0.50` 的平均决策裕度决定（全明或全暗清晰分离时趋近 1.0）
    let mut margin_sum = 0.0f32;
    for &s in &scores {
        margin_sum += ((s - STAR_LIT_SCORE_THRESHOLD).abs() * 2.0).clamp(0.0, 1.0);
    }
    let confidence = (margin_sum / 3.0).clamp(0.0, 1.0);

    SettlementStarResult {
        stars,
        confidence,
        star_scores: scores.to_vec(),
    }
}

/// UniFFI 导出的结算页星级探测入口（接收原始 RGBA 字节与行步长，0 表示紧密排列）。
#[uniffi::export]
pub fn combat_probe_settlement_stars(
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    stride_bytes: u32,
) -> SettlementStarResult {
    probe_settlement_stars_with_stride(&rgba, width, height, stride_bytes as usize)
}

/// 零堆分配采样单颗星框内的亮金/亮白像素占比，以及星框外围 16:9 丝带背板的暗色像素占比。
fn sample_star_and_backing(
    rgba: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    layout: &ScreenLayout,
    vp_box: NormRect,
) -> (f32, f32) {
    let sw = width as usize;
    let sh = height as usize;

    // 1) 星框内 12×12 密集网格采样亮金 / 亮白星体像素
    let (nx0, ny0) = layout.viewport_to_norm(vp_box.x0, vp_box.y0);
    let (nx1, ny1) = layout.viewport_to_norm(vp_box.x1, vp_box.y1);
    let x0 = ((nx0.clamp(0.0, 1.0) * width as f32).floor() as usize).min(sw.saturating_sub(1));
    let y0 = ((ny0.clamp(0.0, 1.0) * height as f32).floor() as usize).min(sh.saturating_sub(1));
    let x1 = ((nx1.clamp(0.0, 1.0) * width as f32).ceil() as usize).clamp(x0 + 1, sw);
    let y1 = ((ny1.clamp(0.0, 1.0) * height as f32).ceil() as usize).clamp(y0 + 1, sh);

    const GRID_N: usize = 12;
    let span_x = x1 - x0;
    let span_y = y1 - y0;
    let mut bright_hits = 0u32;
    let mut total = 0u32;
    for iy in 0..GRID_N {
        let py = (y0 + (iy * span_y + span_y / 2) / GRID_N).min(y1 - 1);
        let row_off = py * stride;
        for ix in 0..GRID_N {
            let px = (x0 + (ix * span_x + span_x / 2) / GRID_N).min(x1 - 1);
            let off = row_off + px * 4;
            let r = rgba[off] as f32 / 255.0;
            let g = rgba[off + 1] as f32 / 255.0;
            let b = rgba[off + 2] as f32 / 255.0;
            if is_lit_star_pixel(r, g, b) {
                bright_hits += 1;
            }
            total += 1;
        }
    }
    let bright_ratio = if total > 0 {
        bright_hits as f32 / total as f32
    } else {
        0.0
    };

    // 2) 在星框外扩 0.014（16:9 视口坐标）的四条边框上采样暗色丝带背板占比，免疫全白闪屏误检
    let pad_x = 0.010f32;
    let pad_y = 0.018f32;
    let (ox0, oy0) = layout.viewport_to_norm((vp_box.x0 - pad_x).max(0.0), (vp_box.y0 - pad_y).max(0.0));
    let (ox1, oy1) = layout.viewport_to_norm((vp_box.x1 + pad_x).min(1.0), (vp_box.y1 + pad_y).min(1.0));
    let bx0 = ((ox0.clamp(0.0, 1.0) * width as f32).floor() as usize).min(sw.saturating_sub(1));
    let by0 = ((oy0.clamp(0.0, 1.0) * height as f32).floor() as usize).min(sh.saturating_sub(1));
    let bx1 = ((ox1.clamp(0.0, 1.0) * width as f32).ceil() as usize).clamp(bx0 + 1, sw);
    let by1 = ((oy1.clamp(0.0, 1.0) * height as f32).ceil() as usize).clamp(by0 + 1, sh);

    const RING_N: usize = 8;
    let bspan_x = bx1 - bx0;
    let bspan_y = by1 - by0;
    let mut dark_hits = 0u32;
    let mut ring_total = 0u32;
    let mut check_dark = |px: usize, py: usize| {
        let off = py * stride + px * 4;
        let luma = (0.299 * rgba[off] as f32
            + 0.587 * rgba[off + 1] as f32
            + 0.114 * rgba[off + 2] as f32)
            / 255.0;
        if luma <= 0.38 {
            dark_hits += 1;
        }
        ring_total += 1;
    };
    for i in 0..RING_N {
        let px = (bx0 + (i * bspan_x + bspan_x / 2) / RING_N).min(bx1 - 1);
        check_dark(px, by0);
        check_dark(px, by1 - 1);
        let py = (by0 + (i * bspan_y + bspan_y / 2) / RING_N).min(by1 - 1);
        check_dark(bx0, py);
        check_dark(bx1 - 1, py);
    }
    let ring_dark_ratio = if ring_total > 0 {
        dark_hits as f32 / ring_total as f32
    } else {
        0.0
    };

    (bright_ratio, ring_dark_ratio)
}

/// 判定单个像素是否属于点亮的结算徽标星（亮金色或高亮度纯白/米白星体，排除中灰暗星槽）。
#[inline]
fn is_lit_star_pixel(r: f32, g: f32, b: f32) -> bool {
    let luma = 0.299 * r + 0.587 * g + 0.114 * b;
    if luma < 0.72 {
        return false;
    }
    let cmax = r.max(g).max(b);
    let cmin = r.min(g).min(b);
    let is_gold = r >= 0.78 && g >= 0.62 && r >= b + 0.12;
    let is_bright_white = r >= 0.80 && g >= 0.80 && b >= 0.75 && (cmax - cmin) <= 0.22;
    is_gold || is_bright_white
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paint_star_frame(w: u32, h: u32, lit_mask: [bool; 3], gold: bool) -> Vec<u8> {
        let stride = (w as usize) * 4;
        // 暗炭色结算背景（非纯黑以保留 detect_active_viewport 整帧视口）
        let mut buf = vec![0u8; stride * (h as usize)];
        for px in buf.chunks_exact_mut(4) {
            px.copy_from_slice(&[24, 26, 32, 255]);
        }
        let layout = ScreenLayout::new(w, h).unwrap();
        let lit_rgba = if gold {
            [248u8, 206, 72, 255]
        } else {
            [245u8, 245, 242, 255]
        };
        let dim_rgba = [68u8, 70, 78, 255];

        for (i, vp_box) in SETTLEMENT_STAR_BOXES_VP.iter().enumerate() {
            let (nx0, ny0) = layout.viewport_to_norm(vp_box.x0, vp_box.y0);
            let (nx1, ny1) = layout.viewport_to_norm(vp_box.x1, vp_box.y1);
            let x0 = (nx0 * w as f32).floor() as usize;
            let y0 = (ny0 * h as f32).floor() as usize;
            let x1 = (nx1 * w as f32).ceil() as usize;
            let y1 = (ny1 * h as f32).ceil() as usize;
            // 绘制居中的菱形/星体区域（占外接框 ~50% 面积）
            let cx = (x0 + x1) as f32 * 0.5;
            let cy = (y0 + y1) as f32 * 0.5;
            let rx = ((x1 - x0) as f32 * 0.42).max(1.0);
            let ry = ((y1 - y0) as f32 * 0.42).max(1.0);
            let col = if lit_mask[i] { lit_rgba } else { dim_rgba };
            for py in y0..y1.min(h as usize) {
                let row = py * stride;
                for px in x0..x1.min(w as usize) {
                    let dx = ((px as f32 + 0.5) - cx).abs() / rx;
                    let dy = ((py as f32 + 0.5) - cy).abs() / ry;
                    if dx + dy <= 1.0 {
                        let off = row + px * 4;
                        buf[off..off + 4].copy_from_slice(&col);
                    }
                }
            }
        }
        buf
    }

    #[test]
    fn settlement_star_probe_distinguishes_0_1_2_3_stars_across_aspect_ratios() {
        for &(w, h) in &[(1280u32, 720u32), (2400u32, 1080u32)] {
            for (expected, mask) in [
                (0u8, [false, false, false]),
                (1u8, [true, false, false]),
                (2u8, [true, true, false]),
                (3u8, [true, true, true]),
            ] {
                let f_gold = paint_star_frame(w, h, mask, true);
                let res_gold = probe_settlement_stars(&f_gold, w, h);
                assert_eq!(
                    res_gold.stars, expected,
                    "gold {w}x{h} expected {expected} stars, got {res_gold:?}"
                );
                assert!(
                    res_gold.confidence >= 0.85,
                    "gold {w}x{h} expected high confidence, got {}",
                    res_gold.confidence
                );
                assert_eq!(res_gold.star_scores.len(), 3);

                let f_white = paint_star_frame(w, h, mask, false);
                let res_white = probe_settlement_stars(&f_white, w, h);
                assert_eq!(
                    res_white.stars, expected,
                    "white {w}x{h} expected {expected} stars, got {res_white:?}"
                );
            }
        }
    }

    #[test]
    fn settlement_star_probe_rejects_white_flash_non_monotonic_and_bad_buffers() {
        // 1) 空/短/零尺寸缓冲必须安全返回 0★ 零置信度
        let r_empty = probe_settlement_stars(&[], 1280, 720);
        assert_eq!(r_empty.stars, 0);
        assert_eq!(r_empty.confidence, 0.0);

        let r_zero = probe_settlement_stars(&[255; 16], 0, 720);
        assert_eq!(r_zero.stars, 0);
        assert_eq!(r_zero.confidence, 0.0);

        let r_short = probe_settlement_stars(&[255; 100], 640, 360);
        assert_eq!(r_short.stars, 0);
        assert_eq!(r_short.confidence, 0.0);

        // 2) 全白过场闪屏无暗色背板，必须 Fail-Closed 返回 0★
        let white_flash = vec![255u8; 640 * 360 * 4];
        let r_flash = probe_settlement_stars(&white_flash, 640, 360);
        assert_eq!(r_flash.stars, 0);
        assert_eq!(r_flash.confidence, 0.0);

        // 3) 非单调亮点（例如仅第 3 颗星区域出现反光）必须 Fail-Closed 返回 0★
        let non_mono = paint_star_frame(1280, 720, [false, false, true], true);
        let r_non_mono = probe_settlement_stars(&non_mono, 1280, 720);
        assert_eq!(r_non_mono.stars, 0);
        assert_eq!(r_non_mono.confidence, 0.0);
    }
}
