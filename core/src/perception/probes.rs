//! 零分配/亚毫秒局部小控件视觉探针（`LocalProbes` 提取器）。
//!
//! 为什么在 `UiEncoder`（全屏宏观分类）与 `PP-OCRv4`（异步文字识别）之外独立设立局部探针：
//! - 64×36 帧差分与 224×224 视觉编码器对 15–30px 的小勾选框、待办铃铛底色、疲劳角标红点天然不敏感；
//! - `ctx.tap_inplace_verified` 严禁依赖全屏 `!is_settled` 验证 toggle 点击，必须用同步、确定性、
//!   零堆分配的局部像素观测器（耗时 < 0.5ms）直接回填纯值 `LocalProbes`，且绝不向 `WorldState` 泄漏像素缓冲。

use crate::engine::world::LocalProbes;
use crate::types::Pos;

/// `stage_detail` 右下角「代理指挥」整条按钮的稳定点击坐标（偏左避开右侧边界，命中面积大且跨宽高比稳定）。
pub const STAGE_PROXY_CHECKBOX_POS: Pos = Pos::Rel {
    anchor: "rb",
    dx: -220,
    dy: -175,
};

/// `stage_detail` 代理指挥左侧勾选小方块中心坐标（实机 20:9 挖孔 `frames/20x9_hole/000101.png` 标定）。
pub const STAGE_PROXY_MARK_POS: Pos = Pos::Rel {
    anchor: "rb",
    dx: -305,
    dy: -175,
};

/// `base_overview` 右上角待办铃铛按钮中心坐标。
pub const BASE_BELL_POS: Pos = Pos::Rel {
    anchor: "rt",
    dx: -95,
    dy: 140,
};

/// `base_overview` 左上角「进驻总览」橙红疲劳角标中心坐标。
pub const BASE_ASSIGN_ALERT_POS: Pos = Pos::Rel {
    anchor: "lt",
    dx: 350,
    dy: 112,
};

/// 代理指挥暗灰框体占空比下限：低于此值判定为无框体（例如未解锁代理的 `0-5` 关），返回 `None`。
const PROXY_BAR_DARK_GRAY_MIN_RATIO: f32 = 0.45;
/// 代理指挥勾选框内高亮白/青像素占比下限：达到此值判定已勾选 `Some(true)`，否则 `Some(false)`。
const PROXY_CHECK_BRIGHT_MIN_RATIO: f32 = 0.25;
/// 基建待办铃铛青蓝底色像素占比下限。
const BASE_BELL_CYAN_MIN_RATIO: f32 = 0.18;
/// 基建进驻总览橙红菱形角标像素占比下限。
const BASE_ALERT_ORANGE_MIN_RATIO: f32 = 0.06;
/// 低心情扫描最多跟踪的独立卡片槽位数（固定栈数组，零堆分配）。
const MAX_LOW_MOOD_CARDS: usize = 32;

/// 从当帧 RGBA 缓冲中提取当前稳定屏对应的局部小控件探针。
///
/// 安全保证：
/// - 宽高为 0、缓冲长度不足或乘积溢出时立即返回 `LocalProbes::default()`，绝不 panic；
/// - 全程零堆分配，仅按 `stable_screen` 扫描对应小块 ROI，主循环耗时控制在亚毫秒级。
pub fn extract_local_probes(
    rgba: &[u8],
    w: u32,
    h: u32,
    stable_screen: Option<&str>,
) -> LocalProbes {
    if w == 0 || h == 0 {
        return LocalProbes::default();
    }
    let Some(expected_len) = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(4))
    else {
        return LocalProbes::default();
    };
    if rgba.len() < expected_len {
        return LocalProbes::default();
    }

    let Some(screen) = stable_screen else {
        return LocalProbes::default();
    };

    match screen {
        "stage_detail" => LocalProbes {
            proxy_auto_checked: probe_stage_proxy_checkbox(rgba, w, h),
            ..Default::default()
        },
        "base_overview" => LocalProbes {
            base_bell_active: Some(probe_base_bell_active(rgba, w, h)),
            base_assign_alert: Some(probe_base_assign_alert(rgba, w, h)),
            ..Default::default()
        },
        "base_assign_overview" | "base_room_assign" => LocalProbes {
            low_mood_count: probe_low_mood_count(rgba, w, h),
            ..Default::default()
        },
        _ => LocalProbes::default(),
    }
}

/// Unity `CanvasScaler(Expand, 16:9)` 短边参考尺度 `s`（与 `Pos::Rel::resolve` 保持严格一致）。
#[inline]
fn unity_scale(w: u32, h: u32) -> f64 {
    if w > h {
        (h as f64).min(w as f64 * 9.0 / 16.0)
    } else {
        w.min(h) as f64
    }
}

/// 将 `Pos` 解算为当前帧像素中心坐标 `(cx, cy)`。
#[inline]
fn resolve_px(pos: Pos, w: u32, h: u32) -> (f64, f64) {
    let (nx, ny) = pos.resolve(w, h);
    (nx * w as f64, ny * h as f64)
}

/// 将浮点矩形裁剪为帧内有效像素范围 `[x0, x1) × [y0, y1)`。
#[inline]
fn clamp_rect(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    w: u32,
    h: u32,
) -> Option<(usize, usize, usize, usize)> {
    let ix0 = x0.floor().clamp(0.0, w as f64) as usize;
    let iy0 = y0.floor().clamp(0.0, h as f64) as usize;
    let ix1 = x1.ceil().clamp(0.0, w as f64) as usize;
    let iy1 = y1.ceil().clamp(0.0, h as f64) as usize;
    if ix0 >= ix1 || iy0 >= iy1 {
        return None;
    }
    Some((ix0, iy0, ix1, iy1))
}

/// 统计指定像素矩形内满足谓词 `pred(r, g, b)` 的像素占比（零分配）。
#[inline]
fn rect_pixel_ratio(
    rgba: &[u8],
    w: u32,
    rect: (usize, usize, usize, usize),
    step: usize,
    mut pred: impl FnMut(u8, u8, u8) -> bool,
) -> f32 {
    let (x0, y0, x1, y1) = rect;
    let stride = w as usize;
    let step = step.max(1);
    let mut matched = 0u32;
    let mut total = 0u32;
    let mut y = y0;
    while y < y1 {
        let row_base = y * stride;
        let mut x = x0;
        while x < x1 {
            let idx = (row_base + x) * 4;
            if pred(rgba[idx], rgba[idx + 1], rgba[idx + 2]) {
                matched += 1;
            }
            total += 1;
            x += step;
        }
        y += step;
    }
    if total == 0 {
        0.0
    } else {
        matched as f32 / total as f32
    }
}

/// 判断像素是否为「代理指挥」条暗灰框体底色（排除纯黑空帧、高亮背景与高饱和彩图）。
#[inline]
fn is_proxy_bar_dark_gray(r: u8, g: u8, b: u8) -> bool {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    min_c >= 16 && max_c <= 115 && (max_c - min_c) <= 35
}

/// 判断像素是否为代理勾选框内高亮白/青填充（勾选态特征）。
#[inline]
fn is_proxy_check_bright(r: u8, g: u8, b: u8) -> bool {
    let bright_white = r >= 180 && g >= 180 && b >= 180;
    let bright_cyan = b >= 165 && g >= 165 && b >= r.saturating_add(30);
    bright_white || bright_cyan
}

/// 检测 `stage_detail` 右下角「代理指挥」勾选框状态：
/// 1. 先检查勾选框右侧暗灰框体（外框宽 `220/1000 * s`、高 `64/1000 * s` 的主体区），
///    若无暗灰框体（例如未解锁代理的 `0-5` 关）返回 `None`；
/// 2. 存在框体时，对勾选小方块中心 `dx: -305, dy: -175` 半径 `14/1000 * s` 内统计高亮白/青占比。
fn probe_stage_proxy_checkbox(rgba: &[u8], w: u32, h: u32) -> Option<bool> {
    let s = unity_scale(w, h);
    let (mark_cx, mark_cy) = resolve_px(STAGE_PROXY_MARK_POS, w, h);

    // 外框总宽 220/1000 * s（dx ≈ -320 .. -100）、总高 64/1000 * s（dy ≈ -207 .. -143）；
    // 先检查小方块右侧「代理指挥」条（dx ≈ -285 .. -100，宽 185/1000 * s，高 64/1000 * s）是否存在暗灰框体。
    let bar_x0 = mark_cx + 0.020 * s;
    let bar_x1 = mark_cx + 0.205 * s;
    let bar_half_h = 0.032 * s;
    let bar_rect = clamp_rect(
        bar_x0,
        mark_cy - bar_half_h,
        bar_x1,
        mark_cy + bar_half_h,
        w,
        h,
    )?;

    let bar_step = ((s / 540.0) as usize).max(1);
    let dark_ratio = rect_pixel_ratio(rgba, w, bar_rect, bar_step, is_proxy_bar_dark_gray);
    if dark_ratio < PROXY_BAR_DARK_GRAY_MIN_RATIO {
        return None;
    }

    // 勾选小方块：半径 14/1000 * s，逐像素精确统计高亮白/青占比。
    let mark_r = (0.014 * s).max(1.0);
    let mark_rect = clamp_rect(
        mark_cx - mark_r,
        mark_cy - mark_r,
        mark_cx + mark_r,
        mark_cy + mark_r,
        w,
        h,
    )?;
    let bright_ratio = rect_pixel_ratio(rgba, w, mark_rect, 1, is_proxy_check_bright);
    Some(bright_ratio >= PROXY_CHECK_BRIGHT_MIN_RATIO)
}

/// 检测 `base_overview` 右上角待办铃铛是否处于青蓝高亮态。
fn probe_base_bell_active(rgba: &[u8], w: u32, h: u32) -> bool {
    let s = unity_scale(w, h);
    let (cx, cy) = resolve_px(BASE_BELL_POS, w, h);
    let r = (0.026 * s).max(2.0);
    let Some(rect) = clamp_rect(cx - r, cy - r, cx + r, cy + r, w, h) else {
        return false;
    };
    let step = ((s / 540.0) as usize).max(1);
    let cyan_ratio = rect_pixel_ratio(rgba, w, rect, step, |r, g, b| {
        b > 160 && g > 120 && b > r.saturating_add(40)
    });
    cyan_ratio >= BASE_BELL_CYAN_MIN_RATIO
}

/// 检测 `base_overview` 左上角「进驻总览」是否存在橙红疲劳提示菱形角标。
fn probe_base_assign_alert(rgba: &[u8], w: u32, h: u32) -> bool {
    let s = unity_scale(w, h);
    let (cx, cy) = resolve_px(BASE_ASSIGN_ALERT_POS, w, h);
    let r = (0.018 * s).max(2.0);
    let Some(rect) = clamp_rect(cx - r, cy - r, cx + r, cy + r, w, h) else {
        return false;
    };
    let orange_ratio = rect_pixel_ratio(rgba, w, rect, 1, |r, g, b| {
        r > 180 && g > 60 && g < 160 && b < 80
    });
    orange_ratio >= BASE_ALERT_ORANGE_MIN_RATIO
}

/// 扫描 `base_assign_overview` / `base_room_assign` 列表区干员卡片心情条槽位，
/// 统计出现低心情红/橙色段（`r > 180 && g < 110 && b < 90`）的独立卡片数。
///
/// 为什么采用扫描线水平游程 + 固定栈数组聚类而非按固定格子切分：
/// - `base_assign_overview`（房内 5 联卡）与 `base_room_assign`（双排大卡）卡槽位置不同且随滚动偏移；
/// - 水平游程过滤掉单像素噪点，再按卡片级 `(x_center, y_last)` 容差把同一条心情条的相邻扫描线归并为 1 张卡，
///   既跨布局通用又全程零堆分配。
fn probe_low_mood_count(rgba: &[u8], w: u32, h: u32) -> u8 {
    let s = unity_scale(w, h);
    let Some((x0, y0, x1, y1)) = clamp_rect(
        w as f64 * 0.18,
        h as f64 * 0.14,
        w as f64 * 0.96,
        h as f64 * 0.94,
        w,
        h,
    ) else {
        return 0;
    };

    let stride = w as usize;
    let dx = (w as usize / 320).max(1);
    let dy = (h as usize / 360).max(1);
    let min_bar_w = ((0.015 * s).round() as usize).max(4);
    let merge_x = ((0.055 * s).round() as usize).max(12);
    let merge_y = ((0.045 * s).round() as usize).max(10);

    // 固定栈数组记录已发现的低心情条聚类：(x_center, y_last)
    let mut clusters: [(usize, usize); MAX_LOW_MOOD_CARDS] = [(0, 0); MAX_LOW_MOOD_CARDS];
    let mut cluster_count: usize = 0;

    let mut y = y0;
    while y < y1 {
        let row_base = y * stride;
        let mut run_start: Option<usize> = None;
        let mut run_end: usize = 0;

        let mut x = x0;
        while x < x1 {
            let idx = (row_base + x) * 4;
            let is_low_mood = rgba[idx] > 180 && rgba[idx + 1] < 110 && rgba[idx + 2] < 90;
            if is_low_mood {
                if run_start.is_none() {
                    run_start = Some(x);
                }
                run_end = x + dx;
            } else if let Some(rs) = run_start.take() {
                if run_end.saturating_sub(rs) >= min_bar_w {
                    record_mood_cluster(
                        &mut clusters,
                        &mut cluster_count,
                        (rs + run_end) / 2,
                        y,
                        merge_x,
                        merge_y,
                    );
                }
            }
            x += dx;
        }
        if let Some(rs) = run_start.take() {
            if run_end.saturating_sub(rs) >= min_bar_w {
                record_mood_cluster(
                    &mut clusters,
                    &mut cluster_count,
                    (rs + run_end) / 2,
                    y,
                    merge_x,
                    merge_y,
                );
            }
        }
        y += dy;
    }

    cluster_count.min(u8::MAX as usize) as u8
}

#[inline]
fn record_mood_cluster(
    clusters: &mut [(usize, usize); MAX_LOW_MOOD_CARDS],
    count: &mut usize,
    cx: usize,
    y: usize,
    merge_x: usize,
    merge_y: usize,
) {
    for slot in clusters.iter_mut().take(*count) {
        if slot.0.abs_diff(cx) <= merge_x && y.saturating_sub(slot.1) <= merge_y {
            slot.1 = y;
            return;
        }
    }
    if *count < MAX_LOW_MOOD_CARDS {
        clusters[*count] = (cx, y);
        *count += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank_rgba(w: u32, h: u32, color: [u8; 4]) -> Vec<u8> {
        let mut buf = vec![0u8; (w as usize) * (h as usize) * 4];
        for px in buf.chunks_exact_mut(4) {
            px.copy_from_slice(&color);
        }
        buf
    }

    fn fill_rect(
        buf: &mut [u8],
        w: u32,
        h: u32,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        color: [u8; 4],
    ) {
        let ix0 = x0.clamp(0, w as i32) as usize;
        let iy0 = y0.clamp(0, h as i32) as usize;
        let ix1 = x1.clamp(0, w as i32) as usize;
        let iy1 = y1.clamp(0, h as i32) as usize;
        for y in iy0..iy1 {
            for x in ix0..ix1 {
                let idx = (y * w as usize + x) * 4;
                buf[idx..idx + 4].copy_from_slice(&color);
            }
        }
    }

    #[test]
    fn invalid_buffers_never_panic_and_return_default() {
        assert_eq!(
            extract_local_probes(&[], 0, 0, Some("stage_detail")),
            LocalProbes::default()
        );
        assert_eq!(
            extract_local_probes(&[255; 16], 1920, 1080, Some("stage_detail")),
            LocalProbes::default()
        );
        assert_eq!(
            extract_local_probes(&[255; 64], u32::MAX, u32::MAX, Some("base_overview")),
            LocalProbes::default()
        );
        // 未知屏名或 None 直接返回默认
        let frame = blank_rgba(640, 360, [48, 48, 48, 255]);
        assert_eq!(
            extract_local_probes(&frame, 640, 360, None),
            LocalProbes::default()
        );
        assert_eq!(
            extract_local_probes(&frame, 640, 360, Some("home")),
            LocalProbes::default()
        );
    }

    #[test]
    fn stage_proxy_probe_distinguishes_absent_unchecked_and_checked() {
        let (w, h) = (2400u32, 1080u32);
        let s = unity_scale(w, h);
        let (mcx, mcy) = resolve_px(STAGE_PROXY_MARK_POS, w, h);

        // 1) 未解锁代理（例如 0-5）：右侧为浅色/彩色背景，无暗灰框体 → None
        let unlocked = blank_rgba(w, h, [215, 220, 225, 255]);
        let p_none = extract_local_probes(&unlocked, w, h, Some("stage_detail"));
        assert_eq!(p_none.proxy_auto_checked, None);

        // 2) 已解锁但未勾选：绘制外框暗灰框体 + 勾选框仅细暗灰边 → Some(false)
        let mut unchecked = blank_rgba(w, h, [215, 220, 225, 255]);
        fill_rect(
            &mut unchecked,
            w,
            h,
            (mcx - 0.018 * s) as i32,
            (mcy - 0.032 * s) as i32,
            (mcx + 0.205 * s) as i32,
            (mcy + 0.032 * s) as i32,
            [48, 50, 52, 255],
        );
        // 模拟细灰边框（仅 1px 浅灰线，内部仍为暗灰）
        let mr = (0.014 * s) as i32;
        fill_rect(
            &mut unchecked,
            w,
            h,
            mcx as i32 - mr,
            mcy as i32 - mr,
            mcx as i32 + mr,
            mcy as i32 - mr + 1,
            [160, 160, 160, 255],
        );
        let p_false = extract_local_probes(&unchecked, w, h, Some("stage_detail"));
        assert_eq!(p_false.proxy_auto_checked, Some(false));

        // 3) 已勾选：勾选小方块内填充高亮白/青色 → Some(true)
        let mut checked = unchecked.clone();
        fill_rect(
            &mut checked,
            w,
            h,
            mcx as i32 - (mr * 2 / 3),
            mcy as i32 - (mr * 2 / 3),
            mcx as i32 + (mr * 2 / 3),
            mcy as i32 + (mr * 2 / 3),
            [235, 245, 250, 255],
        );
        let p_true = extract_local_probes(&checked, w, h, Some("stage_detail"));
        assert_eq!(p_true.proxy_auto_checked, Some(true));

        // 核对点击坐标位于外框右侧按钮内部，安全且在 [0, 1] 内
        let (tap_x, tap_y) = STAGE_PROXY_CHECKBOX_POS.resolve(w, h);
        assert!(tap_x > 0.7 && tap_x < 0.99 && tap_y > 0.7 && tap_y < 0.95);
    }

    #[test]
    fn base_overview_probes_detect_cyan_bell_and_orange_assign_alert() {
        let (w, h) = (1920u32, 1080u32);
        let s = unity_scale(w, h);

        // 全暗背景：铃铛与疲劳角标均应为 Some(false)
        let mut frame = blank_rgba(w, h, [32, 34, 38, 255]);
        let idle = extract_local_probes(&frame, w, h, Some("base_overview"));
        assert_eq!(idle.base_bell_active, Some(false));
        assert_eq!(idle.base_assign_alert, Some(false));

        // 在右上铃铛处绘制饱和青蓝底色
        let (bcx, bcy) = resolve_px(BASE_BELL_POS, w, h);
        let br = (0.022 * s) as i32;
        fill_rect(
            &mut frame,
            w,
            h,
            bcx as i32 - br,
            bcy as i32 - br,
            bcx as i32 + br,
            bcy as i32 + br,
            [18, 168, 232, 255],
        );

        // 在左上进驻总览角标处绘制橙红菱形区域
        let (acx, acy) = resolve_px(BASE_ASSIGN_ALERT_POS, w, h);
        let ar = (0.010 * s) as i32;
        fill_rect(
            &mut frame,
            w,
            h,
            acx as i32 - ar,
            acy as i32 - ar,
            acx as i32 + ar,
            acy as i32 + ar,
            [232, 112, 28, 255],
        );

        let active = extract_local_probes(&frame, w, h, Some("base_overview"));
        assert_eq!(active.base_bell_active, Some(true));
        assert_eq!(active.base_assign_alert, Some(true));
    }

    #[test]
    fn low_mood_probe_counts_distinct_operator_cards_without_double_counting() {
        let (w, h) = (1920u32, 1080u32);
        let mut frame = blank_rgba(w, h, [40, 44, 50, 255]);

        // 绘制 2 张健康绿心情条（不应计入）
        fill_rect(&mut frame, w, h, 480, 320, 580, 330, [60, 210, 120, 255]);
        fill_rect(&mut frame, w, h, 720, 320, 820, 330, [60, 210, 120, 255]);

        // 绘制 3 张低心情红/橙色心情条（同排 2 张 + 下一排 1 张）
        fill_rect(&mut frame, w, h, 960, 320, 1050, 330, [225, 65, 40, 255]);
        fill_rect(&mut frame, w, h, 1220, 320, 1300, 330, [210, 88, 35, 255]);
        fill_rect(&mut frame, w, h, 960, 620, 1040, 630, [235, 55, 45, 255]);

        // 绘制 1 个极小 2px 红点噪点（不应误计入）
        fill_rect(&mut frame, w, h, 1500, 500, 1502, 502, [240, 40, 40, 255]);

        let p_assign = extract_local_probes(&frame, w, h, Some("base_assign_overview"));
        assert_eq!(p_assign.low_mood_count, 3);

        let p_room = extract_local_probes(&frame, w, h, Some("base_room_assign"));
        assert_eq!(p_room.low_mood_count, 3);
    }
}
