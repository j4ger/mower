//! PP-OCRv4_mobile 离线 ONNX 文本检测与识别模块。
//!
//! 为什么把预处理、连通域框提取、ONNX 推理与 CTC 解码全部留在 Rust：
//! - 遵守帧铁律：直接消费 ImageReader 原始 RGBA_8888 字节，不经过 Java Bitmap；
//! - 与 `ui_encoder` 共享同一个进程级 `ort::environment::Environment`（`load-dynamic`），
//!   Android 复用 AAR 内置 `libonnxruntime.so`，桌面端复用本机 `libonnxruntime.so`；
//! - `rec` 宽度严格对齐到 32 像素桶（[48, 320]，右侧补 0），避免动态 shape 导致 ORT 内存碎片；
//! - 通道序经 Python ORT 与 RapidOCR 逐框实测锁定为 **BGR**（PaddleOCR 官方训练/推理约定）：
//!   - `rec`: BGR + `(v / 255.0 - 0.5) / 0.5`
//!   - `det`: BGR + ImageNet `mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`

use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

/// `ch_PP-OCRv4_rec_mobile.onnx` 固定输入高度。
pub const REC_HEIGHT: usize = 48;
/// `rec` 宽度桶下界（避免极窄单字符图在 CNN 下采样后时间步退化为 0）。
pub const REC_WIDTH_MIN: usize = 48;
/// `rec` 宽度桶上界（对齐 PaddleOCR 默认 320，防止超长噪声框拉爆延迟与显存/内存）。
pub const REC_WIDTH_MAX: usize = 320;
/// `rec` 宽度桶步长。
pub const REC_WIDTH_STEP: usize = 32;
/// `det` 默认长边上限（960 在 2656×1220 真机帧上兼顾小字召回与移动端延迟）。
pub const DEFAULT_DET_MAX_SIDE: u32 = 960;

const DET_THRESH: f32 = 0.3;
const DET_BOX_THRESH: f32 = 0.5;
const DET_UNCLIP_RATIO: f32 = 1.6;
const DET_MIN_SIDE: usize = 3;
const DET_MAX_CANDIDATES: usize = 256;
const MIN_REC_SCORE: f32 = 0.5;

/// PaddleOCR `ch_PP-OCRv4_det` 训练/推理约定：BGR 通道序 + ImageNet 均值方差。
const DET_MEAN_BGR: [f32; 3] = [0.485, 0.456, 0.406];
const DET_STD_BGR: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(uniffi::Error, Debug)]
pub enum OcrError {
    InitFailed(String),
    ModelLoadFailed(String),
    InvalidFrame(String),
    InvalidRoi(String),
    InferenceFailed(String),
}

impl std::fmt::Display for OcrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OcrError::InitFailed(m) => write!(f, "ORT 初始化失败: {m}"),
            OcrError::ModelLoadFailed(m) => write!(f, "OCR 模型/词表加载失败: {m}"),
            OcrError::InvalidFrame(m) => write!(f, "无效帧数据: {m}"),
            OcrError::InvalidRoi(m) => write!(f, "无效 ROI 区域: {m}"),
            OcrError::InferenceFailed(m) => write!(f, "OCR 推理失败: {m}"),
        }
    }
}

/// 单行 `rec-only` 识别结果（例如理智 ROI 读字）。
#[derive(uniffi::Record, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrLine {
    pub text: String,
    pub score: f32,
    pub infer_ms: f32,
}

/// `det + rec` 检测并识别出的文本框（全部坐标归一化至 `[0.0, 1.0]`）。
#[derive(uniffi::Record, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrBox {
    pub text: String,
    pub score: f32,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub cx: f32,
    pub cy: f32,
}

impl OcrBox {
    /// 归一化边界框 `[x0, y0, x1, y1]`。
    pub fn bbox(&self) -> [f32; 4] {
        [self.x0, self.y0, self.x1, self.y1]
    }

    /// 归一化中心点 `(cx, cy)`，可直接用于 `Action::Tap`。
    pub fn center(&self) -> (f32, f32) {
        (self.cx, self.cy)
    }
}

#[derive(Deserialize)]
struct OcrMetaJson {
    model_version: String,
    files: OcrMetaFiles,
}

#[derive(Deserialize)]
struct OcrMetaFiles {
    det: OcrDetMeta,
    rec: OcrRecMeta,
    dict: OcrDictMeta,
}

#[derive(Deserialize)]
struct OcrDetMeta {
    filename: String,
    #[serde(default = "default_input_name")]
    input_name: String,
}

#[derive(Deserialize)]
struct OcrRecMeta {
    filename: String,
    #[serde(default = "default_input_name")]
    input_name: String,
    num_classes: usize,
}

#[derive(Deserialize)]
struct OcrDictMeta {
    filename: String,
    length: usize,
}

fn default_input_name() -> String {
    "x".to_string()
}

/// CTC 字符词表：index 0 固定为 CTC blank（空串），index `1..=N` 严格对应 `ppocr_keys_v1.txt` 第 `1..=N` 行。
#[derive(Clone, Debug)]
pub struct OcrDict {
    chars: Vec<String>,
}

impl OcrDict {
    /// 从 UTF-8 词表文件加载。
    ///
    /// 为什么不能用 `str::trim()`：PaddleOCR `use_space_char=True` 在词表最后一行存放单个空格
    /// `" "`（index 6624），只能剥离行尾 `\r`，必须原样保留空格字符。
    pub fn load(path: &Path) -> Result<Self, OcrError> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| OcrError::ModelLoadFailed(format!("读取词表 {}: {e}", path.display())))?;
        Self::from_str_table(&raw)
    }

    pub fn from_str_table(raw: &str) -> Result<Self, OcrError> {
        let mut lines: Vec<&str> = raw.split('\n').map(|l| l.trim_end_matches('\r')).collect();
        // 剥离文件末尾换行符产生的空尾元素，保留有效字符行（含空格行 `" "`）
        if matches!(lines.last(), Some(&"")) {
            lines.pop();
        }
        if lines.is_empty() {
            return Err(OcrError::ModelLoadFailed("词表为空".into()));
        }
        let mut chars = Vec::with_capacity(lines.len() + 1);
        chars.push(String::new()); // index 0 = CTC blank
        for line in lines {
            chars.push(line.to_string());
        }
        Ok(Self { chars })
    }

    /// 含 index 0（blank）在内的总类数，应等于 `rec` softmax 输出末维（PP-OCRv4 为 6625）。
    pub fn num_classes(&self) -> usize {
        self.chars.len()
    }

    /// 不含 blank 的有效字符条目数（PP-OCRv4 为 6624）。
    pub fn dict_len(&self) -> usize {
        self.chars.len().saturating_sub(1)
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<&str> {
        self.chars.get(idx).map(String::as_str)
    }
}

fn validate_rgba(rgba: &[u8], w: u32, h: u32) -> Result<(usize, usize), OcrError> {
    if w == 0 || h == 0 {
        return Err(OcrError::InvalidFrame("帧尺寸为 0".into()));
    }
    let sw = w as usize;
    let sh = h as usize;
    let expected = sw
        .checked_mul(sh)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| OcrError::InvalidFrame("帧尺寸溢出".into()))?;
    if rgba.len() != expected {
        return Err(OcrError::InvalidFrame(format!(
            "RGBA 字节数不匹配: expected={expected}, got={}",
            rgba.len()
        )));
    }
    Ok((sw, sh))
}

/// 将 `rec` 缩放后的原始像素宽度向上对齐到 32 像素桶（最小 48、最大 320）。
///
/// 为什么做桶量化：ORT CPU allocator 对每次变动的动态宽度都会重新分配/缓存临时 buffer；
/// 固定到至多 10 档宽度桶（48, 64, 96, ..., 320）可把内存碎片压到常数级。
pub fn align_rec_width_bucket(raw_w: usize) -> usize {
    if raw_w <= REC_WIDTH_MIN {
        REC_WIDTH_MIN
    } else {
        let aligned = raw_w.div_ceil(REC_WIDTH_STEP) * REC_WIDTH_STEP;
        aligned.clamp(REC_WIDTH_MIN, REC_WIDTH_MAX)
    }
}

/// 裁剪归一化 ROI `[x0, y0, x1, y1]` → 等比缩放到高 48px、宽对齐 32 像素桶（右侧补 0）→ BGR `(v/255 - 0.5)/0.5`。
pub fn preprocess_rec_roi_rgba(
    rgba: &[u8],
    w: u32,
    h: u32,
    roi: [f32; 4],
) -> Result<(Vec<f32>, usize), OcrError> {
    let (sw, sh) = validate_rgba(rgba, w, h)?;
    let [x0, y0, x1, y1] = roi;
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return Err(OcrError::InvalidRoi("ROI 包含非有限浮点数".into()));
    }
    let cx0 = x0.clamp(0.0, 1.0);
    let cy0 = y0.clamp(0.0, 1.0);
    let cx1 = x1.clamp(0.0, 1.0);
    let cy1 = y1.clamp(0.0, 1.0);
    if cx1 <= cx0 || cy1 <= cy0 {
        return Err(OcrError::InvalidRoi(format!(
            "ROI 退化或反向: [{x0}, {y0}, {x1}, {y1}]"
        )));
    }

    let px0 = ((cx0 * sw as f32).floor() as usize).min(sw - 1);
    let py0 = ((cy0 * sh as f32).floor() as usize).min(sh - 1);
    let px1 = ((cx1 * sw as f32).ceil() as usize).clamp(px0 + 1, sw);
    let py1 = ((cy1 * sh as f32).ceil() as usize).clamp(py0 + 1, sh);
    let crop_w = px1 - px0;
    let crop_h = py1 - py0;

    let raw_w = ((REC_HEIGHT as f32) * (crop_w as f32) / (crop_h as f32)).ceil() as usize;
    let bucket_w = align_rec_width_bucket(raw_w);
    let resized_w = raw_w.clamp(1, bucket_w);

    let plane = REC_HEIGHT * bucket_w;
    // 右侧 [resized_w..bucket_w] 保持 0.0，与 PaddleOCR / RapidOCR 补零规则一致
    let mut out = vec![0.0f32; 3 * plane];
    let scale_x = crop_w as f32 / resized_w as f32;
    let scale_y = crop_h as f32 / REC_HEIGHT as f32;
    // (v / 255.0 - 0.5) / 0.5 == v * (2.0 / 255.0) - 1.0
    let norm_mul = 2.0f32 / 255.0f32;

    for dy in 0..REC_HEIGHT {
        let fy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (crop_h - 1) as f32);
        let sy0 = fy.floor() as usize;
        let sy1 = (sy0 + 1).min(crop_h - 1);
        let wy = fy - sy0 as f32;
        let row0 = (py0 + sy0) * sw;
        let row1 = (py0 + sy1) * sw;
        let dst_row = dy * bucket_w;

        for dx in 0..resized_w {
            let fx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (crop_w - 1) as f32);
            let sx0 = fx.floor() as usize;
            let sx1 = (sx0 + 1).min(crop_w - 1);
            let wx = fx - sx0 as f32;

            let p00 = (row0 + px0 + sx0) * 4;
            let p01 = (row0 + px0 + sx1) * 4;
            let p10 = (row1 + px0 + sx0) * 4;
            let p11 = (row1 + px0 + sx1) * 4;

            let w00 = (1.0 - wx) * (1.0 - wy);
            let w01 = wx * (1.0 - wy);
            let w10 = (1.0 - wx) * wy;
            let w11 = wx * wy;

            // RGBA -> BGR：plane 0 = B (idx 2), plane 1 = G (idx 1), plane 2 = R (idx 0)
            let r = rgba[p00] as f32 * w00
                + rgba[p01] as f32 * w01
                + rgba[p10] as f32 * w10
                + rgba[p11] as f32 * w11;
            let g = rgba[p00 + 1] as f32 * w00
                + rgba[p01 + 1] as f32 * w01
                + rgba[p10 + 1] as f32 * w10
                + rgba[p11 + 1] as f32 * w11;
            let b = rgba[p00 + 2] as f32 * w00
                + rgba[p01 + 2] as f32 * w01
                + rgba[p10 + 2] as f32 * w10
                + rgba[p11 + 2] as f32 * w11;

            let idx = dst_row + dx;
            out[idx] = b * norm_mul - 1.0;
            out[plane + idx] = g * norm_mul - 1.0;
            out[2 * plane + idx] = r * norm_mul - 1.0;
        }
    }

    Ok((out, bucket_w))
}

/// DBNet `det` 预处理：长边缩至 `<= max_side` 且宽高均为 32 倍数 → BGR ImageNet mean/std 归一化。
pub fn preprocess_det_rgba(
    rgba: &[u8],
    w: u32,
    h: u32,
    max_side: u32,
) -> Result<(Vec<f32>, usize, usize), OcrError> {
    let (sw, sh) = validate_rgba(rgba, w, h)?;
    let limit = if max_side == 0 {
        DEFAULT_DET_MAX_SIDE
    } else {
        max_side.max(32)
    };
    let scale = (limit as f32 / sw.max(sh) as f32).min(1.0);
    let det_w = (((sw as f32 * scale) / 32.0).round() as usize * 32).max(32);
    let det_h = (((sh as f32 * scale) / 32.0).round() as usize * 32).max(32);

    let plane = det_w * det_h;
    let mut out = vec![0.0f32; 3 * plane];
    let scale_x = sw as f32 / det_w as f32;
    let scale_y = sh as f32 / det_h as f32;
    let inv255 = 1.0f32 / 255.0f32;

    for dy in 0..det_h {
        let fy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
        let sy0 = fy.floor() as usize;
        let sy1 = (sy0 + 1).min(sh - 1);
        let wy = fy - sy0 as f32;
        let row0 = sy0 * sw;
        let row1 = sy1 * sw;
        let dst_row = dy * det_w;

        for dx in 0..det_w {
            let fx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f32);
            let sx0 = fx.floor() as usize;
            let sx1 = (sx0 + 1).min(sw - 1);
            let wx = fx - sx0 as f32;

            let p00 = (row0 + sx0) * 4;
            let p01 = (row0 + sx1) * 4;
            let p10 = (row1 + sx0) * 4;
            let p11 = (row1 + sx1) * 4;

            let w00 = (1.0 - wx) * (1.0 - wy);
            let w01 = wx * (1.0 - wy);
            let w10 = (1.0 - wx) * wy;
            let w11 = wx * wy;

            let r = (rgba[p00] as f32 * w00
                + rgba[p01] as f32 * w01
                + rgba[p10] as f32 * w10
                + rgba[p11] as f32 * w11)
                * inv255;
            let g = (rgba[p00 + 1] as f32 * w00
                + rgba[p01 + 1] as f32 * w01
                + rgba[p10 + 1] as f32 * w10
                + rgba[p11 + 1] as f32 * w11)
                * inv255;
            let b = (rgba[p00 + 2] as f32 * w00
                + rgba[p01 + 2] as f32 * w01
                + rgba[p10 + 2] as f32 * w10
                + rgba[p11 + 2] as f32 * w11)
                * inv255;

            let idx = dst_row + dx;
            // BGR 顺序 + PaddleOCR ImageNet mean/std
            out[idx] = (b - DET_MEAN_BGR[0]) / DET_STD_BGR[0];
            out[plane + idx] = (g - DET_MEAN_BGR[1]) / DET_STD_BGR[1];
            out[2 * plane + idx] = (r - DET_MEAN_BGR[2]) / DET_STD_BGR[2];
        }
    }

    Ok((out, det_w, det_h))
}

/// 从 DBNet 概率图提取轴对齐文本候选框（归一化 `[x0, y0, x1, y1]`）。
///
/// 采用迭代栈 4-邻域连通域（避免递归栈溢出），按 DBNet unclip 比例 `d = area * r / perimeter`
/// 外扩，并按“从上到下、同行从左到右”阅读顺序排序。
pub fn extract_det_boxes(
    prob_map: &[f32],
    map_w: usize,
    map_h: usize,
    thresh: f32,
    box_thresh: f32,
    unclip_ratio: f32,
) -> Vec<[f32; 4]> {
    if map_w == 0 || map_h == 0 || prob_map.len() < map_w * map_h {
        return Vec::new();
    }

    let n = map_w * map_h;
    let mut visited = vec![false; n];
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(256);
    let mut boxes: Vec<[f32; 4]> = Vec::new();

    for sy in 0..map_h {
        for sx in 0..map_w {
            let start_idx = sy * map_w + sx;
            if visited[start_idx] || prob_map[start_idx] <= thresh {
                continue;
            }
            visited[start_idx] = true;
            stack.push((sx, sy));

            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;

            while let Some((x, y)) = stack.pop() {
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if y > max_y {
                    max_y = y;
                }

                // 4-邻域扩展
                if x > 0 {
                    let ni = y * map_w + (x - 1);
                    if !visited[ni] && prob_map[ni] > thresh {
                        visited[ni] = true;
                        stack.push((x - 1, y));
                    }
                }
                if x + 1 < map_w {
                    let ni = y * map_w + (x + 1);
                    if !visited[ni] && prob_map[ni] > thresh {
                        visited[ni] = true;
                        stack.push((x + 1, y));
                    }
                }
                if y > 0 {
                    let ni = (y - 1) * map_w + x;
                    if !visited[ni] && prob_map[ni] > thresh {
                        visited[ni] = true;
                        stack.push((x, y - 1));
                    }
                }
                if y + 1 < map_h {
                    let ni = (y + 1) * map_w + x;
                    if !visited[ni] && prob_map[ni] > thresh {
                        visited[ni] = true;
                        stack.push((x, y + 1));
                    }
                }
            }

            let bw = max_x - min_x + 1;
            let bh = max_y - min_y + 1;
            if bw < DET_MIN_SIDE || bh < DET_MIN_SIDE {
                continue;
            }

            // 以轴对齐框内平均概率作为 box_score（对齐 DBPostProcess::box_score_fast）
            let mut prob_sum = 0.0f32;
            for py in min_y..=max_y {
                let row = py * map_w;
                for px in min_x..=max_x {
                    prob_sum += prob_map[row + px];
                }
            }
            let box_score = prob_sum / (bw * bh) as f32;
            if !(box_score >= box_thresh) {
                continue;
            }

            let d = (bw * bh) as f32 * unclip_ratio / (2.0 * (bw + bh) as f32);
            let x0 = ((min_x as f32 - d) / map_w as f32).clamp(0.0, 1.0);
            let y0 = ((min_y as f32 - d) / map_h as f32).clamp(0.0, 1.0);
            let x1 = (((max_x + 1) as f32 + d) / map_w as f32).clamp(0.0, 1.0);
            let y1 = (((max_y + 1) as f32 + d) / map_h as f32).clamp(0.0, 1.0);
            if x1 > x0 && y1 > y0 {
                boxes.push([x0, y0, x1, y1]);
            }
        }
    }

    // 粗略阅读顺序：先按 y0，同行（y0 差 < 1.5% 屏高）按 x0 排
    boxes.sort_by(|a, b| {
        if (a[1] - b[1]).abs() < 0.015 {
            a[0].total_cmp(&b[0])
        } else {
            a[1].total_cmp(&b[1])
        }
    });
    boxes.truncate(DET_MAX_CANDIDATES);
    boxes
}

/// CTC 贪心解码：逐时间步 argmax，去相邻重复，忽略 blank=0，输出文本与平均字符置信度。
pub fn ctc_greedy_decode(
    logits: &[f32],
    time_steps: usize,
    num_classes: usize,
    dict: &OcrDict,
) -> (String, f32) {
    if time_steps == 0 || num_classes == 0 || logits.len() < time_steps * num_classes {
        return (String::new(), 0.0);
    }

    let mut text = String::new();
    let mut score_sum = 0.0f32;
    let mut char_count = 0usize;
    let mut prev_idx: Option<usize> = None;

    for t in 0..time_steps {
        let row = &logits[t * num_classes..(t + 1) * num_classes];
        let mut best_idx = 0usize;
        let mut best_prob = f32::NEG_INFINITY;
        for (c, &p) in row.iter().enumerate() {
            if p > best_prob {
                best_prob = p;
                best_idx = c;
            }
        }
        if best_idx != 0 && prev_idx != Some(best_idx) {
            if let Some(ch) = dict.get(best_idx) {
                text.push_str(ch);
                score_sum += best_prob;
                char_count += 1;
            }
        }
        prev_idx = Some(best_idx);
    }

    let score = if char_count > 0 {
        score_sum / char_count as f32
    } else {
        0.0
    };
    (text, score)
}

/// 严格解析理智读数 `当前/上限`（例如 `"98/210"`）。
///
/// 为什么必须严格限域与拒绝额外数字：
/// OCR 在弱对比/动画干扰下可能把 `"98/210"` 错读为 `"98/2100"`（10× 幻觉）或混入时间戳
/// `"2026/09/07"`；限定恰好一个 `/`、无额外数字与小数点，且 `0 <= cur <= 999`、`60 <= max <= 250`，
/// 遵守“宁停不乱点”。
pub fn parse_sanity_text(text: &str) -> Option<(u32, u32)> {
    // 兼容偶发全角斜杠，同时严格要求整串里恰好只有一个斜杠
    let normalized = text.replace('／', "/");
    let mut parts = normalized.split('/');
    let left = parts.next()?;
    let right = parts.next()?;
    if parts.next().is_some() {
        return None;
    }

    // 左侧：跳过尾部空白，提取紧邻 `/` 的纯 ASCII 数字；其前不得出现其他数字或小数点
    let left_trimmed = left.trim_end();
    let cur_start = left_trimmed
        .char_indices()
        .rev()
        .find(|&(_, c)| !c.is_ascii_digit())
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    let prefix = &left_trimmed[..cur_start];
    let cur_str = &left_trimmed[cur_start..];
    if cur_str.is_empty() || prefix.chars().any(|c| c.is_ascii_digit() || c == '.') {
        return None;
    }
    if cur_str.len() > 1 && cur_str.starts_with('0') {
        return None;
    }

    // 右侧：跳过前导空白，提取紧邻 `/` 的纯 ASCII 数字；其后允许 `+` 等非数字按钮符，但不得出现数字或小数点
    let right_trimmed = right.trim_start();
    let max_end = right_trimmed
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(right_trimmed.len());
    let max_str = &right_trimmed[..max_end];
    let suffix = &right_trimmed[max_end..];
    if max_str.is_empty() || suffix.chars().any(|c| c.is_ascii_digit() || c == '.') {
        return None;
    }
    if max_str.starts_with('0') {
        return None;
    }

    let cur = cur_str.parse::<u32>().ok()?;
    let max = max_str.parse::<u32>().ok()?;
    if cur <= 999 && (60..=250).contains(&max) {
        Some((cur, max))
    } else {
        None
    }
}

/// 严格解析关卡详情页右下角的理智消耗（例如 `"-6"`、`"-18"`、`"-21"`、`"-36"`）。
///
/// 为什么做严域过滤：拒绝含斜杠（理智余额 `156/157`）、多段数字或超范围数值，
/// 仅接受单一 `1..=60` 整数（明日方舟常规/活动/芯片/龙门币/剿灭单关理智消耗区间）。
pub fn parse_stage_cost_text(text: &str) -> Option<u32> {
    if text.contains('/') || text.contains('／') || text.contains('.') {
        return None;
    }
    let cleaned = text.replace('－', "-").replace('—', "-");
    let trimmed = cleaned.trim();
    let mut digit_runs = Vec::new();
    let mut cur = String::new();
    for ch in trimmed.chars() {
        if ch.is_ascii_digit() {
            cur.push(ch);
        } else if !cur.is_empty() {
            digit_runs.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        digit_runs.push(cur);
    }
    if digit_runs.len() != 1 {
        return None;
    }
    let val = digit_runs[0].parse::<u32>().ok()?;
    if (1..=60).contains(&val) {
        Some(val)
    } else {
        None
    }
}

/// 归一化查询串与候选文本：去除全部空白并转小写，消除关卡号空格/大小写差异（如 `"ap - 5"` vs `"AP-5"`）。
pub fn normalize_ocr_query(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect()
}

/// 从已识别文本框中挑选最匹配 `query` 的框：精确匹配优先，其次最短包含匹配，同级取置信度最高者。
pub fn select_best_text_match(boxes: &[OcrBox], query: &str) -> Option<OcrBox> {
    let q = normalize_ocr_query(query);
    if q.is_empty() {
        return None;
    }

    let mut best_exact: Option<&OcrBox> = None;
    let mut best_sub: Option<(&OcrBox, usize)> = None;

    for b in boxes {
        let norm = normalize_ocr_query(&b.text);
        if norm == q {
            if best_exact.is_none_or(|cur| b.score > cur.score) {
                best_exact = Some(b);
            }
        } else if norm.contains(&q) {
            let nlen = norm.chars().count();
            let better = match best_sub {
                None => true,
                Some((cur, cur_len)) => nlen < cur_len || (nlen == cur_len && b.score > cur.score),
            };
            if better {
                best_sub = Some((b, nlen));
            }
        }
    }

    best_exact.or(best_sub.map(|(b, _)| b)).cloned()
}

/// UniFFI 导出的离线 OCR 引擎（支持 `rec-only` 快速读字与 `det+rec` 全屏寻字）。
#[derive(uniffi::Object)]
pub struct OcrEngine {
    det_session: Mutex<Session>,
    rec_session: Mutex<Session>,
    dict: OcrDict,
    det_input_name: String,
    rec_input_name: String,
    model_version: String,
}

impl OcrEngine {
    fn build_session(
        env: &ort::environment::Environment,
        onnx_path: &Path,
    ) -> Result<Session, OcrError> {
        Session::builder(env)
            .map_err(|e| OcrError::ModelLoadFailed(format!("Session::builder: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| OcrError::ModelLoadFailed(format!("opt level: {e}")))?
            .with_intra_threads(2)
            .map_err(|e| OcrError::ModelLoadFailed(format!("intra_threads: {e}")))?
            .with_inter_threads(1)
            .map_err(|e| OcrError::ModelLoadFailed(format!("inter_threads: {e}")))?
            .with_intra_op_spinning(false)
            .map_err(|e| OcrError::ModelLoadFailed(format!("spin control: {e}")))?
            .commit_from_file(onnx_path)
            .map_err(|e| {
                OcrError::ModelLoadFailed(format!("加载 ONNX {} 失败: {e}", onnx_path.display()))
            })
    }

    /// 零拷贝切片版 `rec-only`：裁剪归一化 ROI `[x0, y0, x1, y1]` 并识别单行文本。
    pub fn rec_roi_rgba(
        &self,
        rgba: &[u8],
        w: u32,
        h: u32,
        roi: [f32; 4],
    ) -> Result<OcrLine, OcrError> {
        let t0 = Instant::now();
        let (nchw, bucket_w) = preprocess_rec_roi_rgba(rgba, w, h, roi)?;
        let input = Tensor::<f32>::from_array(([1usize, 3, REC_HEIGHT, bucket_w], nchw))
            .map_err(|e| OcrError::InferenceFailed(format!("构造 rec 输入张量失败: {e}")))?;

        let mut sess = self.rec_session.lock().unwrap();
        let outputs = sess
            .run(ort::inputs![self.rec_input_name.as_str() => input])
            .map_err(|e| OcrError::InferenceFailed(format!("rec Session::run 失败: {e}")))?;
        if outputs.len() == 0 {
            return Err(OcrError::InferenceFailed("rec 无输出张量".into()));
        }

        let (shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| OcrError::InferenceFailed(format!("读取 rec 输出失败: {e}")))?;
        if shape.len() != 3 || shape[1] <= 0 || shape[2] <= 0 {
            return Err(OcrError::InferenceFailed(format!(
                "rec 输出维度异常: {shape}"
            )));
        }
        let time_steps = shape[1] as usize;
        let num_classes = shape[2] as usize;
        if num_classes != self.dict.num_classes() {
            return Err(OcrError::InferenceFailed(format!(
                "rec 输出类数与词表不匹配: model={num_classes}, dict={}",
                self.dict.num_classes()
            )));
        }

        let (text, score) = ctc_greedy_decode(logits, time_steps, num_classes, &self.dict);
        let infer_ms = t0.elapsed().as_secs_f32() * 1000.0;
        Ok(OcrLine {
            text,
            score,
            infer_ms,
        })
    }

    /// 零拷贝切片版全屏 `det + rec`：提取所有可读文本框及其归一化坐标。
    pub fn detect_and_rec_rgba(
        &self,
        rgba: &[u8],
        w: u32,
        h: u32,
        max_side: u32,
    ) -> Result<Vec<OcrBox>, OcrError> {
        let (nchw, det_w, det_h) = preprocess_det_rgba(rgba, w, h, max_side)?;
        let input = Tensor::<f32>::from_array(([1usize, 3, det_h, det_w], nchw))
            .map_err(|e| OcrError::InferenceFailed(format!("构造 det 输入张量失败: {e}")))?;

        // det 与 rec 使用独立锁，提取概率图后立即释放 det 锁，减少锁持有时间
        let candidate_rois = {
            let mut sess = self.det_session.lock().unwrap();
            let outputs = sess
                .run(ort::inputs![self.det_input_name.as_str() => input])
                .map_err(|e| OcrError::InferenceFailed(format!("det Session::run 失败: {e}")))?;
            if outputs.len() == 0 {
                return Err(OcrError::InferenceFailed("det 无输出张量".into()));
            }
            let (shape, prob_map) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| OcrError::InferenceFailed(format!("读取 det 输出失败: {e}")))?;
            if shape.len() != 4 || shape[2] <= 0 || shape[3] <= 0 {
                return Err(OcrError::InferenceFailed(format!(
                    "det 输出维度异常: {shape}"
                )));
            }
            let map_h = shape[2] as usize;
            let map_w = shape[3] as usize;
            extract_det_boxes(
                prob_map,
                map_w,
                map_h,
                DET_THRESH,
                DET_BOX_THRESH,
                DET_UNCLIP_RATIO,
            )
        };

        let mut results = Vec::with_capacity(candidate_rois.len());
        for roi in candidate_rois {
            let px_w = ((roi[2] - roi[0]) * w as f32).round() as usize;
            let px_h = ((roi[3] - roi[1]) * h as f32).round() as usize;
            if px_w < 4 || px_h < 4 {
                continue;
            }
            let line = self.rec_roi_rgba(rgba, w, h, roi)?;
            let trimmed = line.text.trim();
            if trimmed.is_empty() || line.score < MIN_REC_SCORE {
                continue;
            }
            results.push(OcrBox {
                text: trimmed.to_string(),
                score: line.score,
                x0: roi[0],
                y0: roi[1],
                x1: roi[2],
                y1: roi[3],
                cx: (roi[0] + roi[2]) * 0.5,
                cy: (roi[1] + roi[3]) * 0.5,
            });
        }

        Ok(results)
    }

    /// 指定归一化 ROI `[x0, y0, x1, y1]` 的 `det + rec`：仅在子图内运行 DBNet 与识别，
    /// 再将文本框坐标映射回整帧 `[0.0, 1.0]`，显著降低关卡地图/公招标签/弹窗等场景耗时。
    pub fn detect_and_rec_roi_rgba(
        &self,
        rgba: &[u8],
        w: u32,
        h: u32,
        roi: [f32; 4],
        max_side: u32,
    ) -> Result<Vec<OcrBox>, OcrError> {
        let (sw, sh) = validate_rgba(rgba, w, h)?;
        let [x0, y0, x1, y1] = roi;
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            return Err(OcrError::InvalidRoi("ROI 包含非有限浮点数".into()));
        }
        let cx0 = x0.clamp(0.0, 1.0);
        let cy0 = y0.clamp(0.0, 1.0);
        let cx1 = x1.clamp(0.0, 1.0);
        let cy1 = y1.clamp(0.0, 1.0);
        if cx1 <= cx0 || cy1 <= cy0 {
            return Err(OcrError::InvalidRoi(format!(
                "ROI 退化或反向: [{x0}, {y0}, {x1}, {y1}]"
            )));
        }

        let px0 = ((cx0 * sw as f32).floor() as usize).min(sw - 1);
        let py0 = ((cy0 * sh as f32).floor() as usize).min(sh - 1);
        let px1 = ((cx1 * sw as f32).ceil() as usize).clamp(px0 + 1, sw);
        let py1 = ((cy1 * sh as f32).ceil() as usize).clamp(py0 + 1, sh);
        let crop_w = px1 - px0;
        let crop_h = py1 - py0;

        let mut cropped = vec![0u8; crop_w * crop_h * 4];
        for row in 0..crop_h {
            let src_off = ((py0 + row) * sw + px0) * 4;
            let dst_off = row * crop_w * 4;
            cropped[dst_off..dst_off + crop_w * 4]
                .copy_from_slice(&rgba[src_off..src_off + crop_w * 4]);
        }

        let mut boxes = self.detect_and_rec_rgba(&cropped, crop_w as u32, crop_h as u32, max_side)?;
        let rx0 = px0 as f32 / sw as f32;
        let ry0 = py0 as f32 / sh as f32;
        let rw = crop_w as f32 / sw as f32;
        let rh = crop_h as f32 / sh as f32;
        for b in &mut boxes {
            b.x0 = (rx0 + b.x0 * rw).clamp(0.0, 1.0);
            b.y0 = (ry0 + b.y0 * rh).clamp(0.0, 1.0);
            b.x1 = (rx0 + b.x1 * rw).clamp(0.0, 1.0);
            b.y1 = (ry0 + b.y1 * rh).clamp(0.0, 1.0);
            b.cx = (b.x0 + b.x1) * 0.5;
            b.cy = (b.y0 + b.y1) * 0.5;
        }
        Ok(boxes)
    }

    /// 零拷贝切片版文本查找（默认 `max_side = 960`），忽略大小写与空白。
    pub fn find_text_rgba(
        &self,
        rgba: &[u8],
        w: u32,
        h: u32,
        query: &str,
    ) -> Result<Option<OcrBox>, OcrError> {
        self.find_text_rgba_with_max_side(rgba, w, h, query, DEFAULT_DET_MAX_SIDE)
    }

    /// 指定 `det` 长边上限的零拷贝切片版文本查找。
    pub fn find_text_rgba_with_max_side(
        &self,
        rgba: &[u8],
        w: u32,
        h: u32,
        query: &str,
        max_side: u32,
    ) -> Result<Option<OcrBox>, OcrError> {
        if normalize_ocr_query(query).is_empty() {
            return Ok(None);
        }
        let boxes = self.detect_and_rec_rgba(rgba, w, h, max_side)?;
        Ok(select_best_text_match(&boxes, query))
    }

    pub fn summary(&self) -> String {
        format!(
            "OcrEngine {} (dict={} chars / {} classes, det_in={}, rec_in={})",
            self.model_version,
            self.dict.dict_len(),
            self.dict.num_classes(),
            self.det_input_name,
            self.rec_input_name,
        )
    }
}

#[uniffi::export]
impl OcrEngine {
    #[uniffi::constructor]
    pub fn new(ort_lib_path: String, model_dir: String) -> Result<Self, OcrError> {
        let env = crate::perception::ui_encoder::shared_ort_env(&ort_lib_path).map_err(OcrError::InitFailed)?;
        let dir = Path::new(&model_dir);
        let meta_path = dir.join("ocr_meta.json");
        let meta_txt = std::fs::read_to_string(&meta_path)
            .map_err(|e| OcrError::ModelLoadFailed(format!("读取 {}: {e}", meta_path.display())))?;
        let meta: OcrMetaJson = serde_json::from_str(&meta_txt)
            .map_err(|e| OcrError::ModelLoadFailed(format!("解析 ocr_meta.json: {e}")))?;

        let dict_path = dir.join(&meta.files.dict.filename);
        let dict = OcrDict::load(&dict_path)?;
        if dict.dict_len() != meta.files.dict.length {
            return Err(OcrError::ModelLoadFailed(format!(
                "词表行数与 ocr_meta.json 不符: expected={}, got={}",
                meta.files.dict.length,
                dict.dict_len()
            )));
        }
        if dict.num_classes() != meta.files.rec.num_classes {
            return Err(OcrError::ModelLoadFailed(format!(
                "词表总类数与 rec 模型不符: expected={}, got={}",
                meta.files.rec.num_classes,
                dict.num_classes()
            )));
        }

        let det_path = dir.join(&meta.files.det.filename);
        if !det_path.exists() {
            return Err(OcrError::ModelLoadFailed(format!(
                "找不到 det ONNX 模型: {}",
                det_path.display()
            )));
        }
        let rec_path = dir.join(&meta.files.rec.filename);
        if !rec_path.exists() {
            return Err(OcrError::ModelLoadFailed(format!(
                "找不到 rec ONNX 模型: {}",
                rec_path.display()
            )));
        }

        let det_session = Self::build_session(&env, &det_path)?;
        let rec_session = Self::build_session(&env, &rec_path)?;

        Ok(OcrEngine {
            det_session: Mutex::new(det_session),
            rec_session: Mutex::new(rec_session),
            dict,
            det_input_name: meta.files.det.input_name,
            rec_input_name: meta.files.rec.input_name,
            model_version: meta.model_version,
        })
    }

    pub fn rec_roi(
        &self,
        frame: Vec<u8>,
        width: u32,
        height: u32,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
    ) -> Result<OcrLine, OcrError> {
        self.rec_roi_rgba(&frame, width, height, [x0, y0, x1, y1])
    }

    pub fn detect_and_rec(
        &self,
        frame: Vec<u8>,
        width: u32,
        height: u32,
        max_side: u32,
    ) -> Result<Vec<OcrBox>, OcrError> {
        self.detect_and_rec_rgba(&frame, width, height, max_side)
    }

    pub fn detect_and_rec_roi(
        &self,
        frame: Vec<u8>,
        width: u32,
        height: u32,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        max_side: u32,
    ) -> Result<Vec<OcrBox>, OcrError> {
        self.detect_and_rec_roi_rgba(&frame, width, height, [x0, y0, x1, y1], max_side)
    }

    pub fn find_text(
        &self,
        frame: Vec<u8>,
        width: u32,
        height: u32,
        query: String,
        max_side: u32,
    ) -> Result<Option<OcrBox>, OcrError> {
        self.find_text_rgba_with_max_side(&frame, width, height, &query, max_side)
    }

    pub fn info(&self) -> String {
        self.summary()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_stage_cost_text_accepts_valid_and_rejects_noise() {
        assert_eq!(parse_stage_cost_text("-6"), Some(6));
        assert_eq!(parse_stage_cost_text(" -18 "), Some(18));
        assert_eq!(parse_stage_cost_text("－36"), Some(36));
        assert_eq!(parse_stage_cost_text("21"), Some(21));
        assert_eq!(parse_stage_cost_text("156/157"), None);
        assert_eq!(parse_stage_cost_text("-0"), None);
        assert_eq!(parse_stage_cost_text("-99"), None);
        assert_eq!(parse_stage_cost_text("1-7"), None);
        assert_eq!(parse_stage_cost_text("开始行动"), None);
    }

    #[test]
    fn exported_dict_and_meta_load_cleanly() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/models/ocr");
        let meta_txt =
            std::fs::read_to_string(dir.join("ocr_meta.json")).expect("ocr_meta.json 应存在且可读");
        let meta: OcrMetaJson =
            serde_json::from_str(&meta_txt).expect("ocr_meta.json 应能正常反序列化");
        assert_eq!(meta.model_version, "PP-OCRv4_mobile");
        assert_eq!(meta.files.dict.length, 6624);
        assert_eq!(meta.files.rec.num_classes, 6625);

        let dict = OcrDict::load(&dir.join(&meta.files.dict.filename))
            .expect("ppocr_keys_v1.txt 应能正常加载");
        assert_eq!(dict.dict_len(), 6624);
        assert_eq!(dict.num_classes(), 6625);
        assert_eq!(dict.get(0), Some(""));
        assert_eq!(dict.get(6624), Some(" "));
        assert!(dict.chars.iter().any(|c| c == "/"));
        assert!(dict.chars.iter().any(|c| c == "理"));
        assert!(dict.chars.iter().any(|c| c == "智"));
        assert!(dict.chars.iter().any(|c| c == "开"));
        assert!(dict.chars.iter().any(|c| c == "始"));
        assert!(dir.join(&meta.files.det.filename).exists());
        assert!(dir.join(&meta.files.rec.filename).exists());
    }

    #[test]
    fn parse_sanity_text_accepts_valid_and_rejects_hallucinations() {
        // 合法读数
        assert_eq!(parse_sanity_text("98/210"), Some((98, 210)));
        assert_eq!(parse_sanity_text("0/60"), Some((0, 60)));
        assert_eq!(parse_sanity_text("999/250"), Some((999, 250)));
        assert_eq!(parse_sanity_text(" 28 / 210 "), Some((28, 210)));
        assert_eq!(parse_sanity_text("理智 25/210"), Some((25, 210)));
        assert_eq!(parse_sanity_text("理智25/210"), Some((25, 210)));
        assert_eq!(parse_sanity_text("28/210+"), Some((28, 210)));
        assert_eq!(parse_sanity_text("42／135"), Some((42, 135)));

        // 10x 幻觉与越界上限
        assert_eq!(parse_sanity_text("1000/210"), None);
        assert_eq!(parse_sanity_text("98/2100"), None);
        assert_eq!(parse_sanity_text("98/59"), None);
        assert_eq!(parse_sanity_text("98/251"), None);
        assert_eq!(parse_sanity_text("098/210"), None);
        assert_eq!(parse_sanity_text("98/0210"), None);

        // 非理智格式、日期、多数字、小数
        assert_eq!(parse_sanity_text("2026/09/07"), None);
        assert_eq!(parse_sanity_text("/210"), None);
        assert_eq!(parse_sanity_text("98/"), None);
        assert_eq!(parse_sanity_text("1-7"), None);
        assert_eq!(parse_sanity_text(""), None);
        assert_eq!(parse_sanity_text("12 98/210"), None);
        assert_eq!(parse_sanity_text("98/210 5"), None);
        assert_eq!(parse_sanity_text("98.5/210"), None);
        assert_eq!(parse_sanity_text("98/210.0"), None);
    }

    #[test]
    fn rec_width_buckets_are_quantized_to_32_within_bounds() {
        assert_eq!(align_rec_width_bucket(0), 48);
        assert_eq!(align_rec_width_bucket(12), 48);
        assert_eq!(align_rec_width_bucket(48), 48);
        assert_eq!(align_rec_width_bucket(49), 64);
        assert_eq!(align_rec_width_bucket(64), 64);
        assert_eq!(align_rec_width_bucket(65), 96);
        assert_eq!(align_rec_width_bucket(142), 160);
        assert_eq!(align_rec_width_bucket(320), 320);
        assert_eq!(align_rec_width_bucket(900), 320);
    }

    #[test]
    fn rec_preprocess_converts_rgba_to_bgr_and_pads_zero() {
        // 20x40 纯色图：R=255, G=128, B=0 -> 等比高 48 时 raw_w=24, bucket_w=48
        let mut rgba = vec![0u8; 20 * 40 * 4];
        for px in rgba.chunks_exact_mut(4) {
            px[0] = 255; // R
            px[1] = 128; // G
            px[2] = 0; // B
            px[3] = 255;
        }
        let (buf, bucket_w) = preprocess_rec_roi_rgba(&rgba, 20, 40, [0.0, 0.0, 1.0, 1.0]).unwrap();
        assert_eq!(bucket_w, 48);
        let plane = REC_HEIGHT * bucket_w;
        assert_eq!(buf.len(), 3 * plane);

        // 有效区域左侧像素 (x=10, y=24)：BGR 通道序 -> B=-1.0, G≈0.004, R=+1.0
        let idx = 24 * bucket_w + 10;
        assert!((buf[idx] - (-1.0)).abs() < 1e-3);
        assert!((buf[plane + idx] - (128.0 / 127.5 - 1.0)).abs() < 1e-2);
        assert!((buf[2 * plane + idx] - 1.0).abs() < 1e-3);

        // 右侧 padding 区域 (x=40 >= resized_w=24) 必须全为 0.0
        let pad_idx = 24 * bucket_w + 40;
        assert_eq!(buf[pad_idx], 0.0);
        assert_eq!(buf[plane + pad_idx], 0.0);
        assert_eq!(buf[2 * plane + pad_idx], 0.0);
    }

    #[test]
    fn det_preprocess_aligns_to_32_and_normalizes_bgr_imagenet() {
        let mut rgba = vec![0u8; 640 * 360 * 4];
        for px in rgba.chunks_exact_mut(4) {
            px[0] = 255; // R -> plane 2
            px[1] = 0; // G -> plane 1
            px[2] = 0; // B -> plane 0
            px[3] = 255;
        }
        let (buf, dw, dh) = preprocess_det_rgba(&rgba, 640, 360, 320).unwrap();
        assert_eq!(dw % 32, 0);
        assert_eq!(dh % 32, 0);
        assert!(dw <= 320 && dh <= 320);
        let plane = dw * dh;
        assert_eq!(buf.len(), 3 * plane);
        assert!((buf[0] - (0.0 - DET_MEAN_BGR[0]) / DET_STD_BGR[0]).abs() < 1e-4);
        assert!((buf[plane] - (0.0 - DET_MEAN_BGR[1]) / DET_STD_BGR[1]).abs() < 1e-4);
        assert!((buf[2 * plane] - (1.0 - DET_MEAN_BGR[2]) / DET_STD_BGR[2]).abs() < 1e-4);
    }

    #[test]
    fn ctc_greedy_decode_collapses_repeats_and_skips_blank() {
        let dict = OcrDict::from_str_table("A\nB\n ").unwrap();
        // classes: 0=blank, 1='A', 2='B', 3=' '
        let num_classes = 4;
        // 序列: [A, A, blank, A, space, B, B] -> "AA B"
        let seq = [
            (1, 0.9f32),
            (1, 0.8),
            (0, 0.99),
            (1, 0.7),
            (3, 0.8),
            (2, 0.9),
            (2, 0.95),
        ];
        let mut logits = vec![0.0f32; seq.len() * num_classes];
        for (t, &(cls, prob)) in seq.iter().enumerate() {
            logits[t * num_classes + cls] = prob;
        }
        let (txt, sc) = ctc_greedy_decode(&logits, seq.len(), num_classes, &dict);
        assert_eq!(txt, "AA B");
        let expected_sc = (0.9 + 0.7 + 0.8 + 0.9) / 4.0;
        assert!((sc - expected_sc).abs() < 1e-5);
    }

    #[test]
    fn extract_det_boxes_finds_two_components_and_unclips() {
        let (w, h) = (64usize, 64usize);
        let mut prob = vec![0.0f32; w * h];
        // 组件 1（左上）：6x6 高置信块
        for y in 6..12 {
            for x in 8..14 {
                prob[y * w + x] = 0.95;
            }
        }
        // 组件 2（右下）：10x4 高置信块
        for y in 40..44 {
            for x in 30..40 {
                prob[y * w + x] = 0.90;
            }
        }
        // 噪声 1：2x2 小于 DET_MIN_SIDE，应被丢弃
        for y in 20..22 {
            for x in 20..22 {
                prob[y * w + x] = 0.99;
            }
        }
        // 噪声 2：4x4 均值 0.35 低于 box_thresh=0.5，应被丢弃
        for y in 25..29 {
            for x in 25..29 {
                prob[y * w + x] = 0.35;
            }
        }

        let boxes = extract_det_boxes(&prob, w, h, 0.3, 0.5, 1.6);
        assert_eq!(boxes.len(), 2);
        // 阅读顺序：组件 1 在前，组件 2 在后；且 unclip 后框应严格大于原始像素域
        assert!(boxes[0][1] < boxes[1][1]);
        assert!(boxes[0][0] < 8.0 / 64.0 && boxes[0][2] > 14.0 / 64.0);
        assert!(boxes[1][0] < 30.0 / 64.0 && boxes[1][2] > 40.0 / 64.0);
    }

    #[test]
    fn select_best_text_match_prefers_exact_and_ignores_case_and_space() {
        let mk = |text: &str, score: f32, cx: f32| OcrBox {
            text: text.to_string(),
            score,
            x0: cx - 0.05,
            y0: 0.1,
            x1: cx + 0.05,
            y1: 0.2,
            cx,
            cy: 0.15,
        };
        let boxes = vec![
            mk("进入 1-7 关卡", 0.99, 0.2),
            mk("1-7", 0.95, 0.5),
            mk("AP-5", 0.98, 0.7),
            mk("开始行动", 0.99, 0.9),
        ];

        let m1 = select_best_text_match(&boxes, " 1-7 ").unwrap();
        assert_eq!(m1.text, "1-7");
        assert!((m1.cx - 0.5).abs() < 1e-6);

        let m2 = select_best_text_match(&boxes, "ap-5").unwrap();
        assert_eq!(m2.text, "AP-5");

        let m3 = select_best_text_match(&boxes, "开始 行动").unwrap();
        assert_eq!(m3.text, "开始行动");

        assert!(select_best_text_match(&boxes, "CE-6").is_none());
        assert!(select_best_text_match(&boxes, "   ").is_none());
    }

    /// 测试辅助：利用本机 Python（优先仓库 ml/training/.venv）将真实 PNG 转为原始 RGBA 字节，
    /// 避免在 Cargo.toml 中为单测引入 `png`/`image` 依赖。
    fn decode_png_via_python(png_path: &Path) -> Option<(u32, u32, Vec<u8>)> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let candidates = [
            root.join("ml/training/.venv/bin/python"),
            std::path::PathBuf::from("python3"),
        ];
        let py = candidates
            .into_iter()
            .find(|p| p.is_file() || p.as_os_str() == "python3")?;

        let script = r#"
import struct, sys
from PIL import Image
im = Image.open(sys.argv[1]).convert("RGBA")
w, h = im.size
sys.stdout.buffer.write(struct.pack("<II", w, h))
sys.stdout.buffer.write(im.tobytes())
"#;
        let out = std::process::Command::new(py)
            .arg("-c")
            .arg(script)
            .arg(png_path)
            .output()
            .ok()?;
        if !out.status.success() || out.stdout.len() < 8 {
            return None;
        }
        let w = u32::from_le_bytes(out.stdout[0..4].try_into().ok()?);
        let h = u32::from_le_bytes(out.stdout[4..8].try_into().ok()?);
        let rgba = out.stdout[8..].to_vec();
        if rgba.len() != (w as usize) * (h as usize) * 4 {
            return None;
        }
        Some((w, h, rgba))
    }

    #[test]
    fn live_onnx_ocr_on_real_png_when_ort_dylib_present() {
        let Ok(ort_path) = std::env::var("ORT_DYLIB_PATH") else {
            return;
        };
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let model_dir = root.join("android/app/src/main/assets/models/ocr");
        let engine = OcrEngine::new(ort_path, model_dir.to_string_lossy().into_owned())
            .expect("OcrEngine 应能在桌面 ORT 上初始化");

        // 1. 纯黑帧冒烟：不得崩溃，也不应产生虚假文本框
        let black = vec![0u8; 320 * 180 * 4];
        let empty_boxes = engine
            .detect_and_rec_rgba(&black, 320, 180, 320)
            .expect("纯黑帧 det+rec 应正常返回");
        assert!(
            empty_boxes.is_empty(),
            "纯黑帧不应检出文本: {empty_boxes:?}"
        );

        // 2. 真实真机截图对拍（若测试图与 Python+PIL 存在）
        let png_path = root.join("ml/data/raw/tour_bf_autodeploy_on_001715.png");
        if !png_path.is_file() {
            return;
        }
        let Some((w, h, rgba)) = decode_png_via_python(&png_path) else {
            return;
        };

        // rec-only 理智 ROI 读字
        let sanity_line = engine
            .rec_roi_rgba(&rgba, w, h, [0.905, 0.028, 0.982, 0.085])
            .expect("理智 ROI 推理应成功");
        assert_eq!(
            parse_sanity_text(&sanity_line.text),
            Some((28, 210)),
            "理智 ROI 读字异常: {:?}",
            sanity_line
        );
        assert!(
            sanity_line.score > 0.9,
            "理智置信度偏低: {}",
            sanity_line.score
        );

        // det+rec 全屏寻字
        let stage_box = engine
            .find_text_rgba(&rgba, w, h, "1-7")
            .expect("find_text_rgba('1-7') 应成功")
            .expect("应找到 1-7 关卡标识");
        assert_eq!(normalize_ocr_query(&stage_box.text), "1-7");

        let start_box = engine
            .find_text_rgba(&rgba, w, h, "开始行动")
            .expect("find_text_rgba('开始行动') 应成功")
            .expect("应找到 开始行动 按钮");
        assert!(
            start_box.cx > 0.85 && start_box.cy > 0.85,
            "开始行动 按钮应在右下角: {:?}",
            start_box
        );
    }
}
