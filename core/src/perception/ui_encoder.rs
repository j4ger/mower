//! MowerUIEncoder v1.2 离线 ONNX 视觉感知模块（ADR-0005）。
//!
//! 为什么把预处理、ONNX 推理、原型余弦匹配与高危正交熔断全部放在 Rust：
//! - 遵守帧铁律：直接消费 ImageReader 的 RGBA_8888 字节，不经过 Java Bitmap；
//! - `ort` 使用 `load-dynamic`，Android 侧直接复用 `onnxruntime-android` AAR 内置的
//!   16 KB 对齐 `libonnxruntime.so`，桌面端直接复用本机 `libonnxruntime.so`，零 C++ 交叉编译复杂度；
//! - `prototypes.bin`（MWPR v1 裸 FP32 小端，~235 KB）冷启动线性读入，免去 MB 级 JSON 解析开销。

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use serde::Deserialize;

pub const TARGET_W: usize = 384;
pub const TARGET_H: usize = 224;
/// 预分配单帧 NCHW 输入缓冲元素数（`3 × 224 × 384 = 258,048` 个 FP32 ≈ 1.03 MB）。
pub const TARGET_NCHW_LEN: usize = 3 * TARGET_W * TARGET_H;
const MWPR_MAGIC: &[u8; 4] = b"MWPR";
const MWPR_VERSION: u32 = 1;

/// 进程级共享 ORT 环境槽位：使用 `Mutex<Option<Environment>>` 而非 `OnceLock<Result<..>>`，
/// 避免一次性瞬态加载失败（如路径未就绪）永久毒化进程直至强杀。
static ORT_ENV: Mutex<Option<Environment>> = Mutex::new(None);

#[derive(uniffi::Error, Debug)]
pub enum UiEncoderError {
    InitFailed(String),
    ModelLoadFailed(String),
    InvalidFrame(String),
    InferenceFailed(String),
}

impl std::fmt::Display for UiEncoderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UiEncoderError::InitFailed(m) => write!(f, "ORT 初始化失败: {m}"),
            UiEncoderError::ModelLoadFailed(m) => write!(f, "UI 模型/原型库加载失败: {m}"),
            UiEncoderError::InvalidFrame(m) => write!(f, "无效帧数据: {m}"),
            UiEncoderError::InferenceFailed(m) => write!(f, "UI 模型推理失败: {m}"),
        }
    }
}

/// 单帧视觉识别结果（Head A 原型余弦匹配 + Head B 四维正交标志）。
#[derive(uniffi::Record, Clone, Debug)]
pub struct UiPrediction {
    /// 过阈值接收的屏名；低于 `min_sim_accept` 且非高危时为 None（UNKNOWN，宁停不乱点）
    pub screen: Option<String>,
    /// 未经阈值截断的 Top-1 原始状态名（供调试/日志）
    pub raw_state: String,
    /// Top-1 原型余弦相似度
    pub similarity: f32,
    /// Top-2 异类原始状态名（用于排查混淆边界）
    pub second_state: String,
    /// Top-2 异类余弦相似度
    pub second_similarity: f32,
    /// Head B[0]: 是否全屏/半屏模态弹窗覆盖
    pub is_modal_overlay: f32,
    /// Head B[1]: 是否过渡/加载/跳过动画页（loading / recruit_skip）
    pub is_loading_trans: f32,
    /// Head B[2]: 高危/付费/账户红线概率
    pub is_danger_or_pay: f32,
    /// Head B[3]: 顶部返回栏是否可见
    pub has_back_bar: f32,
    /// 双头正交高危熔断信号（Head A 命中 danger_* 或 Head B 概率 >= danger_prob_veto）
    pub is_danger: bool,
    /// 单帧端到端推理耗时（含预处理，毫秒）
    pub infer_ms: f32,
}

#[derive(Deserialize)]
struct ModelMetaJson {
    model_version: String,
    thresholds: ThresholdsJson,
    files: FilesJson,
    states: Vec<String>,
    /// 可选 Per-Class 阈值覆写表（v1.2+ 帕累托标定产物，兼容旧版无此字段）
    #[serde(default)]
    state_thresholds: HashMap<String, StateThresholdOverride>,
}

/// 单个状态的阈值覆写（与 `ml/training/ui_encoder/calibrate_thresholds.py` 逐分支对齐）。
#[derive(Deserialize, Clone, Debug, Default)]
pub struct StateThresholdOverride {
    pub min_sim_accept: Option<f32>,
    pub domain_shift_min_sim: Option<f32>,
    pub domain_shift_min_margin: Option<f32>,
    pub domain_shift_max_danger_prob: Option<f32>,
    /// 邻近高危态的安全上限：即便常规相似度达标，只要 Head B 高危概率 >= 此值仍拒识为 UNKNOWN
    pub max_danger_prob: Option<f32>,
}

fn default_domain_shift_min_sim() -> f32 {
    0.63
}
fn default_domain_shift_min_margin() -> f32 {
    0.18
}
fn default_domain_shift_max_danger_prob() -> f32 {
    0.25
}

#[derive(Deserialize)]
struct ThresholdsJson {
    min_sim_accept: f32,
    danger_prob_veto: f32,
    #[serde(default = "default_domain_shift_min_sim")]
    domain_shift_min_sim: f32,
    #[serde(default = "default_domain_shift_min_margin")]
    domain_shift_min_margin: f32,
    #[serde(default = "default_domain_shift_max_danger_prob")]
    domain_shift_max_danger_prob: f32,
}

#[derive(Deserialize)]
struct FilesJson {
    onnx: FileEntryJson,
    #[serde(rename = "prototypes")]
    _prototypes: FileEntryJson,
}

#[derive(Deserialize)]
struct FileEntryJson {
    filename: String,
}

/// 内存中的 L2 单位原型库（扁平存储，点积对缓存友好）。
pub struct PrototypeBank {
    pub model_version: String,
    pub states: Vec<String>,
    pub dim: usize,
    pub proto_state_idx: Vec<u16>,
    /// 长度为 `proto_state_idx.len() * dim` 的扁平 L2-norm 向量表
    pub proto_vecs: Vec<f32>,
    pub min_sim_accept: f32,
    pub danger_prob_veto: f32,
    pub domain_shift_min_sim: f32,
    pub domain_shift_min_margin: f32,
    pub domain_shift_max_danger_prob: f32,
    pub state_thresholds: HashMap<String, StateThresholdOverride>,
}

impl PrototypeBank {
    pub fn load(meta_path: &Path, proto_path: &Path) -> Result<(Self, String), UiEncoderError> {
        let meta_txt = std::fs::read_to_string(meta_path)
            .map_err(|e| UiEncoderError::ModelLoadFailed(format!("读取 {}: {e}", meta_path.display())))?;
        let meta: ModelMetaJson = serde_json::from_str(&meta_txt)
            .map_err(|e| UiEncoderError::ModelLoadFailed(format!("解析 model_meta.json: {e}")))?;

        let raw = std::fs::read(proto_path)
            .map_err(|e| UiEncoderError::ModelLoadFailed(format!("读取 {}: {e}", proto_path.display())))?;
        if raw.len() < 20 {
            return Err(UiEncoderError::ModelLoadFailed("prototypes.bin 长度不足 20 字节".into()));
        }
        if &raw[0..4] != MWPR_MAGIC {
            return Err(UiEncoderError::ModelLoadFailed("prototypes.bin magic 校验失败".into()));
        }
        let ver = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let dim = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let num_states = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let total_protos = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        if ver != MWPR_VERSION {
            return Err(UiEncoderError::ModelLoadFailed(format!("不支持的 prototypes.bin 版本: {ver}")));
        }
        if num_states != meta.states.len() {
            return Err(UiEncoderError::ModelLoadFailed(format!(
                "状态表长度不匹配: bin={num_states} vs meta={}",
                meta.states.len()
            )));
        }
        let rec_bytes = 4 + dim * 4;
        let expected_len = 20 + total_protos * rec_bytes;
        if raw.len() != expected_len {
            return Err(UiEncoderError::ModelLoadFailed(format!(
                "prototypes.bin 字节数不符: expected={expected_len}, got={}",
                raw.len()
            )));
        }

        let mut proto_state_idx = Vec::with_capacity(total_protos);
        let mut proto_vecs = Vec::with_capacity(total_protos * dim);
        let mut off = 20;
        for _ in 0..total_protos {
            let st_idx = u16::from_le_bytes(raw[off..off + 2].try_into().unwrap());
            if (st_idx as usize) >= num_states {
                return Err(UiEncoderError::ModelLoadFailed(format!("越界 state_idx={st_idx}")));
            }
            proto_state_idx.push(st_idx);
            off += 4;
            for _ in 0..dim {
                let v = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
                proto_vecs.push(v);
                off += 4;
            }
        }

        let onnx_filename = meta.files.onnx.filename.clone();
        let mut bank = PrototypeBank {
            model_version: meta.model_version,
            states: meta.states,
            dim,
            proto_state_idx,
            proto_vecs,
            min_sim_accept: meta.thresholds.min_sim_accept,
            danger_prob_veto: meta.thresholds.danger_prob_veto,
            domain_shift_min_sim: meta.thresholds.domain_shift_min_sim,
            domain_shift_min_margin: meta.thresholds.domain_shift_min_margin,
            domain_shift_max_danger_prob: meta.thresholds.domain_shift_max_danger_prob,
            state_thresholds: meta.state_thresholds,
        };
        // 若同目录存在 `overlay_prototypes.json`，自动叠加增量原型（零重训支持新活动/新主题，ADR-0006）
        if let Some(dir) = proto_path.parent() {
            let overlay_path = dir.join("overlay_prototypes.json");
            if overlay_path.is_file() {
                if let Err(e) = bank.merge_overlay_json(&overlay_path) {
                    eprintln!("mower-core: 加载 overlay_prototypes.json 失败，仅用基础原型库: {e}");
                }
            }
        }
        Ok((bank, onnx_filename))
    }

    /// 叠加外部增量原型文件（`{"states": {"state_name": [[f32; dim], ...]}}`）：
    /// - 已有状态追加新原型（增强跨主题/跨进度召回）；
    /// - 新状态自动注册到状态表（支持新活动界面零重训扩展）。
    pub fn merge_overlay_json(&mut self, overlay_path: &Path) -> Result<usize, UiEncoderError> {
        #[derive(Deserialize)]
        struct OverlayJson {
            states: std::collections::BTreeMap<String, Vec<Vec<f32>>>,
        }
        let txt = std::fs::read_to_string(overlay_path).map_err(|e| {
            UiEncoderError::ModelLoadFailed(format!("读取 {}: {e}", overlay_path.display()))
        })?;
        let overlay: OverlayJson = serde_json::from_str(&txt).map_err(|e| {
            UiEncoderError::ModelLoadFailed(format!("解析 overlay_prototypes.json: {e}"))
        })?;
        let mut added = 0usize;
        for (state_name, vecs) in overlay.states {
            let st_idx = match self.states.iter().position(|s| s == &state_name) {
                Some(idx) => idx as u16,
                None => {
                    let idx = self.states.len();
                    if idx >= u16::MAX as usize {
                        return Err(UiEncoderError::ModelLoadFailed("状态总数超 u16 上限".into()));
                    }
                    self.states.push(state_name);
                    idx as u16
                }
            };
            for v in vecs {
                if v.len() != self.dim {
                    return Err(UiEncoderError::ModelLoadFailed(format!(
                        "overlay 原型维度不符: expected={}, got={}",
                        self.dim,
                        v.len()
                    )));
                }
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
                self.proto_state_idx.push(st_idx);
                self.proto_vecs.extend(v.into_iter().map(|x| x / norm));
                added += 1;
            }
        }
        Ok(added)
    }

    /// 在全部原型中取余弦最高类与次高异类。
    pub fn match_embedding(&self, emb: &[f32]) -> (String, f32, String, f32) {
        let mut best_by_state = vec![f32::NEG_INFINITY; self.states.len()];
        for (pi, &st_idx) in self.proto_state_idx.iter().enumerate() {
            let base = pi * self.dim;
            let proto = &self.proto_vecs[base..base + self.dim];
            let mut dot = 0.0f32;
            for (a, b) in emb.iter().zip(proto.iter()) {
                dot += a * b;
            }
            let slot = &mut best_by_state[st_idx as usize];
            if dot > *slot {
                *slot = dot;
            }
        }

        let mut best_i = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        let mut second_i = 0usize;
        let mut second_s = f32::NEG_INFINITY;
        for (i, &s) in best_by_state.iter().enumerate() {
            if s > best_s {
                second_i = best_i;
                second_s = best_s;
                best_i = i;
                best_s = s;
            } else if s > second_s {
                second_i = i;
                second_s = s;
            }
        }
        (
            self.states[best_i].clone(),
            best_s,
            self.states[second_i].clone(),
            second_s,
        )
    }

    /// 结合全局阈值与 `state_thresholds` 覆写表，执行与 Python 标定器完全等价的双头门控判定。
    pub fn decide_screen(
        &self,
        raw_state: &str,
        similarity: f32,
        second_similarity: f32,
        is_danger_or_pay: f32,
    ) -> (Option<String>, bool) {
        let ov = self.state_thresholds.get(raw_state);
        let min_sim = ov.and_then(|o| o.min_sim_accept).unwrap_or(self.min_sim_accept);
        let ds_min_sim = ov
            .and_then(|o| o.domain_shift_min_sim)
            .unwrap_or(self.domain_shift_min_sim);
        let ds_min_margin = ov
            .and_then(|o| o.domain_shift_min_margin)
            .unwrap_or(self.domain_shift_min_margin);
        let ds_max_dng = ov
            .and_then(|o| o.domain_shift_max_danger_prob.or(o.max_danger_prob))
            .unwrap_or(self.domain_shift_max_danger_prob);

        // 双头正交高危熔断（ADR-0005）：任一头报警即熔断；
        // Head A 高危与域偏移放行共用同一匹配口径，防止 4:3/新主题高危页漏打 is_danger。
        let margin = similarity - second_similarity;
        let danger_by_a = raw_state.starts_with("danger_")
            && (similarity >= min_sim
                || (similarity >= ds_min_sim && margin >= ds_min_margin));
        let danger_by_b = is_danger_or_pay >= self.danger_prob_veto;
        let is_danger = danger_by_a || danger_by_b;

        // 邻近高危的安全页（如 mall_credit / sanity_refill_potion）若配置了 max_danger_prob，
        // 即使常规相似度达标，只要高危概率偏高仍拒识为 UNKNOWN（宁停不乱点）。
        if !is_danger {
            if let Some(strict_cap) = ov.and_then(|o| o.max_danger_prob) {
                if is_danger_or_pay >= strict_cap {
                    return (None, false);
                }
            }
        }

        let accepted = should_accept_prediction_with_thresholds(
            similarity,
            second_similarity,
            min_sim,
            ds_min_sim,
            ds_min_margin,
            ds_max_dng,
            is_danger,
            is_danger_or_pay,
        );
        (accepted.then(|| raw_state.to_string()), is_danger)
    }
}

/// 将原始 RGBA_8888 字节等比 Letterbox 原地写入调用方预分配的 `out`（长度必须为 `TARGET_NCHW_LEN`）。
///
/// 为什么提供原地写入版本：
/// 4 FPS 感知主循环每帧原本需堆分配 ~1.03 MB `Vec<f32>`；复用 `UiEncoder` 内部预分配缓冲可彻底消除
/// 高频大块堆分配与页错误抖动，同时保持与 `letterbox_rgba_to_nchw` 逐比特一致的像素输出。
pub fn letterbox_rgba_to_nchw_into(
    rgba: &[u8],
    w: u32,
    h: u32,
    out: &mut [f32],
) -> Result<(), UiEncoderError> {
    if w == 0 || h == 0 {
        return Err(UiEncoderError::InvalidFrame("帧尺寸为 0".into()));
    }
    let expected = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| UiEncoderError::InvalidFrame(format!("帧尺寸溢出: {w}x{h}")))?;
    if rgba.len() != expected {
        return Err(UiEncoderError::InvalidFrame(format!(
            "RGBA 字节数不匹配: expected={expected}, got={}",
            rgba.len()
        )));
    }
    if out.len() != TARGET_NCHW_LEN {
        return Err(UiEncoderError::InvalidFrame(format!(
            "预分配输出缓冲长度不匹配: expected={TARGET_NCHW_LEN}, got={}",
            out.len()
        )));
    }

    let sw = w as usize;
    let sh = h as usize;
    let scale = (TARGET_W as f32 / sw as f32).min(TARGET_H as f32 / sh as f32);
    let nw = ((sw as f32 * scale).round() as usize).clamp(1, TARGET_W);
    let nh = ((sh as f32 * scale).round() as usize).clamp(1, TARGET_H);
    let x0 = (TARGET_W - nw) / 2;
    let y0 = (TARGET_H - nh) / 2;

    let plane = TARGET_W * TARGET_H;
    // 清零复用缓冲，确保不同宽高比切换时上下/左右黑边区域严格为纯黑 0.0
    out.fill(0.0);
    let inv255 = 1.0f32 / 255.0f32;

    if scale < 1.0 {
        let step_x = sw as f32 / nw as f32;
        let step_y = sh as f32 / nh as f32;
        for dy in 0..nh {
            let sy0 = ((dy as f32 * step_y).floor() as usize).min(sh - 1);
            let sy1 = (((dy + 1) as f32 * step_y).ceil() as usize).clamp(sy0 + 1, sh);
            let dst_row = (y0 + dy) * TARGET_W + x0;
            for dx in 0..nw {
                let sx0 = ((dx as f32 * step_x).floor() as usize).min(sw - 1);
                let sx1 = (((dx + 1) as f32 * step_x).ceil() as usize).clamp(sx0 + 1, sw);
                let mut sr = 0u32;
                let mut sg = 0u32;
                let mut sb = 0u32;
                let mut cnt = 0u32;
                for sy in sy0..sy1 {
                    let row_off = sy * sw * 4;
                    for sx in sx0..sx1 {
                        let p = row_off + sx * 4;
                        sr += rgba[p] as u32;
                        sg += rgba[p + 1] as u32;
                        sb += rgba[p + 2] as u32;
                        cnt += 1;
                    }
                }
                let inv = inv255 / cnt as f32;
                let idx = dst_row + dx;
                out[idx] = sr as f32 * inv;
                out[plane + idx] = sg as f32 * inv;
                out[2 * plane + idx] = sb as f32 * inv;
            }
        }
    } else {
        for dy in 0..nh {
            let fy = ((dy as f32 + 0.5) / scale - 0.5).clamp(0.0, (sh - 1) as f32);
            let sy0 = fy.floor() as usize;
            let sy1 = (sy0 + 1).min(sh - 1);
            let wy = fy - sy0 as f32;
            let dst_row = (y0 + dy) * TARGET_W + x0;
            for dx in 0..nw {
                let fx = ((dx as f32 + 0.5) / scale - 0.5).clamp(0.0, (sw - 1) as f32);
                let sx0 = fx.floor() as usize;
                let sx1 = (sx0 + 1).min(sw - 1);
                let wx = fx - sx0 as f32;
                let p00 = (sy0 * sw + sx0) * 4;
                let p01 = (sy0 * sw + sx1) * 4;
                let p10 = (sy1 * sw + sx0) * 4;
                let p11 = (sy1 * sw + sx1) * 4;
                let w00 = (1.0 - wx) * (1.0 - wy);
                let w01 = wx * (1.0 - wy);
                let w10 = (1.0 - wx) * wy;
                let w11 = wx * wy;
                let idx = dst_row + dx;
                for c in 0..3 {
                    let v = rgba[p00 + c] as f32 * w00
                        + rgba[p01 + c] as f32 * w01
                        + rgba[p10 + c] as f32 * w10
                        + rgba[p11 + c] as f32 * w11;
                    out[c * plane + idx] = v * inv255;
                }
            }
        }
    }
    Ok(())
}

/// 将原始 RGBA_8888 字节等比 Letterbox 到 384×224 RGB CHW `[0.0, 1.0]`（纯黑补边）。
///
/// 缩小场景采用盒式面积平均（对齐 OpenCV `INTER_AREA`），避免细 UI 边线在剧烈下采样时混叠；
/// 放大或等比场景回退双线性采样。
pub fn letterbox_rgba_to_nchw(rgba: &[u8], w: u32, h: u32) -> Result<Vec<f32>, UiEncoderError> {
    let mut out = vec![0.0f32; TARGET_NCHW_LEN];
    letterbox_rgba_to_nchw_into(rgba, w, h, &mut out)?;
    Ok(out)
}

/// 进程级共享 ORT Environment（UiEncoder、OCR 与 Combat V7 共用同一 `libonnxruntime.so`，
/// 避免重复 `ort::init_from` 冲突；失败时不缓存错误，允许后续恢复重试）。
pub(crate) fn shared_ort_env(ort_lib_path: &str) -> Result<Environment, String> {
    let mut guard = ORT_ENV.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = guard.as_ref() {
        return Ok(env.clone());
    }
    let env = ort::init_from(ort_lib_path)
        .map_err(|e| format!("ort::init_from({ort_lib_path}): {e}"))?
        .build()
        .map_err(|e| format!("Environment::build: {e}"))?;
    *guard = Some(env.clone());
    Ok(env)
}

fn ensure_ort_env(ort_lib_path: &str) -> Result<Environment, UiEncoderError> {
    shared_ort_env(ort_lib_path).map_err(UiEncoderError::InitFailed)
}

/// 将 MowerUIEncoder 的规范状态名映射到当前静态刷图 FSM（NAV_1_7）的屏名。
/// 保持其余状态原名透传，便于后续新任务直接消费规范状态名。
pub fn map_encoder_state_to_nav(state: &str) -> &str {
    match state {
        "terminal_main_theme" => "maintheme",
        "chapter_cover" => "chapter_intro",
        "stage_map" => "ep01_map",
        "squad_prebattle" => "squad",
        "battle_running" => "battle",
        "battle_result_win" => "settlement",
        other => other,
    }
}

pub(crate) fn should_accept_prediction_with_thresholds(
    similarity: f32,
    second_similarity: f32,
    min_sim_accept: f32,
    domain_shift_min_sim: f32,
    domain_shift_min_margin: f32,
    domain_shift_max_danger_prob: f32,
    is_danger: bool,
    is_danger_or_pay: f32,
) -> bool {
    if is_danger || similarity >= min_sim_accept {
        return true;
    }
    let margin = similarity - second_similarity;
    similarity >= domain_shift_min_sim
        && margin >= domain_shift_min_margin
        && is_danger_or_pay < domain_shift_max_danger_prob
}

#[cfg(test)]
pub(crate) fn should_accept_prediction(
    similarity: f32,
    second_similarity: f32,
    min_sim_accept: f32,
    is_danger: bool,
    is_danger_or_pay: f32,
) -> bool {
    should_accept_prediction_with_thresholds(
        similarity,
        second_similarity,
        min_sim_accept,
        default_domain_shift_min_sim(),
        default_domain_shift_min_margin(),
        default_domain_shift_max_danger_prob(),
        is_danger,
        is_danger_or_pay,
    )
}

/// `UiEncoder` 内部可变运行时态：将 `Session` 与预分配 ~1 MB NCHW 输入缓冲合锁维护，
/// 避免每帧堆分配且杜绝双锁死锁风险。
struct UiEncoderRuntime {
    session: Session,
    input_buf: Vec<f32>,
}

/// UniFFI 导出的独立视觉编码器（既可单独供 Kotlin 影子/诊断模式调用，也可内嵌进 FarmEngine）。
#[derive(uniffi::Object)]
pub struct UiEncoder {
    runtime: Mutex<UiEncoderRuntime>,
    bank: PrototypeBank,
}

impl UiEncoder {
    /// 零拷贝切片版本，供 Rust 内部 `FarmEngine::on_frame` 直接复用。
    pub fn classify_rgba_slice(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<UiPrediction, UiEncoderError> {
        let t0 = Instant::now();
        let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        let UiEncoderRuntime { session, input_buf } = &mut *rt;
        letterbox_rgba_to_nchw_into(rgba, width, height, input_buf)?;
        let input =
            TensorRef::from_array_view(([1usize, 3, TARGET_H, TARGET_W], input_buf.as_slice()))
                .map_err(|e| UiEncoderError::InferenceFailed(format!("构造输入张量视图失败: {e}")))?;

        let outputs = session
            .run(ort::inputs!["image" => input])
            .map_err(|e| UiEncoderError::InferenceFailed(format!("Session::run 失败: {e}")))?;

        let (_emb_shape, emb_slice) = outputs["embedding"]
            .try_extract_tensor::<f32>()
            .map_err(|e| UiEncoderError::InferenceFailed(format!("读取 embedding 输出失败: {e}")))?;
        let (_flg_shape, flg_slice) = outputs["flags"]
            .try_extract_tensor::<f32>()
            .map_err(|e| UiEncoderError::InferenceFailed(format!("读取 flags 输出失败: {e}")))?;

        if emb_slice.len() != self.bank.dim || flg_slice.len() < 4 {
            return Err(UiEncoderError::InferenceFailed(format!(
                "输出维度异常: emb={} flags={}",
                emb_slice.len(),
                flg_slice.len()
            )));
        }

        // 保险起见确保单位 L2 范数
        let norm = emb_slice.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
        let emb_norm: Vec<f32> = emb_slice.iter().map(|v| v / norm).collect();

        let (raw_state, similarity, second_state, second_similarity) =
            self.bank.match_embedding(&emb_norm);

        let is_modal_overlay = flg_slice[0];
        let is_loading_trans = flg_slice[1];
        let is_danger_or_pay = flg_slice[2];
        let has_back_bar = flg_slice[3];

        let (screen, is_danger) =
            self.bank
                .decide_screen(&raw_state, similarity, second_similarity, is_danger_or_pay);

        let infer_ms = t0.elapsed().as_secs_f32() * 1000.0;
        Ok(UiPrediction {
            screen,
            raw_state,
            similarity,
            second_state,
            second_similarity,
            is_modal_overlay,
            is_loading_trans,
            is_danger_or_pay,
            has_back_bar,
            is_danger,
            infer_ms,
        })
    }

    pub fn summary(&self) -> String {
        format!(
            "UiEncoder {} ({} 屏 / {} 原型, sim>={:.2}, dng>={:.2})",
            self.bank.model_version,
            self.bank.states.len(),
            self.bank.proto_state_idx.len(),
            self.bank.min_sim_accept,
            self.bank.danger_prob_veto,
        )
    }
}

#[uniffi::export]
impl UiEncoder {
    #[uniffi::constructor]
    pub fn new(ort_lib_path: String, model_dir: String) -> Result<Self, UiEncoderError> {
        let env = ensure_ort_env(&ort_lib_path)?;
        let dir = Path::new(&model_dir);
        let meta_path = dir.join("model_meta.json");
        let proto_path = dir.join("prototypes.bin");
        let (bank, onnx_filename) = PrototypeBank::load(&meta_path, &proto_path)?;
        let onnx_path = dir.join(&onnx_filename);
        if !onnx_path.exists() {
            return Err(UiEncoderError::ModelLoadFailed(format!(
                "找不到 ONNX 模型: {}",
                onnx_path.display()
            )));
        }

        let session = Session::builder(&env)
            .map_err(|e| UiEncoderError::ModelLoadFailed(format!("Session::builder: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| UiEncoderError::ModelLoadFailed(format!("opt level: {e}")))?
            .with_intra_threads(2)
            .map_err(|e| UiEncoderError::ModelLoadFailed(format!("intra_threads: {e}")))?
            .with_inter_threads(1)
            .map_err(|e| UiEncoderError::ModelLoadFailed(format!("inter_threads: {e}")))?
            .with_intra_op_spinning(false)
            .map_err(|e| UiEncoderError::ModelLoadFailed(format!("spin control: {e}")))?
            .commit_from_file(&onnx_path)
            .map_err(|e| UiEncoderError::ModelLoadFailed(format!("加载 ONNX 失败: {e}")))?;

        Ok(UiEncoder {
            runtime: Mutex::new(UiEncoderRuntime {
                session,
                input_buf: vec![0.0f32; TARGET_NCHW_LEN],
            }),
            bank,
        })
    }

    pub fn classify_rgba(
        &self,
        frame: Vec<u8>,
        width: u32,
        height: u32,
    ) -> Result<UiPrediction, UiEncoderError> {
        self.classify_rgba_slice(&frame, width, height)
    }

    pub fn info(&self) -> String {
        self.summary()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_prototypes_bin_loads_cleanly() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/models/ui_encoder");
        let (bank, onnx_name) =
            PrototypeBank::load(&dir.join("model_meta.json"), &dir.join("prototypes.bin"))
                .expect("release prototypes.bin 应能正常加载");
        assert_eq!(bank.model_version, "v1.2");
        assert_eq!(bank.dim, 256);
        assert_eq!(bank.states.len(), 82);
        assert_eq!(bank.proto_state_idx.len(), 234);
        assert_eq!(bank.state_thresholds.len(), 4);
        assert_eq!(onnx_name, "mower_ui_encoder_fp32.onnx");
        assert!(dir.join(onnx_name).exists());
    }

    #[test]
    fn per_class_state_thresholds_enforce_home_and_danger_adjacent_guards() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/models/ui_encoder");
        let (bank, _) =
            PrototypeBank::load(&dir.join("model_meta.json"), &dir.join("prototypes.bin"))
                .expect("v1.2 prototypes 应能加载");

        // home 放宽至 min_sim_accept=0.644：新主题/新助理 sim=0.68 应直接放行
        let (scr, dng) = bank.decide_screen("home", 0.68, 0.45, 0.01);
        assert_eq!(scr.as_deref(), Some("home"));
        assert!(!dng);

        // mall_credit 收紧至 min_sim_accept=0.82 且 max_danger_prob=0.15：
        // 1) sim=0.80 虽高于全局 0.78，但低于覆写 0.82 且 margin 不足 -> 拒识
        let (scr, dng) = bank.decide_screen("mall_credit", 0.80, 0.70, 0.02);
        assert_eq!(scr, None);
        assert!(!dng);
        // 2) 即使 sim=0.90 达标，若 Head B 高危概率 >= 0.15 -> 仍拒识（严防高危采购页穿透）
        let (scr, dng) = bank.decide_screen("mall_credit", 0.90, 0.30, 0.20);
        assert_eq!(scr, None);
        assert!(!dng);
        // 3) 干净的信用商店高置信度帧 -> 正常放行
        let (scr, dng) = bank.decide_screen("mall_credit", 0.88, 0.40, 0.03);
        assert_eq!(scr.as_deref(), Some("mall_credit"));
        assert!(!dng);
        // 4) 真正的高危采购页依然触发双头熔断
        let (scr, dng) = bank.decide_screen("danger_mall_packs", 0.93, 0.45, 0.99);
        assert_eq!(scr.as_deref(), Some("danger_mall_packs"));
        assert!(dng);
    }

    #[test]
    fn letterbox_preserves_aspect_and_pads_black() {
        // 16x9 (160x90) -> scale = min(384/160=2.4, 224/90=2.488) = 2.4 -> nw=384, nh=216, y0=4
        let mut rgba = vec![0u8; 160 * 90 * 4];
        for px in rgba.chunks_exact_mut(4) {
            px[0] = 255;
            px[1] = 128;
            px[2] = 0;
            px[3] = 255;
        }
        let nchw = letterbox_rgba_to_nchw(&rgba, 160, 90).unwrap();
        assert_eq!(nchw.len(), 3 * TARGET_W * TARGET_H);
        // 顶部黑边行 y=0 应全 0
        assert_eq!(nchw[0], 0.0);
        // 中心像素 (y=112, x=192) 应约为 R=1.0, G≈0.502, B=0.0
        let plane = TARGET_W * TARGET_H;
        let idx = 112 * TARGET_W + 192;
        assert!((nchw[idx] - 1.0).abs() < 1e-3);
        assert!((nchw[plane + idx] - (128.0 / 255.0)).abs() < 1e-2);
        assert!(nchw[2 * plane + idx].abs() < 1e-3);
    }

    #[test]
    fn domain_shift_margin_accepts_clear_gap_and_rejects_ambiguous() {
        // 小号 terminal：sim=0.678 vs 2nd=0.373 (margin=0.305) → 放行
        assert!(should_accept_prediction(0.678, 0.373, 0.74, false, 0.0));
        // 4:3 battle_result_win：sim=0.690 vs 2nd=0.506 (margin=0.184) → 放行
        assert!(should_accept_prediction(0.690, 0.506, 0.74, false, 0.0));
        // 混淆样本 mall_credit vs danger_mall_certs：sim=0.665 vs 2nd=0.651 (margin=0.014) → 拒绝
        assert!(!should_accept_prediction(0.665, 0.651, 0.74, false, 0.0));
        // 未知过渡/教学对话：sim=0.624 vs 2nd=0.512 (margin=0.112) → 拒绝
        assert!(!should_accept_prediction(0.624, 0.512, 0.74, false, 0.0));
        // 高危概率偏高（>=0.25）即使 margin 大也不走域偏移放行
        assert!(!should_accept_prediction(0.68, 0.35, 0.74, false, 0.30));
    }

    #[test]
    fn overlay_prototypes_adds_new_state_and_matches_zero_retrain() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/models/ui_encoder");
        let (mut bank, _) =
            PrototypeBank::load(&dir.join("model_meta.json"), &dir.join("prototypes.bin"))
                .expect("base prototypes 应可加载");
        let base_states = bank.states.len();
        let base_protos = bank.proto_state_idx.len();

        // 构造一个 256 维单位向量作为新活动界面的增量原型
        let mut custom = vec![0.0f32; bank.dim];
        custom[0] = 0.6;
        custom[1] = 0.8;
        let tmp = std::env::temp_dir().join("mower_test_overlay_prototypes.json");
        let payload = serde_json::json!({
            "states": {
                "event_new_2027": [custom],
                "terminal": [vec![1.0f32; bank.dim]],
            }
        });
        std::fs::write(&tmp, payload.to_string()).unwrap();
        let added = bank.merge_overlay_json(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(added, 2);
        assert_eq!(bank.states.len(), base_states + 1);
        assert_eq!(bank.proto_state_idx.len(), base_protos + 2);
        let mut q = vec![0.0f32; bank.dim];
        q[0] = 0.6;
        q[1] = 0.8;
        let (pred, sim, _, _) = bank.match_embedding(&q);
        assert_eq!(pred, "event_new_2027");
        assert!((sim - 1.0).abs() < 1e-4);
    }

    #[test]
    fn live_onnx_inference_smoke_when_ort_dylib_present() {
        let Ok(ort_path) = std::env::var("ORT_DYLIB_PATH") else {
            return;
        };
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/models/ui_encoder");
        let enc = UiEncoder::new(ort_path, dir.to_string_lossy().into_owned())
            .expect("UiEncoder 应能在桌面 ORT 上初始化");
        // 纯黑无意义画面：不得误报为有效游戏状态，且延迟应在合理范围内
        let black = vec![0u8; 640 * 360 * 4];
        let pred = enc.classify_rgba(black, 640, 360).expect("ONNX 推理应成功");
        assert!(pred.infer_ms < 500.0, "单帧耗时异常: {}ms", pred.infer_ms);
        assert!(pred.is_modal_overlay >= 0.0 && pred.is_modal_overlay <= 1.0);
        assert!(pred.is_danger_or_pay >= 0.0 && pred.is_danger_or_pay <= 1.0);
    }

    #[test]
    fn letterbox_into_preallocated_buffer_matches_allocating_version_bit_for_bit() {
        let mut reused = vec![f32::NAN; TARGET_NCHW_LEN];

        // 1) 缩小路径 (scale < 1.0)：640x360 -> 384x216 + 上下纯黑补边
        let mut down_rgba = vec![0u8; 640 * 360 * 4];
        for (i, px) in down_rgba.chunks_exact_mut(4).enumerate() {
            px[0] = (i % 251) as u8;
            px[1] = ((i * 7) % 251) as u8;
            px[2] = ((i * 13) % 251) as u8;
            px[3] = 255;
        }
        let expected_down = letterbox_rgba_to_nchw(&down_rgba, 640, 360).unwrap();
        letterbox_rgba_to_nchw_into(&down_rgba, 640, 360, &mut reused).unwrap();
        assert_eq!(reused.len(), expected_down.len());
        for (a, b) in reused.iter().zip(expected_down.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // 2) 放大路径 (scale >= 1.0) 且切换为不同宽高比（4:3 160x120 -> 左右黑边），验证脏缓冲被彻底清零
        reused.fill(999.0);
        let mut up_rgba = vec![0u8; 160 * 120 * 4];
        for (i, px) in up_rgba.chunks_exact_mut(4).enumerate() {
            px[0] = ((i * 3) % 255) as u8;
            px[1] = ((i * 11) % 255) as u8;
            px[2] = ((i * 17) % 255) as u8;
            px[3] = 255;
        }
        let expected_up = letterbox_rgba_to_nchw(&up_rgba, 160, 120).unwrap();
        letterbox_rgba_to_nchw_into(&up_rgba, 160, 120, &mut reused).unwrap();
        for (a, b) in reused.iter().zip(expected_up.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        // 左黑边列必须为精确 0.0
        assert_eq!(reused[0], 0.0);

        // 3) 缓冲长度不足时返回 InvalidFrame 而非 panic
        let mut short = vec![0.0f32; 16];
        assert!(matches!(
            letterbox_rgba_to_nchw_into(&up_rgba, 160, 120, &mut short),
            Err(UiEncoderError::InvalidFrame(_))
        ));
    }
}
