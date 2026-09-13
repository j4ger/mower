//! 感知目标（ADR-0004）：识别层的统一抽象。
//!
//! 与旧方案（`perception.rs` 的全局锚区投票 + `locate.rs` 的先验模板）相比，
//! 这里改的是**问法**：不再问"整屏像不像 X"，而是问"只存在于 X 的那个东西在不在"。
//! 局部目标 + 布尔规则的组合天然免疫三类真机失败——动画区、覆盖层、随机内容。
//!
//! 三条硬约束（都是 ADR-0004 的决策）：
//!
//! 1. **输出只有找到 / 没找到**（[Outcome]），没有"猜一个位置"。没找到不是错误而是
//!    正常结果，路由层视作守卫失败——`宁停不乱点`在感知层的落点。
//! 2. **验收靠唯一性而非概率**：最高解要过阈值，还要**领先次优非重叠解一个 margin**。
//!    动画/立绘/覆盖层制造的是"到处都像"，在 margin 下自然落成 Miss。
//! 3. **几何用「锚点 + 短边 S 为单位」**，素材记源自尺寸、匹配前按 `S_now/S_src` 重采样。
//!    这样尺寸与比例两个维度同时覆盖（不把帧压成固定画布），且尺寸不符时是显式 Miss
//!    而不是静默错配。
//!
//! 前提：**UI 轴对齐**，故不需要旋转不变性——这也是后续自研特征匹配能做得比
//! ORB/SIFT 小得多的原因（只需 (dx, dy, scale) 三自由度）。

use std::collections::HashMap;

// ---------- 几何 ----------

/// 锚点：目标中心相对帧的哪个基准点定位。
///
/// 用「锚点 + 短边单位偏移」而不是 `x/w, y/h` 各自归一化：后者的靠右/靠下元素会随
/// 宽高比漂移，前者不会（游戏 UI 通常按短边缩放）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Anchor {
    LeftTop,
    TopCenter,
    RightTop,
    LeftCenter,
    Center,
    RightCenter,
    LeftBottom,
    BottomCenter,
    RightBottom,
}

impl Anchor {
    fn parse(s: &str) -> Result<Self, String> {
        Ok(match s {
            "lt" => Anchor::LeftTop,
            "tc" => Anchor::TopCenter,
            "rt" => Anchor::RightTop,
            "lc" => Anchor::LeftCenter,
            "c" => Anchor::Center,
            "rc" => Anchor::RightCenter,
            "lb" => Anchor::LeftBottom,
            "bc" => Anchor::BottomCenter,
            "rb" => Anchor::RightBottom,
            other => return Err(format!("未知锚点 {other}（可用 lt/tc/rt/lc/c/rc/lb/bc/rb）")),
        })
    }

    /// 锚点在帧内的像素坐标。`s` 为短边（min(w,h)）。
    fn point(self, w: f64, h: f64) -> (f64, f64) {
        match self {
            Anchor::LeftTop => (0.0, 0.0),
            Anchor::TopCenter => (w / 2.0, 0.0),
            Anchor::RightTop => (w, 0.0),
            Anchor::LeftCenter => (0.0, h / 2.0),
            Anchor::Center => (w / 2.0, h / 2.0),
            Anchor::RightCenter => (w, h / 2.0),
            Anchor::LeftBottom => (0.0, h),
            Anchor::BottomCenter => (w / 2.0, h),
            Anchor::RightBottom => (w, h),
        }
    }
}

/// 归一化矩形（左上原点，[0,1] 空间）。结果一律用归一化坐标，供注入边界换算。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub fn center(&self) -> (f64, f64) {
        (self.x + self.w / 2.0, self.y + self.h / 2.0)
    }
}

// ---------- 目标 ----------

/// 匹配策略。策略是**固定代码**（少数几种、可测），参数才是数据。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    /// 零均值归一化互相关（默认）。
    Ncc,
    /// 平均绝对差（沿用旧 `locate.rs` 的判据，对亮度偏移更稳）。
    Mad,
}

/// 没找到的原因。**类型化**是为了日志与面板可操作性（借 FGA 的 ExitReason 思路）：
/// "太暗导致分数不够"和"有两个一样像的所以不敢点"是完全不同的现场。
#[derive(Clone, Debug, PartialEq)]
pub enum Miss {
    /// 区域内没有任何位置达到阈值。
    WeakEvidence { best: f64, threshold: f64 },
    /// 达到阈值，但次优解同样好 → 无法唯一确定，宁停。
    Ambiguous { best: f64, second: f64, margin: f64 },
    /// 素材与当前帧尺度差异过大（跨设备未重采/未适配）。
    ScaleMismatch { src_short: f64, now_short: f64 },
    /// 搜索域退化（越界、过小等），属于素材参数问题。
    Degenerate(String),
}

/// 命中结果。
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub rect: Rect,
    pub center: (f64, f64),
    /// 策略给出的分数（NCC ∈ [-1,1]，MAD 为差值故越小越好，见 [Hit::better_than]）。
    pub score: f64,
    /// 与次优非重叠解的差距（唯一性证据）。
    pub margin: f64,
    pub scale: f64,
}

impl Hit {
    /// 分数是否"更好"。两种策略方向相反，这里收口，避免调用点各自记方向。
    pub fn better_than(&self, other: f64, strategy: Strategy) -> bool {
        match strategy {
            Strategy::Ncc => self.score > other,
            Strategy::Mad => self.score < other,
        }
    }
}

/// 一个感知目标 = 素材 + 搜索域 + 策略 + 验收。
#[derive(Clone, Debug)]
pub struct Target {
    pub name: String,
    /// 来源标签（哪个层级/哪个文件来的），日志与排查用。
    pub source: String,
    pub anchor: Anchor,
    /// 中心相对锚点的偏移，单位 = 短边 S 的千分比。
    pub dx: i32,
    pub dy: i32,
    /// 素材在短边 S 单位下的尺寸（千分比）。
    pub sw: i32,
    pub sh: i32,
    /// 搜索半径（短边 S 千分比）。以锚点+偏移为中心。
    pub search: i32,
    /// 相对源尺度的候选尺度（默认仅 1.0）。UI 轴对齐，故不需要旋转候选。
    pub scales: Vec<f64>,
    pub strategy: Strategy,
    pub threshold: f64,
    /// 与次优解的最小差距（唯一性要求）。设为 0 表示允许不唯一。
    pub margin: f64,
    pub src_w: u32,
    pub src_h: u32,
    pub patch_w: u32,
    pub patch_h: u32,
    pub luma: Vec<u8>,
    /// 可选遮罩（0 = 忽略该像素）：用于遮蔽动画区、随机立绘等动态内容。
    pub mask: Option<Vec<u8>>,
}

impl Target {
    fn src_short(&self) -> f64 {
        self.src_w.min(self.src_h) as f64
    }

    /// 素材在源帧下的像素尺寸（由千分比与源短边推出），用于校验载荷长度。
    fn patch_px_from_permille(&self) -> (u32, u32) {
        let s = self.src_short();
        (
            (self.sw as f64 / 1000.0 * s).round().max(1.0) as u32,
            (self.sh as f64 / 1000.0 * s).round().max(1.0) as u32,
        )
    }
}

// ---------- 素材格式与分层加载 ----------

/// 解析一个目标素材 blob。
///
/// 格式：`key value...` 行（`#` 起头为注释），空行后是二进制载荷：
/// 先 patch 亮度面（`patch_w × patch_h`），若有 `mask` 声明则紧跟同尺寸遮罩。
///
/// 位置类数值用**短边千分比整数**（如 `offset -60 -50` = -0.060·S, -0.050·S），
/// 便于手写与 diff，也避免浮点格式化噪声。
pub fn parse_target(blob: &[u8], source: &str) -> Result<Target, String> {
    // 找头部与载荷的分界：第一个空行
    let mut split = None;
    let mut i = 0usize;
    while i < blob.len() {
        if blob[i] == b'\n' {
            let line_start = blob[..i].iter().rposition(|&b| b == b'\n').map(|p| p + 1).unwrap_or(0);
            if blob[line_start..i].iter().all(|&b| b == b'\r' || b == b' ') {
                split = Some(i + 1);
                break;
            }
        }
        i += 1;
    }
    let header_end = split.ok_or("目标素材缺少头部与载荷之间的空行")?;
    let header = std::str::from_utf8(&blob[..header_end]).map_err(|e| format!("头部非 UTF-8: {e}"))?;

    let mut name: Option<String> = None;
    let mut anchor: Option<Anchor> = None;
    let mut offset: Option<(i32, i32)> = None;
    let mut size: Option<(i32, i32)> = None;
    let mut search = 250i32;
    let mut scales = vec![1.0f64];
    let mut strategy = Strategy::Ncc;
    let mut threshold = 0.60f64;
    let mut margin = 0.10f64;
    let mut src: Option<(u32, u32)> = None;
    let mut patch: Option<(u32, u32)> = None;
    let mut mask_dims: Option<(u32, u32)> = None;

    for raw in header.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let key = it.next().unwrap();
        let nums = |it: &mut std::str::SplitWhitespace| -> Result<Vec<i64>, String> {
            it.map(|v| v.parse::<i64>().map_err(|e| format!("{key}: 数值 {v} 非法 {e}")))
                .collect()
        };
        match key {
            "name" => name = Some(it.next().ok_or("name 缺值")?.to_string()),
            "anchor" => anchor = Some(Anchor::parse(it.next().ok_or("anchor 缺值")?)?),
            "offset" => {
                let v = nums(&mut it)?;
                if v.len() != 2 { return Err("offset 需要 2 个数值".into()); }
                offset = Some((v[0] as i32, v[1] as i32));
            }
            "size" => {
                let v = nums(&mut it)?;
                if v.len() != 2 { return Err("size 需要 2 个数值".into()); }
                size = Some((v[0] as i32, v[1] as i32));
            }
            "search" => search = nums(&mut it)?.first().copied().unwrap_or(250) as i32,
            "scales" => {
                scales = it.map(|v| v.parse::<f64>().map_err(|e| format!("scales 非法 {e}")))
                    .collect::<Result<Vec<_>, _>>()?;
                if scales.is_empty() { scales = vec![1.0]; }
            }
            "strategy" => {
                strategy = match it.next().ok_or("strategy 缺值")? {
                    "ncc" => Strategy::Ncc,
                    "mad" => Strategy::Mad,
                    o => return Err(format!("未知策略 {o}（ncc/mad）")),
                }
            }
            "threshold" => threshold = nums(&mut it)?.first().copied().unwrap_or(60) as f64 / 100.0,
            "margin" => margin = nums(&mut it)?.first().copied().unwrap_or(10) as f64 / 100.0,
            "src" => {
                let v = nums(&mut it)?;
                if v.len() != 2 { return Err("src 需要 2 个数值".into()); }
                src = Some((v[0] as u32, v[1] as u32));
            }
            "patch" => {
                let v = nums(&mut it)?;
                if v.len() != 2 { return Err("patch 需要 2 个数值".into()); }
                patch = Some((v[0] as u32, v[1] as u32));
            }
            "mask" => {
                let v = nums(&mut it)?;
                if v.len() != 2 { return Err("mask 需要 2 个数值".into()); }
                mask_dims = Some((v[0] as u32, v[1] as u32));
            }
            other => return Err(format!("未知键 {other}")),
        }
    }

    let name = name.ok_or("缺 name")?;
    let anchor = anchor.ok_or("缺 anchor")?;
    let (dx, dy) = offset.ok_or("缺 offset")?;
    let (sw, sh) = size.ok_or("缺 size")?;
    let (src_w, src_h) = src.ok_or("缺 src")?;
    let (patch_w, patch_h) = patch.ok_or("缺 patch")?;

    let t = Target {
        name: name.clone(), source: source.to_string(), anchor, dx, dy, sw, sh, search, scales,
        strategy, threshold, margin, src_w, src_h, patch_w, patch_h,
        luma: Vec::new(), mask: None,
    };

    // 载荷长度与千分比尺寸必须自洽：不自洽说明素材与声明不是同一套，直接拒绝。
    let (exp_w, exp_h) = t.patch_px_from_permille();
    if (exp_w, exp_h) != (patch_w, patch_h) {
        return Err(format!(
            "{name}: patch 声明 {patch_w}×{patch_h} 与 size/src 推出的 {exp_w}×{exp_h} 不符"
        ));
    }

    let body = &blob[header_end..];
    let need = (patch_w * patch_h) as usize;
    let mask_need = mask_dims.map(|(w, h)| (w * h) as usize).unwrap_or(0);
    if body.len() != need + mask_need {
        return Err(format!("{name}: 载荷 {} 字节，期望 {need}+{mask_need}", body.len()));
    }
    let luma = body[..need].to_vec();
    let mask = if mask_need > 0 {
        let (mw, mh) = mask_dims.unwrap();
        if (mw, mh) != (patch_w, patch_h) {
            return Err(format!("{name}: mask 尺寸 {mw}×{mh} 与 patch 不一致"));
        }
        Some(body[need..].to_vec())
    } else {
        None
    };

    // 零方差素材无法定位（沿用旧 locate 的门槛）；带 mask 的按参与像素算。
    if variance(&luma, mask.as_deref()) < 4.0 {
        return Err(format!("{name}: 素材方差过小，无法定位"));
    }

    Ok(Target { luma, mask, ..t })
}

fn variance(luma: &[u8], mask: Option<&[u8]>) -> f64 {
    let mut n = 0usize;
    let mut sum = 0.0;
    let mut sq = 0.0;
    for (i, &v) in luma.iter().enumerate() {
        if mask.map(|m| m[i] == 0).unwrap_or(false) {
            continue;
        }
        n += 1;
        sum += v as f64;
        sq += (v as f64) * (v as f64);
    }
    if n == 0 {
        return 0.0;
    }
    let mean = sum / n as f64;
    sq / n as f64 - mean * mean
}

/// 目标集。分层加载：**后到的同名目标覆盖先到的**，并保留来源标签，
/// 于是 `default → device/aspect → client → user overlay` 只需按优先级传 blob 列表。
#[derive(Clone, Debug, Default)]
pub struct TargetSet {
    targets: Vec<Target>,
}

impl TargetSet {
    pub fn from_blobs(blobs: Vec<(String, Vec<u8>)>) -> Result<Self, String> {
        let mut targets: Vec<Target> = Vec::new();
        for (source, blob) in blobs {
            let t = parse_target(&blob, &source)?;
            if let Some(slot) = targets.iter_mut().find(|x| x.name == t.name) {
                *slot = t; // 覆盖：高优先级来源在列表后面
            } else {
                targets.push(t);
            }
        }
        Ok(TargetSet { targets })
    }

    pub fn get(&self, name: &str) -> Option<&Target> {
        self.targets.iter().find(|t| t.name == name)
    }

    pub fn names(&self) -> Vec<&str> {
        self.targets.iter().map(|t| t.name.as_str()).collect()
    }

    pub fn len(&self) -> usize {
        self.targets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }
}

// ---------- 帧 ----------

/// 一帧的亮度面 + 尺寸。与旧实现一致：**帧不过 Kotlin 的 Bitmap**，Rust 侧只收字节。
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    pub luma: &'a [u8],
    pub w: u32,
    pub h: u32,
}

impl<'a> Frame<'a> {
    pub fn short(&self) -> f64 {
        self.w.min(self.h) as f64
    }
}

/// RGBA → 亮度（Rec.601，整数除法）。
///
/// 与 Rust 侧其余部分、以及离线采集工具必须**逐位一致**：工具算出的素材亮度面直接
/// 参与匹配，公式若有偏差就是系统性失配。这条不变式由 `training/collect/percept.py`
/// 的 `--self-test` 与核心的 `rgba_to_luma_reference` 测试共同钉住。
pub fn rgba_to_luma(frame: &[u8]) -> Vec<u8> {
    frame
        .chunks_exact(4)
        .map(|px| ((px[0] as u32 * 299 + px[1] as u32 * 587 + px[2] as u32 * 114) / 1000) as u8)
        .collect()
}

/// 决策壳眼里的"感知面"：一帧 + 目标集，按名解算。
///
/// 这是 percept 与 FSM 的**唯一接缝**：FSM 只说"要目标 X、给个先验"，不知道匹配是怎么
/// 做的；匹配的升级（mask、金字塔、将来的特征匹配）都不会漏到决策层。
pub struct PerceptView<'a> {
    pub frame: Frame<'a>,
    pub set: &'a TargetSet,
}

impl PerceptView<'_> {
    /// 解算一个目标，返回归一化中心；未命中时给出**可读原因**（直接进决策日志）。
    pub fn resolve_named(&self, name: &str, prior: Option<(f64, f64)>) -> Result<(f64, f64), String> {
        let Some(t) = self.set.get(name) else {
            return Err(format!("目标 {name} 未定义"));
        };
        let q = Query { prior, radius: None };
        match resolve(t, &self.frame, &q) {
            Outcome::Hit(h) => Ok(h.center),
            Outcome::Miss(m) => Err(format!("{name} {m:?}")),
        }
    }
}

// ---------- 匹配 ----------

/// 区域缩放：**只允许降采样，从不放大**。
///
/// 这是被测试逼出来的设计。原先"把素材重采样到当前帧尺度"在帧比素材密时会**放大**素材，
/// 而放大不会凭空恢复细节：素材是高频图案（文字、图标描边）时，放大后的模糊版本与帧里
/// 清晰渲染的版本相关性很差——实测 1.33× 放大让 NCC 从 ~1.0 掉到 0.34，直接判 Miss。
///
/// 改法：**在两侧里更粗的那一侧比较**。帧比素材密（k>1）就把帧的搜索区域按 k 降采样，
/// 素材保持原样；帧比素材粗（k<1）就把素材按 k 降采样、帧保持原样。于是任何一侧都不需要
/// 凭空造细节，而且 k>1 时搜索面积按 k² 缩小、反而更快。
fn work_scales(k: f64) -> (f64, f64) {
    (k.max(1.0), k.min(1.0)) // (区域缩放, 素材缩放)
}

/// 一帧上抠出来的搜索区域 + 自身原点（帧坐标），便于把命中位置映射回帧坐标。
struct Region {
    x0: i64,
    y0: i64,
    w: u32,
    h: u32,
    data: Vec<u8>,
}

impl Region {
    fn extract(frame: &Frame, x0: i64, y0: i64, x1: i64, y1: i64) -> Region {
        let x0 = x0.clamp(0, frame.w as i64 - 1);
        let y0 = y0.clamp(0, frame.h as i64 - 1);
        let x1 = x1.clamp(x0 + 1, frame.w as i64);
        let y1 = y1.clamp(y0 + 1, frame.h as i64);
        let (w, h) = ((x1 - x0) as u32, (y1 - y0) as u32);
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            let row = ((y0 as u32 + y) * frame.w) as usize + x0 as usize;
            data.extend_from_slice(&frame.luma[row..row + w as usize]);
        }
        Region { x0, y0, w, h, data }
    }
}

/// 盒式降采样（面积平均）。**必须是面积平均而不是双线性取样**：后者在整数倍以下
/// 的缩放里不做低通，会把高频图案混叠进来——实测会让周期纹理在粗扫阶段锁到错误相位。
fn downsample_box(src: &[u8], w: u32, h: u32, factor: f64) -> (Vec<u8>, u32, u32) {
    if factor <= 1.0001 {
        return (src.to_vec(), w, h);
    }
    let dw = ((w as f64 / factor).round() as u32).max(1);
    let dh = ((h as f64 / factor).round() as u32).max(1);
    let mut out = Vec::with_capacity((dw * dh) as usize);
    for y in 0..dh {
        let sy0 = (y as f64 * h as f64 / dh as f64).floor() as u32;
        let sy1 = (((y + 1) as f64 * h as f64 / dh as f64).ceil() as u32).clamp(sy0 + 1, h);
        for x in 0..dw {
            let sx0 = (x as f64 * w as f64 / dw as f64).floor() as u32;
            let sx1 = (((x + 1) as f64 * w as f64 / dw as f64).ceil() as u32).clamp(sx0 + 1, w);
            let mut acc = 0u32;
            let mut n = 0u32;
            for sy in sy0..sy1 {
                let base = (sy * w) as usize;
                for sx in sx0..sx1 {
                    acc += src[base + sx as usize] as u32;
                    n += 1;
                }
            }
            out.push((acc / n.max(1)) as u8);
        }
    }
    (out, dw, dh)
}

/// 查询参数。
///
/// `prior`：归一化先验中心，覆盖素材自带的锚点定位（"上次在这儿找到过"）；
/// `radius`：归一化短边单位的搜索半径覆盖值。
///
/// 两者要一起用才有意义：只给 `prior` 而不收窄 `radius`，重复 UI（一屏里多个同样像的
/// 按钮）依然会在窗口内打平、被判 Ambiguous。**位置缓存与重同步都属于"我知道大概在哪"
/// 的场景，应当同时给出先验与收紧的半径。**
#[derive(Clone, Copy, Debug, Default)]
pub struct Query {
    pub prior: Option<(f64, f64)>,
    pub radius: Option<f64>,
}

/// 在帧上解算一个目标。
pub fn resolve(target: &Target, frame: &Frame, q: &Query) -> Outcome {
    let s_now = frame.short();
    let s_src = target.src_short();

    // 尺度差过大直接拒绝：跨设备未重采的素材，宁可 Miss 也不静默错配。
    let base = s_now / s_src;
    if !(0.5..=2.0).contains(&base) {
        return Outcome::Miss(Miss::ScaleMismatch { src_short: s_src, now_short: s_now });
    }

    let (cx, cy) = match q.prior {
        Some(p) => (p.0 * frame.w as f64, p.1 * frame.h as f64),
        None => {
            let (ax, ay) = target.anchor.point(frame.w as f64, frame.h as f64);
            (
                ax + target.dx as f64 / 1000.0 * s_now,
                ay + target.dy as f64 / 1000.0 * s_now,
            )
        }
    };
    let radius = q
        .radius
        .map(|r| r * s_now)
        .unwrap_or(target.search as f64 / 1000.0 * s_now)
        .max(2.0);

    let mut best: Option<Hit> = None;
    let mut runner = initial(target.strategy);

    for &s in &target.scales {
        let k = base * s;
        let (region_scale, tpl_scale) = work_scales(k);
        let tw = (target.patch_w as f64 * tpl_scale).round().max(2.0) as u32;
        let th = (target.patch_h as f64 * tpl_scale).round().max(2.0) as u32;
        let tpl = downsample_box(&target.luma, target.patch_w, target.patch_h, 1.0 / tpl_scale).0;
        let msk = target
            .mask
            .as_ref()
            .map(|m| downsample_box(m, target.patch_w, target.patch_h, 1.0 / tpl_scale).0);

        // 搜索区域（帧坐标）→ 按 region_scale 降采样后作为工作面
        let mut hw = tw as f64 * region_scale / 2.0;
        let mut hh = th as f64 * region_scale / 2.0;
        if hw < 1.0 { hw = 1.0; }
        if hh < 1.0 { hh = 1.0; }
        let region = Region::extract(
            frame,
            (cx - radius - hw) as i64,
            (cy - radius - hh) as i64,
            (cx + radius + hw).ceil() as i64,
            (cy + radius + hh).ceil() as i64,
        );
        let (work, ww, wh) = downsample_box(&region.data, region.w, region.h, region_scale);
        if ww < tw || wh < th {
            continue;
        }

        let (bc, bx, by, second) = scan(target, &work, ww, wh, &tpl, msk.as_deref(), tw, th);
        // 工作面坐标 → 帧坐标
        let fx = region.x0 as f64 + (bx + tw as f64 / 2.0) * region_scale;
        let fy = region.y0 as f64 + (by + th as f64 / 2.0) * region_scale;

        if let Some(h) = best.as_ref() {
            // 现有解更好就保留，只有候选确实更优才替换（这里曾漏成 `!h.better_than`
            // ——比较反了，于是声明多个 scales 的素材静默退化成"取最差档"：
            // 症状是"明明把正确尺度写进候选了，反而认不出来"。单尺度不受影响，
            // 所以潜伏了很久，直到离线画布模型台扫多尺度组合才暴露）。
            if h.better_than(bc, target.strategy) {
                continue;
            }
            runner = best_max(runner, second, target.strategy);
        } else {
            runner = second;
        }
        best = Some(Hit {
            rect: Rect {
                x: (fx - tw as f64 * region_scale / 2.0) / frame.w as f64,
                y: (fy - th as f64 * region_scale / 2.0) / frame.h as f64,
                w: tw as f64 * region_scale / frame.w as f64,
                h: th as f64 * region_scale / frame.h as f64,
            },
            center: (fx / frame.w as f64, fy / frame.h as f64),
            score: bc,
            margin: 0.0,
            scale: k,
        });
    }

    let Some(mut hit) = best else {
        return Outcome::Miss(Miss::WeakEvidence {
            best: initial(target.strategy),
            threshold: target.threshold,
        });
    };

    let pass = match target.strategy {
        Strategy::Ncc => hit.score >= target.threshold,
        Strategy::Mad => hit.score <= target.threshold,
    };
    if !pass {
        return Outcome::Miss(Miss::WeakEvidence { best: hit.score, threshold: target.threshold });
    }

    hit.margin = match target.strategy {
        Strategy::Ncc => hit.score - runner,
        Strategy::Mad => runner - hit.score,
    };
    if target.margin > 0.0 && hit.margin < target.margin {
        return Outcome::Miss(Miss::Ambiguous {
            best: hit.score,
            second: runner,
            margin: target.margin,
        });
    }
    Outcome::Hit(hit)
}

fn best_max(a: f64, b: f64, strategy: Strategy) -> f64 {
    match strategy {
        Strategy::Ncc => a.max(b),
        Strategy::Mad => a.min(b),
    }
}

/// 在 `work`（`ww × wh` 的亮度面）上搜索 `tpl`（`tw × th`）。
///
/// 两段式：**先在 4× 金字塔层穷举**（等步长粗扫在有周期性纹理时会锁到错误相位——实测
/// 条纹图案被锁偏 17px），再回到全分辨率在候选附近精修。返回
/// `(best, best_x, best_y, second)`，坐标为模板左上角。
#[allow(clippy::too_many_arguments)]
fn scan(
    target: &Target,
    work: &[u8],
    ww: u32,
    wh: u32,
    tpl: &[u8],
    mask: Option<&[u8]>,
    tw: u32,
    th: u32,
) -> (f64, f64, f64, f64) {
    let max_x = (ww - tw) as f64;
    let max_y = (wh - th) as f64;
    if max_x < 0.0 || max_y < 0.0 {
        return (initial(target.strategy), 0.0, 0.0, initial(target.strategy));
    }

    // 金字塔层：因子取 4 与"模板最小边/4"的较小者，保证粗层模板仍有结构
    let d = ((tw.min(th) as f64 / 4.0).floor() as f64).clamp(1.0, 4.0);
    let (coarse_work, cw, ch) = downsample_box(work, ww, wh, d);
    let (coarse_tpl, ctw, cth) = downsample_box(tpl, tw, th, d);
    let coarse_msk = mask.map(|m| downsample_box(m, tw, th, d).0);
    let cmax_x = cw.saturating_sub(ctw) as f64;
    let cmax_y = ch.saturating_sub(cth) as f64;

    // 粗层穷举（步长 1）
    let mut cbest = initial(target.strategy);
    let mut cbx = 0.0;
    let mut cby = 0.0;
    let mut y = 0.0;
    while y <= cmax_y {
        let mut x = 0.0;
        while x <= cmax_x {
            let sc = score(target, &coarse_work, cw, &coarse_tpl, coarse_msk.as_deref(), ctw, cth, x, y);
            if is_better(sc, cbest, target.strategy) {
                cbest = sc;
                cbx = x;
                cby = y;
            }
            x += 1.0;
        }
        y += 1.0;
    }

    // 粗层次优（排除最佳解邻域）——用于唯一性判据
    let cexcl = (ctw.min(cth) as f64 / 2.0).max(2.0);
    let mut csecond = initial(target.strategy);
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut y2 = 0.0;
    while y2 <= cmax_y {
        let mut x2 = 0.0;
        while x2 <= cmax_x {
            if (x2 - cbx).abs() > cexcl || (y2 - cby).abs() > cexcl {
                let sc = score(target, &coarse_work, cw, &coarse_tpl, coarse_msk.as_deref(), ctw, cth, x2, y2);
                if is_better(sc, csecond, target.strategy) {
                    csecond = sc;
                    sx = x2;
                    sy = y2;
                }
            }
            x2 += 1.0;
        }
        y2 += 1.0;
    }

    // 全分辨率精修：粗层 1px 对应全分辨率 d px，取 ±d 邻域
    let mut best = initial(target.strategy);
    let mut bx = 0.0;
    let mut by = 0.0;
    let rx0 = (cbx * d - d).max(0.0);
    let ry0 = (cby * d - d).max(0.0);
    let rx1 = (cbx * d + d).min(max_x);
    let ry1 = (cby * d + d).min(max_y);
    let mut ry = ry0;
    while ry <= ry1 {
        let mut rx = rx0;
        while rx <= rx1 {
            let sc = score(target, work, ww, tpl, mask, tw, th, rx, ry);
            if is_better(sc, best, target.strategy) {
                best = sc;
                bx = rx;
                by = ry;
            }
            rx += 1.0;
        }
        ry += 1.0;
    }

    // 次优解：把粗层次优候选映射到全分辨率并精修，保证 margin 是"同一把尺子"量出来的
    let srx0 = (sx * d - d).max(0.0);
    let sry0 = (sy * d - d).max(0.0);
    let srx1 = (sx * d + d).min(max_x);
    let sry1 = (sy * d + d).min(max_y);
    let mut second = initial(target.strategy);
    let mut ry = sry0;
    while ry <= sry1 {
        let mut rx = srx0;
        while rx <= srx1 {
            if (rx - bx).abs() > (tw.min(th) as f64 / 2.0).max(4.0)
                || (ry - by).abs() > (th.min(tw) as f64 / 2.0).max(4.0)
            {
                let sc = score(target, work, ww, tpl, mask, tw, th, rx, ry);
                if is_better(sc, second, target.strategy) {
                    second = sc;
                }
            }
            rx += 1.0;
        }
        ry += 1.0;
    }
    if is_better(csecond, second, target.strategy) && csecond != initial(target.strategy) {
        // 粗层次优若好于精修结果，说明它落在了精修邻域之外，取更保守的那个
        second = best_max(second, csecond, target.strategy);
    }

    // 亚像素：在相关曲面上做抛物线拟合。落点精度直接影响点击命中率，
    // 而整数像素在最坏情况下有 ±0.5px 的偏差，白拿的精度没理由不要。
    // 贴边时邻域样本取不到，此时不猜偏移（宁可留在整数像素上）。
    let sub_x = if bx - 1.0 >= 0.0 && bx + 1.0 <= max_x {
        parabolic(
            score(target, work, ww, tpl, mask, tw, th, bx - 1.0, by),
            best,
            score(target, work, ww, tpl, mask, tw, th, bx + 1.0, by),
            target.strategy,
        )
    } else {
        0.0
    };
    let sub_y = if by - 1.0 >= 0.0 && by + 1.0 <= max_y {
        parabolic(
            score(target, work, ww, tpl, mask, tw, th, bx, by - 1.0),
            best,
            score(target, work, ww, tpl, mask, tw, th, bx, by + 1.0),
            target.strategy,
        )
    } else {
        0.0
    };

    (best, bx + sub_x, by + sub_y, second)
}

/// 抛物线顶点偏移（∈ [-0.5, 0.5]）。`left`/`center`/`right` 为同一方向上的三个采样，
/// `center` 必须是峰值。MAD 是"越小越好"，故取负统一成"越大越好"再拟合。
fn parabolic(left: f64, center: f64, right: f64, strategy: Strategy) -> f64 {
    let sgn = match strategy {
        Strategy::Ncc => 1.0,
        Strategy::Mad => -1.0,
    };
    let (l, c, r) = (sgn * left, sgn * center, sgn * right);
    let denom = l - 2.0 * c + r;
    if denom.abs() < 1e-9 {
        return 0.0;
    }
    ((l - r) / (2.0 * denom)).clamp(-0.5, 0.5)
}

fn initial(strategy: Strategy) -> f64 {
    match strategy {
        Strategy::Ncc => -2.0,
        Strategy::Mad => f64::MAX,
    }
}

fn is_better(candidate: f64, current: f64, strategy: Strategy) -> bool {
    match strategy {
        Strategy::Ncc => candidate > current,
        Strategy::Mad => candidate < current,
    }
}

/// 在 `(x, y)`（左上角，像素）处打分。**带遮罩的零均值 NCC**：动态区被 mask 排除后
/// 不参与统计，于是"素材盖住动画/立绘"不再是问题。
#[allow(clippy::too_many_arguments)]
fn score(
    target: &Target,
    buf: &[u8],
    buf_w: u32,
    tpl: &[u8],
    mask: Option<&[u8]>,
    tw: u32,
    th: u32,
    x: f64,
    y: f64,
) -> f64 {
    let ox = x.round().max(0.0) as i64;
    let oy = y.round().max(0.0) as i64;
    let mut n = 0.0;
    let mut sf = 0.0;
    let mut st = 0.0;
    let mut sff = 0.0;
    let mut stt = 0.0;
    let mut sft = 0.0;
    let mut sad = 0.0;

    for ty in 0..th {
        let row = (oy + ty as i64) * buf_w as i64;
        for tx in 0..tw {
            let ti = (ty * tw + tx) as usize;
            if mask.map(|m| m[ti] == 0).unwrap_or(false) {
                continue;
            }
            let f = buf[(row + ox + tx as i64) as usize] as f64;
            let t = tpl[ti] as f64;
            n += 1.0;
            sf += f;
            st += t;
            sff += f * f;
            stt += t * t;
            sft += f * t;
            sad += (f - t).abs();
        }
    }
    if n < 4.0 {
        return match target.strategy {
            Strategy::Ncc => -1.0,
            Strategy::Mad => f64::MAX,
        };
    }
    match target.strategy {
        Strategy::Ncc => {
            let cov = sft - sf * st / n;
            let vf = sff - sf * sf / n;
            let vt = stt - st * st / n;
            let denom = (vf * vt).sqrt();
            if denom <= f64::EPSILON {
                -1.0
            } else {
                (cov / denom).clamp(-1.0, 1.0)
            }
        }
        Strategy::Mad => sad / n,
    }
}

// ---------- 屏幕规则 ----------

/// 屏幕身份 = 目标上的布尔规则（ADR-0004 决策三）。
/// 组合原语只有 `all / any / not`——`not` 是"地图 vs 地图+面板"这类同屏不同态的解药。
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Target(String),
    All(Vec<Expr>),
    Any(Vec<Expr>),
    Not(Box<Expr>),
}

impl Expr {
    pub fn parse(src: &str) -> Result<Expr, String> {
        let mut p = Parser { s: src.as_bytes(), i: 0 };
        let e = p.expr()?;
        p.ws();
        if p.i != p.s.len() {
            return Err(format!("规则尾部有多余内容: {}", &src[p.i..]));
        }
        Ok(e)
    }

    fn targets(&self, out: &mut Vec<String>) {
        match self {
            Expr::Target(n) => out.push(n.clone()),
            Expr::All(v) | Expr::Any(v) => v.iter().for_each(|e| e.targets(out)),
            Expr::Not(e) => e.targets(out),
        }
    }

    /// 按**极性**拆分引用到的目标：`(肯定应当出现的, 明确要求不出现的)`。
    ///
    /// 自标定要用它把"这一帧上该目标应不应该在"分出来：`all(t_a, not(t_b))` 意味着
    /// t_a 应出现、t_b 不应出现。没有这个极性信息，就只能靠人工标注每个目标。
    pub fn split_targets(&self) -> (Vec<String>, Vec<String>) {
        let mut pos = Vec::new();
        let mut neg = Vec::new();
        self.collect_polarity(true, &mut pos, &mut neg);
        (pos, neg)
    }

    fn collect_polarity(&self, positive: bool, pos: &mut Vec<String>, neg: &mut Vec<String>) {
        match self {
            Expr::Target(n) => {
                if positive {
                    pos.push(n.clone())
                } else {
                    neg.push(n.clone())
                }
            }
            Expr::All(v) | Expr::Any(v) => {
                v.iter().for_each(|e| e.collect_polarity(positive, pos, neg))
            }
            // not 翻转极性；但 not(not(x)) 又翻回来
            Expr::Not(e) => e.collect_polarity(!positive, pos, neg),
        }
    }

    /// 直接挂在 [Expr::Any] 下的目标名（递归找内层 Any；All/Not 只透传不过界）。
    ///
    /// 素材体检要用它：`any` 组内的目标**只在部分同屏帧上出现**（同屏的另一帧
    /// 由组内兄弟目标负责命中），按「同屏每帧都该命中」评估会误报"素材混进了
    /// 变内容"。这类目标要按组评估（eval 的每屏判定），单目标判决不适用。
    pub fn any_members(&self) -> Vec<String> {
        let mut out = Vec::new();
        Self::walk_any(self, &mut out);
        out
    }

    fn walk_any(e: &Expr, out: &mut Vec<String>) {
        match e {
            Expr::Any(v) => {
                for c in v {
                    if let Expr::Target(n) = c {
                        out.push(n.clone());
                    }
                    Self::walk_any(c, out);
                }
            }
            Expr::All(v) => v.iter().for_each(|c| Self::walk_any(c, out)),
            Expr::Not(inner) => Self::walk_any(inner, out),
            Expr::Target(_) => (),
        }
    }
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && (self.s[self.i] as char).is_whitespace() {
            self.i += 1;
        }
    }
    fn ident(&mut self) -> Result<String, String> {
        self.ws();
        let start = self.i;
        while self.i < self.s.len() {
            let c = self.s[self.i] as char;
            if c.is_alphanumeric() || c == '_' || c == '-' || c == '.' {
                self.i += 1;
            } else {
                break;
            }
        }
        if self.i == start {
            return Err(format!("规则: 位置 {} 处缺标识符", start));
        }
        Ok(String::from_utf8_lossy(&self.s[start..self.i]).to_string())
    }
    fn expr(&mut self) -> Result<Expr, String> {
        self.ws();
        let id = self.ident()?;
        self.ws();
        if self.i < self.s.len() && self.s[self.i] == b'(' {
            self.i += 1;
            let mut args = Vec::new();
            self.ws();
            if self.i < self.s.len() && self.s[self.i] == b')' {
                self.i += 1;
            } else {
                loop {
                    args.push(self.expr()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => {
                            self.i += 1;
                        }
                        Some(b')') => {
                            self.i += 1;
                            break;
                        }
                        _ => return Err("规则: 期望 ',' 或 ')'".into()),
                    }
                }
            }
            return Ok(match id.as_str() {
                "all" => Expr::All(args),
                "any" => Expr::Any(args),
                "not" => {
                    if args.len() != 1 {
                        return Err("not 需要恰好 1 个参数".into());
                    }
                    Expr::Not(Box::new(args.into_iter().next().unwrap()))
                }
                o => return Err(format!("未知规则算子 {o}（all/any/not）")),
            });
        }
        Ok(Expr::Target(id))
    }
}

/// 屏幕规则表：`屏幕名 = 表达式`。
#[derive(Clone, Debug, Default)]
pub struct ScreenRules {
    rules: Vec<(String, Expr)>,
}

impl ScreenRules {
    /// 解析规则文本。**加载时校验引用的目标都存在**——规则是数据、写错不会编译报错，
    /// 所以把拼写错误挡在加载期，而不是等到运行时莫名 Miss。
    pub fn parse(text: &str, known: &TargetSet) -> Result<Self, String> {
        let mut rules = Vec::new();
        for (ln, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (name, rhs) = line
                .split_once('=')
                .ok_or_else(|| format!("第 {} 行缺少 '='", ln + 1))?;
            let name = name.trim().to_string();
            let expr = Expr::parse(rhs.trim())?;
            let mut used = Vec::new();
            expr.targets(&mut used);
            for t in &used {
                if known.get(t).is_none() {
                    return Err(format!("第 {} 行: 引用了不存在的目标 {t}", ln + 1));
                }
            }
            rules.push((name, expr));
        }
        Ok(ScreenRules { rules })
    }

    pub fn screens(&self) -> Vec<&str> {
        self.rules.iter().map(|(n, _)| n.as_str()).collect()
    }

    /// 某屏的规则表达式（自标定按极性取目标用）。
    pub fn expr_of(&self, screen: &str) -> Option<&Expr> {
        self.rules.iter().find(|(n, _)| n == screen).map(|(_, e)| e)
    }

    /// 识别当前屏。
    ///
    /// `expected` = 上一步期望到达的屏（FSM 知道），**先判它**：既省算力，也缩小误判面。
    /// 期望不成立才按声明顺序全局兜底。`queries` 可为个别目标提供先验/收窄半径
    /// （位置缓存、重同步后的定向搜索）。
    pub fn identify(
        &self,
        set: &TargetSet,
        frame: &Frame,
        queries: &HashMap<String, Query>,
        expected: Option<&str>,
    ) -> Identified {
        let mut cache: HashMap<String, bool> = HashMap::new();
        let mut hits: Vec<(String, Hit)> = Vec::new();
        let mut misses: Vec<(String, Miss)> = Vec::new();

        let order: Vec<&(String, Expr)> = match expected {
            Some(e) => {
                let mut v: Vec<&(String, Expr)> = self.rules.iter().filter(|(n, _)| n == e).collect();
                v.extend(self.rules.iter().filter(|(n, _)| n != e));
                v
            }
            None => self.rules.iter().collect(),
        };

        for (name, expr) in order {
            if !eval(expr, set, frame, queries, &mut cache, &mut hits, &mut misses) {
                continue;
            }
            return Identified {
                screen: Some(name.clone()),
                hits,
                misses,
            };
        }
        Identified { screen: None, hits, misses }
    }
}

fn eval(
    e: &Expr,
    set: &TargetSet,
    frame: &Frame,
    queries: &HashMap<String, Query>,
    cache: &mut HashMap<String, bool>,
    hits: &mut Vec<(String, Hit)>,
    misses: &mut Vec<(String, Miss)>,
) -> bool {
    match e {
        Expr::Target(name) => {
            if let Some(v) = cache.get(name) {
                return *v;
            }
            let ok = match set.get(name) {
                None => false,
                Some(t) => match resolve(t, frame, queries.get(name).unwrap_or(&Query::default())) {
                    Outcome::Hit(h) => {
                        hits.push((name.clone(), h));
                        true
                    }
                    Outcome::Miss(m) => {
                        misses.push((name.clone(), m));
                        false
                    }
                },
            };
            cache.insert(name.clone(), ok);
            ok
        }
        Expr::All(v) => v.iter().all(|x| eval(x, set, frame, queries, cache, hits, misses)),
        Expr::Any(v) => v.iter().any(|x| eval(x, set, frame, queries, cache, hits, misses)),
        Expr::Not(x) => !eval(x, set, frame, queries, cache, hits, misses),
    }
}

/// 识别结果：屏 id（None = 未知屏）+ 证据。**证据要带出来**，日志里能说清
/// "为什么认为是这一屏 / 为什么不敢认"，而不是只有一个分数。
#[derive(Clone, Debug, Default)]
pub struct Identified {
    pub screen: Option<String>,
    pub hits: Vec<(String, Hit)>,
    pub misses: Vec<(String, Miss)>,
}

pub enum Outcome {
    Hit(Hit),
    Miss(Miss),
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 采集素材时的方块边长（基准尺度下）。
    const UNIT: u32 = 3;

    /// 合成一块有结构的目标（边框 + 内部方块棋盘）。
    ///
    /// `unit` 是**方块边长（像素）**，必须随缩放一起变——真实 UI 放大时图案也放大；
    /// 若方块边长固定，画出来的就不是"同一元素的不同尺寸渲染"而是另一种图案，
    /// 匹配当然失败（这个坑测试自己踩过一次，别改回去）。
    pub(super) fn badge(w: u32, h: u32, phase: i32, unit: u32) -> Vec<u8> {
        let u = unit.max(1);
        let mut v = vec![20u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let edge = x < u || y < u || x + u >= w || y + u >= h;
                let val = if edge {
                    235
                } else if ((x / u + y / u + phase as u32) % 2) == 0 {
                    190
                } else {
                    40
                };
                v[(y * w + x) as usize] = val;
            }
        }
        v
    }

    pub(super) fn blit(frame: &mut [u8], fw: u32, patch: &[u8], pw: u32, ph: u32, cx: f64, cy: f64) {
        let ox = (cx - pw as f64 / 2.0).round().max(0.0) as u32;
        let oy = (cy - ph as f64 / 2.0).round().max(0.0) as u32;
        for y in 0..ph {
            for x in 0..pw {
                frame[((oy + y) * fw + ox + x) as usize] = patch[(y * pw + x) as usize];
            }
        }
    }

    pub(super) fn permille(px: f64, src_short: f64) -> i32 {
        (px / src_short * 1000.0).round() as i32
    }

    /// 素材：锚点 rb，偏移取**半尺寸**（把素材中心放在锚点内侧半个素材处），
    /// 尺寸/偏移一律用短边千分比——与实现里的解析路径完全一致，测试才有意义。
    fn material(
        name: &str,
        src_w: u32,
        src_h: u32,
        patch: &[u8],
        pw: u32,
        ph: u32,
        search_pm: i32,
        margin_pct: i32,
    ) -> Vec<u8> {
        let s = src_w.min(src_h) as f64;
        let header = format!(
            "name {name}\nanchor rb\noffset -{} -{}\nsize {} {}\nsearch {search_pm}\nthreshold 70\nmargin {margin_pct}\nsrc {src_w} {src_h}\npatch {pw} {ph}\n\n",
            permille(pw as f64 / 2.0, s),
            permille(ph as f64 / 2.0, s),
            permille(pw as f64, s),
            permille(ph as f64, s),
        );
        let mut out = header.into_bytes();
        out.extend_from_slice(patch);
        out
    }

    /// 按"锚点 rb + 半尺寸偏移"把目标画到帧上，返回它应有的中心（像素）。
    /// 与实现共用同一套千分比取整，所以期望值是精确的而非近似的。
    fn draw_at_anchor(
        frame: &mut [u8],
        fw: u32,
        fh: u32,
        src_short: f64,
        pw: u32,
        ph: u32,
        cx_override: Option<f64>,
    ) -> (f64, f64) {
        let s_now = fw.min(fh) as f64;
        let hw = permille(pw as f64 / 2.0, src_short);
        let hh = permille(ph as f64 / 2.0, src_short);
        let cx = cx_override.unwrap_or(fw as f64 - hw as f64 / 1000.0 * s_now);
        let cy = fh as f64 - hh as f64 / 1000.0 * s_now;
        let scale = s_now / src_short;
        let (tw, th) = (
            (pw as f64 * scale).round() as u32,
            (ph as f64 * scale).round() as u32,
        );
        // 图案随缩放一起放大，模拟真实 UI 渲染
        let unit = ((UNIT as f64 * scale).round() as u32).max(1);
        blit(frame, fw, &badge(tw, th, 0, unit), tw, th, cx, cy);
        (cx, cy)
    }

    fn one_target(blob: Vec<u8>) -> TargetSet {
        TargetSet::from_blobs(vec![("test".into(), blob)]).unwrap()
    }

    // ---------- 画布模型台：离线评估「跨比例/跨设备」设计的最坏情况 ----------
    //
    // 素材格式（锚点 + 短边千分比偏移）隐含假设 `scale = 短边比`，那是
    // Unity `matchWidthOrHeight(m)` 在 m=1 且横屏时的特例。换一个 m，元素的
    // **尺寸与相对锚点的偏移**都会变，于是「离锚点越远偏得越多」。
    // 这正是内容坐标（离锚点远）会漂、角落界面框体（离锚点近）不漂的原因。
    // 台子把 m 与「离锚点距离 D」做成两个轴，用生产匹配器量出偏多少、要多大
    // 搜索半径才兜得住、以及「宽域扫尺度」能不能救（不能——病根是位置不是尺度）。

    /// Unity 画布缩放：`scaleFactor ∝ (W_s/W_r)^(1-m)·(H_s/H_r)^m`（对数加权插值
    /// 两端点，m=1 高度基准、m=0 宽度基准）。返回**当前帧相对素材参考帧**的倍数。
    fn model_scale(m: f64, src_w: u32, src_h: u32, fw: u32, fh: u32) -> f64 {
        (fw as f64 / src_w as f64).powf(1.0 - m) * (fh as f64 / src_h as f64).powf(m)
    }

    /// 按画布模型 m 把目标画到帧上。`off_pm` 与素材头里的 `offset` **同符号同单位**
    /// （素材参考帧短边千分比），但尺寸与偏移都乘 `model_scale`——即元素是
    /// 「同一元素在新画布下被缩放」，而不是「被搬到别处」。
    fn draw_under_model(
        frame: &mut [u8],
        fw: u32,
        fh: u32,
        src_w: u32,
        src_h: u32,
        m: f64,
        off_pm: (i32, i32),
        pw: u32,
        ph: u32,
    ) -> (f64, f64) {
        let scale = model_scale(m, src_w, src_h, fw, fh);
        let s_src = src_w.min(src_h) as f64;
        let cx = fw as f64 + off_pm.0 as f64 / 1000.0 * s_src * scale;
        let cy = fh as f64 + off_pm.1 as f64 / 1000.0 * s_src * scale;
        let tw = ((pw as f64 * scale).round().max(2.0)) as u32;
        let th = ((ph as f64 * scale).round().max(2.0)) as u32;
        // 图案随缩放一起放大，否则画出来是"另一种图案"而非"同一元素的不同尺寸"
        let unit = ((UNIT as f64 * scale).round() as u32).max(1);
        blit(frame, fw, &badge(tw, th, 0, unit), tw, th, cx, cy);
        (cx, cy)
    }

    /// 素材头，可声明候选尺度列表（`scales`）——用来对比 v1.0 的「宽域暴力扫」。
    fn material_scales(
        src_w: u32,
        src_h: u32,
        patch: &[u8],
        pw: u32,
        ph: u32,
        off_pm: (i32, i32),
        search_pm: i32,
        scales: &[f64],
    ) -> Vec<u8> {
        let s = src_w.min(src_h) as f64;
        let scales_line = if scales.len() > 1 {
            format!(
                "scales {}\n",
                scales.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(" ")
            )
        } else {
            String::new()
        };
        let header = format!(
            "name t_badge\nanchor rb\noffset {} {}\nsize {} {}\nsearch {search_pm}\nthreshold 70\nmargin 10\nsrc {src_w} {src_h}\n{scales_line}patch {pw} {ph}\n\n",
            off_pm.0,
            off_pm.1,
            permille(pw as f64, s),
            permille(ph as f64, s),
        );
        let mut out = header.into_bytes();
        out.extend_from_slice(patch);
        out
    }

    /// 跑一格，返回 `(命中, 位置误差像素, margin, 命中尺度)`。
    #[allow(clippy::too_many_arguments)]
    fn probe_cell(
        src: (u32, u32),
        frame: (u32, u32),
        m: f64,
        off_pm: (i32, i32),
        pw: u32,
        ph: u32,
        search_pm: i32,
        scales: &[f64],
        q: &Query,
    ) -> (bool, f64, f64, f64) {
        let ((src_w, src_h), (fw, fh)) = (src, frame);
        let mut buf = vec![20u8; (fw * fh) as usize];
        let (cx, cy) = draw_under_model(&mut buf, fw, fh, src_w, src_h, m, off_pm, pw, ph);
        let blob = material_scales(
            src_w, src_h, &badge(pw, ph, 0, UNIT), pw, ph, off_pm, search_pm, scales,
        );
        let set = one_target(blob);
        let t = set.get("t_badge").unwrap();
        let f = Frame { luma: &buf, w: fw, h: fh };
        match resolve(t, &f, q) {
            Outcome::Hit(h) => {
                let (hx, hy) = (h.center.0 * fw as f64, h.center.1 * fh as f64);
                (
                    true,
                    ((hx - cx).powi(2) + (hy - cy).powi(2)).sqrt(),
                    h.margin,
                    h.scale,
                )
            }
            Outcome::Miss(_) => (false, f64::NAN, 0.0, 0.0),
        }
    }

    /// 跨语言基准：亮度公式必须与采集工具（`training/collect/percept.py --self-test`）
    /// 逐位一致。素材是**在工具里算好亮度面**再交给这个模块匹配的，公式一有偏差就是
    /// 系统性失配，而症状只是"识别率莫名偏低"，极难反查——故用一个人手可核的
    /// 已知答案钉死（三原色 + 黑白，期望值可直接笔算）。
    #[test]
    fn rgba_to_luma_reference() {
        let rgba = vec![
            0, 0, 0, 255, // 黑 → 0
            255, 255, 255, 255, // 白 → 255
            255, 0, 0, 255, // 纯红 → 76
            0, 0, 255, 255, // 纯蓝 → 29
        ];
        assert_eq!(rgba_to_luma(&rgba), vec![0u8, 255, 76, 29]);
    }

    /// 核心性质：**同一份素材在不同尺寸与比例的帧上都能定位**（ADR-0004 决策二）。
    /// 旧方案（`x/w` 各自归一化 + 1:1 像素模板）做不到这件事。
    #[test]
    fn resolves_across_size_and_aspect() {
        let (pw, ph) = (40u32, 30u32);
        let blob = material("t_badge", 400, 300, &badge(pw, ph, 0, UNIT), pw, ph, 300, 10);
        let set = one_target(blob);
        let t = set.get("t_badge").unwrap();

        for &(fw, fh) in &[(400u32, 300u32), (600, 300), (600, 400)] {
            let mut frame = vec![20u8; (fw * fh) as usize];
            let (cx, cy) = draw_at_anchor(&mut frame, fw, fh, 300.0, pw, ph, None);
            let f = Frame { luma: &frame, w: fw, h: fh };
            match resolve(t, &f, &Query::default()) {
                Outcome::Hit(h) => {
                    let (hx, hy) = (h.center.0 * fw as f64, h.center.1 * fh as f64);
                    assert!(
                        (hx - cx).abs() <= 3.0 && (hy - cy).abs() <= 3.0,
                        "{fw}x{fh}: 命中 ({hx:.1},{hy:.1}) 偏离期望 ({cx:.1},{cy:.1})"
                    );
                }
                Outcome::Miss(m) => panic!("{fw}x{fh}: 应命中却 Miss {m:?}"),
            }
        }
    }

    // ---------- 画布模型台（离线量测，需显式跑） ----------
    //
    // 跑法：cargo test --release canvas_model -- --ignored --nocapture
    //
    // 短边一律 240，素材取自**本机比例 2.176:1**，其余比例当作"别的设备"。
    // 所有帧短边相同 ⇒ base = s_now/s_src = 1，唯一变量就是画布模型本身，
    // 不会把分辨率差混进来。

    const BENCH_SRC: (u32, u32) = (522, 240);
    const BENCH_PATCH: (u32, u32) = (32, 24);
    const BENCH_ASPECTS: &[(&str, u32, u32)] = &[
        ("21:9", 560, 240),
        ("2.18*", 522, 240),
        ("2:1", 480, 240),
        ("16:9", 427, 240),
        ("16:10", 384, 240),
        ("3:2", 360, 240),
        ("4:3", 320, 240),
        ("1:1", 240, 240),
    ];
    const BENCH_MODELS: &[(&str, f64)] = &[
        ("m=0宽", 0.0),
        ("m=.25", 0.25),
        ("m=.5", 0.5),
        ("m=.75", 0.75),
        ("m=1高", 1.0),
    ];
    /// 离锚点（rb）的距离：只看水平向，纵向固定 -100‰，这样 D 能开大而不出画。
    const BENCH_DY: i32 = -100;

    /// 表 1：模型误差 → 是否命中 / 命中位置偏多少像素（search 用解析默认 250‰）。
    ///
    /// 读法：m=1 那一行全 0 是**预期**——素材格式就是按短边（横屏下即高度）
    /// 写的，m=1 时它精确正确。往下每一行代表"游戏其实用的是另一种 Match"，
    /// 于是离锚点越远（D 越大）、比例越极端（scale 越偏 1），偏得越多。
    #[test]
    #[ignore = "离线量测台，见函数上方注释"]
    fn canvas_model_sweep() {
        let (pw, ph) = BENCH_PATCH;
        let (src_w, src_h) = BENCH_SRC;
        for &(dlabel, d) in &[("D=200", 200i32), ("D=500", 500), ("D=800", 800)] {
            println!(
                "\n表1 {dlabel}（离锚点 {d}‰ 短边）  素材取自 {src_w}×{src_h} 2.18:1，search=250‰"
            );
            print!("{:<7}", "模型\\设备");
            for (a, _, _) in BENCH_ASPECTS {
                print!("{a:>7}");
            }
            println!("   ← 单位：命中位置误差(px)，✗=未命中");
            for &(mname, m) in BENCH_MODELS {
                print!("{mname:<7}");
                for &(_, fw, fh) in BENCH_ASPECTS {
                    let (hit, err, _, _) = probe_cell(
                        (src_w, src_h),
                        (fw, fh),
                        m,
                        (-d, BENCH_DY),
                        pw,
                        ph,
                        250,
                        &[1.0],
                        &Query::default(),
                    );
                    if hit {
                        print!("{:>7}", format!("{err:.0}"));
                    } else {
                        print!("{:>7}", "✗");
                    }
                }
                println!();
            }
        }
        println!(
            "\n结论读法：m=1 全 0 ⇒ 我们对「游戏=高度基准」的假设本身是自洽的；\n\
             但 m<1 时误差随 D 线性增长 ⇒ **光靠调阈值/加尺度候选救不回来**（见表3），\n\
             要么把搜索域做宽（表2，成本按面积涨），要么让目标不依赖锚点偏移。"
        );
    }

    /// 表 2：要多大搜索半径才兜得住（D=800‰，表 1 里会 miss 的那些格子）。
    /// 成本按半径平方增长，所以这张表就是"位置无关性"的价签。
    #[test]
    #[ignore = "离线量测台，见函数上方注释"]
    fn canvas_model_required_search() {
        let (pw, ph) = BENCH_PATCH;
        let (src_w, src_h) = BENCH_SRC;
        let radii = [250i32, 400, 700, 1100];
        println!("\n表2 D=800‰ 时，最小的可用 search（‰短边）");
        print!("{:<7}", "模型\\设备");
        for (a, _, _) in BENCH_ASPECTS {
            print!("{a:>7}");
        }
        println!();
        for &(mname, m) in BENCH_MODELS {
            print!("{mname:<7}");
            for &(_, fw, fh) in BENCH_ASPECTS {
                let mut need = ">1100";
                for &r in &radii {
                    let (hit, err, _, _) =
                        probe_cell((src_w, src_h), (fw, fh), m, (-800, BENCH_DY), pw, ph, r, &[1.0], &Query::default());
                    if hit && err <= 3.0 {
                        need = match r {
                            250 => "250",
                            400 => "400",
                            700 => "700",
                            _ => "1100",
                        };
                        break;
                    }
                }
                print!("{need:>7}");
            }
            println!();
        }
    }

    /// 表 3（**本台子的主结论，但请注意它的已知偏差**）：把「搜索域宽度」与
    /// 「尺度候选档数」当成两个正交维度，量出每一格最小的可用组合与各组合单价。
    ///
    /// 两条轴为什么必须分开：画布模型一变，元素**同时**发生两件事——
    ///   ① 位置移（相对锚点的偏移被缩放）；
    ///   ② 图案自身的像素尺度变。
    ///
    /// **已知偏差（读表前必看）**：本台子的 badge 图案单元是 `round(unit×scale)`，
    /// 也就是把小尺寸渲染量化成整数单元；真实美术是平滑（双线性）缩放的。
    /// 于是"目标被画得比素材小"的那几格会**按构造**匹配不上，表里的绝对覆盖率
    /// 偏悲观，只有**同一行内的相对比较**（宽域 vs 窄域、单档 vs 多档）可信。
    /// 位置那一轴不受此偏差影响，单独由 `drift_budget_before_miss` 量（表 5）。
    /// 要得到可信的绝对覆盖率，得把素材换成真实帧里裁的图块（下一步）。
    #[test]
    #[ignore = "离线量测台，见函数上方注释"]
    fn canvas_model_design_matrix() {
        let (pw, ph) = BENCH_PATCH;
        let (src_w, src_h) = BENCH_SRC;
        let d = -800;
        let ladder: Vec<f64> = [0.7, 0.85, 1.0, 1.18, 1.4].to_vec();
        let brute: Vec<f64> = (0..=32).map(|i| 0.40 + i as f64 * 0.05).collect();
        // 按「预估成本从低到高」排列，取第一个能命中的就是该格的最优解。
        let combos: &[(&str, i32, &[f64])] = &[
            ("窄域×单档", 250, &[1.0]),
            ("宽域×单档", 1600, &[1.0]),
            ("窄域×5档", 250, &ladder),
            ("宽域×5档", 1600, &ladder),
            ("宽域×31档", 1600, &brute),
        ];
        let ok = |combo: &(&str, i32, &[f64]), m: f64, fw: u32, fh: u32| -> bool {
            let (hit, err, _, _) = probe_cell(
                (src_w, src_h), (fw, fh), m, (d, BENCH_DY), pw, ph, combo.1, combo.2,
                &Query::default(),
            );
            hit && err <= 3.0
        };
        println!("\n表3 每格「最小可用组合」（D=800‰；成本序：窄×1 < 宽×1 < 窄×5 < 宽×5 < 宽×31）");
        print!("{:<7}", "模型\\设备");
        for (a, _, _) in BENCH_ASPECTS {
            print!("{a:>7}");
        }
        println!("   图例: 1=窄×1 2=宽×1 3=窄×5 4=宽×5 5=宽×31 ✗=都不行");
        let mut alone = [0usize; 5];
        let mut cells = 0usize;
        for &(mname, m) in BENCH_MODELS {
            print!("{mname:<7}");
            for &(_, fw, fh) in BENCH_ASPECTS {
                cells += 1;
                let works: Vec<bool> = combos.iter().map(|c| ok(c, m, fw, fh)).collect();
                for (i, w) in works.iter().enumerate() {
                    if *w {
                        alone[i] += 1;
                    }
                }
                // 本格最便宜的可用组合（组合已按成本升序排列）
                let mark = match works.iter().position(|w| *w) {
                    Some(0) => "1",
                    Some(1) => "2",
                    Some(2) => "3",
                    Some(3) => "4",
                    Some(4) => "5",
                    _ => "✗",
                };
                print!("{mark:>7}");
            }
            println!();
        }
        println!("\n各组合的**单独覆盖率**与单价（在 {src_w}×{src_h} 上实测）：");
        let (fw, fh) = (522u32, 240u32);
        for (c, n) in combos.iter().zip(alone) {
            let reps = 10;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                let _ = probe_cell((src_w, src_h), (fw, fh), 1.0, (d, BENCH_DY), pw, ph, c.1, c.2, &Query::default());
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            println!("  {:<10} 覆盖 {n:>2}/{cells}   {ms:>7.2}ms/次", c.0);
        }
        // 神谕档：把**由模型 m 直接算出的正确尺度**作为唯一候选——这是"解析尺度解算器
        // 标定正确"的能力上限（v2.0 主张的那条路）。代价是仍需 2~3 台设备标定 m，
        // 而覆盖上限本身受制于"素材裁得比目标大"这个完全不同的瓶颈。
        let mut oracle_cov = 0usize;
        let mut worst_uncovered = Vec::new();
        for &(mname, m) in BENCH_MODELS {
            for &(aname, fw, fh) in BENCH_ASPECTS {
                let s = model_scale(m, src_w, src_h, fw, fh);
                let (hit, err, _, _) = probe_cell(
                    (src_w, src_h), (fw, fh), m, (d, BENCH_DY), pw, ph, 1600, &[s], &Query::default(),
                );
                if hit && err <= 3.0 {
                    oracle_cov += 1;
                } else {
                    worst_uncovered.push(format!("{mname}/{aname}"));
                }
            }
        }
        println!("  神谕×宽域（正确尺度单档，需标定 m） 覆盖 {oracle_cov:>2}/{cells}");
        if !worst_uncovered.is_empty() {
            println!("  连神谕都覆盖不了的格子：{}", worst_uncovered.join(" "));
        }
        // 预测（可证伪）：窄域下**任何**尺度档数都救不了位置漂移。
        let (_, fw1, fh1) = BENCH_ASPECTS[7]; // 1:1，位移最大
        let tight_any = combos
            .iter()
            .filter(|c| c.1 == 250)
            .any(|c| ok(c, 0.0, fw1, fh1));
        assert!(
            !tight_any,
            "预测被证伪：窄域 + 多档尺度救回了位置漂移——那 v2.0 的解析尺度方案值得投入"
        );
        // 宽域 + 5 档应当能覆盖整个模型类（否则"零标定"这条路走不通）。
        let wide_ladder_covers_all = BENCH_MODELS.iter().all(|&(_, m)| {
            BENCH_ASPECTS
                .iter()
                .all(|&(_, fw, fh)| ok(&combos[3], m, fw, fh))
        });
        println!(
            "宽域+5档是否覆盖整个模型类：{}",
            if wide_ladder_covers_all { "是 ⇒ 零标定可行" } else { "否 ⇒ 仍需标定或更细档位" }
        );
        println!(
            "注意：'神谕'一档代表把正确尺度直接算出来（v2.0 那条路的上限）。\n\
             它在本次合成图案下并未超过单档——因为失败原因是「目标被画小后图案量化」这个\n\
             合成器的构造性偏差，不是尺度没算对。**要判断解析尺度方案值不值，必须先把\n\
             素材换成真实帧图块**（训练集里已有 18 帧真机画面），否则结论会指向错误方向。"
        );
    }

    /// 表 4：位置无关性的价签——搜索半径 vs 单次定位耗时（release 下才有意义）。
    #[test]
    #[ignore = "离线量测台，见函数上方注释"]
    fn canvas_model_search_cost() {
        let (pw, ph) = BENCH_PATCH;
        let (src_w, src_h) = BENCH_SRC;
        let (fw, fh) = (522u32, 240u32);
        println!("\n表4 搜索半径 vs 单次定位耗时（{fw}×{fh}，{pw}×{ph} 素材）");
        for &r in &[250i32, 400, 700, 1100, 1600] {
            let reps = 20;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                let _ = probe_cell((src_w, src_h), (fw, fh), 1.0, (-800, BENCH_DY), pw, ph, r, &[1.0], &Query::default());
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
            let area = (2.0 * r as f64 / 1000.0 * 240.0 + pw as f64)
                * (2.0 * r as f64 / 1000.0 * 240.0 + ph as f64);
            println!("  search={r:>5}‰  域面积≈{area:>9.0}px²  {us:>8.1}µs/次");
        }
    }

    /// 诊断用：把一格的完整结果打出来（含 Miss 的具体类型）。
    /// bench 出现反直觉的 0 覆盖率时，先看这里再谈结论——别把台子的瑕疵当结论。
    #[allow(clippy::too_many_arguments)]
    fn probe_detail(
        src: (u32, u32),
        frame: (u32, u32),
        m: f64,
        off_pm: (i32, i32),
        pw: u32,
        ph: u32,
        search_pm: i32,
        scales: &[f64],
    ) -> String {
        let ((src_w, src_h), (fw, fh)) = (src, frame);
        let mut buf = vec![20u8; (fw * fh) as usize];
        let (cx, cy) = draw_under_model(&mut buf, fw, fh, src_w, src_h, m, off_pm, pw, ph);
        let blob = material_scales(
            src_w, src_h, &badge(pw, ph, 0, UNIT), pw, ph, off_pm, search_pm, scales,
        );
        let set = one_target(blob);
        let t = set.get("t_badge").unwrap();
        let f = Frame { luma: &buf, w: fw, h: fh };
        match resolve(t, &f, &Query::default()) {
            Outcome::Hit(h) => {
                let (hx, hy) = (h.center.0 * fw as f64, h.center.1 * fh as f64);
                format!(
                    "HIT  真值({cx:.0},{cy:.0}) 报({hx:.0},{hy:.0}) err={:.1} score={:.3} margin={:.3} scale={:.2}",
                    ((hx - cx).powi(2) + (hy - cy).powi(2)).sqrt(),
                    h.score,
                    h.margin,
                    h.scale
                )
            }
            Outcome::Miss(Miss::WeakEvidence { best, threshold }) => {
                format!("MISS WeakEvidence best={best:.3} < {threshold:.3}")
            }
            Outcome::Miss(Miss::Ambiguous { best, second, margin }) => {
                format!("MISS Ambiguous best={best:.3} second={second:.3} gap={margin:.3}")
            }
            Outcome::Miss(o) => format!("MISS {o:?}"),
        }
    }

    #[test]
    #[ignore = "离线量测台，见函数上方注释"]
    fn canvas_model_probe_detail() {
        let (pw, ph) = BENCH_PATCH;
        let (src_w, src_h) = BENCH_SRC;
        let ladder: Vec<f64> = vec![0.7, 0.85, 1.0, 1.18, 1.4];
        let brute: Vec<f64> = (0..=30).map(|i| 0.5 + i as f64 * 0.05).collect();
        for &(label, m, fw, fh) in &[
            ("m=1 & 基准 2.18:1", 1.0f64, 522u32, 240u32),
            ("m=0 & 1:1", 0.0, 240, 240),
        ] {
            println!("\n诊断 {label}（D=800‰）");
            for &(cname, r, s) in &[
                ("窄域×单档", 250i32, &[1.0f64][..]),
                ("宽域×单档", 1600, &[1.0][..]),
                ("窄域×5档", 250, &ladder[..]),
                ("宽域×5档", 1600, &ladder[..]),
                ("宽域×31档", 1600, &brute[..]),
            ] {
                println!(
                    "  {cname:<10} {}",
                    probe_detail((src_w, src_h), (fw, fh), m, (-800, BENCH_DY), pw, ph, r, s)
                );
            }
        }
    }

    /// 多尺度候选必须**取最好**的那档，不是最差的。
    ///
    /// 回归对象：`resolve` 的循环里曾写成 `!h.better_than(bc)`，比较反了，
    /// 于是声明 `scales` 多档的素材静默退化成"取最差档"。单尺度（默认）不受影响，
    /// 所以这个洞潜伏到离线画布模型台扫多尺度组合才暴露——症状只是
    /// "明明把正确尺度写进候选，反而认不出来"，不查代码根本看不出。
    /// 这里把两个方向都钉死：正确档放在前面 / 放在后面各测一次。
    #[test]
    fn multi_scale_picks_best_candidate_not_worst() {
        let (pw, ph) = BENCH_PATCH;
        let (src_w, src_h) = BENCH_SRC;
        let (fw, fh) = BENCH_SRC;
        for &scales in &[[1.4f64, 1.0], [1.0, 1.4]] {
            let mut frame = vec![20u8; (fw * fh) as usize];
            // m=1 且帧=素材尺寸 ⇒ 元素就是素材本身（scale=1），精确可匹配
            let (cx, cy) =
                draw_under_model(&mut frame, fw, fh, src_w, src_h, 1.0, (-800, BENCH_DY), pw, ph);
            let blob = material_scales(
                src_w, src_h, &badge(pw, ph, 0, UNIT), pw, ph, (-800, BENCH_DY), 400, &scales,
            );
            let set = one_target(blob);
            let t = set.get("t_badge").unwrap();
            let f = Frame { luma: &frame, w: fw, h: fh };
            match resolve(t, &f, &Query::default()) {
                Outcome::Hit(h) => {
                    let (hx, hy) = (h.center.0 * fw as f64, h.center.1 * fh as f64);
                    assert!(
                        (hx - cx).abs() <= 3.0 && (hy - cy).abs() <= 3.0,
                        "scales {scales:?}: 命中位置偏 ({} vs {cx}, {} vs {cy})",
                        hx.round(),
                        hy.round()
                    );
                    assert!(
                        (h.scale - 1.0).abs() < 0.01,
                        "scales {scales:?}: 采用了 {:.2} 档而非正确的 1.00 档（多尺度比较又反了？）",
                        h.scale
                    );
                    assert!(h.score > 0.9, "scales {scales:?}: 分数 {:.3} 偏低", h.score);
                }
                Outcome::Miss(m) => panic!("scales {scales:?}: 应命中却 Miss {m:?}"),
            }
        }
    }

    /// 表 5：**位置漂移预算**——与尺度无关，因此不受合成图案「单元量化」的假象影响
    /// （台子里的 badge 单元是 `round(unit×scale)`，真实美术是平滑缩放的；所以表 1~3
    /// 的绝对覆盖率偏悲观，只有相对比较可信）。
    ///
    /// 应用场景是"同一元素被画到别处"：地图平移、动画中间帧、列表滚动——
    /// 也是我们真机上真正吃过的那一类（2026-09-13：EP01 地图上 1-7 节点偏了
    /// 215px，而 NAV 写死的坐标与搜索半径都按"就在那儿"给的）。
    /// 问：默认 250‰ 能吸收多少漂移？要吸收 D 需要多大半径、多少钱？
    #[test]
    #[ignore = "离线量测台，见函数上方注释"]
    fn drift_budget_before_miss() {
        let (pw, ph) = BENCH_PATCH;
        let (src_w, src_h) = BENCH_SRC;
        let (fw, fh) = BENCH_SRC;
        let short = fh.min(fw) as f64;
        println!("\n表5 位置漂移预算（m=1 同比例，外观精确一致，只有位置变）");
        println!("  半径        可吸收漂移        等价像素   单价");
        for &r in &[250i32, 400, 700, 1100, 1600] {
            let mut best = None;
            for delta in (0..=1600).step_by(25) {
                let mut buf = vec![20u8; (fw * fh) as usize];
                // 素材声明的位置是 (-800,-100)，但元素被画到 (-800-delta) —— 模拟漂移
                let (cx, cy) = draw_under_model(
                    &mut buf, fw, fh, src_w, src_h, 1.0, (-800 - delta, BENCH_DY), pw, ph,
                );
                let blob = material_scales(
                    src_w, src_h, &badge(pw, ph, 0, UNIT), pw, ph, (-800, BENCH_DY), r, &[1.0],
                );
                let set = one_target(blob);
                let t = set.get("t_badge").unwrap();
                let f = Frame { luma: &buf, w: fw, h: fh };
                let hit_ok = match resolve(t, &f, &Query::default()) {
                    Outcome::Hit(h) => {
                        let (hx, hy) = (h.center.0 * fw as f64, h.center.1 * fh as f64);
                        ((hx - cx).powi(2) + (hy - cy).powi(2)).sqrt() <= 3.0
                    }
                    Outcome::Miss(_) => false,
                };
                if hit_ok {
                    best = Some(delta);
                } else if best.is_some() {
                    break; // 单调：第一次失手即停
                }
            }
            let reps = 5;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                let _ = probe_cell((src_w, src_h), (fw, fh), 1.0, (-800, BENCH_DY), pw, ph, r, &[1.0], &Query::default());
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            match best {
                Some(d) => println!(
                    "  {r:>5}‰   {d:>5}‰ ({:>6.0}px)      {ms:>6.2}ms",
                    d as f64 / 1000.0 * short
                ),
                None => println!("  {r:>5}‰   连 0 漂移都不命中"),
            }
        }
        println!("  参考：真机实测 1-7 节点漂移 215px（帧短边 610px ⇒ 352‰）");
    }

    /// 常开守则：**命中必须落在目标上**（宁停不乱点）——模型假设不符时可以 Miss，
    /// 但绝不允许报一个位置错误的 Hit。跨模型取样几个格子把这条钉死。
    #[test]
    fn canvas_model_hits_stay_on_target() {
        let (pw, ph) = BENCH_PATCH;
        let (src_w, src_h) = BENCH_SRC;
        for &m in &[0.0f64, 0.5, 1.0] {
            for &(aname, fw, fh) in &[("4:3", 320u32, 240u32), ("16:9", 427, 240), ("1:1", 240, 240)] {
                let (hit, err, margin, scale) =
                    probe_cell((src_w, src_h), (fw, fh), m, (-800, BENCH_DY), pw, ph, 250, &[1.0], &Query::default());
                if hit {
                    assert!(
                        err <= 3.0,
                        "m={m} {aname}: 报了位置错误的命中，偏 {err:.1}px（scale {scale:.2} margin {margin:.2}）"
                    );
                }
            }
        }
    }

    /// m=1（高度基准）时素材格式**精确**成立：跨比例零位移、全命中。
    /// 这是既有 `resolves_across_size_and_aspect` 的一般化——那条只是本条的 m=1 切片。
    #[test]
    fn m1_model_needs_no_correction_across_aspects() {
        let (pw, ph) = BENCH_PATCH;
        let (src_w, src_h) = BENCH_SRC;
        for &(aname, fw, fh) in BENCH_ASPECTS {
            let (hit, err, _, _) =
                probe_cell((src_w, src_h), (fw, fh), 1.0, (-800, BENCH_DY), pw, ph, 250, &[1.0], &Query::default());
            assert!(hit, "m=1 {aname}: 高度基准下应命中（素材格式对该模型精确）");
            assert!(err <= 3.0, "m=1 {aname}: 位移 {err:.1}px，应≈0");
        }
    }

    /// 目标不存在时必须 Miss——**不允许猜一个位置**。
    #[test]
    fn misses_when_absent_instead_of_guessing() {
        let (pw, ph) = (40u32, 30u32);
        let blob = material("t_badge", 400, 300, &badge(pw, ph, 0, UNIT), pw, ph, 300, 10);
        let set = one_target(blob);
        let t = set.get("t_badge").unwrap();

        let (fw, fh) = (400u32, 300u32);
        let frame = vec![20u8; (fw * fh) as usize]; // 纯底色：没有目标
        let f = Frame { luma: &frame, w: fw, h: fh };
        match resolve(t, &f, &Query::default()) {
            Outcome::Miss(Miss::WeakEvidence { .. }) => {}
            Outcome::Hit(h) => panic!("空白帧不该命中，却报 {:?}", h),
            Outcome::Miss(m) => panic!("应为 WeakEvidence，实际 {m:?}"),
        }
    }

    /// 一屏里有两个同样像的目标、又没给先验 → 必须 Miss(Ambiguous)；
    /// 给了先验并把半径收紧 → 命中指定的那个。这是"宁停不乱点"在重复 UI 上的体现。
    #[test]
    fn ambiguous_without_prior_tight_query_disambiguates() {
        let (pw, ph) = (40u32, 30u32);
        let blob = material("t_badge", 400, 300, &badge(pw, ph, 0, UNIT), pw, ph, 400, 10);
        let set = one_target(blob);
        let t = set.get("t_badge").unwrap();

        let (fw, fh) = (400u32, 300u32);
        let mut frame = vec![20u8; (fw * fh) as usize];
        // 两个目标都在搜索窗内、彼此相距 60px（超过 15px 的"同一解"排除半径）
        let (_, cy) = draw_at_anchor(&mut frame, fw, fh, 300.0, pw, ph, Some(290.0));
        blit(&mut frame, fw, &badge(pw, ph, 0, UNIT), pw, ph, 350.0, cy);
        let f = Frame { luma: &frame, w: fw, h: fh };

        match resolve(t, &f, &Query::default()) {
            Outcome::Miss(Miss::Ambiguous { .. }) => {}
            Outcome::Hit(h) => panic!("两个同样像的目标不该命中（{:?}）", h),
            Outcome::Miss(m) => panic!("应为 Ambiguous，实际 {m:?}"),
        }

        // 先验指向右边那个 + 半径收紧到 6% 短边（18px）→ 只容得下它
        let q = Query { prior: Some((350.0 / fw as f64, cy / fh as f64)), radius: Some(0.06) };
        match resolve(t, &f, &q) {
            Outcome::Hit(h) => {
                let hx = h.center.0 * fw as f64;
                assert!((hx - 350.0).abs() <= 3.0, "应收敛到先验附近的目标，实际 x={hx:.1}");
            }
            Outcome::Miss(m) => panic!("给先验并收紧半径后仍 Miss {m:?}"),
        }
    }

    /// 素材声明与载荷必须自洽：`size`/`src` 推出的像素尺寸要等于 `patch` 声明。
    #[test]
    fn loader_rejects_inconsistent_patch_dims() {
        let patch = badge(40, 30, 0, UNIT);
        let mut blob =
            b"name t\nanchor rb\noffset -50 -50\nsize 100 100\nsearch 300\nsrc 400 300\npatch 40 30\n\n".to_vec();
        blob.extend_from_slice(&patch);
        assert!(parse_target(&blob, "t").is_err(), "size 与 patch 不符应被拒绝");
    }

    /// 分层加载：后到的同名目标覆盖先到的，来源标签随之更新。
    #[test]
    fn layering_overrides_by_name_and_keeps_source() {
        let a = material("t_badge", 400, 300, &badge(40, 30, 0, UNIT), 40, 30, 300, 10);
        let b = material("t_badge", 400, 300, &badge(40, 30, 1, UNIT), 40, 30, 300, 10);
        let set = TargetSet::from_blobs(vec![("default".into(), a), ("user".into(), b)]).unwrap();
        assert_eq!(set.len(), 1, "同名应覆盖而非并存");
        assert_eq!(set.get("t_badge").unwrap().source, "user");
    }

    /// 规则组合 all/not；且**加载期**就挡住拼错的目标名（规则是数据，写错不会编译报错）。
    #[test]
    fn rules_compose_and_validate_names() {
        let (pw, ph) = (40u32, 30u32);
        let blob = material("t_badge", 400, 300, &badge(pw, ph, 0, UNIT), pw, ph, 300, 10);
        let set = one_target(blob);

        let rules = ScreenRules::parse("shop = all(t_badge)\nmap = not(t_badge)\n", &set).unwrap();
        assert_eq!(rules.screens().len(), 2);
        assert!(ScreenRules::parse("x = all(t_typo)\n", &set).is_err(), "引用不存在的目标应加载失败");

        let (fw, fh) = (400u32, 300u32);
        let q = HashMap::new();
        let mut frame = vec![20u8; (fw * fh) as usize];
        draw_at_anchor(&mut frame, fw, fh, 300.0, pw, ph, None);
        let f = Frame { luma: &frame, w: fw, h: fh };
        assert_eq!(
            rules.identify(&set, &f, &q, None).screen.as_deref(),
            Some("shop"),
            "目标在场应识别为 shop"
        );

        let blank = vec![20u8; (fw * fh) as usize];
        let f2 = Frame { luma: &blank, w: fw, h: fh };
        assert_eq!(
            rules.identify(&set, &f2, &q, None).screen.as_deref(),
            Some("map"),
            "目标不在场应落到 not(...) 那条"
        );
    }

    /// 期望屏优先判定：即使它在规则表里排在后面，只要成立就先返回它。
    #[test]
    fn expected_screen_is_probed_first() {
        let (pw, ph) = (40u32, 30u32);
        let blob = material("t_badge", 400, 300, &badge(pw, ph, 0, UNIT), pw, ph, 300, 10);
        let set = one_target(blob);
        let rules = ScreenRules::parse("a = not(t_badge)\nb = all(t_badge)\n", &set).unwrap();

        let (fw, fh) = (400u32, 300u32);
        let mut frame = vec![20u8; (fw * fh) as usize];
        draw_at_anchor(&mut frame, fw, fh, 300.0, pw, ph, None);
        let f = Frame { luma: &frame, w: fw, h: fh };
        let got = rules.identify(&set, &f, &HashMap::new(), Some("b"));
        assert_eq!(got.screen.as_deref(), Some("b"), "期望屏 b 成立时应优先返回 b");

        // 反向：期望 a 但不成立（因为 t_badge 在场，not 为假）→ 落到 b
        let got2 = rules.identify(&set, &f, &HashMap::new(), Some("a"));
        assert_eq!(got2.screen.as_deref(), Some("b"));
    }
}

#[cfg(test)]
mod perf_tests {
    use super::tests::{badge, blit, permille};
    use super::*;
    use std::time::Instant;

    /// 性能预算实测：**默认忽略**，用
    /// `cargo test --release -- --ignored --nocapture perf_` 显式跑。
    ///
    /// 为什么需要它：识别从"一次哈希投票"变成"每帧 N 个目标 × 金字塔搜索"，这是本次
    /// 重构**新引入的成本**。真机 LOW 档帧预算 250ms/帧，若一帧识别就吃掉大半，多目标
    /// 场景会卡顿（进而影响采集与游戏帧率）。先在本机把量级量出来，别等上机才发现。
    #[test]
    #[ignore]
    fn perf_identify_at_real_frame_size() {
        let (fw, fh) = (1328u32, 610u32);
        let short = fh as f64;
        // 6 个目标分布在常见锚点；素材就从这一帧裁（所以必然命中，测的是纯搜索成本）
        let specs: [(&str, &str, i32, i32); 6] = [
            ("t0", "rb", -200, -150),
            ("t1", "rt", -300, 200),
            ("t2", "c", -400, -300),
            ("t3", "lb", 200, -150),
            ("t4", "lt", 300, 200),
            ("t5", "bc", -600, -150),
        ];
        let (pw, ph) = (64u32, 48u32);
        let mut frame = vec![20u8; (fw * fh) as usize];
        let mut blobs: Vec<(String, Vec<u8>)> = Vec::new();
        for (i, (name, anchor, dx, dy)) in specs.iter().enumerate() {
            let patch = badge(pw, ph, i as i32, 5);
            let header = format!(
                "name {name}\nanchor {anchor}\noffset {dx} {dy}\nsize {} {}\nsearch 250\nthreshold 70\nmargin 5\nsrc {fw} {fh}\npatch {pw} {ph}\n\n",
                permille(pw as f64, short),
                permille(ph as f64, short),
            );
            let mut b = header.into_bytes();
            b.extend_from_slice(&patch);
            blobs.push(("bench".to_string(), b));
            let (ax, ay) = Anchor::parse(anchor).unwrap().point(fw as f64, fh as f64);
            let cx = ax + *dx as f64 / 1000.0 * short;
            let cy = ay + *dy as f64 / 1000.0 * short;
            blit(&mut frame, fw, &patch, pw, ph, cx, cy);
        }
        let set = TargetSet::from_blobs(blobs).unwrap();
        // 5 屏规则，每屏 2 个目标（含 not）——贴近真机形态
        let rules_text = "s0 = all(t0, t1)\ns1 = all(t2, not(t0))\ns2 = all(t3, t4)\ns3 = all(t5, not(t2))\ns4 = all(t0, t5)\n";
        let rules = ScreenRules::parse(rules_text, &set).unwrap();
        let f = Frame { luma: &frame, w: fw, h: fh };
        let q = HashMap::<String, Query>::new();

        let iters = 30;

        // 真·最坏情况：**什么都没有**的帧（未知屏）→ 规则全部不成立、
        // 每个目标都要走完整个金字塔搜索。漏掉这一档会把成本低估成"一条规则的钱"
        // （第一版就量错了：两条路径都在第一条规则早停，数字一样）。
        let blank = vec![20u8; (fw * fh) as usize];
        let fb = Frame { luma: &blank, w: fw, h: fh };
        let t0 = Instant::now();
        for _ in 0..iters {
            let got = rules.identify(&set, &fb, &q, None);
            assert!(got.screen.is_none(), "空白帧不该识别出屏幕");
        }
        let worst_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // 常态：期望屏优先，且期望成立 → 早停（真机上大部分帧属于这一档）
        let t1 = Instant::now();
        for _ in 0..iters {
            let got = rules.identify(&set, &f, &q, Some("s2"));
            assert_eq!(got.screen.as_deref(), Some("s2"));
        }
        let fast_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        println!("帧 {fw}×{fh} / {} 目标 / {} 屏：未知屏(全规则) {worst_ms:.1}ms，期望优先 {fast_ms:.1}ms", set.len(), rules.screens().len());
        // 门槛取 LOW 档帧预算（250ms）的一半：识别只是一帧工作的一部分，
        // 超过就说明该上位置缓存或预筛，而不是等真机卡顿。
        assert!(worst_ms < 125.0, "最坏情况超预算：{worst_ms:.1}ms");
        assert!(fast_ms < 125.0, "期望优先路径超预算：{fast_ms:.1}ms");
    }
}

#[cfg(test)]
mod robustness_tests {
    use super::tests::{badge, blit, permille};
    use super::*;

    /// 确定性伪随机（xorshift），避免测试依赖 rand 依赖。
    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// **误判下限**：与目标无关的画面（噪声、纯色、条纹、渐变）不得被判成任何屏。
    ///
    /// 这条直接保护"宁停不乱点"：整套安全主张都建立在"识别不确定时落 Miss"之上，
    /// 而 margin 唯一性判据正是为此设计。测试用五类典型干扰画面 × 多种子跑，要求
    /// 命中数为零——一旦哪天有人把阈值调松或去掉 margin，这里会先炸。
    #[test]
    fn unrelated_frames_never_match_any_screen() {
        let (fw, fh) = (1328u32, 610u32);
        let short = fh as f64;
        let (pw, ph) = (64u32, 48u32);

        // 素材：从一帧裁一个结构化目标（模拟真实按钮）
        let patch = badge(pw, ph, 0, 5);
        let header = format!(
            "name t_btn\nanchor rb\noffset -160 -120\nsize {} {}\nsearch 250\nthreshold 70\nmargin 10\nsrc {fw} {fh}\npatch {pw} {ph}\n\n",
            permille(pw as f64, short),
            permille(ph as f64, short),
        );
        let mut blob = header.into_bytes();
        blob.extend_from_slice(&patch);
        let set = TargetSet::from_blobs(vec![("t".into(), blob)]).unwrap();
        let rules = ScreenRules::parse("btn_screen = all(t_btn)\n", &set).unwrap();
        let q = HashMap::<String, Query>::new();

        let mut frames: Vec<Vec<u8>> = Vec::new();
        // 1) 纯色（含与素材同亮度的灰）
        frames.push(vec![20u8; (fw * fh) as usize]);
        frames.push(vec![128u8; (fw * fh) as usize]);
        // 2) 白噪声
        for seed in 0..6u64 {
            let mut r = rng(seed * 7919 + 1);
            frames.push(
                (0..fw * fh).map(|_| (r() >> 33) as u8).collect(),
            );
        }
        // 3) 高频竖条纹（最容易与结构化素材"撞形状"的干扰）
        let mut stripes = vec![0u8; (fw * fh) as usize];
        for y in 0..fh {
            for x in 0..fw {
                stripes[(y * fw + x) as usize] = if (x / 2) % 2 == 0 { 235 } else { 40 };
            }
        }
        frames.push(stripes);
        // 4) 渐变（低频、无结构）
        let mut grad = vec![0u8; (fw * fh) as usize];
        for y in 0..fh {
            for x in 0..fw {
                grad[(y * fw + x) as usize] = ((x * 255) / fw) as u8;
            }
        }
        frames.push(grad);
        // 5) 把目标原样画上、但整体位移到搜索域之外（"像但不在该在的地方"）
        let mut shifted = vec![20u8; (fw * fh) as usize];
        blit(&mut shifted, fw, &patch, pw, ph, 200.0, 150.0);
        frames.push(shifted);

        for (i, data) in frames.iter().enumerate() {
            let f = Frame { luma: data, w: fw, h: fh };
            let got = rules.identify(&set, &f, &q, None);
            assert!(
                got.screen.is_none(),
                "第 {i} 号无关画面被误判为 {:?}（证据 {:?}）",
                got.screen,
                got.hits.iter().map(|(n, h)| (n.clone(), h.score, h.margin)).collect::<Vec<_>>()
            );
        }
    }
}
