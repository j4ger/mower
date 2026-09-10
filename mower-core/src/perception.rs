//! T1 屏幕指纹（plan §5.2）：带状签名 + pHash + 汉明最近邻。
//!
//! v0 用高度三等分的带状签名近似锚区方案——上半（状态栏/资源条）、
//! 中部（主内容）、底部（导航栏）各自独立 pHash，抗局部动画干扰。
//! 后续按 plan 升级为「归一化锚区坐标 + 多变体 + 权重」，接口已按签名数组留位。

/// 整帧三段带状签名。
pub fn signature3(luma: &[u8], w: usize, h: usize) -> [u64; 3] {
    assert!(w > 0 && h >= 3, "frame too small: {w}x{h}");
    let band = h / 3;
    [
        phash64(luma, w, band),
        phash64(&luma[band * w..2 * band * w], w, band),
        phash64(&luma[2 * band * w..], w, h - 2 * band),
    ]
}

/// 三段签名合计汉明距离（0–192）。
pub fn hamming3(a: &[u64; 3], b: &[u64; 3]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// 经典 pHash：box 缩到 32×32 → 2D DCT-II → 左上 8×8（去 DC）中值比较 → 64 bit。
pub fn phash64(luma: &[u8], w: usize, h: usize) -> u64 {
    const S: usize = 32;
    let mut small = [0f32; S * S];
    // box 降采样：目标像素取源矩形均值
    for (y, row) in small.chunks_mut(S).enumerate() {
        let sy0 = y * h / S;
        let sy1 = ((y + 1) * h / S).max(sy0 + 1);
        for (x, px) in row.iter_mut().enumerate() {
            let sx0 = x * w / S;
            let sx1 = ((x + 1) * w / S).max(sx0 + 1);
            let mut acc = 0u32;
            for sy in sy0..sy1 {
                let row_base = sy * w;
                acc += luma[row_base + sx0..row_base + sx1]
                    .iter()
                    .map(|&v| v as u32)
                    .sum::<u32>();
            }
            let n = ((sx1 - sx0) * (sy1 - sy0)) as f32;
            *px = acc as f32 / n;
        }
    }

    // 可分离 2D DCT-II
    let mut tmp = [0f32; S * S];
    let mut freq = [0f32; S * S];
    dct_axis(&small, &mut tmp, S);
    dct_axis_transposed(&tmp, &mut freq, S);

    // 左上 8×8 低频（跳过 DC [0,0]），按中值生成 64 位
    let mut block = [0f32; 64];
    for (i, b) in block.iter_mut().enumerate() {
        let (u, v) = (i / 8, i % 8);
        *b = freq[u * S + v];
    }
    block[0] = 0f32; // DC 不携带结构信息，剔除
    let mut sorted = block;
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = (sorted[31] + sorted[32]) / 2.0;
    let mut hash = 0u64;
    for (i, b) in block.iter().enumerate() {
        if *b > median {
            hash |= 1 << i;
        }
    }
    hash
}

/// 对 N×N 矩阵逐行做 DCT-II（行内变换）。
fn dct_axis(src: &[f32], dst: &mut [f32], n: usize) {
    let c = std::f32::consts::PI / (2.0 * n as f32);
    for row in 0..n {
        for u in 0..n {
            let mut sum = 0f32;
            for (x, &v) in src[row * n..(row + 1) * n].iter().enumerate() {
                sum += v * ((2 * x + 1) as f32 * u as f32 * c).cos();
            }
            dst[row * n + u] = sum * lambda(u, n);
        }
    }
}

/// 转置版：对 N×N 矩阵逐列做 DCT-II（等价于对列向量行内变换）。
fn dct_axis_transposed(src: &[f32], dst: &mut [f32], n: usize) {
    let c = std::f32::consts::PI / (2.0 * n as f32);
    for col in 0..n {
        for u in 0..n {
            let mut sum = 0f32;
            for (y, chunk) in src.chunks_exact(n).enumerate() {
                sum += chunk[col] * ((2 * y + 1) as f32 * u as f32 * c).cos();
            }
            dst[u * n + col] = sum * lambda(u, n);
        }
    }
}

fn lambda(u: usize, n: usize) -> f32 {
    if u == 0 {
        (1.0 / n as f32).sqrt()
    } else {
        (2.0 / n as f32).sqrt()
    }
}

/// 屏幕指纹库条目。
#[derive(Clone, Debug)]
pub struct ScreenEntry {
    pub signature: [u64; 3],
    pub screen: String,
}

// ---------- 锚区方案（plan §5.2 正式路径） ----------

/// 归一化锚区（x, y, w, h ∈ [0,1]，左上原点）。数值由 packs 按屏幕配置，
/// 选锚禁区：待机动画区、地图内容区、距屏幕外缘 <12dp。
#[derive(Clone, Copy, Debug)]
pub struct Anchor {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    /// 权重，投票时使用；同屏所有锚区权重和即分母
    pub weight: f32,
}

/// 锚区指纹库条目：每个状态携带「多变体 × 锚区」哈希组。
#[derive(Clone, Debug)]
pub struct AnchorEntry {
    pub screen: String,
    /// 每个变体一组与 anchors 等长的哈希
    pub variants: Vec<Vec<u64>>,
}

/// 按锚区集计算一帧的锚区哈希组。
pub fn anchor_signature(
    luma: &[u8],
    w: usize,
    h: usize,
    anchors: &[Anchor],
) -> Vec<u64> {
    anchors
        .iter()
        .map(|a| {
            let x0 = (a.x * w as f32) as usize;
            let y0 = (a.y * h as f32) as usize;
            let x1 = ((a.x + a.w) * w as f32).ceil() as usize;
            let y1 = ((a.y + a.h) * h as f32).ceil() as usize;
            let (x0, y0) = (x0.min(w.saturating_sub(1)), y0.min(h.saturating_sub(1)));
            let (x1, y1) = (x1.clamp(x0 + 1, w), y1.clamp(y0 + 1, h));
            let mut crop = Vec::with_capacity((x1 - x0) * (y1 - y0));
            for row in y0..y1 {
                crop.extend_from_slice(&luma[row * w + x0..row * w + x1]);
            }
            phash64(&crop, x1 - x0, y1 - y0)
        })
        .collect()
}

/// 单锚区汉明容差（/64）。plan §5.2：汉明容差 ≤6/64。
pub const ANCHOR_TOLERANCE: u32 = 6;

/// 状态命中分数阈值。
///
/// plan 原定 ≥0.85（4 锚区全中）。真机实测（2026-09-10）：主题曲轮播的「中部偏左」
/// 锚区压在一条会飘动的白色光带上，该锚区汉明距离恒在 30 上下，于是 3/4 = 0.75
/// 被拒识、整条导航链卡死在 UNKNOWN。锚区一旦落在动画区就永远不可信，靠 0.85 逼它
/// 命中没有意义；真正的护栏是「误判需要 3 个锚区同时巧合命中」，而实测所有错误候选
/// 得分均为 0.00，区分度充足。
pub const HIT_THRESHOLD: f32 = 0.75;

/// 锚区加权投票判定器（plan §5.2：多变体指纹 + 权重，加权 ≥ 阈值命中）。
pub struct AnchorMatcher {
    pub anchors: Vec<Anchor>,
    pub entries: Vec<AnchorEntry>,
    /// 状态命中分数阈值（见 [HIT_THRESHOLD]）
    pub hit_threshold: f32,
}

impl AnchorMatcher {
    pub fn identify(&self, sig: &[u64]) -> Option<(&str, f32)> {
        let mut best: Option<(&str, f32)> = None;
        let mut seen: Vec<&str> = Vec::new();
        for e in &self.entries {
            if seen.contains(&e.screen.as_str()) {
                continue; // 同状态只取首个条目组评估（条目组=同状态多变体的一个代表组）
            }
            seen.push(&e.screen);
            let total: f32 = self.anchors.iter().map(|a| a.weight).sum();
            let mut hits = 0f32;
            for (i, a) in self.anchors.iter().enumerate() {
                let matched = e.variants.iter().any(|v| {
                    v.get(i)
                        .map(|h| (h ^ sig.get(i).unwrap_or(&0)).count_ones() <= ANCHOR_TOLERANCE)
                        .unwrap_or(false)
                });
                if matched {
                    hits += a.weight;
                }
            }
            let score = if total > 0.0 { hits / total } else { 0.0 };
            if score >= self.hit_threshold && best.map(|(_, s)| score > s).unwrap_or(true) {
                best = Some((e.screen.as_str(), score));
            }
        }
        best
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScreenMatch {
    pub screen: String,
    pub distance: u32,
}

/// 最近邻屏幕判定器：签名库内取汉明最近，超过 max_dist 判 UNKNOWN。
pub struct ScreenMatcher {
    entries: Vec<ScreenEntry>,
    max_dist: u32,
}

impl ScreenMatcher {
    pub fn new(entries: Vec<ScreenEntry>, max_dist: u32) -> Self {
        ScreenMatcher { entries, max_dist }
    }

    pub fn identify(&self, signature: &[u64; 3]) -> Option<ScreenMatch> {
        self.entries
            .iter()
            .map(|e| (e, hamming3(signature, &e.signature)))
            .min_by_key(|(_, d)| *d)
            .filter(|(_, d)| *d <= self.max_dist)
            .map(|(e, d)| ScreenMatch { screen: e.screen.clone(), distance: d })
    }
}

// ---------- UniFFI 门面：屏幕身份分类器 ----------

#[derive(uniffi::Record, Clone, Debug)]
pub struct ScreenHit {
    pub screen: String,
    pub score: f32,
}

#[derive(uniffi::Error, Debug)]
pub enum ClassifierError {
    BadDb(String),
    BadFrame(String),
}

impl std::fmt::Display for ClassifierError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ClassifierError::BadDb(m) => write!(f, "指纹库解析失败: {m}"),
            ClassifierError::BadFrame(m) => write!(f, "帧数据非法: {m}"),
        }
    }
}

/// T1 屏幕分类器（导出给 Kotlin）。帧字节 → 屏幕身份，计算全部留在 Rust。
#[derive(uniffi::Object)]
pub struct ScreenClassifier {
    matcher: AnchorMatcher,
}

#[uniffi::export]
impl ScreenClassifier {
    /// 从指纹库文本加载（格式同 replay 工具 `build` 产出）。
    #[uniffi::constructor]
    pub fn from_db_text(text: String) -> Result<Self, ClassifierError> {
        let (anchors, entries) = parse_db_text(&text).map_err(ClassifierError::BadDb)?;
        if anchors.is_empty() || entries.is_empty() {
            return Err(ClassifierError::BadDb("库为空".into()));
        }
        Ok(ScreenClassifier {
            matcher: AnchorMatcher { anchors, entries, hit_threshold: HIT_THRESHOLD },
        })
    }

    /// RGBA_8888 帧 → 屏幕身份；未命中返回 None（调用方按未知屏处理）。
    pub fn identify(
        &self,
        frame: Vec<u8>,
        width: u32,
        height: u32,
    ) -> Result<Option<ScreenHit>, ClassifierError> {
        let expected = width as usize * height as usize * 4;
        if frame.len() != expected {
            return Err(ClassifierError::BadFrame(format!(
                "期望 {expected} 字节，实得 {}",
                frame.len()
            )));
        }
        let luma = rgba_to_luma(&frame);
        let (w, h) = (width as usize, height as usize);
        let sig = anchor_signature(&luma, w, h, &self.matcher.anchors);
        if let Some((screen, score)) = self.matcher.identify(&sig) {
            return Ok(Some(ScreenHit { screen: screen.to_string(), score }));
        }
        // 方向自适应：捕获表面可能是物理竖屏而指纹库按横屏建，
        // 识别失败时双向旋转 90° 重试（真机踩坑 2026-09-10）。
        for rot in [rotate_cw(&luma, w, h), rotate_ccw(&luma, w, h)] {
            let sig_r = anchor_signature(&rot, h, w, &self.matcher.anchors);
            if let Some((screen, score)) = self.matcher.identify(&sig_r) {
                return Ok(Some(ScreenHit { screen: screen.to_string(), score }));
            }
        }
        Ok(None)
    }

    pub fn screen_count(&self) -> u32 {
        self.matcher.entries.len() as u32
    }
}

/// 顺时针旋转 90°（w×h → h×w）。
pub fn rotate_cw(luma: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            out[x * h + (h - 1 - y)] = luma[y * w + x];
        }
    }
    out
}

/// 逆时针旋转 90°（w×h → h×w）。
pub fn rotate_ccw(luma: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            out[(w - 1 - x) * h + y] = luma[y * w + x];
        }
    }
    out
}

/// RGBA_8888 → luma（与 lib.rs 帧处理同系数）。
pub fn rgba_to_luma(frame: &[u8]) -> Vec<u8> {
    frame
        .chunks_exact(4)
        .map(|px| ((px[0] as u32 * 299 + px[1] as u32 * 587 + px[2] as u32 * 114) / 1000) as u8)
        .collect()
}

/// 解析指纹库文本 → (锚区, 条目)。
pub fn parse_db_text(text: &str) -> Result<(Vec<Anchor>, Vec<AnchorEntry>), String> {
    let mut anchors: Option<Vec<Anchor>> = None;
    let mut by_screen: std::collections::HashMap<String, Vec<Vec<u64>>> =
        std::collections::HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("# anchors=") {
            let mut v = Vec::new();
            for part in rest.split(';').filter(|p| !p.trim().is_empty()) {
                let nums: Vec<f32> = part
                    .split(',')
                    .map(|x| x.trim().parse::<f32>().map_err(|e| format!("锚区数值: {e}")))
                    .collect::<Result<_, _>>()?;
                if nums.len() != 4 {
                    return Err("锚区需要 4 个数值".into());
                }
                v.push(Anchor { x: nums[0], y: nums[1], w: nums[2], h: nums[3], weight: 1.0 });
            }
            anchors = Some(v);
            continue;
        }
        let (hex, screen) = line.split_once(' ').ok_or("条目缺少屏幕名")?;
        if hex.len() % 16 != 0 {
            return Err(format!("签名长度非法: {}", hex.len()));
        }
        let sig: Vec<u64> = (0..hex.len() / 16)
            .map(|i| {
                u64::from_str_radix(&hex[i * 16..(i + 1) * 16], 16)
                    .map_err(|e| format!("签名 hex: {e}"))
            })
            .collect::<Result<_, _>>()?;
        by_screen.entry(screen.to_string()).or_default().push(sig);
    }
    let anchors = anchors.ok_or("缺少 # anchors= 头")?;
    let entries = by_screen
        .into_iter()
        .map(|(screen, variants)| AnchorEntry { screen, variants })
        .collect();
    Ok((anchors, entries))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                out.push(f(x, y));
            }
        }
        out
    }

    #[test]
    fn identical_image_distance_zero() {
        let img = make(256, 256, |x, y| ((x * 7 + y * 13) % 251) as u8);
        let s1 = signature3(&img, 256, 256);
        let s2 = signature3(&img, 256, 256);
        assert_eq!(hamming3(&s1, &s2), 0);
    }

    /// 跨语言基准：采指纹工具（training/collect/fingerprint.py --self-test）产出的
    /// 哈希必须与本函数**逐位**一致。工具一旦偏离（例如换用 Python 3.12 的补偿求和
    /// `sum()`），生成的指纹条目在真机上会系统性漏识，且现象是「识别率莫名偏低」，
    /// 极难反查——所以在这里钉一个确定性的已知答案。
    #[test]
    fn phash64_reference_fixture() {
        let img = make(64, 64, |x, y| ((x * 7 + y * 13) % 256) as u8);
        assert_eq!(
            phash64(&img, 64, 64),
            0x5af0a570a771a571,
            "基准值变了：若确为算法修正，请同步更新 fingerprint.py --self-test 的常量"
        );
    }

    #[test]
    fn brightness_shift_small_distance() {
        // 整体提亮不改变结构 → pHash 应几乎不变
        let img = make(256, 256, |x, y| ((x / 16 % 2 * 200 + y / 16 % 2 * 40) as u8).min(200));
        let bright: Vec<u8> = img.iter().map(|&v| v.saturating_add(40)).collect();
        let s1 = signature3(&img, 256, 256);
        let s2 = signature3(&bright, 256, 256);
        assert!(hamming3(&s1, &s2) < 24, "got {}", hamming3(&s1, &s2));
    }

    #[test]
    fn distinct_patterns_far_apart() {
        let stripes = make(256, 256, |x, _| if x % 32 < 16 { 230 } else { 20 });
        let checker = make(256, 256, |x, y| if (x / 16 + y / 16) % 2 == 0 { 230 } else { 20 });
        let d = hamming3(&signature3(&stripes, 256, 256), &signature3(&checker, 256, 256));
        assert!(d > 60, "stripes vs checker distance {d}");
    }

    #[test]
    fn matcher_identifies_and_rejects() {
        let home = make(256, 256, |x, y| if x < 128 { 240 } else { 10 });
        let base = make(256, 256, |x, y| if y < 128 { 240 } else { 10 });
        let matcher = ScreenMatcher::new(
            vec![
                ScreenEntry { signature: signature3(&home, 256, 256), screen: "home".into() },
                ScreenEntry { signature: signature3(&base, 256, 256), screen: "base".into() },
            ],
            60,
        );
        assert_eq!(matcher.identify(&signature3(&home, 256, 256)).unwrap().screen, "home");
        // 库外画面（噪点）应被距离阈值拒识
        let noise = make(256, 256, |x, y| ((x * 31 + y * 17) % 2 * 255) as u8);
        let m = matcher.identify(&signature3(&noise, 256, 256));
        if let Some(m) = m {
            assert!(m.distance > 40, "noise matched too close: {:?}", m);
        }
    }
}

#[cfg(test)]
mod anchor_tests {
    use super::*;

    fn make(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                out.push(f(x, y));
            }
        }
        out
    }

    fn anchors() -> [Anchor; 2] {
        [
            // 锚1：左半，权重 2（两变体在此稳定）
            Anchor { x: 0.0, y: 0.0, w: 0.5, h: 1.0, weight: 2.0 },
            // 锚2：右半，权重 1（变体间在此变化）
            Anchor { x: 0.5, y: 0.0, w: 0.5, h: 1.0, weight: 1.0 },
        ]
    }

    /// 锚区裁剪正确性：同图重算哈希一致；不同区域哈希不同
    #[test]
    fn anchor_signature_is_stable_and_localized() {
        let img = make(256, 256, |x, _| if x < 128 { 240 } else { 20 });
        let a = [Anchor { x: 0.5, y: 0.0, w: 0.5, h: 1.0, weight: 1.0 }];
        let s1 = anchor_signature(&img, 256, 256, &a);
        let s2 = anchor_signature(&img, 256, 256, &a);
        assert_eq!(s1, s2);
        let left = [Anchor { x: 0.0, y: 0.0, w: 0.5, h: 1.0, weight: 1.0 }];
        let s3 = anchor_signature(&img, 256, 256, &left);
        assert_ne!(s1[0], s3[0]);
    }

    /// 多变体加权投票：自身变体满分命中；仅权重 2 的锚匹配 → 2/3 < 0.75 拒识
    #[test]
    fn anchor_matcher_votes_with_weights_and_threshold() {
        let a = anchors();
        let v_a = make(256, 256, |x, y| if x < 128 { 240 } else { if y < 128 { 200 } else { 30 } });
        let v_b = make(256, 256, |x, y| if x < 128 { 240 } else { if y < 128 { 40 } else { 210 } });
        let entry = AnchorEntry {
            screen: "home".into(),
            variants: vec![
                anchor_signature(&v_a, 256, 256, &a),
                anchor_signature(&v_b, 256, 256, &a),
            ],
        };
        let matcher =
            AnchorMatcher { anchors: a.to_vec(), entries: vec![entry], hit_threshold: HIT_THRESHOLD };

        let r = matcher.identify(&anchor_signature(&v_a, 256, 256, &a)).unwrap();
        assert_eq!(r.0, "home");
        assert!(r.1 >= HIT_THRESHOLD);

        // 查询帧：左半与库一致（权重 2 命中），右半竖条纹（锚 2 双变体均不匹配）
        let q = make(256, 256, |x, _| if x < 128 { 240 } else { if x % 32 < 16 { 230 } else { 20 } });
        assert!(
            matcher.identify(&anchor_signature(&q, 256, 256, &a)).is_none(),
            "2/3 = 0.667 < 0.75 应拒识"
        );
    }

    /// 真机回归（2026-09-10）：4 锚区中有 1 个压在动画区时应仍能识别。
    ///
    /// 主题曲轮播的「中部偏左」锚区盖住会飘动的光带，该锚区哈希与库中任何变体都
    /// 差 ~32 位；若阈值按「4 个全中」定（0.85），整条导航链会永久卡在 UNKNOWN。
    /// 反过来，2 个锚区失效（≤0.5）必须拒识——否则就是拿猜测当识别。
    #[test]
    fn anchor_matcher_tolerates_single_animated_anchor() {
        let a = [
            Anchor { x: 0.0, y: 0.0, w: 0.5, h: 0.5, weight: 1.0 },
            Anchor { x: 0.5, y: 0.0, w: 0.5, h: 0.5, weight: 1.0 },
            Anchor { x: 0.0, y: 0.5, w: 0.5, h: 0.5, weight: 1.0 },
            Anchor { x: 0.5, y: 0.5, w: 0.5, h: 0.5, weight: 1.0 },
        ];
        // 四个象限各给一种结构性纹理（纯色区 pHash 恒为 0，会互相碰撞）
        let stable = make(256, 256, |x, y| match (x < 128, y < 128) {
            (true, true) => if x % 16 < 8 { 240 } else { 20 },
            (false, true) => if y % 16 < 8 { 240 } else { 20 },
            (true, false) => if (x / 16 + y / 16) % 2 == 0 { 230 } else { 25 },
            (false, false) => if (x + y) % 16 < 8 { 240 } else { 20 },
        });
        // 动画帧：左下象限（=锚 3）内容被替换
        let animated = make(256, 256, |x, y| match (x < 128, y < 128) {
            (true, true) => if x % 16 < 8 { 240 } else { 20 },
            (false, true) => if y % 16 < 8 { 240 } else { 20 },
            (true, false) => if (x / 16 + y / 16) % 2 == 1 { 230 } else { 25 },
            (false, false) => if (x + y) % 16 < 8 { 240 } else { 20 },
        });
        // 更差：左下 + 右下（锚 3、4）都变了
        let two_broken = make(256, 256, |x, y| match (x < 128, y < 128) {
            (true, true) => if x % 16 < 8 { 240 } else { 20 },
            (false, true) => if y % 16 < 8 { 240 } else { 20 },
            (true, false) => if (x / 16 + y / 16) % 2 == 1 { 230 } else { 25 },
            (false, false) => if (x + 2 * y) % 20 < 10 { 240 } else { 20 },
        });
        let matcher = AnchorMatcher {
            anchors: a.to_vec(),
            entries: vec![AnchorEntry {
                screen: "maintheme".into(),
                variants: vec![anchor_signature(&stable, 256, 256, &a)],
            }],
            hit_threshold: HIT_THRESHOLD,
        };

        let r = matcher.identify(&anchor_signature(&animated, 256, 256, &a)).unwrap();
        assert_eq!(r.0, "maintheme");
        assert_eq!(r.1, 0.75, "3/4 应恰好落在命中线上");

        assert!(
            matcher.identify(&anchor_signature(&two_broken, 256, 256, &a)).is_none(),
            "2/4 = 0.5 应拒识（宁停不乱点）"
        );
    }

    /// 完全无关节面应被拒识（而非错误匹配）
    #[test]
    fn anchor_matcher_rejects_unrelated() {
        let a = anchors();
        let v = make(256, 256, |x, y| if x < 128 { 240 } else { 30 });
        let matcher = AnchorMatcher {
            anchors: a.to_vec(),
            entries: vec![AnchorEntry {
                screen: "home".into(),
                variants: vec![anchor_signature(&v, 256, 256, &a)],
            }],
            hit_threshold: HIT_THRESHOLD,
        };
        let unrelated = make(256, 256, |x, y| if y < 128 { 240 } else { 30 });
        assert!(matcher.identify(&anchor_signature(&unrelated, 256, 256, &a)).is_none());
    }
}

#[cfg(test)]
mod classifier_tests {
    use super::*;

    fn synthetic_db() -> String {
        // 两张合成"屏幕"：左白右黑 / 上白下黑
        let a = make_img(256, 256, |x, _| if x < 128 { 240 } else { 20 });
        let b = make_img(256, 256, |_, y| if y < 128 { 240 } else { 20 });
        let anchors = [Anchor { x: 0.0, y: 0.0, w: 1.0, h: 1.0, weight: 1.0 }];
        let sa = anchor_signature(&a, 256, 256, &anchors);
        let sb = anchor_signature(&b, 256, 256, &anchors);
        format!(
            "# anchors=0.0,0.0,1.0,1.0\n{} home\n{} base\n",
            sa.iter().map(|h| format!("{h:016x}")).collect::<String>(),
            sb.iter().map(|h| format!("{h:016x}")).collect::<String>(),
        )
    }

    fn make_img(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                out.push(f(x, y));
            }
        }
        out
    }

    fn rgba_of(luma: &[u8]) -> Vec<u8> {
        luma.iter().flat_map(|&v| [v, v, v, 255]).collect()
    }

    #[test]
    fn classifier_loads_db_and_identifies() {
        let clf = ScreenClassifier::from_db_text(synthetic_db()).unwrap();
        assert_eq!(clf.screen_count(), 2);
        let home = make_img(256, 256, |x, _| if x < 128 { 240 } else { 20 });
        let hit = clf.identify(rgba_of(&home), 256, 256).unwrap().unwrap();
        assert_eq!(hit.screen, "home");
        assert!(hit.score >= HIT_THRESHOLD);
    }

    #[test]
    fn classifier_rejects_bad_frame_and_bad_db() {
        let clf = ScreenClassifier::from_db_text(synthetic_db()).unwrap();
        assert!(matches!(
            clf.identify(vec![0; 10], 256, 256),
            Err(ClassifierError::BadFrame(_))
        ));
        assert!(matches!(
            ScreenClassifier::from_db_text("garbage".into()),
            Err(ClassifierError::BadDb(_))
        ));
    }

    #[test]
    fn classifier_returns_none_for_unrelated_screen() {
        let clf = ScreenClassifier::from_db_text(synthetic_db()).unwrap();
        // 噪点画面 → 未命中
        let noise = make_img(256, 256, |x, y| ((x * 31 + y * 17) % 2 * 255) as u8);
        assert!(clf.identify(rgba_of(&noise), 256, 256).unwrap().is_none());
    }
}

#[cfg(test)]
mod rotation_tests {
    use super::*;

    fn make_img(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                out.push(f(x, y));
            }
        }
        out
    }

    #[test]
    fn rotate90_transposes_dimensions_and_content() {
        // 2×3 图：每格值 = 索引
        let img = make_img(2, 3, |x, y| (y * 2 + x) as u8);
        let r = rotate_cw(&img, 2, 3);
        assert_eq!(r.len(), 6);
        // 旋转后为 3×2：(x,y) → (h-1-y, x) 即原 (0,0)→(2,0), (1,0)→(2,1)…
        assert_eq!(r[0], img[4]); // 新(0,0) = 原(0,2)
        assert_eq!(r[5], img[1]); // 新(2,1) = 原(1,0)
    }

    /// 竖屏帧旋转后应能被横屏指纹库识别（真机踩坑回归）
    #[test]
    fn classifier_matches_rotated_frame() {
        // 横屏"屏幕"：左半白右半黑
        let landscape = make_img(256, 128, |x, _| if x < 128 { 240 } else { 20 });
        let anchors = [Anchor { x: 0.0, y: 0.0, w: 1.0, h: 1.0, weight: 1.0 }];
        let sig = anchor_signature(&landscape, 256, 128, &anchors);
        let db = format!(
            "# anchors=0.0,0.0,1.0,1.0\n{} home\n",
            sig.iter().map(|h| format!("{h:016x}")).collect::<String>()
        );
        let clf = ScreenClassifier::from_db_text(db).unwrap();

        // 把横屏图逆时针转 90° 得到"竖屏捕获帧"
        let portrait = rotate_ccw(&landscape, 256, 128); // 128×256
        let rgba: Vec<u8> = portrait.iter().flat_map(|&v| [v, v, v, 255]).collect();
        let hit = clf.identify(rgba, 128, 256).unwrap();
        assert!(hit.is_some(), "旋转帧应能通过 fallback 匹配");
        assert_eq!(hit.unwrap().screen, "home");
    }
}
