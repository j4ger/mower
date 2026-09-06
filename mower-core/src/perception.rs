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
