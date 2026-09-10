//! T1.5 模板定位（定位器管线：动作引用语义目标，坐标现场解算）。
//!
//! 坐标降级链（ADR-0003）：模板未命中 → 不盲点先验坐标 → 按「无可用转移」
//! 处理（Wait + 重试机制升级）——把盲点从系统里结构性消灭。
//!
//! 匹配算法：偏移补偿 MAD（offset-compensated mean absolute difference）。
//! 窗口均值用积分图 O(1) 取；全局亮度变化（自动亮度）由偏移补偿吸收。
//! 真机数据就位后若需提速：步长加大 / 积分图做 Σ|f-t-a|，先保正确性。

/// 模板命中阈值：补偿偏移后的平均绝对差（0-255）。UI 同源渲染下实测可到 <6，
/// 留裕量取 12；超阈值 = 未命中。
const MAD_MATCH_THRESHOLD: f64 = 12.0;

/// 单个模板：名字 + 尺寸 + 归一化区域（工具参考）+ 基准亮度面。
#[derive(Clone, Debug)]
pub struct TemplateEntry {
    pub name: String,
    pub w: u32,
    pub h: u32,
    /// 归一化区域 (x, y, w, h)，从裁剪帧推导；匹配时按先验重定位，仅供工具链参考
    pub region: (f64, f64, f64, f64),
    pub luma: Vec<u8>,
}

impl TemplateEntry {
    fn mean(&self) -> f64 {
        self.luma.iter().map(|&v| v as f64).sum::<f64>() / self.luma.len().max(1) as f64
    }

    /// 方差过小的模板在任何位置都能"匹配"——解析期拒绝（宁停不乱点）。
    fn is_usable(&self) -> bool {
        let m = self.mean();
        let var = self
            .luma
            .iter()
            .map(|&v| (v as f64 - m) * (v as f64 - m))
            .sum::<f64>()
            / self.luma.len().max(1) as f64;
        var.sqrt() >= 4.0
    }
}

/// 模板包：全部已知模板的注册表（来自 `.tpl` 素材；本地采集、不入库，见 .gitignore）。
#[derive(Clone, Debug, Default)]
pub struct TemplatePack {
    entries: Vec<TemplateEntry>,
}

impl TemplatePack {
    /// 解析一个 .tpl blob：首行文本头 `name w h rx ry rw rh\n`，其余为原始亮度字节。
    pub fn parse(blob: &[u8]) -> Result<TemplateEntry, String> {
        let nl = blob.iter().position(|&b| b == b'\n').ok_or("tpl: 缺头部行")?;
        let header = std::str::from_utf8(&blob[..nl]).map_err(|e| format!("tpl 头: {e}"))?;
        let mut parts = header.split_whitespace();
        let name = parts.next().ok_or("tpl: 缺 name")?.to_string();
        let mut num = |k: &str| -> Result<f64, String> {
            parts
                .next()
                .ok_or_else(|| format!("tpl: 缺 {k}"))?
                .parse::<f64>()
                .map_err(|e| format!("tpl: {k} 非数字 {e}"))
        };
        let w = num("w")? as u32;
        let h = num("h")? as u32;
        let region = (num("rx")?, num("ry")?, num("rw")?, num("rh")?);
        let rest = &blob[nl + 1..];
        let expect = w as usize * h as usize;
        if rest.len() != expect {
            return Err(format!("tpl {name}: 亮度 {}/{} 字节不符", rest.len(), expect));
        }
        let entry = TemplateEntry { name, w, h, region, luma: rest.to_vec() };
        if !entry.is_usable() {
            return Err(format!("tpl {}: 方差过小，无法定位", entry.name));
        }
        Ok(entry)
    }

    /// 由已解析条目构建（坏条目由调用方丢弃）；重名视为打包错误 → 整包弃用
    /// （两个来源提供同一目标 → 无法判定用哪个，宁停不乱点）。
    pub fn from_entries(mut entries: Vec<TemplateEntry>) -> Self {
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        let n = entries.len();
        entries.dedup_by(|a, b| a.name == b.name);
        if entries.len() != n {
            eprintln!("locate: 存在重名模板，整包弃用（TapTpl 降级为守卫失败）");
            entries.clear();
        }
        TemplatePack { entries }
    }

    pub fn get(&self, name: &str) -> Option<&TemplateEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// 帧视图：FSM 安全壳解算 TapTpl 的只读感知面。
pub struct FrameView<'a> {
    pub luma: &'a [u8],
    pub w: u32,
    pub h: u32,
    pub pack: &'a TemplatePack,
}

impl FrameView<'_> {
    /// 解算模板定位：以先验中心为锚、模板尺寸 ×3 为搜索半径，命中返回
    /// **归一化模板中心**。未命中 → None（调用方按守卫失败处理，不回退盲点）。
    pub fn resolve(&self, name: &str, prior: (f64, f64)) -> Option<(f64, f64)> {
        let tpl = self.pack.get(name)?;
        find(tpl, self.luma, self.w, self.h, prior)
    }
}

/// 在先验附近搜索模板，返回归一化中心。亮度面，无 alpha 通道。
pub fn find(
    tpl: &TemplateEntry,
    luma: &[u8],
    fw: u32,
    fh: u32,
    prior: (f64, f64),
) -> Option<(f64, f64)> {
    let (tw, th) = (tpl.w as usize, tpl.h as usize);
    if tw == 0 || th == 0 || fw < tpl.w || fh < tpl.h {
        return None;
    }
    let (fw, fh) = (fw as usize, fh as usize);

    // 积分图：任意窗口均值 O(1)
    let integral = |img: &[u8]| -> Vec<u64> {
        let mut s = vec![0u64; (fw + 1) * (fh + 1)];
        for y in 0..fh {
            let mut row = 0u64;
            for x in 0..fw {
                row += img[y * fw + x] as u64;
                s[(y + 1) * (fw + 1) + x + 1] = s[y * (fw + 1) + x + 1] + row;
            }
        }
        s
    };
    let prefix = integral(luma);
    let window_mean = |x: usize, y: usize| -> f64 {
        let x1 = x + tw;
        let y1 = y + th;
        let sum = prefix[y1 * (fw + 1) + x1] + prefix[y * (fw + 1) + x]
            - prefix[y * (fw + 1) + x1]
            - prefix[y1 * (fw + 1) + x];
        sum as f64 / (tw * th) as f64
    };

    let t_mean = tpl.mean();
    // 单点打分：偏移补偿 MAD（全局亮度变化由窗口均值差吸收）
    let score_at = |x: usize, y: usize| -> f64 {
        let a = window_mean(x, y) - t_mean;
        let mut acc = 0f64;
        for ty in 0..th {
            let frow = (y + ty) * fw + x;
            let trow = ty * tw;
            for tx in 0..tw {
                let d = luma[frow + tx] as f64 - tpl.luma[trow + tx] as f64 - a;
                acc += d.abs();
            }
        }
        acc / (tw * th) as f64
    };

    // 先验中心 ± 模板尺寸×3（轮播/布局漂移的裕量）
    let px = (prior.0 * fw as f64) as i64;
    let py = (prior.1 * fh as f64) as i64;
    let mx = (tw * 3) as i64;
    let my = (th * 3) as i64;
    let x0 = (px - mx).max(0) as usize;
    let x1 = ((px + mx) as usize).min(fw - tw);
    let y0 = (py - my).max(0) as usize;
    let y1 = ((py + my) as usize).min(fh - th);
    if x0 > x1 || y0 > y1 {
        return None; // 先验在模板可安放区域之外：无解
    }

    // 粗扫步长 2 找候选，候选 ±2 内步长 1 精修（纯步长 2 会漏掉与
    // 搜索起点奇偶不对齐的精确位置）
    let mut best = (f64::MAX, x0, y0);
    let mut y = y0;
    while y <= y1 {
        let mut x = x0;
        while x <= x1 {
            let s = score_at(x, y);
            if s < best.0 {
                best = (s, x, y);
            }
            x += 2;
        }
        y += 2;
    }
    let mut refine = best;
    let mut yy = best.2.saturating_sub(2).max(y0);
    while yy <= (best.2 + 2).min(y1) {
        let mut xx = best.1.saturating_sub(2).max(x0);
        while xx <= (best.1 + 2).min(x1) {
            let s = score_at(xx, yy);
            if s < refine.0 {
                refine = (s, xx, yy);
            }
            xx += 1;
        }
        yy += 1;
    }

    if refine.0 <= MAD_MATCH_THRESHOLD {
        Some((
            (refine.1 + tw / 2) as f64 / fw as f64,
            (refine.2 + th / 2) as f64 / fh as f64,
        ))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 合成帧：底色 20，在 (bx, by) 处贴一块 16×8 的亮块模板（中央 10×4 亮 190）。
    /// 亮点取 190 而非 220：真实亮度变化会把过亮像素顶到 255 饱和、破坏
    /// 偏移不变性——真机采模板应避开过曝区（见 brightness 测试）。
    fn make_frame(w: u32, h: u32, bx: usize, by: usize, shift: i32) -> Vec<u8> {
        let mut f = vec![20i32; (w as usize) * (h as usize)];
        for y in by..by + 8 {
            for x in bx..bx + 16 {
                if (y - by) >= 2 && (y - by) < 6 && (x - bx) >= 3 && (x - bx) < 13 {
                    f[y * w as usize + x] = 190;
                }
            }
        }
        f.iter().map(|&v| (v + shift).clamp(0, 255) as u8).collect()
    }

    fn make_tpl_blob(name: &str, bx: usize, by: usize, fw: u32, fh: u32) -> Vec<u8> {
        // 从同一 make_frame 裁出模板（保证模式一致），区域即其原始位置
        let frame = make_frame(fw, fh, bx, by, 0);
        let (tw, th) = (16u32, 8u32);
        let mut luma = Vec::with_capacity((tw * th) as usize);
        for y in by..by + th as usize {
            for x in bx..bx + tw as usize {
                luma.push(frame[y * fw as usize + x]);
            }
        }
        let mut out = format!(
            "{name} {tw} {th} {:.4} {:.4} {:.4} {:.4}\n",
            bx as f64 / fw as f64, by as f64 / fh as f64,
            tw as f64 / fw as f64, th as f64 / fh as f64
        )
        .into_bytes();
        out.extend_from_slice(&luma);
        out
    }

    #[test]
    fn finds_template_at_expected_center() {
        let (fw, fh) = (120u32, 80u32);
        let frame = make_frame(fw, fh, 52, 30, 0); // 模板中心 (60, 34)
        let pack = TemplatePack::from_entries(vec![TemplatePack::parse(&make_tpl_blob("btn_x", 52, 30, fw, fh)).unwrap()]);
        let view = FrameView { luma: &frame, w: fw, h: fh, pack: &pack };
        // 先验给在真实位置附近（±8% 内偏移都能命中）
        let hit = view.resolve("btn_x", (0.50, 0.43)).expect("应命中");
        assert!((hit.0 - 60.0 / 120.0).abs() < 2.0 / 120.0, "x={}", hit.0);
        assert!((hit.1 - 34.0 / 80.0).abs() < 2.0 / 80.0, "y={}", hit.1);
    }

    #[test]
    fn brightness_shift_still_matches() {
        let (fw, fh) = (120u32, 80u32);
        let frame = make_frame(fw, fh, 52, 30, 40); // 全局亮度 +40（自动亮度）
        let pack = TemplatePack::from_entries(vec![TemplatePack::parse(&make_tpl_blob("btn_x", 52, 30, fw, fh)).unwrap()]);
        let view = FrameView { luma: &frame, w: fw, h: fh, pack: &pack };
        assert!(view.resolve("btn_x", (0.5, 0.42)).is_some(), "亮度偏移应被偏移补偿吸收");
    }

    #[test]
    fn miss_returns_none_instead_of_guessing() {
        let (fw, fh) = (120u32, 80u32);
        let frame = vec![10u8; (fw * fh) as usize]; // 纯底色：模式不存在
        let pack = TemplatePack::from_entries(vec![TemplatePack::parse(&make_tpl_blob("btn_x", 52, 30, fw, fh)).unwrap()]);
        let view = FrameView { luma: &frame, w: fw, h: fh, pack: &pack };
        assert_eq!(view.resolve("btn_x", (0.5, 0.42)), None, "纯底色不应命中");
    }

    #[test]
    fn blob_parse_validates() {
        let blob = make_tpl_blob("btn_x", 52, 30, 120, 80);
        let e = TemplatePack::parse(&blob).unwrap();
        assert_eq!(e.name, "btn_x");
        assert_eq!((e.w, e.h), (16, 8));
        // 篡改亮度长度 → 解析失败
        let mut bad = blob.clone();
        bad.pop();
        assert!(TemplatePack::parse(&bad).is_err());
        // 常数模板（零方差）→ 拒绝
        let mut flat = b"flat 4 4 0 0 0.1 0.1\n".to_vec();
        flat.extend_from_slice(&[100u8; 16]);
        assert!(TemplatePack::parse(&flat).is_err());
    }

    /// 本地已采的模板必须全部可解析（坏模板只会在真机上表现为「模板未命中 →
    /// 守卫失败」，排查成本远高于在这里挡住）。
    ///
    /// 模板不入库（`.tpl` 内是游戏画面派生的亮度面，属采集素材，见 .gitignore），
    /// 所以仓库里通常没有这个目录——目录缺失时跳过，不当作失败；存在则必须全部合格。
    #[test]
    fn local_templates_parse_and_are_usable() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../training/templates");
        if !dir.is_dir() {
            eprintln!("跳过：{} 不存在（模板为本地采集素材，不入库）", dir.display());
            return;
        }
        let mut names = Vec::new();
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("tpl") {
                continue;
            }
            let blob = std::fs::read(&path).unwrap();
            let t = TemplatePack::parse(&blob)
                .unwrap_or_else(|e| panic!("{} 解析失败: {e}", path.display()));
            assert!(t.is_usable(), "{} 方差过小，无法定位", path.display());
            names.push(t.name.clone());
        }
        // 重名会让整包被弃用（TemplatePack::from_entries），必须在这里拦住
        let mut sorted = names.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "模板重名: {names:?}");
    }
}
