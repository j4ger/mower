//! 离线感知验收台（ADR-0004 决策六）。
//!
//! 对一目录的帧跑**生产用的那套匹配与规则**，输出每屏 precision/recall、弃权率、
//! 误判去向与 margin 分布。存在的意义：MAA/FGA/FGO-py 这类项目全靠实战回归发现感知
//! 问题，而我们有 dump 帧 + 这个工具，就能把"感知能不能用"变成上机前可量化、
//! 可回归的门槛——素材未过线就不许上机。
//!
//! 刻意复用 `mower_core::percept` 而不是另写一遍 Python 实现：**量到的就是跑的那套**。
//! Python 侧（training/collect/percept.py）只负责把 PNG 转成与核心逐位一致的亮度面。
//!
//! 用法：
//!   percept_eval <targets_dir> <rules_file> <frames_dir>
//!
//! 帧文件名约定：`<期望屏名>__<宽>x<高>__<序号>.luma`，内容为该帧的原始亮度字节。
//! 期望屏名写 `unknown` 表示"这一帧本来就不该被识别成任何屏"。

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use mower_core::percept::{Frame, Query, ScreenRules, TargetSet};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // `--sweep`：不跑逐帧判定，改为**阈值自标定**——对每个目标统计"该出现帧上的
    // 最低分"与"不该出现帧上的最高分"，给出 threshold/margin 建议，并可写回素材。
    // 动机：现在这两个值是人手挑的默认（70/10），素材一多就没人愿意逐个调；
    // 而 eval 里本来就有全部原始分数，标定不该靠猜。
    let sweep = args.iter().any(|a| a == "--sweep");
    let apply = args.iter().any(|a| a == "--apply");
    let pos: Vec<String> = args.iter().filter(|a| !a.starts_with("--")).cloned().collect();
    if pos.len() != 4 {
        eprintln!("用法: percept_eval [--sweep] [--apply] <targets_dir> <rules_file> <frames_dir>");
        std::process::exit(2);
    }
    let (targets_dir, rules_path, frames_dir) = (&pos[1], &pos[2], &pos[3]);

    let mut blobs: Vec<(String, Vec<u8>)> = Vec::new();
    for (source, path) in scan_layer(targets_dir) {
        match std::fs::read(&path) {
            Ok(bytes) => blobs.push((source, bytes)),
            Err(e) => eprintln!("跳过 {path:?}: {e}"),
        }
    }
    let set = match TargetSet::from_blobs(blobs) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("目标素材加载失败: {e}");
            std::process::exit(1);
        }
    };
    let rules_text = std::fs::read_to_string(rules_path).unwrap_or_else(|e| {
        eprintln!("规则读取失败 {rules_path}: {e}");
        std::process::exit(1);
    });
    let rules = match ScreenRules::parse(&rules_text, &set) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("规则解析失败: {e}");
            std::process::exit(1);
        }
    };

    println!(
        "素材 {} 个目标 / 规则 {} 屏（关卡：{}）",
        set.len(),
        rules.screens().len(),
        targets_dir
    );

    if sweep {
        sweep_thresholds(&set, &rules, frames_dir, apply);
        return;
    }

    let mut frames: Vec<PathBuf> = std::fs::read_dir(frames_dir)
        .unwrap_or_else(|e| {
            eprintln!("帧目录读取失败 {frames_dir}: {e}");
            std::process::exit(1);
        })
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("luma"))
        .collect();
    frames.sort();
    if frames.is_empty() {
        eprintln!("没有 .luma 帧（用 percept.py frames 生成）");
        std::process::exit(1);
    }

    let mut total = 0usize;
    let mut correct = 0usize;
    let mut abstained = 0usize;
    // 未适配的屏（规则里还没写它）：不算判错，但计数——门槛只对已适配的屏负责。
    let mut unadapted = 0usize;
    let mut per_screen: HashMap<String, (usize, usize)> = HashMap::new(); // 屏 → (对, 总)
    let mut confusions: HashMap<(String, String), usize> = HashMap::new();
    let mut failures: Vec<String> = Vec::new();
    let mut margins: Vec<f64> = Vec::new();

    for path in &frames {
        let Some((expected, w, h)) = parse_frame_name(path) else {
            eprintln!("跳过（命名不符合 <屏名>__<宽>x<高>__<n>.luma）: {path:?}");
            continue;
        };
        let luma = std::fs::read(path).unwrap();
        if luma.len() != (w * h) as usize {
            eprintln!("跳过（尺寸不符 {w}x{h} vs {} 字节）: {path:?}", luma.len());
            continue;
        }
        let f = Frame { luma: &luma, w, h };
        // 还没适配的屏（规则里没有它）按 `unknown` 处理：我们尚未对它做出任何声明，
        // 所以不拿它当"判错"；但它**也不许被误认成别的已知屏**——那才是真误报，
        // 所以期望写成 unknown（要求识别不出任何屏），只是单独计数、不混进门槛分母。
        let expected = if expected == "unknown" || rules.expr_of(&expected).is_some() {
            expected
        } else {
            unadapted += 1;
            "unknown".to_string()
        };
        // 刻意用 expected=None（全局扫描的最坏情况）——上机时我们总是先判期望屏，
        // 这里按最坏情况量，得到的数字才是下限。
        let got = rules.identify(&set, &f, &HashMap::<String, Query>::new(), None);
        total += 1;
        let entry = per_screen.entry(expected.clone()).or_insert((0, 0));
        entry.1 += 1;

        match (got.screen.as_deref(), expected.as_str()) {
            (Some(g), e) if g == e => {
                correct += 1;
                entry.0 += 1;
            }
            (None, "unknown") => {
                correct += 1;
                abstained += 1;
                entry.0 += 1;
            }
            (Some(g), e) => {
                *confusions.entry((e.to_string(), g.to_string())).or_insert(0) += 1;
                failures.push(format!(
                    "{}: 期望 {e}，实得 {g}  命中证据={:?}  未命中={:?}",
                    path.file_name().unwrap().to_string_lossy(),
                    evidence_of(&got.hits),
                    why_missed(&got.misses),
                ));
            }
            (None, e) => {
                abstained += 1;
                failures.push(format!(
                    "{}: 期望 {e}，实得 UNKNOWN  未命中={:?}",
                    path.file_name().unwrap().to_string_lossy(),
                    why_missed(&got.misses),
                ));
            }
        }
        for (_, h) in &got.hits {
            margins.push(h.margin);
        }
    }

    println!("\n== 汇总（{total} 帧，含最坏情况：不借助期望屏先验）==");
    println!(
        "正确 {correct}/{total}（{:.1}%），其中弃权 {abstained}",
        100.0 * correct as f64 / total.max(1) as f64
    );
    let mut screens: Vec<_> = per_screen.iter().collect();
    screens.sort_by_key(|(k, _)| (*k).clone());
    println!("\n每屏：");
    for (name, (ok, n)) in screens {
        println!("  {name:16} {ok}/{n}");
    }
    if !confusions.is_empty() {
        println!("\n误判去向：");
        let mut c: Vec<_> = confusions.iter().collect();
        c.sort_by(|a, b| b.1.cmp(a.1));
        for ((from, to), n) in c {
            println!("  {from} → {to}  ×{n}");
        }
    }
    if !margins.is_empty() {
        margins.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "\n命中 margin：最小 {:.3} / 中位 {:.3} / 最大 {:.3}",
            margins[0],
            margins[margins.len() / 2],
            margins[margins.len() - 1]
        );
    }
    if !failures.is_empty() {
        println!("\n未过线帧（{}）：", failures.len());
        for f in &failures {
            println!("  {f}");
        }
    }

    // 退出码即门槛：有未过线帧就非零，便于接进脚本/CI
    std::process::exit(if failures.is_empty() { 0 } else { 1 });
}

/// 递归收集目录下的 `.tgt`，返回 (来源标签, 路径)。
/// 子目录名当作来源标签（default / device / client / user 分层），便于日志追责。
fn scan_layer(root: &str) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    let root = Path::new(root);
    let mut stack = vec![(root.to_path_buf(), "default".to_string())];
    while let Some((dir, label)) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                let l = p
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or(label.clone());
                stack.push((p, l));
            } else if p.extension().and_then(|s| s.to_str()) == Some("tgt") {
                out.push((label.clone(), p));
            }
        }
    }
    // 按路径排序，保证"后加载的覆盖先加载的"这一分层语义可预期
    out.sort_by(|a, b| a.1.cmp(&b.1));
    out
}

/// 解析 `<屏名>__<宽>x<高>__<n>.luma`。
fn parse_frame_name(path: &Path) -> Option<(String, u32, u32)> {
    let stem = path.file_stem()?.to_str()?;
    let mut it = stem.split("__");
    let screen = it.next()?.to_string();
    let dims = it.next()?;
    let (w, h) = dims.split_once('x')?;
    Some((screen, w.parse().ok()?, h.parse().ok()?))
}

fn evidence_of(hits: &[(String, mower_core::percept::Hit)]) -> String {
    hits.iter()
        .map(|(n, h)| format!("{n}@{:.2}(m{:.2})", h.score, h.margin))
        .collect::<Vec<_>>()
        .join(",")
}

fn why_missed(misses: &[(String, mower_core::percept::Miss)]) -> String {
    misses
        .iter()
        .map(|(n, m)| format!("{n}={m:?}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// 阈值自标定：用已有的标注帧算出每个目标的**分数分离度**，并给出 threshold/margin 建议。
///
/// 分组依据是规则的极性（`all(t_a, not(t_b))` → t_a 应出现、t_b 不应出现），
/// 所以不需要逐目标人工标注：
///   * 期望屏包含 T 且规则里 T 是肯定项 → 该帧上 T「应当命中」
///   * 期望屏包含 T 但 T 是 `not(...)` 项     → 该帧上 T「不应当命中」
/// 建议阈值取两侧的**中点**（分离度的一半），margin 取"应命中帧上观察到的最小值"再留
/// 一档余量——两者都只在确实可分时给出，不可分就明确说不可分（不硬凑一个数）。
fn sweep_thresholds(set: &TargetSet, rules: &ScreenRules, frames_dir: &str, apply: bool) {
    use std::collections::HashMap;
    // 分数连同**见证帧**一起记：体检要能回答"该出现时最低的是哪一帧、不该出现时最高的
    // 又是哪一帧"。只知道数字不知道该看哪张图，等于没体检——真机上这条直接指向结构性
    // 原因（实测：1-7 节点的异屏最高分来自 stage_detail，因为详情页就是叠在地图上的面板）。
    // 第一遍收「每个目标 × 每一帧」的原始分数，正/负样本**按帧标注**划分（见下）。
    let mut scores: HashMap<String, Vec<(String, f64, String)>> = HashMap::new();
    let mut margins: HashMap<String, Vec<f64>> = HashMap::new();

    // 每个目标的「归属屏」= 规则里**正极性**用到它的那些屏；据此按帧标注分正负样本。
    // 为什么不按规则极性取负样本：一个目标没被任何规则用 not 提及时那样会得到空集，
    // 分离带显示成 inf——**等于没量**（第一版就是这样）。按标注划分才对：标了别的屏的
    // 帧本来就不该命中它，而且还没写规则的屏、以及标 unknown 的干扰帧都是天然负样本。
    let mut homes: HashMap<String, Vec<String>> = HashMap::new();
    let mut any_group: HashMap<String, ()> = HashMap::new();
    for screen in rules.screens() {
        if let Some(expr) = rules.expr_of(screen) {
            let (positive, _) = expr.split_targets();
            for n in positive {
                homes.entry(n.to_string()).or_default().push(screen.to_string());
            }
            for n in expr.any_members() {
                any_group.insert(n, ());
            }
        }
    }

    let mut frames: Vec<PathBuf> = std::fs::read_dir(frames_dir)
        .unwrap_or_else(|e| {
            eprintln!("帧目录读取失败 {frames_dir}: {e}");
            std::process::exit(1);
        })
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("luma"))
        .collect();
    frames.sort();

    let mut used = 0usize;
    for path in &frames {
        let Some((expected, w, h)) = parse_frame_name(path) else { continue };
        // 见证帧 = 文件名（含宽高与序号），体检报告里直接指过去看图
        let witness = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("?")
            .to_string();
        let luma = std::fs::read(path).unwrap();
        if luma.len() != (w * h) as usize {
            continue;
        }
        used += 1;
        let f = Frame { luma: &luma, w, h };
        for name in set.names() {
            let Some(t) = set.get(name) else { continue };
            // 原始分数：命中与"差一点命中"都要（Miss 里也带 best）
            let (score, margin) = match mower_core::percept::resolve(t, &f, &Query::default()) {
                mower_core::percept::Outcome::Hit(h) => (Some(h.score), Some(h.margin)),
                mower_core::percept::Outcome::Miss(mower_core::percept::Miss::WeakEvidence { best, .. }) => {
                    (Some(best), None)
                }
                mower_core::percept::Outcome::Miss(mower_core::percept::Miss::Ambiguous { best, .. }) => {
                    (Some(best), None)
                }
                _ => (None, None),
            };
            let Some(score) = score else { continue };
            scores
                .entry(name.to_string())
                .or_default()
                .push((expected.clone(), score, witness.clone()));
            if let Some(m) = margin {
                margins.entry(name.to_string()).or_default().push(m);
            }
        }
    }

    if used == 0 {
        eprintln!("没有可用帧（需要 <期望屏名>__<宽>x<高>__<n>.luma，且屏名在规则里）");
        std::process::exit(1);
    }
    println!("\n== 素材体检（{used} 帧）==");
    println!("目标                     应出现最低分   不应出现最高分    分离带   判决          建议 t/m");
    let mut any_bad = false;
    for name in set.names() {
        let Some(t) = set.get(name) else { continue };
        if any_group.contains_key(name) {
            // any 组内的目标只在部分同屏帧上出现（其余帧由组内兄弟目标命中），
            // 按「同屏每帧都该命中」评估必然误报——按组看 eval 的每屏判定。
            println!("{name:22} —— any() 组成员：按组评估（见 eval 每屏判定），单目标判决不适用");
            continue;
        }
        let mine = homes.get(name).cloned().unwrap_or_default();
        if mine.is_empty() {
            println!("{name:22} —— 规则里没正极性用到它，无法定归属屏；跳过");
            continue;
        }
        // 正样本 = 帧标注属于该目标的归属屏；负样本 = 其余全部（含未适配的屏与 unknown 干扰帧）
        let mut hit: Vec<(f64, String)> = Vec::new();
        let mut miss: Vec<(f64, String)> = Vec::new();
        for (label, score, witness) in scores.get(name).cloned().unwrap_or_default() {
            // 过滤哨兵值：弱证据路径在"整个搜索域都没算出有效相关"时回填 -1.0/-2.0，
            // 那是"没看到东西"，不是"看到了别的东西"。若把它当真实分数参与中点计算，
            // 会给出 -0.03 这种荒谬阈值（第一版就是这样）。
            if score <= -0.5 {
                continue;
            }
            if mine.iter().any(|m| *m == label) {
                hit.push((score, witness));
            } else {
                miss.push((score, witness));
            }
        }
        let mut lo = f64::MAX;
        let mut lo_f = String::new();
        for (s, f) in &hit {
            if *s < lo {
                lo = *s;
                lo_f = f.clone();
            }
        }
        let mut hi = f64::MIN;
        let mut hi_f = String::new();
        for (s, f) in &miss {
            if *s > hi {
                hi = *s;
                hi_f = f.clone();
            }
        }
        let minmargin = margins
            .get(name)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .fold(f64::MAX, f64::min);
        let lo_s = if hit.is_empty() { "   -   ".to_string() } else { format!("{lo:.3}") };
        let hi_s = if miss.is_empty() { "   -   ".to_string() } else { format!("{hi:.3}") };

        // 分离带 = 该出现的最低分 − 不该出现的最高分。分档直接给动作，别只给数字：
        // 实测标定（真机素材）：≥0.30 可单独当判据；0.15~0.30 必须靠规则组合；
        // <0.15 单目标当页面身份是废的（1-7 节点只有 0.033）。
        let band = if hit.is_empty() {
            None
        } else if miss.is_empty() {
            Some(f64::INFINITY)
        } else {
            Some(lo - hi)
        };
        let (verdict, ok) = match band {
            None => ("无正样本", false),
            Some(b) if b == f64::INFINITY => ("可用(无异屏样本)", true),
            Some(b) if b >= 0.30 => ("可用", true),
            Some(b) if b >= 0.15 => ("需规则配合", true),
            Some(_) => ("单目标不可用", false),
        };
        let mut hints: Vec<String> = Vec::new();
        if !hit.is_empty() && lo < t.threshold {
            hints.push(format!(
                "同屏最低分 {lo:.3} < 阈值 {:.2}（见证 {lo_f}）→ 素材里混进了会变的内容，裁掉或加 mask",
                t.threshold
            ));
        }
        if !miss.is_empty() && hi >= t.threshold {
            hints.push(format!(
                "异屏最高分 {hi:.3} ≥ 阈值 {:.2}（见证 {hi_f}）→ 必须用 not/多目标组合排除，别当单目标判据",
                t.threshold
            ));
        }
        let separable = hit.is_empty() == false && (miss.is_empty() || lo > hi + 0.05);
        if !separable {
            any_bad = true;
        }
        let (sug_t, sug_m) = if separable {
            let t_sug = if miss.is_empty() { (lo - 0.05).max(0.0) } else { (lo + hi) / 2.0 };
            let m_sug = if minmargin == f64::MAX { 0.0 } else { (minmargin * 0.5).max(0.02) };
            (format!("{t_sug:.2}"), format!("{m_sug:.2}"))
        } else {
            ("不可分".into(), "-".into())
        };
        let band_s = match band {
            Some(b) if b == f64::INFINITY => "  inf".to_string(),
            Some(b) => format!("{b:.3}"),
            None => "   - ".to_string(),
        };
        println!(
            "{name:22} {lo_s:>12} {hi_s:>16} {band_s:>8}   {verdict:<13} {sug_t}/{sug_m}   （当前 {:.2}/{:.2}）{ok}",
            t.threshold,
            t.margin,
            ok = if ok { "" } else { " ✗" }
        );
        for h in hints {
            println!("    ↳ {h}");
        }
    }
    if any_bad {
        println!("\n注：『单目标不可用』= 该素材不能单独当页面身份，**不等于素材没用**——");
        println!("    按行尾 ↳ 提示用 not / 多目标组合排除即可（实测 1-7 节点就是这样：它在");
        println!("    关卡详情页上也可见，因为详情页是叠在地图上的面板）。");
        println!("    真正的素材问题看另一类提示：同屏最低分低于阈值 → 裁掉会变的内容或加 mask。");
        println!("    两类都别靠调阈值硬凑——那正是宁停不乱点要避免的。");
    }
    if apply {
        println!("\n--apply 未实现写回：素材是本地文件、格式带二进制载荷，改写要动头部长度。");
        println!("建议把上面的数字手工填进对应 .tgt 的 threshold/margin 行，再跑一次 eval 确认。");
    }
}
