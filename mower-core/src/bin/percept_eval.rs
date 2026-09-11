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
    let mut should_hit: HashMap<String, Vec<f64>> = HashMap::new();
    let mut should_miss: HashMap<String, Vec<f64>> = HashMap::new();
    let mut margins: HashMap<String, Vec<f64>> = HashMap::new();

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
        let Some(expr) = rules.expr_of(&expected) else { continue };
        let (positive, negative) = expr.split_targets();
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
            if positive.iter().any(|n| n == name) {
                should_hit.entry(name.to_string()).or_default().push(score);
                if let Some(m) = margin {
                    margins.entry(name.to_string()).or_default().push(m);
                }
            } else if negative.iter().any(|n| n == name) {
                should_miss.entry(name.to_string()).or_default().push(score);
            }
        }
    }

    if used == 0 {
        eprintln!("没有可用帧（需要 <期望屏名>__<宽>x<高>__<n>.luma，且屏名在规则里）");
        std::process::exit(1);
    }
    println!("\n== 阈值自标定（{used} 帧）==");
    println!("目标                     应出现最低分   不应出现最高分   建议 threshold  建议 margin");
    let mut any_inseparable = false;
    for name in set.names() {
        let Some(t) = set.get(name) else { continue };
        let hit = should_hit.get(name).cloned().unwrap_or_default();
        // 过滤哨兵值：弱证据路径在"整个搜索域都没算出有效相关"时回填 -1.0/-2.0，
        // 那是"没看到东西"，不是"看到了别的东西"。若把它当真实分数参与中点计算，
        // 会给出 -0.03 这种荒谬阈值（第一版就是这样）。
        let miss: Vec<f64> = should_miss
            .get(name)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|s| *s > -0.5)
            .collect();
        let (lo, hi) = (
            hit.iter().cloned().fold(f64::MAX, f64::min),
            miss.iter().cloned().fold(f64::MIN, f64::max),
        );
        let minmargin = margins.get(name).cloned().unwrap_or_default().into_iter().fold(f64::MAX, f64::min);
        let lo_s = if hit.is_empty() { "   -   ".to_string() } else { format!("{lo:.3}") };
        let hi_s = if miss.is_empty() { "   -   ".to_string() } else { format!("{hi:.3}") };

        // 可分性：应出现的最低分要明显高于不应出现的最高分
        let separable = !hit.is_empty() && (miss.is_empty() || lo > hi + 0.05);
        let (sug_t, sug_m) = if separable {
            let t_sug = if miss.is_empty() { (lo - 0.05).max(0.0) } else { (lo + hi) / 2.0 };
            let m_sug = if minmargin == f64::MAX { 0.0 } else { (minmargin * 0.5).max(0.02) };
            (format!("{t_sug:.2}"), format!("{m_sug:.2}"))
        } else {
            any_inseparable = true;
            ("不可分".into(), "-".into())
        };
        println!(
            "{name:22} {lo_s:>12} {hi_s:>16} {sug_t:>15} {sug_m:>12}   （当前 {:.2}/{:.2}）",
            t.threshold, t.margin
        );
    }
    if any_inseparable {
        println!("\n注：标『不可分』的目标说明素材选得不好（该出现的帧上分不高，或不该出现的帧上分很高）：");
        println!("    先换素材区域/加 mask，别靠调阈值硬凑——那正是宁停不乱点要避免的。");
    }
    if apply {
        println!("\n--apply 未实现写回：素材是本地文件、格式带二进制载荷，改写要动头部长度。");
        println!("建议把上面的数字手工填进对应 .tgt 的 threshold/margin 行，再跑一次 eval 确认。");
    }
}
