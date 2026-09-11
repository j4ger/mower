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
    if args.len() != 4 {
        eprintln!("用法: percept_eval <targets_dir> <rules_file> <frames_dir>");
        std::process::exit(2);
    }
    let (targets_dir, rules_path, frames_dir) = (&args[1], &args[2], &args[3]);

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
