//! 回放工作台（plan §6.4/§10）：真机帧序列 → 离线喂给 mower-core 感知栈。
//!
//! build-db：从巡航截图 + tour_log.csv（带状态标签）构建 T1 锚区指纹库；
//! run：对目录内全部帧做加权投票识别，有标签则出留一验证报告并测耗时。
//!
//! v1 锚区方案（plan §5.2）：默认锚区按布局知识避开动画区——
//! 底部导航带（页签图标静态且跨屏差异大）、左上标题带（返回/主页组合）、
//! 右中内容带。横幅轮播、助手立绘、右上时钟等动画区全部避开。
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use image::ImageReader;
use mower_core::perception::{
    anchor_signature, Anchor, AnchorEntry, AnchorMatcher,
};

const DEFAULT_ANCHORS: &str =
    "0.0075,0.0123,0.1431,0.0697;0.0113,0.4098,0.1092,0.0984;0.2334,0.8811,0.1054,0.0820;0.8961,0.0164,0.1039,0.0738";

#[derive(Parser)]
#[command(name = "replay", about = "Mower 回放工作台：帧序列离线回放给感知栈")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// 从带标签截图构建 T1 锚区指纹库
    Build {
        #[arg(long, default_value = "training/data/raw")]
        dir: PathBuf,
        #[arg(long, default_value = "training/data/raw/tour_log.csv")]
        log: PathBuf,
        #[arg(long, default_value = "training/packs/screen_db.txt")]
        out: PathBuf,
        /// 锚区列表 "x,y,w,h;..."（归一化）
        #[arg(long, default_value = DEFAULT_ANCHORS)]
        anchors: String,
    },
    /// 对目录内全部 PNG 跑锚区投票识别并报告
    Run {
        #[arg(long, default_value = "training/data/raw")]
        dir: PathBuf,
        #[arg(long, default_value = "training/packs/screen_db.txt")]
        db: PathBuf,
        #[arg(long, default_value = "training/data/raw/tour_log.csv")]
        log: Option<PathBuf>,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Build { dir, log, out, anchors } => build_db(&dir, &log, &out, &anchors),
        Cmd::Run { dir, db, log } => run(&dir, &db, log.as_deref()),
    }
}

/// 状态标签归一化：back_home5→back_home，base_overview_v3→base_overview。
fn normalize(state: &str) -> String {
    state
        .trim_end_matches(|c: char| c.is_ascii_digit())
        .trim_end_matches("_v")
        .to_string()
}

/// 解析 tour_log.csv 行：ts,state,tap(x,y),file（tap 字段含逗号，故从右取）。
/// 返回 (state, file)。
fn parse_log_line(line: &str) -> Option<(String, String)> {
    let fields: Vec<&str> = line.rsplitn(3, ',').collect();
    if fields.len() < 3 {
        return None;
    }
    let file = fields[0].trim().to_string();
    // fields[2] = "ts,state,243)"（tap 的右半混进来了），state 是左起第 2 段
    let state = fields[2].split(',').nth(1)?.trim();
    Some((normalize(state), file))
}

fn parse_anchors(s: &str) -> Vec<Anchor> {
    s.split(';')
        .filter(|p| !p.trim().is_empty())
        .map(|p| {
            let v: Vec<f32> = p.split(',').map(|x| x.trim().parse().expect("anchor coord")).collect();
            Anchor { x: v[0], y: v[1], w: v[2], h: v[3], weight: 1.0 }
        })
        .collect()
}

fn load_luma(path: &Path) -> Option<(Vec<u8>, usize, usize)> {
    let img = ImageReader::open(path).ok()?.decode().ok()?;
    let luma = img.to_luma8();
    let (w, h) = (luma.width() as usize, luma.height() as usize);
    Some((luma.into_raw(), w, h))
}

fn build_db(dir: &PathBuf, log: &PathBuf, out: &PathBuf, anchors: &str) {
    let anchor_set = parse_anchors(anchors);
    let csv = std::fs::read_to_string(log).expect("read tour_log.csv");
    let mut rows = Vec::new();
    for line in csv.lines().skip(1) {
        let Some((state, file)) = parse_log_line(line) else { continue };
        let path = dir.join(&file);
        let Some((luma, w, h)) = load_luma(&path) else {
            eprintln!("skip unreadable {file}");
            continue;
        };
        rows.push((anchor_signature(&luma, w, h, &anchor_set), state));
    }

    std::fs::create_dir_all(out.parent().unwrap()).ok();
    let mut text = format!("# anchors={anchors}\n");
    for (sig, screen) in &rows {
        let hex: String = sig.iter().map(|h| format!("{h:016x}")).collect();
        text.push_str(&format!("{hex} {screen}\n"));
    }
    std::fs::write(out, text).expect("write db");
    println!("db built: {} entries, {} anchors → {}", rows.len(), anchor_set.len(), out.display());
}

/// DB 文件 → (锚区, 按 screen 分组的多变体条目)。
/// 返回的 Vec<AnchorEntry> 每个状态一条，variants 含该状态全部帧签名。
fn parse_db(path: &Path) -> (Vec<Anchor>, Vec<AnchorEntry>) {
    let text = std::fs::read_to_string(path).expect("read db");
    let mut anchors = DEFAULT_ANCHORS.to_string();
    let mut by_screen: HashMap<String, Vec<Vec<u64>>> = HashMap::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("# anchors=") {
            anchors = rest.to_string();
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        let (hex, screen) = line.split_once(' ').expect("db line format");
        let n = hex.len() / 16;
        let sig: Vec<u64> = (0..n)
            .map(|i| u64::from_str_radix(&hex[i * 16..(i + 1) * 16], 16).unwrap())
            .collect();
        by_screen.entry(screen.to_string()).or_default().push(sig);
    }
    let entries = by_screen
        .into_iter()
        .map(|(screen, variants)| AnchorEntry { screen, variants })
        .collect();
    (parse_anchors(&anchors), entries)
}

fn run(dir: &PathBuf, db_path: &Path, log: Option<&Path>) {
    let (anchors, entries) = parse_db(db_path);
    println!(
        "db: {} states, {} anchors, {} variants total",
        entries.len(),
        anchors.len(),
        entries.iter().map(|e| e.variants.len()).sum::<usize>()
    );

    let gt: HashMap<String, String> = log
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|csv| {
            csv.lines()
                .skip(1)
                .filter_map(parse_log_line)
                .map(|(state, file)| (file, state))
                .collect()
        })
        .unwrap_or_default();

    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("read dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|e| e == "png").unwrap_or(false))
        .collect();
    files.sort();

    let (mut total, mut unknown) = (0u32, 0u32);
    let (mut loo_total, mut loo_correct, mut loo_unknown) = (0u32, 0u32, 0u32);
    let mut confusion: HashMap<(String, String), u32> = HashMap::new();
    let mut timings: Vec<u32> = Vec::new();
    let mut per_state: HashMap<String, (u32, u32)> = HashMap::new();

    for path in &files {
        let Some((luma, w, h)) = load_luma(path) else { continue };
        let fname = path.file_name().unwrap().to_string_lossy().to_string();
        let sig = anchor_signature(&luma, w, h, &anchors);
        let truth = gt.get(&fname).cloned();

        // 全库识别 + 耗时（模拟生产判定开销）
        let matcher = AnchorMatcher {
            anchors: anchors.clone(),
            entries: entries.clone(),
            hit_threshold: 0.85,
        };
        let t0 = Instant::now();
        let m = matcher.identify(&sig);
        timings.push(t0.elapsed().as_micros() as u32);
        total += 1;
        if m.is_none() {
            unknown += 1;
        }

        // 留一验证：从本状态的变体中剔除与当前帧签名完全相同的一条
        if let Some(truth) = truth {
            let loo_entries: Vec<AnchorEntry> = entries
                .iter()
                .map(|e| AnchorEntry {
                    screen: e.screen.clone(),
                    variants: e
                        .variants
                        .iter()
                        .filter(|v| (e.screen != truth || v.as_slice() != sig.as_slice()))
                        .cloned()
                        .collect(),
                })
                .filter(|e| !e.variants.is_empty())
                .collect();
            let loo_matcher =
                AnchorMatcher { anchors: anchors.clone(), entries: loo_entries, hit_threshold: 0.85 };
            let e = per_state.entry(truth.clone()).or_insert((0, 0));
            loo_total += 1;
            e.1 += 1;
            match loo_matcher.identify(&sig) {
                Some((s, _)) if s == truth => {
                    loo_correct += 1;
                    e.0 += 1;
                }
                Some((s, _)) => {
                    *confusion.entry((truth.clone(), s.to_string())).or_insert(0) += 1;
                }
                None => loo_unknown += 1,
            }
        }
    }

    timings.sort_unstable();
    let avg = timings.iter().sum::<u32>() / timings.len().max(1) as u32;
    let p95 = timings[timings.len() * 95 / 100];
    println!("\n=== 锚区投票识别报告 ===");
    println!(
        "全库识别：帧 {total}，UNKNOWN {unknown}（{:.1}%）",
        unknown as f32 / total.max(1) as f32 * 100.0
    );
    println!(
        "留一验证（真实泛化）：{loo_correct}/{loo_total}（{:.1}%），UNKNOWN {loo_unknown}",
        loo_correct as f32 / loo_total.max(1) as f32 * 100.0
    );
    println!("identify 耗时：avg {avg}µs / p95 {p95}µs（M2 目标 <2ms）");
    if !per_state.is_empty() {
        println!("\n逐状态留一命中：");
        let mut states: Vec<_> = per_state.iter().collect();
        states.sort();
        for (s, (hit, all)) in states {
            println!("  {s:32} {hit}/{all}");
        }
        if !confusion.is_empty() {
            println!("\n混淆（truth → 误判 × 次数）：");
            let mut c: Vec<_> = confusion.iter().collect();
            c.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
            for ((t, p), n) in c.iter().take(10) {
                println!("  {t:28} → {p:28} ×{n}");
            }
        }
    }
}
