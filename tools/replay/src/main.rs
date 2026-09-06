//! 回放工作台（plan §6.4/§10）：真机帧序列 → 离线喂给 mower-core 感知栈。
//!
//! build-db：从巡航截图 + tour_log.csv（带状态标签）构建 T1 屏幕指纹库；
//! run：对目录内全部帧跑屏幕识别，有标签则出逐状态识别率/混淆报告，并测耗时。
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use mower_core::perception::{signature3, ScreenEntry, ScreenMatcher};
use image::io::Reader as ImageReader;

#[derive(Parser)]
#[command(name = "replay", about = "Mower 回放工作台：帧序列离线回放给感知栈")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// 从带标签截图构建 T1 屏幕指纹库
    Build {
        /// 巡航截图目录
        #[arg(long, default_value = "training/data/raw")]
        dir: PathBuf,
        /// tour_log.csv（ts,state,tap,file）
        #[arg(long, default_value = "training/data/raw/tour_log.csv")]
        log: PathBuf,
        /// 指纹库输出路径
        #[arg(long, default_value = "training/packs/screen_db.txt")]
        out: PathBuf,
    },
    /// 对目录内全部 PNG 跑屏幕识别并报告
    Run {
        #[arg(long, default_value = "training/data/raw")]
        dir: PathBuf,
        #[arg(long, default_value = "training/packs/screen_db.txt")]
        db: PathBuf,
        /// 有标签 CSV 时输出识别率报告
        #[arg(long, default_value = "training/data/raw/tour_log.csv")]
        log: Option<PathBuf>,
        /// 判 UNKNOWN 的距离阈值（三段合计，0–192）
        #[arg(long, default_value = "48")]
        max_dist: u32,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Build { dir, log, out } => build_db(&dir, &log, &out),
        Cmd::Run { dir, db, log, max_dist } => run(&dir, &db, log.as_deref(), max_dist),
    }
}

/// 状态标签归一化：back_home5→back_home，base_overview_v3→base_overview。
fn normalize(state: &str) -> String {
    let s = state.trim_end_matches(|c: char| c.is_ascii_digit());
    s.trim_end_matches("_v").to_string()
}

fn load_luma(path: &PathBuf) -> Option<(Vec<u8>, usize, usize)> {
    let img = ImageReader::open(path).ok()?.decode().ok()?;
    let luma = img.to_luma8();
    let (w, h) = (luma.width() as usize, luma.height() as usize);
    Some((luma.into_raw(), w, h))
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

fn build_db(dir: &PathBuf, log: &PathBuf, out: &PathBuf) {
    let csv = std::fs::read_to_string(log).expect("read tour_log.csv");
    let mut entries = Vec::new();
    for line in csv.lines().skip(1) {
        let Some((state, file)) = parse_log_line(line) else { continue };
        let path = dir.join(&file);
        let Some((luma, w, h)) = load_luma(&path) else {
            eprintln!("skip unreadable {file}");
            continue;
        };
        let signature = signature3(&luma, w, h);
        entries.push(ScreenEntry { signature, screen: state });
    }
    std::fs::create_dir_all(out.parent().unwrap()).ok();
    let mut text = String::new();
    for e in &entries {
        text.push_str(&format!(
            "{}{}{} {}\n",
            format!("{:016x}", e.signature[0]),
            format!("{:016x}", e.signature[1]),
            format!("{:016x}", e.signature[2]),
            e.screen
        ));
    }
    std::fs::write(out, text).expect("write db");
    println!("db built: {} entries → {}", entries.len(), out.display());
}

fn parse_db(path: &PathBuf) -> Vec<ScreenEntry> {
    std::fs::read_to_string(path)
        .expect("read db")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let (hex, screen) = l.split_once(' ').expect("db line format");
            let sig = [
                u64::from_str_radix(&hex[0..16], 16).unwrap(),
                u64::from_str_radix(&hex[16..32], 16).unwrap(),
                u64::from_str_radix(&hex[32..48], 16).unwrap(),
            ];
            ScreenEntry { signature: sig, screen: screen.to_string() }
        })
        .collect()
}

fn run(dir: &PathBuf, db_path: &PathBuf, log: Option<&Path>, max_dist: u32) {
    let entries = parse_db(db_path);
    println!("db entries: {}", entries.len());

    // ground truth：file → normalized state
    let gt: HashMap<String, String> = log
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|csv| {
            // parse_log_line 产出 (state, file)，gt 表按 file → state 建索引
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
    let mut per_state: HashMap<String, (u32, u32)> = HashMap::new(); // state → (loo 命中, loo 总数)

    for path in &files {
        let Some((luma, w, h)) = load_luma(path) else { continue };
        let fname = path.file_name().unwrap().to_string_lossy().to_string();
        let sig = signature3(&luma, w, h);
        let truth = gt.get(&fname);

        // 全库识别 + 耗时（模拟生产链路的判定开销）
        let matcher = ScreenMatcher::new(entries.clone(), max_dist);
        let t0 = Instant::now();
        let m = matcher.identify(&sig);
        timings.push(t0.elapsed().as_micros() as u32);
        total += 1;
        if m.is_none() {
            unknown += 1;
        }

        // 留一验证：剔除签名与当前帧完全相同的条目（即它自己），量真实泛化能力
        if let Some(truth) = truth {
            let loo_db: Vec<ScreenEntry> = entries
                .iter()
                .filter(|e| e.signature != sig)
                .cloned()
                .collect();
            let loo_matcher = ScreenMatcher::new(loo_db, max_dist);
            let lm = loo_matcher.identify(&sig);
            let e = per_state.entry(truth.clone()).or_insert((0, 0));
            e.1 += 1;
            loo_total += 1;
            match lm {
                Some(r) if &r.screen == truth => {
                    loo_correct += 1;
                    e.0 += 1;
                }
                Some(r) => {
                    *confusion.entry((truth.clone(), r.screen.clone())).or_insert(0) += 1;
                }
                None => loo_unknown += 1,
            }
        }
    }

    timings.sort_unstable();
    let avg = timings.iter().sum::<u32>() / timings.len().max(1) as u32;
    let p95 = timings[timings.len() * 95 / 100];
    println!("\n=== 回放识别报告 ===");
    println!("全库识别：帧 {total}，UNKNOWN {unknown}（{:.1}%）",
        unknown as f32 / total.max(1) as f32 * 100.0);
    println!("留一验证（真实泛化）：{loo_correct}/{loo_total}（{:.1}%），UNKNOWN {loo_unknown}",
        loo_correct as f32 / loo_total.max(1) as f32 * 100.0);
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
