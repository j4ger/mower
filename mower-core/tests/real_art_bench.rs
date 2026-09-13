//! 真实美术离线台（第二轮）：把合成图案换成**真机采集的真实帧**
//! （`training/perception/frames` → `luma/`，素材 `targets/*.tgt` 由 `percept.py cut` 产出），
//! 去掉合成器「图案单元量化」的构造性偏差，量两件决定设计的事：
//!
//! 表A 尺度敏感度：同一元素被渲染成别的尺寸时分数掉多快 → **尺度候选档该多密**
//!     （读法：残留失配 = 实际渲染尺度 ÷ 最近一档。所以档距 r 的最坏残留是 √r。）
//! 表B 真实分数分布：每个目标在**全部真实帧**上的分数 → 阈值、分离带，
//!     顺带量出结算页淡入过程中分数掉多少。
//!
//! 数据是本地采集素材（不入库），缺失时整测跳过——与 `percept.rs` 里素材校验同策略。
//!
//! 跑法：cd mower-core && cargo test --release --test real_art_bench -- --ignored --nocapture

use mower_core::percept::{resolve, Anchor, Frame, Miss, Outcome, Query, Target, TargetSet};
use std::path::{Path, PathBuf};

fn data_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../training/perception")
}

struct Luma {
    name: String,
    label: String,
    w: u32,
    h: u32,
    data: Vec<u8>,
}

fn load_frames() -> Vec<Luma> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(data_root().join("luma")) else {
        return out;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().and_then(|s| s.to_str()) != Some("luma") {
            continue;
        }
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let mut it = stem.split("__");
        let label = it.next().unwrap_or("?").to_string();
        let Some(dims) = it.next() else { continue };
        let Some((ws, hs)) = dims.split_once('x') else {
            continue;
        };
        let (Ok(w), Ok(h)) = (ws.parse::<u32>(), hs.parse::<u32>()) else {
            continue;
        };
        let Ok(data) = std::fs::read(&p) else { continue };
        if data.len() != (w * h) as usize {
            continue;
        }
        out.push(Luma { name: stem.to_string(), label, w, h, data });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn load_targets() -> TargetSet {
    let mut blobs = Vec::new();
    if let Ok(rd) = std::fs::read_dir(data_root().join("targets")) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) != Some("tgt") {
                continue;
            }
            if let Ok(b) = std::fs::read(&p) {
                blobs.push((p.to_string_lossy().to_string(), b));
            }
        }
    }
    blobs.sort_by(|a, b| a.0.cmp(&b.0));
    TargetSet::from_blobs(blobs).expect("真实素材应能解析")
}

fn anchor_px(a: Anchor, w: f64, h: f64) -> (f64, f64) {
    match a {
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

/// 素材声明的中心（与 `resolve` 里 anchor+短边千分比偏移 的解算完全一致）。
fn declared_center(t: &Target, fw: u32, fh: u32) -> (f64, f64) {
    let s = fw.min(fh) as f64;
    let (ax, ay) = anchor_px(t.anchor, fw as f64, fh as f64);
    (ax + t.dx as f64 / 1000.0 * s, ay + t.dy as f64 / 1000.0 * s)
}

/// 双线性重采样 = 「游戏把同一元素渲染成另一个尺寸」。
///
/// 故意**不用** box：匹配器降采样模板用的是 box，两者一致会让测量偏乐观
/// （真实场景里游戏的渲染滤波器不可能是我们这一个）。
fn resample_bilinear(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let mut out = vec![0u8; (dw * dh) as usize];
    let g = |x: u32, y: u32| src[(y * sw + x) as usize] as f64;
    for y in 0..dh {
        let sy = (y as f64 + 0.5) * sh as f64 / dh as f64 - 0.5;
        let y0 = sy.floor().max(0.0) as u32;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = (sy - sy.floor()).clamp(0.0, 1.0);
        for x in 0..dw {
            let sx = (x as f64 + 0.5) * sw as f64 / dw as f64 - 0.5;
            let x0 = sx.floor().max(0.0) as u32;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = (sx - sx.floor()).clamp(0.0, 1.0);
            let v = g(x0, y0) * (1.0 - fx) * (1.0 - fy)
                + g(x1, y0) * fx * (1.0 - fy)
                + g(x0, y1) * (1.0 - fx) * fy
                + g(x1, y1) * fx * fy;
            out[(y * dw + x) as usize] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn blit(frame: &mut [u8], fw: u32, fh: u32, patch: &[u8], pw: u32, ph: u32, cx: f64, cy: f64) {
    let ox = (cx - pw as f64 / 2.0).round();
    let oy = (cy - ph as f64 / 2.0).round();
    for y in 0..ph {
        for x in 0..pw {
            let (fx, fy) = (ox + x as f64, oy + y as f64);
            if fx < 0.0 || fy < 0.0 || fx >= fw as f64 || fy >= fh as f64 {
                continue;
            }
            frame[(fy as u32 * fw + fx as u32) as usize] = patch[(y * pw + x) as usize];
        }
    }
}

/// 把一个素材按 g 缩放到真实背景上，返回命中分数（未命中给 WeakEvidence 的 best）。
fn score_at(t: &Target, bg: &Luma, g: f64) -> Option<f64> {
    let dw = ((t.patch_w as f64 * g).round() as u32).max(2);
    let dh = ((t.patch_h as f64 * g).round() as u32).max(2);
    let scaled = resample_bilinear(&t.luma, t.patch_w, t.patch_h, dw, dh);
    let (cx, cy) = declared_center(t, bg.w, bg.h);
    let mut canvas = bg.data.clone();
    blit(&mut canvas, bg.w, bg.h, &scaled, dw, dh, cx, cy);
    let f = Frame { luma: &canvas, w: bg.w, h: bg.h };
    match resolve(t, &f, &Query::default()) {
        Outcome::Hit(h) => Some(h.score),
        Outcome::Miss(Miss::WeakEvidence { best, .. }) => Some(best),
        Outcome::Miss(_) => None,
    }
}

const TARGETS: [&str; 3] = ["t_stage_1_7_node", "t_start_action", "t_mission_results"];

/// 表A：真实美术的尺度敏感度曲线 + 由它推出的**最大可用档距**。
#[test]
#[ignore = "离线真实美术台，见文件头注释"]
fn real_art_scale_sensitivity() {
    let frames = load_frames();
    let ts = load_targets();
    if frames.is_empty() || ts.is_empty() {
        eprintln!("跳过：缺真实帧或素材（training/perception/{{luma,targets}}）");
        return;
    }
    // 背景用「战斗加载页」：真实帧，内容极简，让"尺度"成为唯一变量
    let bg = frames
        .iter()
        .find(|f| f.label == "battle")
        .unwrap_or(&frames[0]);
    let gs: Vec<f64> = (10..=30).map(|i| i as f64 * 0.05).collect(); // 0.50..1.50
    println!("\n表A 真实美术尺度敏感度（背景 {}，{}×{}）", bg.label, bg.w, bg.h);
    println!(
        "  {:<20}{}",
        "目标（分数×100）",
        gs.iter().map(|g| format!("{:.2}", g)).collect::<Vec<_>>().join(" ")
    );
    println!("  {:<20}{}", "", "── 渲染尺度（素材自身 = 1.00）→");
    for name in TARGETS {
        let Some(t) = ts.get(name) else { continue };
        print!("  {name:<20}");
        for &g in &gs {
            match score_at(t, bg, g) {
                Some(s) => print!("{:>4.0}", s * 100.0),
                None => print!("{:>4}", "--"),
            }
        }
        println!();
        // 档距：档位按 r 的幂排布时，最坏残留失配 = √r
        let thr = t.threshold;
        let curve: Vec<(f64, f64)> = gs
            .iter()
            .map(|&g| (g, score_at(t, bg, g).unwrap_or(0.0)))
            .collect();
        let interp = |x: f64| -> f64 {
            for w in curve.windows(2) {
                let ((x0, y0), (x1, y1)) = (w[0], w[1]);
                if x >= x0 && x <= x1 {
                    let k = (x - x0) / (x1 - x0);
                    return y0 + (y1 - y0) * k;
                }
            }
            curve.last().map(|c| c.1).unwrap_or(0.0)
        };
        let mut best_r = 1.0f64;
        let mut r = 1.01f64;
        while r <= 1.60 {
            if interp(r.sqrt()) >= thr {
                best_r = r;
            } else {
                break;
            }
            r += 0.01;
        }
        println!(
            "  ↳ 阈值 {thr:.2}：最大可用档距 ×{best_r:.2}（最坏残留 √r=×{:.3} 处分数 {:.2}）；\
             2 档覆盖 ×{:.2}~×{:.2}",
            best_r.sqrt(),
            interp(best_r.sqrt()),
            1.0 / best_r,
            best_r
        );
    }
}

/// 真机画面上的规则分离验证。
///
/// **单目标分不开「地图」与「地图+关卡面板」**：实测 1-7 节点在关卡详情页上照样
/// 命中（0.967，因为详情页就是叠在地图上的面板，节点没被遮住），两组之间的分离带
/// 只有 **0.033**——单目标当页面身份用是废的。
/// 而 ADR-0004 的布尔规则 `ep01_map = all(node, not(start_action))` 干净分开。
/// 这条是"规则不是装饰、是承重结构"的实测证据，也是扁平 page_anchor 模型
/// （要求该页全部锚命中才认）在这里会失效的原因。
#[test]
fn real_art_rules_separate_map_from_stage_detail() {
    let frames = load_frames();
    let ts = load_targets();
    if frames.is_empty() || ts.is_empty() {
        eprintln!("跳过：缺真实帧或素材（本地采集数据，不入库）");
        return;
    }
    let (Some(node), Some(start)) = (ts.get("t_stage_1_7_node"), ts.get("t_start_action"))
    else {
        eprintln!("跳过：缺 t_stage_1_7_node / t_start_action");
        return;
    };
    let hit = |t: &Target, f: &Luma| -> bool {
        matches!(
            resolve(t, &Frame { luma: &f.data, w: f.w, h: f.h }, &Query::default()),
            Outcome::Hit(_)
        )
    };
    let mut checked = 0;
    for fr in &frames {
        // 规则：ep01_map = all(t_stage_1_7_node, not(t_start_action))
        let is_map = hit(node, fr) && !hit(start, fr);
        if fr.label == "ep01_map" {
            assert!(is_map, "{}（ep01_map）应被判为地图", fr.name);
            checked += 1;
        }
        if fr.label == "stage_detail" {
            assert!(
                hit(node, fr) && hit(start, fr) && !is_map,
                "{}（stage_detail）应双命中且**不是**地图（单目标在这里会误判）",
                fr.name
            );
            checked += 1;
        }
    }
    println!("规则分离验证通过（{checked} 帧有标注）");
}

/// 表B：每个目标在**全部真实帧**上的分数——同屏帧应高分（含淡入/状态变化的容忍度），
/// 异屏帧应低分。这张表直接给出阈值与分离带。
#[test]
#[ignore = "离线真实美术台，见文件头注释"]
fn real_art_score_distribution() {
    let frames = load_frames();
    let ts = load_targets();
    if frames.is_empty() || ts.is_empty() {
        eprintln!("跳过：缺真实帧或素材");
        return;
    }
    let expect = [
        ("t_stage_1_7_node", "ep01_map"),
        ("t_start_action", "stage_detail"),
        ("t_mission_results", "settlement"),
    ];
    println!("\n表B 真实分数分布（共 {} 帧；同屏帧标 *）", frames.len());
    for (name, same_label) in expect {
        let Some(t) = ts.get(name) else { continue };
        let mut same: Vec<(String, f64)> = Vec::new();
        let mut other: Vec<(String, f64)> = Vec::new();
        for fr in &frames {
            let f = Frame { luma: &fr.data, w: fr.w, h: fr.h };
            let s = match resolve(t, &f, &Query::default()) {
                Outcome::Hit(h) => h.score,
                Outcome::Miss(Miss::WeakEvidence { best, .. }) => best,
                Outcome::Miss(Miss::Ambiguous { best, .. }) => best,
                Outcome::Miss(_) => f64::NAN,
            };
            if fr.label == same_label {
                same.push((fr.label.clone(), s));
            } else {
                other.push((fr.name.clone(), s));
            }
        }
        let lo = same.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
        let hi = other
            .iter()
            .map(|x| x.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let worst = other
            .iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .map(|x| x.0.clone())
            .unwrap_or_default();
        println!(
            "\n  {name}（阈值 {:.2}，期望同屏 {}）\n    同屏 {} 帧：最低 {lo:.3}",
            t.threshold,
            same_label,
            same.len()
        );
        println!(
            "    异屏 {} 帧：最高 {hi:.3}（{worst}）\n    分离带 {:.3}",
            other.len(),
            lo - hi
        );
        // 逐帧明细：同屏全部列出；异屏只列超过 0.40 的（可能误报的）
        println!(
            "    同屏明细：{}",
            same.iter()
                .map(|(l, s)| if l.is_empty() { format!("{s:.3}") } else { format!("{l}:{s:.3}") })
                .collect::<Vec<_>>()
                .join(" ")
        );
        let noisy: Vec<String> = other
            .iter()
            .filter(|x| x.1 > 0.40)
            .map(|(n, s)| format!("{n}:{s:.3}"))
            .collect();
        if !noisy.is_empty() {
            println!("    异屏高于 0.40 的帧：{}", noisy.join(" "));
        }
    }
}
