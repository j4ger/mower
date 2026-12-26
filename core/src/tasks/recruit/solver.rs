//! 招募策略模块（plan §8 / ADR-0006）。
//!
//! 核心算法：选中标签的干员池 = 「标签集 ⊇ 选中标签集」的所有国服真实公招入池干员；
//! 保底星级 = 池中最小稀有度。
//!
//! 明日方舟公开招募核心规则（对照 PRTS 与官方 `gacha_table.json` `recruitDetail`）：
//! 1. **普通招募绝不出 6★**：未选「高级资深干员」时，必须排除所有 `tier == 6` 干员；
//!    选「高级资深干员」且时长 9:00 时，池严格锁定 `tier == 6`。
//! 2. **「资深干员」锁定 5★**：选「资深干员」（不含高资）且时长 9:00 时，
//!    池严格锁定 `tier == 5`（非 ≥4★）。
//! 3. **时长-星级窗口**：
//!    - `9:00`（`H9_00`，≥7:40）：排除 1★ 与 2★（普通池保底 ≥3★；高资/资深锁定 6★/5★）；
//!    - `3:50`（`H3_50`，≤3:50）：可出 1★~4★、不出 5★/6★，用于保 1★「支援机械」不被划掉。
//! 4. **排序键（plan §8）**：保底星级（降）→ 期望值（降）→ 池大小（升）→ 标签数（升）。
//! 5. **非阻塞高价值保留（ADR-0006）**：出现高资/资深或任意保底 ≥5★ 组合时，
//!    返回 `RecruitDecision::PreserveAttention` 原样保留槽位，不中断整条日常流水线。

use crate::tasks::recruit::data::{RECRUIT_OPS, RECRUIT_TAGS};

/// 8 个基础职业标签（游戏内界面按钮会附加 `"干员"` 后缀，如 `"近卫干员"`）。
const PROFESSION_TAGS: &[&str] = &[
    "先锋", "近卫", "狙击", "术师", "特种", "医疗", "辅助", "重装",
];

/// 公开招募时长档位。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecruitDuration {
    /// 9小时00分：保底 ≥3★（排除 1★/2★），高资/资深与 4★/5★ 保底的必备时长。
    H9_00,
    /// 3小时50分：可出 1★~4★，防止 9:00 划掉 1★「支援机械」标签。
    H3_50,
}

/// 供 `tasks/recruit.rs` 直接消费的单槽位高层招募决策（plan §8 / ADR-0006）。
#[derive(Debug, Clone, PartialEq)]
pub enum RecruitDecision {
    /// 发现高价值标签（高级资深干员 / 资深干员 / 保底 >= 5★），不刷新不消耗，
    /// 原样保留该槽位并记入 AttentionItem，待全部日常跑完后统一通知用户（ADR-0006）。
    PreserveAttention {
        title: String,
        detail: String,
        highlight_tags: Vec<String>,
        min_rarity: u8,
    },
    /// 选中推荐标签与时长（含保底 4★ 9:00、保底 1★ 支援机械 3:50）
    SelectCombo {
        tags: Vec<String>,
        duration: RecruitDuration,
        guarantee: u8,
        pool_size: usize,
    },
    /// 仅保底 3★ 且当前有免费刷新机会 → 建议刷新标签
    Refresh,
    /// 无刷新机会且仅保底 3★ → 不选标签直接 9:00 常规招募（或选最高期望 3★）
    PlainRecruit { duration: RecruitDuration },
}

/// 将游戏界面 OCR 读出的原始标签名归一化为内部标准标签名。
///
/// - 去首尾空白；
/// - 优先精确保留 `"资深干员"` / `"高级资深干员"`（绝不剥离其 `"干员"` 后缀）；
/// - 自动剥离 8 个职业标签的 `"干员"` 后缀（如 `"近卫干员"` → `"近卫"`）；
/// - 其余标签精确匹配 `RECRUIT_TAGS`；未知标签返回 `None`。
pub fn normalize_tag(raw: &str) -> Option<&'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed == "高级资深干员" {
        return Some("高级资深干员");
    }
    if trimmed == "资深干员" {
        return Some("资深干员");
    }
    if let Some(&tag) = RECRUIT_TAGS.iter().find(|&&t| t == trimmed) {
        return Some(tag);
    }
    if let Some(stem) = trimmed.strip_suffix("干员") {
        // 仅允许职业标签剥离 "干员" 后缀，避免误接非法词（如 "输出干员"）
        if PROFESSION_TAGS.contains(&stem) {
            return RECRUIT_TAGS.iter().copied().find(|&t| t == stem);
        }
    }
    None
}

/// 标签名 → 位。支持界面原始职业名（如 `"近卫干员"`）；选择器或非法标签返回 None。
pub fn tag_bit(tag: &str) -> Option<u32> {
    let norm = normalize_tag(tag)?;
    RECRUIT_TAGS.iter().position(|t| *t == norm).map(|i| 1 << i)
}

/// 选择器标签：不是干员身上的标签，而是对池的稀有度约束。
fn is_selector(tag: &str) -> bool {
    tag == "高级资深干员" || tag == "资深干员"
}

#[derive(Debug, Clone, PartialEq)]
pub struct Eval {
    /// 选中标签（归一化且去重，保持输入顺序）
    pub selected: Vec<String>,
    /// 池内干员名
    pub pool: Vec<&'static str>,
    /// 保底星级 = 池中最小稀有度
    pub guarantee: u8,
    /// 期望值代理：池内平均稀有度（v0 未建模时长-概率，TODO M4 接入）
    pub expectation: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RecruitError {
    /// 空标签集
    EmptySelection,
    /// 池为空：标签组合无对应干员（如同时选两个职业，或时长排除了该池全部干员）
    ImpossibleCombo,
    /// 未知标签
    UnknownTag(String),
    /// 高级资深/资深与其他稀有度选择器互斥冲突（同选高资+资深、高资/资深+新手/支援机械等）
    Conflict,
}

/// 评估一个标签组合在指定招募时长下的候选干员池与保底星级。
///
/// 会自动调用 [`normalize_tag`] 归一化输入标签（支持 `"近卫干员"` 等界面文本）。
pub fn evaluate_with_duration(
    selected: &[&str],
    duration: RecruitDuration,
) -> Result<Eval, RecruitError> {
    if selected.is_empty() {
        return Err(RecruitError::EmptySelection);
    }

    let mut normalized: Vec<&'static str> = Vec::with_capacity(selected.len());
    let mut mask = 0u32;
    let mut senior = false;
    let mut senior_high = false;

    for raw in selected {
        let tag = normalize_tag(raw).ok_or_else(|| RecruitError::UnknownTag(raw.to_string()))?;
        if !normalized.contains(&tag) {
            normalized.push(tag);
        }
        if is_selector(tag) {
            senior |= tag == "资深干员";
            senior_high |= tag == "高级资深干员";
            continue;
        }
        // normalize_tag 已保证非选择器标签必在 RECRUIT_TAGS 内
        mask |= tag_bit(tag).ok_or_else(|| RecruitError::UnknownTag(raw.to_string()))?;
    }

    let has_rookie = tag_bit("新手").is_some_and(|b| mask & b != 0);
    let has_robot = tag_bit("支援机械").is_some_and(|b| mask & b != 0);
    // 高资（6★）、资深（5★）与新手（2★）、支援机械（1★）在稀有度轴上互斥
    if (senior_high && senior) || ((senior_high || senior) && (has_rookie || has_robot)) {
        return Err(RecruitError::Conflict);
    }

    let mut pool: Vec<&'static str> = Vec::new();
    let mut min_tier = 7u8;
    let mut tier_sum = 0u32;
    for op in RECRUIT_OPS {
        if op.mask & mask != mask {
            continue;
        }
        // 明日方舟公招硬机制：未选「高级资深干员」时绝不会出 6★；选了则只出 6★
        if senior_high {
            if op.tier != 6 {
                continue;
            }
        } else if op.tier == 6 {
            continue;
        }
        // 明日方舟公招硬机制：「资深干员」（不含高资，9:00）严格锁定 5★
        if senior && op.tier != 5 {
            continue;
        }
        // 时长-星级窗口：9:00 排除 1★/2★（保底 ≥3★）；3:50 仅出 1★~4★
        match duration {
            RecruitDuration::H9_00 => {
                if op.tier < 3 {
                    continue;
                }
            }
            RecruitDuration::H3_50 => {
                if op.tier > 4 {
                    continue;
                }
            }
        }

        pool.push(op.name);
        min_tier = min_tier.min(op.tier);
        tier_sum += op.tier as u32;
    }

    if pool.is_empty() {
        return Err(RecruitError::ImpossibleCombo);
    }

    let expectation = tier_sum as f32 / pool.len() as f32;
    pool.sort_unstable();
    Ok(Eval {
        selected: normalized.into_iter().map(str::to_string).collect(),
        pool,
        guarantee: min_tier,
        expectation,
    })
}

/// 评估一个标签组合（自动选用匹配时长：含「支援机械」/「新手」走 3:50，其余走 9:00）。
///
/// 会自动调用 [`normalize_tag`] 归一化输入标签，兼容 `"近卫干员"` 等 OCR 原始文本。
pub fn evaluate(selected: &[&str]) -> Result<Eval, RecruitError> {
    if selected.is_empty() {
        return Err(RecruitError::EmptySelection);
    }
    let mut low_tier_duration = false;
    for raw in selected {
        let tag = normalize_tag(raw).ok_or_else(|| RecruitError::UnknownTag(raw.to_string()))?;
        if tag == "支援机械" || tag == "新手" {
            low_tier_duration = true;
        }
    }
    let duration = if low_tier_duration {
        RecruitDuration::H3_50
    } else {
        RecruitDuration::H9_00
    };
    evaluate_with_duration(selected, duration)
}

/// 可选标签全集（供枚举器）。含选择器。
pub fn selectable_tags() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = RECRUIT_TAGS.to_vec();
    v.push("资深干员");
    v.push("高级资深干员");
    v
}

/// 按 §8 排序键比较两个评估：保底（降）→ 期望（降）→ 池大小（升）→ 选中标签数（升）。
pub fn better(a: &Eval, b: &Eval) -> std::cmp::Ordering {
    b.guarantee
        .cmp(&a.guarantee)
        .then_with(|| b.expectation.total_cmp(&a.expectation))
        .then_with(|| a.pool.len().cmp(&b.pool.len()))
        .then_with(|| a.selected.len().cmp(&b.selected.len()))
}

/// 归一化并去重界面可选标签（跳过无法识别的噪声字符串，保持输入顺序）。
fn normalize_available(available: &[&str]) -> Vec<&'static str> {
    let mut normalized = Vec::with_capacity(available.len());
    for raw in available {
        if let Some(tag) = normalize_tag(raw) {
            if !normalized.contains(&tag) {
                normalized.push(tag);
            }
        }
    }
    normalized
}

/// 从**当前界面上可选的标签**里挑出最优组合（plan §8 的枚举步骤）。
///
/// 会先调用 [`normalize_tag`] 统一标签口径（如 `"近卫干员"` → `"近卫"`），再枚举
/// 1..=3 个标签的所有子集（游戏最多同时选 3 个），跳过非法组合（冲突/空池），
/// 按 [`better`] 取最优。返回 None = 一个可用组合都没有（宁停不乱点）。
pub fn best_combo(available: &[&str]) -> Option<Eval> {
    let normalized = normalize_available(available);
    let n = normalized.len();
    if n == 0 {
        return None;
    }
    let mut best: Option<Eval> = None;
    // 组合上界：C(n,1)+C(n,2)+C(n,3)；界面最多 5 个标签，直接枚举足够
    for size in 1..=3usize.min(n) {
        for combo in combinations(&normalized, size) {
            let Ok(e) = evaluate(&combo) else { continue };
            match &best {
                None => best = Some(e),
                Some(b) if better(&e, b) == std::cmp::Ordering::Less => best = Some(e),
                _ => {}
            }
        }
    }
    best
}

/// 在固定招募时长下枚举 1..=3 标签子集，按 [`better`] 取最优组合。
fn best_combo_for_duration(normalized: &[&str], duration: RecruitDuration) -> Option<Eval> {
    let n = normalized.len();
    if n == 0 {
        return None;
    }
    let mut best: Option<Eval> = None;
    for size in 1..=3usize.min(n) {
        for combo in combinations(normalized, size) {
            let Ok(e) = evaluate_with_duration(&combo, duration) else {
                continue;
            };
            match &best {
                None => best = Some(e),
                Some(b) if better(&e, b) == std::cmp::Ordering::Less => best = Some(e),
                _ => {}
            }
        }
    }
    best
}

/// 判断候选池是否全为 1★ 支援机械（避免在 3:50 下把「近卫」这类 1★/3★/4★ 混池误判为 1★ 保底）。
fn is_pure_one_star_robot_pool(pool: &[&str]) -> bool {
    let robot_bit = tag_bit("支援机械").unwrap_or(0);
    !pool.is_empty()
        && pool.iter().all(|&name| {
            RECRUIT_OPS
                .iter()
                .find(|op| op.name == name)
                .is_some_and(|op| op.tier == 1 && (op.mask & robot_bit != 0))
        })
}

/// 在 3:50 时长下枚举所有纯 1★ 支援机械组合（如「支援机械」或「元素」），取最窄池 / 最少标签。
fn best_pure_one_star_combo(normalized: &[&str]) -> Option<Eval> {
    let n = normalized.len();
    if n == 0 {
        return None;
    }
    let mut best: Option<Eval> = None;
    for size in 1..=3usize.min(n) {
        for combo in combinations(normalized, size) {
            let Ok(e) = evaluate_with_duration(&combo, RecruitDuration::H3_50) else {
                continue;
            };
            if e.guarantee != 1 || !is_pure_one_star_robot_pool(&e.pool) {
                continue;
            }
            match &best {
                None => best = Some(e),
                Some(b) if better(&e, b) == std::cmp::Ordering::Less => best = Some(e),
                _ => {}
            }
        }
    }
    best
}

/// 格式化候选池摘要，供 `AttentionItem.detail` 在收工通知/面板展示。
fn format_pool_summary(pool: &[&str]) -> String {
    const MAX_PREVIEW: usize = 5;
    if pool.len() <= MAX_PREVIEW {
        format!("候选 {} 人：{}", pool.len(), pool.join("、"))
    } else {
        format!(
            "候选 {} 人：{} 等",
            pool.len(),
            pool[..MAX_PREVIEW].join("、")
        )
    }
}

/// 对当前招募槽位的 5 个标签给出单步高层决策（严格对齐 plan §8 与 ADR-0006）。
///
/// 优先级顺序：
/// 1. 出现 `"高级资深干员"` 或 `"资深干员"` 或任意 9:00 组合保底 `>= 5★` → `PreserveAttention`；
/// 2. 否则若有 9:00 保底 `4★` 组合 → `SelectCombo { H9_00, guarantee: 4 }`；
/// 3. 否则若有 3:50 纯 1★（`支援机械` / 1★ 机器人锁定）组合 → `SelectCombo { H3_50, guarantee: 1 }`；
/// 4. 否则若 `can_refresh == true` → `Refresh`；
/// 5. 否则 → `PlainRecruit { duration: RecruitDuration::H9_00 }`。
pub fn decide_recruit(available_tags: &[&str], can_refresh: bool) -> RecruitDecision {
    let normalized = normalize_available(available_tags);
    let has_senior_high = normalized.contains(&"高级资深干员");
    let has_senior = normalized.contains(&"资深干员");
    let best_h9 = best_combo_for_duration(&normalized, RecruitDuration::H9_00);

    // 1. 高价值标签（高资 / 资深 / 任意保底 >= 5★）：非阻塞保留槽位并记入 AttentionItem
    if has_senior_high || has_senior || best_h9.as_ref().is_some_and(|e| e.guarantee >= 5) {
        let (title, min_rarity, mut highlight_tags, pool_info) = if has_senior_high {
            let eval = best_h9.unwrap_or_else(|| {
                evaluate_with_duration(&["高级资深干员"], RecruitDuration::H9_00)
                    .expect("高级资深干员在 9:00 下必有 6★ 池")
            });
            let info = format_pool_summary(&eval.pool);
            ("公招发现高级资深干员".to_string(), 6, eval.selected, info)
        } else if has_senior {
            let eval = best_h9.unwrap_or_else(|| {
                evaluate_with_duration(&["资深干员"], RecruitDuration::H9_00)
                    .expect("资深干员在 9:00 下必有 5★ 池")
            });
            let mut tags = eval.selected;
            if !tags.iter().any(|t| t == "资深干员") {
                tags.insert(0, "资深干员".to_string());
            }
            let info = format_pool_summary(&eval.pool);
            ("公招发现资深干员".to_string(), 5, tags, info)
        } else {
            let eval = best_h9.expect("已确认保底 >= 5★");
            let info = format_pool_summary(&eval.pool);
            (
                format!("公招发现保底{}★组合", eval.guarantee),
                eval.guarantee,
                eval.selected,
                info,
            )
        };

        if has_senior_high && !highlight_tags.iter().any(|t| t == "高级资深干员") {
            highlight_tags.insert(0, "高级资深干员".to_string());
        }

        let detail = format!(
            "推荐标签 [{}]（保底 {}★，{}），已原样保留该槽位待手动收取",
            highlight_tags.join(" + "),
            min_rarity,
            pool_info,
        );
        return RecruitDecision::PreserveAttention {
            title,
            detail,
            highlight_tags,
            min_rarity,
        };
    }

    // 2. 保底 4★ 组合：9:00 锁定 4★（按 better 取最高期望 / 最窄池）
    if let Some(best) = best_h9 {
        if best.guarantee >= 4 {
            return RecruitDecision::SelectCombo {
                tags: best.selected,
                duration: RecruitDuration::H9_00,
                guarantee: best.guarantee,
                pool_size: best.pool.len(),
            };
        }
    }

    // 3. 保底 1★ 支援机械组合：3:50（优先于常规 3★，避免 9:00 划掉 1★ 标签）
    if let Some(robot) = best_pure_one_star_combo(&normalized) {
        return RecruitDecision::SelectCombo {
            tags: robot.selected,
            duration: RecruitDuration::H3_50,
            guarantee: 1,
            pool_size: robot.pool.len(),
        };
    }

    // 4. 仅保底 3★ 且仍有免费刷新机会
    if can_refresh {
        return RecruitDecision::Refresh;
    }

    // 5. 无刷新机会且仅保底 3★：不选标签直接 9:00 常规招募
    RecruitDecision::PlainRecruit {
        duration: RecruitDuration::H9_00,
    }
}

/// 定长组合枚举（保持输入顺序，便于结果稳定可复现）。
fn combinations<'a>(items: &[&'a str], k: usize) -> Vec<Vec<&'a str>> {
    let mut out = Vec::new();
    let mut idx: Vec<usize> = (0..k).collect();
    if k == 0 || k > items.len() {
        return out;
    }
    loop {
        out.push(idx.iter().map(|&i| items[i]).collect());
        // 从右往左找还能进位的位置
        let mut i = k;
        while i > 0 {
            i -= 1;
            if idx[i] != i + items.len() - k {
                break;
            }
            if i == 0 {
                return out;
            }
        }
        idx[i] += 1;
        for j in i + 1..k {
            idx[j] = idx[j - 1] + 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn pool_contains(name: &str) -> bool {
        RECRUIT_OPS.iter().any(|op| op.name == name)
    }

    /// wiki 黄金集：高级资深干员 → 池全 6★，保底 6
    #[test]
    fn golden_senior_high_guarantees_six_star() {
        let e = evaluate(&["高级资深干员"]).unwrap();
        assert_eq!(e.guarantee, 6);
        assert!(!e.pool.is_empty());
        assert!((e.expectation - 6.0).abs() < f32::EPSILON);
    }

    /// wiki 黄金集：高级资深干员 + 近卫 → 池含银灰（6★ 近卫），兼容界面名「近卫干员」
    #[test]
    fn golden_senior_high_guard_contains_silverash() {
        let e = evaluate(&["高级资深干员", "近卫"]).unwrap();
        assert_eq!(e.guarantee, 6);
        assert!(
            e.pool.contains(&"银灰"),
            "高资+近卫池应含银灰，实得 {:?}",
            e.pool
        );

        let e_ui = evaluate(&["高级资深干员", "近卫干员"]).unwrap();
        assert_eq!(e_ui, e, "「近卫干员」应归一化为「近卫」并给出一致结果");
    }

    /// PRTS 规则：资深干员（不含高资，9:00）严格锁定 5★（而非 ≥4★）
    #[test]
    fn golden_senior_locks_five_star() {
        let e = evaluate(&["资深干员", "狙击干员"]).unwrap();
        assert_eq!(e.guarantee, 5, "资深保底应严格为 5★，实得 {}", e.guarantee);
        assert!(
            (e.expectation - 5.0).abs() < f32::EPSILON,
            "资深池应全为 5★，实得期望 {}",
            e.expectation
        );
        assert!(e.pool.contains(&"蓝毒"));
        assert!(!e.pool.contains(&"能天使"), "资深池不得混入 6★");
        assert!(!e.pool.contains(&"流星"), "资深池不得混入 4★");
    }

    /// 核心机制：未选「高级资深干员」时，普通组合绝不包含 6★ 干员
    #[test]
    fn normal_recruit_never_includes_six_star() {
        let e = evaluate(&["近卫干员"]).unwrap();
        assert_eq!(e.guarantee, 3, "9:00 单选近卫应排除 1★ 支援机械，保底 3★");
        assert!(!e.pool.contains(&"银灰"), "普通招募绝不能出现 6★ 银灰");
        assert!(!e.pool.contains(&"Castle-3"), "9:00 单选近卫不应含 1★ 机械");
        for &name in &e.pool {
            let op = RECRUIT_OPS.iter().find(|o| o.name == name).unwrap();
            assert!(
                (3..=5).contains(&op.tier),
                "普通 9:00 池只允许 3~5★，发现 {} ({}★)",
                op.name,
                op.tier
            );
        }
    }

    /// wiki 黄金集：支援机械自成 1★ 池（3:50 有效，9:00 会划掉为空池）
    #[test]
    fn golden_robot_pool() {
        let e = evaluate(&["支援机械"]).unwrap();
        assert_eq!(e.guarantee, 1);
        assert!((e.expectation - 1.0).abs() < f32::EPSILON);
        assert!(e.pool.contains(&"Lancet-2"));
        assert!(e.pool.contains(&"Castle-3"));
        assert!(e.pool.contains(&"THRM-EX"));
        assert!(e.pool.contains(&"正义骑士号"));
        assert!(e.pool.contains(&"Friston-3"));

        // 9:00 会划掉 1★ 支援机械
        assert_eq!(
            evaluate_with_duration(&["支援机械"], RecruitDuration::H9_00).unwrap_err(),
            RecruitError::ImpossibleCombo
        );
    }

    /// wiki 黄金集：经典 4★ / 5★ 保底组合验证
    #[test]
    fn golden_four_and_five_star_combos() {
        let shift = evaluate(&["特种干员", "位移"]).unwrap();
        assert_eq!(shift.guarantee, 4);
        assert!(shift.pool.contains(&"阿消"));
        assert!(shift.pool.contains(&"暗索"));
        assert!(!shift.pool.contains(&"温蒂"), "未选高资不应含 6★ 温蒂");

        let fast = evaluate(&["快速复活"]).unwrap();
        assert_eq!(fast.guarantee, 4);
        assert!(fast.pool.contains(&"砾"));
        assert!(fast.pool.contains(&"红"));
        assert!(!fast.pool.contains(&"傀影"), "未选高资不应含 6★ 傀影");

        let debuff = evaluate(&["削弱"]).unwrap();
        assert_eq!(debuff.guarantee, 4);
        assert!(debuff.pool.contains(&"流星"));
        assert!(debuff.pool.contains(&"初雪"));
        assert!(
            !debuff.pool.contains(&"伊芙利特"),
            "未选高资不应含 6★ 伊芙利特"
        );

        let nuker_sniper = evaluate(&["狙击干员", "爆发"]).unwrap();
        assert_eq!(nuker_sniper.guarantee, 5);
        assert_eq!(nuker_sniper.pool, vec!["守林人"]);

        let defender_dps = evaluate(&["重装干员", "输出"]).unwrap();
        assert_eq!(defender_dps.guarantee, 5);
        assert!(defender_dps.pool.contains(&"火神"));
        assert!(defender_dps.pool.contains(&"雷蛇"));
    }

    /// wiki 黄金集：两个职业无交集 → 组合非法
    #[test]
    fn golden_two_professions_impossible() {
        assert_eq!(
            evaluate(&["狙击干员", "医疗干员"]).unwrap_err(),
            RecruitError::ImpossibleCombo
        );
    }

    /// 新手池全 2★（3:50 有效，9:00 为空）
    #[test]
    fn golden_rookie_pool_low_tier() {
        let e = evaluate(&["新手"]).unwrap();
        assert_eq!(e.pool.len(), 5);
        assert_eq!(e.guarantee, 2);
        assert_eq!(
            evaluate_with_duration(&["新手"], RecruitDuration::H9_00).unwrap_err(),
            RecruitError::ImpossibleCombo
        );
    }

    /// 高资与资深、高资/资深与新手/支援机械同选 → 稀有度轴冲突
    #[test]
    fn senior_selectors_conflict() {
        assert_eq!(
            evaluate(&["高级资深干员", "资深干员"]).unwrap_err(),
            RecruitError::Conflict
        );
        assert_eq!(
            evaluate(&["高级资深干员", "新手"]).unwrap_err(),
            RecruitError::Conflict
        );
        assert_eq!(
            evaluate(&["资深干员", "支援机械"]).unwrap_err(),
            RecruitError::Conflict
        );
    }

    /// 未知标签报错
    #[test]
    fn unknown_tag_rejected() {
        assert!(matches!(
            evaluate(&["不存在的标签"]),
            Err(RecruitError::UnknownTag(_))
        ));
    }

    /// OCR 标签归一化：职业自动去「干员」，资深/高资绝不剥离，非法词返回 None
    #[test]
    fn normalize_tag_handles_professions_and_selectors() {
        assert_eq!(normalize_tag("近卫干员"), Some("近卫"));
        assert_eq!(normalize_tag("  狙击干员 "), Some("狙击"));
        assert_eq!(normalize_tag("医疗干员"), Some("医疗"));
        assert_eq!(normalize_tag("重装干员"), Some("重装"));
        assert_eq!(normalize_tag("先锋干员"), Some("先锋"));
        assert_eq!(normalize_tag("术师干员"), Some("术师"));
        assert_eq!(normalize_tag("辅助干员"), Some("辅助"));
        assert_eq!(normalize_tag("特种干员"), Some("特种"));
        assert_eq!(normalize_tag("近卫"), Some("近卫"));
        assert_eq!(normalize_tag("支援机械"), Some("支援机械"));

        // 绝不能剥离选择器标签的「干员」后缀
        assert_eq!(normalize_tag("资深干员"), Some("资深干员"));
        assert_eq!(normalize_tag(" 高级资深干员 "), Some("高级资深干员"));
        assert_eq!(normalize_tag("资深"), None);
        assert_eq!(normalize_tag("高级资深"), None);

        // 非职业属性词带「干员」后缀视为未知
        assert_eq!(normalize_tag("输出干员"), None);
        assert_eq!(normalize_tag(""), None);
        assert_eq!(normalize_tag("   "), None);
        assert_eq!(normalize_tag("未知标签"), None);
    }

    /// §8 排序：对同一批可选标签的组合，保底降序应稳定
    #[test]
    fn ranking_prefers_higher_guarantee() {
        let a = evaluate(&["近卫"]).unwrap();
        let b = evaluate(&["近卫", "近战位", "群攻"]).unwrap();
        let c = evaluate(&["近卫", "近战位", "输出"]).unwrap();
        let mut all = vec![a, b, c];
        all.sort_by(better);
        assert!(all.first().unwrap().guarantee >= all.last().unwrap().guarantee);
    }

    /// 真实公招池校验：排除非公招限定/联动/主线干员，且表结构健全
    #[test]
    fn baked_table_sane_and_excludes_non_recruit_operators() {
        // 真实国服公招池（对照 gacha_table.json recruitDetail：163 名，远低于全量 429 名）
        assert!(
            (150..=200).contains(&RECRUIT_OPS.len()),
            "真实公招池干员量异常: {}",
            RECRUIT_OPS.len()
        );
        assert_eq!(RECRUIT_TAGS.len(), 27);

        // 非公招限定 / 联动 / 活动 / 主线 / 未入池干员绝不能出现在公招表中
        // （注：史尔特尔于 2024-02-01、异客于 2025-08-02 已按国服 gacha_table.json 正式入池）
        for forbidden in [
            "W",
            "丰川祥子",
            "玛恩纳",
            "维什戴尔",
            "艾雅法拉",
            "阿米娅",
            "卡缇",
            "U-Official",
            "泰拉大陆调查团",
        ] {
            assert!(
                !pool_contains(forbidden),
                "非公招干员 {} 不应混入公招池",
                forbidden
            );
        }

        // 确认经典真入池干员齐全
        for required in [
            "Lancet-2",
            "Castle-3",
            "THRM-EX",
            "正义骑士号",
            "Friston-3",
            "12F",
            "玫兰莎",
            "砾",
            "因陀罗",
            "火神",
            "银灰",
            "能天使",
        ] {
            assert!(pool_contains(required), "公招池缺少 {}", required);
        }

        let valid_bits: u32 = (1u32 << RECRUIT_TAGS.len()) - 1;
        let prof_bits: u32 = 0x0000_00FF;
        let pos_bits: u32 = 0x0000_0300;
        let mut names = HashSet::new();
        for op in RECRUIT_OPS {
            assert!(names.insert(op.name), "重复干员条目: {}", op.name);
            assert!((1..=6).contains(&op.tier), "{} tier {}", op.name, op.tier);
            assert!(op.mask > 0, "{} has empty mask", op.name);
            assert_eq!(
                op.mask & !valid_bits,
                0,
                "{} mask 含越界位: 0x{:08X}",
                op.name,
                op.mask
            );
            assert_eq!(
                (op.mask & prof_bits).count_ones(),
                1,
                "{} 应有且仅有 1 个职业位",
                op.name
            );
            assert_eq!(
                (op.mask & pos_bits).count_ones(),
                1,
                "{} 应有且仅有 1 个位置位",
                op.name
            );
        }
    }
}

#[cfg(test)]
mod best_combo_tests {
    use super::*;

    /// 有高资时必选它（6★ 是唯一入口），且支持「近卫干员」归一化参与组合
    #[test]
    fn senior_high_always_wins_when_available() {
        let tags = ["高级资深干员", "输出", "治疗", "近卫干员"];
        let e = best_combo(&tags).expect("应能选出组合");
        assert!(
            e.selected.contains(&"高级资深干员".to_string()),
            "有高资时最优组合必须包含它: {:?}",
            e.selected
        );
        assert_eq!(e.guarantee, 6, "含高资的池保底必为 6★");
    }

    /// 最优性按 plan §8 的排序键判定：返回解不得劣于任何合法 1..=3 组合
    #[test]
    fn best_combo_is_optimal_under_the_documented_key() {
        let tags = ["资深干员", "输出", "治疗", "生存", "近卫干员"];
        let best = best_combo(&tags).expect("应能选出组合");

        let mut checked = 0;
        for size in 1..=3usize {
            for combo in combinations(&tags, size) {
                let Ok(e) = evaluate(&combo) else { continue };
                checked += 1;
                assert_ne!(
                    better(&best, &e),
                    std::cmp::Ordering::Greater,
                    "返回解 {:?} 劣于 {:?}",
                    best.selected,
                    e.selected
                );
            }
        }
        assert!(checked >= 5, "应至少枚举出若干合法组合，实际 {checked}");
        assert_eq!(
            best.guarantee, 5,
            "含资深的标签集保底应为 5★: {:?}",
            best.selected
        );
    }

    /// 空标签 → None（宁停不乱点：没有依据就不选，不硬猜）。
    #[test]
    fn empty_available_yields_none() {
        assert!(best_combo(&[]).is_none());
    }

    /// 全部标签互斥（两个职业无交集）时自动归一化并回落到合法单职业子集。
    #[test]
    fn conflicting_tags_fall_back_to_a_legal_subset() {
        let tags = ["近卫干员", "狙击干员"];
        let e = best_combo(&tags).expect("两个合法职业标签应能回落到单职业子集");
        assert!(!e.pool.is_empty(), "给出的组合必须是可用池");
        assert_eq!(e.selected.len(), 1);
        assert!(e.selected[0] == "近卫" || e.selected[0] == "狙击");
    }

    /// 组合枚举的正确性：结果顺序稳定（可复现）。
    #[test]
    fn enumeration_is_deterministic() {
        let tags = ["输出", "治疗", "生存", "群攻"];
        let a = best_combo(&tags).unwrap();
        let b = best_combo(&tags).unwrap();
        assert_eq!(a, b, "同一输入必须给出同一结果（可复现）");
    }
}

#[cfg(test)]
mod decide_recruit_tests {
    use super::*;

    /// 档位 1a：出现「高级资深干员」→ PreserveAttention (min_rarity = 6)，绝不刷新不消耗
    #[test]
    fn tier1_top_operator_preserves_attention() {
        let tags = ["高级资深干员", "近卫干员", "输出", "医疗干员", "防护"];
        match decide_recruit(&tags, true) {
            RecruitDecision::PreserveAttention {
                title,
                detail,
                highlight_tags,
                min_rarity,
            } => {
                assert_eq!(min_rarity, 6);
                assert!(highlight_tags.contains(&"高级资深干员".to_string()));
                assert!(title.contains("高级资深干员"));
                assert!(detail.contains("6★"));
            }
            other => panic!("高资必须触发 PreserveAttention，实得 {:?}", other),
        }
    }

    /// 档位 1b：出现「资深干员」→ PreserveAttention (min_rarity = 5)
    #[test]
    fn tier1_senior_operator_preserves_attention() {
        let tags = ["资深干员", "狙击干员", "输出", "远程位", "医疗干员"];
        match decide_recruit(&tags, true) {
            RecruitDecision::PreserveAttention {
                title,
                highlight_tags,
                min_rarity,
                ..
            } => {
                assert_eq!(min_rarity, 5);
                assert!(highlight_tags.contains(&"资深干员".to_string()));
                assert!(title.contains("资深干员"));
            }
            other => panic!("资深必须触发 PreserveAttention，实得 {:?}", other),
        }
    }

    /// 档位 1c：无高资/资深，但存在普通保底 5★ 组合（重装 + 输出）→ PreserveAttention
    #[test]
    fn tier1_normal_five_star_combo_preserves_attention() {
        let tags = ["重装干员", "输出", "医疗干员", "狙击干员", "远程位"];
        match decide_recruit(&tags, true) {
            RecruitDecision::PreserveAttention {
                highlight_tags,
                min_rarity,
                ..
            } => {
                assert_eq!(min_rarity, 5);
                assert_eq!(highlight_tags, vec!["重装".to_string(), "输出".to_string()]);
            }
            other => panic!("保底 5★ 组合应触发 PreserveAttention，实得 {:?}", other),
        }
    }

    /// 档位 2：无 5★+ 但有保底 4★ 组合 → SelectCombo { H9_00, guarantee: 4 }
    #[test]
    fn tier2_four_star_combo_selects_h9() {
        let tags = ["快速复活", "先锋干员", "费用回复", "近战位", "医疗干员"];
        match decide_recruit(&tags, true) {
            RecruitDecision::SelectCombo {
                tags,
                duration,
                guarantee,
                pool_size,
            } => {
                assert_eq!(duration, RecruitDuration::H9_00);
                assert_eq!(guarantee, 4);
                assert_eq!(tags, vec!["快速复活".to_string()]);
                assert!(pool_size > 0);
            }
            other => panic!("保底 4★ 应选 9:00 SelectCombo，实得 {:?}", other),
        }
    }

    /// 档位 3：无 4★+ 但有 1★ 支援机械 → 优先于常规 3★，且走 H3_50（即便 can_refresh=true）
    #[test]
    fn tier3_robot_beats_three_star_and_uses_h3_50() {
        let tags = ["支援机械", "近卫干员", "狙击干员", "输出", "远程位"];
        match decide_recruit(&tags, true) {
            RecruitDecision::SelectCombo {
                tags,
                duration,
                guarantee,
                pool_size,
            } => {
                assert_eq!(duration, RecruitDuration::H3_50);
                assert_eq!(guarantee, 1);
                assert!(
                    tags.contains(&"支援机械".to_string()),
                    "应选中支援机械标签: {:?}",
                    tags
                );
                assert_eq!(pool_size, 1, "应进一步配职业窄化到单个 1★ 机器人");
            }
            other => panic!("支援机械应优先于 3★ 并走 H3_50，实得 {:?}", other),
        }

        // 「元素」单标签在国服公招也只对应 1★ PhonoR-0，同样走 H3_50
        let elem_tags = ["元素", "近卫干员", "狙击干员", "输出", "医疗干员"];
        match decide_recruit(&elem_tags, true) {
            RecruitDecision::SelectCombo {
                tags,
                duration,
                guarantee,
                pool_size,
            } => {
                assert_eq!(duration, RecruitDuration::H3_50);
                assert_eq!(guarantee, 1);
                assert_eq!(tags, vec!["元素".to_string()]);
                assert_eq!(pool_size, 1);
            }
            other => panic!("元素锁定 1★ PhonoR-0 应走 H3_50，实得 {:?}", other),
        }
    }

    /// 档位 4：仅保底 3★ 且有免费刷新机会 → Refresh
    #[test]
    fn tier4_three_star_with_refresh_requests_refresh() {
        let tags = ["近卫干员", "狙击干员", "输出", "远程位", "医疗干员"];
        assert_eq!(decide_recruit(&tags, true), RecruitDecision::Refresh);
    }

    /// 档位 5：仅保底 3★ 且无刷新机会 → PlainRecruit { H9_00 }
    #[test]
    fn tier5_three_star_without_refresh_does_plain_recruit() {
        let tags = ["近卫干员", "狙击干员", "输出", "远程位", "医疗干员"];
        assert_eq!(
            decide_recruit(&tags, false),
            RecruitDecision::PlainRecruit {
                duration: RecruitDuration::H9_00
            }
        );
    }
}
