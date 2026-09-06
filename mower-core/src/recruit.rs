//! 招募策略模块（plan §8）。
//!
//! 核心算法：选中标签的干员池 = 「标签集 ⊇ 选中标签集」的所有入池干员；
//! 保底星级 = 池中最小稀有度。资深/高级资深是选择器而非干员标签：
//! 选高资 → 池限 6★；选资深 → 池限 ≥4★（plan 规则②剔除 ≤3★ 重算）。
//! 排序键（plan §8）：保底星级（降）→ 期望值（降）→ 池大小（升）。
//! 9:00/3:50 时长规则依赖时长-概率模型，v0 未建模（TODO M4）。

use crate::recruit_data::{RECRUIT_OPS, RECRUIT_TAGS};

/// 标签名 → 位。非法标签返回 None。
pub fn tag_bit(tag: &str) -> Option<u32> {
    RECRUIT_TAGS.iter().position(|t| *t == tag).map(|i| 1 << i)
}

/// 选择器标签：不是干员身上的标签，而是对池的稀有度约束。
fn is_selector(tag: &str) -> bool {
    tag == "高级资深干员" || tag == "资深干员"
}

#[derive(Debug, Clone, PartialEq)]
pub struct Eval {
    /// 选中标签（归一化顺序）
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
    /// 池为空：标签组合无对应干员（如同时选两个职业）
    ImpossibleCombo,
    /// 未知标签
    UnknownTag(String),
    /// 高级资深/资深与其他稀有度选择器互斥冲突（同选新手+资深等，池必空）
    Conflict,
}

/// 评估一个标签组合。标签按游戏内可选集合校验。
pub fn evaluate(selected: &[&str]) -> Result<Eval, RecruitError> {
    if selected.is_empty() {
        return Err(RecruitError::EmptySelection);
    }
    let mut mask = 0u32;
    let mut senior = false;
    let mut senior_high = false;
    for s in selected {
        if is_selector(s) {
            senior |= *s == "资深干员";
            senior_high |= *s == "高级资深干员";
            continue;
        }
        mask |= tag_bit(s).ok_or_else(|| RecruitError::UnknownTag(s.to_string()))?;
    }
    // 高资（6★）与资深（≥4★）、新手（≤2★）在稀有度轴上互斥；同选必空池
    if (senior_high && senior) || (senior_high && tag_bit("新手").map(|b| mask & b != 0).unwrap_or(false)) {
        return Err(RecruitError::Conflict);
    }

    let mut pool: Vec<&'static str> = Vec::new();
    let mut min_tier = 7u8;
    let mut tier_sum = 0u32;
    for op in RECRUIT_OPS {
        if op.mask & mask != mask {
            continue;
        }
        if senior_high && op.tier != 6 {
            continue;
        }
        if senior && op.tier < 4 {
            continue;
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
        selected: selected.iter().map(|s| s.to_string()).collect(),
        pool,
        guarantee: min_tier,
        expectation,
    })
}

/// 可选标签全集（供枚举器）。含选择器。
pub fn selectable_tags() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = RECRUIT_TAGS.to_vec();
    v.push("资深干员");
    v.push("高级资深干员");
    v
}

/// 按 §8 排序键比较两个评估：保底（降）→ 期望（降）→ 池大小（升）。
pub fn better(a: &Eval, b: &Eval) -> std::cmp::Ordering {
    b.guarantee
        .cmp(&a.guarantee)
        .then(b.expectation.total_cmp(&a.expectation))
        .then(a.pool.len().cmp(&b.pool.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// wiki 黄金集：高级资深干员 → 池全 6★，保底 6
    #[test]
    fn golden_senior_high_guarantees_six_star() {
        let e = evaluate(&["高级资深干员"]).unwrap();
        assert_eq!(e.guarantee, 6);
        assert!(!e.pool.is_empty());
    }

    /// wiki 黄金集：高级资深干员 + 近卫 → 池含银灰（6★ 近卫）
    #[test]
    fn golden_senior_high_guard_contains_silverash() {
        let e = evaluate(&["高级资深干员", "近卫"]).unwrap();
        assert_eq!(e.guarantee, 6);
        assert!(
            e.pool.contains(&"银灰"),
            "高资+近卫池应含银灰，实得 {:?}",
            e.pool
        );
    }

    /// plan §8 规则②：资深干员剔除 ≤3★ 重算
    #[test]
    fn golden_senior_excludes_below_four_star() {
        let e = evaluate(&["资深干员", "狙击"]).unwrap();
        assert!(e.guarantee >= 4, "资深保底应 ≥4，实得 {}", e.guarantee);
    }

    /// wiki 黄金集：支援机械自成 1★ 池（机器人全 1★）
    #[test]
    fn golden_robot_pool() {
        let e = evaluate(&["支援机械"]).unwrap();
        assert_eq!(e.guarantee, 1);
        assert!(e.pool.contains(&"Lancet-2"));
    }

    /// wiki 黄金集：两个职业无交集 → 组合非法
    #[test]
    fn golden_two_professions_impossible() {
        assert_eq!(
            evaluate(&["狙击", "医疗"]).unwrap_err(),
            RecruitError::ImpossibleCombo
        );
    }

    /// 新手池全 ≤2★
    #[test]
    fn golden_rookie_pool_low_tier() {
        let e = evaluate(&["新手"]).unwrap();
        assert!(!e.pool.is_empty());
        assert!(e.guarantee <= 2);
    }

    /// 高资与资深同选 → 稀有度轴冲突
    #[test]
    fn senior_selectors_conflict() {
        assert!(evaluate(&["高级资深干员", "资深干员"]).is_err());
    }

    /// 未知标签报错
    #[test]
    fn unknown_tag_rejected() {
        assert!(matches!(
            evaluate(&["不存在的标签"]),
            Err(RecruitError::UnknownTag(_))
        ));
    }

    /// §8 排序：对同一批可选标签的单职业组合，保底降序应稳定
    #[test]
    fn ranking_prefers_higher_guarantee() {
        let a = evaluate(&["近卫"]).unwrap();
        let b = evaluate(&["近卫", "近战位", "群攻"]).unwrap();
        let c = evaluate(&["近卫", "近战位", "输出"]).unwrap();
        let mut all = vec![a, b, c];
        all.sort_by(better);
        // 排序不产生 panic 且首元素保底 ≥ 末元素保底
        assert!(all.first().unwrap().guarantee >= all.last().unwrap().guarantee);
    }

    /// 全表结构健全：每个干员至少有一个标签，稀有度 1-6
    #[test]
    fn baked_table_sane() {
        assert!(RECRUIT_OPS.len() > 400, "入池干员量异常: {}", RECRUIT_OPS.len());
        assert!(RECRUIT_TAGS.len() >= 25);
        for op in RECRUIT_OPS {
            assert!((1..=6).contains(&op.tier), "{} tier {}", op.name, op.tier);
            assert!(op.mask > 0, "{} has empty mask", op.name);
        }
    }
}
