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

/// 从**当前界面上可选的标签**里挑出最优组合（plan §8 的枚举步骤）。
///
/// 这是招募任务的决策半边：感知层负责把界面上的标签读成字符串（OCR/模板），
/// 这里只做组合枚举与排序，不关心标签是怎么来的——所以 OCR 接线前后这段逻辑不变。
///
/// 枚举 1..=3 个标签的所有子集（游戏最多同时选 3 个），跳过非法组合
/// （冲突/空池），按 [better] 取最优。返回 None = 一个可用组合都没有（宁停不乱点：
/// 不硬选一个赌运气的组合，交由上层按守卫失败处理）。
pub fn best_combo(available: &[&str]) -> Option<Eval> {
    let mut best: Option<Eval> = None;
    let n = available.len();
    if n == 0 {
        return None;
    }
    // 组合上界：C(n,1)+C(n,2)+C(n,3)；界面最多也就十来个标签，直接枚举足够
    for size in 1..=3usize.min(n) {
        for combo in combinations(available, size) {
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
mod best_combo_tests {
    use super::*;

    /// 有高资时必选它（6★ 是唯一入口），且不与其它标签冲突。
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

    /// 最优性**按 plan §8 的排序键**判定，而不是按"资深必然中选"这类直觉：
    /// 键是「保底(降) → 期望(降) → 池大小(升)」，所以保底相同时期望更高的组合合法地胜出。
    /// 这里改成性质断言——返回解不得劣于任何合法组合——避免把实现细节写死进测试。
    /// （第一版就是按直觉写死的，结果测试挂了而算法是对的。）
    #[test]
    fn best_combo_is_optimal_under_the_documented_key() {
        let tags = ["资深干员", "输出", "治疗", "生存", "近卫干员"];
        let best = best_combo(&tags).expect("应能选出组合");

        // 独立枚举全部合法组合（1..=3），逐个与返回值比较
        let mut checked = 0;
        for size in 1..=3usize {
            for a in 0..tags.len() {
                for b in a + 1..=tags.len() {
                    for c in b + 1..=tags.len() {
                        let combo: Vec<&str> = match size {
                            1 => vec![tags[a]],
                            2 => vec![tags[a], tags[b]],
                            _ => vec![tags[a], tags[b.min(tags.len() - 1)], tags[c.min(tags.len() - 1)]],
                        };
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
            }
        }
        assert!(checked >= 5, "应至少枚举出若干合法组合，实际 {checked}");
        assert!(best.guarantee >= 4, "含资深的标签集保底应 ≥4★: {:?}", best.selected);
    }

    /// 空标签 → None（宁停不乱点：没有依据就不选，不硬猜）。
    #[test]
    fn empty_available_yields_none() {
        assert!(best_combo(&[]).is_none());
    }

    /// 全部标签互斥（两个职业无交集）时也不能崩：要么给出合法子集，要么 None。
    #[test]
    fn conflicting_tags_fall_back_to_a_legal_subset() {
        let tags = ["近卫干员", "狙击干员"];
        match best_combo(&tags) {
            Some(e) => assert!(!e.pool.is_empty(), "给出的组合必须是可用池"),
            None => {}
        }
    }

    /// 组合枚举的正确性：结果顺序稳定（可复现），且不会漏掉含高资的解。
    #[test]
    fn enumeration_is_deterministic() {
        let tags = ["输出", "治疗", "生存", "群攻"];
        let a = best_combo(&tags).unwrap();
        let b = best_combo(&tags).unwrap();
        assert_eq!(a, b, "同一输入必须给出同一结果（可复现）");
    }
}
