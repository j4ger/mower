//! 全局 82 屏安全导航拓扑图（`ScreenGraph`）。
//!
//! 为什么把跨屏导航从具体业务任务中抽离为共享拓扑图：
//! - 早期扁平边表要求每个任务重复抄写 `home → terminal` 或各子页退回路径，既臃肿又难维护；
//! - 有了 `MowerUIEncoder v1.1` 的 82 个规范屏名与 Head B `has_back_bar` 标志后，
//!   日常任务只需声明 `TaskStep::NavigateTo { goals }`，由 BFS 在安全子图上动态规划最短路径；
//! - 安全红线从数据结构源头卡死：拓扑表中严禁包含任何指向 `danger_*` 的跳转边，
//!   且在 `home` 与 `dialog_confirm` 上永不生成 `Action::Back`，避免误退游戏或误点确认弹窗。

use std::collections::{HashSet, VecDeque};

use crate::engine::world::UiFlags;
use crate::types::{Pos, NAV_BASE_H, NAV_BASE_W};
use crate::Action;

/// 允许通过系统返回键退回父页所需的 Head B `has_back_bar` 最低置信度。
///
/// 为什么设为 `0.35`：过低会在加载/弹窗遮挡返回栏时盲发 `Back`，过高则容易因主题亮度变化误拒合法子页。
pub const BACK_BAR_MIN_PROB: f32 = 0.35;

/// 锚定坐标便捷构造（复用 `farm::Pos::Rel` 的 Unity `CanvasScaler(Expand, 16:9)` 标定语义）。
const fn rel(anchor: &'static str, dx: i32, dy: i32) -> Pos {
    Pos::Rel { anchor, dx, dy }
}

/// 拓扑边可执行动作类型。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NavEdgeKind {
    /// 点击经 `CanvasScaler` 标定的锚定坐标。
    Tap(Pos),
    /// 发送系统返回键（依赖无障碍 `GLOBAL_ACTION_BACK`）。
    Back,
}

/// 屏幕拓扑图中的一条有向安全导航边。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavEdge {
    pub from: &'static str,
    pub to: &'static str,
    pub kind: NavEdgeKind,
    /// 为 `true` 时，当前帧的 `flags.has_back_bar` 必须 `>= BACK_BAR_MIN_PROB` 才允许走此边。
    pub require_back_bar: bool,
    /// 发出该跳动作后的转场稳定等待窗口（毫秒）。
    pub settle_ms: u64,
    /// 面向日志与诊断的可读边名。
    pub label: &'static str,
}

/// BFS 规划出的下一跳动作指令。
#[derive(Clone, Debug, PartialEq)]
pub struct NavHop {
    pub action: Action,
    pub to: &'static str,
    pub settle_ms: u64,
    pub label: &'static str,
}

/// 全局安全屏幕拓扑图。
#[derive(Clone, Debug)]
pub struct ScreenGraph {
    edges: Vec<NavEdge>,
}

impl Default for ScreenGraph {
    fn default() -> Self {
        Self::arknights_default()
    }
}

impl ScreenGraph {
    /// 使用自定义边表构造导航图（主要用于离线仿真与专项单测）。
    pub fn new(edges: Vec<NavEdge>) -> Self {
        Self { edges }
    }

    /// 只读查看当前拓扑图包含的全部有向边。
    pub fn edges(&self) -> &[NavEdge] {
        &self.edges
    }

    /// 明日方舟核心安全导航拓扑（基于 `MowerUIEncoder v1.1` 82 个规范屏名）。
    ///
    /// 为什么采购中心入口不放在这里：
    /// 主页点击采购中心默认落入 `danger_mall_recommend`（含付费推荐位），
    /// 为保证公共拓扑图零 `danger_*` 目标节点，信用商店入口留由 `CreditMallTask` 显式声明白名单边，
    /// 此处仅收录从 `mall_credit` 安全退回 `home` 的出口边。
    pub fn arknights_default() -> Self {
        let mut edges = Vec::with_capacity(64);

        // 1. 主页 → 各安全一级入口（全部为 Unity 锚定坐标，跨宽高比稳定）
        edges.extend_from_slice(&[
            NavEdge {
                from: "home",
                to: "terminal",
                kind: NavEdgeKind::Tap(rel("rt", -400, 330)),
                require_back_bar: false,
                settle_ms: 2_500,
                label: "主页→终端",
            },
            NavEdge {
                from: "home",
                to: "recruit",
                kind: NavEdgeKind::Tap(rel("rb", -395, -280)),
                require_back_bar: false,
                settle_ms: 2_500,
                label: "主页→公开招募",
            },
            NavEdge {
                from: "home",
                to: "missions",
                kind: NavEdgeKind::Tap(rel("rb", -760, -165)),
                require_back_bar: false,
                settle_ms: 2_200,
                label: "主页→任务",
            },
            NavEdge {
                from: "home",
                to: "mail",
                kind: NavEdgeKind::Tap(rel("lt", 230, 56)),
                require_back_bar: false,
                settle_ms: 2_000,
                label: "主页→邮件",
            },
            NavEdge {
                from: "home",
                to: "base_overview",
                kind: NavEdgeKind::Tap(rel("rb", -395, -140)),
                require_back_bar: false,
                settle_ms: 3_000,
                label: "主页→基建",
            },
            NavEdge {
                from: "home",
                to: "friends",
                kind: NavEdgeKind::Tap(rel("lb", 460, -135)),
                require_back_bar: false,
                settle_ms: 2_200,
                label: "主页→好友",
            },
            NavEdge {
                from: "home",
                to: "operators",
                kind: NavEdgeKind::Tap(rel("rt", -340, 560)),
                require_back_bar: false,
                settle_ms: 2_200,
                label: "主页→干员",
            },
            NavEdge {
                from: "home",
                to: "squad",
                kind: NavEdgeKind::Tap(rel("rt", -540, 560)),
                require_back_bar: false,
                settle_ms: 2_200,
                label: "主页→编队",
            },
            NavEdge {
                from: "home",
                to: "depot",
                kind: NavEdgeKind::Tap(rel("rb", -160, -140)),
                require_back_bar: false,
                settle_ms: 2_200,
                label: "主页→仓库",
            },
        ]);

        // 2. 登录公告 / 签到 / 奖励弹窗安全出口 → 主页
        // 为什么奖励弹窗采用顶部安全空白点击而非 Back：部分全屏获得物资遮罩不响应返回键，点顶部居中安全区可稳定收起。
        edges.extend_from_slice(&[
            NavEdge {
                from: "announcement",
                to: "home",
                kind: NavEdgeKind::Back,
                require_back_bar: false,
                settle_ms: 1_200,
                label: "公告→主页",
            },
            NavEdge {
                from: "daily_checkin_calendar",
                to: "home",
                kind: NavEdgeKind::Back,
                require_back_bar: false,
                settle_ms: 1_200,
                label: "每日签到→主页",
            },
            NavEdge {
                from: "event_checkin",
                to: "home",
                kind: NavEdgeKind::Back,
                require_back_bar: false,
                settle_ms: 1_200,
                label: "活动签到→主页",
            },
            NavEdge {
                from: "daily_checkin_reward",
                to: "home",
                kind: NavEdgeKind::Tap(rel("ct", 0, 120)),
                require_back_bar: false,
                settle_ms: 1_200,
                label: "签到奖励→主页",
            },
            NavEdge {
                from: "reward_popup",
                to: "home",
                kind: NavEdgeKind::Tap(rel("ct", 0, 120)),
                require_back_bar: false,
                settle_ms: 1_200,
                label: "奖励弹窗→主页",
            },
            NavEdge {
                from: "tutorial_popup",
                to: "home",
                kind: NavEdgeKind::Back,
                require_back_bar: false,
                settle_ms: 1_200,
                label: "引导弹窗→主页",
            },
            NavEdge {
                from: "nav_menu",
                to: "home",
                kind: NavEdgeKind::Back,
                require_back_bar: false,
                settle_ms: 1_000,
                label: "导航菜单→主页",
            },
        ]);

        // 3. 终端 ↔ 各子页（底部导航条标定锚点 + 返回主页）
        edges.extend_from_slice(&[
            NavEdge {
                from: "terminal",
                to: "home",
                kind: NavEdgeKind::Back,
                require_back_bar: true,
                settle_ms: 2_000,
                label: "终端→主页",
            },
            // 终端底部 7 列等宽页签栏（HorizontalLayoutGroup 铺满全宽，4:3/16:9/20:9/21:9 实测对齐
            // x = (i + 0.5) / 7，y = 0.930）：
            //   1=终端(0.071) / 2=曲谱·主题曲(0.214) / 3=资源收集(0.357) /
            //   4=常态事务(0.500) / 5=长期探索(0.643) / 6=常驻活动(0.786) / 7=高难挑战(0.929)
            NavEdge {
                from: "terminal",
                to: "terminal_main_theme",
                kind: NavEdgeKind::Tap(Pos::Norm(0.214, 0.930)),
                require_back_bar: false,
                settle_ms: 2_000,
                label: "终端→主题曲",
            },
            NavEdge {
                from: "terminal",
                to: "terminal_side_story",
                kind: NavEdgeKind::Tap(Pos::Norm(0.214, 0.930)),
                require_back_bar: false,
                settle_ms: 2_000,
                label: "终端→曲谱(别传/插曲)",
            },
            NavEdge {
                from: "terminal",
                to: "terminal_resources",
                kind: NavEdgeKind::Tap(Pos::Norm(0.357, 0.930)),
                require_back_bar: false,
                settle_ms: 2_000,
                label: "终端→资源收集",
            },
            NavEdge {
                from: "terminal",
                to: "terminal_routine",
                kind: NavEdgeKind::Tap(Pos::Norm(0.500, 0.930)),
                require_back_bar: false,
                settle_ms: 2_000,
                label: "终端→常态事务",
            },
            NavEdge {
                from: "terminal",
                to: "terminal_permanent",
                kind: NavEdgeKind::Tap(Pos::Norm(0.643, 0.930)),
                require_back_bar: false,
                settle_ms: 2_000,
                label: "终端→长期探索",
            },
            NavEdge {
                from: "terminal",
                to: "stage_detail",
                kind: NavEdgeKind::Tap(rel("cb", 656, -199)),
                require_back_bar: false,
                settle_ms: 3_000,
                label: "终端→前往上一次作战",
            },
            NavEdge {
                from: "stage_detail",
                to: "stage_map",
                kind: NavEdgeKind::Back,
                require_back_bar: false,
                settle_ms: 1_500,
                label: "关卡详情→关卡地图",
            },
        ]);

        // 4. 所有带返回栏的子页安全退回父页或主页（require_back_bar = true）
        let back_edges: &[(&'static str, &'static str, u64, &'static str)] = &[
            // 终端与关卡层级
            ("terminal_main_theme", "terminal", 1_800, "主题曲→终端"),
            ("terminal_resources", "terminal", 1_800, "资源收集→终端"),
            ("terminal_side_story", "terminal", 1_800, "别传→终端"),
            ("terminal_permanent", "terminal", 1_800, "常驻玩法→终端"),
            ("terminal_routine", "terminal", 1_800, "常态事务→终端"),
            ("terminal_challenge", "terminal", 1_800, "高难挑战→终端"),
            ("event_hub", "terminal", 1_800, "活动主界面→终端"),
            (
                "annihilation_list",
                "terminal_routine",
                1_800,
                "剿灭列表→常态事务",
            ),
            (
                "annihilation_rewards",
                "annihilation_list",
                1_500,
                "剿灭奖励→剿灭列表",
            ),
            (
                "chapter_cover",
                "terminal_main_theme",
                1_800,
                "章节封面→主题曲",
            ),
            ("stage_map", "terminal", 2_000, "关卡地图→终端"),
            (
                "squad_prebattle",
                "stage_detail",
                1_800,
                "战前编队→关卡详情",
            ),
            (
                "squad_select_operator",
                "squad_prebattle",
                1_500,
                "选干员→战前编队",
            ),
            (
                "proxy_multi_select",
                "stage_detail",
                1_200,
                "连战选择→关卡详情",
            ),
            (
                "sanity_refill_potion",
                "stage_detail",
                1_200,
                "理智药弹窗→关卡详情",
            ),
            // 公开招募 / 任务 / 邮件 / 好友 / 信用商店 / 常规一级页
            (
                "recruit_tag_select",
                "recruit",
                1_500,
                "公招选词条→公开招募",
            ),
            ("recruit", "home", 2_000, "公开招募→主页"),
            ("missions", "home", 2_000, "任务→主页"),
            ("mail", "home", 1_800, "邮件→主页"),
            ("friends", "home", 2_000, "好友→主页"),
            ("mall_credit", "home", 2_000, "信用商店→主页"),
            ("depot", "home", 2_000, "仓库→主页"),
            ("operator_detail", "operators", 1_500, "干员详情→干员列表"),
            ("operators", "home", 2_000, "干员列表→主页"),
            ("squad", "home", 2_000, "编队→主页"),
            ("archives_sub", "archives", 1_500, "档案子页→档案"),
            ("archives", "home", 2_000, "档案→主页"),
            ("assistant_select", "home", 1_800, "助理选择→主页"),
            (
                "home_adjust_position",
                "home_customize",
                1_500,
                "位置调整→首页定制",
            ),
            (
                "home_scene_select",
                "home_customize",
                1_500,
                "场景选择→首页定制",
            ),
            (
                "home_theme_select",
                "home_customize",
                1_500,
                "主题选择→首页定制",
            ),
            ("home_customize", "home", 1_800, "首页定制→主页"),
            // 基建层级
            ("base_overview", "home", 2_500, "基建总览→主页"),
            (
                "base_assign_overview",
                "base_overview",
                1_800,
                "进驻总览→基建总览",
            ),
            (
                "base_visit_friend",
                "base_overview",
                1_800,
                "访问好友→基建总览",
            ),
            (
                "base_room_assign",
                "base_overview",
                1_500,
                "房间进驻→基建总览",
            ),
            (
                "base_room_control",
                "base_overview",
                1_800,
                "控制中枢→基建总览",
            ),
            ("base_room_dorm", "base_overview", 1_800, "宿舍→基建总览"),
            (
                "base_room_factory",
                "base_overview",
                1_800,
                "制造站→基建总览",
            ),
            (
                "base_room_factory_produce",
                "base_room_factory",
                1_500,
                "制造站产物→制造站",
            ),
            (
                "base_drone_accelerate",
                "base_room_factory",
                1_200,
                "无人机加速→制造站",
            ),
            (
                "base_room_office",
                "base_overview",
                1_800,
                "办公室→基建总览",
            ),
            ("base_room_power", "base_overview", 1_800, "发电站→基建总览"),
            (
                "base_room_reception",
                "base_overview",
                1_800,
                "会客室→基建总览",
            ),
            (
                "base_reception_clues",
                "base_room_reception",
                1_500,
                "线索交流→会客室",
            ),
            (
                "base_clues_give",
                "base_reception_clues",
                1_200,
                "赠送线索→线索交流",
            ),
            (
                "base_clues_receive",
                "base_reception_clues",
                1_200,
                "接收线索→线索交流",
            ),
            (
                "base_room_trading",
                "base_overview",
                1_800,
                "贸易站→基建总览",
            ),
            (
                "base_room_trading_orders",
                "base_room_trading",
                1_500,
                "贸易订单→贸易站",
            ),
            (
                "base_room_training",
                "base_overview",
                1_800,
                "训练室→基建总览",
            ),
            (
                "base_room_workshop",
                "base_overview",
                1_800,
                "加工站→基建总览",
            ),
        ];

        for &(from, to, settle_ms, label) in back_edges {
            edges.push(NavEdge {
                from,
                to,
                kind: NavEdgeKind::Back,
                require_back_bar: true,
                settle_ms,
                label,
            });
        }

        // 5. 无顶部返回栏但可用 Back 关闭的局部子弹窗
        edges.extend_from_slice(&[
            NavEdge {
                from: "mall_credit_buy_popup",
                to: "mall_credit",
                kind: NavEdgeKind::Back,
                require_back_bar: false,
                settle_ms: 1_000,
                label: "关闭信用购买弹窗",
            },
            NavEdge {
                from: "base_notification_drawer",
                to: "base_overview",
                kind: NavEdgeKind::Back,
                require_back_bar: false,
                settle_ms: 1_000,
                label: "收起基建待办抽屉",
            },
        ]);

        Self { edges }
    }

    /// 使用 BFS 规划从 `from` 到达任一 `goals` 屏的最短安全路径，并返回首跳动作。
    ///
    /// 安全约束：
    /// - 起点本身为 `danger_*`、目标集为空或已在目标屏时直接返回 `None`；
    /// - 任何指向 `danger_*` 的边无条件屏蔽；
    /// - 在 `home` 与 `dialog_confirm` 上永不生成 `Action::Back`；
    /// - 对当前屏出发的首跳边，若 `require_back_bar && flags.has_back_bar < BACK_BAR_MIN_PROB` 则跳过。
    pub fn next_hop(
        &self,
        from: &str,
        goals: &[&str],
        flags: &UiFlags,
        frame: (u32, u32),
    ) -> Option<NavHop> {
        if goals.is_empty() || goals.contains(&from) || from.starts_with("danger_") {
            return None;
        }

        // 无帧或非法尺寸时回退基准分辨率，防止 `Pos::resolve` 除零产生 NaN
        let safe_frame = if frame.0 == 0 || frame.1 == 0 {
            (NAV_BASE_W, NAV_BASE_H)
        } else {
            frame
        };

        let mut visited: HashSet<&str> = HashSet::new();
        visited.insert(from);

        // 队列元素：(当前节点名, 对应的首跳边索引)
        let mut queue: VecDeque<(&str, usize)> = VecDeque::new();

        for (idx, edge) in self.edges.iter().enumerate() {
            if edge.from != from {
                continue;
            }
            if !edge_allowed_globally(edge) {
                continue;
            }
            if edge.require_back_bar && flags.has_back_bar < BACK_BAR_MIN_PROB {
                continue;
            }
            if goals.contains(&edge.to) {
                return Some(edge_to_hop(edge, safe_frame));
            }
            if visited.insert(edge.to) {
                queue.push_back((edge.to, idx));
            }
        }

        while let Some((node, first_edge_idx)) = queue.pop_front() {
            for edge in &self.edges {
                if edge.from != node || !edge_allowed_globally(edge) {
                    continue;
                }
                if goals.contains(&edge.to) {
                    return Some(edge_to_hop(&self.edges[first_edge_idx], safe_frame));
                }
                if visited.insert(edge.to) {
                    queue.push_back((edge.to, first_edge_idx));
                }
            }
        }

        None
    }
}

/// 静态结构级边合法性校验（适用于首跳与后续各跳）。
fn edge_allowed_globally(edge: &NavEdge) -> bool {
    if edge.to.starts_with("danger_") || edge.from.starts_with("danger_") {
        return false;
    }
    if matches!(edge.kind, NavEdgeKind::Back) && matches!(edge.from, "home" | "dialog_confirm") {
        return false;
    }
    true
}

fn edge_to_hop(edge: &NavEdge, frame: (u32, u32)) -> NavHop {
    let action = match edge.kind {
        NavEdgeKind::Tap(pos) => {
            let (x, y) = pos.resolve(frame.0, frame.1);
            Action::Tap { x, y }
        }
        NavEdgeKind::Back => Action::Back,
    };
    NavHop {
        action,
        to: edge.to,
        settle_ms: edge.settle_ms,
        label: edge.label,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flags_with_back_bar(has_back_bar: f32) -> UiFlags {
        UiFlags {
            has_back_bar,
            ..Default::default()
        }
    }

    #[test]
    fn default_graph_contains_zero_danger_targets() {
        let graph = ScreenGraph::arknights_default();
        assert!(!graph.edges().is_empty());
        for edge in graph.edges() {
            assert!(
                !edge.to.starts_with("danger_"),
                "拓扑图禁止指向高危屏: {} -> {}",
                edge.from,
                edge.to
            );
            assert!(
                !edge.from.starts_with("danger_"),
                "拓扑图禁止从高危屏出发导航: {} -> {}",
                edge.from,
                edge.to
            );
        }
    }

    #[test]
    fn bfs_plans_safe_path_from_stage_detail_to_recruit() {
        let graph = ScreenGraph::arknights_default();
        let flags = flags_with_back_bar(0.95);
        let frame = (NAV_BASE_W, NAV_BASE_H);

        // 逐跳沿 BFS 规划行走：stage_detail → stage_map → terminal → home → recruit
        let mut cur = "stage_detail";
        let mut trace = vec![cur];
        for _ in 0..8 {
            if cur == "recruit" {
                break;
            }
            let hop = graph
                .next_hop(cur, &["recruit"], &flags, frame)
                .unwrap_or_else(|| panic!("应能从 {cur} 规划到 recruit"));
            cur = hop.to;
            trace.push(cur);
        }

        assert_eq!(
            trace,
            vec!["stage_detail", "stage_map", "terminal", "home", "recruit"]
        );
    }

    #[test]
    fn filters_back_edges_when_back_bar_absent() {
        let graph = ScreenGraph::arknights_default();
        let no_back_bar = flags_with_back_bar(0.10);
        let frame = (NAV_BASE_W, NAV_BASE_H);

        // stage_map 唯一出口是 require_back_bar=true 的 Back 边，无返回栏时必须拒绝
        assert!(graph
            .next_hop("stage_map", &["recruit"], &no_back_bar, frame)
            .is_none());

        // stage_detail 是侧边抽屉页（实机 has_back_bar 常为 ~0.13），可不依赖返回栏直接退回 stage_map
        let close_drawer = graph
            .next_hop("stage_detail", &["stage_map"], &no_back_bar, frame)
            .expect("关卡详情抽屉退回地图不应被低 has_back_bar 阻塞");
        assert_eq!(close_drawer.to, "stage_map");

        // home → terminal 是 Tap 边（require_back_bar=false），无返回栏仍可正常规划
        let hop = graph
            .next_hop("home", &["terminal"], &no_back_bar, frame)
            .expect("主页点终端不依赖顶部返回栏");
        assert_eq!(hop.to, "terminal");
        assert!(matches!(hop.action, Action::Tap { .. }));
    }

    #[test]
    fn never_emits_back_on_home_or_dialog_confirm() {
        let custom = ScreenGraph::new(vec![
            NavEdge {
                from: "home",
                to: "terminal",
                kind: NavEdgeKind::Back,
                require_back_bar: false,
                settle_ms: 1_000,
                label: "非法主页返回",
            },
            NavEdge {
                from: "dialog_confirm",
                to: "home",
                kind: NavEdgeKind::Back,
                require_back_bar: false,
                settle_ms: 1_000,
                label: "非法确认框返回",
            },
        ]);
        let flags = flags_with_back_bar(1.0);
        assert!(custom
            .next_hop("home", &["terminal"], &flags, (1920, 1080))
            .is_none());
        assert!(custom
            .next_hop("dialog_confirm", &["home"], &flags, (1920, 1080))
            .is_none());
    }
}
