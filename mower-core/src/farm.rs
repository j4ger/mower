//! M3 刷理智子 FSM（plan §7.2/§7.4）。
//!
//! 设计：**状态驱动导航图 + 守卫条件**，不是固定序列重放。
//! 真机联调（2026-09-09）证明固定序列不可靠——章节轮播位置有记忆、
//! 转场时机不定，盲放必然脱轨。改为「按当前识别到的屏幕查边表」：
//! 无论从哪来、被什么打断，只要认出屏幕就能续推（天然可恢复）。
//!
//! 三层分离（便于阅读与扩展）：
//!   1. `Cond`   —— 守卫条件，纯只读判断，可穷举测试；
//!   2. `NAV_*`  —— 声明式转移表，一眼看全流程，同屏多边按序取首个满足者；
//!   3. `FarmFSM` —— 时序壳：节流、重试、预算，不含业务判断。
//!
//! 坐标（分辨率自适应管线）：`NAV_*` 表用真机实测的 2656×1220 像素记录
//! （与 docs/device/battleflow-1-7.md 逐条对照）；发边时经 [tap_px]（滑动边直接
//! 用 `Pos::rel` 构造）**归一化为 [0,1]** 输出，注入层（Kotlin）按实际屏幕尺寸放大——
//! 换分辨率整条导航链自动适配，无需重测坐标。

use crate::Action;
use std::sync::Mutex;

/// NAV 表坐标基准：真机实测横屏全分辨率（docs/device/battleflow-1-7.md）。
/// Lua 路由（实验分支）也引用此基准注入脚本。
pub const NAV_BASE_W: u32 = 2656;
pub const NAV_BASE_H: u32 = 1220;

/// 像素 → 归一化 Action 的唯一换算点（管线入口）。
fn tap_px(x: u32, y: u32) -> Action {
    Action::Tap {
        x: x as f64 / NAV_BASE_W as f64,
        y: y as f64 / NAV_BASE_H as f64,
    }
}




/// 动作坐标的两种写法。
///
/// * [Pos::Px]：基准分辨率像素（按 base 宽高**各自**归一化）。给**内容**用——可平移
///   地图上的关卡节点、轮播里的卡片，它们的位置由游戏内容决定，没有任何锚定公式成立。
/// * [Pos::Rel]：锚点 + 短边 S 千分比偏移。给**界面框体**用（按钮/面板/滑轨），
///   它们挂在屏幕的某条边或中心上，于是跨宽高比稳定。
///
/// 为什么必须分两种：按宽高各自归一化只解决**缩放**，不解决**锚定**。实测（见
/// docs/device/debugging.md 的换算表）：同一个右侧按钮，在 2.22:1 上套用归一化只差 9px，
/// 但在 16:9 上差 106px、4:3 平板上差 238px。批次滑轨的**行距只有 88px**——也就是说
/// 在 16:9 设备上会点错行。界面框体必须按锚点算，内容才继续用像素基准。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pos {
    Px { x: u32, y: u32 },
    /// `anchor`: lt/tc/rt/lc/c/rc/lb/bc/rb（含 l/r 定横向，含 t/b 定纵向，否则居中）
    Rel { anchor: &'static str, dx: i32, dy: i32 },
}

impl Pos {
    /// 解算为归一化坐标。`(fw, fh)` 为**当帧尺寸**；采集帧与显示同比例，
    /// 故解算结果可直接注入（归一化坐标在注入边界才变像素，见 Action 契约）。
    pub fn resolve(&self, fw: u32, fh: u32) -> (f64, f64) {
        match self {
            Pos::Px { x, y } => (*x as f64 / NAV_BASE_W as f64, *y as f64 / NAV_BASE_H as f64),
            Pos::Rel { anchor, dx, dy } => {
                // 横屏匹配 Unity CanvasScaler(Expand, 16:9)：宽屏（>=16:9）退化为 fh，
                // 窄横屏（如 4:3 平板）按宽 * 9/16 等比缩放，使按钮框体跨宽高比命中中心。
                let s = if fw > fh {
                    (fh as f64).min(fw as f64 * 9.0 / 16.0)
                } else {
                    fw.min(fh) as f64
                };
                let ax = match anchor.chars().next() {
                    Some('l') => 0.0,
                    Some('r') => fw as f64,
                    _ => fw as f64 / 2.0,
                };
                let ay = match anchor.chars().last() {
                    Some('t') => 0.0,
                    Some('b') => fh as f64,
                    _ => fh as f64 / 2.0,
                };
                (
                    (ax + *dx as f64 / 1000.0 * s) / fw as f64,
                    (ay + *dy as f64 / 1000.0 * s) / fh as f64,
                )
            }
        }
    }
}

/// 表内坐标写法的便捷构造：`px(2019, 243)` / `rel("rb", -158, -108)`。
const fn px(x: u32, y: u32) -> Pos {
    Pos::Px { x, y }
}
const fn rel(anchor: &'static str, dx: i32, dy: i32) -> Pos {
    Pos::Rel { anchor, dx, dy }
}

// ---------- 1. 守卫条件 ----------

/// 转移守卫：只读观测与运行上下文，无副作用 → 可穷举测试。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cond {
    /// 恒真（用于默认分支，放在同屏多条边的最后）
    Always,
    /// 当前屏等于
    ScreenIs(&'static str),
    /// 理智估算 ≥ 阈值（未校准时视为满足，避免误停）
    SanityAtLeast(u32),
    /// 已完成轮数 < 上限
    RoundBelow(u32),
    /// 本屏连续未推进次数 < 上限（发出动作后 settle 窗口过了仍停在本屏则 +1；
    /// 到达预期屏或跳到其他屏则清零。轮播归位序列靠它逐边推进）
    RetriesBelow(u32),
    /// 本帧的「内容字段」里包含该值——**决策层消费感知内容**的唯一出口。
    ///
    /// 为什么要它：route 表此前只看得到屏名/理智/轮数/重试次数，于是任何
    /// "看内容做决定"的任务（招募选标签、基建排班、领奖挑项目）都只能靠给引擎
    /// 加分支——那正是 ADR-0003 禁止的方向。字段由感知层填（OCR/模板/规则），
    /// 决策层只做**封闭枚举上的比较**，不引入闭包与脚本。
    FieldContains(&'static str),
    /// 本批次实际要打的轮数 > n（批量设置的阶梯用它逐档放行；单轮模式下恒为假，
    /// 于是批次设置行**完全不参与**——这是"默认行为零改动"的保证）。
    BatchAbove(u32),
    /// 合取：全部成立才成立（空列表视为成立）。
    /// 有它才能表达"第 k 档 **且** 批次还没设够"这类组合守卫——只靠单一 Cond
    /// 会让阶梯在批次门控下同时满足、永远只发第一条。
    All(&'static [Cond]),
}

impl Cond {
    /// 求值：纯函数，无副作用。
    pub fn eval(&self, ctx: &Ctx) -> bool {
        match self {
            Cond::Always => true,
            Cond::ScreenIs(s) => ctx.screen == Some(*s),
            Cond::SanityAtLeast(n) => ctx.sanity.map(|s| s >= *n as i64).unwrap_or(true),
            Cond::RoundBelow(n) => ctx.round < *n,
            Cond::RetriesBelow(n) => ctx.retries < *n,
            Cond::FieldContains(v) => ctx.fields.iter().any(|f| f == v),
            Cond::BatchAbove(n) => ctx.batch > *n,
            Cond::All(cs) => cs.iter().all(|c| c.eval(ctx)),
        }
    }
}

/// 守卫求值上下文（FSM 状态的只读快照）。
#[derive(Clone, Copy, Debug)]
pub struct Ctx<'a> {
    pub screen: Option<&'a str>,
    pub sanity: Option<i64>,
    pub round: u32,
    pub retries: u32,
    /// 本帧的感知内容字段（如招募界面读到的标签名）。空切片 = 无内容信息，
    /// 此时 FieldContains 一律为假（宁停不乱点：没有依据就不放行）。
    pub fields: &'a [String],
    /// 本批次实际轮数（1 = 逐轮）；route 表用 [Cond::BatchAbove] 决定是否走
    /// 批量设置阶梯。
    pub batch: u32,
    /// 当帧尺寸（宽, 高）：[Pos::Rel] 解算锚点要用它。测试与无帧路径用 NAV 基准，
    /// 于是"基准设备上的行为"始终是默认参照。
    pub frame: (u32, u32),
}

// ---------- 2. 声明式转移表 ----------

/// NAV 表内的动作记法：基准分辨率像素（2656×1220），保持与实测记录
/// 逐条可对照；发边时经 [NavAct::route_act] 归一化，见模块头注释。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NavAct {
    /// 点击。坐标写法见 [Pos]：界面框体用 [Pos::Rel]，内容用 [Pos::Px]。
    Tap { pos: Pos },
    /// 滑动：两端点各自写法（通常同一个锚点，保证方向与相对位移不变）。
    Swipe { from: Pos, to: Pos, ms: u32 },
    /// 点「语义目标」：安全壳在帧上现场定位模板再点解算位置，未命中即守卫失败。
    /// x/y 只是基准像素先验（搜索中心），**绝不盲点**——ADR-0003。
    TapTpl { name: &'static str, x: u32, y: u32 },
    /// 系统返回键（用于从子地图/子终端安全退回终端主页，不依赖左上角返回按钮像素位置）。
    Back,
}

impl NavAct {
    /// 归一化为跨分辨率路由动作。`frame` 是**当帧尺寸**，[Pos::Rel] 靠它解算锚点。
    fn route_act(self, frame: (u32, u32)) -> RouteAct {
        match self {
            NavAct::Tap { pos } => {
                let (x, y) = pos.resolve(frame.0, frame.1);
                RouteAct::Act(Action::Tap { x, y })
            }
            NavAct::Swipe { from, to, ms } => {
                let (x0, y0) = from.resolve(frame.0, frame.1);
                let (x1, y1) = to.resolve(frame.0, frame.1);
                RouteAct::Act(Action::Swipe { x0, y0, x1, y1, ms })
            }
            NavAct::TapTpl { name, x, y } => RouteAct::TapTpl {
                name: name.to_string(),
                prior: (x as f64 / NAV_BASE_W as f64, y as f64 / NAV_BASE_H as f64),
            },
            NavAct::Back => RouteAct::Act(Action::Back),
        }
    }
}

/// 一条导航转移：从 `from` 屏出发，满足 `when` 时执行 `act`，预期到达 `to`。
/// 同一 `from` 可有多条，**按声明顺序取首个满足者**（类似路由表）。
#[derive(Clone, Copy, Debug)]
pub struct Transition {
    pub from: &'static str,
    pub when: Cond,
    pub act: NavAct,
    pub to: &'static str,
    /// 本屏转场稳定等待（毫秒）
    pub settle_ms: u64,
}

/// 1-7 刷理智转移表（真机实测，docs/device/battleflow-1-7.md）。
/// `act` 坐标为 2656×1220 基准像素，发边时归一化。
pub static NAV_1_7: &[Transition] = &[
    // 主页 → 终端
    Transition {
        from: "home", when: Cond::Always,
        act: NavAct::Tap { pos: rel("rt", -522, 199) }, to: "terminal", settle_ms: 2500,
    },
    // 终端 → 主线主题曲。
    // ⚠️ 这条坐标 09-13 未复核：它落在左下广告轮播横幅附近（横幅内容随活动换），
    // 今天实际走通的是「理智圆环 → 作战页 → MAIN THEME 卡」另一条路，见
    // docs/device/real-device-collect-2026-09-13.md §3。真机复核时二选一钉死。
    Transition {
        from: "terminal", when: Cond::Always,
        act: NavAct::Tap { pos: rel("lb", 539, -70) }, to: "maintheme", settle_ms: 2500,
    },
    // 轮播 → 点中间的章节卡，进**该章**的介绍页。
    // 进到哪一章不重要：下一环节（ep_intro 自环）会翻页回退到 EP01 为止。
    // 旧写法先「归位」再按固定位置点 EP01 卡，前提是轮播停在最左端——实测
    // （2026-09-13）轮播停在账号当前章节（当天 EP17）且不吃注入滑动，前提不成立，
    // 归位整段删除；进哪章都行，反而让这一步不再依赖轮播状态。
    //
    // ⚠️ 卡片横向位置仍随轮播状态变：当天中间卡中心 ≈(1160,700)，而 09-11 的
    // (1600,680) 在今天的布局里落在**卡缝**上（点了没反应）。点空会 StepStuck
    // 带帧停机（安全，但断链）——这条坐标要在真机复核时换成目标定位或重测（B5）。
    Transition {
        from: "maintheme", when: Cond::Always,
        act: NavAct::Tap { pos: rel("c", -138, 74) }, to: "ep_intro", settle_ms: 3500,
    },
    // 章节介绍页（非 EP01）→ 点左侧邻章回退一章，翻页器会自动重新居中。
    //
    // 为什么不再假设「轮播停在最左端」：实测（2026-09-13，docs/device/real-device-collect-2026-09-13.md）
    // 轮播停在**账号当前章节**（当天是 EP17），且这个轮播不吃注入滑动（a11y 与
    // `input swipe` 都无效）；而介绍页底部的翻页器只吃 tap，且每次精确回退一章。
    //
    // 屏幕区分交给规则（ep_intro = 有前往章节、无 EP01 标题；ep01_intro = 两者都在），
    // 所以走到 EP01 为止的「停的条件」就是屏幕识别本身，不需要新的守卫原语。
    //
    // 自环要拆成多条重试窗口行：同一条边连续重发超过 `step_retry_limit`(2) 会触发
    // StepStuck，而这里**本来就该**重发同一条边直到翻到 EP01。每行窗口 3 次
    // （0,1,2 / 3,4,5 / …），行切换即换边身份、重发计数清零。EP17→EP01 要 16 次，
    // 6 行共 18 次足够（出新章也够）；窗口耗尽后由最后一行 Always 兜底——它会
    // 连续重发直到触发同边守卫 → StepStuck FAIL_SAFE（翻 18 次还没到 EP01，
    // 说明画面不是我们以为的东西，该停了）。
    Transition {
        from: "ep_intro", when: Cond::RetriesBelow(3),
        act: NavAct::Tap { pos: rel("lb", 217, -119) }, to: "ep_intro", settle_ms: 1500,
    },
    Transition {
        from: "ep_intro", when: Cond::RetriesBelow(6),
        act: NavAct::Tap { pos: rel("lb", 217, -119) }, to: "ep_intro", settle_ms: 1500,
    },
    Transition {
        from: "ep_intro", when: Cond::RetriesBelow(9),
        act: NavAct::Tap { pos: rel("lb", 217, -119) }, to: "ep_intro", settle_ms: 1500,
    },
    Transition {
        from: "ep_intro", when: Cond::RetriesBelow(12),
        act: NavAct::Tap { pos: rel("lb", 217, -119) }, to: "ep_intro", settle_ms: 1500,
    },
    Transition {
        from: "ep_intro", when: Cond::RetriesBelow(15),
        act: NavAct::Tap { pos: rel("lb", 217, -119) }, to: "ep_intro", settle_ms: 1500,
    },
    Transition {
        from: "ep_intro", when: Cond::RetriesBelow(18),
        act: NavAct::Tap { pos: rel("lb", 217, -119) }, to: "ep_intro", settle_ms: 1500,
    },
    Transition {
        from: "ep_intro", when: Cond::Always,
        act: NavAct::Tap { pos: rel("lb", 217, -119) }, to: "ep_intro", settle_ms: 1500,
    },
    // EP01 章节介绍页 → 前往章节 → EP01 地图
    // （2026-09-13 实测按钮中心 (2380,1040)，与旧测值差 20px 内，按新值取整）
    Transition {
        from: "ep01_intro", when: Cond::Always,
        act: NavAct::Tap { pos: rel("rb", -226, -148) }, to: "ep01_map", settle_ms: 3500,
    },
    // EP01 地图 → 关卡 1-7。
    // 改用素材定位（TapTpl）：写死坐标实测漂过 215px（地图平移态），x/y 只是
    // 先验中心，真落点由匹配给出；素材未采集时引擎会拒绝盲点（有帧才点）。
    Transition {
        from: "ep01_map", when: Cond::Always,
        act: NavAct::TapTpl { name: "t_stage_1_7_node", x: 1430, y: 375 }, to: "stage_detail", settle_ms: 3000,
    },
    // ---- 游戏内置「连续作战」的批次设置阶梯（仅 batch > 1 时参与）----
    //
    // 交互实测（docs/device/real-device-debug-2026-09-11.md §12）：关卡详情页右下的
    // `↻ ×N` 控件点开是纵向滚轮，**高亮行固定在 y≈670（基准像素）、行距 88、列 x=2160**，
    // 上方依次是 N+1..N+3；拖动有惯性但**拖到端部会饱和**，而"点高亮行上方第 k 行"
    // 精确 +k。于是选 N 的做法是：开列表 → 大幅上拖饱和到 ×1 → 视需要点 1~3 次 → 关列表。
    //
    // 三段式（每段对应"当前选中值"不同，可用行位都是 582/494/406 = 上方 1/2/3 行）：
    //   第 1 段从 ×1 出发可达 ×2/×3/×4；第 2 段从 ×4 出发可达 ×5/×6/×7；
    //   第 3 段从 ×7 出发可达 ×8/×9/×10。每段内**降序门控**（先试最大的），
    //   于是 2..=10 都能精确命中，且最多 3 次点击、关闭档位固定在第 4 档。
    // 每档的 retries 上界不同（1/2/3/4），保证按序只发一次：retries 由"发出动作后
    // settle 窗口过了仍停在本屏"驱动，阶梯每发一档就前进一档。
    //
    // 实测待补：**代理指挥必须已勾选**（批量依赖它）。这里不去点它——勾选框状态在没有
    // OCR 时读不到，盲点可能把它关掉。上机前请在游戏里确认。
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(1), Cond::BatchAbove(1)]),
        act: NavAct::Tap { pos: rel("rb", -407, -180) }, to: "stage_detail", settle_ms: 700,
    },
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(2), Cond::BatchAbove(1)]),
        act: NavAct::Swipe { from: rel("rt", -407, 549), to: rel("rt", -407, 123), ms: 400 },
        to: "stage_detail", settle_ms: 700,
    },
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(3), Cond::BatchAbove(3)]),
        act: NavAct::Tap { pos: rel("rt", -407, 333) }, to: "stage_detail", settle_ms: 700,
    },
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(3), Cond::BatchAbove(2)]),
        act: NavAct::Tap { pos: rel("rt", -407, 405) }, to: "stage_detail", settle_ms: 700,
    },
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(3), Cond::BatchAbove(1)]),
        act: NavAct::Tap { pos: rel("rt", -407, 477) }, to: "stage_detail", settle_ms: 700,
    },
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(4), Cond::BatchAbove(6)]),
        act: NavAct::Tap { pos: rel("rt", -407, 333) }, to: "stage_detail", settle_ms: 700,
    },
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(4), Cond::BatchAbove(5)]),
        act: NavAct::Tap { pos: rel("rt", -407, 405) }, to: "stage_detail", settle_ms: 700,
    },
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(4), Cond::BatchAbove(4)]),
        act: NavAct::Tap { pos: rel("rt", -407, 477) }, to: "stage_detail", settle_ms: 700,
    },
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(5), Cond::BatchAbove(9)]),
        act: NavAct::Tap { pos: rel("rt", -407, 333) }, to: "stage_detail", settle_ms: 700,
    },
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(5), Cond::BatchAbove(8)]),
        act: NavAct::Tap { pos: rel("rt", -407, 405) }, to: "stage_detail", settle_ms: 700,
    },
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(5), Cond::BatchAbove(7)]),
        act: NavAct::Tap { pos: rel("rt", -407, 477) }, to: "stage_detail", settle_ms: 700,
    },
    // 关列表：阶梯在哪一档结束取决于 batch（第 1/2/3 段的末尾分别是 retries 3/4/5），
    // 所以关闭行也要**分成三档**、每档窗口只覆盖一种结束位置——否则它会在自己的
    // 窗口内连发，而同一行连发就是"同一条边卡住"，会被守卫升级成 FAIL_SAFE（踩过）。
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(4), Cond::BatchAbove(1)]),
        act: NavAct::Tap { pos: rel("lt", 574, 250) }, to: "stage_detail", settle_ms: 700,
    },
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(5), Cond::BatchAbove(4)]),
        act: NavAct::Tap { pos: rel("lt", 574, 250) }, to: "stage_detail", settle_ms: 700,
    },
    Transition {
        from: "stage_detail", when: Cond::All(&[Cond::RetriesBelow(6), Cond::BatchAbove(7)]),
        act: NavAct::Tap { pos: rel("lt", 574, 250) }, to: "stage_detail", settle_ms: 700,
    },
    Transition {
        from: "stage_detail", when: Cond::SanityAtLeast(6),
        act: NavAct::Tap { pos: rel("rb", -158, -108) }, to: "squad", settle_ms: 4000,
    },
    // 编队 → 开战。橙色「开始行动 / OPERATION START」按钮用素材定位
    // （t_squad_start，实测分离带 0.748——全库最稳的目标），落点由匹配给出。
    Transition {
        from: "squad", when: Cond::Always,
        act: NavAct::TapTpl { name: "t_squad_start", x: 2120, y: 884 }, to: "battle", settle_ms: 4000,
    },
];

// ---------- 2.5 任务声明（核心零任务词汇：阶段语义全部来自数据） ----------

/// 任务声明：阶段触发屏 / 退出连点位 / 完成屏 / 预算闸全部是数据，
/// 解释器（FarmFSM 壳）不含任何具体任务词汇——加任务 = 加一份声明。
/// 屏幕名来自指纹库（T1），坐标为 NAV 基准像素（docs/device/battleflow-1-7.md）。
pub struct TaskDef {
    pub name: &'static str,
    pub nav: &'static [Transition],
    /// 进入即等待阶段（战斗）：只等声明屏离开或超时，降帧到 IDLE
    pub wait_screens: &'static [&'static str],
    /// 进入即退出阶段（结算/掉落/多页领取）：连点 [dismiss_tap] 直到 done
    pub dismiss_screens: &'static [&'static str],
    /// 退出连点目标：结算页中央附近（界面框体，故用锚定写法，跨宽高比稳定）
    pub dismiss_tap: Pos,
    /// 一轮完成的到达屏（回到导航）
    pub done_screens: &'static [&'static str],
    /// 到达即「整轮完成」的屏，**不依赖结算/等待阶段**。
    ///
    /// 为什么需要单独一个字段：`done_screens` 的"一轮完成"目前只在退出阶段
    /// （结算连点后回到地图）被判定——那是"打一局"形状的产物。没有战斗/结算
    /// 形状的任务（招募：看标签→选→确认，一次就是一轮）永远不会进入退出阶段，
    /// 于是轮数永不增长、永远到不了 Done。写第二个任务形状的测试时立刻暴露了这点。
    ///
    /// 农场任务留空（轮数仍由结算路径计），因此对现有行为零影响。
    pub complete_screens: &'static [&'static str],
    /// 预算止付闸：到达这些屏且计数不足 → 收工（开战前最后闸口）
    pub budget_gates: &'static [&'static str],
}

/// 1-7 刷理智任务（旧版模板路径兼容保留）。
pub static FARM_1_7: TaskDef = TaskDef {
    name: "farm_1_7",
    nav: NAV_1_7,
    wait_screens: &["battle"],
    dismiss_screens: &["settlement"],
    dismiss_tap: rel("c", -23, 0),
    done_screens: &["ep01_map", "home"],
    budget_gates: &["stage_detail", "squad"],
    // 留空：农场的轮数仍由"结算后回到地图"计（见 complete_screens 的说明）
    complete_screens: &[],
};

/// 「续刷上次作战」转移表（MowerUIEncoder v1.1 规范屏名 + Unity CanvasScaler 实测标定锚点）。
///
/// 为什么选「前往上一次作战」作为主线默认刷图任务：
/// - 零 `.tgt` 模板依赖、零关卡地图节点偏移问题，适用于任意主线/活动/资源本；
/// - 全部点击位均经 4:3 / 16:9 / 20:9 / 21:9 / 真机 2656×1220 五档宽高比核验命中按钮中心；
/// - 理智扣费由 `budget_gates` 按 `config.cost_per_round` 动态把关，不写死 1-7 的 6 理智。
pub static NAV_LAST_STAGE: &[Transition] = &[
    // 主页 → 终端
    Transition {
        from: "home", when: Cond::Always,
        act: NavAct::Tap { pos: rel("rt", -400, 330) }, to: "terminal", settle_ms: 2500,
    },
    // 终端 → 右下「前往上一次作战」（居中偏右锚定，跨宽高比稳定）
    Transition {
        from: "terminal", when: Cond::Always,
        act: NavAct::Tap { pos: rel("cb", 656, -199) }, to: "stage_detail", settle_ms: 3000,
    },
    // 若落在子地图或子终端页（抽屉已关闭），用系统返回键退回终端再走「前往上一次作战」
    Transition {
        from: "stage_map", when: Cond::Always,
        act: NavAct::Back, to: "terminal", settle_ms: 2500,
    },
    Transition {
        from: "chapter_cover", when: Cond::Always,
        act: NavAct::Back, to: "terminal_main_theme", settle_ms: 2000,
    },
    Transition {
        from: "terminal_main_theme", when: Cond::Always,
        act: NavAct::Back, to: "terminal", settle_ms: 2000,
    },
    Transition {
        from: "terminal_resources", when: Cond::Always,
        act: NavAct::Back, to: "terminal", settle_ms: 2000,
    },
    Transition {
        from: "terminal_side_story", when: Cond::Always,
        act: NavAct::Back, to: "terminal", settle_ms: 2000,
    },
    Transition {
        from: "terminal_permanent", when: Cond::Always,
        act: NavAct::Back, to: "terminal", settle_ms: 2000,
    },
    Transition {
        from: "terminal_routine", when: Cond::Always,
        act: NavAct::Back, to: "terminal", settle_ms: 2000,
    },
    // 关卡详情抽屉 → 蓝色「开始行动」
    Transition {
        from: "stage_detail", when: Cond::Always,
        act: NavAct::Tap { pos: rel("rb", -194, -86) }, to: "squad_prebattle", settle_ms: 3500,
    },
    // 编队确认 → 橙色「开始行动」（居中锚定，零模板依赖）
    Transition {
        from: "squad_prebattle", when: Cond::Always,
        act: NavAct::Tap { pos: rel("cc", 644, 203) }, to: "battle_running", settle_ms: 4000,
    },
];

/// 「续刷上次作战」任务（MowerUIEncoder v1.1 主线默认任务）。
pub static FARM_LAST_STAGE: TaskDef = TaskDef {
    name: "farm_last_stage",
    nav: NAV_LAST_STAGE,
    wait_screens: &["battle_running"],
    dismiss_screens: &["battle_result_win"],
    dismiss_tap: rel("ct", 0, 180),
    done_screens: &["stage_detail", "stage_map", "home"],
    budget_gates: &["stage_detail", "squad_prebattle", "sanity_refill_potion"],
    complete_screens: &[],
};

/// 任务注册表：UniFFI 按 id 选取；未注册任务拒绝启动（宁停不乱点）。
pub fn task_def(id: &str) -> Option<&'static TaskDef> {
    match id {
        "farm_1_7" => Some(&FARM_1_7),
        "farm_last_stage" => Some(&FARM_LAST_STAGE),
        _ => None,
    }
}

// ---------- 3. 路由器抽象（实验分支：静态表与 Lua 脚本共享同一契约） ----------

/// 一条路由决策：动作 + 预期屏 + 转场稳定窗口（路由表行的运行期投影）。
#[derive(Clone, Debug, PartialEq)]
pub struct RouteOut {
    pub act: RouteAct,
    /// 预期到达屏（诊断与边核验用）
    pub to: String,
    pub settle_ms: u64,
    /// **边的身份**（静态表 = 行序号；脚本路由没有稳定标识 → None）。
    ///
    /// 为什么需要：先前靠 (from,to,settle) 结构指纹判"同一条边"，于是任何
    /// "同一屏、同样动作、连发多次"的阶梯（批次设置、轮播归位）都会被错判成
    /// "卡住"并升级 FAIL_SAFE——实测批次阶梯第 3 档就炸。行为上它们确实是不同的
    /// 边（不同档位），只是动作恰好相同；所以身份必须显式，而不是从时长推断。
    /// 脚本侧拿不到行号，故回退结构指纹（并接受该限制，见 ADR-0003 增补）。
    pub edge: Option<u32>,
}

/// 路由行动作：直接动作，或待现场解算的模板定位点击（ADR-0003 定位器管线）。
#[derive(Clone, Debug, PartialEq)]
pub enum RouteAct {
    Act(Action),
    /// 点「语义目标」而非坐标：name = 模板名，prior = 归一化先验中心
    /// （区域由安全壳按先验 ± 模板尺寸×3 推导）。未命中按守卫失败处理，
    /// **绝不回退盲点先验**——盲点正是定位器要消灭的东西。
    TapTpl { name: String, prior: (f64, f64) },
}

/// 路由器：把「屏幕 + 上下文」翻译为路由行。
/// 静态表（默认）与 Lua 脚本（实验分支）实现同一契约，FSM 壳对来源无感。
pub trait Router: Send {
    /// None = 该屏无可用转移（守卫未满足/未知屏外）。Err = 脚本层故障（计错 → FAIL_SAFE）。
    fn route(&mut self, screen: Option<&str>, ctx: &Ctx) -> Result<Option<RouteOut>, String>;
}

/// 静态边表路由：导航图取自任务声明（默认实现，行为与此前逐位一致）。
pub struct StaticRouter {
    nav: &'static [Transition],
}

impl StaticRouter {
    pub fn new(def: &'static TaskDef) -> Self {
        StaticRouter { nav: def.nav }
    }
}

impl Router for StaticRouter {
    fn route(&mut self, screen: Option<&str>, ctx: &Ctx) -> Result<Option<RouteOut>, String> {
        let Some(s) = screen else { return Ok(None) };
        Ok(self
            .nav
            .iter()
            .enumerate()
            .find(|(_, tr)| tr.from == s && tr.when.eval(ctx))
            .map(|(i, tr)| RouteOut {
                act: tr.act.route_act(ctx.frame),
                to: tr.to.to_string(),
                settle_ms: tr.settle_ms,
                // 行序号即身份：静态表在编译期固定，天然稳定
                edge: Some(i as u32),
            }))
    }
}

#[derive(uniffi::Record, Clone, Debug)]
pub struct FarmConfig {
    /// 每轮资源消耗（1-7 = 6 理智；任务包语义：理智/次数/招募位均为计数器）
    pub cost_per_round: u32,
    /// 最大轮数（M3 验收：10 轮无人值守）
    pub max_rounds: u32,
    /// 等待阶段超时（代理 1-7 实测 ~2min，留裕量）
    pub wait_timeout_ms: u64,
    /// 资源不足弹窗是否允许代充（宁停不乱点：默认 false）
    pub allow_refill: bool,
    /// 初始计数（入场校准值；None = 无预算限制，仅按轮数）
    pub initial_count: Option<u32>,
    /// 每步重发上限，超过改用返回键
    pub step_retry_limit: u32,
    /// 游戏内置「连续作战」的批次次数（1 = 不用批量，走逐轮老路径）。
    ///
    /// 语义是"**一批 = N 轮**"：游戏内部连打，我们只在开打时扣 N 轮资源、
    /// 在收尾时记 N 轮，中途不干预（实测批内各场之间不需要操作）。
    /// 实际批次会按理智可负担轮数收敛（见 FarmFSM::batch），避免打到一半卡住。
    pub batch_size: u32,
}

impl Default for FarmConfig {
    fn default() -> Self {
        FarmConfig {
            cost_per_round: 6,
            max_rounds: 10,
            wait_timeout_ms: 240_000,
            allow_refill: false,
            initial_count: None,
            step_retry_limit: 2,
            batch_size: 1,
        }
    }
}

/// 帧率模式（plan §3.5）：本 FSM 用两档——导航/交互 LOW，战斗等待/收工 IDLE。
#[derive(uniffi::Enum, Clone, Copy, Debug, PartialEq)]
pub enum FrameRateMode {
    Low,
    Idle,
}

impl FrameRateMode {
    /// 建议节流间隔（毫秒）。Kotlin 按此节流并可据此下发 setFrameRate hint。
    pub fn interval_ms(self) -> u64 {
        match self {
            FrameRateMode::Low => 250,
            FrameRateMode::Idle => 1000,
        }
    }
}

/// T1/T0 观测输入。
#[derive(Clone, Copy, Debug)]
pub struct Obs<'a> {
    /// T1 屏幕身份（None = 未知屏/UNKNOWN）
    pub screen: Option<&'a str>,
    /// 本帧是否相对上一帧有显著变化（T0）
    pub changed: bool,
    pub now_ms: u64,
}

/// 结算页连点最小间隔（掉落摘要多页需要连点，但不能以帧率狂点）
const DISMISS_TAP_INTERVAL_MS: u64 = 1_500;
/// 结算退出超时：从**进入结算**起算（多页摘要 + 升级弹窗的裕量）
const DISMISS_TIMEOUT_MS: u64 = 90_000;
/// 战斗等待期异常屏返回键最小间隔（严禁以帧率狂发 Back）
const WAIT_BACK_INTERVAL_MS: u64 = 4_000;
/// 过渡加载态（Head B `is_loading_trans >= 0.5`）最大等待上限，防止断线转圈无限死等
const LOADING_TIMEOUT_MS: u64 = 45_000;

#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub action: Action,
    /// 状态说明（诊断/日志用）
    pub note: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    Nav,
    Wait,
    Dismiss,
    Done,
    FailSafe,
}

/// 任务 FSM 壳。`on_obs` 每帧调用一次（LOW 节流下 ~4fps）。
/// 壳内零任务词汇：阶段触发屏 / 退出连点 / 完成屏 / 预算闸全部查 [TaskDef]。
pub struct FarmFSM {
    pub config: FarmConfig,
    def: &'static TaskDef,
    phase: Phase,
    round: u32,
    count: Option<i64>,
    wait_since_ms: u64,
    dismiss_since_ms: u64,
    unknown_since_ms: Option<u64>,
    loading_since_ms: Option<u64>,
    /// 本次未知屏事件里已用掉的降级档数（0..=3）。每档**只发一次**动作，
    /// 否则每帧重发会让阶梯退化成连点器（真机实测 8s 打了 30+ 次）。
    ladder_issued: u32,
    /// 路由器来源（静态表 / Lua 脚本，实验分支可注入）
    router: Box<dyn Router>,
    /// 上一次发出的转移边（核验窗口与重试计数的依据；按 from/to/settle 指纹判同）
    last_edge: Option<LastEdge>,
    /// 本屏连续未推进次数（RetriesBelow 守卫的输入）
    retries: u32,
    /// 同一条边连续重发次数（超过 step_retry_limit → FAIL_SAFE）
    issued_same_edge: u32,
    /// 路由器连续故障次数（脚本异常 → 计错，超过上限 FAIL_SAFE）
    router_errors: u32,
    last_issued_ms: u64,
    /// 当帧尺寸（[Pos::Rel] 解算锚点用）。默认 NAV 基准，on_frame 每帧更新。
    frame: (u32, u32),
    /// 停机原因（进入 Done/FailSafe 时写入；未停机为 None）。类型化是为了让
    /// 面板与日志能指向下一步动作，而不是只说"停机了"。
    stop_reason: Option<StopReason>,
}

/// 上一次发出的转移边。Lua 路由没有静态标识，统一按 (from, to, settle) 指纹
/// 判「同一条边」——对静态表语义等价（同表内指纹碰撞只在 act 完全相同的
/// 连续自环边间发生，那种场景本就属于应升级的重发）。
#[derive(Clone, Debug, PartialEq)]
struct LastEdge {
    from: String,
    to: String,
    settle_ms: u64,
    /// 见 [RouteOut::edge]：静态表带行序号，脚本路由为 None（回退结构指纹）。
    edge: Option<u32>,
}

impl FarmFSM {
    pub fn new(def: &'static TaskDef, config: FarmConfig, now_ms: u64) -> Self {
        FarmFSM::with_router(def, config, now_ms, Box::new(StaticRouter::new(def)))
    }

    pub fn with_router(
        def: &'static TaskDef,
        config: FarmConfig,
        now_ms: u64,
        router: Box<dyn Router>,
    ) -> Self {
        let count = config.initial_count.map(|s| s as i64);
        FarmFSM {
            config,
            def,
            phase: Phase::Nav,
            round: 0,
            count,
            router,
            wait_since_ms: now_ms,
            dismiss_since_ms: now_ms,
            unknown_since_ms: None,
            loading_since_ms: None,
            ladder_issued: 0,
            last_edge: None,
            retries: 0,
            issued_same_edge: 0,
            router_errors: 0,
            last_issued_ms: now_ms,
            frame: (NAV_BASE_W, NAV_BASE_H),
            stop_reason: None,
        }
    }

    pub fn phase_name(&self) -> &'static str {
        match self.phase {
            Phase::Nav => "nav",
            Phase::Wait => "wait",
            Phase::Dismiss => "dismiss",
            Phase::Done => "done",
            Phase::FailSafe => "failsafe",
        }
    }

    pub fn rounds_done(&self) -> u32 {
        self.round
    }

    /// 停机原因（未停机为 None）。面板/日志据此给出可操作的下一步。
    pub fn stop_reason(&self) -> Option<StopReason> {
        self.stop_reason
    }

    /// 面向人的停机提示（None = 还在跑）。
    pub fn stop_hint(&self) -> Option<String> {
        self.stop_reason.map(|r| r.hint().to_string())
    }

    /// 上一步期望到达的屏（没有则为 None）。
    ///
    /// 感知层用它做"期望屏优先判定"：先验证上一步是否真的落地，命中就不必全局扫描——
    /// 既省算力，也把误判面收窄到"期望 vs 其它"这一层。
    pub fn expected_screen(&self) -> Option<&str> {
        self.last_edge.as_ref().map(|e| e.to.as_str())
    }

    /// 当前阶段的帧率档位（plan §3.5/§7.4：转移即下发帧率模式）。
    pub fn frame_rate_mode(&self) -> FrameRateMode {
        match self.phase {
            Phase::Nav | Phase::Dismiss => FrameRateMode::Low,
            Phase::Wait | Phase::Done | Phase::FailSafe => FrameRateMode::Idle,
        }
    }

    pub fn count_estimate(&self) -> Option<i64> {
        self.count
    }

    fn budget_ok(&self) -> bool {
        // 闸口按**一次批次**的消耗算：批量模式下要能负担得起整批，
        // 否则会出现"打到一半没理智"的中间态（那是最难恢复的状态）。
        let need = self.config.cost_per_round as i64 * self.batch() as i64;
        match self.count {
            Some(s) => s >= need,
            None => true,
        }
    }

    /// 本批次实际要打的轮数（22651）。
    ///
    /// 批量模式（`config.batch_size > 1`）下取"设定值"与"理智负担得起的轮数"的较小者：
    /// 理智只够 4 轮就不设 10，免得打到一半卡住；不足则退回逐轮（=1）。
    /// 单轮模式（默认）恒为 1，行为与改造前完全一致。
    pub fn batch(&self) -> u32 {
        let want = self.config.batch_size;
        if want <= 1 {
            return 1;
        }
        match self.count {
            Some(s) => {
                let afford = (s / self.config.cost_per_round as i64).max(0) as u32;
                want.min(afford).max(1)
            }
            None => want,
        }
    }

    /// 每帧推进。FSM 只在有新观测时被调用；动作发出后进入等待核验窗口。
    pub fn on_obs(&mut self, obs: Obs, now_ms: u64) -> Decision {
        self.on_obs_view_fields(obs, now_ms, None, &[])
    }

    /// 同 [on_obs]，附本帧感知面（TapTpl 定位解算需要；纯逻辑测试传 None）。
    pub fn on_obs_view(
        &mut self,
        obs: Obs,
        now_ms: u64,
        view: Option<&crate::percept::PerceptView>,
    ) -> Decision {
        self.on_obs_view_fields(obs, now_ms, view, &[])
    }

    /// 带「感知内容字段」的观测入口：内容依赖型任务（招募选标签等）走这里。
    /// 字段由感知层填，决策层只在封闭枚举上比较（见 [Cond::FieldContains]）。
    pub fn on_obs_view_fields(
        &mut self,
        obs: Obs,
        now_ms: u64,
        view: Option<&crate::percept::PerceptView>,
        fields: &[String],
    ) -> Decision {
        self.on_obs_checked(obs, now_ms, false, view, fields)
    }

    /// 带正交高危信号的观测入口（ADR-0005：任一阶段命中 danger_* 或 Head B 高危即无条件停机）。
    pub fn on_obs_checked(
        &mut self,
        obs: Obs,
        now_ms: u64,
        is_danger: bool,
        view: Option<&crate::percept::PerceptView>,
        fields: &[String],
    ) -> Decision {
        if self.phase != Phase::Done
            && self.phase != Phase::FailSafe
            && (is_danger || obs.screen.is_some_and(|s| s.starts_with("danger_")))
        {
            self.stop_reason = Some(StopReason::DangerScreen);
            self.phase = Phase::FailSafe;
            return Decision {
                action: Action::PauseCapture,
                note: format!(
                    "高危拦截({}) → FAIL_SAFE（宁停不乱点）",
                    obs.screen.unwrap_or("danger_flag")
                ),
            };
        }
        // 理智恢复弹窗（理智药）：未开启代充时直接正常收工，绝不尝试点确认或当未知屏乱按返回
        if self.phase != Phase::Done
            && self.phase != Phase::FailSafe
            && obs.screen == Some("sanity_refill_potion")
            && !self.config.allow_refill
        {
            self.stop_reason = Some(StopReason::BudgetExhausted);
            self.phase = Phase::Done;
            return Decision {
                action: Action::DoNothing,
                note: "检测到理智恢复弹窗且未开启代充 → 正常收工".into(),
            };
        }
        // 代理指挥失误弹窗或战斗失败：立即 FAIL_SAFE 停机，绝不猜测重打
        if self.phase != Phase::Done
            && self.phase != Phase::FailSafe
            && matches!(
                obs.screen,
                Some("battle_proxy_mistake_dialog" | "battle_result_fail")
            )
        {
            self.stop_reason = Some(StopReason::BattleFailed);
            self.phase = Phase::FailSafe;
            return Decision {
                action: Action::PauseCapture,
                note: format!(
                    "代理失误/作战失败({}) → FAIL_SAFE（宁停不乱点）",
                    obs.screen.unwrap_or("battle_fail")
                ),
            };
        }
        match self.phase {
            Phase::Done => Decision {
                action: Action::DoNothing,
                note: format!("done: {} rounds", self.round),
            },
            Phase::FailSafe => Decision {
                action: Action::PauseCapture,
                note: "failsafe: 需要人工介入（plan §7.4）".into(),
            },
            Phase::Wait => self.on_wait(obs, now_ms),
            Phase::Dismiss => self.on_dismiss(obs, now_ms),
            Phase::Nav => self.on_nav(obs, now_ms, view, fields),
        }
    }

    /// 状态驱动导航：按当前识别屏查边表决定动作。
    /// 无论从哪来、被什么打断，只要认出屏幕就能续推（天然可恢复）。
    fn on_nav(
        &mut self,
        obs: Obs,
        now_ms: u64,
        view: Option<&crate::percept::PerceptView>,
        fields: &[String],
    ) -> Decision {
        // 预算闸：到达声明屏且计数不足 → 收工（多闸防漏——单闸失败后
        // 守卫不满足会落入「无可用转移」死等，永远到不了收工）
        if obs.screen.map(|s| self.def.budget_gates.contains(&s)).unwrap_or(false)
            && !self.budget_ok()
        {
            self.stop_reason = Some(StopReason::BudgetExhausted);
            self.phase = Phase::Done;
            return Decision {
                action: Action::DoNothing,
                note: format!("预算不足（剩 {:?} < {}），收工", self.count, self.config.cost_per_round),
            };
        }

        // 「到达即完成」的屏：不依赖结算/等待阶段，直接计一轮（无战斗形状的任务靠它收工）
        if let Some(s) = obs.screen {
            if self.def.complete_screens.contains(&s) {
                self.round += self.batch();
                self.retries = 0;
                self.last_edge = None;
                self.issued_same_edge = 0;
                if self.round >= self.config.max_rounds {
                    self.phase = Phase::Done;
                    self.stop_reason = Some(StopReason::RoundsDone);
                    return Decision {
                        action: Action::DoNothing,
                        note: format!("完成 {} 轮（验收 {}）", self.round, self.config.max_rounds),
                    };
                }
                return Decision {
                    action: Action::DoNothing,
                    note: format!("第 {} 轮完成，继续", self.round),
                };
            }
        }

        let Some(screen) = obs.screen else {
            let since = *self.unknown_since_ms.get_or_insert(now_ms);
            let elapsed = now_ms.saturating_sub(since);
            if elapsed < 8_000 {
                return Decision { action: Action::Wait { ms: 500 }, note: "未知屏观察中".into() };
            }
            if elapsed > 24_000 {
                self.stop_reason = Some(StopReason::UnknownScreen);
                self.phase = Phase::FailSafe;
                return Decision { action: Action::PauseCapture, note: "未知屏超 24s → FAIL_SAFE（宁停不乱点）".into() };
            }
            // 安全降级阶梯：严禁对未知画面盲点固定坐标（付费/注销弹窗风险）；
            // 仅在 8s / 16s 各试探一次系统返回键，仍未恢复则超 24s 停机。
            const LADDER_STEP_MS: u64 = 8_000;
            let rung = ((elapsed - 8_000) / LADDER_STEP_MS).min(1) as u32;
            if self.ladder_issued > rung {
                return Decision {
                    action: Action::Wait { ms: 500 },
                    note: "未知屏返回试探观察中".into(),
                };
            }
            self.ladder_issued += 1;
            self.last_issued_ms = now_ms;
            return Decision {
                action: Action::Back,
                note: format!("未知屏 → 返回键试探 ({}/2)", self.ladder_issued),
            };
        };

        self.unknown_since_ms = None;
        self.ladder_issued = 0;

        if self.def.wait_screens.contains(&screen) {
            self.phase = Phase::Wait;
            self.wait_since_ms = now_ms;
            self.spend_round();
            self.last_edge = None;
            self.retries = 0;
            self.issued_same_edge = 0;
            return Decision { action: Action::Wait { ms: 2000 }, note: "战斗开始".into() };
        }
        if self.def.dismiss_screens.contains(&screen) {
            self.phase = Phase::Dismiss;
            self.dismiss_since_ms = now_ms;
            self.last_issued_ms = now_ms; // 首击即起算节流窗口
            return Decision { action: self.dismiss_action(), note: "进入结算".into() };
        }

        // 上一步的核验窗口：settle 内等转场；窗口过了仍停在出发屏（或自环边
        // 停留原地）→ 计一次未推进，守卫随之换下一条边（轮播归位即此原理）
        if let Some(edge) = self.last_edge.clone() {
            if now_ms.saturating_sub(self.last_issued_ms) < edge.settle_ms {
                return Decision { action: Action::Wait { ms: 300 }, note: "转场中".into() };
            }
            if edge.from != edge.to {
                if screen == edge.to.as_str() {
                    self.retries = 0;
                    self.last_edge = None;
                } else if screen == edge.from.as_str() {
                    self.retries += 1;
                } else {
                    self.retries = 0;
                    self.last_edge = None;
                }
            } else if screen == edge.from.as_str() {
                self.retries += 1;
            } else {
                self.retries = 0;
                self.last_edge = None;
            }
        }

        // 查路由：同 from 多条边按声明顺序取首个守卫满足者（路由表语义；
        // Lua 实验分支替换此入口，安全壳不变）
        let ctx = Ctx {
            screen: obs.screen,
            sanity: self.count,
            round: self.round,
            retries: self.retries,
            fields,
            batch: self.batch(),
            frame: self.frame,
        };
        let matched = self.router.route(obs.screen, &ctx);

        match matched {
            Ok(Some(out)) => {
                self.router_errors = 0;
                // TapTpl 现场解算（ADR-0004）：目标命中 → 点解算位置；
                // 未命中 → 本帧不动作（不盲点先验），等同守卫失败，由未推进机制自然升级。
                // 原因里带类型化 Miss，日志能说清"为什么不敢点"。
                let resolved = match out.act {
                    RouteAct::Act(a) => Ok(a),
                    RouteAct::TapTpl { name, prior } => match view {
                        None => Err(format!("tap_tpl {name}: 本帧无感知面")),
                        Some(v) => v
                            .resolve_named(&name, Some(prior))
                            .map(|(x, y)| Action::Tap { x, y }),
                    },
                };
                let action = match resolved {
                    Ok(a) => a,
                    Err(e) => return Decision { action: Action::Wait { ms: 500 }, note: e },
                };
                // 同一条边重发多次仍无进展 → 升级 FAIL_SAFE（宁停不乱点；
                // 轮播序列的每条边只发一次，不受此限制）
                // 边身份：两侧都有显式身份（静态表）就按身份比；只要有一侧没有
                // （脚本路由），回退到 (from,to,settle) 结构指纹。
                let same = self
                    .last_edge
                    .as_ref()
                    .map(|e| match (e.edge, out.edge) {
                        (Some(a), Some(b)) => a == b,
                        _ => e.to == out.to && e.settle_ms == out.settle_ms && e.from == screen,
                    })
                    .unwrap_or(false);
                if same {
                    self.issued_same_edge += 1;
                    if self.issued_same_edge > self.config.step_retry_limit {
            self.stop_reason = Some(StopReason::StepStuck);
                        self.phase = Phase::FailSafe;
                        return Decision {
                            action: Action::PauseCapture,
                            note: format!(
                                "{screen} 步骤重发 {} 次无进展 → FAIL_SAFE",
                                self.issued_same_edge
                            ),
                        };
                    }
                } else {
                    self.issued_same_edge = 0;
                }
                self.last_issued_ms = now_ms;
                self.last_edge = Some(LastEdge {
                    from: screen.to_string(),
                    to: out.to.clone(),
                    settle_ms: out.settle_ms,
                    edge: out.edge,
                });
                Decision { action, note: format!("{screen} → {}", out.to) }
            }
            Ok(None) => Decision {
                action: Action::Wait { ms: 500 },
                note: format!("{screen} 无可用转移（守卫未满足）"),
            },
            Err(e) => {
                self.router_errors += 1;
                if self.router_errors >= 3 {
            self.stop_reason = Some(StopReason::RouterError);
                    self.phase = Phase::FailSafe;
                    Decision {
                        action: Action::PauseCapture,
                        note: format!("路由连续故障 {} 次（{e}）→ FAIL_SAFE", self.router_errors),
                    }
                } else {
                    Decision { action: Action::Wait { ms: 500 }, note: format!("路由故障暂等：{e}") }
                }
            }
        }
    }

    fn on_wait(&mut self, obs: Obs, now_ms: u64) -> Decision {
        // 资源回复弹窗策略：允许且识别到 refill 屏 → 点确认由 T2 负责（M4）；
        // 不允许则按未知屏返回键处理（宁停不乱点）。
        match obs.screen {
            Some(s) if self.def.dismiss_screens.contains(&s) => {
                self.phase = Phase::Dismiss;
                self.dismiss_since_ms = now_ms;
                self.last_issued_ms = now_ms; // 首击即起算节流窗口
                return Decision {
                    action: self.dismiss_action(),
                    note: "战斗胜利 → 关闭结算".into(),
                };
            }
            Some(s) if self.def.wait_screens.contains(&s) => {}
            None => {}
            Some(other) => {
                // 等待阶段出现的其他已知屏：弹窗或意外跳转；按 4s 节流发返回键，超 20s 停机
                if !self.config.allow_refill {
                    let since = *self.unknown_since_ms.get_or_insert(now_ms);
                    if now_ms.saturating_sub(since) > 20_000 {
                        self.stop_reason = Some(StopReason::UnknownScreen);
                        self.phase = Phase::FailSafe;
                        return Decision {
                            action: Action::PauseCapture,
                            note: format!("战斗中异常屏 {} 超 20s → FAIL_SAFE", other),
                        };
                    }
                    if now_ms.saturating_sub(self.last_issued_ms) < WAIT_BACK_INTERVAL_MS {
                        return Decision {
                            action: Action::Wait { ms: 500 },
                            note: format!("战斗中异常屏 {} 返回节流中", other),
                        };
                    }
                    self.last_issued_ms = now_ms;
                    return Decision { action: Action::Back, note: "战斗中弹窗 → 返回键".into() };
                }
            }
        }
        if now_ms.saturating_sub(self.wait_since_ms) > self.config.wait_timeout_ms {
            self.stop_reason = Some(StopReason::BattleTimeout);
            self.phase = Phase::FailSafe;
            return Decision {
                action: Action::PauseCapture,
                note: "战斗超时 → FAIL_SAFE（宁停不乱点）".into(),
            };
        }
        // 战斗中 T0 静止是正常现象（部署间隔），不做打断
        Decision { action: Action::Wait { ms: 1000 }, note: "战斗进行中".into() }
    }

    fn on_dismiss(&mut self, obs: Obs, now_ms: u64) -> Decision {
        match obs.screen {
            Some(s) if self.def.dismiss_screens.contains(&s) => {
                // 退出页仍在：节流后继续点击关闭（掉落摘要可能多页；
                // 不节流会以帧率连点，真机上等于狂点）
                if now_ms.saturating_sub(self.last_issued_ms) < DISMISS_TAP_INTERVAL_MS {
                    return Decision { action: Action::Wait { ms: 500 }, note: "结算点击节流".into() };
                }
                self.last_issued_ms = now_ms;
                Decision { action: self.dismiss_action(), note: "关闭结算/掉落摘要".into() }
            }
            Some(s) if self.def.done_screens.contains(&s) => {
                // 回到地图/主页：一轮（批量模式下是整批）完成
                self.round += self.batch();
                if self.round >= self.config.max_rounds {
            self.stop_reason = Some(StopReason::RoundsDone);
                    self.phase = Phase::Done;
                    return Decision {
                        action: Action::DoNothing,
                        note: format!("完成 {} 轮（验收 {}）", self.round, self.config.max_rounds),
                    };
                }
                // v0 循环点：回主页从头导航（已验证序列）；地图循环点优化留 M4
                self.phase = Phase::Nav;
                self.retries = 0;
                self.last_edge = None;
                self.issued_same_edge = 0;
                self.last_issued_ms = now_ms;
                return Decision {
                    action: Action::DoNothing,
                    note: format!("第 {} 轮完成，重新导航", self.round),
                };
            }
            Some("reward_popup") | None => {
                // 掉落奖励弹窗或多页结算之间的短暂黑屏：低频继续点；超时基准是**进入退出的时刻**
                // （用等待开始时刻会把整场等待耗时算进退出窗口）
                if now_ms.saturating_sub(self.dismiss_since_ms) > DISMISS_TIMEOUT_MS {
                    self.stop_reason = Some(StopReason::DismissTimeout);
                    self.phase = Phase::FailSafe;
                    return Decision { action: Action::PauseCapture, note: "结算退出超时 → FAIL_SAFE".into() };
                }
                if now_ms.saturating_sub(self.last_issued_ms) < DISMISS_TAP_INTERVAL_MS {
                    return Decision { action: Action::Wait { ms: 500 }, note: "结算点击节流".into() };
                }
                self.last_issued_ms = now_ms;
                Decision { action: self.dismiss_action(), note: "继续点击离开结算".into() }
            }
            Some(unexpected) => {
                // P0 宁停不乱点：结算期间若切入非预期已知屏（如 dialog_confirm / mall_credit_buy_popup），
                // 绝不盲点 dismiss_tap，立即 FAIL_SAFE 停机。
                self.stop_reason = Some(StopReason::UnknownScreen);
                self.phase = Phase::FailSafe;
                Decision {
                    action: Action::PauseCapture,
                    note: format!("结算期出现非预期屏({unexpected}) → FAIL_SAFE（禁止盲点）"),
                }
            }
        }
    }

    /// 记资源账：批量模式下**一次进战斗即扣整批**（游戏内部连打，中途不再经过我们的
    /// 记账点，所以必须一次算清）；单轮模式扣一轮，行为不变。
    /// 注意轮数计数不在这里——"完成"才计轮（见 done_screens / complete_screens），
    /// 资源在"开打"时扣、轮数在"收尾"时加，这是两个不同的记账点。
    fn spend_round(&mut self) {
        let n = self.batch() as i64;
        if let Some(s) = self.count.as_mut() {
            *s = (*s - self.config.cost_per_round as i64 * n).max(0);
        }
    }

    /// 结算连点动作（按当帧尺寸解算锚点）。
    fn dismiss_action(&self) -> Action {
        let (x, y) = self.def.dismiss_tap.resolve(self.frame.0, self.frame.1);
        Action::Tap { x, y }
    }

    /// 感知层填内容字段前的占位：无帧时用 NAV 基准，于是"基准设备上的行为"是默认参照。
    pub fn set_frame_dims(&mut self, w: u32, h: u32) {
        self.frame = (w, h);
    }

    /// OCR 校准入口：外部识别到理智数值时调用（plan §7.2 本地算术跟踪 + 校准）。
    pub fn calibrate_sanity(&mut self, value: u32) {
        self.count = Some(value as i64);
    }

    /// OCR 校准单关理智消耗（在 `stage_detail` 实读 `-6/-18/-21/-36`，不再写死 6）。
    pub fn calibrate_cost(&mut self, cost: u32) {
        if (1..=60).contains(&cost) {
            self.config.cost_per_round = cost;
        }
    }

    /// 处理 Head B 过渡加载态（`is_loading_trans >= 0.5`），带 45s 硬超时上限防止断线死等。
    pub fn on_loading_frame(&mut self, now_ms: u64, raw_state: &str, sim: f32, load_prob: f32, infer_ms: f32) -> Decision {
        if self.phase == Phase::Done {
            return Decision { action: Action::DoNothing, note: format!("done: {} rounds", self.round) };
        }
        if self.phase == Phase::FailSafe {
            return Decision { action: Action::PauseCapture, note: "failsafe: 需要人工介入".into() };
        }
        let since = *self.loading_since_ms.get_or_insert(now_ms);
        if now_ms.saturating_sub(since) > LOADING_TIMEOUT_MS {
            self.stop_reason = Some(StopReason::LoadingTimeout);
            self.phase = Phase::FailSafe;
            return Decision {
                action: Action::PauseCapture,
                note: format!("过渡加载持续超 {}s → FAIL_SAFE（疑似断线/卡死）", LOADING_TIMEOUT_MS / 1000),
            };
        }
        Decision {
            action: Action::Wait { ms: 500 },
            note: format!("过渡加载中 ({raw_state} sim={sim:.2} load={load_prob:.2} {infer_ms:.1}ms)"),
        }
    }

    pub fn clear_loading(&mut self) {
        self.loading_since_ms = None;
    }

    /// 恢复一律重同步（plan 铁律：不对暂停期间的世界做任何假设）。
    /// INTERACTIVE / TARGET_HIDDEN 恢复后调用：时间基线整体平移到 now
    /// （否则暂停前的 wait/dismiss/unknown 计时会让恢复首帧即误判超时）；
    /// 阶段/轮数/计数保留——它们是已完成的事实，不是对世界的假设。
    pub fn resync(&mut self, now_ms: u64) {
        self.unknown_since_ms = None;
        self.loading_since_ms = None;
        self.wait_since_ms = now_ms;
        self.dismiss_since_ms = now_ms;
        self.last_issued_ms = now_ms;
        self.last_edge = None;
        self.retries = 0;
        self.issued_same_edge = 0;
    }
}

// ---------- UniFFI 门面（plan §2 层职责：决策逻辑在 Rust，Kotlin 只做 OS 调用） ----------

/// 停机原因（类型化）。
///
/// 为什么不用一个 `failsafe` 字符串了事：不同原因对应**完全不同的运维动作**——
/// 认不出屏幕要去补素材，点了没反应要去查坐标/按钮，战斗超时多半是阵容或战斗失败。
/// 混成一句"停机"会让人每次从头猜（FGA 的 `ExitReason` 就是这个思路）。
/// `hint()` 给出面向人的一句话，面板与日志直接展示。
#[derive(uniffi::Enum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// 轮数跑满——正常收工
    RoundsDone,
    /// 预算/理智不足——正常收工
    BudgetExhausted,
    /// 认不出屏幕（含战斗中出现的意外屏）
    UnknownScreen,
    /// 动作发出后屏幕无变化：点了没反应
    StepStuck,
    /// 战斗超时（可能战斗失败/阵容不匹配）
    BattleTimeout,
    /// 结算页退不出去（多为多页摘要或点击位置不对）
    DismissTimeout,
    /// 路由层连续故障（脚本或边表有问题）
    RouterError,
    /// 命中高危/付费/账户红线界面（ADR-0005 双头正交硬拦截）
    DangerScreen,
    /// 代理指挥失误或战斗失败（需人工检查队伍/重新录制代理）
    BattleFailed,
    /// 过渡加载持续超时（疑似断线、热更或界面卡死）
    LoadingTimeout,
}

impl StopReason {
    /// 面向人的一句话：**指向下一步动作**，而不是复述现象。
    pub fn hint(self) -> &'static str {
        match self {
            StopReason::RoundsDone => "按设定轮数跑完，正常收工",
            StopReason::BudgetExhausted => "理智不足，按预期收工——可调大入场理智或减少轮数",
            StopReason::UnknownScreen => "认不出当前画面：看失败落帧，补采感知素材或加屏幕规则",
            StopReason::StepStuck => "动作发出后画面没变化：检查该步的点击目标是否已过时",
            StopReason::BattleTimeout => "战斗长时间未结束：确认代理指挥能通关，或队伍配置有变",
            StopReason::DismissTimeout => "结算页长时间退不出去：可能有多页摘要或点击位置不对",
            StopReason::RouterError => "决策路由连续报错：检查导航边表或任务状态机配置",
            StopReason::DangerScreen => "检测到高危/付费/账户敏感界面，已立即停机保护账号",
            StopReason::BattleFailed => "代理指挥失误或作战失败：请人工检查阵容并重新录制代理",
            StopReason::LoadingTimeout => "过渡加载超时：请检查网络连接或游戏是否卡死在加载页",
        }
    }

    /// 是否属于"预期内的正常收工"（面板据此决定用中性还是警示样式）。
    pub fn is_expected(self) -> bool {
        matches!(self, StopReason::RoundsDone | StopReason::BudgetExhausted)
    }
}

/// 导出给 Kotlin 的决策结果（Action 本身已导出，这里附带诊断字段）。
/// 导出给 Kotlin 的决策结果（Action 本身已导出，这里附带诊断字段）。
#[derive(uniffi::Record, Clone, Debug)]
pub struct FarmTick {
    pub action: Action,
    pub note: String,
    pub phase: String,
    pub rounds_done: u32,
    /// 计数估算值（理智/次数等任务资源）；未校准时为 -1
    pub count: i64,
    /// 本阶段建议帧率档位（plan §3.5）
    pub frame_rate: FrameRateMode,
    /// 本帧识别到的屏（None = 未知屏）。识别在 Rust 内完成（ADR-0004），
    /// 带出来是为了让面板/日志仍能显示"现在在哪一屏"，不需要 Kotlin 再分类一次。
    pub screen: Option<String>,
    /// 停机原因（None = 还在跑）。类型化，面板与日志据此给可操作的下一步。
    pub stop: Option<StopReason>,
    /// 停机原因对应的面向人提示（None = 还在跑）。放在 tick 里是为了让 Kotlin
    /// 不必自己维护一份"原因 → 该做什么"的映射表（单一真相源留在 Rust）。
    pub stop_hint: Option<String>,
    /// P0 安全信号：要求 Kotlin 立即取消无障碍队列中所有在途延迟手势（高危/熔断瞬间零竞态）。
    pub cancel_pending: bool,
}

/// 任务 id 未注册或感知素材不可用（宁停不乱点：拒绝启动，不猜测、不带病运行）。
#[derive(uniffi::Error, Debug)]
pub enum FarmError {
    UnknownTask,
    /// 目标素材或屏幕规则不可用（解析失败/引用缺失/为空）。农场拒绝启动：
    /// 没有素材就无法识别，硬跑只会一路未知屏升到 FAIL_SAFE，不如当面说清。
    BadPercept(String),
}

impl std::fmt::Display for FarmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FarmError::UnknownTask => write!(f, "任务 id 未注册"),
            FarmError::BadPercept(m) => write!(f, "感知素材不可用: {m}"),
        }
    }
}

/// 一份目标素材 + 它的来源标签（哪一层来的：default / device / client / user overlay）。
#[derive(uniffi::Record, Clone, Debug)]
pub struct TargetBlob {
    pub source: String,
    pub bytes: Vec<u8>,
}

/// `stage_detail` 右上角理智数字 ROI（归一化 `[x0, y0, x1, y1]`）。
///
/// 为什么选 `stage_detail` 而非主页作为主校准位：主页主题/看板娘会移动或遮挡理智区，
/// 而 `stage_detail` 右上角 `cur/max` 固定锚定在右上角（避开左侧大脑图标），
/// 经 4:3 / 16:9 / 20:9 / 21:9 / 真机 2656×1220 五档宽高比实测均完整包住数字。
pub fn stage_detail_sanity_roi(fw: u32, fh: u32) -> [f32; 4] {
    let w = fw.max(1) as f32;
    let h = fh.max(1) as f32;
    let u = h.min(w * 9.0 / 16.0);
    let x0 = ((w - 0.215 * u) / w).clamp(0.0, 1.0);
    let x1 = ((w - 0.015 * u) / w).clamp(0.0, 1.0);
    let y0 = (0.020 * u / h).clamp(0.0, 1.0);
    let y1 = (0.085 * u / h).clamp(0.0, 1.0);
    [x0, y0, x1, y1]
}

/// `stage_detail` 右下角「开始行动」按钮内单关理智消耗 ROI（例如 `-6` / `-18` / `-36`）。
pub fn stage_detail_cost_roi(fw: u32, fh: u32) -> [f32; 4] {
    let w = fw.max(1) as f32;
    let h = fh.max(1) as f32;
    let u = h.min(w * 9.0 / 16.0);
    let x0 = ((w - 0.145 * u) / w).clamp(0.0, 1.0);
    let x1 = ((w - 0.035 * u) / w).clamp(0.0, 1.0);
    let y0 = ((h - 0.072 * u) / h).clamp(0.0, 1.0);
    let y1 = ((h - 0.024 * u) / h).clamp(0.0, 1.0);
    [x0, y0, x1, y1]
}

struct UiPerceptionState {
    motion: crate::core::motion::FrameDiff,
    smoother: crate::core::smoother::TemporalSmoother,
    ocr_calibrated_epoch: Option<u64>,
    last_ocr_note: String,
}

impl UiPerceptionState {
    fn new() -> Self {
        Self {
            motion: crate::core::motion::FrameDiff::new(),
            smoother: crate::core::smoother::TemporalSmoother::new(),
            ocr_calibrated_epoch: None,
            last_ocr_note: String::new(),
        }
    }

    fn reset(&mut self) {
        self.motion.reset();
        self.smoother.reset();
        self.ocr_calibrated_epoch = None;
        self.last_ocr_note.clear();
    }
}

enum PerceptionBackend {
    Targets {
        targets: crate::percept::TargetSet,
        rules: crate::percept::ScreenRules,
    },
    UiModel {
        encoder: crate::ui_encoder::UiEncoder,
        ocr: Option<crate::ocr::OcrEngine>,
        state: Mutex<UiPerceptionState>,
        shadow_mode: bool,
    },
}

/// FarmFSM 的 FFI 门面：内部 Mutex 承载可变状态（UniFFI 导出对象不可 &mut self）。
#[derive(uniffi::Object)]
pub struct FarmEngine {
    inner: Mutex<FarmFSM>,
    /// 路由后端标识（"static" / "lua" / "ui_encoder" / "ui_encoder_shadow"），供 Kotlin 侧诊断显示
    backend: &'static str,
    perception: PerceptionBackend,
}

#[uniffi::export]
impl FarmEngine {
    #[uniffi::constructor]
    pub fn new(
        task: String,
        config: FarmConfig,
        now_ms: u64,
        targets: Vec<TargetBlob>,
        rules: String,
    ) -> Result<Self, FarmError> {
        let def = task_def(&task).ok_or(FarmError::UnknownTask)?;
        let router: Box<dyn Router> = Box::new(StaticRouter::new(def));
        let backend: &'static str = "static";
        let set = crate::percept::TargetSet::from_blobs(
            targets.into_iter().map(|t| (t.source, t.bytes)).collect(),
        )
        .map_err(FarmError::BadPercept)?;
        if set.is_empty() {
            return Err(FarmError::BadPercept("目标集为空（未采素材？）".into()));
        }
        let rules = crate::percept::ScreenRules::parse(&rules, &set).map_err(FarmError::BadPercept)?;
        if rules.screens().is_empty() {
            return Err(FarmError::BadPercept("屏幕规则为空".into()));
        }
        Ok(FarmEngine {
            inner: Mutex::new(FarmFSM::with_router(def, config, now_ms, router)),
            backend,
            perception: PerceptionBackend::Targets { targets: set, rules },
        })
    }

    /// 新主线构造：直接以 MowerUIEncoder v1.1 ONNX 作为视觉感知层（零模板、零 Lua 依赖），
    /// 可选挂载 PP-OCRv4_mobile（`ocr_dir` 非空时在 `stage_detail` 自动校准理智，加载失败降级为不启用）。
    /// `shadow_mode = true` 时每帧仅运行识别与高危检测并输出诊断日志，绝不注入点击。
    #[uniffi::constructor]
    pub fn new_with_ui_encoder(
        task: String,
        config: FarmConfig,
        now_ms: u64,
        ort_lib_path: String,
        model_dir: String,
        ocr_dir: Option<String>,
        shadow_mode: bool,
    ) -> Result<Self, FarmError> {
        let def = task_def(&task).ok_or(FarmError::UnknownTask)?;
        let encoder = crate::ui_encoder::UiEncoder::new(ort_lib_path.clone(), model_dir)
            .map_err(|e| FarmError::BadPercept(e.to_string()))?;
        let ocr = match ocr_dir {
            Some(dir) if !dir.is_empty() => match crate::ocr::OcrEngine::new(ort_lib_path, dir) {
                Ok(engine) => Some(engine),
                Err(e) => {
                    eprintln!("mower-core: OCR 初始化失败，降级为仅 UI 模型: {e}");
                    None
                }
            },
            _ => None,
        };
        let router: Box<dyn Router> = Box::new(StaticRouter::new(def));
        let backend = if shadow_mode { "ui_encoder_shadow" } else { "ui_encoder" };
        Ok(FarmEngine {
            inner: Mutex::new(FarmFSM::with_router(def, config, now_ms, router)),
            backend,
            perception: PerceptionBackend::UiModel {
                encoder,
                ocr,
                state: Mutex::new(UiPerceptionState::new()),
                shadow_mode,
            },
        })
    }

    /// 路由后端标识（Kotlin 侧显示与降级验证用）。
    pub fn route_backend(&self) -> String {
        self.backend.to_string()
    }

    /// 已加载的目标数与屏幕数（Kotlin 侧面板显示，便于确认素材是否到位）。
    pub fn asset_counts(&self) -> String {
        match &self.perception {
            PerceptionBackend::Targets { targets, rules } => {
                format!("{} 目标 / {} 屏", targets.len(), rules.screens().len())
            }
            PerceptionBackend::UiModel { encoder, ocr, shadow_mode, .. } => {
                format!(
                    "{}{}{}",
                    encoder.summary(),
                    if ocr.is_some() { " + PP-OCRv4" } else { "" },
                    if *shadow_mode { " [SHADOW]" } else { "" }
                )
            }
        }
    }

    /// 每帧喂观测。`screen` 为 None 表示未识别（未知屏）。纯逻辑测试与
    /// "识别在别处完成"的场景用；真机路径走 [Self::on_frame]。
    pub fn on_obs(&self, screen: Option<String>, changed: bool, now_ms: u64) -> FarmTick {
        self.on_obs_impl(screen, changed, now_ms, false, None, Vec::new())
    }

    /// 带「感知内容字段」的观测：内容依赖型任务（招募选标签、基建排班等）走这里。
    /// 字段来源可以是 OCR、模板判定或屏幕规则，引擎不关心——它只在封闭枚举上比较。
    pub fn on_obs_fields(
        &self,
        screen: Option<String>,
        changed: bool,
        now_ms: u64,
        fields: Vec<String>,
    ) -> FarmTick {
        self.on_obs_impl(screen, changed, now_ms, false, None, fields)
    }

    /// 每帧喂完整帧：**识别与定位都在 Rust 内完成**（ADR-0004 / ADR-0005）。
    /// Kotlin 只递字节，不参与任何感知判断——层职责因此更干净，也少一次跨 FFI 往返。
    pub fn on_frame(
        &self,
        frame: Vec<u8>,
        width: u32,
        height: u32,
        changed: bool,
        now_ms: u64,
    ) -> FarmTick {
        if frame.len() != width as usize * height as usize * 4 {
            // 尺寸不符 = 本帧无感知面（不做任何识别，也不中止决策）
            return self.on_obs_impl(None, changed, now_ms, false, None, Vec::new());
        }
        {
            // 记录当帧尺寸：[Pos::Rel] 的锚点解算要用（见 Pos 的说明）
            self.inner.lock().unwrap().set_frame_dims(width, height);
        }
        match &self.perception {
            PerceptionBackend::Targets { targets, rules } => {
                let expected = self.inner.lock().unwrap().expected_screen().map(|s| s.to_string());
                let luma = crate::percept::rgba_to_luma(&frame);
                let f = crate::percept::Frame { luma: &luma, w: width, h: height };
                let got = rules.identify(targets, &f, &std::collections::HashMap::new(), expected.as_deref());
                let view = crate::percept::PerceptView { frame: f, set: targets };
                self.on_obs_impl(got.screen, changed, now_ms, false, Some(view), Vec::new())
            }
            PerceptionBackend::UiModel { encoder, ocr, state, shadow_mode } => {
                let pred = match encoder.classify_rgba_slice(&frame, width, height) {
                    Ok(p) => p,
                    Err(e) => {
                        return self.on_obs_impl(
                            None,
                            changed,
                            now_ms,
                            false,
                            None,
                            vec![format!("ui_err:{e}")],
                        );
                    }
                };
                // 1) 64×36 极轻量帧差分 + 2-of-3 时序滞回（高危 1 帧零延迟直通，ADR-0006）
                let (motion_state, smooth, need_stage_ocr, cached_ocr_note) = {
                    let mut st = state.lock().unwrap();
                    let m = st.motion.update(&frame, width, height, now_ms);
                    let sm = st.smoother.update(pred.screen.as_deref(), pred.is_danger, now_ms);
                    if sm.epoch_changed {
                        st.last_ocr_note.clear();
                    }
                    let should_ocr = !sm.danger_now
                        && sm.stable_screen.as_deref() == Some("stage_detail")
                        && m.is_settled
                        && st.ocr_calibrated_epoch != Some(sm.screen_epoch);
                    (m, sm, should_ocr, st.last_ocr_note.clone())
                };
                // 2) 仅在 `stage_detail` 画面稳定落定后，每个 screen_epoch 跑一次轻量 rec-only OCR，
                // 同时校准当前理智（cur/max）与本关真实消耗（-6/-18/-36），避免 4fps 重复推理与硬编码消耗。
                let mut ocr_note = cached_ocr_note;
                if need_stage_ocr {
                    if let Some(ocr_engine) = ocr {
                        let sanity_roi = stage_detail_sanity_roi(width, height);
                        let mut calibrated_sanity = false;
                        let mut parts = Vec::new();
                        if let Ok(line) = ocr_engine.rec_roi_rgba(&frame, width, height, sanity_roi) {
                            if line.score >= 0.85 {
                                if let Some((cur, max)) = crate::ocr::parse_sanity_text(&line.text) {
                                    self.inner.lock().unwrap().calibrate_sanity(cur);
                                    calibrated_sanity = true;
                                    parts.push(format!("ocr={cur}/{max}({:.1}ms)", line.infer_ms));
                                }
                            }
                        }
                        let cost_roi = stage_detail_cost_roi(width, height);
                        if let Ok(line) = ocr_engine.rec_roi_rgba(&frame, width, height, cost_roi) {
                            if line.score >= 0.80 {
                                if let Some(cost) = crate::ocr::parse_stage_cost_text(&line.text) {
                                    self.inner.lock().unwrap().calibrate_cost(cost);
                                    parts.push(format!("cost=-{cost}"));
                                }
                            }
                        }
                        if calibrated_sanity {
                            let summary = format!(" {}", parts.join(" "));
                            let mut st = state.lock().unwrap();
                            st.ocr_calibrated_epoch = Some(smooth.screen_epoch);
                            st.last_ocr_note = summary.clone();
                            ocr_note = summary;
                        }
                    }
                }
                if *shadow_mode {
                    let fsm = self.inner.lock().unwrap();
                    let tag = if smooth.danger_now { " [DANGER_VETO]" } else { "" };
                    let note = format!(
                        "shadow: {} (raw={} sim={:.3} 2nd={}@{:.3} dng={:.2} load={:.2} {:.1}ms ep={}){ocr_note}{tag}",
                        smooth.stable_screen.as_deref().unwrap_or("UNKNOWN"),
                        pred.raw_state,
                        pred.similarity,
                        pred.second_state,
                        pred.second_similarity,
                        pred.is_danger_or_pay,
                        pred.is_loading_trans,
                        pred.infer_ms,
                        smooth.screen_epoch,
                    );
                    let d = Decision { action: Action::DoNothing, note };
                    return tick_of(&fsm, d, smooth.stable_screen.as_deref(), smooth.danger_now);
                }
                // 过渡加载态直接等待，但受 45s 硬超时保护防止断线转圈无限死等（ADR-0006）
                if !smooth.danger_now && pred.is_loading_trans >= 0.5 {
                    let mut fsm = self.inner.lock().unwrap();
                    let d = fsm.on_loading_frame(
                        now_ms,
                        &pred.raw_state,
                        pred.similarity,
                        pred.is_loading_trans,
                        pred.infer_ms,
                    );
                    return tick_of(&fsm, d, smooth.stable_screen.as_deref(), false);
                }
                {
                    self.inner.lock().unwrap().clear_loading();
                }
                // 旧版 farm_1_7 使用历史屏名（maintheme/squad/battle/settlement）；
                // 新主线任务（如 farm_last_stage）直接消费 MowerUIEncoder 规范状态名。
                let legacy_nav = self.inner.lock().unwrap().def.name == "farm_1_7";
                let mapped = smooth.stable_screen.as_deref().map(|s| {
                    if legacy_nav {
                        crate::ui_encoder::map_encoder_state_to_nav(s).to_string()
                    } else {
                        s.to_string()
                    }
                });
                let real_changed = motion_state.changed_ratio >= crate::core::motion::STILL_RATIO_THRESH;
                let mut tick = self.on_obs_impl(mapped, real_changed, now_ms, smooth.danger_now, None, Vec::new());
                // 面板与日志保留规范状态名 + 置信度，便于实机排错
                tick.screen = smooth.stable_screen;
                tick.note = format!(
                    "{} [sim={:.2} dng={:.2} {:.1}ms{ocr_note}]",
                    tick.note, pred.similarity, pred.is_danger_or_pay, pred.infer_ms
                );
                tick
            }
        }
    }

    pub fn phase(&self) -> String {
        self.inner.lock().unwrap().phase_name().to_string()
    }

    pub fn rounds_done(&self) -> u32 {
        self.inner.lock().unwrap().rounds_done()
    }

    pub fn count_estimate(&self) -> i64 {
        self.inner.lock().unwrap().count_estimate().unwrap_or(-1)
    }

    /// 当前建议帧率档位（plan §3.5）。
    pub fn frame_rate(&self) -> FrameRateMode {
        self.inner.lock().unwrap().frame_rate_mode()
    }

    /// OCR 校准入口（入场读一次计数即可）。
    pub fn calibrate_count(&self, value: u32) {
        self.inner.lock().unwrap().calibrate_sanity(value);
    }

    /// 恢复一律重同步（INTERACTIVE / TARGET_HIDDEN 恢复后由 Kotlin 调用）。
    pub fn resync(&self, now_ms: u64) {
        self.inner.lock().unwrap().resync(now_ms);
        if let PerceptionBackend::UiModel { state, .. } = &self.perception {
            state.lock().unwrap().reset();
        }
    }
}

impl FarmEngine {
    /// 内部推进（不出 FFI 面）：on_obs/on_frame 共用。
    fn on_obs_impl(
        &self,
        screen: Option<String>,
        changed: bool,
        now_ms: u64,
        is_danger: bool,
        view: Option<crate::percept::PerceptView>,
        fields: Vec<String>,
    ) -> FarmTick {
        let mut fsm = self.inner.lock().unwrap();
        let d = fsm.on_obs_checked(
            Obs { screen: screen.as_deref(), changed, now_ms },
            now_ms,
            is_danger,
            view.as_ref(),
            &fields,
        );
        let tick = tick_of(&fsm, d, screen.as_deref(), is_danger);
        drop(fsm);
        tick
    }
}

fn tick_of(fsm: &FarmFSM, d: Decision, screen: Option<&str>, is_danger: bool) -> FarmTick {
    let cancel_pending =
        is_danger || matches!(d.action, Action::PauseCapture) || fsm.phase == Phase::FailSafe;
    FarmTick {
        action: d.action,
        note: d.note,
        phase: fsm.phase_name().to_string(),
        rounds_done: fsm.rounds_done(),
        count: fsm.count_estimate().unwrap_or(-1),
        frame_rate: fsm.frame_rate_mode(),
        screen: screen.map(|s| s.to_string()),
        stop: fsm.stop_reason(),
        stop_hint: fsm.stop_reason().map(|r| r.hint().to_string()),
        cancel_pending,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fsm() -> FarmFSM {
        FarmFSM::new(&FARM_1_7,
            FarmConfig { cost_per_round: 6, max_rounds: 3, initial_count: Some(20), ..Default::default() },
            0,
        )
    }

    /// 表驱动核心：把 FSM 推到 `screen` 屏并返回该屏决策。
    /// 边表模式下导航是「认屏即出动作」，故只需喂屏幕即可。
    /// 测试用：喂一帧并推进足够时间（+10s），彻底绕开节流，专注验证转移逻辑。
    fn at(f: &mut FarmFSM, screen: &str, now: &mut u64) -> Decision {
        *now += 10_000;
        f.on_obs(Obs { screen: Some(screen), changed: true, now_ms: *now }, *now)
    }

    /// 表驱动核心断言：对每个 from 屏，FSM 输出的动作必须等于

    /// 到战斗之前的**屏序列**（真机实测顺序）。
    ///
    /// 测试一律按屏序列驱动，**不要**按 NAV 表的行序走：表里同一屏可以有多条自环边
    /// （批次设置阶梯、轮播归位），按行喂会在 batch=1 时重复喂同一屏、把"同一条边连发"
    /// 的守卫喂成 FAIL_SAFE——那是测试的走法问题，不是引擎问题（这个坑踩过一次）。
    pub(super) const SCREENS_TO_BATTLE: &[&str] = &[
        "home", "terminal", "maintheme", "ep_intro", "ep01_intro", "ep01_map", "stage_detail",
        "squad",
    ];

    /// 按屏序列走到编队屏。
    pub(super) fn walk_to_squad(f: &mut FarmFSM, now: &mut u64) {
        for s in SCREENS_TO_BATTLE {
            at(f, s, now);
        }
    }

    /// 点击位置比较**按像素容差**，不做逐位相等：
    /// 界面框体走的是"锚点 + 短边千分比"解算（Pos::Rel），与"基准像素直接归一化"在
    /// 末位必然有差（千分比是把像素四舍五入回整数存的）。容差取 1px 的量级。
    pub(super) fn approx_tap(a: &Action, x: u32, y: u32) -> bool {
        match a {
            Action::Tap { x: ax, y: ay } => {
                (ax - x as f64 / NAV_BASE_W as f64).abs() < 1e-3
                    && (ay - y as f64 / NAV_BASE_H as f64).abs() < 1e-3
            }
            _ => false,
        }
    }

    /// 路由决策的**可比较投影**：只取 (act, to, settle)，刻意排除 `edge`。
    ///
    /// 边身份只有静态表能给（行序号），脚本路由给 None——那是实现细节，不是决策。
    /// 等价性要断言的是"同一观测下两个后端做同样的决定"，故比较投影而非整个结构。
    pub(super) fn project(
        r: Result<Option<RouteOut>, String>,
    ) -> Result<Option<(RouteAct, String, u64)>, String> {
        r.map(|o| o.map(|o| (o.act, o.to, o.settle_ms)))
    }
    /// **该屏首个守卫满足的边**的动作（路由表语义）。
    /// 表改了测试自动跟随，无需手工维护。
    #[test]
    fn first_matching_edge_wins_for_every_screen() {
        // 收集边表中出现的所有 from 屏（去重）
        let mut screens: Vec<&str> = NAV_1_7.iter().map(|t| t.from).collect();
        screens.dedup();

        for screen in screens {
            // 重试次数置 0：此时该屏首个 RetriesBelow(n>0) 边成立
            let mut f = FarmFSM::new(&FARM_1_7,
                FarmConfig { initial_count: Some(999), max_rounds: 10, ..Default::default() },
                0,
            );
            let mut now = 0u64;
            let d = at(&mut f, screen, &mut now);

            // 期望：该屏首个 when 在当前上下文成立的边
            let ctx = Ctx { screen: Some(screen), sanity: Some(999), round: 0, retries: 0, fields: &[], batch: 1, frame: (NAV_BASE_W, NAV_BASE_H) };
            let first = NAV_1_7
                .iter()
                .find(|tr| tr.from == screen && tr.when.eval(&ctx))
                .map(|tr| tr.act.route_act((NAV_BASE_W, NAV_BASE_H)));
            match first {
                // 普通边：FSM 动作必须与表一致
                Some(RouteAct::Act(a)) => assert_eq!(
                    Some(d.action), Some(a),
                    "{screen} 屏的动作不符（note: {}）", d.note
                ),
                // 模板定位边：没有感知面就必须**拒绝盲点**——本帧 Wait 并写明原因。
                // 这不是用例的限制，恰恰是要钉住的契约（ADR-0003「有帧才点」）。
                Some(RouteAct::TapTpl { name, .. }) => {
                    assert!(
                        matches!(d.action, Action::Wait { ms: 500 }),
                        "{screen}: 首条边是模板定位({name})，无帧时应退化为 Wait，实际 {:?}",
                        d.action
                    );
                    assert!(
                        d.note.contains("tap_tpl"),
                        "{screen}: 拒绝原因应写明 tap_tpl（note: {}）", d.note
                    );
                }
                None => panic!("{screen}: retries=0 竟无可用边"),
            }
        }
    }

    /// 守卫：理智不足时关卡页不应开战（预算闸在 stage_detail 即收工）
    #[test]
    fn guard_blocks_start_when_sanity_insufficient() {
        let mut f = FarmFSM::new(&FARM_1_7,
            FarmConfig { cost_per_round: 6, initial_count: Some(3), max_rounds: 10, ..Default::default() },
            0,
        );
        let mut now = 0u64;
        let d = at(&mut f, "stage_detail", &mut now);
        // 预算不足：既不点击开战，也不死等——直接收工
        assert!(
            matches!(d.action, Action::DoNothing),
            "理智 3 < 6 不应开战，实得 {:?}",
            d.action
        );
        assert_eq!(f.phase, Phase::Done);
    }

    /// 守卫条件本身的穷举测试（纯函数，无副作用）
    #[test]
    fn cond_eval_is_pure_and_correct() {
        let ctx = Ctx { screen: Some("home"), sanity: Some(30), round: 2, retries: 1, fields: &[], batch: 1, frame: (NAV_BASE_W, NAV_BASE_H) };
        assert!(Cond::Always.eval(&ctx));
        assert!(Cond::ScreenIs("home").eval(&ctx));
        assert!(!Cond::ScreenIs("terminal").eval(&ctx));
        assert!(Cond::SanityAtLeast(6).eval(&ctx));
        assert!(Cond::SanityAtLeast(30).eval(&ctx));
        assert!(!Cond::SanityAtLeast(31).eval(&ctx));
        assert!(Cond::RoundBelow(3).eval(&ctx));
        assert!(!Cond::RoundBelow(2).eval(&ctx));
        assert!(Cond::RetriesBelow(2).eval(&ctx));
        assert!(!Cond::RetriesBelow(1).eval(&ctx));

        // 理智未校准时视为满足（避免误停）
        let unknown = Ctx { sanity: None, ..ctx };
        assert!(Cond::SanityAtLeast(999).eval(&unknown));
    }

    #[test]
    fn happy_path_reaches_battle_and_settlement() {
        let mut f = fsm();
        let mut now = 0u64;
        // 沿边表走到 squad
        walk_to_squad(&mut f, &mut now);
        // 编队屏 → 开战
        at(&mut f, "squad", &mut now);
        at(&mut f, "battle", &mut now); // 点击后屏幕变战斗 → 切相位
        assert_eq!(f.phase, Phase::Wait);
        assert_eq!(f.count_estimate(), Some(20 - 6));

        now += 120_000;
        let d = f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        assert!(matches!(d.action, Action::Wait { .. }));

        now += 60_000;
        let d = f.on_obs(Obs { screen: Some("settlement"), changed: true, now_ms: now }, now);
        assert_eq!(f.phase, Phase::Dismiss);
        assert!(matches!(d.action, Action::Tap { .. }));
    }

    #[test]
    fn settlement_to_map_completes_round() {
        let mut f = fsm();
        let mut now = 0u64;
        walk_to_squad(&mut f, &mut now);
        at(&mut f, "squad", &mut now);
        at(&mut f, "battle", &mut now); // 点击后屏幕变战斗 → 切相位
        now += 120_000;
        f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        now += 60_000;
        f.on_obs(Obs { screen: Some("settlement"), changed: true, now_ms: now }, now);
        now += 4_000;
        let d = f.on_obs(Obs { screen: Some("ep01_map"), changed: true, now_ms: now }, now);
        assert_eq!(f.rounds_done(), 1);
        assert_eq!(f.phase, Phase::Nav);
        assert!(d.note.contains("重新导航") || d.note.contains("→"));
    }

    #[test]
    fn sanity_budget_stops_farming() {
        let mut f = fsm(); // 20 / 6 → 3 轮后剩 2
        let mut now = 0u64;
        for _ in 0..3 {
            walk_to_squad(&mut f, &mut now);
            at(&mut f, "squad", &mut now);
            at(&mut f, "battle", &mut now);
            now += 120_000;
            f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
            now += 60_000;
            f.on_obs(Obs { screen: Some("settlement"), changed: true, now_ms: now }, now);
            now += 4_000;
            f.on_obs(Obs { screen: Some("ep01_map"), changed: true, now_ms: now }, now);
        }
        assert_eq!(f.rounds_done(), 3);
        // 3 轮已到上限（max_rounds=3），且理智剩 2 < 6 → 收工
        let _ = at(&mut f, "squad", &mut now);
        assert_eq!(f.phase, Phase::Done);
        assert_eq!(f.count_estimate(), Some(2));
    }

    /// 未知屏安全升级路径：严禁盲点固定坐标，仅试探返回键后停机。
    #[test]
    fn unknown_screen_escalates_then_failsafe() {
        let mut f = FarmFSM::new(&FARM_1_7, FarmConfig::default(), 0);
        let mut now = 0u64;
        now += 3_000;
        let d0 = f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now); // 未知 3s → 观察
        assert!(matches!(d0.action, Action::Wait { .. }));
        now += 9_000;
        let d = f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now);
        assert_eq!(d.action, Action::Back, "未知屏不得盲点坐标，只能试探返回键");
        now += 20_000;
        let d = f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now);
        assert_eq!(d.action, Action::PauseCapture);
        assert_eq!(f.phase, Phase::FailSafe);
    }

    /// 高危/付费界面在任何阶段都必须无条件立即熔断停机（宁停不乱点）。
    #[test]
    fn danger_screen_immediately_failsafes_across_phases() {
        let mut f = FarmFSM::new(&FARM_1_7, FarmConfig { allow_refill: true, ..Default::default() }, 0);
        let d = f.on_obs_checked(
            Obs { screen: Some("danger_mall_packs"), changed: true, now_ms: 1_000 },
            1_000,
            false,
            None,
            &[],
        );
        assert_eq!(d.action, Action::PauseCapture);
        assert_eq!(f.phase, Phase::FailSafe);
        assert_eq!(f.stop_reason, Some(StopReason::DangerScreen));

        // 即使 Head A 未命高危屏名，只要 Head B is_danger=true 也必须立刻熔断
        let mut f2 = FarmFSM::new(&FARM_1_7, FarmConfig::default(), 0);
        let d2 = f2.on_obs_checked(
            Obs { screen: Some("home"), changed: true, now_ms: 1_000 },
            1_000,
            true,
            None,
            &[],
        );
        assert_eq!(d2.action, Action::PauseCapture);
        assert_eq!(f2.phase, Phase::FailSafe);
        assert_eq!(f2.stop_reason, Some(StopReason::DangerScreen));
    }

    /// 主题曲与「回到 EP01」翻页机制（2026-09-13 重设计，取代旧的「归位 + 点 EP01 卡」）。
    ///
    /// 停在 maintheme：点中间章节卡，进**该章**介绍页（进到哪章不重要）。
    /// 停在 ep_intro（非 EP01 介绍页）：点左侧邻章回退一章。自环拆成重试窗口行，
    /// 所以同一条边不会连发到 StepStuck；窗口耗尽后 Always 兜底行连续重发，
    /// 由同边守卫触发 StepStuck FAIL_SAFE——翻 18 次还没到 EP01，说明画面不是
    /// 我们以为的东西，该停了（宁停不乱点）。
    ///
    /// 「到了 EP01」不在这条测试里：那是 ep01_intro 屏（规则用 t_ep01_title 区分），
    /// 屏幕一变，自环的核验分支自动清零并切换到「前往章节」边。
    #[test]
    fn chapter_intro_walks_back_until_ep01() {
        let mut f = FarmFSM::new(&FARM_1_7,
            FarmConfig { initial_count: Some(999), ..Default::default() },
            0,
        );
        let mut now = 0u64;
        let _ = at(&mut f, "home", &mut now);
        let _ = at(&mut f, "terminal", &mut now);
        let d = at(&mut f, "maintheme", &mut now);
        assert!(approx_tap(&d.action, 1160, 700), "轮播应点中间章节卡: {:?}", d.action);

        // 18 次回退（重试窗口 6 行 × 3 次）：每次都点左侧邻章，且不停机
        for i in 0..18u32 {
            let d = at(&mut f, "ep_intro", &mut now);
            assert!(
                approx_tap(&d.action, 265, 1075),
                "第 {i} 次回退应点左侧邻章: {:?}", d.action
            );
            assert_eq!(f.phase, Phase::Nav, "第 {i} 次回退不该触发停机");
        }
        // 窗口耗尽（retries ≥ 18）：Always 兜底行接着点。同边守卫在第 4 次连续重发
        // 触发（issued_same_edge 1,2,3 → 3 > 2），所以先 3 次仍在限额内。
        let _ = at(&mut f, "ep_intro", &mut now);
        let _ = at(&mut f, "ep_intro", &mut now);
        let _ = at(&mut f, "ep_intro", &mut now);
        assert_eq!(f.phase, Phase::Nav, "兜底行前 3 次重发仍在限额内");
        let _ = at(&mut f, "ep_intro", &mut now);
        assert_eq!(f.phase, Phase::FailSafe);
        assert_eq!(f.stop_reason, Some(StopReason::StepStuck));
    }

    /// 语义化定位（TapTpl）在 FSM 层的契约：**没有感知面时不得盲点先验**，
    /// 而是本帧不动作并说明原因。
    #[test]
    fn tap_tpl_without_percept_declines_instead_of_guessing() {
        struct MockTapTplRouter;
        impl Router for MockTapTplRouter {
            fn route(&mut self, screen: Option<&str>, _: &Ctx) -> Result<Option<RouteOut>, String> {
                if screen == Some("home") {
                    Ok(Some(RouteOut {
                        act: RouteAct::TapTpl { name: "t_whatever".into(), prior: (0.5, 0.5) },
                        to: "terminal".into(),
                        settle_ms: 2500,
                        edge: Some(0),
                    }))
                } else {
                    Ok(None)
                }
            }
        }
        let mut f = FarmFSM::with_router(
            &FARM_1_7,
            FarmConfig::default(),
            0,
            Box::new(MockTapTplRouter),
        );
        let d = f.on_obs_view(
            Obs { screen: Some("home"), changed: true, now_ms: 1_000 },
            1_000,
            None,
        );
        assert!(matches!(d.action, Action::Wait { .. }), "未命中不应点击: {:?}", d.action);
        assert!(d.note.contains("无感知面"), "note 应说明缺感知面: {}", d.note);
    }

    /// 同一条边反复无进展：重发超过 step_retry_limit → FAIL_SAFE（宁停不乱点）。
    #[test]
    fn stuck_same_edge_escalates_to_failsafe() {
        let mut f = FarmFSM::new(&FARM_1_7,
            FarmConfig { initial_count: Some(999), step_retry_limit: 2, ..Default::default() },
            0,
        );
        let mut now = 0u64;
        // home 只有一条 Always 边；点击无效就一直停在 home
        for i in 0..3 {
            let d = at(&mut f, "home", &mut now);
            assert!(matches!(d.action, Action::Tap { .. }), "第 {} 次仍应尝试点击: {:?}", i, d.action);
        }
        let d = at(&mut f, "home", &mut now);
        assert_eq!(d.action, Action::PauseCapture);
        assert_eq!(f.phase, Phase::FailSafe);
    }

    /// 理智不足在 stage_detail 即收工（旧逻辑只查 squad，守卫失败后死等不到收工）。
    #[test]
    fn budget_stops_at_stage_detail() {
        let mut f = FarmFSM::new(&FARM_1_7,
            FarmConfig { cost_per_round: 6, initial_count: Some(3), max_rounds: 10, ..Default::default() },
            0,
        );
        let mut now = 0u64;
        let d = at(&mut f, "stage_detail", &mut now);
        assert_eq!(d.action, Action::DoNothing);
        assert_eq!(f.phase, Phase::Done);
        assert!(d.note.contains("收工"));
    }

    /// 结算连点节流（2026-09-10 审查修复：原实现以帧率狂点结算页）。
    #[test]
    fn settle_taps_are_throttled() {
        let mut f = fsm();
        let mut now = 0u64;
        walk_to_squad(&mut f, &mut now);
        at(&mut f, "squad", &mut now);
        at(&mut f, "battle", &mut now);
        now += 120_000;
        let d = f.on_obs(Obs { screen: Some("settlement"), changed: true, now_ms: now }, now);
        assert!(matches!(d.action, Action::Tap { .. }));
        let d = f.on_obs(Obs { screen: Some("settlement"), changed: true, now_ms: now + 500 }, now + 500);
        assert!(matches!(d.action, Action::Wait { .. }), "节流窗口内不应连点: {:?}", d.action);
        let d = f.on_obs(Obs { screen: Some("settlement"), changed: true, now_ms: now + 2_000 }, now + 2_000);
        assert!(matches!(d.action, Action::Tap { .. }));
    }

    /// 恢复一律重同步（2026-09-10 审查修复：暂停期间的墙钟会让恢复首帧误判超时）。
    #[test]
    fn resync_shifts_time_baselines() {
        let mut f = FarmFSM::new(&FARM_1_7,
            FarmConfig { wait_timeout_ms: 240_000, initial_count: Some(99), ..Default::default() },
            0,
        );
        let mut now = 0u64;
        walk_to_squad(&mut f, &mut now);
        at(&mut f, "squad", &mut now);
        at(&mut f, "battle", &mut now);
        // INTERACTIVE 暂停 10 分钟后恢复：resync 平移时间基线
        now += 600_000;
        f.resync(now);
        let d = f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now + 1_000 }, now + 1_000);
        assert!(matches!(d.action, Action::Wait { .. }), "重同步后不应立刻超时: {:?}", d.action);
        assert_eq!(f.phase, Phase::Wait);
    }

    #[test]
    fn battle_timeout_triggers_failsafe() {
        let mut f = FarmFSM::new(&FARM_1_7,
            FarmConfig { wait_timeout_ms: 10_000, initial_count: Some(99), ..Default::default() },
            0,
        );
        let mut now = 0u64;
        walk_to_squad(&mut f, &mut now);
        at(&mut f, "squad", &mut now);
        at(&mut f, "battle", &mut now); // 点击后屏幕变战斗 → 切相位
        now += 11_000;
        let d = f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        assert_eq!(d.action, Action::PauseCapture);
        assert_eq!(f.phase, Phase::FailSafe);
    }

    #[test]
    fn ocr_calibration_updates_budget() {
        let mut f = fsm();
        f.calibrate_sanity(100);
        assert_eq!(f.count_estimate(), Some(100));
        f.spend_round();
        assert_eq!(f.count_estimate(), Some(94));
    }

    #[test]
    fn max_rounds_completes() {
        let mut f = FarmFSM::new(&FARM_1_7,
            FarmConfig { max_rounds: 2, initial_count: Some(999), ..Default::default() },
            0,
        );
        let mut now = 0u64;
        for _ in 0..2 {
            walk_to_squad(&mut f, &mut now);
            at(&mut f, "squad", &mut now);
            at(&mut f, "battle", &mut now);
            now += 120_000;
            f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
            now += 60_000;
            f.on_obs(Obs { screen: Some("settlement"), changed: true, now_ms: now }, now);
            now += 4_000;
            f.on_obs(Obs { screen: Some("ep01_map"), changed: true, now_ms: now }, now);
        }
        assert_eq!(f.phase, Phase::Done);
        assert_eq!(f.rounds_done(), 2);
    }
}
    /// 三轮端到端走查：路由动作、预算扣减、结算节流、终止条件。
    ///
    /// 这是**决策层的端到端回归**。刚把"决策↔感知"契约整体换掉，此前只有单元测试护着；
    /// 而真机上真正费时间的 bug（轮播不推进会卡死、结算连点、预算不扣、轮数不涨）
    /// 都只在"多轮连续走"时才暴露。
    #[test]
    fn three_round_walk_tracks_route_budget_and_terminates() {
        let max_rounds = 3u32;
        let initial = 100u32;
        let mut f = FarmFSM::new(
            &FARM_1_7,
            FarmConfig { max_rounds, initial_count: Some(initial), ..Default::default() },
            0,
        );
        let cost = f.config.cost_per_round as i64;
        let mut now = 0u64;
        let mut dismiss_taps: Vec<u64> = Vec::new();
        let mut stray_taps: Vec<(f64, f64)> = Vec::new();

        // 允许出现的点击：路由表里所有 Tap 边 + 结算连点位（其余一律算"乱点"）
        let mut allowed: Vec<(f64, f64)> = NAV_1_7
            .iter()
            .filter_map(|tr| match tr.act.route_act((NAV_BASE_W, NAV_BASE_H)) {
                RouteAct::Act(Action::Tap { x, y }) => Some((x, y)),
                _ => None,
            })
            .collect();
        // 结算连点位置也按基准设备解算，与路由行的期望坐标同口径
        let (dx, dy) = FARM_1_7.dismiss_tap.resolve(NAV_BASE_W, NAV_BASE_H);
        allowed.push((dx, dy));

        let mut feed = |f: &mut FarmFSM, screen: &str, now: &mut u64, dt: u64| {
            *now += dt;
            f.on_obs(Obs { screen: Some(screen), changed: true, now_ms: *now }, *now)
        };

        for round in 0..max_rounds {
            // 首轮从主页一路导航；之后每轮从地图接着打（真机实测就是这样循环）
            let mut screens: Vec<&str> = Vec::new();
            if round == 0 {
                screens.extend(["home", "terminal", "maintheme", "ep_intro", "ep01_intro"]);
            }
            screens.extend(["ep01_map", "stage_detail", "squad"]);
            for s in screens {
                let d = feed(&mut f, s, &mut now, 5_000);
                assert!(
                    !matches!(d.action, Action::PauseCapture),
                    "第 {round} 轮 {s} 屏意外停机：{}",
                    d.note
                );
                if let Action::Tap { x, y } = d.action {
                    if !allowed.iter().any(|(ax, ay)| (ax - x).abs() < 1e-6 && (ay - y).abs() < 1e-6) {
                        stray_taps.push((x, y));
                    }
                }
            }
            // 战斗：等待期不打断；结算页按 1.5s 节流点击；回到地图收尾计轮
            feed(&mut f, "battle", &mut now, 5_000);
            feed(&mut f, "battle", &mut now, 30_000);
            let d = feed(&mut f, "settlement", &mut now, 2_000);
            assert!(
                !matches!(d.action, Action::PauseCapture),
                "第 {round} 轮进结算意外停机：{}",
                d.note
            );
            for _ in 0..8 {
                let d = feed(&mut f, "settlement", &mut now, 1_000);
                if matches!(d.action, Action::Tap { .. }) {
                    dismiss_taps.push(now);
                }
            }
            let d = feed(&mut f, "ep01_map", &mut now, 5_000);
            assert!(
                !matches!(d.action, Action::PauseCapture),
                "第 {round} 轮回到地图意外停机：{}",
                d.note
            );
            if let Action::Tap { x, y } = d.action {
                if !allowed.iter().any(|(ax, ay)| (ax - x).abs() < 1e-6 && (ay - y).abs() < 1e-6) {
                    stray_taps.push((x, y));
                }
            }
        }

        assert_eq!(f.phase, Phase::Done, "三轮走完应完成收工");
        assert_eq!(f.rounds_done(), max_rounds, "轮数应记满");
        assert_eq!(
            f.count_estimate(),
            Some(initial as i64 - (max_rounds as i64) * cost),
            "理智应按轮扣减（每轮 {cost}）"
        );
        assert!(stray_taps.is_empty(), "出现了路由表外的点击: {stray_taps:?}");
        // 结算连点必须被节流：先确认确实发生了多次点击（否则下面的窗口比较是空转），
        // 再断言相邻两次点击间隔不小于节流窗口
        assert!(
            dismiss_taps.len() >= 2,
            "走查里结算点击只有 {} 次，无法验证节流",
            dismiss_taps.len()
        );
        for w in dismiss_taps.windows(2) {
            assert!(w[1] - w[0] >= DISMISS_TAP_INTERVAL_MS, "结算点击未节流: {:?}", (w[0], w[1]));
        }
    }
#[cfg(test)]
mod ffi_tests {
    use super::*;
    use super::tests::{walk_to_squad, SCREENS_TO_BATTLE};

    /// 最小可用感知素材（一个居中目标）+ 一条把 `home` 定义为"该目标在场"的规则。
    /// 这些用例关心的是决策与 FFI 契约，不是识别精度，故素材刻意做得简单。
    pub(super) fn percept_targets() -> Vec<TargetBlob> {
        let (pw, ph) = (16u32, 12u32);
        let patch = badge_patch();
        // t_home：居中徽章
        let header = format!(
            "name t_home\nanchor c\noffset 0 0\nsize 53 40\nsearch 300\nthreshold 70\nmargin 10\nsrc 400 300\npatch {pw} {ph}\n\n"
        );
        let mut bytes = header.into_bytes();
        bytes.extend_from_slice(&patch);
        // t_squad_start：编队屏的开战按钮（rb 锚，偏移取自真机实测的比例位置）。
        // FFI 全轮测试要在编队屏上完成 TapTpl 解算，必须有一枚能被帧找到的目标。
        let header2 = format!(
            "name t_squad_start\nanchor rb\noffset -439 -275\nsize 53 40\nsearch 250\nthreshold 70\nmargin 10\nsrc 400 300\npatch {pw} {ph}\n\n"
        );
        let mut bytes2 = header2.into_bytes();
        bytes2.extend_from_slice(&patch);
        vec![
            TargetBlob { source: "test".into(), bytes },
            TargetBlob { source: "test".into(), bytes: bytes2 },
        ]
    }

    /// 测试徽章图案（16×12，边框 + 棋盘），多处共用同一份字节。
    fn badge_patch() -> Vec<u8> {
        let (pw, ph) = (16u32, 12u32);
        let mut patch = vec![20u8; (pw * ph) as usize];
        for y in 0..ph {
            for x in 0..pw {
                patch[(y * pw + x) as usize] = if x < 2 || y < 2 || x + 2 >= pw || y + 2 >= ph {
                    235
                } else if ((x / 2 + y / 2) % 2) == 0 {
                    190
                } else {
                    40
                };
            }
        }
        patch
    }

    /// 合成「编队屏」帧：400×300 **RGBA**（on_frame 的输入格式）底色 +
    /// 按素材声明位置画好的徽章。与 percept_targets 里 t_squad_start 的
    /// 锚点/偏移严格一致，解算才能命中。
    pub(super) fn squad_frame() -> (Vec<u8>, u32, u32) {
        let (fw, fh) = (400u32, 300u32);
        let patch = badge_patch();
        let (pw, ph) = (16u32, 12u32);
        let cx = fw as f64 - 439.0 / 1000.0 * fh.min(fw) as f64;
        let cy = fh as f64 - 275.0 / 1000.0 * fh.min(fw) as f64;
        let mut frame = vec![20u8; (fw * fh) as usize * 4];
        for i in 0..(fw * fh) as usize {
            frame[i * 4 + 3] = 255;
        }
        let ox = (cx - pw as f64 / 2.0).round() as usize;
        let oy = (cy - ph as f64 / 2.0).round() as usize;
        for y in 0..ph as usize {
            for x in 0..pw as usize {
                let v = patch[y * pw as usize + x];
                let i = ((oy + y) * fw as usize + ox + x) * 4;
                frame[i] = v;
                frame[i + 1] = v;
                frame[i + 2] = v;
                frame[i + 3] = 255;
            }
        }
        (frame, fw, fh)
    }

    pub(super) fn percept_rules() -> String {
        "home = all(t_home)\nsquad = all(t_squad_start)\n".to_string()
    }

    /// FFI 门面：Kotlin 视角完整一轮（边表驱动，无 should_issue/issue_current）。
    #[test]
    fn farm_engine_drives_full_round_through_ffi_surface() {
        let engine = FarmEngine::new(
            "farm_1_7".into(),
            FarmConfig { max_rounds: 1, initial_count: Some(30), ..Default::default() },
            0,
            percept_targets(),
            percept_rules(),
        ).unwrap();
        engine.calibrate_count(30);
        assert_eq!(engine.count_estimate(), 30);
        assert_eq!(engine.phase(), "nav");

        let mut now = 0u64;
        // 按屏序列走（不要按表行序：同一屏可能有多条自环边）
        for s in SCREENS_TO_BATTLE {
            now += 5_000;
            let t = engine.on_obs(Some(s.to_string()), true, now);
            assert_eq!(t.phase, "nav", "{s} 后应仍在导航");
            now += 5_000;
        }
        // 编队屏 → 开战（点击）。边是 TapTpl，走**带感知面**的真实路径：
        // 合成帧里画着 t_squad_start，解算出的落点就是点击落点（Kotlin 同款流程）。
        now += 10_000;
        let (frame, fw, fh) = squad_frame();
        let t = engine.on_frame(frame, fw, fh, true, now);
        assert!(matches!(t.action, Action::Tap { .. }), "编队屏应输出开战点击（TapTpl 解算）: {:?}", t.action);
        // 下一帧看到战斗屏 → 切相位并扣理智
        now += 10_000;
        let t = engine.on_obs(Some("battle".into()), true, now);
        assert_eq!(t.phase, "wait");
        assert_eq!(t.count, 24);
        now += 60_000;
        let t = engine.on_obs(Some("settlement".into()), true, now);
        assert_eq!(t.phase, "dismiss");
        assert!(matches!(t.action, Action::Tap { .. }));
        now += 4_000;
        let t = engine.on_obs(Some("ep01_map".into()), true, now);
        assert_eq!(t.rounds_done, 1);
        assert_eq!(t.phase, "done");
        assert_eq!(engine.rounds_done(), 1);
    }
}

#[cfg(test)]
mod router_safety_tests {
    use super::*;

    /// 路由层连续故障 → FAIL_SAFE（宁停不乱点）
    #[test]
    fn router_errors_escalate_to_failsafe() {
        struct BrokenRouter;
        impl Router for BrokenRouter {
            fn route(&mut self, _: Option<&str>, _: &Ctx) -> Result<Option<RouteOut>, String> {
                Err("boom".into())
            }
        }
        let mut f = FarmFSM::with_router(&FARM_1_7, FarmConfig::default(), 0, Box::new(BrokenRouter));
        let mut now = 0u64;
        for _ in 0..2 {
            now += 10_000;
            let d = f.on_obs(Obs { screen: Some("home"), changed: true, now_ms: now }, now);
            assert!(matches!(d.action, Action::Wait { .. }), "故障 1-2 次应暂等: {:?}", d.action);
        }
        now += 10_000;
        let d = f.on_obs(Obs { screen: Some("home"), changed: true, now_ms: now }, now);
        assert_eq!(d.action, Action::PauseCapture);
        assert_eq!(f.phase, Phase::FailSafe);
    }
}

#[cfg(test)]
mod frame_rate_tests {
    use super::*;
    use super::tests::{walk_to_squad, SCREENS_TO_BATTLE};

    #[test]
    fn interval_mapping_is_low_for_nav_idle_for_battle() {
        assert_eq!(FrameRateMode::Low.interval_ms(), 250);
        assert_eq!(FrameRateMode::Idle.interval_ms(), 1000);
    }

    /// plan §7.4：阶段转移即下发帧率模式。
    #[test]
    fn fsm_downsamples_during_battle_and_recovers_after() {
        let mut f = FarmFSM::new(&FARM_1_7, FarmConfig::default(), 0);
        assert_eq!(f.frame_rate_mode(), FrameRateMode::Low, "导航期应 LOW");

        // 走到战斗
        let mut now = 0u64;
        walk_to_squad(&mut f, &mut now);
        now += 5_000;
        f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        assert_eq!(f.frame_rate_mode(), FrameRateMode::Idle, "战斗期应降帧");

        // 结算 → 回地图（Nav）应恢复 LOW
        now += 120_000;
        f.on_obs(Obs { screen: Some("settlement"), changed: true, now_ms: now }, now);
        assert_eq!(f.frame_rate_mode(), FrameRateMode::Low, "结算期应恢复 LOW");
        now += 4_000;
        f.on_obs(Obs { screen: Some("ep01_map"), changed: true, now_ms: now }, now);
        assert_eq!(f.frame_rate_mode(), FrameRateMode::Low);
    }

    /// FAIL_SAFE 后应降到 IDLE（不再空转烧电）
    #[test]
    fn failsafe_downsamples() {
        let mut f = FarmFSM::new(&FARM_1_7,
            FarmConfig { wait_timeout_ms: 5_000, ..Default::default() },
            0,
        );
        let mut now = 0u64;
        walk_to_squad(&mut f, &mut now);
        now += 5_000;
        f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        now += 6_000;
        f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        assert_eq!(f.phase, Phase::FailSafe);
        assert_eq!(f.frame_rate_mode(), FrameRateMode::Idle);
    }

    /// FarmTick 携带档位，Kotlin 单次回调即可完成动作+降帧
    #[test]
    fn tick_carries_frame_rate() {
        let engine = FarmEngine::new(
            "farm_1_7".into(),
            FarmConfig::default(),
            0,
            super::ffi_tests::percept_targets(),
            super::ffi_tests::percept_rules(),
        )
        .unwrap();
        let t = engine.on_obs(None, true, 1_000);
        assert_eq!(t.frame_rate, FrameRateMode::Low);
        assert_eq!(engine.frame_rate(), FrameRateMode::Low);
    }
}

#[cfg(test)]
mod popup_strategy_tests {
    use super::*;

    /// 未知屏安全降级阶梯：仅在 8s 与 16s 各试探一次返回键（零盲点坐标），超 24s 停机。
    #[test]
    fn unknown_screen_escalation_fires_each_rung_once() {
        let mut f = FarmFSM::new(&FARM_1_7, FarmConfig::default(), 0);
        let mut now = 0u64;
        now += 5_000;
        f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now); // 未知起始
        let step = |f: &mut FarmFSM, now: &mut u64, dt: u64| {
            *now += dt;
            f.on_obs(Obs { screen: None, changed: true, now_ms: *now }, *now).action
        };

        // 8s 内只观察
        assert!(matches!(step(&mut f, &mut now, 5_000), Action::Wait { .. }));

        // 8-16s：第 1 次返回键试探，绝不盲点坐标
        assert_eq!(step(&mut f, &mut now, 4_000), Action::Back);
        assert!(
            matches!(step(&mut f, &mut now, 1_000), Action::Wait { .. }),
            "同一档位不得重发动作"
        );

        // 16-24s：第 2 次返回键试探
        assert_eq!(step(&mut f, &mut now, 7_000), Action::Back);
        assert!(matches!(step(&mut f, &mut now, 2_000), Action::Wait { .. }));

        // 超 24s 仍未恢复：FAIL_SAFE
        assert_eq!(step(&mut f, &mut now, 10_000), Action::PauseCapture);
        assert_eq!(f.phase, Phase::FailSafe);
    }

    /// 未知屏事件内一旦重新识别成功，降级档位必须归零。
    #[test]
    fn unknown_screen_ladder_resets_after_recovery() {
        let mut f = FarmFSM::new(&FARM_1_7, FarmConfig::default(), 0);
        let mut now = 0u64;
        now += 5_000;
        f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now);
        now += 9_000;
        assert_eq!(
            f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now).action,
            Action::Back
        );

        // 恢复识别 → 档位归零
        now += 1_000;
        let _ = f.on_obs(Obs { screen: Some("home"), changed: true, now_ms: now }, now);

        // 再次未知：应重新从观察窗开始，再走到第 1 档 Back
        now += 2_000;
        assert!(matches!(
            f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now).action,
            Action::Wait { .. }
        ));
        now += 9_000;
        assert_eq!(
            f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now).action,
            Action::Back
        );
    }
}

#[cfg(test)]
mod stop_reason_tests {
    use super::*;

    fn at(f: &mut FarmFSM, screen: &str, now: &mut u64) -> Decision {
        *now += 5_000;
        f.on_obs(Obs { screen: Some(screen), changed: true, now_ms: *now }, *now)
    }

    /// 停机原因必须是**类型化且可区分**的：不同原因指向完全不同的运维动作，
    /// 混成一句"停机"会让人每次从头猜。这里逐条走一遍主要停机路径。
    #[test]
    fn stop_reasons_are_distinct_per_failure_mode() {
        // 1) 未知屏超 45s → UnknownScreen
        let mut f = FarmFSM::new(&FARM_1_7, FarmConfig::default(), 0);
        let mut now = 0u64;
        f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now);
        now += 50_000;
        let d = f.on_obs(Obs { screen: None, changed: true, now_ms: now }, now);
        assert_eq!(d.action, Action::PauseCapture);
        assert_eq!(f.stop_reason(), Some(StopReason::UnknownScreen));

        // 2) 同一条边重发超限 → StepStuck
        let mut f = FarmFSM::new(
            &FARM_1_7,
            FarmConfig { step_retry_limit: 1, ..Default::default() },
            0,
        );
        let mut now = 0u64;
        for _ in 0..4 {
            at(&mut f, "stage_detail", &mut now);
        }
        assert_eq!(f.stop_reason(), Some(StopReason::StepStuck), "点了没反应应报 StepStuck");

        // 3) 轮数跑满 → RoundsDone（正常收工）
        let mut f = FarmFSM::new(
            &FARM_1_7,
            FarmConfig { max_rounds: 1, initial_count: Some(99), ..Default::default() },
            0,
        );
        let mut now = 0u64;
        for s in ["ep01_map", "stage_detail", "squad", "battle"] {
            at(&mut f, s, &mut now);
        }
        now += 30_000;
        f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        at(&mut f, "settlement", &mut now);
        at(&mut f, "ep01_map", &mut now);
        assert_eq!(f.phase, Phase::Done);
        assert_eq!(f.stop_reason(), Some(StopReason::RoundsDone));
        assert!(StopReason::RoundsDone.is_expected());

        // 4) 预算不足 → BudgetExhausted（正常收工），且**不是**故障
        let mut f = FarmFSM::new(
            &FARM_1_7,
            FarmConfig { initial_count: Some(3), cost_per_round: 6, ..Default::default() },
            0,
        );
        let mut now = 0u64;
        let d = at(&mut f, "stage_detail", &mut now);
        assert_eq!(f.phase, Phase::Done);
        assert_eq!(f.stop_reason(), Some(StopReason::BudgetExhausted));
        assert!(d.note.contains("预算不足"), "note 应说明原因: {}", d.note);
        assert!(StopReason::BudgetExhausted.is_expected());

        // 5) 战斗超时 → BattleTimeout
        let mut f = FarmFSM::new(
            &FARM_1_7,
            FarmConfig { wait_timeout_ms: 10_000, ..Default::default() },
            0,
        );
        let mut now = 0u64;
        at(&mut f, "battle", &mut now);
        now += 20_000;
        f.on_obs(Obs { screen: Some("battle"), changed: true, now_ms: now }, now);
        assert_eq!(f.stop_reason(), Some(StopReason::BattleTimeout));
    }

    /// 每种原因都要有面向人的提示，且不应只是复述现象。
    #[test]
    fn every_reason_has_an_actionable_hint() {
        for r in [
            StopReason::RoundsDone,
            StopReason::BudgetExhausted,
            StopReason::UnknownScreen,
            StopReason::StepStuck,
            StopReason::BattleTimeout,
            StopReason::DismissTimeout,
            StopReason::RouterError,
        ] {
            let h = r.hint();
            assert!(!h.is_empty(), "{r:?} 缺提示");
            assert!(h.chars().count() >= 8, "{r:?} 的提示太短，几乎没信息量: {h}");
        }
        assert!(!StopReason::UnknownScreen.is_expected());
        assert!(!StopReason::StepStuck.is_expected());
    }
}

#[cfg(test)]
mod content_task_tests {
    use super::*;
    use super::tests::project;

    /// 一个**结构完全不同**的第二个任务：没有导航循环、没有战斗等待、没有结算，
    /// 决策完全由"感知内容字段"驱动。它存在的意义是证明 ADR-0003 的核心主张——
    /// **新增任务 = 新增 TaskDef + 边表，引擎一行不改**。
    ///
    /// 招募就是这种形状：看界面上的标签列表做选择（标签由 OCR/模板填进字段），
    /// 选完点确认就结束。这里用一个玩具任务把形状固定下来，等 OCR 接线后把真实
    /// 屏名与坐标填进去即可。
    static CONTENT_TASK: TaskDef = TaskDef {
        name: "content_like_recruit",
        nav: &[
            // 有"高级资深干员"标签 → 走 6★ 组合分支
            Transition {
                from: "recruit",
                when: Cond::FieldContains("高级资深干员"),
                act: NavAct::Tap { pos: px(100, 100) },
                to: "picked_six",
                settle_ms: 300,
            },
            // 否则走常规组合（默认分支放最后）
            Transition {
                from: "recruit",
                when: Cond::Always,
                act: NavAct::Tap { pos: px(200, 200) },
                to: "picked_normal",
                settle_ms: 300,
            },
        ],
        wait_screens: &[],
        dismiss_screens: &[],
        dismiss_tap: px(0, 0),
        done_screens: &["picked_six", "picked_normal"],
        budget_gates: &[],
        complete_screens: &["picked_six", "picked_normal"],
    };

    fn drive(fields: &[&str]) -> (Decision, Phase) {
        let mut f = FarmFSM::new(&CONTENT_TASK, FarmConfig::default(), 0);
        let fields: Vec<String> = fields.iter().map(|s| s.to_string()).collect();
        let d = f.on_obs_view_fields(
            Obs { screen: Some("recruit"), changed: true, now_ms: 1_000 },
            1_000,
            None,
            &fields,
        );
        (d, f.phase)
    }

    /// 同一屏、同一引擎，仅凭内容字段走出不同的边。
    #[test]
    fn content_fields_select_different_edges() {
        let (d, _) = drive(&["高级资深干员", "输出"]);
        assert_eq!(d.action, tap_px(100, 100), "读到高资标签应走 6★ 分支");

        let (d, _) = drive(&["输出", "治疗"]);
        assert_eq!(d.action, tap_px(200, 200), "没有高资应走常规分支");
    }

    /// **没有内容就不放行**：字段为空时 FieldContains 一律为假，落到默认分支；
    /// 这正是"宁停不乱点"在内容依赖场景下的落点（拿不到标签就不赌高资）。
    #[test]
    fn empty_fields_never_satisfy_content_conditions() {
        let ctx = Ctx { screen: Some("recruit"), sanity: None, round: 0, retries: 0, fields: &[], batch: 1, frame: (NAV_BASE_W, NAV_BASE_H) };
        assert!(!Cond::FieldContains("高级资深干员").eval(&ctx));
        let (d, _) = drive(&[]);
        assert_eq!(d.action, tap_px(200, 200), "无内容应落默认分支，而不是猜高资");
    }

    /// 第二个任务能跑到终态：说明"一轮完成"的收尾逻辑对非农场形状同样成立。
    #[test]
    fn second_task_shape_reaches_done_without_engine_changes() {
        let mut f = FarmFSM::new(
            &CONTENT_TASK,
            FarmConfig { max_rounds: 1, ..Default::default() },
            0,
        );
        let mut now = 0u64;
        let fields = vec!["高级资深干员".to_string()];
        now += 1_000;
        f.on_obs_view_fields(
            Obs { screen: Some("recruit"), changed: true, now_ms: now },
            now,
            None,
            &fields.clone(),
        );
        now += 1_000;
        f.on_obs(Obs { screen: Some("picked_six"), changed: true, now_ms: now }, now);
        assert_eq!(f.phase, Phase::Done);
        assert_eq!(f.stop_reason(), Some(StopReason::RoundsDone));
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;

    fn fsm(batch: u32, count: Option<u32>) -> FarmFSM {
        FarmFSM::new(
            &FARM_1_7,
            FarmConfig {
                batch_size: batch,
                initial_count: count,
                max_rounds: 10,
                ..Default::default()
            },
            0,
        )
    }

    fn at(f: &mut FarmFSM, screen: &str, now: &mut u64) -> Decision {
        *now += 5_000;
        f.on_obs(Obs { screen: Some(screen), changed: true, now_ms: *now }, *now)
    }

    /// 滑轨相关位置的**基准像素**。注意 Action::Tap 携带的是**归一化坐标**，
    /// 比较时必须经 tap_px 换算——测试助手一开始把像素常量直接跟归一化坐标比，
    /// 于是"明明开始了行动却判成没开始"（踩过一次，别再把单位搞混）。
    const SLIDER_ROWS: [u32; 3] = [582, 494, 406];
    const OPEN: (u32, u32) = (2160, 1000);
    const CLOSE: (u32, u32) = (700, 305);
    const START: (u32, u32) = (2463, 1088);

    fn is_tap_on(a: &Action, p: (u32, u32)) -> bool {
        super::tests::approx_tap(a, p.0, p.1)
    }

    /// 在关卡页把阶梯走完，返回 (阶梯内动作序列, 是否到达"开始行动")。
    fn run_ladder(f: &mut FarmFSM, now: &mut u64) -> (Vec<Action>, bool) {
        let mut out = Vec::new();
        for _ in 0..20 {
            let d = at(f, "stage_detail", now);
            eprintln!("LADDER {} {:?} | {}", out.len(), d.action, d.note);
            let a = d.action.clone();
            if is_tap_on(&a, START) {
                return (out, true);
            }
            out.push(a);
        }
        (out, false)
    }

    /// **默认（batch = 1）行为必须与改造前一致**：关卡页直接点开始行动，阶梯一步都不参与。
    /// 这是"零改动"的回归防线。
    #[test]
    fn single_round_path_is_untouched() {
        let mut f = fsm(1, Some(999));
        let mut now = 0u64;
        let d = at(&mut f, "stage_detail", &mut now);
        assert!(
            super::tests::approx_tap(&d.action, 2463, 1088),
            "batch=1 应直接开始行动: {:?} ({})",
            d.action,
            d.note
        );
    }

    /// 阶梯形状：开列表 → 上拖饱和 → 点 (b-1) 次（每次一行位）→ 关列表 → 开始行动。
    /// 点击次数必须**精确**等于 ceil((b-1)/3)：多一次多打一场，少一次少打一场。
    #[test]
    fn ladder_shape_and_tap_count_match_batch_size() {
        for b in [2u32, 3, 4, 5, 7, 10] {
            let mut f = fsm(b, Some(9999));
            let mut now = 0u64;
            let (seq, started) = run_ladder(&mut f, &mut now);
            assert!(started, "batch={b} 应在阶梯结束后开始行动");

            assert!(
                seq.first().map(|a| is_tap_on(a, OPEN)).unwrap_or(false),
                "batch={b} 首步应是开列表: {seq:?}"
            );
            assert!(
                matches!(seq.get(1), Some(Action::Swipe { .. })),
                "batch={b} 第二步应是上拖饱和: {seq:?}"
            );
            assert!(
                seq.last().map(|a| is_tap_on(a, CLOSE)).unwrap_or(false),
                "batch={b} 末步应是关列表: {seq:?}"
            );

            // 阶梯内的点击 = 全部 Tap 里去掉开列表与关列表
            let taps: Vec<Action> = seq
                .iter()
                .filter(|a| matches!(a, Action::Tap { .. }) && !is_tap_on(a, OPEN) && !is_tap_on(a, CLOSE))
                .cloned()
                .collect();
            let expect_taps = ((b - 1) as f64 / 3.0).ceil() as usize;
            assert_eq!(taps.len(), expect_taps, "batch={b} 的点击次数不符: {taps:?}");
            for a in &taps {
                assert!(
                    SLIDER_ROWS.iter().any(|r| is_tap_on(a, (2160, *r))),
                    "batch={b} 出现了行位之外的点击: {a:?}"
                );
            }
        }
    }

    /// 理智不够就**收敛批次**，而不是硬设大次数打到一半卡住：
    /// 设 10 但只够 3 轮 → 实际按 3 走（点 1 次）。
    #[test]
    fn batch_is_capped_by_affordable_sanity() {
        // 20 理智 / 每轮 6 → 负担得起 3 轮
        let mut f = fsm(10, Some(20));
        assert_eq!(f.batch(), 3, "应收敛到理智可负担的轮数");

        let mut now = 0u64;
        let (seq, started) = run_ladder(&mut f, &mut now);
        assert!(started);
        let taps = seq.iter().filter(|a| matches!(a, Action::Tap { .. }) && !is_tap_on(a, OPEN) && !is_tap_on(a, CLOSE)).count();
        // 收敛到 3 轮：从饱和的 ×1 只需点 1 次（×2 → ×3）
        assert_eq!(taps, 1, "收敛到 3 轮应只点 1 次行位");
    }

    /// 计数语义：**一批 = N 轮**。开打时一次扣整批资源，收尾时一次记 N 轮——
    /// 因为游戏内部连打，中途不再经过我们的记账点。
    #[test]
    fn one_batch_credits_n_rounds_and_n_costs() {
        let mut f = fsm(3, Some(100));
        let mut now = 0u64;
        at(&mut f, "ep01_map", &mut now);
        let (_, started) = run_ladder(&mut f, &mut now);
        assert!(started);
        at(&mut f, "squad", &mut now);
        // 进战斗：资源一次扣 3 轮
        at(&mut f, "battle", &mut now);
        assert_eq!(f.count_estimate(), Some(100 - 3 * 6), "开打应一次扣整批资源");
        assert_eq!(f.rounds_done(), 0, "轮数在收尾时才记");
        // 收尾：一次记 3 轮
        at(&mut f, "settlement", &mut now);
        let d = at(&mut f, "ep01_map", &mut now);
        assert_eq!(f.rounds_done(), 3, "一批应记 3 轮");
        assert!(d.note.contains("轮"), "note: {}", d.note);
    }

    /// `Cond::All` 的语义：全真才真，空列表视为真。
    #[test]
    fn all_cond_requires_every_clause() {
        let ctx = Ctx { screen: Some("x"), sanity: Some(5), round: 0, retries: 1, fields: &[], batch: 3, frame: (NAV_BASE_W, NAV_BASE_H) };
        assert!(Cond::All(&[Cond::Always, Cond::RetriesBelow(2)]).eval(&ctx));
        assert!(!Cond::All(&[Cond::Always, Cond::RetriesBelow(1)]).eval(&ctx), "有一项不成立就应整体为假");
        assert!(Cond::All(&[]).eval(&ctx), "空合取视为成立");
        assert!(Cond::BatchAbove(2).eval(&ctx));
        assert!(!Cond::BatchAbove(3).eval(&ctx));
    }

    /// 边身份显式化后的关键性质：**同一屏、同样动作、连发多次的阶梯不再被误判成卡住**。
    /// 这是改造前会 FAIL_SAFE 的场景（实测第 3 档炸），必须钉住。
    #[test]
    fn repeated_identical_taps_are_not_mistaken_for_stuck() {
        let mut f = fsm(10, Some(9999));
        let mut now = 0u64;
        let (seq, started) = run_ladder(&mut f, &mut now);
        assert!(started, "连发同位置点击不应升级 FAIL_SAFE");
        assert_ne!(f.phase, Phase::FailSafe, "note 链: {seq:?}");
        // batch=10 的第 1/2/3 段点击都落在同一个行位（上方 3 行）——正是"动作相同、边不同"
        let repeated = seq.iter().filter(|a| is_tap_on(a, (2160, 406))).count();
        assert_eq!(repeated, 3, "batch=10 应有三次同位置点击（分属三条边）");
    }
}

#[cfg(test)]
mod coord_tests {
    use super::*;

    /// 锚定坐标的**意图**：界面框体在任意宽高比上按 Unity CanvasScaler(Expand, 16:9) 锚定。
    ///
    /// 宽屏（>=16:9）尺度退化为 fh，窄横屏（4:3 平板）按 fw * 9 / 16 等比缩放，
    /// 确保按钮框体在 4:3 / 16:9 / 20:9 / 21:9 / 真机 2656×1220 全部命中按钮中心。
    #[test]
    fn anchored_positions_follow_the_edge_across_aspect() {
        let p = rel("rb", -158, -108); // 关卡页「开始行动」
        for (fw, fh) in [(2656u32, 1220u32), (2560, 1440), (2048, 1536), (1600, 720)] {
            let (nx, ny) = p.resolve(fw, fh);
            let s = (fh as f64).min(fw as f64 * 9.0 / 16.0);
            let want_x = (fw as f64 - 158.0 / 1000.0 * s) / fw as f64;
            let want_y = (fh as f64 - 108.0 / 1000.0 * s) / fh as f64;
            assert!((nx - want_x).abs() < 1e-9 && (ny - want_y).abs() < 1e-9, "{fw}x{fh}");
        }
        // 基准设备上的往返：锚定解算应回到当初实测的那个像素（容差 1px 量级——
        // 千分比是把像素往返成整数存的，必然有末位舍入）
        let (nx_base, ny_base) = p.resolve(2656, 1220);
        assert!((nx_base - 2463.0 / 2656.0).abs() < 1e-3, "x 往返: {nx_base}");
        assert!((ny_base - 1088.0 / 1220.0).abs() < 1e-3, "y 往返: {ny_base}");
    }

    /// 内容坐标（关卡节点）仍走基准像素：它在地图上随内容移动，没有锚定公式成立。
    #[test]
    fn content_positions_keep_pixel_basis() {
        let p = px(1215, 350);
        for (fw, fh) in [(2656u32, 1220u32), (2560, 1440)] {
            let (nx, ny) = p.resolve(fw, fh);
            assert!((nx - 1215.0 / 2656.0).abs() < 1e-9, "内容坐标不应随帧尺寸变化");
            assert!((ny - 350.0 / 1220.0).abs() < 1e-9);
        }
    }
}

#[cfg(test)]
mod farm_last_stage_tests {
    use super::*;

    fn at(f: &mut FarmFSM, screen: &str, now: &mut u64) -> Decision {
        *now += 5_000;
        f.on_obs(Obs { screen: Some(screen), changed: true, now_ms: *now }, *now)
    }

    /// 端到端完整一轮：home → terminal → stage_detail → squad_prebattle → battle_running → battle_result_win → stage_detail。
    #[test]
    fn full_round_happy_path_uses_canonical_states() {
        let mut f = FarmFSM::new(
            &FARM_LAST_STAGE,
            FarmConfig { cost_per_round: 18, max_rounds: 2, initial_count: Some(40), ..Default::default() },
            0,
        );
        f.set_frame_dims(1920, 1080);
        let mut now = 0u64;

        let d1 = at(&mut f, "home", &mut now);
        assert!(matches!(d1.action, Action::Tap { .. }), "home 应点终端: {:?}", d1);
        assert!(d1.note.contains("terminal"));

        let d2 = at(&mut f, "terminal", &mut now);
        assert!(matches!(d2.action, Action::Tap { .. }), "terminal 应点前往上一次作战: {:?}", d2);
        assert!(d2.note.contains("stage_detail"));

        let d3 = at(&mut f, "stage_detail", &mut now);
        assert!(matches!(d3.action, Action::Tap { .. }), "stage_detail 应点开始行动: {:?}", d3);
        assert!(d3.note.contains("squad_prebattle"));

        let d4 = at(&mut f, "squad_prebattle", &mut now);
        assert!(matches!(d4.action, Action::Tap { .. }), "squad_prebattle 应点橙色开始行动: {:?}", d4);
        assert!(d4.note.contains("battle_running"));

        let d5 = at(&mut f, "battle_running", &mut now);
        assert!(matches!(d5.action, Action::Wait { .. }));
        assert_eq!(f.phase, Phase::Wait);
        assert_eq!(f.count_estimate(), Some(22));

        let d6 = at(&mut f, "battle_result_win", &mut now);
        assert!(matches!(d6.action, Action::Tap { .. }));
        assert_eq!(f.phase, Phase::Dismiss);

        // 结算返回 stage_detail：完成第 1 轮，切回 Nav
        let d7 = at(&mut f, "stage_detail", &mut now);
        assert_eq!(f.rounds_done(), 1);
        assert_eq!(f.phase, Phase::Nav);
        assert_eq!(d7.action, Action::DoNothing);

        // 下一帧仍在 stage_detail（剩 22 >= 18），继续打第 2 轮
        let d8 = at(&mut f, "stage_detail", &mut now);
        assert!(matches!(d8.action, Action::Tap { .. }), "第 2 轮应直接从 stage_detail 开打");
    }

    /// 遇到理智药恢复弹窗且未开代充 → 立即干净收工（BudgetExhausted），绝不点确认。
    #[test]
    fn sanity_refill_potion_stops_cleanly_when_refill_disabled() {
        let mut f = FarmFSM::new(&FARM_LAST_STAGE, FarmConfig { allow_refill: false, ..Default::default() }, 0);
        let mut now = 0u64;
        let d = at(&mut f, "sanity_refill_potion", &mut now);
        assert_eq!(f.phase, Phase::Done);
        assert_eq!(f.stop_reason(), Some(StopReason::BudgetExhausted));
        assert_eq!(d.action, Action::DoNothing);
    }

    /// 代理指挥失误或战斗失败 → 立即 FAIL_SAFE 停机（BattleFailed）。
    #[test]
    fn proxy_mistake_and_battle_fail_trigger_immediate_failsafe() {
        for bad in ["battle_proxy_mistake_dialog", "battle_result_fail"] {
            let mut f = FarmFSM::new(&FARM_LAST_STAGE, FarmConfig::default(), 0);
            let mut now = 0u64;
            at(&mut f, "battle_running", &mut now);
            assert_eq!(f.phase, Phase::Wait);
            let d = at(&mut f, bad, &mut now);
            assert_eq!(f.phase, Phase::FailSafe, "{bad} 必须立即停机");
            assert_eq!(d.action, Action::PauseCapture);
            assert_eq!(f.stop_reason(), Some(StopReason::BattleFailed));
        }
    }

    /// P0 防护：结算期间切入非预期已知弹窗（如 dialog_confirm / mall_credit_buy_popup）绝不盲点 dismiss_tap。
    #[test]
    fn dismiss_refuses_blind_tap_on_unexpected_known_screen() {
        for bad in ["dialog_confirm", "mall_credit_buy_popup"] {
            let mut f = FarmFSM::new(&FARM_LAST_STAGE, FarmConfig::default(), 0);
            let mut now = 0u64;
            at(&mut f, "battle_result_win", &mut now);
            assert_eq!(f.phase, Phase::Dismiss);
            let d = at(&mut f, bad, &mut now);
            assert_eq!(f.phase, Phase::FailSafe, "结算期遇 {bad} 不得盲点");
            assert_eq!(d.action, Action::PauseCapture);
            assert_eq!(f.stop_reason(), Some(StopReason::UnknownScreen));
        }
    }

    /// P1 防护：过渡加载态（Head B is_loading_trans）持续超 45s 必触发 LoadingTimeout，杜绝死等。
    #[test]
    fn loading_trans_times_out_after_45s() {
        let mut f = FarmFSM::new(&FARM_LAST_STAGE, FarmConfig::default(), 0);
        let d1 = f.on_loading_frame(1_000, "loading", 0.99, 0.99, 12.0);
        assert!(matches!(d1.action, Action::Wait { .. }));
        assert_eq!(f.phase, Phase::Nav);
        let d2 = f.on_loading_frame(47_000, "loading", 0.99, 0.99, 12.0);
        assert_eq!(d2.action, Action::PauseCapture);
        assert_eq!(f.phase, Phase::FailSafe);
        assert_eq!(f.stop_reason(), Some(StopReason::LoadingTimeout));
    }

    /// P1 防护：战斗等待期遇异常已知屏时返回键按 4s 节流，绝不以帧率连发。
    #[test]
    fn wait_phase_back_is_throttled() {
        let mut f = FarmFSM::new(&FARM_LAST_STAGE, FarmConfig::default(), 0);
        let mut now = 10_000u64;
        f.on_obs(Obs { screen: Some("battle_running"), changed: true, now_ms: now }, now);
        assert_eq!(f.phase, Phase::Wait);
        // 首帧异常屏：超过节流窗发 1 次 Back
        now += 5_000;
        let d1 = f.on_obs(Obs { screen: Some("dialog_confirm"), changed: true, now_ms: now }, now);
        assert_eq!(d1.action, Action::Back);
        // 500ms 后仍在节流窗内：必须 Wait 而非狂按 Back
        now += 500;
        let d2 = f.on_obs(Obs { screen: Some("dialog_confirm"), changed: true, now_ms: now }, now);
        assert!(matches!(d2.action, Action::Wait { .. }), "应节流等待: {:?}", d2);
    }

    /// 子地图抽屉未打开时：stage_map → Back → terminal → 前往上一次作战。
    #[test]
    fn stage_map_recovers_via_back_to_terminal() {
        let mut f = FarmFSM::new(&FARM_LAST_STAGE, FarmConfig::default(), 0);
        let mut now = 0u64;
        let d = at(&mut f, "stage_map", &mut now);
        assert_eq!(d.action, Action::Back);
        assert!(d.note.contains("terminal"));
    }
}
