-- 1-7 刷理智路由脚本（实验分支：Lua 决策路由，docs/device/debugging.md 与 ADR-0003 配套）
--
-- 约定：
--   全局函数 route(obs, ctx) -> {action=..., to=..., settle_ms=...} 或 nil
--     obs:  { screen: string?, changed: bool }   screen=nil 表示未识别（未知屏）
--     ctx:  { sanity: number?（nil = 未校准）, round: number, retries: number }
--   动作：tap { x,y } / swipe { x0,y0,x1,y1,ms } / back —— 全部归一化 [0,1]
--   坐标书写用 tap_px/swipe_px（Rust 注入的基准像素换算，与
--   docs/device/battleflow-1-7.md 逐条对照，基准 2656×1220）
--   settle_ms：发出后等待转场的核验窗口（重复观测会被 Rust 壳节流）
--   模板定位（ADR-0003，推荐新写法）：tap_tpl(name, x, y, to, settle_ms)，
--     x/y 为基准像素先验中心；安全壳在帧上现场解算模板，**命中才点解算位置**，
--     未命中按守卫失败处理（绝不盲点先验）。模板包 = training/templates/（本地采集素材，不入库），由 mowerctl.sh sync 推到设备。
--   本表当前全部为坐标行（模板素材待真机采集后逐行替换为 tap_tpl）。

local function tap(x, y, to, settle_ms) return tap_px(x, y, to, settle_ms) end
local function swipe(x0, y0, x1, y1, ms, to, settle_ms)
  return swipe_px(x0, y0, x1, y1, ms, to, settle_ms)
end

-- 与 Rust Cond::SanityAtLeast 同语义：未校准（nil）视为满足
local function sanity_ok(c, n) return c.sanity == nil or c.sanity >= n end

function route(obs, c)
  local s = obs.screen
  if s == nil then return nil end

  if s == "home" then
    return tap_rel("rt", -522, 199, "terminal", 2500)
  end

  if s == "terminal" then
    return tap_rel("lb", 539, -70, "maintheme", 2500)
  end

  -- 主题曲轮播 → 点中间的章节卡，进**该章**的介绍页（进到哪章不重要，下面翻页回退）。
  -- 旧「归位 + 点 EP01 卡」的前提（轮播停在最左端）实测不成立：轮播停在账号当前
  -- 章节且不吃注入滑动（2026-09-13，docs/device/real-device-collect-2026-09-13.md）。
  -- 卡片横向位置仍随轮播状态变，点空会 StepStuck 带帧停机——待真机复核换目标定位。
  if s == "maintheme" then
    return tap_rel("c", -138, 74, "ep_intro", 3500)
  end

  -- 章节介绍页（非 EP01）→ 点左侧邻章回退一章（翻页器自动重新居中）。
  -- 与静态表同理拆成重试窗口行：同一条边连续重发 > step_retry_limit 会 StepStuck，
  -- 而这里本来就要重发到翻到 EP01 为止；行切换即换边身份、重发计数清零。
  -- ep_intro / ep01_intro 的区分由规则（t_ep01_title 有无）判定，「翻到 EP01 为止」
  -- 的停的条件就是屏幕识别本身。
  if s == "ep_intro" then
    local r = c.retries
    if r < 3 then return tap_rel("lb", 217, -119, "ep_intro", 1500) end
    if r < 6 then return tap_rel("lb", 217, -119, "ep_intro", 1500) end
    if r < 9 then return tap_rel("lb", 217, -119, "ep_intro", 1500) end
    if r < 12 then return tap_rel("lb", 217, -119, "ep_intro", 1500) end
    if r < 15 then return tap_rel("lb", 217, -119, "ep_intro", 1500) end
    if r < 18 then return tap_rel("lb", 217, -119, "ep_intro", 1500) end
    -- 窗口耗尽仍不在 EP01：继续点，让同边守卫触发 StepStuck FAIL_SAFE（该停了）
    return tap_rel("lb", 217, -119, "ep_intro", 1500)
  end

  if s == "ep01_intro" then
    -- 前往章节（2026-09-13 实测按钮中心 (2380,1040)，与旧值差 20px 内）
    return tap_rel("rb", -226, -148, "ep01_map", 3500)
  end

  if s == "ep01_map" then
    -- 素材定位：写死坐标实测漂过 215px（地图平移态）；t_stage_1_7_node 已采集
    return tap_tpl("t_stage_1_7_node", 1430, 375, "stage_detail", 3000)
  end

  if s == "stage_detail" then
    -- 连续作战的批次设置阶梯（与 NAV 表逐行等价）。
    -- 交互实测见 docs/device/real-device-debug-2026-09-11.md §12：控件点开是滚轮，
    -- 高亮行固定、行距已知，拖动会饱和而"点高亮行上方第 k 行"精确 +k，
    -- 所以是"开列表 → 上拖饱和 → 逐次 +1 → 关列表"。
    -- batch <= 1（默认逐轮）时这些行全部不参与，行为与改造前一致。
    local r, b = c.retries, c.batch
    if r < 1 and b > 1 then return tap_rel("rb", -407, -180, "stage_detail", 700) end
    if r < 2 and b > 1 then return swipe_rel("rt", -407, 549, "rt", -407, 123, 400, "stage_detail", 700) end
    -- 第 1 段（×1 → ×2/×3/×4）；段内降序门控，先试最大的
    if r < 3 and b > 3 then return tap_rel("rt", -407, 333, "stage_detail", 700) end
    if r < 3 and b > 2 then return tap_rel("rt", -407, 405, "stage_detail", 700) end
    if r < 3 and b > 1 then return tap_rel("rt", -407, 477, "stage_detail", 700) end
    -- 第 2 段（×4 → ×5/×6/×7）
    if r < 4 and b > 6 then return tap_rel("rt", -407, 333, "stage_detail", 700) end
    if r < 4 and b > 5 then return tap_rel("rt", -407, 405, "stage_detail", 700) end
    if r < 4 and b > 4 then return tap_rel("rt", -407, 477, "stage_detail", 700) end
    -- 第 3 段（×7 → ×8/×9/×10）
    if r < 5 and b > 9 then return tap_rel("rt", -407, 333, "stage_detail", 700) end
    if r < 5 and b > 8 then return tap_rel("rt", -407, 405, "stage_detail", 700) end
    if r < 5 and b > 7 then return tap_rel("rt", -407, 477, "stage_detail", 700) end
    -- 关列表：按阶梯结束位置分三档（见静态表注释），每档只发一次
    if r < 4 and b > 1 then return tap_rel("lt", 574, 250, "stage_detail", 700) end
    if r < 5 and b > 4 then return tap_rel("lt", 574, 250, "stage_detail", 700) end
    if r < 6 and b > 7 then return tap_rel("lt", 574, 250, "stage_detail", 700) end
    if sanity_ok(c, 6) then return tap_rel("rb", -158, -108, "squad", 4000) end
    return nil -- 理智不足：交给安全壳收工（不在脚本里赌点击）
  end

  if s == "squad" then
    -- 橙色「开始行动」按钮素材定位（t_squad_start，分离带 0.748，全库最稳）
    return tap_tpl("t_squad_start", 2120, 884, "battle", 4000)
  end

  return nil
end
