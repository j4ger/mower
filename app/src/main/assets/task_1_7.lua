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

  -- 主题曲轮播：点标签归位 → 模板定位 EP01 卡片。
  -- 注意别在这里加「向右拖」：那个手势是唤出左侧章节抽屉，会把界面遮住
  -- （真机实测 2026-09-11）；卡片位置本身由 tap_tpl 现场解算。
  if s == "maintheme" then
    if c.retries < 1 then return tap_rel("lt", 352, 279, "maintheme", 2000) end
    -- 素材未采，先用实测坐标；采到 ep01_card 素材后换回：
    -- return tap_tpl("ep01_card", 1600, 680, "ep_intro", 3500)
    return tap_rel("rc", -866, 57, "ep_intro", 3500)
  end

  if s == "ep_intro" then
    return tap_rel("rb", -229, -166, "ep00_map", 3500)
  end

  if s == "ep00_map" then
    -- 切 EPISODE 01：落地的是 EP01 章节介绍页（EP00=序章 0-x，EP01=主线的 1-x）
    return tap_rel("rb", -142, -125, "ep01_intro", 3500)
  end

  if s == "ep01_intro" then
    return tap_rel("rb", -229, -166, "ep01_map", 3500)
  end

  if s == "ep01_map" then
    return tap(1215, 350, "stage_detail", 3000)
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
    return tap_rel("rb", -467, -277, "battle", 4000)
  end

  return nil
end
