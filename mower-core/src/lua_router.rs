//! 实验分支：Lua 决策路由器（variant A'）。
//!
//! 分工边界（本实验的核心假设）：
//! - **Lua 只出路由行**：给观测与上下文，返回 `{action, to, settle_ms}` 或 nil；
//! - **安全壳留 Rust**：阶段编排、settle 窗口、重试上限、未知屏升级、FAIL_SAFE
//!   全部不变——脚本没有能力绕过它们（它拿不到时间、拿不到状态、拿不到副作用）。
//!
//! 砂箱要点（spike 实测，2026-09-10）：
//! - `Lua::unsafe_new()` 会加载**全量标准库**（io/os 都在）——不是砂箱；
//! - 正确做法：`unsafe_new_with(StdLib 白名单)` + 创建后**显式擦除**
//!   `dofile/loadfile/load` 等 base 注入的全局（白名单挡不住它们）；
//! - 死循环用指令预算 hook 打断（约 0.1–0.3ms 生效），错误上抛即 FAIL_SAFE。

use mlua::{HookTriggers, Lua, LuaOptions, StdLib, Value};
use std::sync::Arc;

use crate::Action;
use crate::farm::{Ctx, Router, RouteOut, NAV_BASE_H, NAV_BASE_W};

/// 每次脚本调用的指令预算：正常路由 <1k 指令；死循环在第 100k 条被打断。
const INSTRUCTION_BUDGET: u32 = 100_000;

/// 白名单（运行期合成）：table（构造返回表）+ math（坐标算术）。io/os/string 一律不挂。
fn lua_libs() -> StdLib {
    StdLib::TABLE | StdLib::MATH
}

/// 创建后擦除残留全局：base 注入的编译入口与随机性来源。
const SCRUB: &[&str] = &[
    "dofile", "loadfile", "load", "print", "collectgarbage",
    "rawset", "newproxy",
];

pub struct LuaRouter {
    lua: Arc<Lua>, // send feature：跨线程安全（UniFFI 对象要求）
}

impl LuaRouter {
    /// 编译脚本并注入辅助函数。语法错 / 缺 `route` 函数 → Err（调用方降级静态表）。
    pub fn new(script: &str) -> Result<Self, String> {
        let lua = unsafe { Lua::unsafe_new_with(lua_libs(), LuaOptions::default()) };
        for g in SCRUB {
            lua.globals()
                .set(*g, Value::Nil)
                .map_err(|e| format!("scrub {g}: {e}"))?;
        }
        // 基准常量注入：脚本用**基准像素**书写路由行（与 docs/device/battleflow-1-7.md
        // 逐条对照），由 Rust 侧统一归一化——换算点不因路由源而改变。
        lua.globals().set("NAV_BASE_W", NAV_BASE_W as i64).map_err(|e| e.to_string())?;
        lua.globals().set("NAV_BASE_H", NAV_BASE_H as i64).map_err(|e| e.to_string())?;
        lua.load(HELPERS).exec().map_err(|e| format!("helpers: {e}"))?;
        lua.load(script).exec().map_err(|e| format!("script: {e}"))?;
        if lua.globals().get::<mlua::Function>("route").is_err() {
            return Err("脚本缺少全局 route(obs, ctx) 函数".into());
        }
        // 指令预算 hook：任何单次调用超过预算 → Err 上抛（FSM 计错 → FAIL_SAFE）
        lua.set_hook(
            HookTriggers { every_nth_instruction: Some(INSTRUCTION_BUDGET), ..Default::default() },
            |_lua, _debug| Err(mlua::Error::runtime("lua: instruction budget exceeded")),
        );
        Ok(LuaRouter { lua: Arc::new(lua) })
    }
}

const HELPERS: &str = r#"
tap_px = function(x, y, to, settle_ms)
  return { action = "tap", x = x / NAV_BASE_W, y = y / NAV_BASE_H, to = to, settle_ms = settle_ms }
end
swipe_px = function(x0, y0, x1, y1, ms, to, settle_ms)
  return { action = "swipe", x0 = x0 / NAV_BASE_W, y0 = y0 / NAV_BASE_H,
           x1 = x1 / NAV_BASE_W, y1 = y1 / NAV_BASE_H, ms = ms, to = to, settle_ms = settle_ms }
end
back_px = function(to, settle_ms)
  return { action = "back", to = to, settle_ms = settle_ms }
end
-- 模板定位点击（ADR-0003）：name=模板名，x/y 为基准像素先验中心；
-- 安全壳在帧上现场解算，未命中按守卫失败处理（不盲点先验）
tap_tpl = function(name, x, y, to, settle_ms)
  return { action = "tap_tpl", name = name,
           px = x / NAV_BASE_W, py = y / NAV_BASE_H, to = to, settle_ms = settle_ms }
end
"#;

impl Router for LuaRouter {
    /// 调脚本 `route(obs, ctx)`，解析返回表。任何脚本层错误都上抛给 FSM 计错。
    fn route(&mut self, screen: Option<&str>, ctx: &Ctx) -> Result<Option<RouteOut>, String> {
        let lua = self.lua.clone();
        let route = lua
            .globals()
            .get::<mlua::Function>("route")
            .map_err(|e| format!("lua: route 缺失 {e}"))?;

        let obs = lua.create_table().map_err(|e| e.to_string())?;
        obs.set("screen", screen).map_err(|e| e.to_string())?;
        obs.set("changed", true).map_err(|e| e.to_string())?;
        let c = lua.create_table().map_err(|e| e.to_string())?;
        c.set("sanity", ctx.sanity).map_err(|e| e.to_string())?;
        c.set("round", ctx.round).map_err(|e| e.to_string())?;
        c.set("retries", ctx.retries).map_err(|e| e.to_string())?;
        // 感知内容字段：脚本据此做内容相关决策（如招募选标签），
        // 与 Rust 侧 Cond::FieldContains 同一份数据、同一套语义。
        let fields = lua.create_table().map_err(|e| e.to_string())?;
        for (i, f) in ctx.fields.iter().enumerate() {
            fields.set(i + 1, f.as_str()).map_err(|e| e.to_string())?;
        }
        c.set("fields", fields).map_err(|e| e.to_string())?;
        // 本批次实际轮数（1 = 逐轮）：脚本据此决定是否走连续作战的设置阶梯。
        // 与 Rust 侧 Cond::BatchAbove 同一份数据、同一套语义。
        c.set("batch", ctx.batch).map_err(|e| e.to_string())?;

        // nil → None（无可用转移）；否则必须是完整路由行
        let out: Option<mlua::Table> = route.call((obs, c)).map_err(|e| format!("lua: {e}"))?;
        out.map(|t| parse_route(&t)).transpose()
    }
}

/// 返回表 → RouteOut。缺字段 / 非法值一律 Err（宁停不乱点：不猜）。
fn parse_route(t: &mlua::Table) -> Result<RouteOut, String> {
    let get_f = |k: &str| -> Result<f64, String> {
        match t.get::<mlua::Value>(k).map_err(|e| e.to_string())? {
            Value::Number(n) => Ok(n),
            Value::Integer(i) => Ok(i as f64),
            _ => Err(format!("lua: {k} 需为数字")),
        }
    };
    let action_kind: String = t.get("action").map_err(|_| "lua: 缺字段 action".to_string())?;
    let to: String = t.get("to").map_err(|_| "lua: 缺字段 to".to_string())?;
    let settle_ms = get_f("settle_ms")? as u64;
    use crate::farm::RouteAct;
    let act = match action_kind.as_str() {
        "tap" => RouteAct::Act(Action::Tap { x: get_f("x")?, y: get_f("y")? }),
        "swipe" => RouteAct::Act(Action::Swipe {
            x0: get_f("x0")?,
            y0: get_f("y0")?,
            x1: get_f("x1")?,
            y1: get_f("y1")?,
            ms: get_f("ms")? as u32,
        }),
        "back" => RouteAct::Act(Action::Back),
        "tap_tpl" => RouteAct::TapTpl {
            name: t.get("name").map_err(|_| "lua: 缺字段 name".to_string())?,
            prior: (get_f("px")?, get_f("py")?),
        },
        other => return Err(format!("lua: 未知动作 {other}")),
    };
    Ok(RouteOut { act, to, settle_ms, edge: None })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 脚本试图逃逸砂箱：所有副作用入口必须不可见
    #[test]
    fn sandbox_blocks_all_side_effect_globals() {
        let router = LuaRouter::new("function route() return nil end").unwrap();
        for name in ["io", "os", "dofile", "loadfile", "load", "require", "print"] {
            let v: Value = router.lua.globals().get(name).unwrap();
            assert!(matches!(v, Value::Nil), "全局 {name} 未被隔离");
        }
    }

    /// 死循环：被指令预算打断；打断后 state 可复用（下一帧路由不报错）
    #[test]
    fn runaway_script_is_interrupted_and_state_survives() {
        let mut router = LuaRouter::new(
            "function route(o) if o.screen == 'loop' then while true do end end return nil end",
        )
        .unwrap();
        let ctx = Ctx { screen: None, sanity: None, round: 0, retries: 0, fields: &[], batch: 1 };
        let err = router
            .route(Some("loop"), &ctx)
            .expect_err("死循环应上抛预算错误");
        assert!(err.contains("budget"), "{err}");
        // 中断后 state 仍可用
        assert_eq!(router.route(Some("home"), &ctx), Ok(None));
    }
}
