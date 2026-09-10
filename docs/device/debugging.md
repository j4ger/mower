# 真机调试工作台（面板 + CLI）

> 真机 Only（不引入模拟器）。本文是**操作参考**；设计原理见 plan.md（§3/§4/§7），
> 真机踩坑记录见 [real-device-debug-2026-09-09](real-device-debug-2026-09-09.md)。

调试有两条通道，共享同一套机内状态（`RuntimeBus`）：

1. **App 面板**（机上）：运行页看状态，调试页看事件流水 + 手动动作；
2. **宿主机 CLI**（`mowerctl.sh`）：adb 广播直达 App 内部，不依赖截图/模拟点击。

## App 面板

### 运行页

- **状态卡**：当前消息 + 农场进度（阶段徽标 / 轮数 / 理智 / 进度条）+ 最近识别的
  屏幕指纹 id + 帧统计。`未识别（UNKNOWN）` 表示 T1 指纹库没有命中——优先排查
  指纹库覆盖（真机联调中 `ep_intro`、退出确认框仍未入库）。
- **就绪卡**：无障碍服务是硬前置，未开启时给直达设置入口。
- **任务卡**：刷理智开关、入场理智、最大轮数——**启动后锁定**（`FarmConfig`
  在建流时一次性读取），改参数先停止。
- **展开即暂停**：运行期间从桌面/通知栏/边框把手打开面板 = 自动进入 INTERACTIVE
  （帧流关断 + 手势取消）；收起面板（或 10 分钟超时）恢复并重同步。

### 调试页

- **手动动作**：点中心 / 返回键 / 暂停 / 恢复 / 转储帧——全部走生产同一无障碍
  通道（`tapNow` 无随机延迟），可单独验证注入链路。
- **事件流水**：屏幕识别变化、FSM 决策（阶段 + note + 动作）、看门狗转移、
  FAIL_SAFE 等关键事件的环形缓冲（最近 200 条），与 logcat 同源。
- **CLI 速查**：常用命令摘录。

## 宿主机 CLI

入口：`training/collect/mowerctl.sh`（adb / 设备自动探测，`DEV`、`ADB_BIN` 可覆盖）。

| 命令 | 作用 |
|---|---|
| `status` | 状态快照：capturing / farm / phase / round / sanity / screen / frames / taps |
| `screen` | 当前识别屏 id + 最近转储路径 |
| `events [n]` | 机内事件流水（调试页同源），默认 20 条 |
| `farm_on` / `farm_off` | 刷理智模式（下次启动生效） |
| `sanity N` / `rounds N` | 入场理智 / 最大轮数（下次启动生效） |
| `pause` / `resume` | INTERACTIVE 暂停 / 恢复（等价面板展开/收起） |
| `dump` | 转储下一帧 PNG 到 app 外部私有目录，路径见 `screen` |
| `reload` | 热换决策路由脚本（实验分支：外部 `task_1_7.lua` 优先，免重装） |
| `tap x y` | 立即注入点击（无随机延迟） |
| `swipe x0 y0 x1 y1 ms` | 注入滑动 |
| `back` | 系统返回键 |
| `stop` | 停止捕获服务 |
| `logs [n]` / `follow` | 最近 / 持续盯 `Mower:I` 日志 |
| `a11y` | 检查并恢复无障碍声明（MIUI 游戏加速抢占的自愈） |

取回转储帧：`adb pull $(mowerctl.sh screen 里报告的路径) .`（目录为
`/sdcard/Android/data/dev.j4ger.mower/files/`，每 200 帧也会自动落一帧）。

配套脚本：

- `deploy.sh`：构建 → 安装 → 恢复无障碍 → 拉起 App（重装会清无障碍，必跑）；
- `debug_pipeline.sh`：每 2s 保活无障碍（绕过 MIUI 游戏加速抢占），长跑必开。

## 一次完整的真机联调流程

```bash
# 0. 宿主机：进 devShell，连设备
nix develop
adb devices                      # 确认设备在线

# 1. 构建 + 部署（重装后无障碍会被系统清除，deploy 会恢复）
cd mower-core && ./build-android.sh && cd ..
training/collect/deploy.sh

# 2. 机上：开无障碍（若 deploy 恢复失败，App 面板会给设置入口）
training/collect/mowerctl.sh a11y    # CLI 侧核对/恢复声明
training/collect/mowerctl.sh ping    # probeBack=true 才算真可用

# 3. 长跑前开保活（另一个终端）
training/collect/debug_pipeline.sh &

# 4. 配参数（下次启动生效）
training/collect/mowerctl.sh rounds 3      # 联调期建议 1-3 轮
training/collect/mowerctl.sh sanity 82

# 5. 机上面板点「开始除草」→ 授权捕获 → 自动拉游戏
#    （MediaProjection 授权必须人在机上点，CLI 无法代办）

# 6. 宿主机观察
training/collect/mowerctl.sh follow       # 或 logs 100 / events 50 / screen

# 7. 卡住时：dump 帧 → 回放比对指纹
training/collect/mowerctl.sh dump
training/collect/mowerctl.sh screen       # 取路径
adb pull <路径> . && tools/replay ...
```

## 决策路由（实验分支：`experiment/lua-decision`）

农场决策的路由来源有两个后端（`mowerctl.sh status` 里 `available` 与
App 日志会报告 `route=static/lua`）：

- **static（默认）**：`mower-core/src/farm.rs` 的 `NAV_1_7` 静态边表；
- **lua（实验）**：`app/src/main/assets/task_1_7.lua`——与静态表逐行等价
  （测试 `lua_routes_match_static_routes` 护航），改脚本后
  `adb push task_1_7.lua /sdcard/Android/data/dev.j4ger.mower/files/` +
  `mowerctl.sh reload` 即热换，不重装、不重新授权（引擎重建，进度归零）。

**动作写法演进（ADR-0003 定位器管线）**：脚本里坐标行
`tap_px(x, y, to, settle)` 写的是 2656×1220 基准像素；模板行
`tap_tpl(name, x, y, to, settle)` 由安全壳在帧上现场解算——**命中才点
解算位置**，未命中按守卫失败处理（绝不盲点先验）。模板包 =
`assets/templates/*.tpl`（从 dump 帧裁剪，格式见 ADR-0003），当前为空包，
真机采集后逐行把坐标行替换为 `tap_tpl`（轮播 EP01 卡片优先）。

阶段词汇（壳的五阶段，面板/日志通用）：
`nav` 导航 → `wait` 战斗中 → `dismiss` 结算退出 → `done` 完成 /
`failsafe` 停机。

## 已知边界（联调期）

- **开始/授权必须人在机上**：CLI 只能控制运行中的会话（Android 14+ 禁止复用
  授权 Intent）。
- **farm_on/off、sanity、rounds 是启动参数**：运行中改动不生效（建流时已固化）。
- **指纹库缺口**：`ep_intro`（EP 卡片介绍页）、退出确认框未入库，路过时识别为
  UNKNOWN 走未知屏升级策略——这是当前「跑不通整轮」的主要嫌疑点。
