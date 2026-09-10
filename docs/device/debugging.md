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
| `ping` | 无障碍真实可用性探测（`probeBack`），判断注入通道是否真通 |
| `capture` | 一键走完「拉起面板 → 授权 → 选**单应用**捕获 → 选明日方舟」，免去每次 5 步手工点按 |
| `stop` | 停止捕获服务 |
| `logs [n]` / `follow` | 最近 / 持续盯 `Mower:I` 日志 |
| `a11y` | 检查并恢复无障碍声明（MIUI 游戏加速抢占的自愈） |

取回转储帧：`adb pull $(mowerctl.sh screen 里报告的路径) .`（目录为
`/sdcard/Android/data/dev.j4ger.mower/files/`，每 200 帧也会自动落一帧）。

配套脚本：

- `deploy.sh`：构建 → 安装 → 恢复无障碍 → 拉起 App（重装会清无障碍，必跑）；
- `debug_pipeline.sh`：每 2s 保活无障碍（绕过 MIUI 游戏加速抢占），长跑必开；
- `fingerprint.py`：从转储帧采屏幕指纹条目（`--self-test` 校验与 Rust 逐位一致）；
- `make_template.py`：从转储帧裁定位模板（`.tpl`）。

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

# 5. 一键授权 + 开始捕获（自动拉起游戏；授权弹窗由脚本代为点按）
training/collect/mowerctl.sh capture

# 6. 宿主机观察
training/collect/mowerctl.sh follow       # 或 logs 100 / events 50 / screen

# 7. 卡住时：dump 帧 → 离线分析是「没识别」还是「点空了」
training/collect/mowerctl.sh dump
adb pull "$(adb shell ls -t /sdcard/Android/data/dev.j4ger.mower/files/*.png | head -1)" /tmp/
uv run --with pillow training/collect/fingerprint.py /tmp/frame_<n>.png <假定屏名>   # 只看分数
```

### 捕获必须选「单应用」

MediaProjection 弹窗里要选**共享一个应用 → 明日方舟**，不要选整屏：

- 我们的状态边框与 App 面板都是系统 overlay，**整屏捕获会把它们录进帧**，污染
  指纹（左上/右上锚区实测偏移 8~10 bit），而且边框颜色随 FSM 状态变（绿/琥珀/红），
  等于让指纹依赖决策状态；
- 单应用捕获只含游戏窗口，overlay 天然被排除，指纹与「面板不被录进帧流」的设计一致。

`mowerctl.sh capture` 已按这套选择自动点按。

### 指纹失效与刷新（写路由前必做）

指纹条目与采集条件强相关（分辨率、是否有 overlay、游戏内动画相位）。换采集模式或
游戏版本更新后，旧条目会**整屏级**失配。判定与刷新：

```bash
# 判定：拿一帧看最近邻与各锚区汉明距离（容差 6/64，命中线 3/4 锚区）
uv run --with pillow training/collect/fingerprint.py /tmp/frame_<n>.png <假定屏名>
# 刷新：确认画面与标注无误后追加为新变体（同屏多变体，任一变体命中即算命中）
uv run --with pillow training/collect/fingerprint.py /tmp/frame_<n>.png <屏名> \
    --db app/src/main/assets/screen_db.txt --append
```

标注前**务必先看帧**：识别分数可能对两个屏都很接近，标错会污染指纹库。

### 模板定位（`.tpl`）

动作要「找到才点」时用 `tap_tpl(名字, 先验x, 先验y, to, settle)`（坐标是基准像素
先验，安全壳按先验 ±3×模板尺寸搜索，未命中按守卫失败处理，绝不盲点先验）：

```bash
# 1. dump 两帧（确认目标区域在动画帧间是否稳定；可用逐像素差值挑稳定区）
# 2. 裁模板（工具会报方差与饱和告警，并打印先验坐标）
uv run --with pillow training/collect/make_template.py <frame.png> x0 y0 x1 y1 <名字> \
    training/templates/<名字>.tpl
# 3. 把输出里的先验坐标填进 NAV 表 / task_1_7.lua 的 tap_tpl
```

`cargo test` 会校验本地 `training/templates/` 下的所有 `.tpl` 可解析、方差达标、无重名
（目录不存在则跳过）。

**模板不入库**，与 `training/data/`、`training/packs/` 同一策略：`.tpl` 里是游戏画面
派生的亮度面，属采集素材。运行时由 `mowerctl.sh sync` 推到设备外部目录加载
（`readTemplates()` 外部目录优先），所以仓库里没有 .tpl 也能正常构建与运行，
只是没有模板可用（`tap_tpl` 会按守卫失败停机）。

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
`training/templates/` 下的 .tpl（从 dump 帧裁剪，格式见 ADR-0003）。当前本地已采
`ep01_card`（轮播 EP01 卡片），其余待采；未用模板的动作仍是坐标行。

阶段词汇（壳的五阶段，面板/日志通用）：
`nav` 导航 → `wait` 战斗中 → `dismiss` 结算退出 → `done` 完成 /
`failsafe` 停机。

## 已知边界（联调期）

- **开始/授权必须人在机上**：CLI 只能控制运行中的会话（Android 14+ 禁止复用
  授权 Intent）。`mowerctl.sh capture` 用 UI 自动化代点了弹窗，但设备必须解锁亮屏。
- **farm_on/off、sanity、rounds 是启动参数**：运行中改动不生效（建流时已固化）。
- **`dump` 需要活的帧流**：暂停（INTERACTIVE）时没有「下一帧」，请求会静默落空；
  转储文件按帧号命名（`frame_<n>.png`），取最新那一个而不是 `frame_1.png`。
- **指纹库需要随采集模式重新校准**：见上文「指纹失效与刷新」。
- **MIUI 会冻结后台的我们**：HyperOS 的 greezer 把进程放进冻结列表后，广播（CLI
  命令）被拒投递、帧处理与注入一并停摆；实测**建流前空转**最容易被冻，捕获真正跑起来
  后不再出现。省电策略「无限制」+ 自启动均已开启仍会被冻，故联调时保持帧流在跑。
  判据：`adb shell dumpsys greezer | grep "Frozen processes"` 里有本进程 pid。
