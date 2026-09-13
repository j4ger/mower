# 真机调试工作台（面板 + CLI）

> 真机 Only（不引入模拟器）。本文是**操作参考**；设计原理见 plan.md（§3/§4/§7），
> 真机踩坑记录见 [real-device-debug-2026-09-09](real-device-debug-2026-09-09.md)。

调试有两条通道，共享同一套机内状态（`RuntimeBus`）：

1. **App 面板**（机上）：运行页看状态，调试页看事件流水 + 手动动作；
2. **宿主机 CLI**（`mowerctl.sh`）：adb 广播直达 App 内部，不依赖截图/模拟点击。

## App 面板与悬浮层

面板分两页，但**状态信息始终在顶部可见**（切到调试页也不会"看不见现在在做什么"）：
顶栏左侧是状态灯 + 一句话 + 关键数字（屏幕 / 轮数 / 理智 / 批次）。

### 运行页

视觉中心是**一枚大圆按钮**，任何状态下圆上只有一件事可做（一键除草）：

1. **待命**——绿色「开始除草」，点按直接进授权流程开跑；无障碍未开启时按钮
   置灰并写明原因。
2. **运行中**——圆内是状态字 + 第 N/M 轮，外环是轮次进度并带呼吸；点按 = 暂停。
   「停止除草」降级为圆下一行小字（防误触）。
3. **已暂停**——琥珀「继续除草」，点按恢复并回到游戏（面板展开即暂停的语义不变：
   帧流关断 + 手势取消，恢复即重同步）。
4. **已收工 / 已停机**——点按复位；停机时上方保留一条说明卡：**原因与下一步动作**
   （文案来自 Rust 侧类型化的 `StopReason`），并提示现场已落盘（`mowerctl.sh fail`
   拉取）。

其余信息全部降级：**出战设置**（入场理智 / 最大轮数 / 批次次数）折叠成一行摘要，
点开才是步进行，**运行中锁定**并标注"下次启动生效"；就绪检查（无障碍 / 感知素材）
**只在缺项时出现**；概览数字与客户端选择收进折叠「详情」，跑过一次才有内容。

### 调试页

- **手动动作**：返回键 / 转储帧 / 重建农场 / 暂停 / 继续——全部走生产同一无障碍通道
  （`tapNow` 无随机延迟），可单独验证注入链路。另有 M1 回环心跳开关。
- **感知素材**：农场是否可用、最近识别屏、帧尺寸、最近转储路径，以及采集/验收命令提示。
- **事件流水**：屏幕识别变化、FSM 决策、看门狗转移、FAIL_SAFE 等关键事件的环形缓冲
  （最近 200 条），**倒序**显示（最新一条始终在视线里），与 logcat 同源。

### 悬浮层：状态胶囊（单窗口）

游戏画面**不画任何边框**（用户反馈：丑、且被手机圆角切角，2026-09-13 删除）。
状态提示全部收进一颗 46dp 的状态胶囊——它常驻（待机也在，否则游戏里无处可点）：

- **环色 = 状态**：绿=除草中 / 琥珀=暂停·绕行 / 红=停机 / 灰=待命（与面板同一套 `stateColor`）；
- **动画 = 紧急度**：除草中环带轻微呼吸（活着但不抢戏）；停机时红环闪烁
  （唯一要抢注意力的状态）；暂停/待命静止；
- **交互**：单击展开横向操作条（暂停/继续 · 面板 · 停止，6 秒自动收起，
  展开方向自动避开吸附边）；拖动移动并吸附最近的左右边缘（位置记忆在
  `SharedPreferences`，旋转后自动夹回屏内）；长按直接暂停/继续（不经面板）。

实现要点（都是踩过的坑）：

- **触摸器每个分支必须 `return true`**：在 MOVE 未超 touchSlop 时返回 false 会切断
  事件流——UP 收不到（单击失效）、moved 恒 false（拖动失效），整颗球变摆设
  （2026-09-14 修复）。单击因此要在 UP 里手动 `performClick`。
- 单窗口即可：旧版拆两个窗口是因为全屏描边必须 `FLAG_NOT_TOUCHABLE`（窗口级，
  整窗不收触摸），边框删掉后这个约束不存在了。
- 覆盖层参数仍需 `FLAG_LAYOUT_IN_SCREEN | NO_LIMITS | 挖孔 ALWAYS`，旋转后重挂一次
  （球的记忆位置要按新方向夹回屏内）。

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
| `fail` | 拉取最近一次停机现场（`fail_*.txt` + 随附几帧）——排查停机原因的第一现场 |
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

### 感知素材：目标（`.tgt`）与屏幕规则（ADR-0004）

识别不再是"整屏指纹投票"，而是**目标 + 布尔规则**：屏幕 X = "只属于 X 的那些东西在不在"。

- **目标**（`training/perception/targets/*.tgt`）：一块参考素材 + 搜索域 + 策略 + 验收。
  位置元数据一律是**短边 S 的千分比**（锚点 + 偏移 + 尺寸），所以同一份素材能在
  不同尺寸与比例的设备上使用；素材可带 mask 遮蔽动画区/随机立绘。
- **规则**（`training/perception/screens.rules`）：
  `stage_detail = all(t_stage_node, t_start_action)`、`ep01_map = all(t_stage_node, not(t_start_action))`。
  组合原语只有 `all / any / not`（**前缀式**，没有中缀 `and/or`）；`not` 用于区分
  "同屏不同态"（地图 vs 地图+面板）。

```bash
# 1. 取帧（真实设备）或生成合成帧（无设备时回归用）
training/collect/mowerctl.sh dump && adb pull <设备上的最新帧> /tmp/
uv run --with pillow training/collect/synth_frames.py /tmp/synth   # 合成：两套尺寸+比例、含 not 区分

# 2. 裁目标素材（工具自动生成锚点/偏移/尺寸元数据，并报方差/饱和）
uv run --with pillow training/collect/percept.py cut /tmp/frame_<n>.png t_start_action \
    1170 511 1304 575 --anchor rb --out training/perception/targets/t_start_action.tgt

# 3. 离线验收（跑的是**生产匹配器**，不是另写一遍 Python）
uv run --with pillow training/collect/percept.py frames /tmp/frames_png /tmp/frames
nix develop -c cargo build --release --manifest-path mower-core/Cargo.toml --bin percept_eval
uv run --with pillow training/collect/percept.py eval \
    training/perception/targets training/perception/screens.rules /tmp/frames

# 4. 推到设备（免重装，秒级生效）
training/collect/mowerctl.sh sync && training/collect/mowerctl.sh reload
```

**验收口径**（不符就别上机）：

- 每屏 precision/recall 必须全对；允许"该弃权时弃权"（期望屏写 `unknown` 的帧）；
- 命中 margin 应显著高于素材声明的门槛（实测合成回归 0.28~0.68 对门槛 0.10）；
- eval 退出码非零表示有未过线帧，可直接接进脚本/CI 当门槛。

**素材不入库**（与 `training/data/`、`training/packs/` 同策略）：`.tgt` 内是游戏画面
派生的亮度面。仓库里没有素材时农场会**拒绝启动**并明确报"缺感知素材"——这是有意的：
没有目标就无法识别，硬跑只会一路未知屏升到 FAIL_SAFE，不如当面说清。

`cargo test` 会校验本地素材可解析、方差达标、无重名（目录不存在则跳过），
### 停机原因与失败现场

停机是**类型化**的（`StopReason`），每种原因对应不同的下一步动作；面板会直接显示，
`status` 也会带上 `stop=`：

| 原因 | 含义 | 下一步 |
|---|---|---|
| `RoundsDone` / `BudgetExhausted` | 正常收工（轮数跑满 / 理智不足） | 无事 |
| `UnknownScreen` | 认不出画面（含战斗中出现的意外屏） | 看失败落帧，补素材或加规则 |
| `StepStuck` | 动作发出后画面没变化（点了没反应） | 查该步的点击目标是否过时 |
| `BattleTimeout` | 战斗长时间未结束 | 确认代理指挥能通关、阵容没变 |
| `DismissTimeout` | 结算页退不出去 | 可能是多页摘要或点击位置不对 |
| `RouterError` | 路由层连续报错 | 查 `task_1_7.lua` 或边表 |

**停机时自动落盘最近几帧 + 一份文本说明**（`fail_<时间戳>.txt` 与随附 PNG），
所以不必再靠"复现 + 手工 dump"：

```bash
training/collect/mowerctl.sh fail     # 拉到 ${TMPDIR:-/tmp}/mower-fail 并打印说明
```

文本里带 `phase / screen / rounds / count / stop / hint / note`，比图片更重要——
它把"为什么停、该怎么办"直接写在现场旁边。留存帧数见 `FAIL_RING_FRAMES`
（每帧 3.2MB，取 4 是因为关键是"失败那一刻 + 前一两帧的转场"）。

并钉住"亮度公式与采集工具逐位一致"（`percept.py --self-test` 用同一基准）。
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
#### 阈值自标定（素材一多就别再手挑）

`threshold`/`margin` 不该靠猜。用已标注的帧跑自标定，它会给出**分数分离度**与建议值：

```bash
uv run --with pillow training/collect/percept.py sweep \
    training/perception/targets training/perception/screens.rules /tmp/frames
```

分组依据是**规则极性**（`all(t_a, not(t_b))` → t_a 应出现、t_b 不应出现），所以不需要
逐目标人工标注。输出三列：该出现帧上的**最低分**、不该出现帧上的**最高分**、以及建议的
`threshold`/`margin`（阈值取两侧中点，margin 取观察到的最小值的一半）。

两点必须知道：

- 建议只在两侧**确实可分**时给出；不可分会直接标"不可分"——那说明素材选得不好
  （该出现的分不高，或不该出现的分很高），应当**换素材区域或加 mask**，别靠调阈值硬凑；
- 帧集没覆盖"该目标不应出现"的情况时，阈值建议只是**下界**（只能从命中侧压下来）。
  所以要故意采一些干扰帧（其他界面、弹窗、战斗中）进验收集。
### 坐标写法：界面框体用锚定，内容用像素

`NavAct` 的坐标有两种写法（Rust 侧 `Pos`，Lua 侧 `tap_rel` / `tap`）：

| 写法 | 用于 | 例 |
|---|---|---|
| `rel(anchor, dx, dy)` | **界面框体**：按钮/面板/滑轨。挂在屏幕某条边或中心上 | `rel("rb", -158, -108)` = 关卡页「开始行动」 |
| `px(x, y)` | **内容**：可平移地图上的关卡节点、轮播卡片 | `px(1215, 350)` = EP01 地图上的 1-7 节点 |

`anchor` 取 `lt/tc/rt/lc/c/rc/lb/bc/rb`；`dx/dy` 是**短边千分比**偏移（向内为负）。

**为什么必须分两种**：按宽高各自归一化只解决*缩放*，不解决*锚定*。同一个右侧按钮
（向内偏 0.4×短边）套用归一化后的偏差实测：

| 设备 | 比例 | 偏差 | 影响 |
|---|---|---|---|
| 2400×1080 / 1600×720 | 2.22:1 | 6–9px | 可忽略 |
| 2560×1440 | 1.78:1 | **106px** | 大按钮还能中，小控件会错 |
| 2048×1536 | 1.33:1 | **238px** | 基本必错 |

批次设置滑轨的**行距只有 88px**——所以在 16:9 上按宽高归一化会**点错行**。
界面框体必须按锚点算；内容坐标没有锚定公式成立，继续用像素基准。

落地要点：`Pos::resolve(fw, fh)` 用**当帧尺寸**解算（`Ctx.frame`，由 `on_frame` 每帧更新；
无帧路径用 NAV 基准，于是"基准设备行为"始终是默认参照）。Lua 侧 `tap_rel/swipe_rel`
用**同一套算式**（等价性测试护航）；注意 **Lua 砂箱不暴露 `string` 库**（只有 TABLE|MATH），
所以辅助函数用查表而不是 `string.find`——写脚本时别依赖它。
