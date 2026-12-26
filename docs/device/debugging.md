# 除草机 v2 调试工作台（面板 + CLI + Waydroid）

> 本文为 v2 架构的操作参考；架构设计见本地 `plan.md` 与 [ADR-0006](../adr/0006-v2-daily-pipeline-and-safety.md)，
> 新增任务开发规范见 [dev-guide.md](../dev-guide.md)。

调试共有两条通道，共享同一份机内状态（`RuntimeBus`）：
1. **App 面板**（机上）：运行页编排日常与查看待关注事项，调试页切换影子模式、发手动动作与看事件流水；
2. **宿主机 CLI**（[scripts/mowerctl.sh](../../scripts/mowerctl.sh)）：经显式广播直达 `ControlReceiver`，不依赖截图或模拟点击。

---

## 1. App 面板与悬浮状态胶囊

### 运行页（`RunScreen`）
- **顶部状态行**：状态灯（单一真相源字形：`待/导/战/结/招/领/完/缓/停`）+ 当前任务名称 + 步骤进度 + 识别屏 + 实时理智。
- **待关注事项卡片（`AttentionCard`）**：仅当存在非阻塞保留项时出现（例如公招命中「高级资深干员」/「资深干员」），展示级别标签与详情；同时在收工/停机后推送一条 `mower_attention` 渠道的系统汇总通知。
- **日常计划折叠卡**：可开关「签到/邮件/每日任务」「公开招募」「刷理智」，并配置入场理智初值（进入 `stage_detail` 后自动由异步 `PP-OCRv4` 校准）与最大轮数；运行中自动锁定。
- **停机 / 收工卡片**：展示 Rust 侧类型化 `StopReason` 提示与各项任务执行报告（`✓ / – / ✗`）；异常停机时自动落盘最近 4 帧与诊断文本。
- **英雄圆按钮**：待命 =「开始除草」；运行中 = 进度环 +「暂停」；暂停 = 琥珀「继续除草」；收工/停机 =「点按复位」。

### 调试页（`DebugScreen`）
- **手动动作**：返回键 / 转储帧 / 热更计划 / 暂停 / 继续，全部复用生产无障碍注入通道；另有 M1 回环心跳开关。
- **感知引擎 · v2**：展示推理后端摘要（`UiEncoder v1.1 (82 屏 / 233 原型) + PP-OCRv4(async)`）、当前识别屏、帧尺寸，以及**影子模式开关**（开启后实时热更新，只识别与写日志，绝不点屏）。
- **事件流水**：按去重后的状态/动作转移倒序记录最近 200 条事件，与 `mowerctl.sh events` 同源。

### 悬浮状态胶囊
- 46 dp 单窗口常驻悬浮球（无全屏边框），环色四态（绿=运行 / 琥珀=暂停 / 红=停机闪烁 / 灰=待命）。
- 单击展开横向快捷条（暂停/继续 · 打开面板 · 停止），长按直接暂停/继续，拖动自动吸附屏幕左右缘。

---

## 2. 宿主机 CLI（`scripts/mowerctl.sh`）

自动探测 `adb` 与在线设备（可用 `DEV=<serial>` 覆盖）：

| 命令 | 作用 |
|---|---|
| `status` | 完整状态快照（推理后端 / 当前任务 / 阶段 / 实时理智 / 识别屏 / 待关注数 / 停机原因） |
| `screen` | 当前识别屏 id 与最近一次转储路径 |
| `events [n]` | 机内事件流水（默认 20 条） |
| `shadow_on` / `shadow_off` | 热切换影子模式（~3 ms，不重加载 ONNX Session） |
| `plan [--stage 1-7] [--no-recruit] ...` | 运行中热更新日常计划（免重加载 ONNX） |
| `sanity N` / `rounds N` | 调整入场理智初值与刷理智最大轮数 |
| `pause` / `resume` | INTERACTIVE 暂停（关断帧流 + 取消手势）与重同步恢复 |
| `reload` | 用当前面板参数热更新 `MowerEngine` 日常计划 |
| `sync <overlay_prototypes.json>` | 推送增量原型文件到设备外部覆盖目录 |
| `fail` | 拉取最近一次停机现场（`fail_*.txt` + 最近 4 帧）到 `/tmp/mower-fail` |
| `dump` / `grab <标签> [目录]` | 转储下一帧 PNG 并可选拉回宿主机 |
| `tap x y` / `swipe ...` / `back` | 立即经无障碍通道注入动作 |
| `ping` / `a11y` | 探测无障碍可用性（`probeBack`）或恢复 MIUI 抢占后的无障碍声明 |
| `capture` / `stop` | 一键授权启动单应用捕获 / 停止捕获服务 |
| `logs [n]` / `follow` | 查看或实时跟踪 `Mower:I` 日志 |

> 注意：Android 8+ 隐式广播会被系统拦截，手动调用 `adb shell am broadcast` 时必须带上显式组件 `-n dev.j4ger.mower/.input.ControlReceiver`（`scripts/mowerctl.sh` 已内置）。

---

## 3. 真机调试流程

```bash
# 1. 编译原生库并生成 UniFFI 绑定（真机只需 arm64-v8a）
nix develop -c sh -c 'cd mower-core && ./build-android.sh'

# 2. 一键构建、安装、拉起 App 并恢复无障碍
nix develop .#android -c scripts/deploy.sh

# 3. 核验无障碍真通（probeBack=true）
scripts/mowerctl.sh ping

# 4. MIUI / HyperOS 长跑前另开终端保活无障碍（防游戏加速抢占）
scripts/keep_a11y.sh &

# 5. 先影子模式试跑一轮，再关闭影子模式正式执行
scripts/mowerctl.sh shadow_on
scripts/mowerctl.sh capture
scripts/mowerctl.sh follow
```

### 真机已知注意事项
- **MediaProjection 选「共享一个应用 → 明日方舟」**：避免把系统状态栏和除草机自身悬浮球录进帧。
- **HyperOS / MIUI 后台冻结（greezer）**：捕获未建流时后台易被冻结导致广播无响应，启动捕获保持帧流运行即可避免；排查命令 `adb shell dumpsys greezer | grep "Frozen processes"`。
- **重装清除无障碍**：`scripts/deploy.sh` 会先拉起 App 3 秒后再写入 `enabled_accessibility_services`，仅写入本服务自身（组合写法会被 MIUI 吞掉）。

---

## 4. Waydroid 本地联调与多比例测试

Waydroid 仅作本地开发/采集调试容器（所有主动点击测试均在**小号**上进行）：

```bash
# 1. 同时编译 arm64-v8a 与 x86_64（绕过 Waydroid libndk 下 JNA 崩溃）
nix develop -c sh -c 'cd mower-core && MOWER_BUILD_X86_64=1 ./build-android.sh'

# 2. 构建并安装到 Waydroid
nix develop .#android -c scripts/deploy.sh 192.168.240.112:5555

# 3. 观察日志与热更计划
DEV=192.168.240.112:5555 scripts/mowerctl.sh status
DEV=192.168.240.112:5555 scripts/mowerctl.sh shadow_on
```

**多比例 Profile 切换铁律**：在 Waydroid 中切换分辨率（`16:9` / `4:3` / `20:9` 挖孔 / `21:9`）或开关 `cutout.emulation.hole` 前，**绝不在游戏运行时直接 `am force-stop`**（B 服 SDK `sm-thread-http2` 残留易致 `InputDispatcher` 卡死）。正确顺序为：
`waydroid session stop` → 重启 `waydroid show-full-ui` → 设置 `wm size` / `wm density` / `cutout` → 启动明日方舟。

---

## 5. 类型化停机原因（`StopReason`）

| 代码 | 语义 | 建议处理 |
|---|---|---|
| `RoundsDone` | 达到设定最大轮数（预期收工） | 无需处理 |
| `BudgetExhausted` | 理智不足（刷理智任务级收工，不中断后续领任务） | 可调大入场理智或等待回复 |
| `DangerScreen` | 命中高危/付费/账户红线（1 帧零延迟熔断 + 取消在途手势） | 检查游戏当前是否误入商城/设置/源石碎石页 |
| `UnknownScreen` | 持续无法识别当前界面 | 运行 `scripts/mowerctl.sh fail` 看落帧，必要时补 `overlay_prototypes.json` |
| `StepStuck` | 同一导航边/动作连续多次无变化 | 检查落帧确认按钮位置是否被弹窗遮挡或 UI 改版 |
| `LoadingTimeout` | 过渡加载持续超过 45 s | 检查网络、热更弹窗或游戏是否卡死 |
| `BattleTimeout` | 单局作战超时 | 确认代理指挥是否正常推进 |
| `BattleFailed` | 检测到代理失误或作战失败 | 人工复核阵容并重新录制代理 |
| `DismissTimeout` | 结算页多次点击无法退出 | 查看落帧是否有额外升级/掉落弹窗 |
| `RouterError` | 导航图或任务状态机异常 | 检查 `ScreenGraph` 边表与 `mowerctl.sh logs` |
