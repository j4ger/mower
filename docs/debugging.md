# 除草机 v2 调试工作台（面板 + 纯广播直控 CLI + Waydroid）

> **活文档（Living Doc）**：真机与 Waydroid 日常与实时作战 AI 调试操作参考。架构设计见 [architecture.md](./architecture.md)，开发规范见 [dev-guide.md](./dev-guide.md)。

调试共有两条通道，共享同一份机内状态（`RuntimeBus`）：
1. **App 面板**（机上）：运行页编排日常/作战 AI 模式与查看待关注事项，调试页切换影子模式、发手动动作与看事件流水；
2. **宿主机统一 CLI**（[scripts/mower](../scripts/mower)，兼容脚本 [scripts/mowerctl.sh](../scripts/mowerctl.sh)）：经显式有序广播（`am broadcast --include-stopped-packages`）直达 `ControlReceiver`（**仅注册在 `android/app/src/debug/AndroidManifest.xml`**，Release 包零暴露）并通过 `setResultCode/setResultData` **同步回传结果**，**零 `uiautomator dump`、零 `adb shell input tap`、零盲 `sleep` 与 `logcat` 抓取竞态**。

---

## 1. 宿主机统一 CLI（`scripts/mower` — 推荐）

纯 Python 3 标准库实现、零外部依赖，自动探测 `adb` 与在线设备（可用 `-d <serial>` 或 `DEV=<serial>` 覆盖）：

| 命令 | 底层机制 | 作用 |
|---|---|---|
| `scripts/mower status [--raw]` | 同步广播 `status` + `combat_diag` | 格式化状态卡片（捕获态/模式/识别屏/帧数/HUD/已扫编队/实时诊断），零 `sleep` |
| `scripts/mower watch [-i 2.0]` | 周期同步广播 `status` + `combat_diag` | 实时刷新作战与日常监控仪表盘 |
| `scripts/mower diag [--history] [-v]` | 同步广播 `combat_diag` | **即时一行查询**当前关卡、`battleHudPresent`、`1×/2×` 倍速、已扫编队、`bind` 映射与 `em/ok/miss/dp/vobs` |
| `scripts/mower cap [--pkg <包名>] [--force]` | `a11y` + `appops PROJECT_MEDIA allow` + 幂等 `start_capture` 广播 | **纯广播直达建流**（已在捕获时幂等跳过，不触发 `onResume` 误暂停；彻底淘汰 `uiautomator dump` 与 `input tap`） |
| `scripts/mower mode daily\|combat_dry\|combat_takeover` | 同步广播 `set_mode` | 一步切换工作模式与作战执行档位并持久化 |
| `scripts/mower combat on\|off\|dry\|takeover\|ghost\|demo` | 同步广播 `combat_*` | 细粒度切换 `COMBAT_AI` / `DAILY`、预演/接管、幽灵覆层与内置演示后端 |
| `scripts/mower combat stage <代号>` | 同步广播 `combat_stage` | 热切换关卡 3D 地形预设（支持 600+ 官卡，如 `0-1` / `1-7` / `CE-6` / `LS-6`） |
| `scripts/mower combat push <combat.onnx>` | `adb push` + 同步广播 `combat_reload` | 热推送并重载外部覆盖 `combat.onnx`（免重装 APK） |
| `scripts/mower combat catalog [dir]` | `adb push` + 同步广播 `combat_reload_catalog` | 热推送 `ops_catalog.json.gz` / `stages_catalog.json.gz` 到外部覆盖目录并清缓存即刻生效 |
| `scripts/mower combat-config [--retry-mem on\|off] [--grid ...] [--ghost ...]` | 同步广播 `combat_config` | 热修改并持久化作战记忆、参考网格、预演日志与人工触屏打断开关 |
| `scripts/mower resync [--reset-memory]` / `reset-trial` / `clear-failsafe` | 同步广播 `resync` / `reset_trial` / `clear_fail_safe` | 强制递增 `screen_epoch` 重同步 / 重置作战试次 / 解除熔断锁存恢复预演态 |
| `scripts/mower launch-game [--pkg <包名>]` | 同步广播 `launch_game` | 复用机内 `GameLauncher` 自动探测并拉起明日方舟（覆盖官服/B服/国际服/日服/韩服） |
| `scripts/mower plan [--stage ...] [--recruit on\|off] ...` | 同步广播 `plan` | 热更新并持久化日常任务计划（免重加载 ONNX） |
| `scripts/mower shadow on\|off` / `sanity <n>` / `rounds <n>` | 同步广播 | 开关日常影子模式、调整理智/轮数并持久化热更 |
| `scripts/mower dump [-o out.png]` | 同步广播 `dump --ez sync true` | 等待捕获管线落盘下一帧并直接返回路径（可选顺手拉取到本地并清理远端临时图） |
| `scripts/mower screen` / `events [-n 20] [--clear]` / `ping` | 同步广播（`ping` 走 `goAsync`） | 查当前识别屏 / 查或清空事件流水 / 实测无障碍 `probeBack` 可用性 |
| `scripts/mower tap <x> <y>` / `swipe <x0> <y0> <x1> <y1> [ms]` / `back` | 同步广播（无障碍掉线自动自愈重试） | 经无障碍服务注入调试手势（零 `adb shell input tap` 阻塞风险） |
| `scripts/mower wait <screen...> [-t 60]` | 轮询同步 `status` | 等待 Mower 识别到指定界面（如 `home` / `squad` / `battle_running` / `battle_result_win`），告别盲 `sleep` |
| `scripts/mower shot [out.png]` | `adb exec-out screencap -p` | 无设备落盘一键截屏并保存本地 |
| `scripts/mower fail [-o dir]` / `sync <overlay.json>` / `logs` / `follow` | `adb pull/push/logcat` | 拉取停机现场、推送增量原型、查看或跟踪日志 |
| `scripts/mower deploy [--build-core] [--x86] [--build] [--onnx ...]` | `build-core.sh` / `gradlew` / `adb install` + 广播就绪探测 | 一键编译安装、唤醒至 `status` 就绪、恢复无障碍与 `PROJECT_MEDIA` 并可选热推 ONNX |
| `scripts/mower wd up\|down\|status\|game` | `waydroid` + `adb connect` + `launch_game` 广播 | Waydroid 启停、状态检查与广播拉起明日方舟 |
| `scripts/mower a11y` / `stop` | `settings put secure` / 同步广播 `stop` | 检查并恢复无障碍声明 / 停止捕获 |

> `scripts/mowerctl.sh` 与 `scripts/mower` 共享同一套同步有序广播协议，已彻底移除 `tap_node`（`uiautomator dump` + `input tap`）与盲 `sleep`+`logcat` 抓取。

---

## 2. 机内调试广播协议（`ControlReceiver`）

Android 8+ 隐式广播会被系统拦截，手动发 `adb shell am broadcast` 必须显式指定组件与 `--include-stopped-packages`；所有命令均通过 `setResultCode`（成功 `-1`，失败 `1`）与单行 `setResultData` 同步返回，同时保留 `logcat -s Mower:I` 兼容：

```bash
adb shell am broadcast --include-stopped-packages \
  -n dev.j4ger.mower/.input.ControlReceiver \
  -a dev.j4ger.mower.CTRL \
  --es cmd <命令> [额外参数]
```

| `cmd` | 额外参数 | 同步返回（`data="..."`）与行为 |
|---|---|---|
| `start_capture` | 可选 `--es pkg <包名>`、`--ez force true` | 仅 Debug 有效；幂等建流（已在捕获且非 `force` 返回 `ok:already_capturing`），否则直达 `MainActivity` 自动走 `startFarming()` |
| `status` | — | `status: capturing=... mode=... screen=... hud=...` |
| `combat_diag` | — | `stage=... hud=... spd=... backend=... squad=... \| dp=... dep=... em=... ok=... miss=... bind=...` |
| `set_mode` | `--es mode daily\|combat_dry\|combat_takeover` | 原子切换工作模式与作战档位并写盘持久化 |
| `combat_on` / `combat_off` | — | 切换 `COMBAT_AI` / `DAILY` 并持久化 |
| `combat_dry_run` / `combat_takeover` | — | 切换预演（立即取消在途手势）/ 主动接管（无模型返回 `err:model_not_imported`） |
| `combat_config` | `--ez retry_mem\|grid\|log_dry\|touch_interrupt\|ghost` | 热更新作战运行开关并持久化 |
| `combat_stage` | `--es stage 0-1` | 热加载已校准关卡地形预设并持久化 |
| `combat_reload` / `combat_reload_catalog` | — | 重探测本地 `combat.onnx` / 清空离线字典缓存并重载 |
| `resync` / `reset_trial` / `clear_fail_safe` | `resync` 可选 `--ez reset_memory true` | 递增 `screen_epoch` 重同步 / 重置试次 / 解除熔断锁存并恢复预演态 |
| `launch_game` | 可选 `--es pkg <包名>` | 经 `GameLauncher` 拉起已安装客户端（覆盖 5 服） |
| `pause` / `resume` / `stop` | — | 暂停帧流 / 重同步恢复 / 停止服务 |
| `shadow_on` / `shadow_off` / `farm_on` / `farm_off` | — | 开关日常影子模式或刷理智总开关（持久化并热更） |
| `sanity` / `rounds` | `--ei value <n>` | 调整入场理智或最大轮数（持久化并热更） |
| `plan` | `--es stage ... --ez checkin\|recruit\|recruit_refresh\|base\|mall\|farm\|refill\|daily_overlay` | 热更新日常计划并持久化（免重加载 ONNX） |
| `dump` | 可选 `--ez sync true`、`--ei timeout_ms 3000` | 异步请求落盘，或 `sync=true` 经 `goAsync()` 同步返回落盘绝对路径 |
| `screen` / `events` / `clear_events` / `ping` | `events` 可选 `--ei value <n>` | 同步返回当前屏 / 单行转义事件流水 / 清空流水 / `goAsync()` 实测 `probeBack` |
| `tap` / `swipe` / `back` | `tap`: `--ei x --ei y`；`swipe`: `--ei x0 y0 x1 y1 ms` | 经无障碍服务立即注入；无障碍断连时明确返回 `result=1, data="err:accessibility_not_connected"` |

---

## 3. 作战 AI 端到端调试标准流程（纯广播 SOP）

### A. 真机调试（`arm64-v8a` 生产架构）

```bash
# 1. 编译纯 arm64-v8a 原生库 + Debug APK + 安装 + 广播就绪核验 + 恢复无障碍
scripts/mower deploy --build-core --build

# 2. 热推 V11 INT8 模型（如设备尚未导入）与最新离线字典
scripts/mower combat push /path/to/combat_int8_u8u8.onnx
scripts/mower combat catalog

# 3. 一步切入作战预演并纯广播建流（零模拟点击）
scripts/mower mode combat_dry
scripts/mower cap

# 4. 实时盯盘（自动展示已扫编队、关卡、em/ok/miss、DP、倍速与 vobs）
scripts/mower watch -i 2.0
# 随时单独查一行实时诊断：
scripts/mower diag
```

### B. Waydroid 本地联调（仅限 Lv1 小号 + 演习关零耗理智）

```bash
# 1. 编译含 x86_64 的联调包并拉起 Waydroid
scripts/mower wd up
scripts/mower deploy --build-core --x86 --build

# 2. 广播直控建流 + 实时观测（无需模拟点 Mower 面板）
scripts/mower mode combat_dry
scripts/mower combat stage 0-1
scripts/mower cap

# 3. 进 0-1 演习编队页后核验自动编队 OCR：
scripts/mower wait squad
scripts/mower diag -v

# 4. 确认编队无误后切主动接管并盯盘：
scripts/mower mode combat_takeover
scripts/mower watch

# 5. 测试结束务必收口释放容器
scripts/mower stop
scripts/mower wd down
```

### C. 新干员 / 新关卡离线字典热更新（免重训 ONNX、免发新 APK）

当游戏更新新干员或新活动关时，只需拉取最新 `ArknightsGameData` 与 `Arknights-Tile-Pos` 跑一次离线构建并热推：

```bash
python3 ml/training/build_combat_catalog.py \
  --gamedata-dir /path/to/ArknightsGameData/zh_CN/gamedata/excel \
  --tile-pos /path/to/Arknights-Tile-Pos/levels.json \
  --out-dir android/app/src/main/assets/combat/gamedata

# 直接热推到真机/Waydroid 外部覆盖目录并广播即时生效（无需重装 APK）
scripts/mower combat catalog
```

---

## 4. 真机与 Waydroid 注意事项

- **MediaProjection 首次授权**：部分真机 ROM（如 MIUI/HyperOS）首次启动仍会弹出系统录屏确认框，建议选「共享一个应用 → 明日方舟」避免系统状态栏与悬浮球录进帧；授权过一次后或测试机授予 `PROJECT_MEDIA` 后，`scripts/mower cap` 即可全自动幂等直连。
- **HyperOS / MIUI 后台冻结（greezer）**：捕获未建流时后台易被冻结导致广播无响应，启动捕获保持帧流运行即可避免；长跑前可另开终端运行 `scripts/keep_a11y.sh &`。
- **多比例 Profile 切换铁律（Waydroid）**：切分辨率（`16:9` / `4:3` / `20:9` 挖孔 / `21:9`）前，**绝不在游戏运行时 `am force-stop`**（B 服 SDK 残留易致 `InputDispatcher` 卡死）。正确顺序：`scripts/mower wd down` → 重启 → 设置 `wm size` / `wm density` → `scripts/mower launch-game`。

---

## 5. App 面板、悬浮胶囊与类型化停机原因（`StopReason`）

- **运行页（`RunScreen`）**：顶部单一真相源状态灯（`待/导/战/结/招/领/完/缓/停`），日常模式展示计划折叠卡与 `AttentionCard`（非阻塞保留公招 5★/6★ 槽位）；作战 AI 模式提供预演/接管双档切换与模型校准。
- **悬浮状态胶囊**：46 dp 四态悬浮球（绿=运行 / 琥珀=暂停 / 红=停机 / 灰=待命），单击展开快捷条，长按暂停/继续；非战斗页自动隐藏左上角战术幽灵徽标，避免遮挡编队 0 号卡。

| `StopReason` | 语义 | 建议处理 |
|---|---|---|
| `RoundsDone` | 达到设定最大轮数（预期收工） | 无需处理 |
| `BudgetExhausted` | 理智不足（刷理智任务级收工，不中断后续任务） | 调大入场理智或等待回复 |
| `DangerScreen` | 命中高危/付费/账户红线（1 帧零延迟熔断 + 取消在途手势） | 检查游戏当前是否误入商城/抽卡/碎石页 |
| `UnknownScreen` | 持续无法识别当前界面 | 运行 `scripts/mower fail` 看落帧，必要时补 `overlay_prototypes.json` |
| `StepStuck` | 同一导航边/动作连续多次无变化 | 检查落帧确认按钮是否被弹窗遮挡或 UI 改版 |
| `LoadingTimeout` | 过渡加载持续超过 45 s | 检查网络、热更弹窗或游戏是否卡死 |
| `BattleTimeout` / `BattleFailed` | 作战超时或失败 | 人工复核阵容或查看 `scripts/mower diag --history` |
| `DismissTimeout` | 结算页多次点击无法退出 | 查看落帧是否有额外升级/掉落弹窗 |
| `RouterError` | 导航图或任务状态机异常 | 检查 `ScreenGraph` 边表与 `scripts/mower logs` |
