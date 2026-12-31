# 除草机 v2 调试工作台（面板 + CLI 广播直控 + Waydroid）

> **活文档（Living Doc）**：真机与 Waydroid 日常与实时作战 AI 调试操作参考。架构设计见 [architecture.md](./architecture.md)，开发规范见 [dev-guide.md](./dev-guide.md)。

调试共有两条通道，共享同一份机内状态（`RuntimeBus`）：
1. **App 面板**（机上）：运行页编排日常/作战 AI 模式与查看待关注事项，调试页切换影子模式、发手动动作与看事件流水；
2. **宿主机统一 CLI**（[scripts/mower](../scripts/mower)，兼容旧版 [scripts/mowerctl.sh](../scripts/mowerctl.sh)）：经显式 `am broadcast` 直达 `ControlReceiver`（**仅注册在 `android/app/src/debug/AndroidManifest.xml`**，Release 包零暴露），**全程不模拟点击 Mower 自身 UI**。

---

## 1. 宿主机统一 CLI（`scripts/mower` — 推荐）

纯 Python 3 标准库实现、零外部依赖，自动探测 `adb` 与在线设备（可用 `-d <serial>` 或 `DEV=<serial>` 覆盖）：

| 命令 | 底层机制 | 作用 |
|---|---|---|
| `scripts/mower status [--raw]` | `am broadcast --es cmd status` | 格式化状态卡片（捕获态/模式/识别屏/帧数/HUD/已扫编队/最新诊断） |
| `scripts/mower watch [-i 2.0]` | 周期广播 `status` | 实时刷新作战与日常监控仪表盘 |
| `scripts/mower diag [--history] [-v]` | `am broadcast --es cmd combat_diag` | **即时一行查询**当前关卡、`battleHudPresent`、`1×/2×` 倍速、已扫编队与 `em/ok/miss/dp/vobs` 诊断 |
| `scripts/mower cap [--pkg <包名>]` | `appops PROJECT_MEDIA allow` + `am broadcast --es cmd start_capture` | **纯广播直达建流**（直接调起 `MainActivity.startFarming()`，告别模拟手点 Mower 面板与 `uiautomator dump` 踢浮窗） |
| `scripts/mower combat on\|off\|dry\|takeover` | `am broadcast` | 切换 `COMBAT_AI` / `DAILY`、切回只读预演 `DRY_RUN` 或主动接管 `TAKEOVER` |
| `scripts/mower combat stage <代号>` | `am broadcast --es cmd combat_stage` | 热切换关卡 3D 地形预设（支持 600+ 官卡，如 `0-1` / `1-7` / `CE-6` / `LS-6`） |
| `scripts/mower combat push <combat.onnx>` | `adb push` + `combat_reload` | 热推送并重载外部覆盖 `combat.onnx`（免重装 APK） |
| `scripts/mower combat catalog [dir]` | `adb push` + `combat_reload_catalog` | 热推送 `ops_catalog.json.gz` / `stages_catalog.json.gz` 到外部覆盖目录并广播清缓存即刻生效 |
| `scripts/mower combat pause\|resume\|stop` | `am broadcast` | INTERACTIVE 暂停 / 强制重同步恢复 / 停止捕获 |
| `scripts/mower wait <screen...> [-t 60]` | 轮询 `status` | 等待 Mower 识别到指定界面（如 `home` / `squad` / `battle_running` / `battle_result_win`），告别盲 `sleep` |
| `scripts/mower shot [out.png]` | `screencap` + `adb pull` | 一键截屏并拉回宿主机 |
| `scripts/mower deploy [--build-core] [--x86] [--build] [--onnx ...]` | `build-core.sh` / `gradlew` / `adb install` | 一键编译、安装 Debug APK、恢复无障碍并可选热推 ONNX |
| `scripts/mower wd up\|down\|status\|game` | `waydroid` + `adb connect` | Waydroid 启动/关停/状态检查/拉起明日方舟 |
| `scripts/mower a11y` | `settings put secure` | 检查并恢复无障碍声明（解决 MIUI/HyperOS 抢占） |

> 兼容提示：原有 [scripts/mowerctl.sh](../scripts/mowerctl.sh) 保留全部日常计划相关命令（`plan`、`sanity`、`rounds`、`shadow_on/off`、`sync`、`fail`、`grab`、`ping`、`events`、`follow`）。

---

## 2. 机内调试广播协议（`ControlReceiver`）

Android 8+ 隐式广播会被系统拦截，手动发 `adb shell am broadcast` 必须显式指定组件：

```bash
adb shell am broadcast \
  -n dev.j4ger.mower/.input.ControlReceiver \
  -a dev.j4ger.mower.CTRL \
  --es cmd <命令> [额外参数]
```

| `cmd` | 额外参数 | 行为与回复日志（`logcat -s Mower:I`） |
|---|---|---|
| `start_capture` | 可选 `--es pkg <包名>` | 仅 Debug 有效；直达 `MainActivity` 自动走 `startFarming()` 建流，零模拟点击 Mower UI |
| `status` | — | 打印 `status: capturing=... mode=... screen=... hud=...` |
| `combat_diag` | — | 打印 `combat_diag: stage=... hud=... spd=... backend=... squad=... \| dp=... dep=... em=... ok=... miss=...` |
| `combat_on` / `combat_off` | — | 切换 `COMBAT_AI` / `DAILY` |
| `combat_dry_run` / `combat_takeover` | — | 切换预演（立即可取消手势）/ 主动接管 |
| `combat_stage` | `--es stage 0-1` | 热加载已校准关卡地形预设 |
| `combat_reload` | — | 重新探测外部/内部 `combat.onnx` 并重建会话 |
| `combat_reload_catalog` | — | 清空 `CombatGameDataCatalog` 内存缓存并重载当前关卡 |
| `pause` / `resume` / `stop` | — | 暂停帧流 / 递增 `screen_epoch` 重同步 / 停止服务 |
| `shadow_on` / `shadow_off` | — | 开关日常影子模式（免重加载 ONNX） |
| `plan` | `--es stage ... --ez recruit ...` | 热更新日常计划（免重加载 ONNX） |
| `dump` / `screen` / `events` / `ping` | — | 落盘单帧 / 查屏 / 查机内事件 / 探测无障碍 `probeBack` |

---

## 3. 作战 AI 端到端调试标准流程（纯广播 SOP）

### A. 真机调试（`arm64-v8a` 生产架构）

```bash
# 1. 编译纯 arm64-v8a 原生库 + Debug APK + 安装 + 恢复无障碍
scripts/mower deploy --build-core --build

# 2. 热推 V11 INT8 模型（如设备尚未导入）与最新离线字典
scripts/mower combat push /path/to/combat_int8_u8u8.onnx
scripts/mower combat catalog

# 3. 切入作战 AI（先预演验证编队 OCR 与幽灵覆层，再切接管）
scripts/mower combat on
scripts/mower combat dry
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
scripts/mower combat on
scripts/mower combat dry
scripts/mower combat stage 0-1
scripts/mower cap

# 3. 进 0-1 演习编队页后核验自动编队 OCR：
scripts/mower wait squad
scripts/mower diag -v

# 4. 确认编队无误后切主动接管并盯盘：
scripts/mower combat takeover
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

- **MediaProjection 首次授权**：部分真机 ROM（如 MIUI/HyperOS）首次启动仍会弹出系统录屏确认框，建议选「共享一个应用 → 明日方舟」避免系统状态栏与悬浮球录进帧；授权过一次后或测试机授予 `PROJECT_MEDIA` 后，`scripts/mower cap` 即可全自动直连。
- **HyperOS / MIUI 后台冻结（greezer）**：捕获未建流时后台易被冻结导致广播无响应，启动捕获保持帧流运行即可避免；长跑前可另开终端运行 `scripts/keep_a11y.sh &`。
- **多比例 Profile 切换铁律（Waydroid）**：切分辨率（`16:9` / `4:3` / `20:9` 挖孔 / `21:9`）前，**绝不在游戏运行时 `am force-stop`**（B 服 SDK 残留易致 `InputDispatcher` 卡死）。正确顺序：`scripts/mower wd down` → 重启 → 设置 `wm size` / `wm density` → 启动明日方舟。

---

## 5. App 面板、悬浮胶囊与类型化停机原因（`StopReason`）

- **运行页（`RunScreen`）**：顶部单一真相源状态灯（`待/导/战/结/招/领/完/缓/停`），日常模式展示计划折叠卡与 `AttentionCard`（非阻塞保留公招 5★/6★ 槽位）；作战 AI 模式提供预演/接管双档切换与模型校准。
- **悬浮状态胶囊**：46 dp 四态悬浮球（绿=运行 / 琥珀=暂停 / 红=停机 / 灰=待命），单击展开快捷条，长按暂停/继续；非战斗页自动隐藏左上角战术幽灵徽标，避免遮挡编队 0 号卡。

| `StopReason` | 语义 | 建议处理 |
|---|---|---|
| `RoundsDone` | 达到设定最大轮数（预期收工） | 无需处理 |
| `BudgetExhausted` | 理智不足（刷理智任务级收工，不中断后续任务） | 调大入场理智或等待回复 |
| `DangerScreen` | 命中高危/付费/账户红线（1 帧零延迟熔断 + 取消在途手势） | 检查游戏当前是否误入商城/抽卡/碎石页 |
| `UnknownScreen` | 持续无法识别当前界面 | 运行 `scripts/mowerctl.sh fail` 看落帧，必要时补 `overlay_prototypes.json` |
| `StepStuck` | 同一导航边/动作连续多次无变化 | 检查落帧确认按钮是否被弹窗遮挡或 UI 改版 |
| `LoadingTimeout` | 过渡加载持续超过 45 s | 检查网络、热更弹窗或游戏是否卡死 |
| `BattleTimeout` / `BattleFailed` | 作战超时或失败 | 人工复核阵容或查看 `scripts/mower diag --history` |
| `DismissTimeout` | 结算页多次点击无法退出 | 查看落帧是否有额外升级/掉落弹窗 |
| `RouterError` | 导航图或任务状态机异常 | 检查 `ScreenGraph` 边表与 `mowerctl.sh logs` |
