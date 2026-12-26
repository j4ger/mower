# AGENTS.md — 除草机（Mower）协作指南

面向在本仓库工作的 AI 代理与人类协作者。完整技术方案与里程碑见本地 `plan.md`
（不入库，唯一权威规划源——改架构先更新 `plan.md` 与 ADR）。

## 项目是什么

明日方舟日常自动化 Bot（Android）：签到/邮件/任务、公开招募、刷理智、基建换班。
中文产品名 **除草机**，英文 id **Mower**，包名 `dev.j4ger.mower`。

架构：Kotlin 壳（Compose）+ Rust v2 核（`mower-core`，UniFFI 单一门面 `MowerEngine`），
端侧全离线推理（`MowerUIEncoder v1.1` + 后台异步 `PP-OCRv4_mobile`），无 Root / 无 Shizuku。
**生产交付面向 Android 真机（`arm64-v8a`）**；宿主机 Waydroid 仅用作本地开发调试与数据集采集容器（Debug 包可附带 `x86_64`，Release 包严禁混入 `x86_64`）。

## 硬约束（违反 = 返工）

1. **Nix 只是工具版本宪法**：devShell 只锁定工具版本；构建与脚本必须走 `cargo` / `./gradlew` / `uv` 原生流程，任何构建逻辑不得硬依赖 `nix` 命令。
2. **帧铁律**：每帧无条件 `image.close()`；`maxImages ≤ 3`；暂停用 `setSurface(null)`，绝不 release 重建 `VirtualDisplay`；帧数据不过 Java `Bitmap`（失败落盘转储除外）。
3. **宁停不乱点（安全零妥协）**：
   - 高危/付费/账户页（`danger_*` 或 `is_danger_or_pay >= 0.50`）必须 **1 帧零延迟熔断**，且同时触发 `cancel_pending = true` 立即取消 Android 无障碍队列中的全部在途延迟手势；
   - `ScreenGraph` 严禁包含任何指向 `danger_*` 的导航边；
   - 结算页/未知弹窗严禁盲点（识别不确定即降级或 `FAIL_SAFE` 停机）。
4. **层职责边界**：
   - OS 权限、MediaProjection、Accessibility 注入、Compose UI 留 Kotlin；
   - 感知、时序防抖、安全门控、状态机与业务决策全部在 Rust，经单一 `EngineTick` 投影给 Kotlin；
   - 异步 OCR 必须运行在独立 `OcrWorker` 线程并携带 `screen_epoch` 防过期，绝不阻塞 4 fps 捕获主循环。
5. **恢复一律重同步**：锁屏、切后台（`TARGET_HIDDEN`）、展开面板（`INTERACTIVE`）或无障碍重连恢复后，必须 `resync()` 递增 `screen_epoch`、丢弃差分基线与过期 OCR，不对暂停期间的世界做任何假设。
6. **非阻塞高价值 UX**：公招遇到「高级资深干员」/「资深干员」/ 5★+ 保底等高价值词条时，**不中途停机打断后续日常**，而是保留该槽位（零刷新、零招募）、写入 `AttentionItem`，全部日常跑完后统一推送汇总通知并在主页顶部展示。
7. **生成物与敏感资产不入库**：`app/src/main/jniLibs/`、`app/src/main/java/uniffi/`（由 `mower-core/build-android.sh` 生成）、`plan.md`、`training/data/`、`training/gamedata/`、`weights/` —— 勿手改、勿提交。
8. **Android 15+ 16 KB 页对齐**：打包进 APK 的全部 `arm64-v8a` `.so` 必须满足 `PT_LOAD` 对齐 `>= 0x4000`（`16384`）。

## 仓库结构

```
flake.nix / flake.lock   工具版本（四 devShell: default / android / training / collector）
mower-core/              Rust v2 核心（cargo 原生构建）
  ├── build-android.sh   交叉编译 + 生成 UniFFI Kotlin 绑定 → app/
  └── src/
      ├── core/          引擎基座：types / motion / smoother / world / ocr_worker / nav / safety / task / pipeline / engine
      ├── tasks/         强类型日常任务集（实现 DailyTask trait）
      ├── ui_encoder.rs  MowerUIEncoder v1.1 + overlay_prototypes.json
      ├── ocr.rs         PP-OCRv4_mobile 离线 det + rec
      └── recruit*.rs    国服官方 163 干员公招池与求解器
app/                     Android 壳（Compose + CaptureService + PipelineDriver + RuntimeBus）
scripts/                 deploy.sh / mowerctl.sh / keep_a11y.sh
training/                离线训练（ui_encoder/）、OCR 导出评测（ocr/）、数据工具（tools/）
collector/               Waydroid / 真机安全视觉采集器与专用 MCP Server
docs/                    ADR、开发指南（dev-guide.md）、调试手册（device/debugging.md）
```

## 环境与常用命令

```bash
# 进入环境：direnv allow（或 nix develop / .#android / .#training / .#collector）

# Rust 单测（离线可跑全量 v2 引擎与任务仿真）
nix develop -c sh -c 'cd mower-core && cargo test'

# 交叉编译 + UniFFI 绑定（Waydroid 本地联调加 MOWER_BUILD_X86_64=1）
cd mower-core && ./build-android.sh

# Android Debug 构建（需先跑 build-android.sh）
nix develop .#android -c ./gradlew assembleDebug

# 一键部署与命令行控制
nix develop .#android -c scripts/deploy.sh
scripts/mowerctl.sh status
```

- **UniFFI 注意**：导出的 `uniffi::Object` 方法不能 `&mut self`（跨 FFI 为 `Arc` 不可变借用），可变状态统一放内部 `Mutex<Inner>`。
- **Waydroid 调试注意**：切宽高比/挖孔 Profile 前必须先停 `waydroid session stop` 再重启，避免 B 服 SDK 残留与 `InputDispatcher` 卡死；所有主动点击联调仅限小号，严禁操作大号。
- **真机工作流**：USB 首连后 `adb tcpip 5555` 走 WiFi；MIUI/HyperOS 抢占无障碍时跑 `scripts/keep_a11y.sh`；安装被 `INSTALL_FAILED_USER_RESTRICTED` 拦时检查「USB 安装」并保持亮屏。

## 提交规范

**Conventional Commits**，由 cocogitto 的 `commit-msg` hook 强制（`cog install-hook` 安装；不合规范会被直接拒绝）：

```
<type>(<scope>): <summary>

type:  feat fix docs chore refactor test perf
scope: core / app / training / collector / scripts / docs / flake / ci（可省略）
```

## 代码风格与扩展指引

- 注释用中文，写**“为什么”**而不是复述“做了什么”。
- Kotlin：单 Activity + Compose；跨服务状态统一走 `RuntimeBus`（`StateFlow`），UI 层不直接耦合 `uniffi` 结构体。
- Rust：`uniffi::Error` 表达跨 FFI 错误；新增日常任务必须严格遵循 [docs/dev-guide.md](./docs/dev-guide.md) 的架构清单与安全红线。

## 当前状态

v2 Phase 2 已完成并合入主线（全仓已清除 v1 旧路线）；完整里程碑与下一步见 [README.md](./README.md) 与 [docs/DOCS.md](./docs/DOCS.md)。
