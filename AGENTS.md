# AGENTS.md — 除草机（Mower）协作指南

面向在本仓库工作的 AI 代理与人类协作者。总体规划见本地 `plan.md`（不入库）；
仓库内 `docs/` 仅保留 3 篇随代码持续更新的活文档：[architecture.md](./docs/architecture.md)、
[dev-guide.md](./docs/dev-guide.md)、[debugging.md](./docs/debugging.md)。

## 项目是什么

明日方舟日常自动化 Bot（Android）：签到/邮件/任务、公开招募、刷理智、基建换班。
中文产品名 **除草机**，英文 id **Mower**，包名 `dev.j4ger.mower`。

架构：Kotlin Compose 壳（`android/`）+ Rust 核（`core/`，UniFFI 单一门面 `MowerEngine`），
端侧全离线推理（`MowerUIEncoder v1.1` + 独立后台线程 `PP-OCRv4_mobile`），无 Root / 无 Shizuku。
**生产交付面向 Android 真机（`arm64-v8a`）**；Waydroid 仅作本地开发调试与数据采集容器（Debug 包可含 `x86_64`，Release 包严禁混入）。

## 硬约束（违反 = 返工）

1. **Nix 只是工具版本宪法**：devShell 只锁工具版本；构建与脚本必须走 `cargo` / `./gradlew` / `uv` 原生流程，任何构建逻辑不得硬依赖 `nix` 命令。
2. **帧铁律**：每帧无条件 `image.close()`；`maxImages ≤ 3`；暂停用 `setSurface(null)`，绝不 release 重建 `VirtualDisplay`；帧数据不过 Java `Bitmap`（失败落盘转储除外）。
3. **宁停不乱点（安全零妥协）**：
   - 高危/付费/账户页（`danger_*` 或 `is_danger_or_pay >= 0.50`）必须 **1 帧零延迟熔断**，且同时触发 `cancel_pending = true` 取消无障碍队列全部在途延迟手势；
   - `ScreenGraph` 严禁包含指向 `danger_*` 的导航边；
   - 结算页与未知弹窗严禁盲点；调试广播接收器仅允许注册在 `android/app/src/debug/AndroidManifest.xml`。
4. **层职责边界**：
   - OS 权限、MediaProjection、Accessibility 注入、Compose UI 留 `android/`；
   - 感知、时序滞回、安全门控、状态机与业务决策全部在 `core/`，经单一 `EngineTick` 投影给 Kotlin；
   - 异步 OCR 必须运行在独立 `OcrWorker` 线程并带 `screen_epoch` 防过期，绝不阻塞 4 fps 捕获主循环。
5. **恢复一律重同步**：锁屏、切后台（`TARGET_HIDDEN`）、展开面板（`INTERACTIVE`）或无障碍重连恢复后，必须 `resync()` 递增 `screen_epoch`、丢弃差分基线与过期 OCR。
6. **高价值非阻塞 UX**：公招命中「高级资深干员」/「资深干员」/ 5★+ 保底时，不中途停机打断日常，而是保留该槽位（零刷新、零招募）、记入 `AttentionItem`，跑完后推送汇总通知并在主页顶部展示。
7. **生成物与敏感资产不入库**：`android/app/src/main/jniLibs/`、`android/app/src/main/java/uniffi/`（由 `scripts/build-core.sh` 生成）、`plan.md`、`ml/data/`、`ml/runs/` —— 勿手改、勿提交；代码与文档中严禁硬编码个人机器路径。
8. **Android 15+ 16 KB 页对齐**：APK 内全部 `arm64-v8a` `.so` 必须满足 `PT_LOAD >= 0x4000`。

## 仓库结构

```text
flake.nix / flake.lock   工具版本（四 devShell: default / android / training / collector）
android/                 Android 壳（独立 Gradle 工程，Compose + CaptureService + PipelineDriver）
core/                    Rust 核心包 mower-core（独立 Cargo 工程，唯一 target/）
  └── src/               types / perception / engine / tasks
ml/                      离线研发域（共享 ml/data/ 与 ml/runs/）
  ├── collector/         安全视觉采集器与 MCP Server（独立 uv venv）
  └── training/          模型训练、PP-OCRv4 导出与数据审计工具（独立 uv venv）
scripts/                 build-core.sh / deploy.sh / mowerctl.sh / keep_a11y.sh / setup-waydroid.sh
docs/                    3 篇活文档：architecture.md / dev-guide.md / debugging.md
```

## 常用命令

```bash
# Rust 离线单测
nix develop -c cargo test --manifest-path core/Cargo.toml

# 交叉编译 + UniFFI 绑定（Waydroid 联调加 MOWER_BUILD_X86_64=1）
nix develop -c scripts/build-core.sh

# Android Debug 构建（需先跑 build-core.sh）
nix develop .#android -c sh -c 'cd android && ./gradlew assembleDebug'

# 一键部署与命令行控制
nix develop .#android -c scripts/deploy.sh
scripts/mowerctl.sh status

# Collector 安全防线单测
nix develop .#collector -c sh -c 'cd ml/collector && uv sync --extra dev && uv run pytest -v'
```

- **UniFFI 注意**：导出的 `uniffi::Object` 方法不能 `&mut self`，可变状态放内部 `Mutex<Inner>`。
- **IDE 注意**：Android Studio 直接打开 `android/`；`rust-analyzer` 直接打开 `core/`（或在仓库根配置 `rust-analyzer.linkedProjects: ["core/Cargo.toml"]`）。
- **Waydroid 注意**：切分辨率/挖孔 Profile 前先 `waydroid session stop` 再重启；主动点击测试仅限小号。

## 提交规范与代码风格

**Conventional Commits**（cocogitto `commit-msg` hook 强制）：

```text
<type>(<scope>): <summary>
type:  feat fix docs chore refactor test perf
scope: core / android / ml / scripts / docs / flake / ci（可省略）
```

- 注释用中文，写**“为什么”**而不是复述“做了什么”；新增任务严格遵循 [docs/dev-guide.md](./docs/dev-guide.md)。
- 活文档随代码原地更新，不保留已作废的过时设计文档（Git 历史自动留档）。
