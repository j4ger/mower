# 除草机（Mower）

明日方舟日常自动化 Bot（Android）——放下它，它自己把今日草坪（日常）清理干净。

- **架构**：Kotlin Compose 壳（`android/`）+ Rust 核（`core/`，UniFFI 单一门面 `MowerEngine`），全离线端侧推理，无 Root / 无 Shizuku
- **感知**：`MowerUIEncoder v1.1`（82 屏 / 233 原型 + 四维正交安全头，~14 ms/帧）+ 后台独立线程异步 `PP-OCRv4_mobile`
- **目标**：生产交付面向 Android 真机（`arm64-v8a`，16 KB 页对齐）；本地开发与数据集采集支持 Waydroid 调试容器
- **活文档**：[架构与技术取舍](./docs/architecture.md) · [新增任务与安全红线](./docs/dev-guide.md) · [真机与 Waydroid 调试](./docs/debugging.md)

## 仓库结构

```text
mower/
├── flake.nix / flake.lock    # 工具版本宪法：锁版本，Nix 不参与构建
├── .envrc                    # direnv：cd 即入默认 devShell
├── android/                  # Android Compose 壳（独立 Gradle 工程，Android Studio 直接打开）
├── core/                     # Rust 核心包 mower-core（独立 Cargo 工程，唯一 target/）
├── ml/                       # 离线感知研发域（共享 ml/data/，各含独立 uv venv）
│   ├── collector/            # Waydroid / 真机安全视觉采集器与 MCP Server
│   └── training/             # MowerUIEncoder 训练、PP-OCRv4 导出与数据审计工具
├── scripts/                  # 全仓统一脚本：build-core / deploy / mowerctl / keep_a11y / setup-waydroid
└── docs/                     # 3 篇持续更新的活文档：architecture / dev-guide / debugging
```

## 环境与常用命令

四个 devShell（只管工具版本，构建全程走 `cargo` / `./gradlew` / `uv` 原生流程）：

| Shell | 进入 | 用途 |
|---|---|---|
| `default` | `nix develop` | `core/` 本地单测、`cargo-ndk` 交叉构建、`cocogitto`、`adb` |
| `android` | `nix develop .#android` | `android/`：JDK 17 + SDK 35 + `adb`，运行 `./gradlew` |
| `training` | `nix develop .#training` | `ml/training/`：Python 3.12 + `uv` + `ffmpeg` |
| `collector` | `nix develop .#collector` | `ml/collector/`：Python 3.12 + `uv` + `adb` |

```bash
# 1. Rust 核心离线单测
cargo test --manifest-path core/Cargo.toml

# 2. 编译原生库 + 生成 UniFFI Kotlin 绑定（Waydroid 联调加 MOWER_BUILD_X86_64=1）
scripts/build-core.sh

# 3. 构建 Debug APK（需先跑过 scripts/build-core.sh）
cd android && ./gradlew assembleDebug

# 4. 一键构建、安装并恢复无障碍
scripts/deploy.sh

# 5. 宿主机直连控制台（仅 Debug 包开放）
scripts/mowerctl.sh status
scripts/mowerctl.sh shadow_on
scripts/mowerctl.sh plan --stage 1-7
scripts/mowerctl.sh fail
```

## 当前状态

**v2 架构（Phase 1 & Phase 2）已完成并经 Waydroid 20:9 实机全链路验收**：

- **单一门面与纯 v2 轻装**：`MowerEngine` + `EngineTick` 单一真相源，支持 ~3 ms 运行期热更新日常计划（免重加载 ONNX）。
- **多层安全防线**：高危界面 1 帧零延迟熔断 + 立即取消在途无障碍手势；前台包名看门狗；主页设置/源石禁区；`1.8 s Back` 全局冷却；`ControlReceiver` 仅限 Debug 清单。
- **已落地的日常任务**：签到/邮件/每日与周常任务、公开招募（国服官方 163 干员池，高资/资深非阻塞保留 + 收工汇总通知）、刷理智（支持续刷与寻字选关、理智 OCR 自动校准、不足干净收工不中断后续领任务）、信用商店安全骨架。
- **下一阶段（Phase 3）**：基建自动换班、增量 `overlay_prototypes.json` 采集工具与真机长跑稳定性烤机。
