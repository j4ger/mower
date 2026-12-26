# 除草机（Mower）

明日方舟日常自动化 Bot（Android）——放下它，它自己把今日草坪（日常）清理干净。

- **架构**：Kotlin Compose 壳 + Rust 核心（`mower-core`，UniFFI 单一门面 `MowerEngine`），全离线端侧推理，无 Root / 无 Shizuku
- **感知**：`MowerUIEncoder v1.1`（82 屏 / 233 原型 + 四维正交安全头，~14 ms/帧）+ 独立后台线程异步 `PP-OCRv4_mobile`
- **目标**：生产环境面向 Android 真机（`arm64-v8a`，Android 10+ 实测保障，16 KB 页对齐）；本地开发与数据集采集支持 Waydroid 调试容器
- **文档导航**：设计唯一真相源见本地 `plan.md`（不入库）；仓库文档索引与 ADR 见 [docs/DOCS.md](./docs/DOCS.md)，新增任务开发规范见 [docs/dev-guide.md](./docs/dev-guide.md)

## 仓库结构

```
mower/
├── flake.nix / flake.lock    # 工具版本宪法：锁版本，Nix 不参与实际构建
├── .envrc                    # direnv：cd 即进入默认 devShell
├── mower-core/               # Rust v2 核心（感知 / 编排 / 安全门控 / 日常任务）
│   ├── build-android.sh      # 交叉编译 + 生成 UniFFI Kotlin 绑定 → app/
│   └── src/
│       ├── core/             # 基础设施：motion / smoother / world / ocr_worker / nav / safety / pipeline / engine / types
│       ├── tasks/            # 强类型日常任务：签到邮件任务 / 公招 / 刷理智 / 寻字选关 / 信用商店
│       ├── ui_encoder.rs     # MowerUIEncoder v1.1 + overlay_prototypes.json 零重训叠加
│       ├── ocr.rs            # PP-OCRv4_mobile 离线 det + rec
│       └── recruit*.rs       # 国服官方 163 干员公招池与非阻塞保留求解器
├── app/                      # Android 壳（Compose + MediaProjection + Accessibility）
├── scripts/                  # 日常构建部署、设备控制台与无障碍保活
│   ├── deploy.sh             # 一键构建、安装并恢复无障碍
│   ├── mowerctl.sh           # 宿主机 ↔ App 直连 CLI 控制台
│   └── keep_a11y.sh          # MIUI / HyperOS 无障碍抢占保活
├── training/                 # 离线训练、模型导出与数据工具（uv + venv）
│   ├── ui_encoder/           # MowerUIEncoder 训练、增强、Colab 打包与发布导出
│   ├── ocr/                  # PP-OCRv4 导出校验与严格基准评测
│   └── tools/                # 数据集审计与国服公招表烘焙
├── collector/                # Waydroid / 真机离线视觉数据集采集器与专用 MCP Server
└── docs/                     # ADR、开发指南、真机/Waydroid 调试手册与历史实测记录
```

## 环境与常用命令

四个 devShell（均只提供工具版本，构建全程走 `cargo` / `./gradlew` / `uv` 原生流程）：

| Shell | 进入 | 用途 |
|---|---|---|
| `default` | `nix develop` | `mower-core` 本地单测、`cargo-ndk` 交叉构建、`cocogitto`、`adb` |
| `android` | `nix develop .#android` | Android 壳：JDK 17 + SDK 35 + `adb`，运行 `./gradlew` |
| `training` | `nix develop .#training` | 训练与模型导出：Python 3.12 + `uv` + `ffmpeg` |
| `collector` | `nix develop .#collector` | 视觉数据集采集器与 MCP Server：Python 3.12 + `uv` + `adb` |

```bash
# 1. Rust 核心单测
cd mower-core && cargo test

# 2. 交叉编译 + 生成 UniFFI Kotlin 绑定（生成物不入库；Waydroid 联调加 MOWER_BUILD_X86_64=1）
cd mower-core && ./build-android.sh

# 3. 构建 Debug APK（需先跑过 build-android.sh）
./gradlew assembleDebug

# 4. 一键构建、安装并恢复无障碍
scripts/deploy.sh

# 5. 宿主机直连控制台（查看状态 / 影子模式 / 热更日常计划 / 拉取失败现场）
scripts/mowerctl.sh status
scripts/mowerctl.sh shadow_on
scripts/mowerctl.sh plan --stage 1-7
scripts/mowerctl.sh fail
```

## 当前状态

**v2 架构（Phase 1 & Phase 2）已完成并经 Waydroid 20:9 实机全链路验收**：

- **全仓纯 v2 轻装**：已彻底移除早期 Lua 实验与 M2–M3 模板/指纹旧路线，统一收敛为单一 UniFFI 门面 `MowerEngine` + 单一真相源 `EngineTick`。
- **感知与安全防线**：`MowerUIEncoder v1.1` 双头输出 + `TemporalSmoother`（普通屏 2-of-3 滞回 / 高危 1 帧零延迟熔断 + `cancelPendingGestures`）+ `SafetyPreGate`（前台包名看门狗 / 45 s 加载超时）+ `ActionGuard`（主页设置/源石禁区 + `1.8 s Back` 全局冷却）。
- **已落地的日常任务**：
  1. 签到 / 邮件 / 每日与周常任务（`CheckinMailMissionsTask`）
  2. 公开招募（`RecruitTask`：真实国服 163 干员池；高资/资深**不中断日常**，自动保留槽位并记入 `AttentionItem`，收工后推送汇总通知与顶部卡片）
  3. 刷理智（`FarmSanityTask`：支持续刷上次作战与 `StageSelectTask` 寻字选关；`stage_detail` 异步 PP-OCRv4 自动校准理智与单关消耗；理智耗尽任务级干净收工，继续执行后续领任务）
  4. 信用商店安全骨架（`CreditMallTask`）
- **热更新与零重训扩展**：支持运行时 3 ms 热更 `DailyPlan`（免重加载 ONNX），以及通过外部 `overlay_prototypes.json` 零重训适配新活动页/新主页主题。

**下一阶段（Phase 3）**：基建自动换班、增量 `overlay_prototypes.json` 一键采集工具，以及真机多日无人值守稳定性烤机。

## 相关文档

- 开发规范与新增任务清单：[docs/dev-guide.md](./docs/dev-guide.md)
- 真机与 Waydroid 调试工作台：[docs/device/debugging.md](./docs/device/debugging.md)
- 文档体系与全部 ADR 索引：[docs/DOCS.md](./docs/DOCS.md)
