# AGENTS.md — 除草机（Mower）协作指南

面向在本仓库工作的 AI 代理与人类协作者。完整技术方案与里程碑见 `plan.md`
（本地文档，不入库，唯一真相源——改设计先改 plan）。

## 项目是什么

明日方舟日常自动化 Bot（Android）：刷理智、基建、招募、领奖。
中文产品名 **除草机**，英文 id **Mower**，包名 `dev.j4ger.mower`。

架构：Kotlin 壳（Compose）+ Rust 核（mower-core，UniFFI 桥接），
全离线推理，无 Root / 无 Shizuku，**真机 Only（不引入模拟器）**。

## 硬约束（违反 = 返工）

1. **Nix 只是工具版本宪法**：devshell 只管工具版本；构建必须走
   `cargo` / `./gradlew` / `uv` 原生流程，任何构建逻辑不得依赖 nix 命令。
2. **帧铁律**：每帧无条件 `image.close()`；`maxImages ≤ 3`；暂停用
   `setSurface(null)`，绝不 release 重建 VirtualDisplay。
3. **宁停不乱点**：识别不确定时降级链全败即 FAIL_SAFE 停机，禁止猜测重试。
4. **层职责**：OS 权限/系统 API 留 Kotlin；计算密集、确定性逻辑进 Rust。
   帧数据不过 Java Bitmap。
5. **恢复一律重同步**：INTERACTIVE / TARGET_HIDDEN 恢复后丢弃差分基线，
   不对暂停期间的世界做任何假设。
6. **生成物不入库**：`app/src/main/jniLibs/`、`app/src/main/java/uniffi/`
   （由 `mower-core/build-android.sh` 生成）——勿手改、勿提交。

## 仓库结构

```
flake.nix / flake.lock   工具版本（三 devShell: default=mower-core / android / training）
mower-core/              Rust 核心：感知/决策/安全（cargo 原生构建）
  └── build-android.sh   交叉编译 aarch64 + 生成 UniFFI Kotlin 绑定 → app/
app/                     Android 壳（Compose；./gradlew 原生构建）
training/                训练管线（uv + venv；PyTorch 不进 Nix）
```

## 环境与常用命令

```bash
# 进入环境：direnv allow（或手动 nix develop / nix develop .#android / .#training）

# Rust 单测
nix develop -c sh -c 'cd mower-core && cargo test'

# 交叉编译 + Kotlin 绑定（跑过之后才能构建 APK）
cd mower-core && ./build-android.sh

# Android 构建（需先跑 build-android.sh）
nix develop .#android -c ./gradlew assembleDebug

# 真机安装与日志
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb logcat -s Mower:I
```

- 真机工作流：USB 首连后 `adb tcpip 5555` 走 WiFi（HyperOS 会杀 tcp adbd，
  掉线重连即可）；安装被 `INSTALL_FAILED_USER_RESTRICTED` 拦时检查
  开发者选项「USB 安装」开关并保持亮屏。
- UniFFI 注意：导出的 object 方法不能 `&mut self`（Arc 不可变借用），
  用内部 `Mutex<InnerState>`。

## 提交规范

**Conventional Commits**，由 cocogitto 的 commit-msg hook 强制
（`cog install-hook` 安装；提交信息不合规范会直接被拒）。

```
<type>(<scope>): <summary>

type:  feat fix docs chore refactor test perf
scope: core / app / training / flake（可省略）
```

## 代码风格

- 注释用中文，写"为什么"而不是"做了什么"。
- Kotlin：单 Activity + Compose；跨服务状态统一走 `RuntimeBus`（StateFlow）。
- Rust：`uniffi::Error` 表达跨 FFI 错误；工具链与 CI 版本以 `flake.lock` 为准。

## 当前状态

M3（刷理智）真机联调中；当前里程碑与验收标准见 README「当前状态」。
决策层扩展方向见 `docs/adr/0003`（任务表数据化 + 定位器管线；
Lua 决策路由在 `experiment/lua-decision` 分支，主线合入待触发条件）。
