# 除草机（Mower）

明日方舟日常自动化 Bot——放下它，它自己把今日草坪（日常）清理干净。

- **架构**：Kotlin 壳 + Rust 核（UniFFI），全离线推理，无 Root / 无 Shizuku
- **目标**：Android 7.0+（名义下限），实测保证 Android 10+ 真机
- **调试**：真机 Only，不引入模拟器
- 完整技术方案见 [plan.md](./plan.md)（本地文档，不入库，唯一真相源）
- 文档体系与决策记录见 [docs/DOCS.md](./docs/DOCS.md)

## 仓库结构

```
arknights-mower/
├── flake.nix / flake.lock   # 工具版本宪法：只锁版本，Nix 不参与构建
├── .envrc                   # direnv：cd 即入环境
├── mower-core/              # Rust 核心（感知/决策/安全），cargo 原生构建
├── app/                     # Android 壳（Compose），./gradlew 原生构建
└── training/                # 训练管线（uv + venv，PyTorch 不进 Nix）
```

## 环境与常用命令

三个 devShell（也可直接 `nix develop`）：

| Shell | 进入 | 用途 |
|---|---|---|
| `default` | `nix develop` | mower-core：本地开发/单测 + cargo-ndk 交叉构建 + adb |
| `android` | `nix develop .#android` | app：JDK17 + SDK + adb，`./gradlew` 原生构建 |
| `training` | `nix develop .#training` | 训练：python312 + uv + ffmpeg |

```bash
# Rust 核心：单测
cd mower-core && cargo test

# Rust 核心：交叉编译 aarch64 并生成 Kotlin 绑定（输出进 app/，未提交）
cd mower-core && ./build-android.sh

# Android 壳：构建 debug APK（需先跑过 build-android.sh，jniLibs/bindings 才存在）
./gradlew assembleDebug

# 真机安装
adb install -r app/build/outputs/apk/debug/app-debug.apk

# 一键构建安装（含无障碍恢复）：training/collect/deploy.sh
# 调试控制台：status/screen/events/dump/... 见 training/collect/mowerctl.sh
```

首次使用：`nix flake lock` 已提交；direnv 用户 `cd` 进目录即自动进入 `default` shell。

## 当前状态

**M3 刷理智已跑通一轮**（M1 打地基已真机验收，M2 感知链路可用）：
- flake 三 devShell（mower-core / android / training），构建全走 cargo / gradlew 原生流程
- Rust 核 + UniFFI：T0 帧差分、T1 感知目标（局部素材 + 布尔屏幕规则，ADR-0004）、
  语义化定位（找到才点）；
  刷理智 FSM（状态驱动导航图 + 守卫，ADR-0002；任务声明 TaskDef 数据化 + 阶段壳零任务词汇，ADR-0003）
- 捕获链路：MediaProjection **单应用投影**（只录游戏窗口，overlay 不进帧）→ 半分辨率
  → LOW/IDLE 两档节流（FSM 转移即下发）→ 帧帧必 close
- 无障碍注入：dispatchGesture + 随机延迟；MIUI 游戏加速抢占由宿主机 adb 保活自愈
- 悬浮状态胶囊（环色四态；除草呼吸/停机闪烁；单击操作条、长按暂停、拖动吸附）+
  展开即暂停（INTERACTIVE：帧流关断 + 手势取消，恢复必重同步）
- 控制面板 v2：运行/调试双页深色 UI；事件流水（机内决策视角）；展开面板自动暂停
- 宿主机 CLI（`training/collect/mowerctl.sh`）：status/screen/events/dump/pause/resume/
  reload/**capture**（一键授权并选捕获目标）/注入 等 adb 直达命令，
  联调工作流见 [docs/device/debugging.md](./docs/device/debugging.md)
- 采集工具：`percept.py`（目标素材裁剪 + 离线验收 `eval`）、`synth_frames.py`（无设备合成回归），
  验收跑的是**生产匹配器**（`percept_eval`），并共用亮度公式基准防工具偏离核心

**实验分支 `experiment/lua-decision`**：Lua 决策路由（脚本出路由行、安全壳留
Rust，热换免重装）+ 定位器管线（模板匹配，`tap_tpl` 找到才点）——实测数据与
取舍见 [ADR-0003](./docs/adr/0003-locator-pipeline-no-dsl.md)，主线合入待触发条件。

下一步 **M3 收尾**：采第一屏真实目标素材并过离线验收（`percept.py eval`）→ 多轮连续跑
（`rounds 3`）→ 稳健性（锁屏/来电/
误触返回后的恢复）→ 逐屏复核 `home / terminal / ep00_map` 的旧指纹条目 → 10 轮无人值守验收。

## 真机调试

面板 + CLI 双通道操作参考见 [docs/device/debugging.md](./docs/device/debugging.md)；
真机踩坑记录见 [2026-09-09](./docs/device/real-device-debug-2026-09-09.md) 与
[2026-09-11](./docs/device/real-device-debug-2026-09-11.md)。
