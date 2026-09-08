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
```

首次使用：`nix flake lock` 已提交；direnv 用户 `cd` 进目录即自动进入 `default` shell。

## 当前状态

**M1 打地基已完成**（真机 HyperOS 验收通过）：
- flake 三 devShell（mower-core / android / training），构建全走 cargo / gradlew 原生流程
- Rust 空核 + UniFFI：T0 帧差分 + Action 契约，7/7 单测
- 捕获链路：MediaProjection 全屏投影 → 半分辨率（1220×2656 → 610×1328）→ LOW ~4fps 节流 → 帧帧必 close
- 无障碍注入：dispatchGesture + 随机延迟；帧坐标 → 屏幕坐标换算
- 状态边框：TYPE_ACCESSIBILITY_OVERLAY 四态（绿呼吸/琥珀/红常亮/待机）+ 底边中央 48×24dp 把手
- 展开即暂停：把手 → INTERACTIVE（setSurface(null) 关断帧流 + 取消手势）→ 收起恢复 + 重同步 + 10min 自动恢复
- 可见性看门狗（锁屏挂起/恢复重同步，M1 简化版）+ API 31+ setFrameRate hint

下一步 **M2 认识游戏**：真机采集 → T1/T1.5 指纹与模板 → 首帧身份校验 → 录制回放工作台；
游戏窗口裁剪（无障碍 bounds → Rust 裁剪）随首帧校验一并落地。
