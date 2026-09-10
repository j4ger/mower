# 真机调试记录：M3 农场模式首次联调（2026-09-09）

> 设备：Redmi Turbo 4 Pro / HyperOS / Android 15 / 1220×2656
> 目标：M3 刷理智 FSM 真机跑通一轮
> 结果：**导航链路走到第 6/15 步**（前 6 步全部注入成功），未完成整轮。
> 本文记录 7 个真机才暴露的缺陷与修复，作为 M3 验收与国产 ROM 适配的输入。

## 修复的缺陷（按发现顺序）

| # | 现象 | 根因 | 修复 |
|---|---|---|---|
| 1 | 点「开始除草」提示"未检测到方舟" | Android 11+ 包可见性限制，未声明 `<queries>` 查不到其他应用 | manifest 加 `<queries>` 列 5 个客户端包名 |
| 2 | 拉起游戏后授权弹窗不出现 | 游戏到前台后 App 退后台，**后台启动 Activity 被系统拦截** | 改为「先授权（App 在前台）→ 服务拉起游戏」 |
| 3 | 全屏点按无效 | 捕获表面是**竖屏** 610×1328，游戏内容横屏 → 锚区全错位 | 捕获尺寸按 `DisplayMetrics` + 旋转角取横屏（1328×610） |
| 4 | 方向切换后仍认不出 | 建流时方向未稳定 | **事件驱动**：`DisplayListener.onDisplayChanged` + `onCapturedContentResize` → `virtualDisplay.resize()` 热切换（无 `postDelayed` 猜测） |
| 5 | 主页识别失败（UNKNOWN） | 指纹库锚区**全选在动态区**（横幅/立绘/数字） | 用 `training/pick_anchors.py` 量化选锚：8 张真主页两两 pHash ≤6/64 的区域 |
| 6 | 指纹库含误标帧 | `tour_bf_home_final/check` 实为导航浮层，非主页 | pHash 离群检测剔除；构建脚本记录原因 |
| 7 | 返回键连按 → 退出确认框死循环 | **方舟退出框不响应返回键**，只响应点击 | 未知屏策略轮转：点取消位 → 点中央 → 返回键，每 8s 换一档 |

## 厂商行为（MIUI/HyperOS）

- **重装 APK 会移除无障碍服务**（系统强制），必须重新启用；
- **游戏启动时 MIUI 游戏加速抢占无障碍**，把本服务从 `enabled_accessibility_services` 移除；
- **App 无 `WRITE_SECURE_SETTINGS`**（系统权限），无法自行恢复 → 调试期由宿主机
  `training/collect/debug_pipeline.sh` 用 adb 每 2s 检查恢复；
- 服务被移除后处于 `Crashed services` 状态：`instance != null` 但
  `performGlobalAction` 全部返回 false——**必须探测真实可用性**（`probeBack()`）。

## 调试工具沉淀

| 工具 | 用途 |
|---|---|
| `training/collect/mowerctl.sh` | CLI 控制台：status/farm_on/sanity/logs/tap/a11y |
| `training/collect/debug_pipeline.sh` | 宿主机 adb 保活（绕过 MIUI 抢无障碍） |
| `training/pick_anchors.py` | 锚区量化评估（多帧两两 pHash，≤6/64 才可用） |
| `ControlReceiver` | adb 广播直达 App 内部（避免截图+模拟点击） |

## 下一步（M3 收尾）

1. **第 6 步后的屏幕识别**：`ep_intro`（EP 卡片点击后）未入库 → 补采该屏多变体；
2. **分屏误触发**：滑动 `swipe(500,620→2500,620)` 可能触发 HyperOS 分屏手势，
   考虑改为点击代替滑动（或缩短滑动距离、避开屏幕边缘）；
3. **弹窗识别**：退出确认框应进指纹库（当前按未知屏处理），避免误触；
4. 真机 10 轮无人值守验收。
