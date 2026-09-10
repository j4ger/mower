# 真机联调记录 2026-09-11：从「建流都起不来」到导航链跑通四跳

承接 [2026-09-09 记录](real-device-debug-2026-09-09.md)。本轮首次把 ADR-0003 的
定位器管线与「单应用捕获」放到真机上跑，结论：**导航链已能连续推进**
（`maintheme → ep_intro → ep00_map → ep01_intro → ep01_map`），每一跳都是识别到屏、
按解算位置点击；识别不到时按设计停机而不是猜。

设备：小米 pandora（HyperOS，Android 15 / SDK 35），物理 1220×2656，游戏横屏
2656×1220，采集 1328×610。游戏为 B 服（`com.hypergryph.arknights.bilibili`）。

## 一、拦住建流的两个缺陷（已修，含回归测试）

### 1. 状态边框跨线程改 View → 建流被兜底 catch 吞掉

```
E Mower: showBorder failed: Only the original thread that created a view hierarchy can touch its views. Expected: main Calling: mower-capture
E Mower: startCapture failed
E Mower: android.view.ViewRootImpl$CalledFromWrongThreadException ...
    at ...MowerAccessibilityService.showBorder(MowerAccessibilityService.kt:238)
    at ...CaptureService.startCapture(CaptureService.kt:455)
```

`setBorder` 的调用点分布在捕获线程与显示监听线程上，异常冒泡进 `startCapture` 的
兜底 `catch` 后直接 `stopSelf()`——一次 UI 线程违规毁掉整个捕获。

修法：`setBorder` 内部做线程归位（非主线程 post 到主线程），并把捕获路径里的边框
调用改成尽力而为（边框只是状态指示，不该有能力中断建流）。

### 2. 「游戏已前台」判据在真机上全程为假

`poll: a11y=false am=false pkg=com.hypergryph.arknights.bilibili` —— 20 秒超时后
才继续，白等一轮。原因是 MIUI 反复重绑无障碍服务（实测约每 12 秒一次
`accessibility service connected`），事件路径 `currentPackage` 与 `windows` 主动探测
都拿不到值；`getRunningTasks` 在 Android 10+ 只返回自己的任务，本来就不可用。

修法：加第三条完全不走无障碍的判据——**屏幕旋转到横屏**（游戏强制横屏，转横屏就是
「游戏接管屏幕」的直接证据）。实测 1 秒内命中就绪，不再等超时。

## 二、未知屏降级阶梯退化成连点器（已修，含回归测试）

原实现按 `((elapsed - 8s) / 8s) % 3` 每帧重算档位并直接返回动作，**没有任何节流**，
同一档位窗口内每帧都发同一个点击。真机实测：

```
tap(882,862) dispatched=true   × 30 余次（8 秒内，约 3 次/秒）
```

后果不只是刷屏：返回键那一档把游戏**正在加载的转场**打断，导航就此卡死；累计
`taps=222`。这与「宁停不乱点」正好相反。

修法：每档只发一次，档间留 4 秒观察窗，三档用尽后静默等待人工介入（>45s 仍未知才
FAIL_SAFE）；重新识别成功后档位归零。修复后日志形态：

```
未知屏 → 弹窗取消位 → Tap(0.332,0.707)
降级档已用尽，等待人工介入 → Wait(500ms)
… 4s 后 …
未知屏 → 屏幕中央 → Tap(0.500,0.500)
降级档已用尽，等待人工介入 → Wait(500ms)
… 4s 后 …
未知屏 → 返回键 → Back
```

## 三、捕获必须选「单应用」（架构级修正）

整屏捕获会把我们的状态边框录进帧。实测同一屏 `ep_intro`：

| 采集方式 | 锚区 0（左上） | 锚区 2 | 备注 |
|---|---|---|---|
| 整屏（含边框） | 距离 8 | 6 | 边框颜色随 FSM 状态变（绿/琥珀/红） |
| 单应用（无边框） | **距离 0** | 4 | 指纹不再依赖决策状态 |

改用「共享一个应用 → 明日方舟」后，App 面板与边框天然不进帧流，也与「面板展开即
暂停」的设计意图一致。`mowerctl.sh capture` 已把这条授权路径做成一条命令。

## 四、识别阈值：4 锚区全中过于苛刻

`maintheme` 卡在 UNKNOWN 的根因不是缩放也不是边框：4 个锚区里 3 个命中
（距离 4 / 2 / 6），只有「中部偏左」锚区距离 32——那片区域正好是**会飘动的白色光带**。
锚区一旦落在动画区就永远不可信，要求它命中没有意义。

修法：命中线由 `≥0.85`（4/4）降为 **`≥0.75`（3/4）**，容差仍 ≤6/64。误判方向相反的
状态仍需 3 个锚区同时巧合命中，而实测各错误候选得分均为 0.00，区分度充足。

## 五、定位器管线真机首跑

轮播 EP01 卡片原先写死坐标 `(910,723)`，实测该位置是卡片左侧的空白——卡片中心在
最左端时是 `(1595,713)`（≈0.60, 0.58），随滚动状态漂移，写死必点空。

改为 `NavAct::TapTpl` + `ep01_card` 模板：

- 模板取自 dump 帧 `x 712–888 / y 248–432`（用两帧逐像素差值挑出动画扫不到的稳定区，
  左侧人影、右缘高光都避开）；交叉帧验证：正确位置 MAD 2.71（阈值 12），
  全图搜索无假阳性，结构强度 std=64；
- 真机日志 `maintheme → ep_intro → Tap(0.602,0.557)` → `tap(1600,680) dispatched=true`，
  点完确实进入章节介绍页。

顺带否掉一条错误策略：路由里的「向右拖到最左」在游戏里是**唤出左侧章节抽屉**的手势
（会把界面遮住），不是轮播滚动，已删除；轮播本来就停在最左端。

## 六、章节结构纠正（NAV 表据此修正）

实测画面：EP00 = **序章**（地图上是 0-1 / 0-2 / TR-1 / TR-2），EP01 = 含 1-7 的主线章节。
所以 `ep00_map → 点 EPISODE 01` 落地的不是地图，而是 **EP01 的章节介绍页**（与 EP00 的
介绍页插图不同，属不同屏幕类型），需要再点一次「前往章节」。已新增 `ep01_intro` 屏幕
与对应边。

## 七、工具体系（本轮新增，均与 Rust 逐位对齐）

- `training/collect/fingerprint.py`：从帧采指纹条目（`--append` 落库为多变体）；
- `training/collect/make_template.py`：从帧裁 `.tpl`，报方差/饱和告警并打印先验坐标；
- 两者共用 Rust 侧的已知答案基准（`perception::tests::phash64_reference_fixture`
  ↔ `fingerprint.py --self-test`）。

**踩坑（值得单独记）**：Python 3.12 起 `sum()` 对浮点改用 Neumaier 补偿求和，与 Rust 的
`sum += ...` 结果不同，会让个别 DCT 系数跨过中位数阈值、翻掉约 6 个 bit——用它采出来的
指纹会系统性漏识，而现象只是「识别率莫名偏低」。工具已改为朴素累加并用基准测试钉住。

## 八、环境行为（非缺陷，但要按它安排联调）

- **MIUI greezer 冻结后台进程**：`dumpsys greezer` 的冻结列表出现本进程 pid 时，
  adb 广播被以 `reason: Greezer Denial` 拒投递，CLI、帧处理、注入一并停摆。实测发生在
  **建流前空转**阶段（捕获没跑起来、进程只是轮询），捕获真正运行后不再出现。省电策略
  「无限制」与自启动均已开启仍然会被冻，所以：联调时让帧流一直跑着。
- **控制台广播也受此影响**：App 在后台被冻时 `mowerctl` 的命令会静默丢失，先看
  `dumpsys greezer` 再怀疑代码。
- MIUI 首次拉起游戏会弹「除草机 想要打开 明日方舟」，点「始终允许」一次即可。

## 九、下次继续（按优先级）

1. **逐屏刷新指纹**：`ep01_map`（1-7 所在的地图）与后续 `stage_detail / squad / battle /
   settlement` 均需按「dump → 离线看分 → 确认画面 → `--append`」补变体；这是当前唯一
   阻塞整轮跑通的点，且已有工具与流程。
2. **采集 `stage_detail` 的模板**，把「开始行动」按钮从坐标改为 `tap_tpl`。
3. 结算/退出确认框入库（`dismiss` 路径）。
4. 长跑稳定性：连续 10 轮 + 断电/锁屏/来电扰动下的重同步验证。
