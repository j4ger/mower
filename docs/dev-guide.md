# 除草机 v2 开发指南：新增日常任务与安全红线

面向长期迭代维护的工程规范手册。任何新增 `DailyTask`、修改导航边表或接入新感知能力，均须对照本文清单逐项落位与自检。

---

## 1. v2 核心架构速览

```
MediaProjection (半分辨率 RGBA)
   │
   ▼
CaptureService (Kotlin) ──▶ PipelineDriver ──▶ MowerEngine (Rust UniFFI 单一门面)
                                                   ├── FrameDiff (64×36 静止判定)
                                                   ├── UiEncoder v1.1 (82屏原型 + 4维正交头, ~14ms)
                                                   ├── TemporalSmoother (普通 2-of-3 / 高危 1 帧零延迟)
                                                   ├── OcrWorker (独立后台线程, screen_epoch 防过期)
                                                   ├── SafetyPreGate (前台 / 高危 / 45s 加载超时)
                                                   ├── PipelineEngine + ScreenGraph (安全 BFS 导航)
                                                   ├── DailyTask[] (强类型日常任务集)
                                                   └── ActionGuard (主页禁区 / 坐标夹紧 / 1.8s Back 冷却)
                                                   │
                                                   ▼ EngineTick (单一真相源)
CaptureService ──▶ RuntimeBus (UI 投影) + Accessibility 注入 + 待关注汇总通知
```

核心原则：**Kotlin 壳只做系统胶水与状态投影，业务逻辑、防抖、安全门控、文案提示全部留在 Rust。**

---

## 2. 新增一个 `DailyTask` 的标准清单

以未来新增 `BaseShiftTask`（基建换班）为例，按以下 6 步闭环推进：

### 第 1 步：实现强类型任务状态机（`mower-core/src/tasks/<name>.rs`）
- 实现 `crate::core::task::DailyTask` trait：
  - `id(&self) -> &'static str`（稳定机器标识，如 `"base_shift"`）；
  - `label(&self) -> &'static str`（面向用户中文名，如 `"基建换班"`）；
  - `status_glyph(&self) -> &'static str`（单字状态标识，供 46 dp 悬浮球与面板共用，如 `"基"`）；
  - `tick(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep`。
- **强约束**：
  - `tick` 必须是**纯确定性函数**：只读 `&WorldState`，不直接碰线程、文件、时钟或 ONNX；
  - 坐标一律使用 `crate::core::types::Pos::Rel`（Unity `CanvasScaler(Expand, 16:9)` 锚定公式），禁止硬编码某台设备的绝对像素；
  - 需要读文字时返回 `TaskStep::NeedOcr(OcrRequest::rec_roi(...) / det_rec_roi(...) / det_rec(...))`，由 `PipelineEngine` 调度后台 `OcrWorker` 异步回填，并在消费前等待画面落定（`world.motion.is_settled`）；
  - 任何可预期的业务终点（如理智不足、无空闲公招位、无待换班干员）返回 `TaskOutcome::Done { summary }` 或 `TaskOutcome::Skipped { reason }`，**绝不阻塞后续任务**；只有真正异常/红线才返回 `TaskOutcome::Failed { stop, detail }`。

### 第 2 步：核查 `ScreenGraph` 导航边（`mower-core/src/core/nav.rs`）
- 确认任务所需的起点与终点屏均存在于 `ScreenGraph::arknights_default()`；
- **铁律**：新增导航边严禁指向任何 `danger_*` 屏（`default_graph_contains_zero_danger_targets` 单测会强校验）；
- 若屏幕存在返回栏才允许 `Back` 边，确保 `requires_back_bar = true`，并在 `home` / `dialog_confirm` 上永不发 `Back`。

### 第 3 步：扩展配置 Schema 与任务工厂
- 在 [task.rs](file:///home/j4ger/Documents/mower/mower-core/src/core/task.rs) 的 `TaskConfig`（`#[serde(tag = "type", rename_all = "snake_case")]`）新增配置变体，并为新增字段提供安全默认值；
- 在 [tasks/mod.rs](file:///home/j4ger/Documents/mower/mower-core/src/tasks/mod.rs) 注册模块并在 `build_tasks(&DailyPlan)` 中构造任务实例；
- 确认 `default_daily_plan_json()` 与旧 JSON 配置保持向后兼容。

### 第 4 步：编写离线纯 Rust 仿真单测（必过门槛）
- 构造 `WorldState` 序列，直接驱动 `PipelineEngine` 覆盖以下 4 类场景（无需 ONNX、无需真机）：
  1. 正常完整路径（多跳导航 → 落定等待 → 异步 OCR 注入 → 动作完成 → `TaskOutcome::Done`）；
  2. 异常/边界兜底（OCR 为空或低置信度、目标缺失有界退出、遇到意外弹窗触发 `Failed`）；
  3. 任务级隔离（前置任务耗尽资源/跳过后，后续任务仍能照常执行）；
  4. 高价值发现路径（如触发 `AttentionItem`，验证零破坏性点击且 `ledger.attentions` 正确去重记录）。

### 第 5 步：接入 Kotlin 壳（`RuntimeBus` + `PipelineDriver` + `RunScreen`）
- [RuntimeBus.kt](file:///home/j4ger/Documents/mower/app/src/main/java/dev/j4ger/mower/RuntimeBus.kt)：加开关布尔值；
- [PipelineDriver.kt](file:///home/j4ger/Documents/mower/app/src/main/java/dev/j4ger/mower/core/PipelineDriver.kt)：在 `buildPlanJson(s)` 按执行顺序拼入对应 `TaskConfig` JSON；
- [RunScreen.kt](file:///home/j4ger/Documents/mower/app/src/main/java/dev/j4ger/mower/ui/RunScreen.kt)：在「日常计划 · 任务编排」折叠卡片增加对应 `PlanToggleRow`；
- [ControlReceiver.kt](file:///home/j4ger/Documents/mower/app/src/main/java/dev/j4ger/mower/input/ControlReceiver.kt) 与 [scripts/mowerctl.sh](file:///home/j4ger/Documents/mower/scripts/mowerctl.sh)：如需命令行热切换，同步补 `--ez` 参数。

### 第 6 步：验证闭环
1. `nix develop -c sh -c 'cd mower-core && cargo test'` 全绿；
2. 交叉编译并生成绑定：`MOWER_BUILD_X86_64=1 ./build-android.sh`（真机发布可省略 `MOWER_BUILD_X86_64`）；
3. `nix develop .#android -c ./gradlew assembleDebug` 零编译错误；
4. 在 Waydroid 小号上先开 `shadow_on` 观察识别与导航决策，再开 `shadow_off` 验证实机动作。

---

## 3. 安全红线检查清单（合入主线前必查）

每次改动核心引擎或任务时，必须确认全部 6 条红线未被破坏：

- [ ] **1 帧高危零延迟熔断**：`danger_*` 屏或 `is_danger_or_pay >= 0.50` 不经过 2-of-3 平滑，当帧即产出 `Action::PauseCapture`、`StopReason::DangerScreen`、`cancel_pending = true`。
- [ ] **在途手势即时取消**：只要 `tick.cancel_pending || tick.stop != null || tick.action == PauseCapture`，Kotlin 必调 `cancelPendingGestures()`；切后台/锁屏/展开面板同样立即取消。
- [ ] **主页禁区与返回冷却**：`ActionGuard` 永久拦截主页左上角设置齿轮与顶部货币/源石 `+` 条，`Back` 保持 1.8 s 全局冷却。
- [ ] **绝不盲点**：结算页、模态弹窗或 `UNKNOWN` 屏上，未知内容一律等待或停机，禁止靠“点一下屏幕中心试试”蒙混过关。
- [ ] **高价值非阻塞保留**：涉及稀缺资源（公招高资/资深/5★+ 保底、异常提醒）绝不自动消耗，写入 `AttentionItem` 并保留现场，跑完后汇总推送通知。
- [ ] **小号隔离测试**：Waydroid 主动点击联调严禁登录个人大号。

---

## 4. 零重训扩展新活动/新主题（`overlay_prototypes.json`）

游戏更新新 SideStory 或新主页 UI 主题时，无需立刻重训 ONNX 模型：

- `UiEncoder` 在加载内置 `prototypes.bin` 后，会自动检查同目录下是否存在 `overlay_prototypes.json` 并叠加其中的原型向量；
- 外部覆盖路径：`/sdcard/Android/data/dev.j4ger.mower/files/models/ui_encoder/`（完整目录覆盖内置模型，或用 `scripts/mowerctl.sh sync <overlay_prototypes.json>` 推送）；
- JSON 格式示例：

```json
{
  "prototypes": [
    {
      "state": "home",
      "embedding": [0.012, -0.045, "... 128 维 L2 归一化向量 ..."]
    }
  ]
}
```

- 注意：任何高危界面严禁被误标为安全状态；新原型上线前务必先开 `shadow_on` 观察置信度与次优间隔（`margin`）。

---

## 5. 发布构建与 16 KB 页对齐检查

Android 15+ 要求原生库满足 16 KB ELF 页对齐，发布前按如下口径验收：

```bash
# 1. 纯 arm64-v8a 交叉编译（不设置 MOWER_BUILD_X86_64，避免 Release 包膨胀）
nix develop -c sh -c 'cd mower-core && ./build-android.sh'

# 2. 构建 APK
nix develop .#android -c ./gradlew assembleDebug

# 3. 逐一核查 APK 内所有 arm64-v8a .so 的 PT_LOAD 对齐（必须 >= 0x4000）
TMPDIR=$(mktemp -d)
unzip -q -j app/build/outputs/apk/debug/app-debug.apk 'lib/arm64-v8a/*.so' -d "$TMPDIR"
for f in "$TMPDIR"/*.so; do
  echo "$(basename "$f"): $(readelf -lW "$f" | awk '$1=="LOAD"{print $NF}' | sort -u | tr '\n' ' ')"
done
rm -rf "$TMPDIR"
```
