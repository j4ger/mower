# 除草机 v2 开发指南：新增日常任务与安全红线

> **活文档（Living Doc）**：新增 `DailyTask`、修改导航边表或发版前，均须对照本文清单逐项核对。架构原理见 [architecture.md](./architecture.md)，调试操作见 [debugging.md](./debugging.md)。

---

## 1. 新增一个 `DailyTask` 的 6 步标准清单

以新增 `BaseShiftTask`（基建换班）为例：

### 第 1 步：实现强类型任务（`core/src/tasks/<name>.rs` 或子目录）
- 实现 `crate::engine::task::DailyTask` trait：
  - `id(&self) -> &'static str`（稳定标识，如 `"base_shift"`）；
  - `label(&self) -> &'static str`（中文名，如 `"基建换班"`）；
  - `status_glyph(&self) -> &'static str`（单字状态字，供 46 dp 悬浮球与面板共用，如 `"基"`）；
  - `tick(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep`。
- **编码约束**：
  - `tick` 保持**纯确定性**：只读 `&WorldState`，不直接碰文件、线程、系统时钟或 ONNX；
  - 界面按钮坐标一律使用 `crate::types::Pos::Rel`（Unity `CanvasScaler(Expand, 16:9)` 锚定公式）；
  - 需读文字时先等画面落定（`world.motion.is_settled`），再返回 `TaskStep::NeedOcr(...)` 由后台 `OcrWorker` 异步回填；
  - 正常业务终点（无空闲槽位、理智不足、无待领奖）返回 `TaskOutcome::Done` 或 `TaskOutcome::Skipped`，绝不阻断后续任务；仅异常/红线返回 `TaskOutcome::Failed`。

### 第 2 步：核查 `ScreenGraph` 安全边（`core/src/engine/nav.rs`）
- 确认任务所需的起止屏在 `ScreenGraph::arknights_default()` 中连通；
- 严禁新增指向 `danger_*` 的导航边（由 `default_graph_contains_zero_danger_targets` 单测强约束）；
- 需要返回键的边必须标注 `requires_back_bar = true`，并在 `home` / `dialog_confirm` 上永不发 `Back`。

### 第 3 步：扩展配置 Schema 与工厂
- 在 `core/src/engine/task.rs` 的 `TaskConfig`（`#[serde(tag = "type", rename_all = "snake_case")]`）增加配置变体，新增字段提供默认值以兼容旧 JSON；
- 在 `core/src/tasks/mod.rs` 的 `build_tasks(&DailyPlan)` 中注册构建逻辑。

### 第 4 步：编写纯 Rust 离线仿真单测
直接构造 `WorldState` 序列驱动 `PipelineEngine`（无需 ONNX 与真机），至少覆盖：
1. 正常完整路径（导航 → 落定 → OCR 回填 → 动作 → `Done`）；
2. 异常与边界兜底（OCR 缺失/低置信度、目标缺失有界退出、意外弹窗 `Failed`）；
3. 任务级隔离（本任务 `Done`/`Skipped` 后，后续任务照常推进）；
4. 高价值发现路径（如触发 `AttentionItem`，验证零破坏性点击并正确写入账本）。

### 第 5 步：接入 Android 壳
- `android/app/src/main/java/dev/j4ger/mower/RuntimeBus.kt`：补任务开关字段；
- `android/app/src/main/java/dev/j4ger/mower/core/PipelineDriver.kt`：在 `buildPlanJson` 按执行顺序组装 `TaskConfig`；
- `android/app/src/main/java/dev/j4ger/mower/ui/RunScreen.kt`：在「日常计划 · 任务编排」中加 `PlanToggleRow`；
- 如需命令行热更新，同步补充 `ControlReceiver.kt` 与 `scripts/mowerctl.sh`。

### 第 6 步：验证闭环
```bash
nix develop -c cargo test --manifest-path core/Cargo.toml
nix develop -c sh -c 'MOWER_BUILD_X86_64=1 scripts/build-core.sh'
nix develop .#android -c sh -c 'cd android && ./gradlew assembleDebug'
```
并在 Waydroid 小号先开 `shadow_on` 观察识别与导航，再切 `shadow_off` 验证实际点击。

---

## 2. 安全红线检查清单（合入前必查）

- [ ] **1 帧高危零延迟熔断**：`danger_*` 或 `is_danger_or_pay >= 0.50` 绕过平滑，当帧立即产出 `Action::PauseCapture` + `StopReason::DangerScreen` + `cancel_pending = true`。
- [ ] **在途手势即时取消**：`tick.cancel_pending || tick.stop != null || tick.action == PauseCapture` 以及切后台/锁屏/展开面板时，立即调用 `cancelPendingGestures()`。
- [ ] **主页禁区与返回冷却**：`ActionGuard` 永久拦截主页左上设置齿轮与顶部货币/源石 `+` 条，`Back` 保持 1.8 s 全局冷却。
- [ ] **绝不盲点**：结算页、未知弹窗或 `UNKNOWN` 屏禁止瞎点屏幕中心。
- [ ] **高价值非阻塞保留**：稀缺资源（公招高资/资深/5★+ 保底等）零消耗保留并写入 `AttentionItem`，收工后统一通知提醒。
- [ ] **Release 清单安全**：外部调试广播接收器仅声明在 `android/app/src/debug/AndroidManifest.xml`。
- [ ] **小号隔离联调**：Waydroid 主动点击测试严禁登录个人大号。

---

## 3. 零重训扩展新活动/新主题（`overlay_prototypes.json`）

`UiEncoder` 加载内置 `prototypes.bin` 后会自动合并同目录的 `overlay_prototypes.json`。外部覆盖目录位于 `/sdcard/Android/data/dev.j4ger.mower/files/models/ui_encoder/`，可通过 `scripts/mowerctl.sh sync <overlay_prototypes.json>` 推送。

```json
{
  "prototypes": [
    {
      "state": "home",
      "embedding": [0.012, -0.045]
    }
  ]
}
```
> 向量须为 128 维 L2 归一化特征；严禁将高危页误标为安全状态，上线前先用 `shadow_on` 观察置信度与次优间隔。

---

## 4. 发布构建与 16 KB 页对齐检查

Android 15+ 强制原生库满足 16 KB ELF 页对齐；Release 包只保留纯真机 `arm64-v8a`（不设 `MOWER_BUILD_X86_64`）：

```bash
nix develop -c scripts/build-core.sh
nix develop .#android -c sh -c 'cd android && ./gradlew assembleDebug'

TMPDIR=$(mktemp -d)
unzip -q -j android/app/build/outputs/apk/debug/app-debug.apk 'lib/arm64-v8a/*.so' -d "$TMPDIR"
for f in "$TMPDIR"/*.so; do
  echo "$(basename "$f"): $(readelf -lW "$f" | awk '$1=="LOAD"{print $NF}' | sort -u | tr '\n' ' ')"
done
rm -rf "$TMPDIR"
```
全部输出对齐值必须 `>= 0x4000`。
