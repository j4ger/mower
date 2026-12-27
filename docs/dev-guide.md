# 除草机 v2 开发指南：新增日常任务与安全红线

> **活文档（Living Doc）**：新增 `DailyTask`、修改导航边表或发版前，均须对照本文清单逐项核对。架构原理见 [architecture.md](./architecture.md)，调试操作见 [debugging.md](./debugging.md)。

---

## 1. 新增一个 `DailyTask` 的 6 步标准清单

以新增 `BaseShiftTask`（基建换班）为例：

### 第 1 步：实现强类型任务（`core/src/tasks/<name>.rs` 或子目录）
- 实现 `crate::engine::task::DailyTask` trait（Phase 3 推荐通过 `CoroTask` 适配器实现）：
  - `id(&self) -> &'static str`（稳定标识，如 `"base"`）；
  - `label(&self) -> &'static str`（中文名，如 `"基建换班"`）；
  - `status_glyph(&self) -> &'static str`（Phase 3 补齐默认方法并由 `PipelineEngine` 与悬浮球统一消费，如 `"基"`；当前由 `pipeline.rs::glyph_for_world` 按 `id` 映射）；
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

## 2. Phase 3 协程任务编写规范（`CoroTask` + `TaskCtx`）

Phase 3 复杂任务（如基建换班、多步活动刷图）通过 `CoroTask` 适配器实现 `DailyTask: Send`，用纯 `std::future` 顺序流替代手写大枚举状态机：

### 2.1 状态分层与 `checkpoint` 模板
- **持久业务态**放在 `checkpoint` 循环外（如 `done_rooms` / `finished_slots` / 通过 `ctx.with_ledger_mut(...)` 写入 `AccountLedger` 的记录），遇 `Resync` 重同步后不丢失已完成进度；
- **瞬时交互态**放在 `checkpoint` 块内（当前页坐标、已点选项、滚动偏移），遇 `Err(StepErr::Resync(_))` 自动随 `?` 退栈销毁并从最近检查点重新对账恢复；
- **区分外部重同步与运行期漂移**：`ResyncCause::External`（用户切后台、收起悬浮面板、亮屏恢复）属于合法中断，**不扣减**重试预算，且执行器会先等平滑收敛出首个稳定屏再重入 `checkpoint`；仅 `ResyncCause::Drift`（运行期意外跳屏、L1 关弹窗后被踢回主页）扣减局部 `drift_budget`（每次推进持久进度后重置），超预算升级 `TaskOutcome::Failed(StopReason::StepStuck, ...)`。

```rust
// 推荐结构：外层 checkpoint 控制持久进度与漂移预算，内层 async fn 用 `?` 写直线业务
async fn run_task(ctx: TaskCtx, cfg: Config) -> TaskOutcome {
    let mut durable = DurableProgress::default();
    let mut drift_budget = 5u32;
    loop {
        let prev_progress = durable.progress_epoch();
        match run_from_checkpoint(&ctx, &cfg, &mut durable).await {
            Ok(outcome) => return outcome,
            Err(StepErr::Resync(ResyncCause::External)) => continue,
            Err(StepErr::Resync(ResyncCause::Drift)) => {
                if durable.progress_epoch() != prev_progress {
                    drift_budget = 5;
                } else if drift_budget == 0 {
                    return TaskOutcome::Failed {
                        stop: StopReason::StepStuck,
                        detail: "连续非预期跳屏重同步超过上限".into(),
                    };
                } else {
                    drift_budget -= 1;
                }
            }
            Err(StepErr::Fatal { stop, detail }) => {
                return TaskOutcome::Failed { stop, detail };
            }
        }
    }
}
```

### 2.2 标准 `TaskCtx` 原语纪律
| 原语 | 职责与强制纪律 |
|---|---|
| `ctx.goto(goals, timeout_ms).await?` | 委托 `PipelineEngine` + `ScreenGraph` 多跳安全导航（复用同边 3 次卡死保护与未知屏降级链）。 |
| `ctx.wait_settled(expected_screen, timeout_ms).await?` | 等待 `world.motion.is_settled == true`，防止动画未稳就读字或误点。 |
| `ctx.ocr(req, timeout_ms).await?` | **强制先 `wait_settled`**，入口记录基线 `(screen_epoch, request_id)`，仅接收 `epoch == screen_epoch && (epoch, request_id) != baseline` 的新鲜回包（彻底杜绝同屏翻页读回上一页旧 OCR）；超时返回明确错误。 |
| `ctx.tap_until(pos, pred, max_tries, timeout_ms).await?` | 抗吞点击重试；每次点击后至少等待 `>= 450ms` 覆盖无障碍随机延迟（80–300ms）+ 60ms 按压；消费 `LastStepFeedback`，遇 `BlockedCooldown` 原地重等不扣 `max_tries`，遇 `BlockedForbidden` 立即致命收口；漂移至非预期屏立即 `Err(StepErr::Resync(Drift))`。 |
| `ctx.tap_inplace_verified(pos, probe, max_tries).await?` | 页内不改屏勾选（选公招词条/选干员/代理勾选）：**严禁依赖全屏 `!is_settled`**（64×36 差分对小控件失明且 250ms 帧周期短于手势随机延迟）；必须等待 `>= 500ms` 后以**局部 ROI 视觉/高亮探针或页内数字 OCR** 验证状态，绝不对 toggle 按钮盲重试。 |
| `ctx.scroll_find(ocr_req, swipe, max_swipes, matcher).await?` | 边落定边 OCR 边翻页查找目标框；**严禁以 `screen_epoch` 未变判滑到底**，改为比对相邻 2 页 OCR 文本集合指纹一致即收敛退出。 |
| `ctx.dismiss_rewards(return_screens, max_taps).await?` | 统一收口业务触发的 `reward_popup` 多页领奖回执（1.2s–1.5s 节流 + 明确上限，不交给 L1 盲点）。 |
| `ctx.with_world(...)` / `ctx.with_ledger(_mut)(...)` | 短临界区闭包访问 `Arc<WorldState>` 与借入的唯一真相源 `AccountLedger`（零拷贝且禁止持引用跨 `.await`）。 |
| `ctx.set_phase(s)` / `ctx.set_frame_rate(mode)` | 实时更新诊断阶段轨迹与采帧档位（战斗中切 `Idle`/低频省电），同步写入环形 `EventLog`。 |

### 2.3 开工前避坑清单（代码复核实锤的 P0/P1 红线）
- **[P0] 同屏翻页 `screen_epoch` 永不递增**：`TemporalSmoother` 仅在切屏时递增 `screen_epoch`，同屏滚动/刷新后 `WorldState.ocr[key]` 仍驻留旧页快照。`ctx.ocr()` 必须按 `(screen_epoch, request_id)` 去重过滤，`ctx.scroll_find()` 必须用相邻页文本指纹判底。
- **[P0] 禁止用全屏 `!is_settled` 确认页内点击**：无障碍手势延迟 140–360ms 而帧周期 250ms，且 64×36 帧差分需要 ≥19 个缩略图像素变动才打破静止——小按钮点击下一帧必然仍是 `is_settled == true`，会导致 toggle 按钮反复正反选！必须用 `>= 500ms` 等待 + 局部 ROI 探针或数字 OCR 校验。
- **[P0] `L1 GlobalInterrupts` 严格对齐 82 屏且加节流熔断**：
  - 白名单仅限系统/登录级弹窗：`announcement`、`daily_checkin_calendar`、`event_checkin`、`tutorial_popup`、`nav_menu`（发 `Action::Back`），`daily_checkin_reward`（发 `Tap(ct, 0, 120)`）；
  - `reward_popup`、`sanity_refill_potion`、`battle_proxy_mistake_dialog`、`mall_credit_buy_popup`、`dialog_confirm` 一律不归 L1 拦截；
  - L1 动作必过 `L3 ActionGuard`，间隔 `>= 1200ms`，连续 6 次或超 20s 触发 `DismissTimeout`；
  - 单帧未知模态框（`flags.modal_overlay >= 0.5` 且 `raw_screen` 非白名单/非任务允许）必须 `Hold`，严禁在 2-of-3 平滑滞后窗内把业务点击误落弹窗上。
- **[P0] 区分 `ActionGuard` 冷却与硬禁区**：`GuardedAction` 拆分 `BlockKind::Cooldown { remain_ms }` 与 `BlockKind::HardForbidden` 并经 `LastStepFeedback` 回传协程；冷却不耗 `max_tries`，硬禁区直接报故障绝不静默重试。
- **[P0] 单一 `AccountLedger` 真相源 + 绝不跨 `.await` 持锁**：删除僵尸字段 `WorldState.ledger`；`CoroTask::tick` 用 RAII `LedgerLoanGuard` 借还 `&mut AccountLedger`；`Future::poll` 前释放 `Mutex<CoroBridge>` 防止同线程重入死锁。
- **[P1] 可重入工厂与无套娃组合**：`CoroTask` 持有 `Fn` 工厂闭包支持 `reset()`；可组合子流程（如 `select_stage`）直接写 `async fn(&TaskCtx, ...)`，严禁 `CoroTask` 套娃。
- **[P1] `EventLog` 完整复现要素**：记录 `SessionHeader (DailyPlan + initial_ledger)` + 环形 `LogEntry`（含完整 `drained_ocr: Vec<OcrSnapshot>`、`frame_w/h`、`SetForeground`、`Resync`、`TaskCheckpoint`），严禁只记字符串摘要；同时为相关纯值类型补全 `Serialize, Deserialize` 并接入 `CaptureService` 故障落盘。
- **[P2] 控制 `Future` 栈帧与外置 JSON 校验**：单测守卫每个协程 Future `size_of_val < 4 KiB`；所有外置策略 JSON 强制 `schema_version` + `validate()` 安全校验（禁 `danger_*`、检坐标与 ROI、夹紧预算）。

---

## 3. 安全红线检查清单（合入前必查）

- [ ] **1 帧高危零延迟熔断**：`danger_*` 或 `is_danger_or_pay >= 0.50` 绕过平滑，当帧立即产出 `Action::PauseCapture` + `StopReason::DangerScreen` + `cancel_pending = true`。
- [ ] **在途手势即时取消**：`tick.cancel_pending || tick.stop != null || tick.action == PauseCapture` 以及切后台/锁屏/展开面板时，立即调用 `cancelPendingGestures()`。
- [ ] **主页禁区与返回冷却**：`ActionGuard` 永久拦截主页左上设置齿轮与顶部货币/源石 `+` 条，`Back` 保持 1.8 s 全局冷却。
- [ ] **绝不盲点**：结算页、未知弹窗或 `UNKNOWN` 屏禁止瞎点屏幕中心。
- [ ] **高价值非阻塞保留**：稀缺资源（公招高资/资深/5★+ 保底等）零消耗保留并写入 `AttentionItem`，收工后统一通知提醒。
- [ ] **Release 清单安全**：外部调试广播接收器仅声明在 `android/app/src/debug/AndroidManifest.xml`。
- [ ] **小号隔离联调**：Waydroid 主动点击测试严禁登录个人大号。

---

## 4. 零重训扩展新活动/新主题（`overlay_prototypes.json`）

`UiEncoder` 加载内置 `prototypes.bin` 后会自动合并同目录的 `overlay_prototypes.json`。外部覆盖目录位于 `/sdcard/Android/data/dev.j4ger.mower/files/models/ui_encoder/`，可通过 `scripts/mowerctl.sh sync <overlay_prototypes.json>` 推送。

```json
{
  "states": {
    "home": [
      [0.012, -0.045, "... 共 256 维 L2 归一化特征 ..."]
    ]
  }
}
```
> 向量须为 **256 维** L2 归一化特征（对应 `MobileNetV4-Conv-Small` 输出，见 `core/src/perception/ui_encoder.rs`）；严禁将高危页误标为安全状态，上线前先用 `shadow_on` 观察置信度与次优间隔。

---

## 5. 发布构建与 16 KB 页对齐检查

Android 15+ 强制原生库满足 16 KB ELF 页对齐；Release 包只保留纯真机 `arm64-v8a`（不设 `MOWER_BUILD_X86_64`）：

```bash
nix develop -c scripts/build-core.sh
nix develop .#android -c sh -c 'cd android && ./gradlew assembleDebug'

WORK_DIR=$(mktemp -d)
unzip -q -j android/app/build/outputs/apk/debug/app-debug.apk 'lib/arm64-v8a/*.so' -d "$WORK_DIR"
for f in "$WORK_DIR"/*.so; do
  echo "$(basename "$f"): $(readelf -lW "$f" | awk '$1=="LOAD"{print $NF}' | sort -u | tr '\n' ' ')"
done
rm -rf "$WORK_DIR"
```
全部输出对齐值必须 `>= 0x4000`。
