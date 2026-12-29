# 除草机（Mower）v2 架构与关键技术取舍

> **活文档（Living Doc）**：本文始终反映当前主线生效的架构与核心取舍，随架构演进直接原地更新；历史演变见 Git 日志。

---

## 1. 端到端数据流与六层架构

```text
MediaProjection (半分辨率 RGBA, maxImages <= 3)
   │
   ▼
android/ (Kotlin Compose 壳: CaptureService → PipelineDriver)
   │  UniFFI 单一门面: MowerEngine::on_frame(rgba, w, h, now_ms)
   ▼
core/ (Rust 独立包 mower-core)
  ├── 1. perception/   FrameDiff(64×36) → UiEncoder v1.1(82屏+4维安全头, ~14ms)
  │                    → TemporalSmoother(普通 2-of-3 / 高危 1 帧零延迟)
  │                    + 后台独立线程 OcrWorker(PP-OCRv4_mobile, screen_epoch 防过期)
  ├── 2. engine/world  纯值 WorldState + AccountLedger + 非阻塞 AttentionItem
  ├── 3. engine/safety SafetyPreGate(前台/高危/45s加载超时) + ActionGuard(禁区/夹紧/1.8s Back 冷却)
  ├── 4. engine/nav    82 屏安全拓扑 ScreenGraph（BFS 多跳，零 danger_* 边）
  ├── 5. tasks/        强类型 DailyTask[]（签到邮件任务 / 公招 / 刷理智 / 寻字选关 / 信用商店）
  └── 6. engine/facade MowerEngine 组装单一真相源 EngineTick 回传 Kotlin
   │
   ▼
android/ (RuntimeBus UI 投影 + Accessibility 手势注入/即时取消 + 待关注汇总通知)
```

---

## 2. 感知架构

### 视觉状态编码器（`MowerUIEncoder v1.1`）
- **结构**：`MobileNetV4-Conv-Small` 主干 + 256 维 L2 归一化原型匹配头（Head A，82 屏 / 233 原型）+ 4 维正交结构/安全头（Head B：`is_modal_overlay`、`is_loading_trans`、`is_danger_or_pay`、`has_back_bar`）。
- **推理口径**：输入 `384×224` Letterbox（保持比例黑边填充），全离线 ONNX Runtime（动态加载 `libonnxruntime.so`，16 KB 页对齐），实机 ~12–16 ms/帧。
- **域偏移高间隔放行门控**：除常规相似度门槛（`sim >= 0.74`）外，当画面存在轻度主题/长宽比域偏移但次优间隔极清晰（`sim >= 0.63 && margin >= 0.18 && danger < 0.25`）时安全放行；模糊屏一律弃权为 `UNKNOWN`。
- **零重训扩展**：加载内置 `prototypes.bin` 后自动叠加同目录可选 `overlay_prototypes.json`，新活动/新主页主题无需立即重训模型。

### 离线文字识别（`PP-OCRv4_mobile`）
- 纯 Rust 实现连通域 DBNet 检测后处理 + 32 px 桶对齐 CRNN/CTC 识别，资产位于 `android/app/src/main/assets/models/ocr/`。
- 运行在独立后台线程 `OcrWorker`（容量 2、同 `epoch+key` 去重），每项请求携带 `screen_epoch`：只要屏幕切换或发生 `resync()`，在队与在途旧 OCR 结果自动跳过或丢弃，绝不阻塞 4 fps 捕获主循环。

---

## 3. 决策执行引擎架构（Phase 3 已拍板演进方案）

> 当前主线任务（签到/邮件/任务、信用商店、公开招募、刷理智/选关）已通过强类型 `DailyTask` 手写状态机跑通；面向即将落地的基建换班、长链路活动刷图与复杂多步骤交互，经 8 种决策范式在混沌模拟器上的同场擂台对比后，已拍板 **「零运行时无栈协程 + 纯数据外置配置 + 轻量化环形事件回放」** 三合一架构。

### 3.1 四层外置防御 + 协程内核（零 `tokio` / 零 `unsafe`）

```text
WorldState(now_ms, frame_w/h, stable_screen, screen_epoch, flags, motion, ocr)
   │
   ▼  L0: SafetyPreGate（不可绕过，绝不 poll 协程）
      ├── 1 帧高危红线 (danger_now / danger_* / is_danger_or_pay >= 0.5) → FailSafe + cancel_pending
      ├── 目标游戏切后台 (!target_in_foreground) → Hold + cancel_pending
      └── 过渡加载超时 (> 45s) → LoadingTimeout + cancel_pending
   │
   ▼  L1: GlobalInterrupts（仅拦截系统/登录级白名单弹窗，必须经 L3 ActionGuard 消毒与节流熔断）
      ├── 系统级白名单弹窗（对齐 model_meta.json 82 屏，分屏关闭）：
      │     · Action::Back → announcement / daily_checkin_calendar / event_checkin / tutorial_popup / nav_menu
      │     · Tap(ct, 0, 120) → daily_checkin_reward
      │     · 两次动作间隔 >= 1200ms；连续 >= 6 次或超 20s 触发 DismissTimeout 熔断
      ├── 单帧未知模态框守卫：flags.modal_overlay >= 0.5 且 raw_screen 不在 L1 白名单也不在任务允许集合 → 本帧 Hold 拒透传点击
      ├── 业务自有模态/回执（reward_popup / sanity_refill_potion / battle_proxy_mistake_dialog / mall_credit_buy_popup / dialog_confirm）→ 透传给 L2
      └── 弹窗关闭后若页面漂移至非预期屏（如被踢回 home）→ 注入 ResyncCause::Drift 信号
   │
   ▼  L2: CoroTask / FrameExecutor（纯 std::future + 零 unsafe Waker + Send）
      ├── 每帧最多 poll 一次，每个 .await 精确让出一个 TaskStep（Act/NavigateTo/NeedOcr/Wait）
      ├── 通过 RAII LedgerLoanGuard 借还唯一真相源 AccountLedger（删除冗余 WorldState.ledger）
      ├── 通过 LastStepFeedback 接收 ActionGuard 拦截分类（Cooldown vs HardForbidden）与 PendingAct 唤醒原因
      ├── 外部 resync() 注入 ResyncCause::External（不扣漂移预算，等平滑出首个稳定屏再对账）；
      │   意外跳屏注入 ResyncCause::Drift，沿 `?` 自动退栈至最近 checkpoint（带局部有界预算）
      └── 不可恢复错误或超预算 → 返回 Err(StepErr::Fatal(StopReason, detail)) 显式收口
   │
   ▼  L3: ActionGuard（出口统一消毒 + 结构化拦截分类）
      ├── 拒 NaN/越界、边缘夹紧 [0.01, 0.99]、主页禁区硬拦截（BlockKind::HardForbidden）
      └── Back 1.8s 全局冷却与受限屏禁发（BlockKind::Cooldown { remain_ms }）
```

### 3.2 渐进式兼容与零 ABI 破坏

- **`CoroTask` 适配器实现现有 `DailyTask: Send` trait**：每个任务仍作为 `PipelineEngine` 中的独立条目调度，`MowerEngine` 与 Kotlin `PipelineDriver` 之间的 UniFFI `EngineTick` 契约保持不变（`task_index`/`task_total`/`reports`/`status_glyph`/`notify_changed` 全量复用）。
- **可重入工厂闭包与无套娃组合**：`CoroTask` 保存 `Fn(TaskCtx, u64) -> Pin<Box<dyn Future<Output = TaskOutcome> + Send>> + Send` 工厂闭包以完整支持 `DailyTask::reset()`；可复用子流程（如选关 `select_stage`）直接写成普通 `async fn(&TaskCtx, ...)` 通过 `.await?` 组合，**禁止 `CoroTask` 套娃**。
- **跨 FFI `Send` 与防死锁约束**：`TaskCtx` 内部使用 `Arc<Mutex<CoroBridge>>` 与 `Pin<Box<dyn Future<Output = TaskOutcome> + Send>>`，满足 `DailyTask: Send` 与 `MowerEngine` 内部 `Mutex<EngineInner>` 要求；锁仅在读取/写入瞬时短临界区持有，**严禁跨 `.await` 或在 `Future::poll` 期间持有锁**；使用 6 行纯安全 `Wake` + `OnceLock<Waker>`（或在 `core/Cargo.toml` 显式锁定 `rust-version = "1.85"` 使用 `Waker::noop()`）。

### 3.3 三合一扩展能力

1. **执行层（Rust 零运行时无栈协程）**：复杂业务循环、多槽位巡检、滚动列表换班均用自然顺序的 `async fn` + `for`/`if` 编写，局部循环变量由 Rust 编译器自动编译为无堆分配状态机枚举，避免手写数十个 `Phase` 变体与样板匹配。
2. **策略与数据外置层（纯数据 JSON + 加载期安全门禁）**：将高频变动但逻辑稳定的配置外置为纯数据 JSON（如基建排班策略、活动关卡入口与材料刷取优先级、`overlay_prototypes.json` 增量原型），所有外置 JSON 强制带 `schema_version` 与 `validate()` 静态门禁（禁 `danger_*`、校验 `[0,1]` 坐标与 ROI、夹紧循环预算），非法直接拒载回退默认。
3. **可观测与确定性回放层（结构化环形 `EventLog`）**：引擎常驻 **`SessionHeader`（`DailyPlan` + `initial_ledger` + `started_at_ms`）+ 固定容量环形 `VecDeque<LogEntry>` + 任务切换 `TaskCheckpoint`**（记录完整 `drained_ocr: Vec<OcrSnapshot>`、`frame_w/h`、`flags`、`motion`、`SetForeground`、`Resync`、`phase_trace`、`action`，**不存像素**，常驻内存数十 KB）。经 `MowerEngine::export_event_log_jsonl()` 在 `FAIL_SAFE` 时由 Kotlin 一并落盘为 `fail_<stamp>_events.jsonl`，可在开发机纯 Rust 测试中 100% 离线复现真机故障帧序列。

---

## 4. 安全体系与关键技术取舍

| 议题 | 当前选型 | 为什么不选其他方案（避坑结论） |
|---|---|---|
| **决策执行范式** | **零运行时无栈协程（`std::future` + `Waker::noop()`）** + 纯数据 JSON + 环形 `EventLog` | 经 8 范式（HFSM / 反应式 BT / 无栈协程 / GOAP / Statecharts / 数据驱动图 / Elm TEA / 包容架构）在混沌模拟器同场压测：协程以最低业务代码量（约传统状态机 40%–50%）和最自然的多层循环/异步 OCR 表达胜出，且 `?` 退栈天然统一 `Resync` 恢复；同时吸收 TEA 的轻量化事件回放与数据驱动的纯数据外置，规避了 GOAP/Statecharts 样板膨胀与 DSL 不可调试缺陷。 |
| **策略与脚本边界** | 强类型 Rust 协程 + 纯数据 `DailyPlan`/策略 JSON | 弃用 Lua 脚本与自研图灵完备 DSL：游戏状态机强依赖 OCR 解析、多槽位账本与复杂安全守卫，强类型 Rust 可 100% 离线仿真单测且零跨语言运行时开销。 |
| **界面感知** | `MowerUIEncoder v1.1` + 异步 `PP-OCRv4` | 弃用手工 `.tgt` 模板裁剪与 pHash 指纹：模板跨主题/跨宽高比维护成本极高且无法表达正交高危红线。 |
| **导航方式** | 82 屏静态安全 `ScreenGraph` BFS | 弃用固定坐标重放：弹窗、轮播记忆与意外切屏必然导致固定序列脱轨；按当前识别屏实时求最短安全路径天然可恢复，且单测强保证零 `danger_*` 导航边。 |
| **高危熔断** | 1 帧零延迟直通 + `cancel_pending` 取消在途手势 | 绝不能走普通屏的 2-of-3 滞回平滑，否则延迟 2 帧可能已把上一帧排队的无障碍点击落到付费/注销页。 |
| **高价值公招** | 非阻塞 `AttentionItem`（保留槽位 + 收工汇总通知） | 不在遇到「高级资深干员」/「资深干员」时直接停机，避免半夜跑日常卡死在公招导致后续理智与任务全部漏做；零刷新/零招募保留该槽位，跑完后统一推送提醒。 |
| **任务级预算隔离** | `FarmSanityTask` 理智耗尽返回 `TaskOutcome::Done` | 理智打空属于刷图任务的正常终点，不应中断后续不耗理智的每日/周常任务领取。 |
| **跨宽高比坐标** | `Pos::Rel`（Unity `CanvasScaler(Expand, 16:9)` 锚定公式） | 简单按宽高各自归一化在 4:3 与 16:9 间偏差超 100 px；按短边 `min(h, w * 9/16)` 锚定后，经 4:3 / 16:9 / 20:9 挖孔 / 21:9 四档实机验证全命中。 |
| **热更新机制** | 运行期 `MowerEngine::update_plan`（~3 ms） | 单一门面持有常驻 ONNX Session，切换影子模式或改日常计划只重建纯 Rust `PipelineEngine`，免重加载模型与内存翻倍。 |
| **调试广播安全** | `ControlReceiver` 仅注册在 `src/debug/AndroidManifest.xml` | 防止 Release 安装包对外暴露 `exported="true"` 的无鉴权控制入口。 |

---

## 5. 未来作战 AI 交互架构（`core/src/combat/` + 战术幽灵层）

面向端侧全离线 V7 作战模型（`combat.onnx`，`ort + XNNPACK QDQ INT8`，4 FPS / 250ms），在严格保持日常托管零侵入、零 GPL 污染的前提下，新增独立 MIT 作战子系统：

```text
MediaProjection (4 FPS 漂移补偿, FrameBufferPool 零 GC, maxImages <= 3)
   │  同帧经 MowerUIEncoder 1 帧安全哨兵 (external_danger)
   ▼
core/src/combat/ (独立 UniFFI 门面 CombatSession，读写锁与推理锁分离)
  ├── geometry.rs   Unity CanvasScaler(Expand, 16:9) 梯形战场映射 (10×14 / 10×16 / 12×16) + 8 槽卡栏 + 轮盘坐标
  ├── backend.rs    可插拔 CombatBackend：DemoHeuristicBackend（零模型真机预演）+ OrtV7Backend（12 输入 / 4 输出 + FP32 h_in/h_out）
  └── session.rs    IntentToGesturePlanner（Deploy 两段拖放划向 / Skill / Retreat、500ms 冷却下限、DryRun 结构性清零 steps、1 帧 FailSafe 锁死）
   │  CombatDecision { intent, steps, ghost, cancel_pending, telemetry }
   ▼
android/ (RuntimeBus.combatHud 独立高频流)
  ├── overlay/TacticalGhostView.kt      非触摸 TYPE_ACCESSIBILITY_OVERLAY 战术画布（部署格/卡槽/拖放弧线/朝向箭/置信度角标）
  ├── accessibility/GestureExecutor.kt  带 token 取消与 API 26+ continueStroke 防粘连抬指兜底的多步手势执行器（支持触屏即时介入）
  └── ui/RunScreen.kt + CombatCalibrationSheet.kt  Material You 渐进披露（日常页仅 1 条极简入口；支持 SAF 导入 ONNX 与离线 16:9 校准预演）
```

### 安全四重硬锁
1. **默认观察预演（`DRY_RUN`）**：Rust `CombatSession`、`CombatDriver`、`CaptureService`、`GestureExecutor` 四层结构性拦截，预演态永不调用无障碍注入；未导入模型或安全哨兵未就绪时自动拒绝进入接管态。
2. **1 帧高危锁死**：作战态复用 `MowerUIEncoder` 轻量危险哨兵，命中付费/高危屏或推理异常即 1 帧锁死 `FAIL_SAFE`、强制降级 `DRY_RUN`、`setSurface(null)` 停帧并取消全部在途手势（禁用自动恢复，须人工显式确认）。
3. **跨线程零粘连取消**：`GestureExecutor` 将 `openStroke` 严格限定在 `injectHandler`，取消手势仅移除带 `ACTION_MSG_TOKEN` 的动作队列，绝不误删 1ms 抬指收尾回调。
4. **锁屏与切后台零延迟**：监听 `ACTION_SCREEN_OFF/ON`、`ACTION_USER_PRESENT`（`KeyguardManager` 门控）与事件驱动前台包变更，切出游戏/拉下通知栏即刻 `setSurface(null)` 并触发 `resync()`。
