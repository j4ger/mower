# ADR-0006: v2 全日常流水线、六层内核与安全门禁架构（2026-12-26）

## 状态

已采纳（按三阶段路线分步落地，全程保持 `main` 可运行且不回退 `farm_last_stage`）。

- 前置：[ADR-0001](./0001-ocr-engine-pp-ocrv6.md)（2026-12-26 修订：`PP-OCRv4_mobile` 生产锁定）、[ADR-0005](./0005-ui-encoder-v1.md)（`MowerUIEncoder v1.1` 视觉路由封版）。
- 部分替代：[ADR-0003](./0003-locator-pipeline-no-dsl.md)（静态扁平边表与实验 `LuaRouter`）、[ADR-0004](./0004-perception-targets-as-data.md)（`ScreenRules` 整屏识别规则引擎与 `PerceptionBackend::Targets`）。

## 背景

随着 `MowerUIEncoder v1.1`（82 类规范屏名 + Head B 四维正交标志，12–16ms）与 `PP-OCRv4_mobile`（`rec-only` 12–15ms + `det+rec` 寻字）稳定落地，围绕早期「无深度视觉路由、无 OCR」前提设计的扁平 `FarmFSM`、静态 `Transition` 边表、`percept.rs` `ScreenRules` 规则引擎与 `LuaRouter` 已成为全日常扩展的主要阻力。

与此同时，架构审查暴露出一组威胁「宁停不乱点」硬约束的 P0/P1 结构性风险：

1. **在途手势 TOCTOU 竞态**：无障碍手势通过延迟队列异步下发，而 `PauseCapture` / `FAIL_SAFE` 未联动 `cancelPendingGestures()`，高危弹窗出现时上一帧在途点击仍可能落到购买或确认按钮；
2. **`on_dismiss` 与 `on_wait` 盲目动作**：非 `danger_*` 异常弹窗被无差别持续连点，`on_wait` 遇异常屏无节流狂发 `Back`；
3. **单帧感知直驱 FSM（无时间滞回）**：单帧识别抖动即可清空重试状态、误扣理智或误累加轮次；
4. **`stage_detail` 成本写死与缺代理校验**：理智消耗写死为 `6`，未校验「代理指挥」勾选态，且每帧重复触发 OCR；
5. **采集线程同步阻塞 OCR**：采帧、拷贝、Encoder、OCR、落盘挤在同一单线程，接入 `det+rec` 将卡死高危监测，违背 [ADR-0005](./0005-ui-encoder-v1.md) 线程隔离要求；
6. **`is_loading_trans` 无限等待死锁与看门狗漏洞**：转圈无超时上限、未监控前后台包名（切出游戏后误向其他 App 发 `Back`）、`a11yWatchdog` 恢复未 `resync()` 且可能错误唤醒已 `FAIL_SAFE` 引擎、`onDestroy` 泄漏 ORT Session、压缩 assets 的 `openFd().length == -1` 导致模型更新不生效；
7. **扁平单任务模具天花板**：无法自然表达公招 4 槽位、寻字选关、信用商店与基建换班，且多任务间缺乏编排、账本与隔离语义。

因此需要确立 v2 全日常内核架构，并同步清理历史技术债。

---

## 决策一：统一感知主线与旧债清理

1. **视觉路由 + 按需/异步 OCR 成为唯一感知主线**：
   - **每帧路由**：`MowerUIEncoder v1.1`（82 类规范屏名 + Head B 四维正交标志 `is_modal_overlay` / `is_loading_trans` / `is_danger_or_pay` / `has_back_bar` + `base + overlay` 原型热更，域偏移阈值外置到 `model_meta.json`）；
   - **按需/异步读字**：`PP-OCRv4_mobile`（固定字段紧致 ROI `rec-only`，动态寻字带 ROI 裁剪的 `det+rec`）。
2. **明确废弃与精简清单**：
   - **废弃 `LuaRouter` / `mlua`**（Phase 1 删除 `lua_router.rs`、`task_1_7.lua` 与 `mlua` 依赖）：收窄安全面、减少 `.so` 体积，终结与 Rust 路由层的分叉；
   - **废弃 `ScreenRules` DSL 与 `PerceptionBackend::Targets`**（Phase 1 断开主路径，Phase 2 彻底移除）：将 `percept.rs` 精简为纯局部小控件探针（`template_match.rs` + HSV 颜色探针），仅服务无文字小控件——**代理指挥勾选框、红点、基建心情色条、售罄角标**；
   - **剥离 M1 空核 FFI**：将原 `Mower` 差分逻辑下沉为内部 `core::motion::FrameDiff`（`64×36` 缩略图差分，`<0.05ms`）；
   - **淘汰旧扁平引擎**：Phase 1 对 `farm.rs` 仅做安全止血冻结，Phase 2 在新内核对拍验收后整体淘汰 `farm.rs`、`NAV_1_7`、`FARM_1_7` 与 `map_encoder_state_to_nav`。

---

## 决策二：v2 六层 Rust 内核与单一 UniFFI 门面

```text
Kotlin Shell（ImageReader + 前台包名看门狗 + A11y 注入与 cancelPendingGestures + 通知/面板）
        │  UniFFI 单一门面：MowerEngine.on_frame / on_event  →  EngineTick
        ▼
┌───────────────────────────────── mower-core (Rust) ─────────────────────────────────┐
│ 1. Perception Pipeline                                                              │
│    FrameDiff(64×36) + UiEncoder(base+overlay) + TemporalSmoother(2-of-3 / 1帧高危)  │
│    + 异步 OcrScheduler(独立 ocr-worker 线程，携带 screen_epoch 防过期)              │
│    ──► 输出纯值只读快照 WorldState                                                  │
│ 2. SafetyPreGate                                                                    │
│    1帧高危熔断(cancel_pending) / 45s LoadingTimeout / UnhandledModal / 前后台守卫   │
│ 3. PipelineEngine                                                                   │
│    DailyPlan 编排 + AccountLedger 账本（含 AttentionItem 列表与任务隔离状态）        │
│ 4. ScreenGraph                                                                      │
│    共享 82 屏全局拓扑 BFS + has_back_bar 安全退回 + 到达即推进                      │
│ 5. Typed DailyTask Sub-FSMs                                                         │
│    FarmSanity / StageSelect / Recruit / CreditMall / CheckinMailMissions / Base     │
│ 6. ActionGuard                                                                      │
│    高危热区黑名单 / 坐标夹紧 / Back 冷却 / action_id + screen_epoch 绑定            │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

### 各层核心契约

1. **Perception Pipeline**：
   - `FrameDiff (64×36)` 负责判定画面静止（`is_settled`），作为按需 OCR 与动作确认门控；
   - `TemporalSmoother` 对普通界面执行 **2-of-3 滞回防抖**（防止单帧误识驱动状态转移与账本误扣），对 **高危信号（`danger_*` / `is_danger_or_pay`）坚持 1 帧零延迟直通**；
   - `OcrScheduler` 分为两级：固定字段 `rec-only` 仅在 `is_settled` 且当前 `screen_epoch` 未缓存时触发一次；重量 `det+rec`（支持 ROI 裁剪）投递至独立 `ocr-worker` 线程异步执行，回传时校验 `screen_epoch`，画面已切换则静默丢弃，**绝不阻塞采帧与高危监测**。
2. **SafetyPreGate（决策前最高优先级安全闸）**：
   - 任何 1 帧高危命中立即置 `cancel_pending = true` 并下发停机，Kotlin 侧无条件执行 `cancelPendingGestures()`，彻底消除 TOCTOU；
   - `is_loading_trans` 连续超过 **45s** 触发独立 `LoadingTimeout` 停机，禁止无限等待；
   - 消费 `is_modal_overlay` 拦截未声明弹窗（`UnhandledModal`），禁止 `on_dismiss` 式无差别盲点；
   - Kotlin 侧增加**前后台包名看门狗**：目标游戏不在前台时立刻转 `TARGET_HIDDEN` 暂停帧流并禁发任何动作/返回键；恢复一律强制 `resync()`，且 `a11yWatchdog` 严禁自动恢复已进入 `FAIL_SAFE` 终态的引擎。
3. **PipelineEngine（`DailyPlan` + `AccountLedger`）**：
   - 按 `DailyPlan` 顺序编排日常任务（默认：`Checkin → Mail → CreditMall → Recruit → Base → FarmSanity → Missions`，用户可按需勾选配置）；
   - 维护 `AccountLedger`：记录当前理智、关卡实读消耗、各任务结果（`Done / Skipped / Failed`）以及非阻塞 `AttentionItem` 列表。
4. **ScreenGraph（共享 82 屏拓扑）**：
   - 收口 82 个规范界面的合法跳转边与 `has_back_bar` 安全退回规则，提供 BFS 导航规划；
   - 子任务仅需返回 `TaskStep::NavigateTo { goals }`，到达目标屏即推进，消除每个任务重复抄写 `home → terminal` 与固定 3500–4000ms 盲等。
5. **Typed DailyTask Sub-FSMs**：
   - 每个日常任务是独立的强类型 Rust `enum` 状态机（`tick(&mut self, world: &WorldState, ledger: &mut AccountLedger) -> TaskStep`），天然承载多槽位、房间队列、翻页计数等局部状态；
   - 与 Android/ONNX 完全解耦，支持纯 Rust `WorldState` 剧本仿真做穷举回归测试。
6. **ActionGuard**：
   - 统一出口校验：高危热区黑名单拦截、归一化坐标安全夹紧、`Back` 冷却防狂点、动作绑定 `action_id + screen_epoch`。
7. **单一 UniFFI 门面**：
   - 合并历史多个顶层 UniFFI Object 为单一 `MowerEngine`，模型进程内只加载一次（并修复 `onDestroy` 释放与压缩 assets 覆盖校验）；
   - `DailyPlan` 通过 `plan_json` 传入，避免新增任务或配置项频繁修改 FFI ABI；
   - 每帧返回单一 `EngineTick`（包含动作、`cancel_pending`、边框态、`status_glyph`、`notify_changed` 节流标志、任务进度及收工汇总）。

---

## 决策三：非阻塞「待关注事项（AttentionItem）」UX

面对公招刷出「高级资深干员（Top Operator）」等高价值稀缺标签（以及后续同类需用户手收、但不威胁账号安全的事件），明确采用**非阻塞保留 + 收工统一汇总**策略：

1. **不中断整条流水线**：命中高价值标签时，**严禁**将整个日常流水线打进 `FAIL_SAFE` 或中止后续任务；
2. **原地保全槽位**：对该招募槽位原样保留——**不刷新、不选择、不消耗招募许可与加急许可**；
3. **写入账本**：在 `AccountLedger` 追加一条结构化 `AttentionItem`（记录来源任务、槽位索引、命中标签/摘要、发生时间）；
4. **继续跑完全部剩余日常**：流水线继续处理其余公招槽位以及 `DailyPlan` 中的后续全部日常任务；
5. **收工统一提示**：整条流水线全部完成后，由 Kotlin 壳统一发出 Android 通知，并在 App 面板顶部/汇总区集中展示全部 `AttentionItem`，方便用户事后一次性上线手收。

> **安全边界**：`AttentionItem` 仅用于「高价值、无误操作风险」的保留项；任何 `danger_*`（氪金/源石/寻访/账号设置）或不可恢复异常仍严格执行 1 帧即时 `FAIL_SAFE` 熔断。

---

## 决策四：任务级理智不足隔离

在 `DailyPlan` 执行 `FarmSanity` 时，理智耗尽是正常业务终点而非故障：

1. 当检测到 `sanity_refill_potion`（且用户配置 `allow_refill = false`）、或 `stage_detail` 稳定帧 OCR 实读出的当前理智低于该关卡实际消耗、或已达用户设定理智/轮次预算时，**仅干净结束 `FarmSanity` 任务**（标记为已完成/理智不足收口，不触发 `FAIL_SAFE`）；
2. `PipelineEngine` **自动继续完成计划中后续不消耗理智的任务**（例如领取每日任务奖励、基建、信用商店、邮件等）；
3. `stage_detail` 必须通过稳定帧 OCR 实读真实理智消耗（不再硬编码 `6`）并通过局部探针验证「代理指挥」已勾选，避免高消耗本算错批次或误入手动战斗。

---

## 决策五：三阶段落地路线

全程保持 `main` 可编译、可运行、不回退 `farm_last_stage` 真机闭环：

| 阶段 | 核心交付 | 验收门禁 |
|---|---|---|
| **Phase 1：安全止血 + 异步/滞回基座 + 删 Lua 旧债** | 删除 `lua_router.rs` / `task_1_7.lua` / `mlua` 与旧模板 fallback；落地 `cancelPendingGestures()` 联动、前后台包名看门狗、45s `LoadingTimeout`、`on_dismiss` 禁盲点、`a11yWatchdog` 禁恢复终态、`onDestroy` 释放 ORT Session、修复 `openFd().length` 模型覆盖、`notify_changed` 节流与 `dumpFrame` 限额；落地 `core/{world, motion, smoother, ocr_worker, safety}`；`stage_detail` 稳定帧 OCR 实读理智消耗 + 代理勾选框校验；域偏移阈值外置 `model_meta.json`。 | `cargo test` 全绿；真机（`arm64-v8a`）与多比例离线/设备测试 `farm_last_stage` 连续 10 轮零回归；切桌面零误发 `Back`；高危弹窗零在途误点；正确识别 `6 / 18 / 21` 等不同理智消耗。 |
| **Phase 2：`MowerEngine` + `ScreenGraph` + 全日常主体闭环** | 落地 `core/{nav, task, pipeline, engine}` 与单一 FFI `MowerEngine` / `EngineTick`；`ocr.rs` 支持 ROI 裁剪、`ui_encoder.rs` 支持 `base + overlay_prototypes.bin`；修复 `recruit_data.rs`（过滤真实公招池）与 `recruit.rs`（标签口径 + `9:00`/`3:50` + `1★ 支援机械` 优先 + 非阻塞 `AttentionItem` 高资保留）；实现 `FarmSanity`、`StageSelect`（`det+rec` 寻字选关）、`Recruit`、`CreditMall`、`CheckinMailMissions`；升级 `RuntimeBus` + `RunScreen`（流水线配置、进度、收工 `AttentionItem` 汇总）；淘汰旧 `farm.rs` / `NAV_1_7` / `percept.rs` 规则引擎。 | 纯 Rust `WorldState` 剧本仿真覆盖全日常、高资保留续跑、理智不足继续领奖、中途打断恢复；真机验收指定关卡寻字选关、公招 4 槽位闭环与高资 `AttentionItem` 通知、信用商店零误触 `danger_mall_*`、签到/邮件/任务全清。 |
| **Phase 3：基建换班 + 原型增量热更 + 长稳收尾** | 实现 `tasks/base.rs`（抽屉一键收取 → 换班 → 线索收发/访问好友 → 无人机加速）与 `core/probes.rs`（基于精简 `template_match.rs` / HSV 的心情色条、红点、勾选框、售罄角标）；补齐「失败落帧 → 一键生成 `overlay_prototypes.bin`」离线脚本；按实测 GC 评估 `DirectByteBuffer` 零拷贝传帧。 | 连续 7 天一键全日常无人值守零高危误触；主循环 P95 `< 35ms`；连跑 1 小时内存 PSS 增长 `< 10MB`。 |

---

## 后果

### 收益

- **安全基线闭环**：TOCTOU 在途手势、Loading 死锁、弹窗盲点、切后台误发 `Back` 全部在 `SafetyPreGate` + Kotlin 壳边界结构性根治；
- **感知与推理吞吐解耦**：`UiEncoder` 稳定维持低延迟高危监控，重量 `det+rec` 异步离主线并受 `screen_epoch` 保护；
- **全日常可扩展且可测**：`ScreenGraph` 消除重复导航代码，强类型 `DailyTask` 摆脱单任务模具，纯 Rust 剧本仿真把绝大部分逻辑回归前移到秒级单测；
- **用户体感的日常完成率提升**：高资公招不中断流水线、理智不足不耽误领每日奖励与清基建，真正贴合「放下它，把今日草坪清理干净」的产品定位；
- **代码瘦身**：清除 `mlua` 与两千行旧规则引擎，维护面大幅收窄。

### 代价与风险

- **阶段过渡期双轨维护**：Phase 1 到 Phase 2 期间 `farm.rs`（止血冻结）与新 `core/` 基座短暂并存，需严格守住「不在 `farm.rs` 叠新功能、Phase 2 对拍验收后即删旧文件」的纪律；
- **82 屏拓扑维护**：游戏改版调整导航路径时需同步更新 `ScreenGraph` 与 `overlay_prototypes.bin`，需借助离线剧本测试与失败落帧热更流程控制维护成本；
- **基建与探针多分辨率适配**：Phase 3 精简局部探针（勾选框、心情色条、售罄角标）仍需沿用 [ADR-0004](./0004-perception-targets-as-data.md) 的「锚点 + 短边单位」几何与多比例离线评估门禁。
