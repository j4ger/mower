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
- **结构**：MobileNetV3-Small 主干 + 128 维 L2 归一化原型匹配头（Head A，82 屏 / 233 原型）+ 4 维正交结构/安全头（Head B：`is_modal_overlay`、`is_loading_trans`、`is_danger_or_pay`、`has_back_bar`）。
- **推理口径**：输入 `384×224` Letterbox（保持比例黑边填充），全离线 ONNX Runtime（动态加载 `libonnxruntime.so`，16 KB 页对齐），实机 ~12–16 ms/帧。
- **域偏移高间隔放行门控**：除常规相似度门槛（`sim >= 0.74`）外，当画面存在轻度主题/长宽比域偏移但次优间隔极清晰（`sim >= 0.63 && margin >= 0.18 && danger < 0.25`）时安全放行；模糊屏一律弃权为 `UNKNOWN`。
- **零重训扩展**：加载内置 `prototypes.bin` 后自动叠加同目录可选 `overlay_prototypes.json`，新活动/新主页主题无需立即重训模型。

### 离线文字识别（`PP-OCRv4_mobile`）
- 纯 Rust 实现连通域 DBNet 检测后处理 + 32 px 桶对齐 CRNN/CTC 识别，资产位于 `android/app/src/main/assets/models/ocr/`。
- 运行在独立后台线程 `OcrWorker`（容量 2、同 `epoch+key` 去重），每项请求携带 `screen_epoch`：只要屏幕切换或发生 `resync()`，在队与在途旧 OCR 结果自动跳过或丢弃，绝不阻塞 4 fps 捕获主循环。

---

## 3. 安全体系与关键技术取舍

| 议题 | 当前选型 | 为什么不选其他方案（避坑结论） |
|---|---|---|
| **决策表达** | Rust 强类型 `DailyTask` trait + 数据化 `DailyPlan` JSON | 弃用 Lua 脚本与自研 DSL：游戏状态机强依赖 OCR 解析、多槽位账本与复杂安全守卫，强类型 Rust 可 100% 离线仿真单测且零跨语言运行时开销。 |
| **界面感知** | `MowerUIEncoder v1.1` + 异步 `PP-OCRv4` | 弃用手工 `.tgt` 模板裁剪与 pHash 指纹：模板跨主题/跨宽高比维护成本极高且无法表达正交高危红线。 |
| **导航方式** | 82 屏静态安全 `ScreenGraph` BFS | 弃用固定坐标重放：弹窗、轮播记忆与意外切屏必然导致固定序列脱轨；按当前识别屏实时求最短安全路径天然可恢复，且单测强保证零 `danger_*` 导航边。 |
| **高危熔断** | 1 帧零延迟直通 + `cancel_pending` 取消在途手势 | 绝不能走普通屏的 2-of-3 滞回平滑，否则延迟 2 帧可能已把上一帧排队的无障碍点击落到付费/注销页。 |
| **高价值公招** | 非阻塞 `AttentionItem`（保留槽位 + 收工汇总通知） | 不在遇到「高级资深干员」/「资深干员」时直接停机，避免半夜跑日常卡死在公招导致后续理智与任务全部漏做；零刷新/零招募保留该槽位，跑完后统一推送提醒。 |
| **任务级预算隔离** | `FarmSanityTask` 理智耗尽返回 `TaskOutcome::Done` | 理智打空属于刷图任务的正常终点，不应中断后续不耗理智的每日/周常任务领取。 |
| **跨宽高比坐标** | `Pos::Rel`（Unity `CanvasScaler(Expand, 16:9)` 锚定公式） | 简单按宽高各自归一化在 4:3 与 16:9 间偏差超 100 px；按短边 `min(h, w * 9/16)` 锚定后，经 4:3 / 16:9 / 20:9 挖孔 / 21:9 四档实机验证全命中。 |
| **热更新机制** | 运行期 `MowerEngine::update_plan`（~3 ms） | 单一门面持有常驻 ONNX Session，切换影子模式或改日常计划只重建纯 Rust `PipelineEngine`，免重加载模型与内存翻倍。 |
| **调试广播安全** | `ControlReceiver` 仅注册在 `src/debug/AndroidManifest.xml` | 防止 Release 安装包对外暴露 `exported="true"` 的无鉴权控制入口。 |
