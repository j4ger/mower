# ADR-0005: 轻量视觉界面感知模型 MowerUIEncoder v1.1 架构与训练规范（2026-12-26）

## 状态

已采纳并封版（`v1.1 CLEAN BASELINE`：`mobilenetv4_conv_small` FP32 7.15 MB + 紧凑 `prototypes.bin` 234 KB，本地原始无损 PNG Top-1 99.09% 218/220，未知超宽 88/88，未知主题 34/34，Head B `is_danger_or_pay` / `is_modal_overlay` / `is_loading_trans` 均 100% F1，2 核 CPU 7.03 ms）。

## 背景

`mower-core` 需要一个全离线、低延迟、跨分辨率/跨主页 UI 主题/跨看板娘泛化的视觉界面路由模型，与 `PP-OCRv4_mobile`（见 [ADR-0001](./0001-ocr-engine-pp-ocrv6.md)）和确定性状态机（见 [ADR-0002](./0002-fsm-state-driven-nav.md)）组成两级解耦感知链路：

1. **每帧轻量路由**：`MowerUIEncoder` 输出当前界面嵌入与正交安全/结构标志，识别当前状态或触发 `UNKNOWN` / `danger_*` 熔断；
2. **按需高清 OCR**：仅当状态机需要读字或安全复核时，按 `(state, aspect_ratio)` 静态归一化 ROI 裁剪原始高清帧（不经过 Java Bitmap），送入 `PP-OCRv4_mobile`（固定字段优先 `rec-only`）。

为什么 v1.0 **不采用**「单模型直接吐文字」或「5 通道 `96×56` 空间热力图（Head C）+ 全量 VLM 自动标注」：
- 在 `384×224` 输入下，中文与细体数字仅 5.5–7px 高，物理上不可读字；
- 现有数据 ~1,000 帧，在核心路由尚未真机闭环前投入 ~2,176 次 VLM 标注并引入 5 通道密集分割头，存在严重 YAGNI 与多任务梯度打架风险（`ch1` 返回键恒在 `[0.06, 0.05]`、`ch2` 语义歧义且禁盲点、`ch3` 仅十余帧、`ch4` 图标本体不清）；
- 若 v1.0 真机实跑发现动态页静态 ROI 表确实无法覆盖，再于 v1.2 立项**仅含单通道 `ch0 (ocr_key_region)`** 的消融实验。

## 模型架构（MowerUIEncoder v1.0）

- **输入**：`float32[1, 3, 224, 384]` 宽屏 Letterbox RGB（ImageNet 均值/方差归一化固化进 ONNX 计算图内部，输入范围 `[0, 1]`）。
  - **禁止在 Stage 1 注入画布绝对 CoordConv**（避免破坏预训练权重并防止把 Letterbox 黑边偏移硬编码为比例捷径）。
- **主干**：首选 **`MobileNetV4-Conv-Small`**（`timm` 预训练，BN 可折叠 + ReLU/UIB，对 Android ARM64 ORT XNNPACK 极度友好）；同时在 Colab 中与 **`ConvNeXt-Atto`（截断至 Stage 3）** 做同条件对照消融。
- **特征汇聚**：**`GAP + GeM`**（`2C → 256`，低参数量、对基建平移/选关滑动/助理拖动缩放鲁棒）；`2×3` 空间网格池化降为可选消融项。
- **双头输出**：
  - **Head A — 度量学习嵌入**：`embedding: float32[1, 256]`（L2 归一化）。
    - 高频核心类（`n ≥ 4`）：使用 Class-Balanced 采样 + Sub-Center ArcFace / CosFace 训练；
    - 极少样本长尾类（`n ≤ 3`）及未来新活动/新界面：**不参与 ArcFace margin 强推**，直接以 Few-Shot 多原型注入离线原型库 `prototypes.bin`（支持零重训热扩展）；
    - **分尺度拒识阈值**：核心训练类与 Few-Shot 原型类分开校准余弦相似度阈值，低于阈值即输出 `UNKNOWN`（由 `FarmFSM` 按「宁停不乱点」熔断，严禁盲点）。
  - **Head B — 正交安全/结构标志**：`flags: float32[1, 4]`（sigmoid 概率）：
    1. `is_modal_overlay`：是否为弹窗/抽屉遮罩；
    2. `is_loading_trans`：是否为加载/黑屏/结算过渡帧；
    3. `is_danger_or_pay`：是否为任何 `danger_*` 高危/氪金/抽卡/源石消耗/账户设置界面（在 `mower-core` 中具备**一票熔断否决权**，即便 Head A 落回 `UNKNOWN` 也能立刻 `PauseCapture`）；
    4. `has_back_bar`：左上角系统/UI 返回条是否处于可点击状态。

## 数据质量与防伪相关门禁（开训前强制）

1. **主键与审计**：一切训练清单与外挂表以 **`img_before` 路径 + `sha256(png)`** 为主键，禁止依赖 `record["id"]`；每次开训前必须通过 `python training/audit_dataset.py --check --strict`（0 重复 ID、0 缺失、0 孤儿、0 伪翻转、0 混杂状态、0 幽灵转移引用）。
2. **打断 `4x3` 单比例伪相关**：全部 `danger_*` 高危类必须至少覆盖 **`4x3` + `16x9` + `21x9`** 三种比例（`audit_dataset.py` 报告 `single_profile_danger = {}`），彻底阻断模型偷看 Letterbox 左右黑边。
3. **训练数据强增强（面向真机域偏移）**：
   - **随机宽高比 Letterbox 强打散**（训练时随机微裁/贴边模拟 `4:3 ↔ 21:9` 任意黑边，彻底切断黑边与类别相关性）；
   - **真机特征模拟**：随机单侧挖孔遮挡条、模拟 Mower 自有边缘呼吸边框与底部 `48×24dp` 把手、随机 `0.5×` 下采样再上采样（模拟真机 `610×1328` 半分辨率糊化）、色温/亮度/伽马抖动、中心区域随机遮挡（模拟不同看板娘/皮肤/拖动缩放）。
4. **无泄漏切分与验收指标**：
   - 禁止按相邻 `ep` 随机切分；验证集按 **`(profile, theme, session)` 分组留出** + 独立 **真机 `real_phone` 留出测试集** + **外部 OOD 负样本集**（系统通知栏、权限弹窗、断线重连、非方舟页面）；
   - 核心验收门禁：验证集 & 真机集 Top-1 准确率、高危页 `is_danger_or_pay` 召回率（目标 **100%**）、OOD 误放率（FAR）、以及 **FP32 vs 量化导出余弦偏移 p99**（Embedding 投影层与 L2Norm 保留 FP32，使用按类分层校准集）。

## Android `ort` 集成硬要求（M2/M3 上线门禁）

1. `targetSdk = 35` 下 `libonnxruntime.so` 与 `libmower_core.so` 均须通过 **16 KB ELF 页对齐**检查；
2. 真机使用 **CPU + XNNPACK EP**（弃用 Android 15 已废弃的 NNAPI），线程默认 `intra_op = 1~2` + `allow_spinning = 0`；
3. `MowerUIEncoder` 与 `PP-OCRv4_mobile` 分离线程与锁（避免同步 OCR 阻塞帧流违反 `maxImages ≤ 3`），并提前做好 `90°` 物理旋转校正与 `rowStride` 紧致 ROI 字节拷贝；
4. `rec` 宽度分桶 + 1,000 次循环 RSS 压测防止 ORT BFC Arena 膨胀导致 HyperOS 杀后台。
