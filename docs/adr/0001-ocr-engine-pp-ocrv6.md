# ADR-0001: OCR 引擎选型 PP-OCRv6（2026-09-08）

## 状态

已采纳（替换 plan.md v2.2 原定的 PP-OCRv5 mobile rec）。

## 背景

plan.md 原定「PP-OCRv5 mobile rec（ONNX）」为生产 OCR。2026-06-11
PaddleOCR v3.7.0 发布 PP-OCRv6，需要评估是否跟进。

## 调研结论

| 项 | PP-OCRv5（原定） | PP-OCRv6（2026-06） |
|---|---|---|
| 档位 | mobile / server | tiny 1.5M / small 7.7M / medium 34.5M |
| 精度 | 基线 | medium 比 v5_server +4.6% det / +5.1% rec |
| 部署 | ONNX 成熟 | RapidOCR 3.9.0+ 提供 ONNX（仅 ORT/OpenVINO 引擎） |
| 语言 | 中英为主 | 单模型 50 语言 |
| 弱点 | — | ONNX 与 Paddle 原生推理存在结果差异报告（RapidOCR #703） |

## 实测（本仓真值集，11 帧 + 3 ROI）

- v4（rapidocr_onnxruntime 1.4.4）：23/28 = 82.1%
- v6（rapidocr 3.9.2 默认模型）：23/28 = 82.1%

两者瓶颈一致：理智环/倒计时的美术字体数字。结论：**模型代数不是
当前瓶颈**，ROI 工程（放大、二值化预处理）+ 错误样本微调才是。

## 决策

1. 训练/评测侧采用 `rapidocr>=3.9`（PP-OCRv6 tiny/small）作为基线引擎；
2. 生产端（mower-core ort）选型待 ROI 工程后复测再定 v6 tiny/small
   与微调的分工；导出 ONNX 时须对比 Paddle 原生输出（#703 风险）；
3. 保持 §6.2 决策门不变：200 张 ROI 基线 ≥95% 不微调。

## 影响

- plan.md §2 技术选型表与 §6.2 已更新（v5 → v6）；
- training venv 依赖从 rapidocr_onnxruntime 换为 rapidocr。
