# 文档体系

> 原则：**不复制真相，只导航真相。** plan.md 是唯一权威设计源（本地文件，
> 不入库）；本文档树只承载 plan 不适合承载的内容——实测数据、过程记录、
> 决策考古。任何文档与 plan.md 冲突时，以 plan.md 为准并回改 plan。

## 目录结构

```
docs/
├── DOCS.md            本文件：文档体系导航与写作规范
├── battleflow-1-7.md  1-7 导航序列实测记录（M3 FSM 输入）
├── debugging.md       真机调试工作台：App 面板 + 宿主机 CLI 参考
├── baselines/         感知基线评测报告（OCR/指纹，随迭代追加）
└── adr/               架构决策记录（为什么选 X 不选 Y）
```

## 约定

| 文档类型 | 放哪 | 生命周期 |
|---|---|---|
| 设计/规格/里程碑 | plan.md（不入库） | 唯一真相源 |
| 实测坐标/操作序列 | docs/*.md | 随真机验证更新 |
| 基线评测数字 | docs/baselines/*.md | 每次感知迭代追加新节 |
| 选型/架构决策 | docs/adr/NNN-*.md | 只增不改（推翻写新篇并标注旧篇） |

## ADR 索引

- [ADR-0001](adr/0001-ocr-engine-pp-ocrv6.md) OCR 引擎选型：PP-OCRv4/v5 → v6（2026-09）
- [ADR-0002](adr/0002-fsm-state-driven-nav.md) 任务状态机：状态驱动导航图 + 守卫条件（2026-09）
- [ADR-0003](adr/0003-locator-pipeline-no-dsl.md) 决策层扩展：任务表数据化（无 DSL）+ 定位器管线（2026-09）

## 其他文档

- [debugging](debugging.md) 真机调试工作台：App 面板 + 宿主机 CLI 参考
- [real-device-debug-2026-09-09](real-device-debug-2026-09-09.md) M3 真机联调记录（7 个缺陷与修复）
