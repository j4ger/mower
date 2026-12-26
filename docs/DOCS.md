# 文档体系

> 原则：**不复制真相，只导航真相。** 本地 `plan.md` 是唯一权威总体规划（不入库）；
> `docs/` 承载开发规范、操作手册、架构决策记录（ADR）与评测/实测考古。

## 目录结构

```
docs/
├── DOCS.md                          本文件：文档体系导航与生命周期约定
├── dev-guide.md                     v2 长期开发指南：新增 DailyTask 清单与安全红线
├── adr/                             架构决策记录（只增不改；被取代时标注新篇链接）
├── device/
│   ├── debugging.md                 v2 真机与 Waydroid 调试工作台（面板 + CLI）
│   ├── battleflow-1-7.md            [历史 M3] 1-7 导航序列实测记录
│   ├── real-device-debug-2026-09-09.md   [历史 M3] 首轮真机联调踩坑记录
│   ├── real-device-debug-2026-09-11.md   [历史 M3] 1-7 首轮跑通与单应用捕获记录
│   └── real-device-collect-2026-09-13.md [历史 M3] 1-7 状态依赖排查记录
├── baselines/
│   ├── ocr.md                       OCR 引擎选型基线评测
│   └── ocr-roi.md                   OCR ROI 裁剪与识别评测
├── perception-offline-bench.md      [历史 M3] 旧模板匹配离线量测台记录
└── perception-optimal-design.md     [历史 M3] 旧感知层迭代收敛记录
```

## 维护约定

| 文档类型 | 位置 | 生命周期 |
|---|---|---|
| 总体设计 / 里程碑 | `plan.md`（本地不入库） | 唯一规划真相源 |
| 开发规范 / 扩展清单 | [dev-guide.md](./dev-guide.md) | 随 v2 核心契约同步更新 |
| 面板与 CLI 调试参考 | [device/debugging.md](./device/debugging.md) | 随 `ControlReceiver` / `scripts/mowerctl.sh` 同步更新 |
| 架构选型决策 | `docs/adr/NNN-*.md` | **只增不改**（推翻写新篇并在旧篇顶部标注） |
| 评测基线与真机记录 | `docs/baselines/`、`docs/device/` | 历史实测留档，供回溯踩坑经验 |

## ADR 索引

| 编号 | 主题 | 状态 |
|---|---|---|
| [ADR-0001](adr/0001-ocr-engine-pp-ocrv6.md) | OCR 引擎早期选型（2026-09） | 历史参考（当前生产采用 `PP-OCRv4_mobile` ONNX） |
| [ADR-0002](adr/0002-fsm-state-driven-nav.md) | 状态驱动导航思想 + 守卫条件（2026-09） | 思想沿用（实现已演进为 ADR-0006 `ScreenGraph` + `DailyTask`） |
| [ADR-0003](adr/0003-locator-pipeline-no-dsl.md) | 决策层拒绝 DSL 与脚本化（2026-09） | 原则沿用（Lua 实验已按 ADR-0006 彻底废弃） |
| [ADR-0004](adr/0004-perception-targets-as-data.md) | 感知目标数据化（2026-09） | 已被 [ADR-0005](adr/0005-ui-encoder-v1.md) 取代（旧代码已移除） |
| [ADR-0005](adr/0005-ui-encoder-v1.md) | `MowerUIEncoder v1.1` 双头离线视觉编码器与高危熔断 | **当前生效** |
| [ADR-0006](adr/0006-v2-daily-pipeline-and-safety.md) | v2 全日常流水线、非阻塞 `AttentionItem` 与安全加固 | **当前生效** |

## 当前生效手册

- [dev-guide.md](./dev-guide.md) — 新增 `DailyTask` 完整步骤、坐标/OCR 规范、安全红线检查清单、增量 `overlay_prototypes.json` 与 16 KB 发布验收
- [device/debugging.md](./device/debugging.md) — v2 面板、悬浮球、`scripts/mowerctl.sh` CLI、Waydroid 多比例联调与真机 MIUI 避坑指南
- [collector/README.md](../collector/README.md) — 离线视觉数据集采集器与专用 MCP Server 使用说明
