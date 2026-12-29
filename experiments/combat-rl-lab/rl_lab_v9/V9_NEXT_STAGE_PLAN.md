# 除草机（Mower）下一阶段总方案：V9 手机端最优容量架构 × 技能/模组编队 × 无限演习 TTS × 实机/产品转向

> 生成时间：2026-12-29 | 供主控与多视角对抗评审子代理同步核查

---

## 0. 实时基线与外部调研定位

### 0.1 当前在跑实验实时基线（`v7-a100`）
1. **已归档基线**：
   - `V7.0b`（41.5M / 34.7MB INT8）：`SEEN16 50%/31% 3*`、`U-NEW 25%`、`2x0 首次通关 6%`、`TRY2-ABL +2.01 因果增益`；已在 Waydroid 真机锁 `4.0 fps`（`31–33ms/帧`，0 崩溃）跑通。
   - `V7.1 DraftHead`：16 盲测关 `T1-Fixed 6% → T3-ReDraft+Ev 25%/12% 3*`（胜率 `4×`、三星 `2×`）。
2. **`V8 Turbo`（进行中，`upd 130/300`，`~494 sps`）**：
   - `157` 训练关 / `200` 训练干员 / `734` 去重三星录像 / `GRID_CH=36`（+4 解析火力/治疗/对空通道）。
   - `upd 80` 刷新 `U-NEW 25% (51.2% kill, -1.54)` 与 `LOW3-4* 12% (39.4% kill, +12.8% over V7)` 纪录；`upd 120` 稳定 `SEEN16 50%/25% 3* (+2.85)` + `TRY2-ABL +1.35` 因果增益；`upd 130` 训练胜率升至 `64.1% / 34.4% 3* (+5.49)`（视觉粗糙化 `vc=0.20` 已介入）。
3. **Experiment A — 无限演习测试期扩展（`V7.1` 上在跑，`Train-51` 已完成 7/16 盲关）**：
   - `main_03-08`: `T1 48%` → `Pass@7 3*` → **`ExpA1-Search k=1 直接 3*`** & `ExpA2 k=3 3*`。
   - `wk_toxic_5`: `T1 86% (-1.8)` → **`ExpA1-Search WIN (+13.3)`**（最高回报）。
   - `main_04-04` / `wk_armor_5`: `ExpA1-Search` 显著抬升击杀率（`11%→56%`、`16%→63%`）。
   - **重要反向信号**：`wk_melee_6` 上 `ExpA2-MicroTTT`（142K 在线参数微调）出现明显退化（`0.46` vs `T1 0.85` / `ExpA1 0.80`），说明**无监督单关在线微调存在过拟合/灾难性偏移风险**，而**零权重修改的 `ExpA1-Search`（累计事件池 + `V(s_0)` 编队重排）稳健性显著更优**。

### 0.2 外部明日方舟专属模型 & 塔防/RTS SOTA 调研结论
- **公开明日方舟专属 RL 项目整体非常早期**：
  - `CarlosDJY/garrison-rl` / `GarrisonFarm`（卫戍协议：规程）：目前唯一被工具链实际集成的方舟 RL（`BC -> PPO`），但解的是**回合制自走棋商店运营**，不含实时棋盘空间部署与朝向控制。
  - `ArkBench` (*arXiv:2612.00888*, 2026.12)：基于方舟规则测试 LLM 组合协同，提出极具价值的诊断指标（**协同编队分 + 空间站位分**），指出只看通关率会掩盖“数值碾压 vs 真正协同”。
  - 东大 Unity 复刻方舟 RL 论文 & 飞桨 PARL A3C Demo：均为早期小规模 CNN+FC/A3C 单图求解器，无任意干员池/跨关零样本/多试记忆。
  - **MAA 生态 (`MaaAssistantArknights/MaaAI` + HuggingFace)**：全靠轻量 ONNX 视觉小模型（`PP-OCR` + CNN 状态分类 + `skill_ready` 技能就绪检测 + YOLO），印证我们**“轻量专属视觉前端 + 强战术策略后端”解耦路线**的工业正确性。
- **相近领域 RTS SOTA (`UECD` IEEE CoG 2025, MicroRTS 96.67% 胜率；`AlphaStar`；`TowerMind` 2026)**：
  - `UECD` 主干为 **CBAM-gated Multi-Scale U-Net + Bottleneck Global Self-Attention + Entity Transformer + Pointer Head**。
  - 我们的 V8/V9（Spatial Stem + Grid Self-Attention + Entity/Squad/Event Perceiver + Pointer Action Head + Frame-Gated MoE）已完全处于 SOTA 范式内；**可顺手吸收 3 点外部启发**：
    1. 在 `Spatial Stem` 残差块加极轻量的 **SE/CBAM 通道-空间门控**（几乎零延迟），强化高台/必经路口瓶颈感知；
    2. 盲测评估表新增 **低配协同诊断指标**（参考 `ArkBench`：防线缺口率 / 技能空转率 / 干员覆盖协同）；
    3. 真机视觉优先借鉴 `MaaAI` 做 **`skill_ready` + 槽位 pHash Re-ID + 敌怪热图** 三类极小专用头。

---

## 1. 下一阶段核心总方案（双轨并行，能力上限 × 实机落地）

### 轨道一：V9 手机端最优容量与全套战术能力模型（核心研发）

#### 1.1 实测最甜容量架构（基于 `scratch/v9_bench/bench_results.json` 真 ORT CPU 基准）
- **核心发现（铁律）**：
  1. 手机端延迟瓶颈在 **Dense 干道 + `SpatialStem` 卷积**（`d=512, stem=256` 触发 `ConvInteger +57%` 悬崖，退化到 `20ms / 34ms`）；而 **Frame-Gated MoE 的 Routed Experts 是零额外激活计算**——从 `1S+16R (77M)` 扩到 `1S+24R (95M)`，实测真 INT8 ORT 延迟 **完全持平（`15.91ms -> 15.69ms` @4T, `26.01ms -> 25.84ms` @2T）**，仅增 `+22MB` 磁盘与 `+20MB` RSS！
  2. **致命导出坑已定位并验证修复**：PyTorch/ORT 标准 `quantize_dynamic` 无法量化 3D `Gather(W_3d) -> MatMul`，会留下 21 个 `DequantizeLinear` 回退 FP32；必须采用自研 **`rewrite_gather_matmul_to_int8`**（`Gather(s8) + Gather(scale) + MatMulInteger`，FP32 bias，0 `DequantizeLinear`），延迟降 `14%–18%`、RSS 降 `4–7MB`。
  3. **精度隐患警示（来自刚查到的 `bench_results.json`）**：在随机初始化测试下，`V9-77M int8_true` 保持 `act5_rel_l2=0.0152` 且 `top1 100% 一致`，而 **`V9-95M int8_true` 出现了 `act5_rel_l2=0.0997, act5_top1_match=false`**（可能是 24 专家路由边界翻转或对称量化动态范围问题，待评审重点查清！）。

- **推荐主干参数（`V9-77M-SweetSpot`，可选扩 `V9-95M`）**：
  - **Dense Backbone 封顶**：`d=448, heads=7 (d_head=64), stem_ch=192`（可选 SE/CBAM 轻门控）, `2L GridSA`（注入 **Route-DAG `pair_bias [1,140,140,4]`**：上游/下游路径距离、交汇关系、可覆盖邻接）+ `6L Perceiver (32 latents)`。
  - **Frame-Gated Aux-Loss-Free MoE**：在 Perceiver 后 4 层替换为 `1 Shared (d_ff=512) + 16 Routed (d_ff=768, Top-2)`（77M 档，INT8 `69.4MB`, `15.9ms` 4T / `26.0ms` 2T, RSS `122.9MB`），或 `1S + 24R`（95M 档，INT8 `91.7MB`, `15.7ms` 4T / `25.8ms` 2T, RSS `142.9MB`）。采用 DeepSeek-V3 风格无辅助损失偏置负载均衡，且推理按帧路由（Frame-Gated，避免 32 token 各自拉不同专家导致手机 L2 cache 抖动）。
  - **Clockwork `8F + 8S` 递归工作记忆（`[1, 16, 448]`）**：8 槽快记忆（每帧更新，管微操/技能/撤退）+ 8 槽慢记忆（每 4 帧或事件触发更新，管长程波次节奏与多试跨局记忆），外加 **Training-Only World-Model 辅助头**（预测 8 步后各格敌怪密度与 DP/漏怪风险，推理导出时剥离，零线上开销）。

#### 1.2 干员「技能 + 模组」联合编队与共享 `BuildEncoder`
- **数据事实驱动的精准建模（来自 `@aue/content` 462 干员与 734 录像审计）**：
  - `90%`（414/462）干员有 `>=2` 技能，录像中 `27%`（61/229）干员真实切换技能（塞雷娅 S1/S2、能天使 S1/S3 等）→ **技能必须作为一等离散构建选项**。
  - `86%`（396）有模组，但其中 `75%`（298）只有 1 个单调升级模组，仅 `21%`（98）有 `>=2` 竞争模组（且 734 录像仅 4/3049 次显式指定模组）→ **不暴力做全量笛卡尔积**。
- **方案**：
  - **选择性 `(op, skill[, mod])` 候选展开**：单模组干员默认装唯一最优模组，仅对 98 名多模组干员展开竞争模组（训练集 `M≈590`，全 450 干员 Box `M≈1,320`）。
  - **共享 `BuildEncoder`**：输入 `48` 维双态标量（基础面板 + 技能期倍率/周期/触发类型 + 模组特性增量）+ `98` 维 **`2×7×7` 相对攻击范围模板**（基础射程 + 技能/模组扩张射程，解决换技能/模组改射程痛点）。在 `DraftHead` 与 `CombatModel` 间共享权重，保证“选人懂打架、打架懂技能”。
  - **`O(M)` ISAB-16 `DraftHead` + `op_group_id` 宿主互斥掩码**：用 16 个诱导点替换 V7/V8 的 `O(M²)` 全自注意力，在满 Box `M=1,320` 下实测 **`33.9ms / 73.9MB RSS`**（比 V8 `O(M²)` 快 `1.51×`、省 `3.02×` 内存！）。自回归选人时同干员不同 `(skill, mod)` 共享 `op_group_id`，一旦选中立刻屏蔽同组其余构建。
  - **LogSumExp BC 边缘化**：录像未标模组时，对同 `(op, skill)` 下合法模组做 `LogSumExp` 边缘化监督，避免强行捏造伪标签。

#### 1.3 训练算法与算力方案（A100 / L4 双自适应）
- **RL 能力上限升级候选**：
  1. **SMDP-GAE + 漏怪路径归因（Leak-Path Credit Assignment）**：在 NOOP 压缩步上使用可变时间步折扣，并沿蓝门漏怪上游路径回传局部惩罚，解决塔防超长程延迟归因痛点。
  2. **Go-Explore 晚波分叉 `Fork-RLOO`**：从近胜/晚波崩盘快照分叉出组内多条轨迹做 RLOO（无 Critic 方差放大），专攻 70%→100% 击杀率的临门一脚。
  3. **Arknights-STaR 飞轮**：用本模型自身在训练集产出的 `(Fail-T1 -> Win-T2)` 合成自改进双试样本喂回 SIL/BC，放大多试因果纠错能力（严禁碰 16 盲测关）。
- **Colab L4 (24GB) 兜底与性价比策略（已审计）**：
  - 因为 CPU 仿真占 `~21s/upd`，L4（`2.25 CU/hr`）在 CU 效率上是 A100（`12 CU/hr`）的 **`3.0–3.7×`**！
  - `V9-77M` 300 upd：A100 `2.84h / ~34 CU` vs **L4 (12 vCPU) `4.06h / ~9.1 CU`**（仅慢 `1.43×`，省 `73%` CU！）vs L4 (8 vCPU) `4.65h / ~10.5 CU`。
  - 新增 `--gpu-profile auto|a100|l4`：L4 自动启用 `mb_chunks=40 × grad_accum=3`（**先全宏批 Advantage 归一化再切微批，保持数学等价，`11.9GB / 24GB` VRAM**）、BF16 `bc_anchor`（保留 `mem_gru` FP32）、Sparse/Capacity-Capped MoE、`_eval_chunk_core(dynamic=False)`。

#### 1.4 无限演习 Test-Time Scaling（从 Experiment A 落地）
- 利用方舟**演习模式 0 消耗无限次**特性，在推理/编队阶段默认启用 **ExpA1-Search（零权重修改）**：
  - 累计失败优先事件池（跨试保留每次漏怪/减员事件）+ Critic `V(s_0)` 对 `M=16` 候选编队重排 + 晚波保底采样。
  - **暂缓 `ExpA2-MicroTTT` 作为默认生产路径**（除非后续通过 KL 约束/早停解决 `wk_melee_6` 退化问题），待 Experiment A 全部 32 关（Train-51 + 2x0-16）跑完再做最终裁决。

---

### 轨道二：Sim-to-Real 实机闭环与产品转向准备

1. **实机真打前必做 3 项硬修补（零等待 V9，可直接先在 V7 + Waydroid 上做）**：
   - **动态 `t=0` pHash 物理↔逻辑卡槽 Re-ID（`<0.15ms`）**：真机下掉第 1 个干员后底部卡槽会自动右移补位，固定索引映射必点错人；必须在开局锁槽位头像 pHash 并每帧动态重映射。
   - **2-of-3 闭环部署校验 + 真实朝向 `dir` 追踪**：手势注入后通过连续帧校验干员是否真正落地，避免幻觉认为“已下场”导致后续死锁。
   - **Waydroid 演习券 20 局全自动归因压测**：量化当前真机失败原因占比（`视觉估计误差 vs 手势注入偏差 vs 策略模型误差`），用真实数据驱动后续投入，而非盲猜。
2. **Rust `core/src/combat/backend.rs` ABI 升级**：
   - 跳过 V8 中间态，等 V9 冻结后一次性完成 `V7 → V9` 单次迁移（`GRID_CH 32→36`, `SQUAD 37→48+98` 或预编码 `BuildEmb`, `MEM 384→448`, 新增 `pair_bias [1,140,140,4]`, 同步验证 Android `onnxruntime-android:1.32.0` ARM64 对 `Gather(s8)+MatMulInteger` 的真机内核支持）。
3. **产品转向三大候选航道（MIT 与 GPL-3.0 严守边界）**：
   - **航道 ① Box 感知 MAA 作业自动编译器 + 零点击 Swiss AR 幽灵提词器**（无需接管手机高风险手势，面向全玩家痛点“我有这批干员但抄不了现成作业”，AR 叠加层零封号风险）。
   - **航道 ② 除草机日常托管闭环 + AI 首通 / 代理作战翻车自救**（深耕现有 Android 壳的完整日常 + AI 救场差异化）。
   - **航道 ③ 低难肉鸽（集成战略 N0–N5）自主推进器**（高复玩、高价值，但需要额外肉鸽外围状态机与藏品建模）。

---

## 2. 逐模块改动点总览（vs 当前 V8 与当前 Android/Rust 代码）

| 模块 | 当前现状（V8 / 现网 App） | 下一阶段改动点（V9 / 实机） | 风险等级 |
| :--- | :--- | :--- | :---: |
| **Combat 主干** | `41.5M`, `d=384, stem=128`, 1L GridSA, 8E 全量 MoE | **`77M` (可选 `95M`)**, `d=448, stem=192` (+轻量 SE), **2L GridSA + Route-DAG `pair_bias`**, **Frame-Gated `1S+16R/24R` Aux-Loss-Free MoE**, **Clockwork `8F+8S` 记忆 + 训练期 World-Model 头** | **高**（改动多，需控变量） |
| **编队与技能/模组** | 仅选 8 干员（固定默认技能/无模组），`O(M²)` DraftHead | **共享 `BuildEncoder` (`48` 双态 + `2×7×7` 射程模板)** + **选择性 `(op,skill[,mod])` 展开** + **`O(M)` ISAB-16 DraftHead** + `op_group_id` 互斥 + **LogSumExp BC** | **中-高**（需补齐模拟器内技能/模组数据映射） |
| **仿真器与数据** | `@aue/sim` 200 干员单默认技能，734 录像，157 关 | 解锁 `@aue/sim` 多技能与模组实例化、Route-DAG 预计算特征、734 录像解析技能选择并保留无模组边缘化标签；**严守 16 盲测关 + 16 盲测干员零泄漏** | **中** |
| **RL 训练与算力** | PPO + SIL + Try-2，仅按 A100 调优 (`mb=120`) | 候选引入 **SMDP-GAE + 漏怪归因 / Go-Explore Fork-RLOO / STaR 飞轮**；必加 **`--gpu-profile l4`** (`mb=40×ga=3`, BF16 anchor, 11.9GB VRAM) | **中-高**（算法叠加易互扰） |
| **ONNX 量化导出** | 标准 `quantize_dynamic`（3D MoE 退化 FP32） | 强制接入 **`rewrite_gather_matmul_to_int8`** (`Gather(s8)+MatMulInteger`, 0 DequantizeLinear)，并新增 **INT8-vs-FP32 路由/Top1 数值一致性闸门** | **高**（需真机 ARM64 ORT 1.32.0 实测） |
| **Rust 战斗核** | `OrtV7Backend` (`32ch/37feat/384mem/12in`) + 静态索引槽位 | 短期先在 V7 补 **pHash 卡槽动态 Re-ID + 2-of-3 部署闭环校验**；待 V9 冻结后一次性迁移 ABI 到 V9（跳过 V8） | **中** |
| **Android & 产品** | Swiss UI + Waydroid 4fps DryRun 闭环已通 | 先跑 Waydroid 20 局演习归因压测；随后按所选产品航道推进（AR 提词 / 日常+AI自救 / 作业生成），严守 MIT 仓库边界 | **中** |

---

## 3. 待用户拍板的 6 项核心决策（Open Decisions）

1. **决策 1（V9 容量档位）**：选 **`V9-77M` (`1S+16R`, INT8 `69MB`, `15.9ms`, Top1 100% 稳定)**（推荐）还是直接冲 **`V9-95M` (`1S+24R`, INT8 `92MB`, `15.7ms`, 但需先排查随机权重 INT8 路由翻转问题)**？
2. **决策 2（V9 迭代节奏：分阶段消融 vs 一步到位）**：
   - **选项 A（推荐）两步走**：`V9a` 先只上 **架构升级（77M Frame-Gated MoE + Route-DAG + Clockwork Mem + WM）+ 技能/模组编队 + L4 兼容**，跑通并确认压过 V8；`V9b` 再叠加 **SMDP-GAE/漏怪归因 + Fork-RLOO + STaR 飞轮**。
   - **选项 B 一次全上**：省一轮训练周期，但若涨点不如预期难以定位是哪个改动拖后腿。
3. **决策 3（模组纳入时机）**：
   - **选项 A（推荐）**：按数据现实做「**全员多技能 + 仅 98 名竞争模组展开 + LogSumExp 边缘化**」。
   - **选项 B（更保守）**：`V9a` 先纯 `(op, skill)`（数据结构最干净、模拟器风险最低），模组只作数值扰动或留到 `V9b`。
4. **决策 4（Colab 算力主力切换）**：明天若没抢到 A100，是否直接启用 `--gpu-profile l4` 开训（`~4.1h / ~9.1 CU`，比 A100 省 `73%` CU）？甚至长期将 **L4 作为主力训练卡、A100 仅留给超大消融/并行多路**？
5. **决策 5（产品转向主航道优先级）**：
   - **选项 A（推荐）先数据后拍板**：先花 1–2 天在 Waydroid 跑通「pHash Re-ID + 闭环校验 + 20 局演习券失败归因」，拿实测数据再定航道；
   - **选项 B 直接押注航道 ①**：Box 感知 MAA 作业自动编译器 + 零点击 Swiss AR 幽灵提词器；
   - **选项 C 直接押注航道 ②**：除草机全日常托管闭环 + AI 首通 / 代理翻车自救。
6. **决策 6（Rust 端 ABI 升级节奏）**：是否同意**跳过 V8，直接在当前 V7 上先补 pHash Re-ID + 闭环部署校验，等 V9 权重冻结后再一次性从 V7 迁移到 V9**？（推荐同意，省一次重复 ABI 改造）
