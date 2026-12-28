# V6 Architecture & Training Blueprint — 百兆参数通用明日方舟指挥官

> 基于 V4.4（3×2 缩放律交叉验证）与 V5（132 关大题库 + L4 提速验证）实测经验起草。
> 目标：在不突破手机端 **4 FPS (250ms)** 推理预算和单卡 **L4 (23 GB VRAM / 12 vCPU / 52 GB RAM)** 训练边界的前提下，将模型容量与泛化上限推升至 **88M–133M 参数级别**。

---

## 1. 核心架构升级：`RecurrentPerceiverCondMoE`

### 1.1 规模预设（高专家容量、低单帧激活）

| 档位 | `d_model` | 层数 (Dense+MoE) | 专家数 `E` | `rank` | 总参数 | 单帧等价激活 | 手机 INT8 体积 |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `xl` (V5 基线) | 512 | 2 + 4 = 6L | 16 | 256 | 60.2M | ~44M | ~60 MB |
| **`xl88`** | 512 | 2 + 6 = 8L | 24 | 256 | **~89M** | **~51M** | **~90 MB** |
| **`xxl130`** | 512 | 2 + 6 = 8L | 40 | 256 | **~133M** | **~51M** | **~135 MB** |

> 关键杠杆：State-Level CondMoE 在 `B=1` 推理时先把 `E` 个专家加权合并为 1 个稠密矩阵再乘 token，因此 **`xxl130` 相比 `xl88` 容量暴涨 50%，但单帧算力完全相同**（仅多 ~2ms LPDDR5X 权重读取）。

### 1.2 跨帧战术工作记忆（Recurrent Latent Memory）
- **痛点**：V4/V5 是单帧无记忆策略，无法感知「刚刷过哪波怪 / 谁刚撤退在再部署倒计时 / 技能轴节奏」。
- **设计**：给 `16` 个 Perceiver Latents 挂一个轻量 **GRUCell 记忆更新门**（仅增 ~1.6M 参数）：
  - 输入：`core_latents_0 = self.latents + tanh(self.mem_gate) * h_mem_{t-1}`
  - 输出：`h_mem_t = GRUCell(core_latents_out, h_mem_{t-1})`（遇 `done=1` 自动清零）
- **训练**：Chunked Truncated BPTT（`chunk_len = 16` 步 = 16 秒实战窗口，`16 chunks/mb = 256` 转移），严格按 `done` 截断梯度，兼容 `torch.compile(dynamic=True)`。

### 1.3 路由器负载均衡正则
- 加入 `0.01 * CV^2(mean_alpha)` 辅助损失，保证 24–40 个条件专家真正按战局类型（高压抢费、对空防线、高甲法伤、毒雾奶轴、Boss 决战）自然分化，不坍缩到少数专家。

---

## 2. 算法核心：PPO + 3★ 自模仿回放池（Self-Imitation Learning, SIL）

- **痛点**：纯 On-Policy PPO 训百兆参数模型时样本效率低，且 V5 `Large` 证实后期在硬图压力下容易出现**灾难性遗忘**。
- **设计**：利用 L4 富裕的 **52 GB 内存**（目前仅用 7.8 GB），维护一个按关卡分层的 **3★ 黄金回放池**（上限 `20,000` 条 `bf16` 转移，约占 `10.7 GB` CPU RAM）：
  1. 任意并行环境在 `diff >= 0.85` 下打出 **3★ 通关**（或高杀伤通关），自动将整局轨迹写入该关专属槽位（每关限额防止刷爆简单图）。
  2. 每轮 PPO 额外混入 ~15% 的 SIL 批次，仅在策略低估历史好局时触发正向锚定：
     $$\mathcal{L}_{\text{SIL}} = -\mathbb{E}_{(s,a,R)\sim\mathcal{B}_{\text{3★}}}\big[\max(0, R - V_\theta(s)) \log \pi_\theta(a|s)\big] + 0.5\,(R - V_\theta(s))^2$$
- **收益**：
  - 绝不遗忘已掌握的 3★ 打法（一旦策略退化导致 `V(s) < R`，SIL 立刻拉回）；
  - 学会后 `R - V(s) <= 0` 自动静默，不阻碍发现更优解；
  - 将 `89M–133M` 大模型的稀有高难关突破放大 **3–5×** 样本效率。

---

## 3. 系统工程：把单张 L4 榨到 `550+ sps`

1. **双缓冲异步 PPO（Overlap `sim` & `opt`）**：
   - `sim`（12 Node workers, ~13s）与 `opt`（L4 BF16 + `torch.compile`, ~16s）并行重叠，仅引入 1 轮策略延迟（PPO importance ratio 天然修正），单轮墙钟时间从 ~30s 压到 **~17s**。
2. **`sim_worker_v6.mjs` 增量几何特征**：
   - `dir_bias` 通道 0（`pathCov`）按 `(stage, op, tile, dir)` 完全静态预计算；通道 1–5 仅对有活跃敌人/受伤友军覆盖的格子更新，预计再砍 **35%** JS 仿真开销。
3. **沿用 V5 实证有效机制**：
   - 真 ZPD-PLR（压低 `<25%` 击杀率死墙图，3× 聚焦近胜图）
   - `bf16` 观测显存缓存 + `mm/bmm` CondMoE + `torch.compile(dynamic=True)` + `best_policy.pt` 自动落盘

---

## 4. V6 实验验证矩阵（待 V5 `XL` 250 轮出结果后定最终档位）

1. **`v6_xl88_mem_sil` (`~89M`, `8L/24E` + Recurrent Memory + SIL)**：验证「记忆 + SIL + 89M」对 16 张盲图 & 3★–4★ 低星考题的跃升。
2. **`v6_xxl130_mem_sil` (`~133M`, `8L/40E` + Recurrent Memory + SIL)**：验证**同推理延迟下将专家数从 24 扩到 40**的纯容量红利。
