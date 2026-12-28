# V7 实战演进路线图：召唤物、拒单纠错与「试打迭代」跨局记忆

整理自 V6 训练期间的深度架构复盘，聚焦从「单局仿真器指挥官」进化为「真机抗噪 + 初见试打自我迭代的完全体指挥官」。

---

## 1. 当前历史信息保留范围（截至 V6）

| 版本 | 局内历史（Intra-Episode） | 跨局历史（Cross-Episode） |
| :--- | :--- | :--- |
| V1–V5 | 无（0 帧，纯单帧马尔可夫策略） | 无 |
| **V6 (`RecurrentCondMoE`)** | **`16 × 512` GRU 工作记忆 `h_mem`**，整局连续滚动，训练 BPTT 截断窗口 `16s`（对近 15–30s 波次/技能轴敏感） | 无（`done=1` 时强制清零） |

---

## 2. 动作合法性与「工具调用报错」闭环（Sim-to-Real 抗噪）

1. **仿真器硬掩码**：三层指针掩码（`mask_type → mask_slot → mask_tile`）保证仿真器内 0% 非法动作。
2. **真机抗噪双层防线**：
   - Rust 执行层加 **600ms 槽位乐观锁 + 下一帧视觉落地确认**；
   - `global` 观测拼入 **6 维 `last_action_feedback`**：`[last_act5_onehot(5), rejected_flag(1)]`；
   - 训练末期 20% 轮次注入 **5%–10% 噪声掩码 + 1 帧观测延迟**：踩中噪声掩码时世界不变并返回 `rejected_flag=1` + 轻罚 `-0.03`，结合跨帧 GRU 记忆学会「交叉自检 + 拒单换招不死循环」。

---

## 3. 原生动态召唤物与关卡装置（解锁令 / 凯尔希 / 缪缪等 65+ 份高阶作业）

- `N_SLOTS`: `8 → 12`（常规编队 + 动态召唤物/装置共享置换不变集合槽位）。
- 槽位特征扩展 `+3` 维：`[is_summon, uses_deploy_limit, stock_ratio]`。
- 本体落地后，`sim_worker` 动态把 `@aue/sim` 生成的令牌卡填入空槽并实时算射程 `dir_bias`，天然支持 Zero-Shot 召唤物与关卡装置（留声机/路障/祭坛）。

---

## 4. 「新关卡试打 1 把 → 记住出怪顺序 → 后续迭代通关」架构（Meta-RL / Wave-Intel）

### 推荐方案：显式「关卡侦察情报簿（Wave-Intel Tokens）」+ 跨局记忆混合架构

1. **显式侦察情报簿（零遗忘、真机无需改权重即可原地进化）**：
   - 第 1 把（初见试打）结束后，执行壳自动把本局实际观察到的事件汇总成 `<= 32` 个结构化情报 Token：
     - **出怪时间轴 Token**：`[距当前剩余秒数 (t_wave - t_now)/60, 出生点 (r,c), 目标点 (r,c), 飞行标记, 物防/法抗/血量/攻击, 精英/Boss 标记, 波次人数]`
     - **上局尸检 Token（Failure Autopsy）**：`[漏怪/阵亡发生时间差, 位置 (r,c), 肇事兵种属性, 标记=LEAK/OP_DIED]`
   - 将这 `<= 32` 个 `intel_kv` Token 直接拼进 `PerceiverBlock` 的 Cross-Attention KV（与 `140` 个地图格子并列），使模型在二周目**提前 15–20 秒看到即将从哪门刷飞机/高甲/Boss，以及上一把在哪漏怪**！
2. **训练方法（极低成本、兼容现有 PPO + BC）**：
   - 50% 概率跑 **初见模式**（`intel_kv` 全掩码为空，保证初见直觉不退化）；
   - 50% 概率跑 **二周目迭代模式**（喂入同关前一局/已知前缀的真实出怪时间轴 + 上局漏怪尸检 Token，并把上一局的最终摘要 `prev_ep_summary` 注入跨局 `h_mem` 初始状态）。
3. **评测新增「3-Shot 试打迭代曲线」指标**：
   - 对 16 张盲测图同时评测：`Try-1 (初见)` → `Try-2 (带 Try-1 情报簿)` → `Try-3 (带 Try-1+2 累积情报簿)` 的胜率与 3★ 跃升曲线！


---

## 5. 业界同类研究调研与 V7 最终记忆方案（AdA + Algorithm Distillation + Event-GTrXL）

### 5.1 关键基线对比

| 系统 / 论文 | 记忆结构 | 有效视野 | 跨局试打能力 | 对我们的启示 |
| :--- | :--- | :--- | :--- | :--- |
| **AlphaStar** (DeepMind) | 3 层 LSTM (`3×384`) | 单局 ~1,000 步 | 无 | V6 当前 `16×512=8192` 维宽度已远超 AlphaStar，但瓶颈在于 GRU 压缩遗忘 + 16 步 BPTT 截断 + 跨局清零 |
| **GTrXL** (DeepMind) | 门控 Transformer-XL 滑动 KV | 1,500–3,000 步 | 单局长程 | 注意力按需精确检索历史帧，无固定向量挤压遗忘 |
| **AdA** (DeepMind, 2023) | 6 层 Transformer-XL + **跨局持久 KV** | 600–4,200 步（**幂律缩放**） | **原生 5 局连打零梯度自适应** | 单局 300 步下，将跨局记忆拉到 4,200 步仍持续涨分 |
| **Algorithm Distillation** (DeepMind, 2022) | 因果 Transformer 蒸馏「从差到好」多局史 | 多局上下文 | **冻结权重原地迭代优化** | 直接把「初见漏怪 → 二次改进 → 3★ 作业」拼成多局序列做蒸馏，免去纯 AdA 的亿级步探索成本 |
| **Reflexion** (LLM 反思) | 文本总结缓冲区 | 1–3 局文本 | 易归因幻觉/矫枉过正/高延迟 | 明日方舟不适合文本反思，应改用**精确数值事件 Token** |

### 5.2 V7 终极多轮推图训练设计（「Event-Level GTrXL + AD 预训练 → 多局 Trial PPO」）

1. **把单层 GRU 升级为「双层记忆」**：
   - **短期战术记忆**：保留轻量局内 GRU（捕捉即时血线/阻挡/技能瞬时节奏）。
   - **跨局情景记忆（Event-Level GTrXL，2–4 层，`L_mem = 256` 事件 Token）**：只在关键事件发生时写入一个 512 维事件 Token（新怪波次出现、己方部署/开技/撤退、干员阵亡、漏怪、局末结算），**每局仅产 ~40–50 个事件 Token，连打 4–5 把全部无损装进 `256` 槽精确 KV 缓存**（显存开销 < 50 MB，4 FPS 推理耗时几乎零增量！）。
2. **两阶段真实模拟人类多轮推图训练**：
   - **Stage A — Algorithm Distillation (AD) 多局进步史预训练**：利用 `@aue/sim` + 268 份人类 3★ 作业，自动合成每个训练关的 `[Trial-1 试错翻车/残血局] → [Trial-2 改进局] → [Trial-3 3★ 完美作业]` 三联序列，在精确跨局事件 KV 上做自回归蒸馏，让 100M 模型直接学会「看懂上把哪里漏怪/死人 → 下一把提前改阵型与技能轴」。
   - **Stage B — AdA 式多局连打在线 PPO**：每个并行环境对同一关卡连打 `K=3` 把（跨局保留 Event-GTrXL KV 缓存，仅环境重置），后期按“多局最高 3★ 达成率 + 第 2/3 把相对第 1 把的进步幅度”给奖励，并评测 16 张盲图的 **`Try-1 → Try-2 → Try-3` 迭代通关曲线**！


---

## 6. 面向未来的「预留容量与可扩展接口规范」（Boss 机制 / 动态地形 / 切图前瞻设计）

即使当前仿真器/训练集尚未覆盖全部机制（如霜星冻格、塔露拉灼燃、伦蒂尼姆城防炮、第九章石柱倒塌、覆潮/愚人号溟痕蔓延、多阶段 Boss 变身与全图切换），在 V7 建表与网络入口层即采用 **「零初始化预留槽（Zero-Init Reserved Slots）」**，确保未来接入新机制时 **100M+ 预训练主干权重完全向前兼容、零推倒重训**：

1. **动态棋盘与地形突变通道（`grid`: `26 → 36` 通道，预留 +10 动态机制通道）**：
   - 废除“开局静态地形假设”，每帧实时刷新可部署性/可通行性（天然兼容碎格、封格、塌柱、乃至整张地图切换）。
   - 预留 10 个零初始化通道：`[tile_banned_or_frozen, tile_hazard_dot, tile_special_buff, tile_device_owner, boss_telegraph_zone, boss_presence, destructible_obstacle, map_phase_changed, reserved_0, reserved_1]`。
2. **Boss / 精英 / 关卡机关专属实体流（`Entity Tokens`，最多 `8` 槽，接入 Perceiver Cross-Attention）**：
   - 解决“普通光栅网格丢失 Boss 阶段与技能读条细节”的问题；当前无 Boss/机关时全掩码跳过（零额外算力）。
   - 每个实体 Token 编码 16 维连续状态：`[row, col, hp_ratio, phase_id, is_invuln, skill_sp_ratio, is_casting, telegraph_radius, atk, def, res, is_boss, is_device, device_charge, reserved_0, reserved_1]`。
3. **Event-Level GTrXL 预留完整事件词表（`event_type` 枚举）**：
   - 除常规 `SPAWN / DEPLOY / SKILL_ON / SKILL_OFF / RETREAT / OP_DIED / LEAK / EP_END` 外，从第 1 天即预留：
     - `BOSS_SKILL_CAST`（Boss 何时何地放技能）
     - `BOSS_PHASE_SHIFT`（Boss 切二阶段/复活）
     - `MAP_MUTATION`（格子被封/变地形/机关激活）
     - `MAP_SWITCH`（整图切换事件标记，触发局部空间重置但不清跨局记忆）
     - `ACTION_REJECTED`（真机工具调用/执行被拒反馈）
   - 效果：二周目推新 Boss 关时，跨局 KV 直接精确记住“上把 62 秒 Boss 在 `(4,7)` 切阶段把 `(4,6)` 奶妈格子冻碎了”，提前换位规避！
4. **全局环境规则与试打上下文槽（`global`: `12 → 24` 维，预留 +12 维）**：
   - 包含 `last_action_feedback(6)`、`trial_index/5`、`map_phase_id`、全局机关倒计时（如城防炮/环境机制进度 `0..1`）及 3 维预留槽。
