# V7.0-Final 终版技术规范（经 2 轮 × 6 位专项审计员全量交叉验证）

> 面向 **NVIDIA A100-SXM4-80GB** 训练 + **Android 15 `mower-core`（Rust `ort` + XNNPACK QDQ INT8, `intra_op=2`, 4 FPS / 250ms）** 端侧无缝落地。

---

## 一、两轮 6 维审计最终沉淀的 10 条硬性工程铁律

1. **【双路径统一 `Top2SparseMoEFFN`】**：专家一律用标准 `nn.ModuleList([Sequential(Linear, GELU, Linear)])` 存储；
   - **A100 训练态**：堆叠权重做 **2-GEMM + `torch.gather`**（0 graph break、0 CPU-GPU 同步、精确 Top-2 稀疏梯度、省 `>2 GB` 显存、A100 仅 `~1 ms`）；
   - **Android `B=1` ONNX 导出态**：同权重切 `Dummy-Slot-0` 分组 `nn.Linear`（支持 per-channel QDQ INT8 + XNNPACK，零 `0-row MatMul` 崩溃）。
2. **【手写 `ExportSafeMHA` + `MaskedRMSNorm2d` + 显式 FP32 `GRUCell`】**：
   - 禁用 `nn.MultiheadAttention`（避开 `.eval()` NestedTensor 导出崩溃 & `bf16` 浮点掩码静默退化）；用 4 个显式 `nn.Linear` + float 掩码 `* (-1e4)`（绝不用 `-inf` 防 INT8 校准溢出）+ 纯 `torch.where` `safe_ev_pad`（0 graph break、0 `NaN` 反向）。
   - `MaskedChannelNorm2d` 用显式 NCHW `MaskedRMSNorm2d`（避开 opset 18 `GroupNormalization` bug 与 Transpose 开销）。
   - `GRUCell` 显式暴露 `h_in/h_out` 且在 INT8 白名单强制保留 FP32；导出时彻底剥离 `SymlogTwoHot` Critic，拆出 `combat.onnx` / `draft_encode.onnx` / `draft_step.onnx`（Rust 循环 8 步并注入业务硬掩码）。
3. **【消灭 `140/560` 硬编码 & `uint8 tile_idx`】**：
   - 使用 **2D 连续可外推位置编码** `Linear(4 → 384)` 编码 `[y/(H-1), x/(W-1), (y-H/2)/6, (x-W/2)/8]`（天然兼容 `10×14` / `10×16` / `12×16` 乃至后期主线与剿灭大图，零重训）；`tile_idx` 一律用 `int16`（不溢出 `>255`）。
4. **【单源 `obs_encoder_v7.mjs` + 彻底修清 `@aue/sim` 老 Bug】**：
   - `sim_worker_v7.mjs` 与 `bc_replay_worker_v7.mjs` 共享同一份 `obs_encoder_v7.mjs`（杜绝 BC↔RL 特征漂移）；
   - 根治 6 个源码级 Bug：① `u.blockedBy >= 0`（修 `ch19` 恒为 1.0）；② `rt.motion === 'FLY'` + `tile_flystart`；③ `can_hit_air = !tr.heal && !tr.noAttack && !!tr.antiAir`；④ `maxAmmo` 读 `attack@trigger_time`；⑤ `is_arts` 涵盖法伤近卫；⑥ `bearer` 技能期 `blockCntMul: 0`（Pre-Flight 必验 273 作业存活数）+ `routeTiles` / `pathDistance` + 跳过 `u.hidden`。
5. **【极简低内存 Wire 协议（砍掉 75% IPC & 过设计）】**：
   - `dir_bias`（8 维：`ch0..7`）用 Node 原生 **`Uint8Array`（`val * 64`）** 传输（Node 22 无 `Float16Array`！），Rollout/SIL/BC 仅存选中槽 **`chosen_dir_bias`**；
   - **砍掉复杂的 sideband `event_ep_id` 表**：`event_bank`（`[64, 15]` + `int16[64]`）仅 ~2 KB，直接走固定步包、Rollout 逐帧存仅 `18 MB`（天然免疫跨局 chunk 错帧！），SIL 每块存 1 份仅 `2.4 MB`；
   - BC 中由 `eval_chunk` 直接返回末帧 `h_next.detach()`（不再调 `act_step`，既防 `chosen_dir_bias` 崩溃又提速 35%）。
6. **【彻底封死 3 大盲测残余漏洞】**：
   - **纯医疗 `dir_bias`**：把 `ch0..4, 6` 全置 `0.0`，`ch5` 改为 `未获治疗覆盖友军×2.0 + 受伤权重 + 邻近可部署地面格×0.15`（彻底终结医疗背对队友）；
   - **双路分兵 `ch6`**：按 **`1 / (1 + atk_cov[tk])`** 折减未覆盖紧迫路径（衰减 `0.97^dist`），已堆满火力的路自动降权；
   - **CE-6 低台 `ALL` 格 & 桃子 S1**：新增 **`dir_bias ch7: tile_ground_exposure`**（远程放低台路格硬先验 `-1.5`）；投锋压低 `pathCov × 0.15` 且 `squad` 动态增加 **`currently_blocking_norm`**（挡怪时不再秒开 S1）；
   - **CA-5 无人机**：`air_path_mask` / `ground_path_mask` 改为多航线 `log1p` 叠加密度；对空干员 `ch0` 融合空地路径。
7. **【`squad` 静态属性 `19 → 26` 维（解决 `2x0` 未见干员盲区）】**：
   - 全部可从 `ArknightsGameData` JSON 与 `@aue/content` 确定性推导：`+has_heal_skill_or_trait`（识别塞雷娅/临光奶盾）、`+is_unhealable_or_self_sustain`（泥岩/赫拉格/山）、`+is_dp_generator`、`+skill_dps_mult_est`（从 `bb` 估算爆发倍率，一眼分清 6★ 幻神与 3★）、`+skill_cycle_uptime`、`+range_depth_norm`（认出小火龙 5 格直线）、`+skill_expands_range`。
8. **【杜绝 `Event Bank` 死支 & 撤退刷分 & 噪声毁 Critic】**：
   - **防死支**：BC 与前 80 upd RL 给 `EventEncoder + cross_ev` 挂轻量**未来 15s 波次辅助预测头**（`loss=0.15`），`ev_gate=0.20 (wd=0, 2×lr)`；`Try-2` 出现 `LEAK/OP_DIED` 时彻底关闭 `kl_td/kl_sl`（`=0.0`）并设 `1.5× ent_coef` + 10% 保底 `Try-2` 配额；
   - **防撤退刷分**：阵亡罚 `-0.40`（BC 与 RL 同步），濒死撤退（`<30% HP` 且近 3s 受击）仅免罚至 **`0.00`**，`bias[4]=-1.2`，残血时放行 `kl_a5`；
   - **真机 Sim-to-Real 课程退火**：`upd 1..100` 保持 0 噪声先拿稳高 `ev`；`upd 101+` 退火引入 **40% 整局级（Episode-Level）`vision_coarse_mode`**（防 GRU 绕过逐帧 dropout！整局将敌 `def/res/max_hp/atk/speed` 替换为关卡先验或 0、`ammo_ratio` 置 0、`hp/sp ±0.04` 且就绪时 `sp>=1.0`、动作冷却 `0.5s`）；Top-8 `entities` 排序改用**纯视觉可观公式** `(1-dist)^2 * (1 + is_elite + 0.5*is_air) * (0.5 + 0.5*hp_ratio)`！
9. **【`DraftHead` 极简高收敛落地（同步槽回填 + 配对 `G=4` RLOO）】**：
   - 用 40 行**同步槽回填**替换复杂异步队列（满载 `N=72` 固定 batch）；
   - Stage 2A：过滤 `≥5` 人且无 16 未见图/16 未见干员的 MAA 作业，构造 $B = S^* \cup \text{distractors}$ 做 5 行**任意顺序 Set-BC**（免除运行时匈牙利匹配噪音）；
   - Stage 2B：同 `(stage, box, seed)` 配对 **`G=4` RLOO（全局滑动 std）+ 逐选人步 PPO Clip + Reverse KL 到 2A**；50% 采用**禁用大部分 6★ 幻神的受限 Box（`M ∈ [10..20]`）** 强迫看图与看战前预览；`Try-2` 干员表现用 **`could_afford_but_unused`** 替代原始 `deployed==0`（防前期暴毙误踢高费大 C）。
10. **【防“一锅炖”分阶段上 A100（全在 1 份统一模型权重上平滑演进）】**：
    - **Gate 0（本地 + A100 冒烟，~15 min）**：`torch._dynamo.explain()` 断言 **0 graph breaks**；全空 & 混批 `event_bank` **0 NaN**；`torch.onnx.export(opset=17)` + ORT CPU/XNNPACK 对拍通过；273 BC 作业 `bearer` 回归验证 & 0 盲测泄漏断言。
    - **Stage 1 — `V7.0a` 干净作战核（A100 ~45–60 min, `160 upd`）**：全套新特征 + `@aue/sim` 修 Bug + `160ch` Stem + `1L GridSA` + `6L 2-GEMM MoE` + 零刷分撤退（暂关 `Try-2`/噪声/偏科）→ **验收必须全面超越 V6.5b**。
    - **Stage 2 — `V7.0b` 多轮试打 + 偏科阵容 + 真机 `vision_coarse_mode` 退火（A100 ~1.5–2h, `280–320 upd`，可直接热启动或从头精训）** → **验收 `Try-2` 实打实赢 `Try-2(空EventBank)` 且真机噪声模式平稳退化**。
    - **Stage 3 — `V7.1` 冻结主干专训 `DraftHead`（A100 ~20–25 min）** → **三档盲测全面验收：`Tier 1 固定队` vs `Tier 2 看图自选` vs `Tier 3 试打换人+记波次`（覆盖 Train-51、`2x0-16/22`、`LOW3-4*-13/18` 全部 16 盲图！）**。
    - 全程预计 **~3.5–4 小时 A100（~45–50 CU，余额仍剩 ~880 CU）**！
