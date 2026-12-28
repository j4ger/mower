# V4.4 → V6 四维并行深度审查汇总报告

> 由 4 位专项审查子代理（架构与记忆 / 参数规模与算力 / 训练与 RL 算法 / 数据集与考题）独立通读全部源码与实测日志汇总而成。

---

## 一、立刻必须修复的 P0 级真 Bug（实锤代码行号 + 日志证据）

1. **【数据集 P0】`SkillDaemon` 语义写反 + `cost_changes` 记账错位（`verify_copilots.mjs:180, 231, 276`）**
   - `SkillDaemon` 强行把所有干员改成无限自动开技，导致切换类单核（娜仁图亚 S1 / 山 S2）每 5 秒被反复关技漏怪（大量假 `LOSE`），更导致 `verified_132.json` 里 `id=25147 (4-8)` 刷出 **1,591 条连续垃圾 `Skill`** 并卡死 `bc_replay_worker.mjs` 指针、`id=25125 (4-2)` 被错标为 `TIER_ELITE_MICRO (3.5×)`！
   - `dpAtPrevAction` 在 `step()` 扣费之前就记录，导致 `cost_changes: 9` 变成等 `+34` 费；`BulletTime` 与中文动作/朝向被直接丢弃；`makeBuild` 忽略 `module`/`skill_level`/低星满潜。
2. **【算法 P0】BC 回报标度 vs RL PBRS 标度错配，双重毒化 Critic 与 SIL（`bc_replay_worker.mjs:468` vs `train_v6.py:208, 676-679`）**
   - BC 回报无 PBRS 仅 `[+3, +8]`，而 RL 3★ 局叠加 PBRS 后为 `[+13, +17]`。
   - 结果：506 条人类 3★ SIL 种子在在线阶段 `s_ret - V ≈ -9 < 0`，**策略梯度全被归零**；同时无掩码的 `sil_v` 持续把在线 Critic 往 `+5` 拽（且假 `stage_idx = 1000+ei` 永不淘汰，永久占走 ≥31% SIL 配额！直接解释了 V6 日志 `vloss=2.76→1.16`、`ev` 落后 V5）。
3. **【算法 P0】Stage 2 Critic Warmup 被 `v_clip=0.2` 锁死 + 动量污染 + SIL 截断丢尾（`train_v6.py:486, 592, 629` & `sil_buffer.py:34`）**
   - `in_warmup` 套用 `v_clip=0.2` 锁死 Critic 每次最多挪 0.2（跨 9 分鸿沟 5 轮白跑）；只设 `lr=0` 未设 `requires_grad=False` 污染共享主干 AdamW 动量；SIL 切片 `range(0, L-C+1, C)` 恰好把含 `done=1, +8.0` 的决胜尾段截断丢弃，且 `np.repeat(buf_h_init)` 会把上一局残留隐状态串到新局！
4. **【架构 P0】Router 负载均衡喂错分布 + `tile_geom_max` 幻影方向 Bug + 空槽幽灵 Token（`model_v6.py:134, 142-149, 190-201`）**
   - `_router_balance_loss(h_glob_f)` 把末层 `out_norm` 后的 `h_glob` 喂给所有中间层 router（分布错位），且软 MoE 上纯 `CV²` 把路由往 `1/E` 均匀坍缩。
   - `tile_geom_max = slot_dir_geom.max(dim=2)` 跨 4 个方向分别取 max，拼出物理不存在的“幻影方向”；静态 `tile/dir_geom_skip` 给医疗干员打“敌人(0.8) > 残血友军(0.6)”的反向偏置。
   - BC 的 4–7 个零填充空槽未加 `squad_pad_mask`，经 `squad_enc` 变成 4–7 个相同“幽灵干员 token”参与全 8 层注意力。

---

## 二、最颠覆认知的算力与缩放律体检（4 FPS 手机端 + L4 训练双赢）

1. **最大算力黑洞：`4×ResBlock2d(512)` 在 `10×14` 符号网格上烧掉 `19.00M` 参数 + `5.47 GFLOPs`（占全模型 65%–73% 算力，比 224×224 ImageNet ResNet-50 还重 1.3×！）**
   - 换成 `Conv2d(26→128) + 3×ResBlock2d(128, MaskedNorm/BN) + Conv2d(128→d)`：参数 **`19.00M → 0.96M`**、算力 **`5.47G → 0.27G`（-95%！）**，感受野仍达 `15×15` 全覆盖地图！
2. **伪稀疏 CondMoE 的手机带宽陷阱**：
   - 全稠密 `alpha @ exp_u` 在 `B=1` 手机端每帧仍需读 **100% 全部 40 专家权重（`xxl130` 达 121 MB/帧）**，且动态 `u_eff` 强制回退 CPU 打断 NPU 静态 INT8 量化，中端手机直接 `300–430ms` 爆 250ms 预算！
   - 实证缩放结论：在 1–2M RL 帧规模下，超过 30M 参数已呈明显负性价比；真正瓶颈是**数据质量、表征几何、长程记忆与算法稳定性**。
3. **V6.5/V7 最优帕累托甜点**：
   - **`16M–22M` 总参（`d=384`, 6–8L, 隔层 Cross-Attn, SwiGLU+FiLM 或真 Top-2 稀疏 MoE + 轻量后置记忆融合）**，算力 **`1.15–1.50 GFLOPs`（直降 85%！）**：
     - 手机端纯 CPU INT8 仅 **20–55ms**（稳跑 4 FPS 且不与明日方舟抢 GPU！）；
     - 配合 **每 update 一次性预计算 `bc_anchor` logits（砍掉 75% 教师前向）**，L4 训练吞吐直接拉到 **`500+ sps`**（同等时间多跑 2.5× 样本量！）。

---

## 三、最高 ROI 的 V6.5 升级清单（按收益排序）

1. **数据集翻倍洗净（预计 268 → 450–600+ 份干净 3★ 人类作业）**：修完 `verify_copilots.mjs` 6 个 Bug + 去重去吉祥物 + 按“实际部署数 ≤ 8”解锁经典 9–12 人低星撤退作业 + 移除 13 个 `tr_*` 教学关、补足 Ch7–8/PR-2 训练比例 + 统一 `ops_64_v5` 到合理精二/满信赖标准 + 3 套固定编队覆盖全部 16 未见干员降评测方差。
2. **算法彻底治本**：BC 接入同款 PBRS（修漏怪正势能漏洞）+ Symlog Two-Hot / HL-Gauss Critic（移除 `v_clip=0.2`）+ Logit Adjustment 校准无偏 `bc_anchor` + 全头因子化 Reverse KL + 顺序 TBPTT BC + 修复 SIL 真实 `stage_idx`/真 `h_mem`/保留尾帧。
3. **架构精瘦提效**：砍掉 19M Stem 黑洞 + 干员条件化联合 560 路 `(Tile, Dir)` 指针头 + `squad_pad_mask` + Masked 空间 Norm + 1 层后置记忆→`h_grid` 回流 + SwiGLU/FiLM 或真 Top-2 MoE。
4. **V7 路线图微调（按架构员建议精简落地）**：
   - 用 **Time-Aligned Event Bank**（动态相对时间差 `Δt = (t_event - t_now)/60` + `tile_pos` 只读 KV）取代复杂的 2–4 层相对索引 GTrXL；
   - `Entity Tokens (8 槽)` 从 Day 1 就填当前 Top-8 高威胁敌人（避免冷启动休克），并叠加 `tile_pos`；
   - `grid` 保持精简 26 通道不预交 +38% 死通道税，未来新机制用 5 行 **Checkpoint 零扩充 / Zero-Conv 旁路** 严格等价热插拔。
