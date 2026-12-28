# Combat RL Lab (Experimental Branch `exp/combat-rl-lab`)

独立实验分支，记录全自动明日方舟作战策略模型的缩放律与架构演进（**不合入 `main`**，仿真器 `@aue/sim` 为 GPL-3.0 协议，仅在训练运行时外部克隆挂载，不入本仓）。

## 目录结构

- `rl_lab_v4/`: **V4.4 3×2 交叉缩放律矩阵**（`perceiver_dense` / `perceiver_condmoe` / `loop_condmoe` × `Small 3.5–5.2M` / `Large 20.6–31.5M`，共 4.92M 步；验证了 CondMoE 在 Large 档位的真正缩放律交叉反超）
- `rl_lab_v5/`: **V5 132 关大题库通用指挥官**（132 训练关 + 16 盲测关 × 67 干员 + 13 位纯 3★–4★ 考官；渐进降难课程 + 真 ZPD-PLR + L4 BF16/TF32/`torch.compile`/72 envs 提速包；支持 `Large 31.5M` / `XL 60.2M` / `XL88 87.7M`）
- `rl_lab_v6/`: **V6 百兆参数架构设计蓝图**（`XL88 / XXL130` + 跨帧 Recurrent Latent Memory + 3★ 自模仿回放池 SIL + 双缓冲异步 PPO）
- `benchmarks/`: 已校验的 148 关结构数据与平衡干员池清单
- `results/`: V4.4 完整 6 模型指标与 35 份录像 + V5 L4 实测日志/指标/录像快照
