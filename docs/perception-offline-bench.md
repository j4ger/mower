# 感知层离线量测台（画布模型 · 漂移预算）

无设备可跑、可复现、跑的是**生产匹配器**（`percept::resolve`）。用途：在真实设备之外，
把「换一台设备/换一个屏幕比例会怎样」变成可测量的问题，而不是靠推理和直觉。

```bash
# 常开守则（默认 cargo test 会跑，含在 79 个测试里）
cd mower-core && cargo test canvas_model      # 命中必须落在目标上；m=1 跨比例零位移

# 量测台（显式跑，会打印表格）
cd mower-core && cargo test --release canvas_model -- --ignored --nocapture --test-threads=1
cd mower-core && cargo test --release drift_budget  -- --ignored --nocapture --test-threads=1

# 真实美术台 + 素材体检（需要本地采集素材，缺了自动跳过）
cargo test --release --test real_art_bench -- --ignored --nocapture
../target/release/percept_eval --sweep training/perception/targets \
    training/perception/screens.rules training/perception/luma
```

> ⚠️ **两个 target 目录，别跑错二进制**：`cargo build` 的产物在**仓库根**
> `/home/j4ger/Documents/mower/target/`（workspace 共享），而 `build-android.sh`
> 把 `CARGO_TARGET_DIR` 钉在 `mower-core/target/`。跑 `mower-core/target/...` 会拿到
> build-android 留下的旧二进制，症状是"改了代码输出没变"——排查了半轮才发现。

## 为什么要有它

我们的素材格式（锚点 + **短边**千分比偏移）隐含假设 `scale = 短边比`——那只是 Unity
`matchWidthOrHeight(m)` 在 `m=1` 且横屏时的特例。台子把 `m` 与「离锚点距离 D」做成
两个轴，外加一个独立的「同尺度位置漂移」轴，量出：

- 假设错了以后是**位置**偏还是**外观**偏（两者补救手段完全不同、价格差一个量级）；
- 要多大搜索半径才兜得住，以及那张价签；
- 素材该裁在什么尺度上。

## 已量出的结论

**位置漂移预算（表 5，干净、不受合成偏差影响）**——搜索半径近似 1:1 地就是漂移预算：

| search | 可吸收漂移 | 单价 |
|---|---|---|
| 250‰ | 250‰（真机 610 短边 ≈ 152px） | 0.33ms |
| 700‰ | 700‰（≈ 427px） | 0.72ms |
| 1100‰ | 1100‰（≈ 671px） | 1.01ms |

参考：2026-09-13 真机上 EP01 地图的 1-7 节点漂了 **215px（352‰）**，
而默认 250‰ 只够 152px。**约 1ms 就能买到「整屏位置无关」**——这条比任何尺度方案都便宜，
而且它治的正是我们真机上真正吃过的那一类（平移态 / 动画中间帧 / 列表滚动）。

**模型类（表 1~3）**：`m=1` 跨比例零位移、全命中（既有 `resolves_across_size_and_aspect`
只是这条的切片）。`m<1` 时误差随「离锚点距离」增长——角落界面框体安全，内容坐标会漂。

⚠️ **该表有已知偏差，别用它给尺度方案定罪**：台子里的 badge 图案单元是 `round(unit×scale)`，
即把小尺寸渲染量化成整数单元，而真实美术是平滑缩放的。于是「目标被画得比素材小」的格子
**按构造**匹配不上，绝对覆盖率偏悲观，只有同一行内的相对比较可信（宽域 vs 窄域、单档 vs 多档）。
表 3 里「神谕」一档（把正确尺度直接算出来，即解析尺度解算器的上限）在本次图案下并未超过
单档，正是这个偏差造成的——**要判断那条路值不值，必须先把素材换成真实帧图块**（下一步）。

## 顺带修掉的一个真 bug

台子第一次跑就暴露了 `resolve()` 里多尺度候选的**比较写反**：
`if !h.better_than(bc) { continue; }` 让「现有更好」时反而替换、候选更好时反而跳过，
于是**声明多个 `scales` 的素材静默退化成「取最差档」**。单尺度（默认）不受影响，
所以一直潜伏——症状只是「明明把正确尺度写进候选了，反而认不出来」。
已修，并由 `multi_scale_picks_best_candidate_not_worst` 双向钉死（正确档放前/放后各测一次）。

这条本身就是「离线台子值得建」的证据：一个不会被现有测试、也不会被单设备真机发现的洞。

## 下一步

1. 把合成图案换成**真实帧图块**（`training/perception/frames/` 已有 18 帧真机画面），
   去掉图案量化偏差，再取表 3 的绝对覆盖率。
2. 用真实图块量「素材裁在最小渲染尺度 + 向上声明候选档」这条规则：
   元素变大时匹配器只降采样搜索域（`work_scales` 的 `region_scale`），从不放大模板，
   所以素材裁小是安全的、裁大才会出现无法匹配的格子。
3. 把「最坏情况覆盖率」接进 CI 门槛（沿用 `percept_eval` 的退出码模式），
   让设计变更必须先过离线最坏情况，再谈上机。
