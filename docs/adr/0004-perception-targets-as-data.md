# ADR-0004: 识别层重构——感知目标数据化 + 匹配策略固定（2026-09-11）

## 状态

**已被部分替代（2026-12-26，见 [ADR-0005](./0005-ui-encoder-v1.md) 与 [ADR-0006](./0006-v2-daily-pipeline-and-safety.md)）**：
- **整屏身份判定与 `ScreenRules` 布尔规则引擎已被替代**：主感知路线改为 `MowerUIEncoder v1.1`（82 类规范屏名 + Head B 四维正交标志 + `base + overlay` 原型热更）与 `PP-OCRv4_mobile`（异步/按需 ROI `rec-only` 与 `det+rec`）；`PerceptionBackend::Targets` 与 `screens.rules` DSL 随 [ADR-0006](./0006-v2-daily-pipeline-and-safety.md) Phase 1 断开主路径并逐步移除。
- **局部小控件匹配能力保留**：本文的局部模板匹配内核（NCC/MAD、mask、唯一性 margin 与「锚点 + 短边单位」几何）精简留用为纯局部小控件探针，仅用于代理指挥勾选框、红点、基建心情色条、售罄角标等无文字元素判定。

（原历史状态）已采纳（感知层已落地）。前置：ADR-0002（状态驱动导航）、ADR-0003（任务表数据化 + 定位器管线）。

实现位置：`mower-core/src/percept.rs`（Target/Hit/Miss、锚点+短边几何、金字塔 NCC + 亚像素、
mask、唯一性 margin、屏幕规则、分层加载）、`training/collect/percept.py`（cut/frames/eval）、
`training/collect/synth_frames.py`（无设备合成回归）、`mower-core/src/bin/percept_eval.rs`
（离线验收台，**复用生产匹配器**）。

旧的锚区指纹路线（`screen_db.txt` / `ScreenClassifier` / `AnchorMatcher` / `perception.rs`）
与 `.tpl` 模板路线（`locate.rs` / `TemplatePack`）**已整体删除**，不做兼容层。

未落地部分：按目标可选的**特征匹配升级项**（无旋转假设下的 (dx,dy,scale) 投票），
以及动作层坐标统一换成"锚点 + 短边偏移"（本文 Phase 4）。

## 背景

### 问题同源

2026-09-11 真机联调连续撞上三类识别失败，症状不同、病因同一个：

| 现象 | 直接原因 |
|---|---|
| `maintheme` 永久判 UNKNOWN | 锚区压在轮播动画光带上（**动画**） |
| 地图与「地图+面板」无法区分 | 锚区不覆盖面板区（**覆盖层**） |
| 结算页同轮次间哈希大变 | 中央是随机干员立绘（**随机内容**） |

共同病因：现有判据是**在固定矩形上做全局投票**，且

1. **锚区集是全局的**——一套矩形服务所有屏，一屏的动态区拖累所有屏；
2. **判定是无结构的**——"整屏像不像 X"是最钝的问法；一个坏区域就能顶掉 0.25 的分数，
   而阈值是硬悬崖；
3. **验收没有"唯一性"概念**——只看最高分过没过线，不看"比次优高多少"。

### 现有两套机制是割裂的

- `perception.rs`：全局锚区 + pHash 投票 → 屏 id（资产 `screen_db.txt`，验收 `score ≥ 0.75`）；
- `locate.rs`：1:1 MAD 模板搜索 → 归一化中心（资产 `.tpl`，验收 `MAD ≤ 12`）。

两套资产格式、两套验收语义、**没有共同的"目标"概念**，因此：无法用同一种语言描述
"找到这个按钮"，也无法把两者组合（"是 X 且不是 Y"）。

### 调研结论（MAA / MaaFramework / FGA / FGO-py）

- 成熟项目都是**"数据化的目标 + 少数几种固定匹配策略"**：MAA/MaaFramework 的识别器只有
  TemplateMatch / FeatureMatch / OCR（+ Color / NN），FGA 只有 `matchTemplate` + 阈值 + ROI，
  FGO-py 是 `TM_SQDIFF_NORMED` + mask + 多尺度模板。**没有任何一个用 VLM 或神经网络分类器。**
- 它们解决尺度问题的办法是**把帧归一化到固定基准（MAA 严格要求 ≥720p 且 16:9，不符直接报错）**。
  这条**我们不抄**：我们要兼容不同尺寸与比例的设备，见决策二。
- 值得吸收的工程手段：目标位置缓存（MAA `cache`）、命中框内随机落点（`ClickSelf`）、
  模板带 mask（FGO-py alpha mask）、素材按服分层 + 回退（MAA `global/<client>/`、
  FGA `{En,Jp,Cn,Kr,Tw}` 以 En 兜底）、连续失败即停机并**保存最近 N 帧现场**（FGO-py `Fuse`）、
  类型化失败原因（FGA `ExitReason`）。

### 我们的归一化还缺一块：布局锚定

现在坐标按 `x/w`、`y/h` **各自**归一化。这解决**缩放**，不解决**布局锚定**：
宽高比一变，靠右/靠边/居中的元素在归一化空间里会漂移（右锚元素随宽度变化而移动，
居中元素则不动）。游戏 UI 通常按**短边**缩放，故：

- 位置应表达为 **锚点 + 以短边 S = min(w, h) 为单位的偏移**；
- 素材应记**源自尺寸**，匹配前按 `S_now / S_src` 重采样到当前帧尺度。

这样尺寸与比例两个维度同时覆盖，且不需要把帧压成固定画布。

## 决策一：统一抽象「感知目标」（Target），契约只有找到 / 没找到

一个目标 = **素材 + 搜索域 + 策略 + 验收**，输出为：

```rust
pub struct Hit { pub rect: Rect, pub center: (f64, f64), pub score: f64, pub evidence: Evidence }
pub enum Percept { Hit(Hit), Miss }      // 没有第三种结果
```

**关键约束：不允许"猜一个位置"**。Miss 不是错误、不是异常，而是正常结果，路由层将其视为
**守卫失败**（`宁停不乱点`在感知层的落点）。因此我们不需要校准概率——用**唯一性**替代：

> 验收 = 分数过阈值 **且** 最高解比次优解好出一个 margin **且**（有先验时）落在先验邻域内。

唯一性这一条是三类失败的直接解药：动画/立绘/覆盖层制造的是"到处都像"，在 margin 检验下
会自然落成 Miss，而不是变成一个分数刚好过线的错答案。

## 决策二：几何用「锚定 + 短边单位」，素材按源尺度重采样

```text
位置 = Anchor{Left|Right|Top|Bottom|Center} 的锚定 + 偏移(单位 = 短边 S 的千分比)
素材头部记：src_w, src_h, capture（采集模式）
匹配前：scale = S_now / S_src，把 patch 重采样到 scale，再在 scale ±10% 内做小范围搜索
```

- **不抄 720p 归一化**：帧仍是原尺寸，只有素材被重采样到当前尺度；
- patch 应始终从**我们能拿到的最高像素密度**采集，向下重采样无损；
- **载入时校验**：`S_now` 与 `S_src` 偏差超过阈值 → 显式告警（并降低该目标置信度/拒绝使用），
  绝不静默失配。这是"MAA 拒绝非 16:9"的可取内核（**尺寸不符要说出来**），
  但保留我们支持多比例的能力。

## 决策三：屏幕身份 = 目标上的布尔规则，不再全屏投票

屏幕不再是"一坨哈希的最近邻"，而是对具名目标的可读规则（数据）：

```text
target  t_start_action   = patch(cut from stage_detail, anchor=RightBottom, mask=…)
target  t_stage_1_7_node = patch(...)
target  t_batch_picker   = patch(...)

screen  stage_detail = all(t_start_action, t_stage_1_7_node)
screen  ep01_map     = all(t_stage_1_7_node, not(t_start_action))
screen  settlement   = all(t_mission_results) and not(t_batch_picker)
```

- 组合原语只需 `all / any / not`（MaaFramework 的 `And/Or` 已被大规模验证；`not` 是我们缺的、
  也正是"地图 vs 地图+面板"那类问题的解药）；
- **先判期望状态**：FSM 知道上一步期望去哪，优先评估该状态的规则，失败再全局兜底——这既是
  性能优化，也缩小了误判面；
- 现有**签名（锚区）降级为快速索引/预筛**，不再有终审权：可用于"帧是否换屏"这类廉价判断，
  也可用于缩小规则评估范围。`screen_db.txt` 在全屏迁移完成后可退场，或仅留作索引。

## 决策四：匹配策略是固定代码，参数是数据

策略**只有少数几种**，实现与测试在 Rust；参数（阈值/搜索域/尺度范围/mask）在素材头部。

单目标的策略阶梯（按代价递增，失败即降级）：

1. **粗定位**：在降采样层做多尺度 NCC（范围小，±10%）；
2. **精定位**：全尺度 MAD/NCC + 抛物线拟合求亚像素峰值；
3. **升级（可选）**：特征匹配（SIFT 默认，可选 ORB/BRISK/KAZE/AKAZE）+ KNN ratio 0.6 +
   最少 4 点 + `findHomography(RANSAC)`——参数直接借 MaaFramework 的实战值。**该策略按目标
   可选**，依赖（kornia-rs）待验证后再引入，不阻塞前两级；
4. **唯一性/先验校验**：margin + 先验邻域；
5. Miss。

**位置缓存**（MAA `cache` 的做法）：命中后在 N 帧内复用缓存矩形并做轻量复核，避免每帧全搜索。
**mask**：素材可带 mask 遮蔽动态区（轮播光带、结算立绘）——比"把锚区挪开"更直接。

## 决策五：分层资源 + 回退链

```text
perception/
  targets/                      # 素材 + 头部（一个文件一个目标）
  screens.rules                 # 屏幕 = 目标上的布尔规则
```

加载顺序（后者按名覆盖前者，并记录来源以便日志追溯）：

```text
default → device/aspect profile → client(官服/B服/EN) → user overlay(设备外部目录)
```

与现有「外部目录优先」是同一机制的推广。**素材不入库**的策略不变（.tpl/.tgt 属采集素材，
见 .gitignore），运行时由 `mowerctl.sh sync` 推送。

## 决策六：离线验收工具是硬要求

新增 `training/collect/percept.py eval`：对一个目录的 dump 帧跑**全套目标与屏幕规则**，
输出每目标 / 每屏的 **precision / recall / 弃权率 / margin 分布**，并列出失败帧。

任何目标或规则入库前必须过这条验收线。这是我们对调研项目的一个反超点：它们（MAA/FGA/FGO-py）
都靠实战回归发现问题，我们已有 dump 帧 + 离线匹配工具，可以把"感知是否可用"变成可量化、
可回归的门槛——本轮 `ep01_card` 就是这么验的（跨帧 MAD 2.71 对阈值 12，全帧无假阳性）。

## 迁移路径（每步都不破坏现有契约）

- **Phase 0**：引入 `Target / Hit / Miss / TargetSet` 与分层加载器；把现有锚区投票包成
  `kind=signature` 的一种策略，行为不变；
- **Phase 1**：`kind=patch` 接通现有 `find()`；加 mask、源尺度重采样与 margin 校验；
  `tap_tpl` 改走统一解析器；
- **Phase 2**：逐屏把身份迁移到"目标 + 布尔规则"，签名退为预筛；结算页与战斗页优先
  （目前最不稳的两屏）；
- **Phase 3**：吸收调研项——**画面冻结等待**取代固定 settle、**失败自动落最近 N 帧**、
  **类型化失败原因**、位置缓存；
- **Phase 4（更晚）**：动作层坐标也换成"锚点 + 短边偏移"；许多坐标行会随目标化直接消失
  （目标命中即点它的解算位置）。

## 后果

**收益**

- 三类失败从"打补丁"变成"结构性消失"：动画 / 覆盖层 / 随机内容在"局部目标 + 布尔规则 +
  margin"下都自然落成 Miss 或正确命中；
- 新增屏 = 新增素材与规则，**不动代码、不训模型**；
- 尺寸与比例两个维度同时覆盖，不牺牲我们已有的多设备通用性；
- 感知可用性变成可量化的离线门槛，能在上机前拦住坏素材。

**代价与风险**

- 目标与规则比"一坨哈希"更啰嗦，素材数量上升，采集与维护工作量增加（用工具与 eval 抵偿）；
- 特征匹配策略若引入 kornia-rs，需先验证其在 aarch64 上的精度与性能（**未实测**）；不达标
  就长期停留在前两级（前两级已足以解决当前三类问题）；
- margin 阈值需要按目标标定，太松会漏（宁停），太紧会误（乱点）——必须靠 eval 定；
- 规则是数据，写错了不会编译报错，只能靠 eval + 加载校验兜住（这也是 Phase 0 要先做加载器的原因）。
