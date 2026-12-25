# CASMI26 长期复盘：心得、失败学与未解决问题

日期：2026-12-12  
状态：S52b v8 Scoring 已 accepted；最终分数以 Kaggle 页面为准。

## 1. 这次比赛最重要的认识

### 1.1 “模型”不等于模型文件

代码赛里的完整模型包括：

- 候选检索与结构池；
- 输入数据挂载和路径解析；
- 父进程与子进程依赖；
- GPU/CPU 前向模拟；
- 后处理；
- 输出文件与审计文件；
- hidden rerun 中的异常处理。

任何一层出错，后面的强模型都不会产生分数。v6/v7 的失败不是排序模型不行，
而是 S39 bundle 中较短的 `pool_911k` 路径遮蔽了 v2 pool；最终 v8 修复后，
overlay 才第一次真正执行。

### 1.2 MRR 的核心是 Rank-1，但 Rank-1 也是最大风险源

MRR@25 中 Rank-2→Rank-1 的价值远高于尾部移动。公开方案长期锁死 Rank-1，
只调 Rank-2–25，基本只能得到 `+0.001` 级别变化。

条件式 Rank-1 unlock 是这次最大的有效差分：

- C01 KEEP1 约 `0.5697`；
- S52a margin gate 四 seed 平均 `+0.05831`；
- 所有 seed 均 `5/5` fold wins；
- 每次约 `90–93` 个正确换头，`13–15` 个错误换头。

但高覆盖换头也意味着 hidden/private 风险高。S52b v8 可见集 `386/388`
个解锁列表更换 Rank-1，说明它不是保险单，而是高方差候选。

### 1.3 先分清召回墙和排序墙

长期卡在 0.531 的部分原因不是“排序器还不够多”，而是：

- 真值根本不在当前 Top-25；
- 错分子式或错加合物导致质量窗口错；
- 下游模型只能排列已有候选，不能创造缺失候选。

S52a/S52b 的 whole-DB pool 不只重排，它实际上向列表引入了新候选：
v8 可见 Commit 引入 9,132 个候选条目，删除 43 个旧条目。

这说明真正有希望的路线是“候选池扩容 + 头部裁决”，而不是继续线性融合
几个公开 scorer。

### 1.4 0.532 public 不等于强模型

0.532 notebook 的 12 模型 cell 相对 0.531 只增加 `+0.001`，约等于一次
Rank-3→Rank-2 移动。它的强主要来自继承的完整 V66AG/e160 栈、0.531
Rank-1 swap 和极端密集的同分榜。

本地 checkpoint 的 0.532 也不是三份独立复现：

- cosmorin 与 banany 的 41/41 code cells 相同；
- mizeroluckygall 前 40/41 相同，最后一 cell 只是 proof 包装。

这提醒我们，公开 notebook 的“多人复现”可能只是同一实现的多次上传。

### 1.5 验证的纯净性比模型复杂度更重要

本次发现了几类严重验证风险：

- 非 fold-safe 的 AB 权重让 Soft-Tversky 出现虚假正信号；
- `fpnet_fold0.pt` 是 fold-safe，其他公开 AB checkpoint 不是；
- 后续重新核查发现 S52a 的 689 个有效 query 全部来自原始 S38/S39
  fold-0 validation，并非被 f0 checkpoint 训练过；
- 但下游 `audit_fold` 是 C01 LambdaRank 的 scaffold cross-fitting，
  不能误认为上游训练 fold。

如果没有区分“上游 checkpoint 训练折”和“下游 ranker 交叉拟合折”，
很容易把泄漏信号当成增益。

### 1.6 小验证面会把“正确方向”判成噪声

690 个 P0 query 比 93 分子 holdout 好得多，但头部事件仍很少：

- 正确 Rank-1 promotion 约 90；
- 错误替换约 13–15；
- 任何二阶段 gate 都在几十个事件上训练，极易过拟合。

这次几乎所有二阶段修补都失败：

- Top-10 std/IQR gate；
- ECFP/Murcko hard veto；
- hard-isomer classifier；
- isotonic/Platt；
- pointwise adjudicator；
- NDCG@1 specialist；
- nested logistic gate。

经验是：**当主模型已经很强时，不要在小事件集上再训练一个 gate；
优先扩展数据、改善候选覆盖，或只做单参数保守收缩。**

### 1.7 物理正确不自动等于 LB 增益

同位素 `+1.00335 Da` 与 H-shift `+1.007825 Da` 的碰撞是真实缺陷。
本地清洗删除 8,378 个峰，改变 853 条谱，但分数增量仅
`+0.000249`，接回 S52a 后甚至略负。

这说明：

- 物理正确性应作为模型前提保留；
- 但是否改变最终名单，必须通过 paired OOF 和 MDE；
- 不能因为一个机制“看起来更科学”就占用提交额度。

### 1.8 代码赛必须审计“成功状态”

原始 S52a 顶层异常处理会在 hidden rerun 中保留整个上游 `submission.csv`，
不写审计文件，但页面仍可能显示 Commit 成功。

因此：

- Commit COMPLETE 不等于新模型执行；
- 分数仍为 0.532 也不等于模型无收益；
- 必须检查 overlay audit、per-molecule error 和最终输出 hash。

v8 最终同时具备：

- 25 个父子进程 v2 pool 加载记录；
- `s39_overlay_audit.json`；
- 最终 proof；
- 400 行合法 submission。

这是这次工程层面最重要的修补。

## 2. 做得好的地方

1. 没有继续盲调 0.531 的阈值，而是转向 Rank-1 unlock 和 whole-DB。
2. 对每个较大方向都做了四 seed、5-fold、paired bootstrap 和 kill 标准。
3. 发现并隔离了上游 fold 泄漏。
4. 对公共 0.532 notebook 做了源码级 lineage 对比，而不是只看标题。
5. 建立了 control/treatment：exact-control 先复现 0.532，再测试 S52b。
6. 在提交前修复了跨进程路径、静默回退和 notebook 1 MiB 限制。
7. 在提交失败时没有无限盲重推，而是从日志逐层定位错误。

## 3. 本可做得更好的地方

### 3.1 工程预检应该更早

如果一开始就模拟：

- 所有挂载目录同时存在；
- 父/子进程 `glob` 和 `Path.rglob`；
- S39 与 v2 pool 同名文件；
- hidden rerun 顶层异常；

可以节省多次 Kernel 版本和数十分钟排队。

### 3.2 应更早停止 Rank-2–25 微调

公开区已经证明这类动作的 ceiling 很低。我们仍然投入了校准、meta gate、
hard-isomer、MMR、uniqueness 等多个方向。虽然这些实验有排除价值，
但时间收益比不高。

### 3.3 应更早建立独立的 domain validation

690 P0 query 已经比 93 分子好，但仍然小。下一类比赛应在建模前就建立：

- scaffold-disjoint；
- source-disjoint；
- instrument-domain holdout；
- hidden-like negative/adduct strata；
- 至少两个独立 validation packs。

### 3.4 多假设搜索需要更严格的预注册

后期虽然补了 plan tracker，但早期仍有大量 post-hoc 组合和阈值扫描。
未来应把实验数、MDE、BH-FDR 和最大尝试次数在开跑前锁定。

## 4. 对以后 Kaggle 比赛的通用 playbook

1. 先算指标单位：一个 rank flip 等于多少分，public/private 有多少 query。
2. 先确认 public 方案是不是同分 tie block，不要被名次跃迁误导。
3. 找出真正决定分数的数据层：候选召回、新实体、质量窗、加合物、
   label noise。
4. 先做 control，再做一个 treatment；一次只改一个主变量。
5. 所有模型 checkpoint 必须标明 fold provenance。
6. 先做端到端工程 smoke，再谈模型增益。
7. 强制记录每次实验的失败方向和成本。
8. 对高覆盖改动预留保守 hedge。
9. 在最后 48 小时只做选择、收缩和冻结，不再新开生成式大模型。

## 5. 还没弄清楚的点

### 5.1 S52b 的真实 hidden 迁移

本地四 seed 增益非常大，但 remote visible gate coverage 与本地 dry-run
差异明显。最终 public score 是最关键但尚未观察的变量。

### 5.2 v8 为什么在 visible Commit 上 fired 386/388

本地 400-molecule dry-run只 fired 77，而 remote v8是 386。可能原因：

- visible placeholder 与 P0 fold-0 分布不同；
- base pipeline 候选证据分布不同；
- public pipeline 的 S38/S39 特征与本地 P0 cache 口径不同；
- hidden test 的真实覆盖率可能又不同。

目前没有 hidden 逐分子日志可验证。

### 5.3 顶部 0.59 方案到底靠什么

公开 code 只稳定到 0.532；顶部队伍可能使用了：

- 更强的 whole-DB 检索；
- 未公开的训练数据或模型；
- 更好的 Class 3 生成；
- 不同的数据合规资源；
- private-safe 的 ensemble。

我们仍未独立复现 0.55+ 的核心结构。

### 5.4 测试集 Class 1/2/3 的真实比例

我们有 estimated strata，但没有 hidden truth composition。不同 gate
策略在 Class 1/2/3 上的收益差异很大，无法精确选择最优 margin。

### 5.5 CE 列表的精确处理

当前 pipeline 对多碰撞能常做均值/合并。尚未完成：

- 20/40/60/80 eV 分别模拟；
- 非负混合拟合；
- 缺失 CE 的概率插补；
- CE-aware candidate margin。

这是潜在真实物理增量，但未通过本队 OOF。

### 5.6 正负模式交叉否决

双模式分子应要求候选在正、负两套裂解机理同时自洽。当前主要是分别打分后
融合，没有实现几何均值/软最小 veto 的严格候选级测试。

### 5.7 Complementary ion graph-cut

事件密度很高：

- clean fold0 分子 `43.96%`；
- null `1.36%`；
- 谱级 `24.63%` vs null `0.60%`。

但还没有把互补峰对映射到候选断键，无法判断候选级 precision。

### 5.8 Neutral-loss retrieval

对糖苷、羧酸、硫酸盐等官能团做 neutral-loss 必现校验很有物理依据，
但尚未构建无泄漏训练库和候选级实验。

### 5.9 250-NP timsTOF 域校准

官方同仪器子集适合学习强度幂次、低质量端截断、CE 混合和温度校准。
目前只使用了部分公开 scorer / GLACIER 配置，没有做完整的 250-NP 校准。

### 5.10 外部权重的训练可复现性

cosmorin 的 12 模型 pack 约 1.13 GB，但缺少可核验的完整训练代码。
比赛规则上是否允许、后续评审如何认定，仍有不确定性。

### 5.11 Hidden rerun 的可观测性

Kaggle 不展示 hidden working outputs。即使 local 有 audit，hidden rerun
是否真正执行只能由分数和行为间接推断。如何设计更强的 self-describing
submission 而不违反输出 schema，是一个未解决问题。

### 5.12 第二发的最优策略

取决于 S52b 分数：

- 高分：冻结，减少风险；
- 中等：只收紧 margin；
- 贴住 0.532：检查覆盖和 hidden 行为；
- 低于 0.532：退回 conservative hedge。

现在没有一个不依赖最终分数的确定答案。

