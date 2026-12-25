# CASMI26 0.532 Notebook Deep Dive

日期：2026-12-12  
范围：本地已下载的 cosmorin、banany338、mizeroluckygall 0.532
notebook，以及本地 0.531/e160/V66AG 取证材料。

## 1. 结论

这些 notebook 的强，不是“12 个模型堆在一起”本身，而是以下四个因素的组合：

1. 它们继承了已经达到 0.526/0.527 的完整 V66AG/e160 检索栈。
2. 0.531 新增步骤把模型容量集中在 MRR 最敏感的 Rank-2→Rank-1。
3. 0.532 新增步骤只在 Rank-1 已锁定后，对 Rank-2–25 做多模型共识融合。
4. 每一步都刻意限制动作范围：same-formula、KEEP1、library shield、
   log-rank prior、fail-closed 和 session guard。

但必须同时明确：

- 0.532 相对 0.531 仅增加 `+0.001` public LB。
- 在约 120–124 个 public 分子上，这接近一次 Rank-3→Rank-2 移动或舍入。
- 它不是 frontier 方案；当前公开榜顶部已在 0.55–0.59。
- 它无法救回不在 Top-25 中的真值，仍受候选召回上限约束。
- 本地三个 0.532 notebook 是同一个算法的复制/展示，不是三个独立复现。

## 2. 分数 lineage

| 阶段 | 新增机制 | Public LB | 边际 |
| --- | --- | ---: | ---: |
| jnliang e160 | V66AG + formula consensus + AN2 + 6P KEEP1 + STRAT | 0.526 | 基础栈 |
| analog NB12 | `TOP_NEIGHBOURS` 8→12 | 0.527 | +0.001 |
| neural Rank-1 swap | ICE-blind 列表上的 4/4 神经验证换头 | 0.531 | +0.004 |
| Iter17 12-model | Rank-2–25 Hybrid Z-RRF + KEEP1 + library shield | 0.532 | +0.001 |

最主要的增量不是 12-model cell，而是前面已经积累的检索栈和 0.531
Rank-1 swap。

## 3. 代码同一性

本地逐 code-cell SHA 对比结果：

- cosmorin 0.532 × banany338 0.532：`41/41` 个 code cell 完全相同。
- cosmorin 0.532 × mizeroluckygall 0.532：前 `40/41` 完全相同。
- mizeroluckygall 最后一个 cell 只替换了 proof/print 包装，不包含排序变化。
- cosmorin method-note 的 `41/41` 个 code cell 也与 scored notebook 相同。

因此，0.532 应被视为一个算法实现的多个公开副本，而不是多个独立
模型家族对榜单结果的交叉验证。

## 4. 真正起作用的结构

### 4.1 宽候选检索先决定上限

基础栈不是单模型分类，而是一个候选生成与排序系统：

- PubChem 通道；
- Engine 1 measured-spectrum/library pool；
- Engine 2 BIO/AFIX 双 ranker；
- analog channel，使用已知生物转化和质量平移生成邻居；
- virtual tier；
- same-formula isomer 重排；
- ICEBERG/GLACIER 前向谱模拟。

后续的 neural fusion 只能在这套候选列表内排序，因此基础检索覆盖决定了
天花板。

### 4.2 把问题聚焦到 same-formula isomers

错误候选常常拥有正确分子式，差异只在键连接、立体化学、官能团位置或
异构体。单纯 structure-only prior 难以区分，因此高分方案反复加入：

- 实测谱 vs 预测谱；
- candidate-to-peak cross-attention；
- atom-to-peak bridge；
- pairwise fragment mass difference；
- multi-spectrum isomer cross-attention。

这比继续微调通用结构先验更贴近错误来源。

### 4.3 0.531 的重点是 Rank-1，而不是平均重排

Rank-1 swap 只在 ICE/GL 无法覆盖的 ICE-blind 列表上运行：

- challenger 必须与 leader 同分子式；
- metric key 必须不同；
- V10/V9/CrossPhys/V11 四个 scorer 必须全部把 challenger 排在
  leader 上方；
- 用四个 margin 中的最小值排序；
- 最多改 15 个列表；
- `library_max >= 0.825` 的列表跳过；
- 失败时保留原 submission。

MRR 中 Rank-2→Rank-1 是最值钱的动作。该 cell 精准指向基础模拟器的
盲区，同时用 4/4 共识与 library shield 控制 false swap。

### 4.4 0.532 的重点是安全地利用 Rank-2–25 的残余空间

Iter17 cell 在 STRAT 之后运行，配置为：

- `KEEP1=True`，Rank-1 永不移动；
- `library_max < 0.80` 才处理；
- 只重排 Top-25 内原有候选，不增加也不删除候选；
- 新模型组占线性权重 55%，cached e160 四模型占 45%；
- 线性分数使用 `0.75*z + 0.25*RRF_k4`；
- 最终排序分数近似为 `-log(1+i) + 0.31*sig`。

模型组内权重：

| 自训模型 | 权重 |
| --- | ---: |
| EM-FPFormer | 0.19 |
| SpecConvResNet-FP | 0.15 |
| CrossAttn-SpecMol v3 | 0.10 |
| IsoSet-CrossAttn v2 | 0.07 |
| MolGraph-2D v2 | 0.07 |
| AtomPeak-Bridge v1 | 0.11 |
| FragDiff-EMFormer v2 | 0.21 |
| FragDiff-Bridge v1 | 0.10 |

| cached e160 模型 | 权重 |
| --- | ---: |
| V10-FwdFrag-GPS | 0.48 |
| V9-FwdFrag | 0.22 |
| V7-CrossPhys | 0.16 |
| V11-IsomerCross | 0.14 |

两个组内权重各自归一，最终 cached group 权重为 0.45，自训 group 权重为
0.55。

### 4.5 为什么混合 Z-score 和 RRF

不同模型的绝对分数尺度不可比：

- z-score 保留 margin 大小；
- RRF 只使用逐模型排名，对异常尺度和校准误差更稳健；
- `25%` RRF 为线性融合提供秩一致性约束。

这比直接平均 raw score 更稳。

### 4.6 为什么 log-rank prior 很关键

基础 prior 为 `-log(1+i)`。在 0-index 下，Rank-2 要超过 Rank-1，先要克服
约 `0.693` 的 prior 差；当信号权重是 0.31 时，粗略需要约 2.24 个 z 单位。
Rank-3→2 约需 1.31，Rank-4→3 约需 0.93。

这自然形成“越靠前越保守”的行为。模型可以修尾部，但很难仅凭一个弱
信号把候选推到头名。

## 5. 为什么 12 模型 cell 仍只有 +0.001

原因不是模型一定无用，而是动作空间极小：

1. Rank-1 被严格锁定。
2. 候选集合不变，缺失真值仍缺失。
3. library-hit 列表被 shield。
4. log-rank prior 抑制大幅跃迁。
5. public 只有约 120–124 个分子。

一次 Rank-3→Rank-2 带来的平均增量约 `0.0013`，已经足以解释 0.532。
这同时说明它的 score 可重复性和 private-LB 稳定性都必须打折。

## 6. 为什么它们看起来“排得很高”

0.531 有一个巨大的同分 tie block。0.532 的 `+0.001` 虽然数学上很小，
但能把队伍从约 1,088 名推到约 300 名。这是三位小数榜和同分密度造成的
名次跃迁，不等于模型性能提高了 0.004 或 0.01。

## 7. Commit 视野中的盲点

0.532 notebook 的 Commit 不是完整隐藏重跑：

- visible commit 的 12 个分子都有高 library match，Iter17 cell 全部被
  shield；
- Commit 只通过 4-molecule CUDA self-test 验证模型加载；
- 0.531 Rank-1 swap 在 control Commit 的 `arm a` 中没有 fired；
- 真正决定隐藏分数的主要动作只在 Scoring rerun 执行，页面不可见。

因此，“Commit COMPLETE”不能单独证明关键排序逻辑在 hidden 上执行成功。

## 8. 风险清单

- 8 个 self-trained checkpoint 所在 dataset 约 1.13 GB，未见可核验的完整
  公开训练代码。
- 0.532 算法没有三个独立实现交叉验证。
- 0.001 public 增益低于或接近公榜噪声。
- Commit 对核心 hidden-only cell 覆盖不足。
- 失败回退会保留上游 submission，因此成功状态不必然代表新 cell 生效。
- Top-25 内重排无法突破召回墙。
- 多模型 fallback 会重新归一化剩余模型权重，hidden 配方可能与 public
  配方不同。

## 9. 对 S52/S53 的可迁移原则

可迁移：

- same-formula isomer 建模；
- z-score + RRF 混合；
- log-rank prior；
- KEEP1 / library shield；
- 分组权重和 55/45 双组融合；
- 低覆盖路径 fail-closed；
- 只改变原始候选集合内的顺序；
- 用 cached 基础模型降低额外推理成本。

不可直接迁移：

- cosmorin 的未审计 `.pt` 权重；
- 公开榜上拟合出的细粒度阈值；
- “三份 0.532 notebook 等于三次独立复现”的假设；
- 只做 Rank-2–25 重排却期待突破召回墙；
- 将 0.532 的 public 微差当成 private 稳定收益。

## 10. 复算证据

- `experiments/s53_candidates/audit_0532_notebook_lineage.py`
- `experiments/s53_candidates/s53_0532_notebook_lineage_report.json`
- `experiments/public_sweep_1211/kernels_novel_code_digest.txt`
- `experiments/public_notebooks_deep/public_notebooks_deep_report.md`
- `experiments/forensics_0531_deep/deep_0531_excavation_report.md`
- `experiments/forensics_0531_deep/round2_cautious_audit_summary.md`

