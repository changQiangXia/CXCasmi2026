# CASMI26 Gemini 建议反刍：S52b 之后

日期：2026-12-12  
范围：Gemini 28 条建议、Round-2 18 条方向，以及本地已执行的 S52/S53
实验。

## 1. 总结论

Gemini 的建议质量不是“整体正确”或“整体错误”，而是高度分层：

- **一个真正高价值的方向**：条件式 Rank-1 unlock。它直接孵化出了
  S52a/S52b，是当前本地增益最大的机制。
- **一组被明确证伪的排序微调**：谱图质量上下文、全局唯一性、MMR、
  hard-isomer gate、isotonic/Platt、soft-Tversky。
- **一组物理上成立但分数增量不足的发现**：同位素伴峰污染、互补离子对
  事件。
- **一组工程上目前不可落地的生成式方案**：FOAM、FRIGID、MS-GPT、
  MARLIN。

最重要的纠偏是：Gemini 把问题主要描述成“排序解锁不足”，但本地实际
最强候选 S52b 同时做了两件事：

1. 从 whole-DB 911k pool 引入 Top-25 之外的新候选；
2. 用 physics-normalized listwise ranker 重做 Rank-1 决策。

因此它不是单纯的 Rank-1 后处理，而是“候选池扩容 + 头部重排”的组合。

## 2. Gemini 判断正确的部分

### 2.1 Rank-1 lock 是最便宜的显著瓶颈

该判断被四 seed OOF 证实：

- C01 KEEP1：约 `0.5697`
- Full unlock：四 seed 平均 `+0.057809`
- Margin gate：四 seed 平均 `+0.058310`
- Margin gate 每个 seed 均为 `5/5` fold wins

`lib_max < 0.80` 与 `top1_score - old_leader > 0.5` 将错误换头从
`30–32` 降到 `13–15`，同时保留 `90–93` 个正确换头。

这是 Gemini 对当前项目最有价值的单条建议，也是 S52b 的主干。

### 2.2 Weak-group rollback 确实压制了难样本

S52a 在所有非库锁样本上运行之后，weak 子群 seed-42 从
`0.5601 -> 0.6317`，提升 `+0.0716`。这说明对 weak 整组回滚会丢掉
可利用的头部信号。

### 2.3 公榜三位小数会放大微小真实差分

control `0.532`、0.532 tie block 与名次分布的观察成立。`+0.001` 可能带来
数百名变化，但不代表模型泛化提高了同量级。

### 2.4 物理错误不一定转化为分数收益

Gemini 对同位素伴峰污染的机制判断正确：

- `+1.00335 Da` 与 H-shift `+1.007825 Da` 的差距只有约
  `0.00447 Da`；
- 当前 5 mDa 容差会把部分 `13C` 伴峰误解释为 H-shift；
- 本地删除 8,378 个峰，改变 853/2,588 条谱。

但重训得分增量只有 `+0.000249`，接回 S52a gate 后为
`-0.000198`。正确性应保留，不能为了“物理正确”强行上线。

## 3. Gemini 明确错误或被本地证伪的部分

| 方向 | 本地结果 | 裁决 |
| --- | ---: | --- |
| Top-10 std/IQR 标准化 gate | `-0.004408 / -0.004166` | KILL |
| Top-8 ECFP/Murcko 硬门槛 | `-0.018388` | KILL |
| 结构核密度作为 ranker 特征 | `-0.000461` | KILL |
| 全局 Rank-1 唯一性 | `-0.001304` | KILL |
| 单向 uniqueness 退让 | 每 seed 1 个事件、0 收益 | KILL |
| ECFP4 MMR | `-0.000138` | KILL |
| Hard-isomer Top-3 gate | 最好仍 `-0.004254` | KILL |
| Isotonic | 最好 `-0.001329` | KILL |
| Platt | 所有有效阈值非正 | KILL |
| Soft-Tversky | fold-safe `f0` 最好 `-0.001271` | KILL |
| 双 MetFrag 独立重训 | `+0.002299` 但 fold/CI 不稳 | KILL |
| 40% 双 MetFrag 融合 | `+0.001796` 但 `[3,4,4,4]` folds | KILL |
| 显式 3/4 路 RRF | `+0.002982` 但最低 2/5 folds | KILL |
| Pointwise Rank-1 adjudicator | 全部配置为负 | KILL |
| NDCG@1 专用 ranker | 最好仍为负 | KILL |
| Nested logistic gate | 全部阈值为负 | KILL |

主要原因不是这些机制“理论上不合理”，而是 690 个 query 的头部事件太少，
二阶段分类或结构 veto 很容易阻断正确晋升。继续在这批事件上学习 gate，
会进入过拟合区。

## 4. Gemini 数据与文献口径中的问题

### 4.1 MIST-CF Top-1/Top-5 曾被误读

原文强调 Top-5 73.2%，但论文中该数字对应 test spectra 上的合规
train-only模型；更关键的是，Top-5 formula 的 element-wise max 下游
Hit@1 只从 `32.14%` 提升到 `32.36%`。

结论：分子式扩容不能按“Top-5 准确率高 23 个百分点”直接折算为下游收益。

### 4.2 FOAM 的 Top-10 提升不能外推为 Top-1

FOAM 把 Top-10 exact match 从 `4.25%` 提升到 `10.28%`，但 Top-1 从
`2.30%` 降到 `1.50%`。

结论：适合作为低置信 Class 3 的候选池扩充，不适合替换高置信头部。

### 4.3 公榜与论文数字具有时效性

原文的 0.573 榜首已经过时；本地 live snapshot 到 0.591。论文 SOTA
也不能直接视为本赛题 hidden 可迁移数字。

## 5. Gemini 遗漏的工程风险

### 5.1 路径遮蔽

挂载 S39 whole-DB bundle 后，其短的 `pool_911k/pool_meta.parquet` 路径会
遮蔽基础 pipeline 需要的 v2 pool。v6/v7 的实际失败根因不是模型，而是
`glob` 路径排序。

修复必须覆盖：

- 父进程；
- Python 子进程；
- `glob` / `iglob`；
- `Path.glob` / `Path.rglob`；
- v2 pool 的多个基础文件。

### 5.2 整阶段异常回退

S52a 原始顶层异常处理会在 hidden rerun 中保留整个 0.532 文件，且不写
audit。`0.532` 本身无法证明 overlay 曾执行。

S52b 已改为：

- per-molecule fail-safe；
- 跨进程路径日志；
- v8 visible Commit 上 overlay 审计与最终 proof 同时存在。

这是 Gemini 原建议没有覆盖的关键执行层问题。

## 6. 当前 S52b 的事实状态

- exact control：`0.532 COMPLETE`
- S52b v8 Commit：`COMPLETE`
- 本地四 seed margin gate：`+0.05831`
- remote overlay：`388` 行应用、`386` 个 Rank-1 变化
- `molecule_errors=0`
- 输出 400 行，候选数 3–25，无重复 SMILES

这说明 S52b 是高覆盖、高方差候选，而不是保守保险单。真实 hidden 分数
是当前唯一缺失且不可由本地代理替代的证据。

## 7. 拿到 S52b 分数后的决策树

### A. 若分数显著高于 0.532，例如 `>=0.54`

- 不继续堆同族 gate。
- 保留当前 S52b 作为主线。
- 第二发优先考虑 threshold `0.65/1.0` 的保守 hedge，或直接冻结当前最强。

### B. 若分数在 `0.533–0.539`

- 说明 whole-DB 信号有迁移，但高换头率带来损耗。
- 下一发只测 `margin=0.65` 或 `1.0` 的覆盖率收缩。
- 不再增加 meta model。

### C. 若分数仍精确为 `0.532`

- 不能直接断言模型无效；先区分 hidden 中 gate 未触发、触发后净收益为零、
  或又一次静默回退。
- 由于 hidden 输出不可见，下一发最安全的是更低覆盖的 `margin=1.0`，而不是
  再堆新特征。

### D. 若分数低于 `0.532`

- 说明高覆盖 Rank-1 replacement 在 hidden 过度换头。
- 立即回到 `margin=0.65/1.0` 保守版本或 exact-control hedge。
- 禁止再放宽 margin、lib shield 或替换率。

## 8. 下一批真正值得研究的方向

按机制价值而非论文热度排序：

1. **复合 CE 混合拟合**：分别模拟 20/40/60/80 eV，再做非负混合，而不是
   把 CE 列表取均值。当前 S52b 是 whole-DB 方向的一个主要物理缺口。
2. **正负模式软最小值/几何均值 veto**：要求候选在两种裂解机理下同时
   自洽，而不是让单一模式高分覆盖。
3. **互补离子对候选图断键核验**：事件密度已明显高于随机 null
   （clean fold0 `43.96%` vs null `1.36%`），但尚未做候选级特征。
4. **neutral-loss 检索**：对含糖苷、羧酸、硫酸盐等官能团的候选做必现
   中性丢失校验。
5. **250-NP timsTOF 域校准**：用于温度和强度变换，而不是继续堆公开模型。
6. **Spectrum-gated POP_W**：谱图信息充分时降低文献/PubChem 先验权重。

这些方向都涉及新特征或较长验证，不应在 S52b 分数未知前并行上线。

## 9. 最终判断

Gemini 最值得保留的是：

> 不要把 Rank-1 锁死；只在条件足够强时允许头部更换。

但必须补充：

> 候选是否进入池、跨进程路径是否正确、overlay 是否真的执行，比再增加
> 一个 gate 特征更重要。

S52b 已经是该方向目前最强的可实现版本。下一步应由真实分数决定收缩还是
继续扩召回，而不是继续在同一 690 分子 OOF 上调 gate。

